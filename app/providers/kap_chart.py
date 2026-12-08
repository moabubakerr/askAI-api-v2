"""Charts for answers from the KAP engine, drawn from the data KAP's tools returned.

The code engine draws a chart from the same rows its answer was written from
(app/compute/chart_builder.py), so the chart cannot show a number the text does
not. The KAP engine keeps that rule: the platform hands back the tool calls of
the run's agents (GET …/workflow-runs/{id}?include=data, read from each agent's
KAP trace), and the chart is built from those results — never from the agents'
wording — with the same chart_builder, so the frontend sees the same spec.

What the indicator tools return (KAP csv_loader tools, captured on the test stand):
  find_indicator       [{indicator_id (a UUID), external_id (the cms.… id), name_en, unit, frequency, …}]
  get_indicator_value  input {indicator_id, frequency, period_start, dimension} → {value, unit, target_value, provenance}
  get_time_series      input {indicator_id, period_from, period_to} → only a summary (first, last, minimum,
                       maximum, direction, point_count): not chartable, so trends use one value call per period
External ids are `cms.<CMS detail id without dashes>.<a|q|m>.<overall | dimension>`
(platform-api pgsource/kapcsv.py), so the unit and the decimal places come from
SCEAI's own catalogue, as they do for the code engine.

Which chart (the code engine's lookup, chart_builder.CHART_TYPE_BY_COMPUTATION):
  one indicator, 3+ periods, one breakdown     trend (line)
  one indicator, 2 periods                     period_comparison (bar)
  one indicator, one period, 2+ breakdowns     country_comparison (bar)
  anything else (a single value, …)            no chart
Drawn when the question asks for a chart or it is a trend (chart_request.wants_chart),
never when the run's checks rejected the answer, and never from Oxford's data.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

from app.compute.chart_builder import build_chart_spec
from app.compute.chart_request import wants_chart
from app.compute.formatting import display_unit

log = logging.getLogger(__name__)

# SCEAI's indicator tools (the Oxford agent's tools are not here: its figures are not checked)
VALUE_TOOLS = {"get_indicator_value", "get_time_series", "query_indicators"}
NAME_TOOLS = {"find_indicator"}
_ID = re.compile(r"^cms\.([0-9a-f]{32})\.([aqm])(?:\.(.+))?$")
_LIST_KEYS = ("series", "points", "observations", "data", "values", "rows", "items", "results")
_PERIOD_KEYS = ("period_start", "period", "date", "period_date", "period_label")
_VALUE_KEYS = ("value", "actual")
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class Point:
    indicator_id: str
    period: str  # ISO date of the period's start
    freq: str  # a | q | m
    dimension: str  # "" for the overall series
    value: float
    unit: str = ""
    target: Optional[float] = None


# ------------------------------------------------------------------ reading tool results
def _obj(x: Any) -> Any:
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def _iso(x: Any) -> Optional[str]:
    s = str(x or "").strip()
    m = re.match(r"^(\d{4})-(\d{2})(?:-(\d{2}))?", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3) or '01'}"
    m = re.match(r"^(\d{4})[- ]?Q([1-4])$", s, re.I) or re.match(r"^Q([1-4])[- ](\d{4})$", s, re.I)
    if m:
        year, q = (m.group(1), m.group(2)) if len(m.group(1)) == 4 else (m.group(2), m.group(1))
        return f"{year}-{(int(q) - 1) * 3 + 1:02d}-01"
    if re.match(r"^\d{4}$", s):
        return f"{s}-01-01"
    return None


def _id_parts(indicator_id: str) -> tuple[str, str]:
    """(frequency, dimension) from a KAP indicator id; ('', '') when it is not one."""
    m = _ID.match(indicator_id or "")
    if not m:
        return "", ""
    return m.group(2), "" if m.group(3) in (None, "overall") else m.group(3)


def series_id(indicator_id: str) -> str:
    """`cms.<hex>.<f>`: the indicator without its breakdown, so Qatar's and Saudi Arabia's rows of one
    indicator compare. Ids of another form are kept as they are."""
    m = _ID.match(indicator_id or "")
    return f"cms.{m.group(1)}.{m.group(2)}" if m else indicator_id


def detail_id(indicator_id: str) -> Optional[str]:
    """SCEAI's CMS detail id (a UUID) inside a KAP indicator id."""
    m = _ID.match(indicator_id or "")
    if not m:
        return None
    h = m.group(1)
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _point(ind: str, item: dict, args: dict, unit: str = "") -> Optional[Point]:
    value = next((_num(item.get(k)) for k in _VALUE_KEYS if _num(item.get(k)) is not None), None)
    period = next((_iso(item.get(k)) for k in _PERIOD_KEYS if _iso(item.get(k))), None) or _iso(args.get("period_start") or args.get("period"))
    if value is None or not period or not ind:
        return None
    freq, dim = _id_parts(ind)
    freq = (str(args.get("frequency") or item.get("frequency") or freq or "a")[:1]).lower()
    dim = str(item.get("dimension") or args.get("dimension") or dim or "").strip()
    target = _num(item.get("target_value") if "target_value" in item else item.get("target"))
    return Point(ind, period, freq, "" if dim.lower() == "overall" else dim, value, str(item.get("unit") or unit or ""), target)


def _tool_calls(data: Optional[dict]):
    """(tool, input, output) of every tool call in a run's outcome.data, JSON strings parsed."""
    for step in (data or {}).get("steps") or []:
        for t in step.get("tools") or []:
            args = _obj(t.get("input")) or {}
            yield t.get("tool"), args if isinstance(args, dict) else {}, _obj(t.get("output"))


def id_aliases(data: Optional[dict]) -> dict[str, str]:
    """KAP's own indicator ids (UUIDs) → the `cms.…` ids they stand for. find_indicator returns both
    (indicator_id, external_id) and the value tools take the UUID, but only the `cms.…` id says the
    frequency and the breakdown and leads to SCEAI's catalogue row."""
    out: dict[str, str] = {}
    for tool, _, res in _tool_calls(data):
        if tool in NAME_TOOLS:
            for r in res if isinstance(res, list) else [res]:
                if isinstance(r, dict) and r.get("indicator_id") and _ID.match(str(r.get("external_id") or "")):
                    out[str(r["indicator_id"])] = str(r["external_id"])
    return out


def read_tools(data: Optional[dict]) -> tuple[list[Point], dict[str, str]]:
    """The data points and indicator names in a run's outcome.data (indicator ids as `cms.…` ids
    where find_indicator gave one)."""
    points: dict[tuple, Point] = {}
    names: dict[str, str] = {}
    alias = id_aliases(data)
    for tool, args, out in _tool_calls(data):
        if tool in NAME_TOOLS:
            for r in out if isinstance(out, list) else [out]:
                if isinstance(r, dict) and r.get("indicator_id") and r.get("name_en"):
                    names[alias.get(str(r["indicator_id"]), str(r["indicator_id"]))] = r["name_en"]
        elif tool in VALUE_TOOLS:
            ind = str(args.get("indicator_id") or (out.get("indicator_id") if isinstance(out, dict) else "") or "")
            items: list = []
            if isinstance(out, list):
                items = out
            elif isinstance(out, dict):
                items = next((out[k] for k in _LIST_KEYS if isinstance(out.get(k), list)), None) or [out]
            unit = out.get("unit", "") if isinstance(out, dict) else ""
            for it in items:
                if isinstance(it, dict):
                    own = str(it.get("indicator_id") or ind)
                    p = _point(alias.get(own, own), it, args, unit)
                    if p:
                        points[(p.indicator_id, p.period, p.dimension)] = p
    return list(points.values()), names


# ------------------------------------------------------------------ the chart
def period_label(iso: str, freq: str) -> str:
    d = date.fromisoformat(iso)
    if freq == "m":
        return f"{_MONTHS[d.month - 1]} {d.year}"
    if freq == "q":
        return f"Q{(d.month - 1) // 3 + 1} {d.year}"
    return str(d.year)


def shape(points: list[Point]) -> tuple[Optional[str], dict, Optional[str]]:
    """(computation type, facts as chart_builder reads them, indicator id) for the indicator with
    the most data points; (None, {}, None) when the data is not chart-shaped."""
    if not points:
        return None, {}, None
    by_ind: dict[str, list[Point]] = {}
    for p in points:  # one series per indicator, its breakdowns (countries, sectors) together
        by_ind.setdefault(series_id(p.indicator_id), []).append(p)
    ind, ps = max(by_ind.items(), key=lambda kv: len(kv[1]))
    periods = sorted({p.period for p in ps})
    dims = sorted({p.dimension for p in ps})
    label = lambda p: period_label(p.period, p.freq)  # noqa: E731
    if len(dims) == 1 and len(periods) >= 3:
        series = sorted(ps, key=lambda p: p.period)
        return "trend", {"series": [{"period_label": label(p), "actual": p.value} for p in series]}, ind
    if len(dims) == 1 and len(periods) == 2:
        a, b = sorted(ps, key=lambda p: p.period)
        return "period_comparison", {"period_a": label(a), "value_a": a.value, "period_b": label(b), "value_b": b.value}, ind
    if len(periods) == 1 and len(dims) >= 2:
        rows = [{"country": _dim_name(p.dimension), "actual": p.value, "period_label": label(p)} for p in sorted(ps, key=lambda p: -p.value)]
        return "country_comparison", {"rows": rows, "countries_with_no_data": []}, ind
    return None, {}, None


def _dim_name(dim: str) -> str:
    return dim.replace("_", " ").strip().title() if dim == dim.lower() else dim


def catalogue_entry(indicator_id: str) -> Optional[dict]:
    """SCEAI's catalogue row (name_en, unit_en, format) for a KAP indicator id, if the database answers."""
    did = detail_id(indicator_id)
    if not did:
        return None
    try:
        from app.resolvers.indicator_resolver import _fetch_catalog
        for row in _fetch_catalog():
            for key in ("indicator_detail_id", "published_detail_id"):
                if str(row.get(key) or "").lower() == did:
                    return row
    except Exception as exc:  # the chart is optional: no catalogue, KAP's own name and unit
        log.warning("catalogue lookup for %s failed: %s", indicator_id, exc)
    return None


def _freq_of(periods: list[str]) -> str:
    """a | q | m from the spacing of period start dates."""
    months = sorted({(int(p[:4]), int(p[5:7])) for p in periods})
    if all(m == 1 for _, m in months):
        return "a"
    if all(m in (1, 4, 7, 10) for _, m in months):
        return "q"
    return "m"


def read_facts(steps: Optional[list]) -> tuple[list[Point], dict[str, str]]:
    """The data step's own facts: the JSON object the data agent replies with
    ({"indicators": [{"name", "unit", "values": [{"period", "value"}]}]}), copied from its tool results
    by its instructions. Read when the trace has no tool results (a trace that could not be linked), and for
    trends: the data agent then names the series only, and the platform's "Indicator series" step (kind
    "tool") hands on the same facts with every value of the range."""
    found: tuple[list[Point], dict[str, str]] = ([], {})
    for s in steps or []:
        points: list[Point] = []
        names: dict[str, str] = {}
        if s.get("kind") not in ("agent", "aggregate", "tool") or s.get("status") != "done":
            continue
        out = _obj((s.get("output") or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        if not isinstance(out, dict) or not isinstance(out.get("indicators"), list):
            continue
        for k, ind in enumerate(out["indicators"]):
            if not isinstance(ind, dict):
                continue
            # the KAP id when the facts carry it (the data agent copies find_indicator's external_id), so the
            # catalogue (name, unit with its scale, decimals) applies; else a key of its own
            series = ind.get("series") if isinstance(ind.get("series"), dict) else {}
            ext = str(ind.get("external_id") or series.get("external_id") or "")
            key = ext if _ID.match(ext) else f"facts.{k}.{ind.get('name') or 'indicator'}"
            rows = [(v, _iso(v.get("period"))) for v in ind.get("values") or [] if isinstance(v, dict)]
            rows = [(v, p) for v, p in rows if p and _num(v.get("value")) is not None]
            freq = _freq_of([p for _, p in rows]) if rows else "a"
            names[key] = str(ind.get("name") or "Indicator")
            for v, p in rows:
                points.append(Point(key, p, freq, str(v.get("dimension") or ""), _num(v.get("value")), str(ind.get("unit") or "")))
        if points:
            found = (points, names)  # the last step with figures: the series step's full range over the agent's own
    points, names = found
    return list({(p.indicator_id, p.period, p.dimension): p for p in points}.values()), names


def series_filled(steps: Optional[list]) -> bool:
    """Whether the platform's "Indicator series" step (kind "tool") filled in a series: then its facts hold
    the whole range and take precedence over the data agent's own tool results, which hold only the one or
    two periods it fetched itself (8 Dec 2026: "the highest Real GDP since 2019" showed 2019 as the answer)."""
    for s in steps or []:
        if s.get("kind") != "tool" or s.get("status") != "done":
            continue
        out = _obj((s.get("output") or "").strip())
        for ind in (out.get("indicators") if isinstance(out, dict) else None) or []:
            if isinstance(ind, dict) and ind.get("series") and ind.get("values"):
                return True
    return False


def chart_for(run: dict, question: str) -> Optional[dict]:
    """The chart spec for a finished run, or None. From the data tools' results in the traces; when
    those are missing, from the data step's facts (never from the composed answer)."""
    o = run.get("outcome") or {}
    if o.get("fallback") or o.get("verified") is False:
        return None
    points, names = read_tools(o.get("data"))
    from_facts = series_filled(run.get("steps")) or not shape(points)[0]
    if from_facts:
        points, names = read_facts(run.get("steps"))
    ctype, facts, ind = shape(points)
    if not ctype or not wants_chart(question, ctype):
        return None
    entry = catalogue_entry(ind) or {}  # facts keyed by a KAP id find their catalogue row too
    unit = display_unit(entry.get("unit_en"), entry.get("format")) if entry else next((p.unit for p in points if series_id(p.indicator_id) == ind and p.unit), "")
    kap_name = next((n for i, n in sorted(names.items(), key=lambda kv: not kv[0].endswith(".overall")) if series_id(i) == ind), None)
    name = entry.get("name_en") or kap_name or "Indicator"
    # no catalogue row: 2 decimals, as the composer writes them
    spec = build_chart_spec(ctype, facts, name.strip(), unit, entry.get("format") or ("0.00" if from_facts else None))
    if spec:
        spec["source"] = "kap"
    return spec
