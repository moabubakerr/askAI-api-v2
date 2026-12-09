"""The facts panel and the sources of an answer from the KAP engine.

The code engine sends `facts` (the figures its answer was written from) and
`citations` (where each came from) beside the answer, and the frontend renders
them as the panel under the answer and the Sources list. KAP answers sent both
empty, so the panel was blank. They are filled here, in the shapes the frontend
already reads (askai-frontned src/api/types.ts, factsKind), from the same place
the chart is drawn from: the values KAP's tools returned in the run
(outcome.data), and only when those are missing the data agent's own facts.
Never from the composed answer, and nothing is calculated: first, last, highest
and lowest are values picked from the series, not derived ones.

  one value                         latest value  {period_label, actual, target}
  one indicator, 2+ periods         trend         {series, first_*, last_*, highest_*, lowest_*}
  one period, 2+ breakdowns         by country    {rows: [{country, period_label, actual}]}
  anything else (several indicators) overview     {overview: [{indicator, period_label, actual, unit}]}
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from app.compute.formatting import decimals_from_format, display_unit
from app.providers import kap_chart
from app.providers.kap_chart import Point, series_id

log = logging.getLogger(__name__)

COUNTRY = "Qatar"  # SCEAI's indicators are Qatar's unless a breakdown says otherwise


DEFAULT_DECIMALS = 2  # what the composer writes when the catalogue has no format


def _fig(x: Optional[float], decimals: int = DEFAULT_DECIMALS) -> Optional[str]:
    """A figure as the frontend expects it: a string, rounded for display to the catalogue's decimal
    places, as the code engine sends them (the frontend shows figures as they arrive). Display
    rounding only: which value is highest or lowest is decided on the unrounded values."""
    return None if x is None else f"{x:.{decimals}f}"


def data_facts(steps: Optional[list]) -> Optional[dict]:
    """The data facts ({"indicators": [...], "not_found": ...}), parsed; None when no step has them.
    The last step that has them wins: the platform's "Indicator series" step (kind "tool") hands on the
    data agent's facts with a trend's values, sources and not_found filled in."""
    found = None
    for s in steps or []:
        if s.get("kind") not in ("agent", "aggregate", "tool") or s.get("status") != "done":
            continue
        text = (s.get("output") or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            out = json.loads(text)
        except ValueError:
            continue
        if isinstance(out, dict) and isinstance(out.get("indicators"), list):
            found = out
    return found


def sources(data: Optional[dict]) -> dict[str, str]:
    """Indicator id (`cms.…` where known) → the data source its values came from, from the
    provenance KAP's value tools attach to every value."""
    alias = kap_chart.id_aliases(data)
    out: dict[str, str] = {}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            p = x.get("provenance")
            if isinstance(p, dict) and p.get("source"):
                ind = str(p.get("external_id") or alias.get(str(p.get("indicator_id")), "") or p.get("indicator_id") or "")
                if ind:
                    out.setdefault(series_id(ind), str(p["source"]))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for tool, _, res in kap_chart._tool_calls(data):
        if tool in kap_chart.VALUE_TOOLS:
            walk(res)
    return out


def _name_and_unit(group: str, points: list[Point], names: dict[str, str], from_facts: bool) -> tuple[str, str, int]:
    """(name, unit, decimal places) of an indicator: SCEAI's catalogue row where there is one, else KAP's.
    The unit carries the catalogue's scale ("QAR" + format "bn0.0" → "Bn QAR"): the bare unit_en showed
    736.64 QAR for a figure in billions. Facts keyed by a KAP id find their catalogue row too."""
    entry = kap_chart.catalogue_entry(group) or {}
    kap_name = next((n for i, n in sorted(names.items(), key=lambda kv: not kv[0].endswith(".overall")) if series_id(i) == group), None)
    unit = display_unit(entry.get("unit_en"), entry.get("format")) if entry else next((p.unit for p in points if p.unit), "")
    decimals = decimals_from_format(entry.get("format"), default=DEFAULT_DECIMALS)
    return str(entry.get("name_en") or kap_name or "Indicator").strip(), str(unit or ""), decimals


def _label(p: Point) -> str:
    return kap_chart.period_label(p.period, p.freq)


def _country(dim: str) -> str:
    return kap_chart._dim_name(dim) if dim else COUNTRY


def _shape(points: list[Point], name: str, unit: str, dp: int) -> dict:
    """The facts of one indicator, figures rounded to `dp` decimal places."""
    ps = sorted(points, key=lambda p: (p.period, p.dimension))
    periods = {p.period for p in ps}
    dims = {p.dimension for p in ps}
    if len(ps) == 1:
        p = ps[0]
        return {"indicator": name, "unit": unit, "period_label": _label(p), "actual": _fig(p.value, dp), "target": _fig(p.target, dp)}
    if len(dims) == 1 and len(periods) >= 2:
        first, last = ps[0], ps[-1]
        high = max(ps, key=lambda p: p.value)
        low = min(ps, key=lambda p: p.value)
        return {
            "indicator": name, "unit": unit,
            "series": [{"period_label": _label(p), "actual": _fig(p.value, dp)} for p in ps],
            "n_points": len(ps),
            "first_period": _label(first), "first_value": _fig(first.value, dp),
            "last_period": _label(last), "last_value": _fig(last.value, dp),
            "highest_period": _label(high), "highest_value": _fig(high.value, dp),
            "lowest_period": _label(low), "lowest_value": _fig(low.value, dp),
        }
    if len(periods) == 1 and len(dims) >= 2:
        rows = sorted(ps, key=lambda p: -p.value)
        return {"indicator": name, "unit": unit, "rows": [{"country": _country(p.dimension), "period_label": _label(p), "actual": _fig(p.value, dp)} for p in rows],
                "countries_with_no_data": []}
    return {"overview": [{"indicator": f"{name} ({_country(p.dimension)})" if p.dimension else name, "period_label": _label(p),
                          "actual": _fig(p.value, dp), "unit": unit} for p in ps]}


def candidates(agent: dict) -> list[str]:
    """The indicator names the platform's "Did you mean?" step put into the facts (two or more): the question
    could mean any of them. The frontend shows them as chips that resend the name (factsCandidates)."""
    c = agent.get("candidates")
    names = [str(x).strip() for x in c if str(x).strip()] if isinstance(c, list) else []
    return names if len(names) >= 2 else []


def facts_for(run: dict) -> tuple[dict, list[dict]]:
    """(facts, citations) for a finished run; ({}, []) when it has no figures to show."""
    o = run.get("outcome") or {}
    agent = data_facts(run.get("steps")) or {}
    choices = candidates(agent)
    if o.get("fallback") or o.get("verified") is False:
        return ({"candidates": choices} if choices else {}), []
    data = o.get("data")
    points, names = kap_chart.read_tools(data)
    from_facts = kap_chart.series_filled(run.get("steps")) or not points
    if from_facts:
        points, names = kap_chart.read_facts(run.get("steps"))
    facts: dict[str, Any] = {}
    citations: list[dict] = []
    if points:
        groups: dict[str, list[Point]] = {}
        for p in points:
            groups.setdefault(series_id(p.indicator_id), []).append(p)
        found = {g: _name_and_unit(g, ps, names, from_facts) for g, ps in groups.items()}
        if len(groups) == 1:
            (g, ps), = groups.items()
            facts = _shape(ps, *found[g])
        else:
            rows = []
            for g, ps in groups.items():
                name, unit, dp = found[g]
                rows += [{"indicator": name, "period_label": _label(p), "actual": _fig(p.value, dp), "unit": unit}
                         for p in sorted(ps, key=lambda p: (p.period, p.dimension))]
            facts = {"overview": rows}
        src = sources(data)
        agent_src = {str(i.get("name") or ""): str(i.get("source") or "") for i in agent.get("indicators") or [] if isinstance(i, dict)}
        for g, ps in groups.items():
            name = found[g][0]
            ps = sorted(ps, key=lambda p: p.period)
            first, last = _label(ps[0]), _label(ps[-1])
            dims = sorted({p.dimension for p in ps})
            citations.append({
                "indicator": name,
                "data_source": src.get(g) or agent_src.get(name) or next((s for s in agent_src.values() if s), "") or "KAP",
                "table": "kap",
                "record_id": f"{run.get('id')}:{g}",
                "period_label": first if first == last else f"{first} – {last}",
                "country": ", ".join(_country(d) for d in dims),
            })
    if agent.get("not_found"):
        facts["note"] = str(agent["not_found"])
    if is_definition(agent):
        return {}, citations  # the answer explains the indicator and already gives its latest value: no card
    if choices:
        facts["candidates"] = choices
    return facts, citations


def is_definition(agent: dict) -> bool:
    """Whether the data step answered "what does X mean" (every indicator's result kind is "definition")."""
    inds = [i for i in agent.get("indicators") or [] if isinstance(i, dict)]
    return bool(inds) and all(isinstance(i.get("result"), dict) and i["result"].get("kind") == "definition" for i in inds)
