"""Charts for KAP answers (app/providers/kap_chart.py): from the tool results, never from the text."""
import pytest

from app.providers import kap_chart

IND = "cms.72c12e80da0c58cd81c3b7ec98b82bb0.m.overall"
FIND = {"tool": "find_indicator", "input": {"text": "inflation"}, "output": [{"indicator_id": IND, "name_en": "Inflation (KAP name)"}]}


def value(period, v, ind=IND, dim=""):
    return {"tool": "get_indicator_value", "input": {"indicator_id": ind, "frequency": ind.split(".")[2].upper(), "period_start": period, "dimension": dim},
            "output": {"value": str(v), "unit": "%", "target_value": "3"}}


def run(tools, verified=True, fallback=False, extra_steps=()):
    steps = [{"step": "d", "label": "askai_data_agent", "ready": True, "tools": tools}, *extra_steps]
    return {"id": "r1", "status": "succeeded", "outcome": {"verified": verified, "fallback": fallback, "data": {"ready": True, "steps": steps}}}


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    rows = {kap_chart.series_id(IND): {"name_en": "Inflation Rate", "unit_en": "%", "format": "0.00"}}
    monkeypatch.setattr(kap_chart, "catalogue_entry", lambda ind: rows.get(ind))


def test_ids_and_periods():
    assert kap_chart.detail_id(IND) == "72c12e80-da0c-58cd-81c3-b7ec98b82bb0"
    assert kap_chart.detail_id("5456bc3f") is None
    assert kap_chart.series_id("cms.72c12e80da0c58cd81c3b7ec98b82bb0.a.qatar") == "cms.72c12e80da0c58cd81c3b7ec98b82bb0.a"
    assert kap_chart.detail_id("cms.72c12e80da0c58cd81c3b7ec98b82bb0.a") == "72c12e80-da0c-58cd-81c3-b7ec98b82bb0"
    assert [kap_chart.period_label("2026-04-01", f) for f in "mqa"] == ["Apr 2026", "Q2 2026", "2026"]
    assert [kap_chart._iso(x) for x in ("2026-04", "2026Q2", "Q3 2025", "2024", "April")] == ["2026-04-01", "2026-04-01", "2025-07-01", "2024-01-01", None]


def test_trend_from_value_calls():
    tools = [FIND, value("2026-03-01", 2.9), value("2026-01-01", 3.1), value("2026-02-01", 3.0), value("2026-03-01", 2.9)]
    spec = kap_chart.chart_for(run(tools), "How has inflation been trending this year?")
    assert spec["chart_type"] == "line" and spec["title"] == "Inflation Rate" and spec["unit"] == "%" and spec["decimal_places"] == 2
    assert spec["data"] == [{"period_label": "Jan 2026", "actual": 3.1}, {"period_label": "Feb 2026", "actual": 3.0}, {"period_label": "Mar 2026", "actual": 2.9}]
    assert spec["source"] == "kap"


def test_time_series_tool_and_unknown_indicator():
    other = "cms.00000000000000000000000000000001.a.overall"
    ts = {"tool": "get_time_series", "input": '{"indicator_id": "%s"}' % other,
          "output": '{"series": [{"period": "2022", "value": 1}, {"period": "2023", "value": "2.5"}, {"period": "2024", "value": 3}]}'}
    spec = kap_chart.chart_for(run([ts, {"tool": "find_indicator", "output": [{"indicator_id": other, "name_en": "Real GDP"}]}]), "Show GDP over the years")
    assert spec["chart_type"] == "line" and spec["title"] == "Real GDP" and spec["decimal_places"] == 1  # no catalogue row: KAP's name, default rounding
    assert [d["period_label"] for d in spec["data"]] == ["2022", "2023", "2024"]


def test_query_rows():
    rows = [{"indicator_id": IND, "period": f"2025-{m:02d}-01", "value": v, "unit": "%"} for m, v in ((1, -1.1), (2, -0.4), (3, 0.5))]
    q = {"tool": "query_indicators", "input": {"indicator_id": IND, "frequency": "M"}, "output": {"rows": rows}}
    spec = kap_chart.chart_for(run([q]), "Show me the inflation trend over 2025")
    assert spec["chart_type"] == "line" and [d["period_label"] for d in spec["data"]] == ["Jan 2025", "Feb 2025", "Mar 2025"]


def test_comparisons():
    two = run([value("2025-04-01", 2.1), value("2026-04-01", 2.62)])
    spec = kap_chart.chart_for(two, "Plot inflation in April 2025 against April 2026")
    assert spec["chart_type"] == "bar" and [d["period_label"] for d in spec["data"]] == ["Apr 2025", "Apr 2026"]
    assert kap_chart.chart_for(two, "Inflation in April 2025 vs April 2026?") is None  # not asked for, not a trend
    gcc = "cms.72c12e80da0c58cd81c3b7ec98b82bb0.a.{}"
    tools = [value("2025-01-01", v, gcc.format(c), c) for c, v in (("qatar", 2.0), ("saudi_arabia", 3.0))]
    spec = kap_chart.chart_for(run(tools), "Chart inflation across Qatar and Saudi Arabia in 2025")
    assert spec["chart_type"] == "bar" and spec["x_field"] == "country" and [d["country"] for d in spec["data"]] == ["Saudi Arabia", "Qatar"]


def test_no_chart():
    trend = [value(f"2026-0{m}-01", m) for m in (1, 2, 3)]
    q = "Show the inflation trend"
    assert kap_chart.chart_for(run([value("2026-04-01", 2.62)]), "Chart the latest inflation rate") is None  # one value
    assert kap_chart.chart_for(run(trend, verified=False), q) is None  # the check rejected the numbers
    assert kap_chart.chart_for(run(trend, fallback=True), q) is None
    oxford = {"tool": "EconomicData", "input": {}, "output": {"series": [{"period": "2024", "value": 1}, {"period": "2025", "value": 2}, {"period": "2026", "value": 3}]}}
    assert kap_chart.chart_for(run([oxford]), q) is None  # Oxford's figures are not charted
    assert kap_chart.chart_for({"outcome": {}}, q) is None  # no data
