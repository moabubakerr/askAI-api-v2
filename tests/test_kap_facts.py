"""The facts panel and sources of KAP answers (app/providers/kap_facts.py), from KAP's tool results.

The tool shapes are the ones captured on the test stand on 7 Dec 2026 (run 7cd363cc): find_indicator
returns KAP's UUID as indicator_id and the cms.… id as external_id, and the value tools take the UUID.
"""
import json

import pytest

from app.providers import kap_chart, kap_facts

EXT = "cms.e4293295fb4346b07ac508dec461c23d.m.overall"
UID = "5b6609ec-177e-430c-9a8d-ac4a109063d9"
FIND = {"tool": "find_indicator", "input": {"text": "inflation"}, "output": [
    {"indicator_id": "ef546fd2-3ea6-4221-a4d8-b9ce9d9942f5", "external_id": "cms.e4293295fb4346b07ac508dec461c23d.a.overall",
     "name_en": "Inflation", "unit": "%", "frequency": "A"},
    {"indicator_id": UID, "external_id": EXT, "name_en": "Inflation", "unit": "%", "frequency": "M"},
]}
MONTHS = [-1.14995, -0.26807, 0.13104, 0.63486, 0.08365, 0.06501, 0.66176, 0.73379, 1.14613, 1.10806, 1.38165, 1.95029]


def value(period, v, target=None):
    prov = {"indicator_id": UID, "external_id": EXT, "indicator_name": "Inflation",
            "period": {"period_type": "month", "period_start": period}, "source": "Haver Analytics"}
    return {"tool": "get_indicator_value", "input": {"indicator_id": UID, "frequency": "M", "period_start": period},
            "output": {"value": str(v), "unit": "%", "target_value": target, "data_quality_warning": False, "provenance": prov}}


def run(tools, steps=(), verified=True, fallback=False):
    return {"id": "r1", "status": "succeeded", "steps": list(steps),
            "outcome": {"verified": verified, "fallback": fallback, "data": {"ready": True, "steps": [{"label": "askai_data_agent", "tools": tools}]}}}


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    rows = {kap_chart.series_id(EXT): {"name_en": "Inflation Rate", "unit_en": "%", "format": "0.00"}}
    monkeypatch.setattr(kap_chart, "catalogue_entry", lambda ind: rows.get(kap_chart.series_id(ind)))


def test_trend_from_value_calls():
    tools = [FIND] + [value(f"2025-{m:02d}-01", v) for m, v in enumerate(MONTHS, 1)]
    facts, cites = kap_facts.facts_for(run(tools))
    assert facts["indicator"] == "Inflation Rate" and facts["unit"] == "%" and facts["n_points"] == 12
    # rounded to the catalogue's format ("0.00"), as the code engine sends figures
    assert facts["series"][0] == {"period_label": "Jan 2025", "actual": "-1.15"}
    assert (facts["first_period"], facts["last_period"], facts["last_value"]) == ("Jan 2025", "Dec 2025", "1.95")
    assert (facts["highest_period"], facts["lowest_period"], facts["lowest_value"]) == ("Dec 2025", "Jan 2025", "-1.15")
    assert cites == [{"indicator": "Inflation Rate", "data_source": "Haver Analytics", "table": "kap", "record_id": "r1:cms.e4293295fb4346b07ac508dec461c23d.m",
                      "period_label": "Jan 2025 – Dec 2025", "country": "Qatar"}]
    # the chart now finds the catalogue row through the external id
    spec = kap_chart.chart_for(run(tools), "Show me the inflation trend over 2025")
    assert spec["title"] == "Inflation Rate" and len(spec["data"]) == 12


def test_rounding_follows_the_catalogue(monkeypatch):
    monkeypatch.setattr(kap_chart, "catalogue_entry", lambda ind: {"name_en": "Inflation Rate", "unit_en": "%", "format": "0.0"})
    tools = [FIND] + [value(f"2025-{m:02d}-01", v) for m, v in ((1, 1.14995), (2, 1.15004))]
    facts, _ = kap_facts.facts_for(run(tools))
    assert [r["actual"] for r in facts["series"]] == ["1.1", "1.2"]
    assert facts["highest_period"] == "Feb 2025"  # decided on the unrounded values


def test_latest_value_with_target():
    facts, cites = kap_facts.facts_for(run([FIND, value("2026-04-01", 2.62, "3")]))
    assert facts == {"indicator": "Inflation Rate", "unit": "%", "period_label": "Apr 2026", "actual": "2.62", "target": "3.00"}
    assert cites[0]["period_label"] == "Apr 2026"


def test_time_series_summary_is_not_read_as_points():
    """get_time_series returns only first/last/min/max: the agent's facts are used instead."""
    summary = {"tool": "get_time_series", "input": {"indicator_id": UID, "period_from": "2025-01-01", "period_to": "2025-12-01"},
               "output": {"chart_id": "x", "point_count": 12, "first": {"value": "-1.14995", "provenance": {"external_id": EXT, "source": "Haver Analytics"}},
                          "last": {"value": "1.95029"}, "direction": "increased"}}
    agent = {"node_id": "a3", "kind": "agent", "label": "askai_data_agent", "status": "done",
             "output": '{"indicators": [{"name": "Inflation", "unit": "%", "values": [{"period": "2025-01-01", "value": -1.14995}, {"period": "2025-12-01", "value": 1.95029}], "source": "Haver Analytics"}], "not_found": null}'}
    facts, cites = kap_facts.facts_for(run([FIND, summary], steps=[agent]))
    assert facts["n_points"] == 2 and facts["indicator"] == "Inflation" and "note" not in facts
    assert cites[0]["data_source"] == "Haver Analytics"


def test_several_indicators_and_not_found():
    gdp = dict(value("2025-01-01", 5.1), input={"indicator_id": "cms.00000000000000000000000000000001.a.overall", "period_start": "2025-01-01", "frequency": "A"})
    gdp["output"] = {"value": "5.1", "unit": "%"}
    agent = {"kind": "agent", "status": "done", "output": '{"indicators": [], "not_found": "No target for GDP."}'}
    facts, cites = kap_facts.facts_for(run([FIND, value("2025-03-01", 0.13104), gdp], steps=[agent]))
    # no catalogue row for the second: 2 decimals, as the composer writes them
    assert [(r["indicator"], r["period_label"], r["actual"]) for r in facts["overview"]] == [("Inflation Rate", "Mar 2025", "0.13"), ("Indicator", "2025", "5.10")]
    assert facts["note"] == "No target for GDP." and len(cites) == 2


def test_nothing_to_show():
    assert kap_facts.facts_for(run([FIND, value("2025-01-01", 1)], fallback=True)) == ({}, [])
    assert kap_facts.facts_for(run([FIND, value("2025-01-01", 1)], verified=False)) == ({}, [])
    unavailable = {"tool": "get_indicator_value", "input": {"indicator_id": UID, "period_start": "2025-01-01"},
                   "output": {"available": False, "limitation": "The source has no value"}}
    agent = {"kind": "agent", "status": "done", "output": '{"indicators": [{"name": "Inflation", "values": []}], "not_found": "No value for 2025."}'}
    assert kap_facts.facts_for(run([FIND, unavailable], steps=[agent])) == ({"note": "No value for 2025."}, [])


def test_trend_from_the_indicator_series_step():
    """Trends: the data agent names the series only; the platform's "Indicator series" step (kind tool)
    hands on the same facts with every value of the range, read from KAP's observations."""
    series = {"external_id": "cms.fc6dccb5e10148bd6a3008dea2389ab1.a.overall", "last_years": 3}
    agent = {"node_id": "a3", "kind": "agent", "label": "askai_data_agent", "status": "done",
             "output": '{"indicators": [{"name": "Real GDP", "unit": "QAR", "values": [], "result": {"kind": "trend", "value": null}, "series": '
                       + json.dumps(series) + '}], "not_found": null}'}
    values = [{"period": f"{y}-01-01", "period_type": "year", "value": v, "flag": None} for y, v in ((2023, "696.697"), (2024, "715.866"), (2025, "736.638"))]
    step = {"node_id": "s1", "kind": "tool", "label": "Indicator series", "status": "done",
            "output": json.dumps({"indicators": [{"name": "Real GDP", "unit": "QAR", "values": values, "result": {"kind": "trend", "value": None},
                                                  "series": series, "source": "NPC"}], "not_found": None})}
    facts, cites = kap_facts.facts_for(run([], steps=[agent, step]))
    assert facts["n_points"] == 3 and (facts["first_period"], facts["last_period"]) == ("2023", "2025")
    assert facts["last_value"] == "736.64" and cites[0]["data_source"] == "NPC"
    assert kap_chart.read_facts([agent, step])[0] and not kap_chart.read_facts([agent])[0]


def test_series_step_wins_over_the_agents_own_points():
    """8 Dec 2026: "What was the highest Real GDP since 2019?" showed one card, 2019 = 671.9, because the
    agent's own value call for 2019 was read before the series step's 2019-2025 range."""
    gdp_uid = "100e9252-65c8-4271-9ec4-6efad34f38e3"
    own = {"tool": "get_indicator_value", "input": {"indicator_id": gdp_uid, "frequency": "A", "period_start": "2019-01-01"},
           "output": {"value": "671.932132", "unit": "QAR"}}
    series = {"external_id": "cms.fc6dccb5e10148bd6a3008dea2389ab1.a.overall", "from": "2019"}
    agent = {"node_id": "a3", "kind": "agent", "label": "askai_data_agent", "status": "done",
             "output": json.dumps({"indicators": [{"name": "Real GDP", "unit": "QAR", "values": [{"period": "2019-01-01", "value": "671.932132"}],
                                                   "result": {"kind": "trend", "value": None}, "series": series}]})}
    years = ((2019, "671.932132"), (2020, "648.027447"), (2021, "658.569862"), (2022, "686.131074"), (2023, "696.697"), (2024, "715.866"), (2025, "736.638"))
    step = {"node_id": "s1", "kind": "tool", "label": "Indicator series", "status": "done",
            "output": json.dumps({"indicators": [{"name": "Real GDP", "unit": "QAR", "series": series, "source": "NPC",
                                                  "values": [{"period": f"{y}-01-01", "value": v} for y, v in years]}]})}
    facts, _ = kap_facts.facts_for(run([own], steps=[agent, step]))
    assert facts["n_points"] == 7 and (facts["highest_period"], facts["highest_value"]) == ("2025", "736.64")
    assert (facts["lowest_period"], facts["lowest_value"]) == ("2020", "648.03")
    # a series step that only passed the facts on (no "series" asked) leaves the tool results in charge
    plain = {**step, "output": agent["output"].replace(', "series": ' + json.dumps(series), "")}
    assert not kap_chart.series_filled([agent, plain]) and kap_chart.series_filled([agent, step])


def test_definition_answer_shows_no_value_card():
    """8 Dec 2026: "What does inflation mean?" repeated the latest value (0.54 %) as a card under the sentence."""
    agent = {"node_id": "a3", "kind": "agent", "label": "askai_data_agent", "status": "done",
             "output": json.dumps({"indicators": [{"name": "Inflation", "unit": "%", "values": [{"period": "2025-01-01", "value": "0.54"}],
                                                   "result": {"kind": "definition", "value": None}}]})}
    facts, cites = kap_facts.facts_for(run([FIND, value("2025-01-01", 0.54)], steps=[agent]))
    assert facts == {} and len(cites) == 1  # the source is still listed
    latest = {**agent, "output": agent["output"].replace('"definition"', '"latest"')}
    assert kap_facts.facts_for(run([FIND, value("2025-01-01", 0.54)], steps=[latest]))[0]  # other answers keep their card


def test_series_facts_use_the_catalogue_unit_with_its_scale(monkeypatch):
    """8 Dec 2026: "736.64 QAR" for Real GDP in billions: the card used the bare unit_en, and series facts
    skipped the catalogue. Facts carrying the external id now find their row; the unit carries the scale."""
    gdp = "cms.fc6dccb5e10148bd6a3008dea2389ab1.a.overall"
    monkeypatch.setattr(kap_chart, "catalogue_entry",
                        lambda ind: {"name_en": "Real GDP", "unit_en": "QAR", "format": "bn0.00"} if kap_chart.series_id(ind) == kap_chart.series_id(gdp) else None)
    series = {"external_id": gdp, "last_years": 2}
    step = {"node_id": "s1", "kind": "tool", "label": "Indicator series", "status": "done",
            "output": json.dumps({"indicators": [{"name": "Real GDP", "unit": "QAR", "external_id": gdp, "series": series,
                                                  "values": [{"period": "2024-01-01", "value": "715.866"}, {"period": "2025-01-01", "value": "736.638"}]}]})}
    facts, _ = kap_facts.facts_for(run([], steps=[step]))
    assert facts["unit"] == "Bn QAR" and facts["last_value"] == "736.64"


def test_did_you_mean_candidates_reach_the_panel():
    """The platform's "Did you mean?" step puts "candidates" into the facts; the frontend shows them as chips
    (facts.candidates) and resends the chosen name. They come through with the figures, and even when the
    answer is a fallback."""
    agent = {"kind": "agent", "status": "done", "output": '{"indicators": [{"name": "Real GDP"}], "candidates": ["Real GDP", "Nominal GDP"]}'}
    facts, _ = kap_facts.facts_for(run([FIND, value("2026-04-01", 2.62)], steps=[agent]))
    assert facts["candidates"] == ["Real GDP", "Nominal GDP"] and facts["actual"] == "2.62"
    assert kap_facts.facts_for(run([FIND, value("2026-04-01", 2.62)], steps=[agent], fallback=True)) == ({"candidates": ["Real GDP", "Nominal GDP"]}, [])
    one = {**agent, "output": '{"indicators": [], "candidates": ["Real GDP"]}'}
    assert "candidates" not in kap_facts.facts_for(run([FIND, value("2026-04-01", 2.62)], steps=[one]))[0]
