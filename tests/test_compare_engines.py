"""scripts/compare_engines.py: scoring, engine detection and the reports (no server: httpx.MockTransport)."""
import importlib.util
import json
from pathlib import Path

import httpx

_spec = importlib.util.spec_from_file_location("compare_engines", Path(__file__).resolve().parents[1] / "scripts" / "compare_engines.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


def test_score():
    assert ce.groups("three | 3;pension | social insurance") == [["three", "3"], ["pension", "social insurance"]]
    assert ce.score("Inflation was 2.62% in April 2026.", "2.62;April 2026 | 2026-04", "I don't know") == (True, [], [])
    passed, missing, unwanted = ce.score("I don't know the April figure.", "2.62;April 2026", "I don't know")
    assert not passed and missing == ["2.62", "april 2026"] and unwanted == ["i don't know"]
    assert ce.score("", "", "")[0] is False  # an empty answer never passes


def test_answered_by():
    assert ce.answered_by({"facts_payload": {"kap": {"run_id": "r"}}}) == "kap"
    assert ce.answered_by({"facts_payload": {"kap_error": "boom"}}) == "code-fallback"
    assert ce.answered_by({"facts_payload": {"facts": {}}}) == "code"


def _client():
    def handler(req: httpx.Request) -> httpx.Response:
        q = json.loads(req.content)["message"]
        if req.url.host == "kap":
            fp = {"kap": {"run_id": "run-1", "trace_url": "http://console/workflows/w/runs/run-1"}}
            return httpx.Response(200, json={"answer": "Inflation was 2.62% in April 2026." if "inflation" in q else "No idea", "facts_payload": fp, "verified": True})
        if "egypt" in q.lower():
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"answer": "It was 2.62%, for April 2026; Egypt got $7.5 billion.", "facts_payload": {}, "verified": True})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_run_and_compare(tmp_path):
    src = tmp_path / "eval.csv"
    src.write_text(
        "question,expected,must_include,must_not_include,tags\n"
        "What is the latest inflation rate?,x,2.62;April 2026,I don't know,indicators\n"
        "How large is the Egypt package?,x,7.5,I don't know,articles\n",
        encoding="utf-8",
    )
    qs = ce.read_questions([str(src)])
    rows = ce.run_engines([("code", "http://code"), ("kap", "http://kap")], qs, _client(), log=lambda _m: None)
    by = {(r["engine"], r["question"][:10]): r for r in rows}
    assert by[("code", "What is th")]["passed"] and by[("code", "What is th")]["answered_by"] == "code"
    assert by[("code", "How large ")]["error"].startswith("HTTP 500") and not by[("code", "How large ")]["passed"]
    k = by[("kap", "How large ")]
    assert not k["passed"] and k["missing"] == "7.5" and k["answered_by"] == "kap" and k["kap_run_id"] == "run-1"

    code_csv, kap_csv = tmp_path / "code.csv", tmp_path / "kap.csv"
    ce.write_rows(str(code_csv), [r for r in rows if r["engine"] == "code"], ce.REPORT_COLS)
    ce.write_rows(str(kap_csv), [r for r in rows if r["engine"] == "kap"], ce.REPORT_COLS)
    assert ce.main(["compare", str(code_csv), str(kap_csv), "--out", str(tmp_path / "cmp.csv")]) == 0
    back = ce.read_rows(str(code_csv)) + ce.read_rows(str(kap_csv))
    s = {x["engine"]: x for x in ce.summary(back)}
    assert s["code"]["passed"] == 1 and s["code"]["errors"] == 1 and s["kap"]["passed"] == 1 and s["kap"]["answered_by"] == "kap 2"
    _, lines = ce.side_by_side(back)
    assert [x["differs"] for x in lines] == [False, False]  # both pass the first, both fail the second
    log: list[str] = []
    ce.print_report(back, log=log.append)
    assert any("0 of 2 questions" in m for m in log)
