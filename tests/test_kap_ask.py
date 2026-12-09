"""/ask on the KAP engine (app/api/main.py): Oxford and combined answers from KAP workflows."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.core.config import settings
from app.providers import kap_workflow

SCAI_PART = {"step": "v", "label": "Numeric verifier", "kind": "review", "by": ["askai_composer_agent"], "text": "SCEAI: inflation was 2.62% in April 2026."}
OX_PART = {"step": "o", "label": "askai_oxford_agent", "kind": "agent", "by": ["askai_oxford_agent"], "text": "Oxford puts it at 2.4%."}
DATA = {"ready": True, "steps": [{"step": "o", "label": "askai_oxford_agent", "tools": [{"tool": "EconomicData", "input": {}, "output": {}}]}]}


def run_doc(parts, status="succeeded", data=None):
    return {"id": "run-9", "workflow_id": "askai_combined", "status": status,
            "outcome": {"parts": parts, "by": [], "route": [], "checks": [], "verified": True, "fallback": False, "data": data or DATA}}


@pytest.fixture
def env(monkeypatch):
    rec = {"logged": [], "recorded": [], "runs": [], "oxford_direct": 0, "code": 0}
    for k, v in {"ASKAI_ENGINE": "kap", "KAP_PLATFORM_URL": "http://p", "KAP_PLATFORM_API_KEY": "k", "KAP_TENANT_ID": "t", "KAP_WORKFLOW_ID": "askai_ask_ai",
                 "KAP_OXFORD_WORKFLOW_ID": "askai_oxford", "KAP_COMBINED_WORKFLOW_ID": "askai_combined", "KAP_FALLBACK_TO_CODE": True,
                 "FOLLOW_UPS_ENABLED": False}.items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(main.message_log, "log", lambda **kw: rec["logged"].append(kw))
    monkeypatch.setattr(main.conversations, "record", lambda *a, **kw: rec["recorded"].append((a, kw)))
    monkeypatch.setattr(main.conversations, "get_state", lambda sid: {})
    monkeypatch.setattr(main.conversations, "recent_turns", lambda sid: [])
    monkeypatch.setattr(main.oxford, "available", lambda: False)

    def oxford_direct(req, endpoint):
        rec["oxford_direct"] += 1
        return main.SourceAnswer(source="oxford", ok=True, answer="direct", message_id="ox-direct")

    monkeypatch.setattr(main, "_oxford_answer", oxford_direct)

    def code_answer(**kw):
        rec["code"] += 1
        return {"answer": "From code", "facts_payload": {"ok": True}, "session_state": {}}

    monkeypatch.setattr(main, "handle_message", code_answer)
    return rec


def fake_runs(monkeypatch, rec, combined_updates=None, fail=None):
    """run_workflow answers by workflow id; run_combined replays `combined_updates` through on_half's update."""
    def run_workflow(question, *, workflow_id=None, on_update=None, **kw):
        rec["runs"].append(workflow_id or settings.KAP_WORKFLOW_ID)
        if fail and (workflow_id or settings.KAP_WORKFLOW_ID) in fail:
            raise kap_workflow.KapUnavailable(f"{workflow_id} failed")
        if workflow_id == "askai_oxford":
            return run_doc([OX_PART])
        if workflow_id == "askai_combined":
            for r in combined_updates or [run_doc([SCAI_PART, OX_PART])]:
                on_update(r)
            if fail and "combined-late" in fail:
                raise kap_workflow.KapUnavailable("the run failed after SCEAI answered")
            return (combined_updates or [run_doc([SCAI_PART, OX_PART])])[-1]
        return run_doc([SCAI_PART])

    monkeypatch.setattr(kap_workflow, "run_workflow", run_workflow)


def ask(source, **kw):
    return main.ask_endpoint(main.AskRequest(message="What is the latest inflation rate?", session_id="s1", source=source), _Req(kw.get("accept", "")))


class _Req:
    def __init__(self, accept):
        self.headers = {"accept": accept}


def test_oxford_through_its_workflow(env, monkeypatch):
    fake_runs(monkeypatch, env)
    r = ask("oxford")
    assert env["runs"] == ["askai_oxford"] and r.oxford.ok and r.oxford.answer == "Oxford puts it at 2.4%."
    assert r.oxford.verified is False and r.oxford.tools_used == ["EconomicData"] and r.oxford.facts_payload["kap"]["run_id"] == "run-9"
    assert env["logged"][0]["engine_name"] == "kap" and env["logged"][0]["kap_run_id"] == "run-9"
    # as before KAP: an Oxford-only answer joins the transcript, the session's slots unchanged
    assert [a[2] for a, _ in env["recorded"]] == ["Oxford puts it at 2.4%."]


def test_oxford_falls_back_to_direct(env, monkeypatch):
    fake_runs(monkeypatch, env, fail={"askai_oxford"})
    with pytest.raises(main.HTTPException) as exc:  # KAP failed and Oxford is not configured here: /ask's 502
        ask("oxford")
    assert exc.value.status_code == 502 and "askai_oxford failed" in exc.value.detail["message"]
    monkeypatch.setattr(main.oxford, "available", lambda: True)
    assert ask("oxford").oxford.answer == "direct" and env["oxford_direct"] == 1


def test_combined_is_one_run_split_in_two(env, monkeypatch):
    fake_runs(monkeypatch, env)
    r = ask("combined")
    assert env["runs"] == ["askai_combined"]
    assert r.scai.ok and r.scai.answer == SCAI_PART["text"] and r.scai.verified is True
    assert r.scai.facts_payload["kap"]["answered_by"] == ["askai_composer_agent"]  # SCEAI's half only, not Oxford's agent
    assert r.oxford.ok and r.oxford.answer == OX_PART["text"] and r.oxford.verified is False
    # both panels can link to the one run (the frontend's "Open the run in KAP")
    assert r.oxford.facts_payload["kap"]["run_id"] == "run-9" and r.oxford.facts_payload["kap"]["answered_by"] == ["askai_oxford_agent"]
    assert r.scai.facts_payload["kap"]["run_id"] == "run-9"
    assert "## SCEAI" in r.answer and "## Oxford Economics" in r.answer
    # SCEAI's half is the conversation's turn; both halves are logged against the one run
    assert len(env["recorded"]) == 1 and env["recorded"][0][1]["message_id"] == r.scai.message_id
    assert sorted(x["endpoint"] for x in env["logged"]) == ["ask:combined-oxford", "ask:combined-scai"]
    assert {x["kap_run_id"] for x in env["logged"]} == {"run-9"}


def test_combined_greeting_has_no_oxford_panel(env, monkeypatch):
    """The combined workflow skips the Oxford step for a greeting (edge "except a5"): the half is marked
    skipped, so the frontend hides the panel, and the joined answer has no Oxford part."""
    greeting = {**run_doc([SCAI_PART]), "steps": [{"kind": "agent", "label": "Oxford_Economics_Connector", "status": "skipped"}]}
    fake_runs(monkeypatch, env, combined_updates=[greeting])
    r = ask("combined")
    assert r.scai.ok and r.oxford.ok is False and r.oxford.skipped is True
    assert "Oxford" not in r.answer and r.answer.startswith("## SCEAI")


def test_combined_streams_each_half_when_ready(env, monkeypatch):
    early = run_doc([SCAI_PART], status="running")
    fake_runs(monkeypatch, env, combined_updates=[early, early, run_doc([SCAI_PART, OX_PART])])
    with TestClient(main.app) as c:
        body = c.post("/ask", json={"message": "Q?", "session_id": "s1", "source": "combined"}, headers={"accept": "text/event-stream"}).text
    events = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("event: ")]
    assert [e for e in events if e != "stage"] == ["scai", "oxford", "answer"]  # SCEAI's half before Oxford's, each once
    answer = json.loads(body.split("event: answer\ndata: ")[1].split("\n")[0])
    assert answer["scai"]["ok"] and answer["oxford"]["ok"]


def test_combined_failure_fills_the_missing_half(env, monkeypatch):
    early = run_doc([SCAI_PART], status="running")
    fake_runs(monkeypatch, env, combined_updates=[early], fail={"combined-late"})
    r = ask("combined")
    # SCEAI came from the combined run (recorded once); Oxford: not configured directly, no KAP Oxford answer either
    assert r.scai.ok and r.scai.answer == SCAI_PART["text"] and len(env["recorded"]) == 1
    assert env["runs"] == ["askai_combined", "askai_oxford"] and r.oxford.ok and r.oxford.answer == OX_PART["text"]
    # no combined workflow: SCEAI's workflow and Oxford's side by side
    monkeypatch.setattr(settings, "KAP_COMBINED_WORKFLOW_ID", "")
    env["runs"].clear()
    r = ask("combined")
    assert sorted(env["runs"]) == ["askai_ask_ai", "askai_oxford"] and r.scai.ok and r.oxford.ok
