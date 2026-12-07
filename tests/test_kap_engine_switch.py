"""/chat's engine switch (app/api/main.py _answer): KAP when it answers, the code engine when it cannot."""
import pytest

from app.api import main
from app.core.config import settings
from app.providers import kap_workflow


@pytest.fixture
def engines(monkeypatch):
    calls = {"kap": [], "code": []}

    def kap_answer(question, **kw):
        calls["kap"].append((question, kw))
        if calls.get("kap_fails"):
            raise kap_workflow.KapUnavailable("The workflow run failed: Router: no path")
        return {"answer": "From KAP", "answer_for_history": "From KAP", "facts_payload": {"ok": True, "kap": {"run_id": "run-1"}},
                "session_state": {}, "turn_slots": {}, "language": "en", "readable": False}

    def code_answer(**kw):
        calls["code"].append(kw)
        return {"answer": "From code", "facts_payload": {"ok": True, "facts": {}}, "session_state": {}}

    monkeypatch.setattr(kap_workflow, "answer", kap_answer)
    monkeypatch.setattr(main, "handle_message", code_answer)
    monkeypatch.setattr(settings, "KAP_FALLBACK_TO_CODE", True)
    return calls


def ask(text="What is the latest inflation rate?"):
    return main._answer(main.ChatRequest(message=text, session_id="s-switch"), "m-1")


def test_code_engine_by_default(engines, monkeypatch):
    monkeypatch.setattr(settings, "ASKAI_ENGINE", "code")
    r = ask()
    assert r["answer"] == "From code" and r["engine"] == "code" and not engines["kap"]


def test_kap_engine(engines, monkeypatch):
    monkeypatch.setattr(settings, "ASKAI_ENGINE", "kap")
    r = ask()
    assert r["answer"] == "From KAP" and r["engine"] == "kap" and not engines["code"]
    question, kw = engines["kap"][0]
    assert question == "What is the latest inflation rate?" and kw["session_id"] == "s-switch" and kw["message_id"] == "m-1"


def test_kap_failure_falls_back_to_code(engines, monkeypatch):
    monkeypatch.setattr(settings, "ASKAI_ENGINE", "kap")
    engines["kap_fails"] = True
    r = ask()
    assert r["answer"] == "From code" and r["engine"] == "code-fallback"
    assert r["facts_payload"]["kap_error"] == "The workflow run failed: Router: no path"
    monkeypatch.setattr(settings, "KAP_FALLBACK_TO_CODE", False)
    with pytest.raises(kap_workflow.KapUnavailable):
        ask()
