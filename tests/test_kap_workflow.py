"""The KAP answer engine (app/providers/kap_workflow.py) against a fake platform API."""
import json

import httpx
import pytest

from app.core.config import settings
from app.providers import kap_workflow as kw

TENANT = "71b6c98a-7f7a-4a8b-ab31-132c85bdc88b"
RUNS = f"/api/t/{TENANT}/workflow-runs"


@pytest.fixture(autouse=True)
def kap_settings(monkeypatch):
    for k, v in {"ASKAI_ENGINE": "kap", "KAP_PLATFORM_URL": "http://platform", "KAP_PLATFORM_API_KEY": "k1", "KAP_TENANT_ID": TENANT,
                 "KAP_WORKFLOW_ID": "askai_combined", "KAP_WORKFLOW_VERSION": "", "KAP_TIMEOUT_S": 5.0, "KAP_POLL_S": 0.1,
                 "KAP_HISTORY_TURNS": 2, "KAP_CONSOLE_URL": "https://console/p/askai/"}.items():
        monkeypatch.setattr(settings, k, v)


def step(nid, kind, label, status):
    return {"node_id": nid, "kind": kind, "label": label, "status": status, "note": None}


ROUTER_DONE = [step("in", "entry", "Request", "done"), step("r", "router", "Router", "done"), step("d", "agent", "askai_data_agent", "running"),
               step("c", "agent", "askai_composer_agent", "pending"), step("v", "review", "Numeric verifier", "pending"), step("out", "output", "Answer", "pending")]
ALL_DONE = [{**s, "status": "done"} for s in ROUTER_DONE]
OUTCOME = {"parts": [{"step": "v", "label": "Numeric verifier", "kind": "review", "by": ["askai_composer_agent"], "text": "Inflation in April 2026 was 2.62%."}],
           "by": ["askai_composer_agent"], "route": [{"step": "r", "label": "Router", "to": ["askai_data_agent"]}],
           "checks": [{"step": "v", "label": "Numeric verifier", "passed": True, "note": "ok"}], "verified": True, "fallback": False}


def run_doc(status, steps, outcome=None, answer=None, error=None):
    return {"id": "run-1", "workflow_id": "askai_combined", "version": "v2", "status": status, "answer": answer, "error": error,
            "steps": steps, "outcome": outcome or {"parts": [], "by": [], "route": [], "checks": [], "verified": None, "fallback": False}}


class Platform:
    """Answers POST with the first document, then each GET with the next."""

    def __init__(self, docs, start_status=201):
        self.docs, self.start_status, self.requests = list(docs), start_status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "POST" and request.url.path.endswith("/cancel"):
            return httpx.Response(200, json=self.docs[-1])
        if request.method == "POST":
            if self.start_status >= 400:
                return httpx.Response(self.start_status, json={"type": "workflow_invalid", "message": "The workflow cannot run: no path."})
            return httpx.Response(201, json=self.docs.pop(0))
        return httpx.Response(200, json=self.docs.pop(0) if len(self.docs) > 1 else self.docs[0])


def client_for(platform, clock=None):
    http = httpx.Client(base_url="http://platform", transport=httpx.MockTransport(platform), headers={"Authorization": "Bearer k1"})
    t = {"now": 0.0}

    def sleep(s):
        t["now"] += s

    return kw.KapWorkflowClient(http, sleep=sleep, clock=clock or (lambda: t["now"]))


HISTORY = [{"user": "Hello", "assistant": "Hi, I am ASK AI."}, {"user": "What was inflation in March 2026?", "assistant": "It was 2.5%."},
           {"user": "And in April?", "assistant": "2.62%."}]


def test_answer_from_a_run():
    platform = Platform([run_doc("queued", ROUTER_DONE[:1] + [{**s, "status": "pending"} for s in ROUTER_DONE[1:]]), run_doc("running", ROUTER_DONE),
                         run_doc("succeeded", ALL_DONE, OUTCOME, answer="Inflation in April 2026 was 2.62%.")])
    stages = []
    result = kw.answer("What is the latest inflation rate?", session_id="s-1", message_id="m-1", history=HISTORY, session_state={"turn_index": 3},
                       language="en", progress=lambda name, detail: stages.append((name, detail.get("step"))), client=client_for(platform))

    body = json.loads(platform.requests[0].content)
    assert platform.requests[0].url.path == RUNS and platform.requests[0].headers["Authorization"] == "Bearer k1"
    assert body["workflow_id"] == "askai_combined" and body["trigger"] == "app" and body["input"] == "What is the latest inflation rate?"
    assert body["meta"] == {"source": "askai", "session_id": "s-1", "message_id": "m-1"} and "version" not in body
    assert body["context"] == "User: What was inflation in March 2026?\nAssistant: It was 2.5%.\nUser: And in April?\nAssistant: 2.62%."  # last 2 turns

    assert result["answer"] == "Inflation in April 2026 was 2.62%." and result["session_state"] == {"turn_index": 3} and result["readable"] is False
    kap = result["facts_payload"]["kap"]
    assert result["facts_payload"]["ok"] is True and "_verifier_rejected_numbers" not in result["facts_payload"]
    assert kap["run_id"] == "run-1" and kap["trace_url"] == "https://console/p/askai/workflows/askai_combined?run=run-1&v=v2"  # Run history, opened on this run
    assert kap["route"] == ["askai_data_agent"] and kap["verified"] is True and kap["parts"] == [{"source": "SCEAI", "step": "Numeric verifier", "by": ["askai_composer_agent"]}]
    # each step announced once, as the pipeline's stage names
    assert stages == [("understanding", None), ("routed", "Router"), ("retrieving", "askai_data_agent"), ("composing", "askai_composer_agent"), ("verifying", "Numeric verifier")]


def test_chart_from_the_run_data(monkeypatch):
    from app.providers import kap_chart
    monkeypatch.setattr(kap_chart, "catalogue_entry", lambda ind: None)
    monkeypatch.setattr(settings, "KAP_DATA_WAIT_S", 2.0)
    ind = "cms.72c12e80da0c58cd81c3b7ec98b82bb0.m.overall"
    tools = [{"tool": "get_indicator_value", "input": {"indicator_id": ind, "period_start": f"2026-0{m}-01"}, "output": {"value": v, "unit": "%"}}
             for m, v in ((1, 3.1), (2, 3.0), (3, 2.9))]
    done = run_doc("succeeded", ALL_DONE, OUTCOME, answer="x")
    pending = {**done, "outcome": {**OUTCOME, "data": {"ready": False, "steps": []}}}
    ready = {**done, "outcome": {**OUTCOME, "data": {"ready": True, "steps": [{"step": "d", "label": "askai_data_agent", "tools": tools}]}}}
    platform = Platform([done, done, pending, ready])
    result = kw.answer("How has inflation been trending?", session_id="s", message_id="m", history=[], session_state={}, client=client_for(platform))
    gets = [r for r in platform.requests if r.method == "GET"]
    assert [r.url.params.get("include") for r in gets] == ["data", "data", "data"]  # finished at once: its data, until the trace is ready
    chart = result["facts_payload"]["chart"]
    assert chart["chart_type"] == "line" and [d["actual"] for d in chart["data"]] == [3.1, 3.0, 2.9]
    # data never ready: the answer comes without a chart, after KAP_DATA_WAIT_S
    platform = Platform([done, done, pending])
    result = kw.answer("How has inflation been trending?", session_id="s", message_id="m", history=[], session_state={}, client=client_for(platform))
    assert result["answer"] == "Inflation in April 2026 was 2.62%." and "chart" not in result["facts_payload"]


def test_follow_up_step_is_not_answer_text():
    """Captured on the stand (7 Dec): Ask AI's Answer step takes the verifier and the follow-up agent."""
    verifier = {"step": "v1", "label": "Numeric verifier", "kind": "review", "by": ["askai_composer_agent_"],
                "text": "I could not confirm the inflation trend for every month in 2025 from SCEAI's approved data."}
    follow = {"step": "f", "label": "askai_followup_agent", "kind": "agent", "by": ["askai_followup_agent"], "text": '{"follow_ups": []}'}
    run = run_doc("succeeded", ALL_DONE, {**OUTCOME, "parts": [verifier, follow], "by": ["askai_composer_agent_", "askai_followup_agent"]})
    r = kw.to_result(run, "Show me the inflation trend over 2025", {}, "en")
    assert r["answer"] == verifier["text"] and r["kap_follow_ups"] == []
    assert r["facts_payload"]["kap"]["answered_by"] == ["askai_composer_agent_"] and len(r["facts_payload"]["kap"]["parts"]) == 1
    # every agent the run went through, for the frontend's KAP trace line
    assert r["facts_payload"]["kap"]["agents"] == ["askai_data_agent", "askai_composer_agent"]
    follow["text"] = '```json\n{"follow_ups": ["Inflation in 2024", "Latest inflation rate"]}\n```'
    assert kw.to_result(run, "q", {}, "en")["kap_follow_ups"] == ["Inflation in 2024", "Latest inflation rate"]
    from app.api import main
    assert main._follow_ups(main.ChatRequest(message="q", session_id="s"), {"kap_follow_ups": ["a", "b", "c", "d"]}) == ["a", "b", "c"]
    # no follow-up step: the key is absent and Ask AI's own follow-up logic decides
    assert "kap_follow_ups" not in kw.to_result(run_doc("succeeded", ALL_DONE, OUTCOME, answer="x"), "q", {}, "en")


def test_reader_step_is_kept_beside_the_answer():
    """The Reader Agent ("Read this for me") retells the checked answer as {"reading": ...}: not answer text."""
    reader = {"step": "rd", "label": "Reader_Agent", "kind": "agent", "by": ["Reader_Agent"], "text": '```json\n{"reading": "Prices rose a little: 2.62% in April 2026."}\n```'}
    run = run_doc("succeeded", ALL_DONE, {**OUTCOME, "parts": [OUTCOME["parts"][0], reader], "by": ["askai_composer_agent", "Reader_Agent"]})
    r = kw.to_result(run, "q", {}, "en")
    assert r["answer"] == "Inflation in April 2026 was 2.62%."
    assert r["facts_payload"]["kap"]["reading"] == "Prices rose a little: 2.62% in April 2026."
    assert r["readable"] is True and r["kap_reading"] == "Prices rose a little: 2.62% in April 2026."  # "Read this for me" is offered
    assert r["facts_payload"]["kap"]["answered_by"] == ["askai_composer_agent"] and len(r["facts_payload"]["kap"]["parts"]) == 1
    assert "reading" not in kw.to_result(run_doc("succeeded", ALL_DONE, OUTCOME, answer="x"), "q", {}, "en")["facts_payload"]["kap"]


def test_two_parts_are_shown_under_their_sources():
    outcome = {**OUTCOME, "parts": [OUTCOME["parts"][0], {"step": "o", "label": "askai_oxford_agent", "kind": "agent", "by": ["askai_oxford_agent"],
                                                          "text": "Oxford Economics puts inflation at 2.4%."}]}
    run = run_doc("succeeded", ALL_DONE, outcome, answer="### Numeric verifier\n...\n\n### askai_oxford_agent\n...")
    assert kw.render_answer(run) == "**SCEAI**\n\nInflation in April 2026 was 2.62%.\n\n**Oxford Economics**\n\nOxford Economics puts inflation at 2.4%."


def test_fallback_and_failed_check_are_recorded_as_such():
    outcome = {"parts": [{"step": "nc", "label": "Not confirmed", "kind": "fallback", "by": ["Not confirmed"], "text": "ASK AI could not confirm this."}],
               "by": ["Not confirmed"], "route": [], "checks": [{"step": "v", "label": "Numeric verifier", "passed": False, "note": "4.71 is not in the results"}],
               "verified": False, "fallback": True}
    result = kw.to_result(run_doc("succeeded", ALL_DONE, outcome, answer="ASK AI could not confirm this."), "q", {}, "en")
    p = result["facts_payload"]
    assert p["ok"] is False and p["_verifier_rejected_numbers"] == ["4.71 is not in the results"] and result["answer"] == "ASK AI could not confirm this."


def test_failures_raise_kap_unavailable(monkeypatch):
    with pytest.raises(kw.KapUnavailable, match="refused the request \\(422\\): The workflow cannot run"):
        kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, client=client_for(Platform([run_doc("queued", [])], start_status=422)))
    with pytest.raises(kw.KapUnavailable, match="run failed: Router: no path"):
        kw.answer("q", session_id="s", message_id="m", history=[], session_state={},
                  client=client_for(Platform([run_doc("queued", []), run_doc("failed", ALL_DONE, error="Router: no path")])))
    # too slow: cancelled, then refused
    slow = Platform([run_doc("queued", []), run_doc("running", ROUTER_DONE)])
    with pytest.raises(kw.KapUnavailable, match="within 5 s"):
        kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, client=client_for(slow))
    assert slow.requests[-1].url.path == f"{RUNS}/run-1/cancel"

    def down(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(kw.KapUnavailable, match="could not be reached"):
        kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, client=client_for(down))
    monkeypatch.setattr(settings, "KAP_PLATFORM_API_KEY", "")
    with pytest.raises(kw.KapUnavailable, match="not configured"):
        kw.answer("q", session_id="s", message_id="m", history=[], session_state={})


def test_switch_and_helpers(monkeypatch):
    assert kw.enabled()
    monkeypatch.setattr(settings, "ASKAI_ENGINE", "code")
    assert not kw.enabled()
    assert kw.render_history(HISTORY, 0) == "" and kw.render_history(None) == ""
    assert kw.stage_of({"kind": "output"}) is None and kw.stage_of({"kind": "agent", "label": "askai_oxford_agent"}) == "retrieving"
    monkeypatch.setattr(settings, "KAP_CONSOLE_URL", "")
    assert kw.trace_url({"id": "r"}) is None
    monkeypatch.setattr(settings, "KAP_WORKFLOW_VERSION", "v3")
    platform = Platform([run_doc("queued", []), run_doc("succeeded", ALL_DONE, OUTCOME, answer="x")])
    kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, client=client_for(platform))
    assert json.loads(platform.requests[0].content)["version"] == "v3"


def test_an_oxford_fallback_does_not_hide_the_sceai_half():
    """Oxford's MCP server was down (8 Dec 2026): the combined workflow now answers "Oxford unavailable" from a
    fallback step. That fallback belongs to the Oxford half; SCEAI's facts and chart stay."""
    from app.providers.kap_workflow import half_of
    run = {"id": "r1", "status": "succeeded", "outcome": {"fallback": True, "verified": True, "parts": [
        {"step": "v1", "label": "SCEAI", "kind": "review", "by": ["askai_composer_agent"], "text": "Real GDP was 736.64 Bn QAR in 2025."},
        {"step": "f4", "label": "Oxford unavailable", "kind": "fallback", "by": ["Oxford unavailable"], "text": "Oxford Economics' data could not be reached just now."},
    ]}}
    sceai, oxford = half_of(run, "SCEAI")["outcome"], half_of(run, "Oxford Economics")["outcome"]
    assert sceai["fallback"] is False and [p["step"] for p in sceai["parts"]] == ["v1"]
    assert oxford["fallback"] is True and [p["step"] for p in oxford["parts"]] == ["f4"]


READER_PART = {"step": "rd", "label": "Reader_Agent", "kind": "agent", "by": ["Reader_Agent"], "text": '{"reading": "Prices rose a little."}'}


def test_sceai_half_keeps_its_reading():
    """"Read this for me" was not offered on a combined answer (10 Dec 2026): the half dropped the Reader's part."""
    run = {"id": "r1", "status": "succeeded", "outcome": {"fallback": False, "verified": True, "parts": [
        {"step": "v1", "label": "SCEAI", "kind": "review", "by": ["Composer_Agent"], "text": "Real GDP was 736.64 Bn QAR in 2025."},
        READER_PART,
        {"step": "ox", "label": "Oxford_Economics_Connector", "kind": "agent", "by": ["Oxford_Economics_Connector"], "text": "Oxford says 2.4%."},
    ]}}
    sceai = kw.half_of(run, "SCEAI")
    assert [p["step"] for p in sceai["outcome"]["parts"]] == ["v1", "rd"] and sceai["outcome"]["by"] == ["Composer_Agent"]
    r = kw.result_of(sceai, "q", {}, "en")
    assert r["answer"] == "Real GDP was 736.64 Bn QAR in 2025." and r["readable"] is True and r["kap_reading"] == "Prices rose a little."
    assert [p["step"] for p in kw.half_of(run, "Oxford Economics")["outcome"]["parts"]] == ["ox"]


def test_sceai_half_waits_for_the_reader_step(monkeypatch):
    """The SCEAI half is reported once its Reader step has finished, so the reading is in it."""
    monkeypatch.setattr(settings, "KAP_COMBINED_WORKFLOW_ID", "askai_combined")
    monkeypatch.setattr(settings, "KAP_STREAM", False)
    steps = ROUTER_DONE + [step("rd", "agent", "Reader_Agent", "pending"), step("ox", "agent", "Oxford_Economics_Connector", "running")]
    sceai = {"step": "v", "label": "Numeric verifier", "kind": "review", "by": ["askai_composer_agent"], "text": "Inflation was 2.62%."}
    early = run_doc("running", steps, {**OUTCOME, "parts": [sceai]})
    reader_done = run_doc("running", [{**s, "status": "done"} if s["node_id"] == "rd" else s for s in steps], {**OUTCOME, "parts": [sceai, READER_PART]})
    final = run_doc("succeeded", [{**s, "status": "done"} for s in steps], {**OUTCOME, "parts": [sceai, READER_PART, {"step": "ox", "label": "Oxford_Economics_Connector", "kind": "agent", "by": ["Oxford_Economics_Connector"], "text": "2.4%."}], "data": {"ready": True}})
    halves = []
    kw.run_combined("q", session_id="s", message_id="m", history=[], on_half=lambda src, run: halves.append((src, [p["step"] for p in run["outcome"]["parts"]])),
                    client=client_for(Platform([early, early, reader_done, final])))
    assert halves == [("SCEAI", ["v", "rd", "ox"]), ("Oxford Economics", ["v", "rd", "ox"])]
    assert kw.side_steps_pending(early, "SCEAI") and not kw.side_steps_pending(early, "Oxford Economics") and not kw.side_steps_pending(final, "SCEAI")


def test_feedback_is_forwarded_to_the_kap_run():
    """A user's rating also goes to the platform, which attaches it to the run that wrote the answer."""
    seen = []

    def platform(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(201 if seen[-1][2]["message_id"] == "m-1" else 404, json={"id": "f-1"} if seen[-1][2]["message_id"] == "m-1" else {"message": "No workflow run for this message."})

    client = kw.KapWorkflowClient(client=httpx.Client(transport=httpx.MockTransport(platform), base_url="http://platform"))
    assert kw.send_feedback("m-1", 2, "Wrong period.", client=client) is True
    method, path, body = seen[0]
    assert method == "POST" and path.endswith("/workflow-runs/feedback")
    assert body == {"message_id": "m-1", "rating": 2, "comment": "Wrong period.", "source": "askai"}
    # an answer from another engine has no run: logged, never raised
    assert kw.send_feedback("m-2", 5, None, client=client) is False


def test_the_composers_words_are_relayed_while_it_writes():
    """The platform publishes the composer's words (GET …/events); they reach the frontend as the same
    `delta` and `replace` events the code engine sends. The follow-up step's text is not answer text."""
    sse = "\n\n".join([
        'event: run\ndata: {"status": "running"}',
        'event: step\ndata: {"step": "c", "label": "askai_composer_agent", "status": "running"}',
        'event: delta\ndata: {"step": "c", "label": "askai_composer_agent", "text": "Inflation rose 0.5% "}',
        'event: replace\ndata: {"step": "c", "label": "askai_composer_agent"}',
        'event: delta\ndata: {"step": "c", "label": "askai_composer_agent", "text": "Inflation in April "}',
        'event: delta\ndata: {"step": "f", "label": "askai_followup_agent", "text": "{\\"follow_ups\\": []}"}',
        'event: delta\ndata: {"step": "c", "label": "askai_composer_agent", "text": "2026 was 2.62%."}',
        'event: end\ndata: {"status": "succeeded"}',
    ]) + "\n\n"
    docs = [run_doc("queued", []), run_doc("running", ROUTER_DONE), run_doc("succeeded", ALL_DONE, OUTCOME, answer="Inflation in April 2026 was 2.62%.")]
    seen = []

    def platform(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/events"):
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if request.method == "POST":
            return httpx.Response(201, json=docs.pop(0))
        return httpx.Response(200, json=docs.pop(0) if len(docs) > 1 else docs[0])

    events = []
    result = kw.answer("What is the latest inflation rate?", session_id="s", message_id="m", history=[], session_state={},
                       progress=lambda name, detail: events.append((name, detail.get("text") or detail.get("reason"))), client=client_for(platform))
    assert result["answer"] == "Inflation in April 2026 was 2.62%."
    assert [r.url.path for r in seen if r.url.path.endswith("/events")] == [f"{RUNS}/run-1/events"]
    own = [e for e in events if e[0] in ("delta", "replace")]
    assert own == [("delta", "Inflation rose 0.5% "), ("replace", "rewrite"), ("delta", "Inflation in April "), ("delta", "2026 was 2.62%.")]
    assert ("composing", None) in events  # the stages still come from the polled run
    # no streaming without a progress callback, nor when switched off; a refused stream costs nothing
    seen.clear()
    docs[:] = [run_doc("queued", []), run_doc("succeeded", ALL_DONE, OUTCOME, answer="x")]
    kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, client=client_for(platform))
    assert not any(r.url.path.endswith("/events") for r in seen)


def test_live_events_are_optional(monkeypatch):
    monkeypatch.setattr(settings, "KAP_STREAM", False)
    seen = []

    def platform(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.method == "POST":
            return httpx.Response(201, json=run_doc("queued", []))
        return httpx.Response(200, json=run_doc("succeeded", ALL_DONE, OUTCOME, answer="x"))

    kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, progress=lambda n, d: None, client=client_for(platform))
    assert not any(p.endswith("/events") for p in seen)
    monkeypatch.setattr(settings, "KAP_STREAM", True)
    events = []

    def refusing(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events"):
            return httpx.Response(404, json={"message": "no"})
        if request.method == "POST":
            return httpx.Response(201, json=run_doc("queued", []))
        return httpx.Response(200, json=run_doc("succeeded", ALL_DONE, OUTCOME, answer="x"))

    r = kw.answer("q", session_id="s", message_id="m", history=[], session_state={}, progress=lambda n, d: events.append(n), client=client_for(refusing))
    assert r["answer"] == "Inflation in April 2026 was 2.62%." and "delta" not in events
