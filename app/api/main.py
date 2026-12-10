"""
FastAPI gateway — v2, wired to the deterministic pipeline (app/core/graph_v2.py).

Conversation history and the resolved-slot state both live server-side, keyed
by session_id, in app/core/conversation.py. Callers send a session_id and
nothing else; they are not required to replay the transcript on every request.
Single-process and in-memory — see that module before running more than one
replica.
"""
import json
import logging
import queue
import threading
import time
import uuid

from concurrent.futures import ThreadPoolExecutor

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Literal, Optional

from app.core.graph_v2 import handle_message
from app.core.config import settings
from app.agents.followup_agent import should_suggest, suggest_follow_ups
from app.providers import oxford
from app.providers import kap_workflow
from app.core.reading import read_message
from app.core.conversation import conversations
from app.core.messages import detect_language
from app.db import feedback as feedback_store
from app.db import message_log
from app.api.admin import router as admin_router
from app.api.admin_auth import warn_if_default_password

log = logging.getLogger(__name__)

app = FastAPI(title="SCEAI Economic Data Assistant", version="2.0.0")
app.include_router(admin_router)
# Says so on every startup if the placeholder password is still in place.
warn_if_default_password()


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    # Optional override. Normally left unset: the server keeps the transcript
    # itself, and a caller that sends nothing still gets working follow-ups.
    # Supplying it replaces the stored history for this one request, which is
    # useful for replaying a conversation the server has since evicted.
    conversation_context: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    # Identifies THIS answer, so a rating can name what it is about. Generated
    # per response and recorded with the turn, which is how /feedback can store
    # the question and answer alongside the score.
    message_id: str = ""
    facts_payload: dict
    chart: Optional[dict] = None
    verified: bool = True
    # True only when the answer actually contains readings — a value measured
    # at a period. The frontend shows "Read this for me" on this flag alone:
    # offering it on a greeting, a refusal, a definition or a catalogue listing
    # gives the user a button that reveals nothing they were not already shown.
    readable: bool = False
    # Up to three questions the reader might ask next. Empty whenever they
    # would not help — render nothing then, not an empty "You might ask" box.
    follow_ups: list[str] = []


@app.get("/health")
def health():
    return {"status": "ok"}


class ReadResponse(BaseModel):
    """Same readings as /chat, split by who wrote each piece of text.

    council_analysis is SCEAI's, verbatim. narration is generated. They are
    separate fields rather than one rendered string precisely so the frontend
    cannot blur them and a reader can always tell which is which.
    """
    ok: bool
    readable: bool = False              # same meaning as on /chat
    message_id: str = ""                # KAP engine: the answer this reading retells
    message: Optional[str] = None       # only when ok is false
    headline: Optional[dict] = None     # single-reading answers only
    one_liner: Optional[str] = None
    council_analysis: list = []
    evidence: list = []
    narration: Optional[str] = None
    disclaimer: Optional[str] = None
    chart: Optional[dict] = None
    facts_payload: dict = {}
    verified: bool = True


def _language_of(message: str) -> str:
    """What language the ANSWER will be in, which is decided by the question's
    script. Recorded so the dashboard can show the two halves of the product
    separately — an Arabic failure rate hidden inside an overall average is how
    "the Arabic commentary is in English" went unnoticed."""
    return detect_language(message)


def _context_for(req: ChatRequest) -> str:
    """Server-kept transcript, unless the caller explicitly supplied one."""
    if req.conversation_context:
        return req.conversation_context
    return conversations.render_context(req.session_id)


@app.post("/read", response_model=ReadResponse)
def read_endpoint(req: ChatRequest):
    """"Read this for me" — the readings formatted for a person, rather than as
    one paragraph of prose. Takes the same request as /chat."""
    started = time.perf_counter()
    if kap_workflow.enabled():
        return _kap_read(req)
    result = read_message(
        user_message=req.message,
        conversation_context=_context_for(req),
        session_state=conversations.get_state(req.session_id),
        history=conversations.recent_turns(req.session_id),
    )

    message_id = str(uuid.uuid4())
    answer_text = result.get("narration") or result.get("message") or ""
    conversations.record(req.session_id, req.message, answer_text,
                          result["session_state"], message_id=message_id,
                          slots=result.get("turn_slots"),
                          language=result.get("language"))
    message_log.log(message_id=message_id, session_id=req.session_id, endpoint="read",
                     question=req.message, answer=answer_text,
                     payload=result.get("facts_payload") or {},
                     language=_language_of(req.message),
                     readable=result.get("readable"),
                     latency_ms=int((time.perf_counter() - started) * 1000))
    # turn_slots and language are for the conversation store, not the caller —
    # excluded explicitly rather than relying on the model to drop unknown keys.
    internal = {"session_state", "turn_slots", "language"}
    return ReadResponse(**{k: v for k, v in result.items() if k not in internal})


READ_DISCLAIMER = {"en": "Generated from the checked answer above, in plain language. Not Council analysis.",
                   "ar": "صياغة مبسّطة مولَّدة من الإجابة المدقَّقة أعلاه، وليست تحليلاً من المجلس."}


def _kap_read(req: ChatRequest) -> ReadResponse:
    """"Read this for me" on the KAP engine: the workflow's Reader Agent already retold the checked answer
    when the question was answered (kap_workflow.reading_of), and the turn kept it. No second run: the
    reading is served from the turn, with the run it came from. The code engine's reading view (headline,
    evidence, Council analysis) is built on that engine's facts and is not used here."""
    turn = conversations.find_reading(req.session_id, req.message)
    if not turn:
        return ReadResponse(ok=False, readable=False,
                            message="No plain-language reading was kept for this answer. Ask the question again to get one.")
    language = "ar" if _language_of(req.message) == "ar" else "en"
    return ReadResponse(ok=True, readable=True, message_id=turn.get("message_id") or None, headline=None, one_liner=None,
                        council_analysis=[], evidence=[], narration=turn["reading"], disclaimer=READ_DISCLAIMER[language],
                        facts_payload={"kap": {"message_id": turn.get("message_id")}}, verified=True)


def _run_chat(req: ChatRequest, progress=None, endpoint: str = "chat") -> tuple[dict, str, int]:
    """One chat turn, including the logging and the conversation record.

    Shared by both shapes of /chat so they cannot drift: a streamed answer must
    be the same answer, recorded the same way, with the same message_id. The
    only difference is when the caller hears about it.

    `endpoint` is what gets logged. It was hardcoded to "chat" for both, which
    meant that once a frontend moved to streaming there was no way to see the
    change — adoption, latency and failure rate for the two would sit in one
    undifferentiated bucket in /admin/stats.
    """
    started = time.perf_counter()
    message_id = str(uuid.uuid4())
    result = _answer(req, message_id, progress)
    # The answer WITHOUT its sources footer. The store feeds both the router's
    # transcript and the Composer's history, and neither needs the block — it is
    # rendered deterministically every turn, and shown to the Composer as an
    # example of a previous answer it copied, writing its own footer beside the
    # real one.
    conversations.record(req.session_id, req.message,
                          result.get("answer_for_history") or result["answer"],
                          result["session_state"], message_id=message_id,
                          slots=result.get("turn_slots"),
                          language=result.get("language"), reading=result.get("kap_reading"))
    latency_ms = int((time.perf_counter() - started) * 1000)
    message_log.log(message_id=message_id, session_id=req.session_id, endpoint=endpoint,
                     question=req.message, answer=result["answer"],
                     payload=result["facts_payload"],
                     language=_language_of(req.message),
                     readable=result.get("readable", False),
                     latency_ms=latency_ms,
                     engine_name=result.get("engine", "code"),
                     kap_run_id=((result.get("facts_payload") or {}).get("kap") or {}).get("run_id"))
    return result, message_id, latency_ms


def _answer(req: ChatRequest, message_id: str, progress=None) -> dict:
    """The answer to one turn, from the engine ASKAI_ENGINE names.

    "kap": the KAP workflow (app/providers/kap_workflow.py), which records the
    run step by step for the KAP console. If KAP cannot answer and
    KAP_FALLBACK_TO_CODE is on, the code engine answers instead; the result says
    which engine did ("engine": "kap" | "code" | "code-fallback") and, for a
    fallback, why — so the admin log shows every question KAP missed.
    """
    kap_error = None
    if kap_workflow.enabled():
        try:
            result = kap_workflow.answer(
                req.message, session_id=req.session_id, message_id=message_id,
                history=conversations.recent_turns(req.session_id),
                session_state=conversations.get_state(req.session_id),
                language=_language_of(req.message), progress=progress)
            result["engine"] = "kap"
            return result
        except kap_workflow.KapUnavailable as exc:
            if not settings.KAP_FALLBACK_TO_CODE:
                raise
            kap_error = str(exc)
            log.warning("KAP engine could not answer; the code engine answers instead: %s", exc)
    result = handle_message(
        user_message=req.message,
        conversation_context=_context_for(req),
        session_state=conversations.get_state(req.session_id),
        history=conversations.recent_turns(req.session_id),
        progress=progress,
    )
    result["engine"] = "code-fallback" if kap_error else "code"
    if kap_error:
        result["facts_payload"] = {**(result.get("facts_payload") or {}), "kap_error": kap_error}
    return result


def _follow_ups(req: ChatRequest, result: dict) -> list[str]:
    """Suggested next questions for this answer, or [] when none would help.

    Never raises: a failure here costs the reader the suggestions, not the
    answer they asked for.
    """
    if not settings.FOLLOW_UPS_ENABLED:
        return []
    if "kap_follow_ups" in result:  # the KAP workflow's own follow-up step suggested these (or none)
        return list(result["kap_follow_ups"])[:3]
    slots = result.get("turn_slots") or {}
    if not should_suggest(result.get("facts_payload") or {}, slots.get("computation")):
        return []
    try:
        return suggest_follow_ups(
            req.message, result.get("answer_for_history") or result.get("answer") or "",
            language=result.get("language") or _language_of(req.message),
            history=conversations.recent_turns(req.session_id), subject=slots)
    except Exception:  # noqa: BLE001 — see docstring
        return []


def _chat_body(result: dict, message_id: str) -> dict:
    """The response body, built once so the streamed and plain forms are equal.

    Two code paths assembling the same six fields is how they end up disagreeing
    about a seventh.
    """
    payload = result["facts_payload"]
    return {
        "answer": result["answer"],
        "message_id": message_id,
        "facts_payload": payload,
        "chart": payload.get("chart"),
        "verified": "_verifier_rejected_numbers" not in payload,
        "readable": result.get("readable", False),
    }


def _wants_stream(request: Request) -> bool:
    """Whether this caller asked for progress events rather than a JSON body.

    Content negotiation rather than a second URL. The two used to be separate
    endpoints, which gave every caller a choice it mostly should not have to
    make and gave the frontend two integrations to keep in step. What actually
    differs between them is the media type the caller can handle, which is what
    Accept is for.
    """
    return "text/event-stream" in (request.headers.get("accept") or "").lower()


@app.post("/chat", response_model=None)
def chat_endpoint(req: ChatRequest, request: Request):
    """One turn of the conversation, in whichever form the caller can read.

    Send `Accept: text/event-stream` and the reply is Server-Sent Events: a
    `stage` event for each step of the pipeline as it starts, then one `answer`
    event carrying the same body the JSON form returns. Send anything else — or
    nothing — and it is that JSON body, with an ordinary HTTP status code.

    The distinction matters for callers that are not people. A stream commits to
    200 before the work begins, so a failure can only arrive as an `error`
    event; a monitor or a test harness watching status codes would read an
    outage as success. Those callers send no Accept header and keep their status
    codes. A browser with a person waiting sends one and gets the progress.

    The answer text itself arrives as `delta` events between `composing` and
    `verifying`. The code engine releases it line by line, each line gated on
    its figures (app/compute/streaming.py). The KAP engine relays the composer's
    words as the platform publishes them (app/providers/kap_workflow.py,
    KAP_STREAM); its numeric check runs on the whole text afterwards, so a
    draft it rejects is withdrawn with a `replace` event and the corrected text
    follows, in further deltas and in `answer`. The `answer` event is always
    the final text: a client that ignores deltas is still right.
    """
    if not _wants_stream(request):
        result, message_id, _ = _run_chat(req)
        return ChatResponse(**_chat_body(result, message_id),
                            follow_ups=_follow_ups(req, result))

    events: "queue.Queue[Optional[dict]]" = queue.Queue()

    # The pipeline announces everything through one callback; the event name it
    # gets on the wire is decided here. "delta" and "replace" are about the
    # ANSWER and are their own SSE events, so a client can handle them without
    # string-matching inside a generic stage event.
    _OWN_EVENT = {"delta", "replace"}

    def emit(name: str, detail: dict) -> None:
        if name in _OWN_EVENT:
            events.put({"event": name, "data": dict(detail or {})})
        else:
            events.put({"event": "stage", "data": {"stage": name, **(detail or {})}})

    def work() -> None:
        try:
            result, message_id, _ = _run_chat(req, progress=emit, endpoint="chat-stream")
            events.put({"event": "answer", "data": _chat_body(result, message_id)})
            # AFTER the answer, as its own event: suggestions cost a model call,
            # and the reader should not wait for them to see what they asked.
            follow_ups = _follow_ups(req, result)
            if follow_ups:
                events.put({"event": "follow_ups",
                            "data": {"message_id": message_id, "follow_ups": follow_ups}})
        except Exception as exc:  # noqa: BLE001 — reported to the caller, see below
            # The stream has already returned 200, so an exception here cannot
            # become an HTTP error code. It is sent as an event instead: a
            # connection that simply stops tells the frontend nothing it can
            # distinguish from a network failure.
            events.put({"event": "error", "data": {"message": str(exc)}})
        finally:
            events.put(None)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                break
            yield f"event: {item['event']}\ndata: {json.dumps(item['data'], default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        # nginx buffers proxied responses by default, which holds every event
        # until the response completes and turns this endpoint back into /chat
        # with extra steps.
        "X-Accel-Buffering": "no",
    })


# --------------------------------------------------------------------------
# /ask — the same question, put to a chosen answerer.
# --------------------------------------------------------------------------

class AskRequest(ChatRequest):
    """A /chat request plus who should answer it."""
    source: Literal["scai", "oxford", "combined"] = "scai"
    # Which Oxford tool to use. "auto" reads the question: analytical wording
    # ("why", "outlook", "risks") goes to their research tool, everything else
    # to their data tool. "both" is a deliberate choice, not a default — each
    # tool call is a separate ~20s round-trip to the vendor.
    oxford_mode: Literal["auto", "data", "analysis", "both"] = "auto"


class SourceAnswer(BaseModel):
    """One answerer's attempt, successful or not.

    A failure is a field on this object rather than an HTTP error, because in
    the combined case the other half may well have succeeded and a 502 would
    throw away a good answer to report a bad one.
    """
    source: str
    ok: bool
    answer: str = ""
    error: Optional[str] = None
    latency_ms: int = 0
    message_id: str = ""
    # NEVER true for Oxford. `verified` in this product means "every figure in
    # this text was checked against the rows the pipeline retrieved". Oxford's
    # answer is prose they composed over data we do not hold, so there is
    # nothing to check it against — the honest value is false, not "assumed
    # fine because it came from a reputable vendor".
    #
    # False here is a LABEL, never a filter. Oxford's answer is shown exactly
    # as they sent it, including a figure that looks wrong; this flag is how
    # the reader is told which of the two answers carries our guarantee. The
    # fix for a bad Oxford number is a conversation with Oxford, not a quiet
    # edit on the way to the screen.
    verified: bool = False
    readable: bool = False
    # The workflow left this house out on purpose (Oxford is not asked a greeting): nothing to show,
    # not an error. The frontend hides the panel; the combined text has no part for it.
    skipped: bool = False
    facts_payload: dict = {}
    chart: Optional[dict] = None
    # Oxford only: which of their two tools produced the text above.
    tools_used: list = []
    # SCEAI only: suggested next questions, as on /chat. Oxford gets none —
    # a suggestion is a promise SCEAI's pipeline can answer it.
    follow_ups: list[str] = []


class AskResponse(BaseModel):
    """Both halves, kept apart.

    `answer` is a rendered convenience for a caller that has one text area to
    fill. The attributed per-source blocks are the real payload, and a
    comparison UI should render those rather than split `answer` back apart.

    Combined answers are deliberately NOT merged into one voice. Blending an
    Oxford figure into SCEAI's prose would launder an unverifiable number into
    the one place in this product that promises every number is sourced, and a
    reader would have no way to tell which house said what.
    """
    source: str
    message_id: str = ""
    answer: str
    scai: Optional[SourceAnswer] = None
    oxford: Optional[SourceAnswer] = None


def _scai_run(req: AskRequest, endpoint: str, progress=None) -> tuple[SourceAnswer, Optional[dict]]:
    """SCEAI's half, plus the raw result the follow-up suggestions are built from."""
    try:
        result, message_id, latency_ms = _run_chat(req, progress=progress, endpoint=endpoint)
    except Exception as exc:  # noqa: BLE001 — one half failing is reportable, not fatal
        return SourceAnswer(source="scai", ok=False, error=str(exc)), None
    body = _chat_body(result, message_id)
    return SourceAnswer(source="scai", ok=True, latency_ms=latency_ms, **body), result


def _scai_answer(req: AskRequest, endpoint: str, progress=None) -> SourceAnswer:
    part, result = _scai_run(req, endpoint, progress=progress)
    if result is not None:
        part.follow_ups = _follow_ups(req, result)
    return part


def _oxford_answer(req: AskRequest, endpoint: str) -> SourceAnswer:
    started = time.perf_counter()
    message_id = str(uuid.uuid4())
    language = _language_of(req.message)
    try:
        result = oxford.ask(req.message, language=language,
                            session_id=req.session_id, mode=req.oxford_mode)
    except oxford.OxfordError as exc:
        return SourceAnswer(source="oxford", ok=False, error=str(exc),
                            latency_ms=int((time.perf_counter() - started) * 1000))
    latency_ms = int((time.perf_counter() - started) * 1000)
    # Logged like any other turn so /admin/stats can compare the two sources on
    # latency and volume — which is the question a trial of this exists to
    # answer. The sentinel is what makes the `verified` column false; there is
    # no payload for the verifier to have checked.
    message_log.log(message_id=message_id, session_id=req.session_id, endpoint=endpoint,
                     question=req.message, answer=result["answer"],
                     payload={"_verifier_rejected_numbers":
                              "n/a - composed by Oxford Economics, not from our data"},
                     language=language, readable=False, latency_ms=latency_ms)
    return SourceAnswer(source="oxford", ok=True, answer=result["answer"],
                        latency_ms=latency_ms, message_id=message_id,
                        tools_used=result["tools_used"])


# ---- /ask on the KAP engine --------------------------------------------------
# source=scai already goes through KAP: it is a /chat turn (_run_chat → _answer).
# source=oxford and source=combined go through their own KAP workflows when those
# are configured, so every /ask question is a traced run in the KAP console too.

def _kap_on(workflow_id: str) -> bool:
    return bool(workflow_id) and kap_workflow.enabled() and kap_workflow.configured()


def _kap_ask(req: AskRequest) -> bool:
    """Whether KAP answers this request's Oxford side (its own workflow, or the combined one)."""
    if req.source == "oxford":
        return _kap_on(settings.KAP_OXFORD_WORKFLOW_ID)
    if req.source == "combined":
        return _kap_on(settings.KAP_COMBINED_WORKFLOW_ID) or _kap_on(settings.KAP_OXFORD_WORKFLOW_ID)
    return False


def _oxford_half(req: AskRequest, endpoint: str, progress=None) -> SourceAnswer:
    """Oxford's answer: through its KAP workflow when there is one, else from Oxford directly."""
    if _kap_on(settings.KAP_OXFORD_WORKFLOW_ID):
        return _kap_oxford(req, endpoint, progress=progress)
    return _oxford_answer(req, endpoint)


def _oxford_source(run: dict, message_id: str, latency_ms: int) -> SourceAnswer:
    """Oxford's part of a KAP run. verified stays False: Oxford's figures are not checked (see SourceAnswer).
    facts_payload.kap says which run it was, so the panel can link to the run like SCEAI's."""
    return SourceAnswer(source="oxford", ok=True, answer=kap_workflow.render_answer(run), latency_ms=latency_ms,
                        message_id=message_id, tools_used=kap_workflow.oxford_tools(run), facts_payload={"kap": kap_workflow.kap_ref(run)})


def _log_oxford(req: AskRequest, part: SourceAnswer, endpoint: str, run_id: Optional[str]) -> None:
    message_log.log(message_id=part.message_id, session_id=req.session_id, endpoint=endpoint,
                     question=req.message, answer=part.answer,
                     payload={"_verifier_rejected_numbers": "n/a - composed by Oxford Economics, not from our data"},
                     language=_language_of(req.message), readable=False, latency_ms=part.latency_ms,
                     engine_name="kap" if run_id else "oxford", kap_run_id=run_id)


def _kap_oxford(req: AskRequest, endpoint: str, progress=None) -> SourceAnswer:
    """source=oxford through KAP_OXFORD_WORKFLOW_ID. If KAP cannot answer: Oxford directly
    (KAP_FALLBACK_TO_CODE and Oxford configured here), else the failure."""
    started = time.perf_counter()
    message_id = str(uuid.uuid4())
    try:
        run = kap_workflow.run_workflow(req.message, session_id=req.session_id, message_id=message_id,
                                        history=conversations.recent_turns(req.session_id),
                                        workflow_id=settings.KAP_OXFORD_WORKFLOW_ID, progress=progress)
    except kap_workflow.KapUnavailable as exc:
        if settings.KAP_FALLBACK_TO_CODE and oxford.available():
            log.warning("KAP Oxford workflow could not answer; Oxford is asked directly: %s", exc)
            return _oxford_answer(req, endpoint)
        return SourceAnswer(source="oxford", ok=False, error=str(exc), latency_ms=int((time.perf_counter() - started) * 1000))
    part = _oxford_source(run, message_id, int((time.perf_counter() - started) * 1000))
    _log_oxford(req, part, endpoint, run.get("id"))
    return part


def _kap_combined(req: AskRequest, endpoint: str, progress=None, on_half=None) -> tuple[SourceAnswer, SourceAnswer, Optional[dict]]:
    """source=combined as one run of KAP_COMBINED_WORKFLOW_ID: one trace for the question, its answer
    split into SCEAI's half and Oxford's. on_half(name, SourceAnswer) hears each half when its branch
    has answered. Returns (scai, oxford, SCEAI's result for the follow-ups).

    Recorded as the code engine's combined answer is: SCEAI's half is the conversation's turn and a
    logged message; Oxford's half is logged only, never written into the transcript."""
    started = time.perf_counter()
    scai_id, ox_id = str(uuid.uuid4()), str(uuid.uuid4())
    language = _language_of(req.message)
    state = conversations.get_state(req.session_id)
    halves: dict = {}
    scai_result: dict = {}

    def ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    def got(source: str, run: dict) -> None:
        if source == "SCEAI":
            scai_result.update(kap_workflow.result_of(kap_workflow.half_of(run, "SCEAI"), req.message, state, language))
            halves["scai"] = SourceAnswer(source="scai", ok=True, latency_ms=ms(), **_chat_body(scai_result, scai_id))
        else:
            halves["oxford"] = _oxford_source(kap_workflow.half_of(run, source), ox_id, ms())
        if on_half:
            on_half("scai" if source == "SCEAI" else "oxford", halves["scai" if source == "SCEAI" else "oxford"])

    run: dict = {}
    try:
        run = kap_workflow.run_combined(req.message, session_id=req.session_id, message_id=scai_id,
                                        history=conversations.recent_turns(req.session_id), on_half=got, progress=progress)
        run_id, error = run.get("id"), None
    except kap_workflow.KapUnavailable as exc:
        run_id, error = None, str(exc)
        log.warning("KAP combined workflow could not answer: %s", exc)

    if error and settings.KAP_FALLBACK_TO_CODE:
        # The halves KAP did not deliver, answered as without the combined workflow.
        if "scai" not in halves:
            part, result = _scai_run(req, f"{endpoint}-scai", progress=progress)
            halves["scai"] = part
            scai_result.update(result or {})
            if on_half:
                on_half("scai", part)
        if "oxford" not in halves:
            can = oxford.available() or _kap_on(settings.KAP_OXFORD_WORKFLOW_ID)
            halves["oxford"] = _oxford_half(req, f"{endpoint}-oxford") if can else SourceAnswer(source="oxford", ok=False, error=error)
            if on_half:
                on_half("oxford", halves["oxford"])

    for name, missing in (("scai", "SCEAI"), ("oxford", "Oxford Economics")):
        if name not in halves:
            # the Oxford agent step ("Oxford_Economics_Connector"; askai_oxford_agent before 9 Dec 2026) skipped: a greeting
            skipped = name == "oxford" and not error and any(s.get("kind") == "agent" and "oxford" in (s.get("label") or "").lower() and s.get("status") == "skipped"
                                                            for s in (run or {}).get("steps") or [])
            # skipped: not a failure to show; the panel stays hidden and the answer has no Oxford part
            halves[name] = SourceAnswer(source=name, ok=False, latency_ms=ms(), skipped=skipped, error=(
                "Oxford Economics answers questions about the economy, not greetings." if skipped else None) or
                                        error or f"The workflow's answer has no {missing} part.")
            if on_half:
                on_half(name, halves[name])

    # Only the halves this run produced: a fallback half recorded itself (_run_chat, _oxford_answer).
    if halves["scai"].ok and halves["scai"].message_id == scai_id:
        conversations.record(req.session_id, req.message, scai_result.get("answer_for_history") or scai_result["answer"],
                              scai_result["session_state"], message_id=scai_id, slots=scai_result.get("turn_slots"), language=language,
                              reading=scai_result.get("kap_reading"))
        message_log.log(message_id=scai_id, session_id=req.session_id, endpoint=f"{endpoint}-scai", question=req.message,
                         answer=scai_result["answer"], payload=scai_result["facts_payload"], language=language,
                         readable=scai_result.get("readable", False), latency_ms=halves["scai"].latency_ms, engine_name="kap", kap_run_id=run_id)
    if halves["oxford"].ok and halves["oxford"].message_id == ox_id:
        _log_oxford(req, halves["oxford"], f"{endpoint}-oxford", run_id)
    return halves["scai"], halves["oxford"], (scai_result if halves["scai"].ok else None)


def _combined_text(scai: SourceAnswer, ox: SourceAnswer) -> str:
    """The two answers under their own names.

    Attribution is in the body, not only in the JSON keys, so that a frontend
    which renders `answer` as-is still tells the reader who said what.
    """
    blocks = []
    for part, title in ((scai, "SCEAI"), (ox, "Oxford Economics")):
        if part.skipped:
            continue
        body = part.answer if part.ok else f"_No answer: {part.error}_"
        blocks.append(f"## {title}\n\n{body}")
    return "\n\n---\n\n".join(blocks)


def _ask_response(req: AskRequest, scai: Optional[SourceAnswer],
                  ox: Optional[SourceAnswer]) -> AskResponse:
    """The final /ask body from whichever halves were asked for.

    Shared by the JSON and streamed forms, so a streamed answer is the same
    answer, recorded the same way. Raises HTTPException for the cases the JSON
    form reports as 502; the streamed form turns that into an `error` event.
    """
    if req.source == "scai":
        return AskResponse(source="scai", message_id=scai.message_id,
                           answer=scai.answer, scai=scai)

    if req.source == "oxford":
        if not ox.ok:
            raise HTTPException(status_code=502, detail={"ok": False, "message": ox.error})
        # Recorded with the session's state UNCHANGED. The transcript grows so
        # a later turn can see what was asked, but Oxford's answer resolves
        # none of our slots — writing it in as though it had would leave the
        # next SCEAI question inheriting an indicator nothing on our side ever
        # looked up.
        conversations.record(req.session_id, req.message, ox.answer,
                              conversations.get_state(req.session_id),
                              message_id=ox.message_id, language=_language_of(req.message))
        return AskResponse(source="oxford", message_id=ox.message_id,
                           answer=ox.answer, oxford=ox)

    if not scai.ok and not ox.ok:
        raise HTTPException(status_code=502, detail={
            "ok": False,
            "message": f"Neither source answered. SCEAI: {scai.error} Oxford: {ox.error}",
        })
    # The SCEAI turn is already recorded by _run_chat, including the slot state
    # this turn resolved. Oxford's text is deliberately not appended to that
    # transcript: the next follow-up is resolved against our own pipeline's
    # history, and two answers to one question in it makes "compare it to last
    # year" ambiguous about which answer "it" came from.
    return AskResponse(source="combined",
                       message_id=scai.message_id or ox.message_id,
                       answer=_combined_text(scai, ox), scai=scai, oxford=ox)


def _ask_stream(req: AskRequest) -> StreamingResponse:
    """/ask as Server-Sent Events: each half the moment it is ready.

    The point is `combined`. SCEAI usually answers in a few seconds and Oxford
    in ~20, and the JSON form holds SCEAI's answer back until Oxford's arrives.
    Here each half is its own event — `scai` or `oxford`, carrying that half's
    SourceAnswer — in whichever order they finish, then one `answer` event
    with the same body the JSON form returns. SCEAI's suggested next questions
    follow its `scai` event as a `follow_ups` event, when there are any.

    SCEAI's pipeline events (`stage`, `delta`, `replace`) are forwarded exactly
    as /chat streams them, so a frontend that already renders a /chat stream
    renders SCEAI's panel here with the same code. Oxford has no progress to
    report: its call is one request that either returns or times out.
    """
    events: "queue.Queue[Optional[dict]]" = queue.Queue()
    _OWN_EVENT = {"delta", "replace"}

    def emit(name: str, detail: dict) -> None:
        if name in _OWN_EVENT:
            events.put({"event": name, "data": dict(detail or {})})
        else:
            events.put({"event": "stage", "data": {"stage": name, **(detail or {})}})

    # Each job returns (SourceAnswer, result-or-None). SCEAI's result is kept so
    # its follow-up suggestions can be worked out AFTER its answer is on screen.
    jobs = {}
    kap_combined = req.source == "combined" and _kap_on(settings.KAP_COMBINED_WORKFLOW_ID)
    if req.source in ("scai", "combined") and not kap_combined:
        jobs["scai"] = lambda: _scai_run(req, f"ask:{req.source}-scai-stream", progress=emit)
    if req.source in ("oxford", "combined") and not kap_combined:
        # Oxford's KAP stages are not forwarded beside SCEAI's: two pipelines in one progress display would interleave.
        jobs["oxford"] = lambda: (_oxford_half(req, f"ask:{req.source}-oxford-stream",
                                               progress=emit if req.source == "oxford" else None), None)

    parts: dict = {}

    def combined_run() -> None:
        """One KAP run for both halves; each half's event goes out when its branch has answered."""
        def half(name: str, part: SourceAnswer) -> None:
            parts[name] = part
            events.put({"event": name, "data": part.model_dump()})
        try:
            _, _, result = _kap_combined(req, "ask:combined-stream", progress=emit, on_half=half)
        except Exception as exc:  # noqa: BLE001 — the stream must end with an answer or an error
            for name in ("scai", "oxford"):
                if name not in parts:
                    half(name, SourceAnswer(source=name, ok=False, error=str(exc)))
            return
        if result is not None and parts.get("scai") and parts["scai"].ok:
            parts["scai"].follow_ups = _follow_ups(req, result)
            if parts["scai"].follow_ups:
                events.put({"event": "follow_ups", "data": {"source": "scai", "message_id": parts["scai"].message_id,
                                                            "follow_ups": parts["scai"].follow_ups}})

    def run(name: str) -> None:
        result = None
        try:
            parts[name], result = jobs[name]()
        except Exception as exc:  # noqa: BLE001 — both helpers catch, but a half must never hang the stream
            parts[name] = SourceAnswer(source=name, ok=False, error=str(exc))
        events.put({"event": name, "data": parts[name].model_dump()})
        if result is not None:
            parts[name].follow_ups = _follow_ups(req, result)
            if parts[name].follow_ups:
                events.put({"event": "follow_ups",
                            "data": {"source": name, "message_id": parts[name].message_id,
                                     "follow_ups": parts[name].follow_ups}})

    def finish() -> None:
        workers = [threading.Thread(target=run, args=(n,), daemon=True) for n in jobs]
        if kap_combined:
            workers.append(threading.Thread(target=combined_run, daemon=True))
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        try:
            body = _ask_response(req, parts.get("scai"), parts.get("oxford"))
            events.put({"event": "answer", "data": body.model_dump()})
        except HTTPException as exc:
            events.put({"event": "error", "data": {"message": exc.detail.get("message")}})
        except Exception as exc:  # noqa: BLE001 — the stream has already returned 200
            events.put({"event": "error", "data": {"message": str(exc)}})
        finally:
            events.put(None)

    threading.Thread(target=finish, daemon=True).start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                break
            yield f"event: {item['event']}\ndata: {json.dumps(item['data'], default=str)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.post("/ask", response_model=None)
def ask_endpoint(req: AskRequest, request: Request):
    """One question, answered by SCEAI, by Oxford Economics, or by both.

    Same body as /chat with a `source` field added, so a frontend already
    talking to /chat changes a URL and adds one key. Like /chat, it streams
    when sent `Accept: text/event-stream` — see _ask_stream — and returns one
    JSON body otherwise.

    WHAT LEAVES THE BUILDING: source=oxford and source=combined send the user's
    question verbatim to Oxford's cloud. Everything else in this product stays
    on-premises, so that is a per-request choice a person makes, never a
    fallback the server takes on their behalf — a SCEAI answer that fails is
    reported as failed rather than quietly re-asked off-site.

    Both halves of a combined request run at once. Oxford takes ~20s on its
    own, so running them in series would make the combined answer slower than
    the sum of what a user would have waited for either.
    """
    if req.source in ("oxford", "combined") and not oxford.available() and not _kap_ask(req):
        # 503, not 500: the deployment is missing a key, which is a thing an
        # operator fixes — and the frontend needs to know to hide the option.
        raise HTTPException(status_code=503, detail={
            "ok": False,
            "message": "Oxford Economics is not configured on this deployment.",
        })

    if _wants_stream(request):
        return _ask_stream(req)

    if req.source == "combined" and _kap_on(settings.KAP_COMBINED_WORKFLOW_ID):
        scai, ox, result = _kap_combined(req, "ask:combined")
        if result is not None:
            scai.follow_ups = _follow_ups(req, result)
        return _ask_response(req, scai, ox)

    if req.source == "scai":
        return _ask_response(req, _scai_answer(req, "ask:scai"), None)
    if req.source == "oxford":
        return _ask_response(req, None, _oxford_half(req, "ask:oxford"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        scai_future = pool.submit(_scai_answer, req, "ask:combined-scai")
        oxford_future = pool.submit(_oxford_half, req, "ask:combined-oxford")
        return _ask_response(req, scai_future.result(), oxford_future.result())


@app.get("/session/{session_id}")
def session_info(session_id: str):
    """What the server currently remembers for a session — the transcript it
    will send to the model, and the slots a follow-up would inherit. Exposed
    because "why did it answer about the wrong indicator" is otherwise
    unanswerable from outside the process."""
    return {
        "session_id": session_id,
        "context": conversations.render_context(session_id),
        "state": conversations.get_state(session_id),
    }


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Start a fresh conversation. Worth wiring to a "new chat" button: without
    it, a session id reused across unrelated topics carries the old indicator
    into the new one."""
    return {"session_id": session_id, "cleared": conversations.clear(session_id)}


class FeedbackRequest(BaseModel):
    """A rating for one answer.

    A comment is REQUIRED at 2 or below. A low score with no explanation says
    something is wrong and nothing about what, which is the least actionable
    feedback there is — and the person who could tell us has already moved on
    by the time anyone reads it.
    """
    message_id: str
    rating: int
    comment: Optional[str] = None
    session_id: str = "default"


class FeedbackResponse(BaseModel):
    """Only the fields that mean something for this outcome.

    A success carried "message": null and "comment_required": false, which are
    answers to a question that was not asked — the caller has to read two
    fields to learn nothing. Both are dropped unless they apply, so a success
    is {ok, feedback_id} and a failure says what to do about it.
    """
    ok: bool
    feedback_id: Optional[str] = None
    # Present when the rating was rejected, phrased for a reader rather than a
    # developer — the frontend can show it verbatim beside the comment box.
    message: Optional[str] = None
    comment_required: Optional[bool] = None


@app.post("/feedback", response_model=FeedbackResponse, response_model_exclude_none=True)
def feedback_endpoint(req: FeedbackRequest, background: BackgroundTasks):
    try:
        rating, comment = feedback_store.validate(req.rating, req.comment)
    except feedback_store.FeedbackError as exc:
        # 422, not 500: the caller can fix this, and the frontend needs to tell
        # the user what to do rather than that something went wrong.
        raise HTTPException(
            status_code=422,
            # True only when the rating itself was fine and the comment was the
            # problem, so the frontend knows to open a comment box rather than
            # ask for a different score.
            detail={"ok": False, "message": str(exc),
                     "comment_required":
                         1 <= req.rating <= feedback_store.COMMENT_REQUIRED_AT_OR_BELOW},
        )

    # The exchange this rating is about, while it is still in memory. Evicted
    # sessions simply record less; a rating is never refused for it.
    turn = conversations.find_turn(req.session_id, req.message_id) or {}
    feedback_id = feedback_store.record(
        message_id=req.message_id, rating=rating, comment=comment,
        session_id=req.session_id,
        question=turn.get("user"), answer=turn.get("assistant"),
    )
    # also on the KAP workflow run that wrote the answer (console: run page, Run history); after the reply,
    # best effort: the rating is already stored here
    background.add_task(kap_workflow.send_feedback, req.message_id, rating, comment)
    return FeedbackResponse(ok=True, feedback_id=feedback_id)


@app.get("/sessions/stats")
def sessions_stats():
    return conversations.stats()
