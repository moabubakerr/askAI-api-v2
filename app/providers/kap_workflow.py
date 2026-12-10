"""The KAP answer engine: a question answered by a workflow on the KAP platform.

With ASKAI_ENGINE=kap, /chat does not run app/core/graph_v2.py. It asks the
platform API to run a workflow (KAP_WORKFLOW_ID, its Published version unless
KAP_WORKFLOW_VERSION says otherwise), follows the run until it ends, and returns
the same result dict handle_message returns, so everything after it — the
conversation record, the message log, the response body — is unchanged.

Why go through the platform rather than call KAP agents directly: the platform
runs the whole workflow (router, agents, checks, fallbacks), records every step
with its KAP job, and the KAP console shows that record as the run's trace. That
trace is the point of the exercise — every answer can be followed from the
question to each tool call — so this module adds nothing of its own to the
answer. It only carries it.

What the platform returns (POST/GET /api/t/{tenant}/workflow-runs[/{id}]):
  status   queued | running | waiting | succeeded | failed | cancelled
  answer   the text of the Answer step
  steps    one per step: node_id, kind, label, status, note, …
  outcome  parts (one per input of the Answer step, e.g. SCEAI and Oxford),
           by (agents the answer came from), route, checks, verified, fallback;
           with ?include=data also data: the agents' tool results, from which
           the chart is drawn (app/providers/kap_chart.py)
  GET …/workflow-runs/{id}/events: the run live, as Server-Sent Events (step,
           delta, replace, end): the composer's words reach the user as they
           are written (KapWorkflowClient.follow)

Failure is an exception (KapUnavailable), never an answer: the caller decides
whether the code engine answers instead (KAP_FALLBACK_TO_CODE).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from urllib.parse import quote
from typing import Any, Callable, Optional

import httpx

from app.core.config import settings
from app.providers import kap_chart, kap_facts

log = logging.getLogger(__name__)

TERMINAL = ("succeeded", "failed", "cancelled")
# words in the labels of the steps whose parts are side parts (Reader_Agent, Follow_up_Suggestions)
SIDE_STEP_WORDS = ("reader", "read this", "follow")
MAX_TURN_TEXT = 1200

# The pipeline's progress stages (see _stage in app/core/graph_v2.py), so the
# frontend's progress display needs no change: a step of the run is announced as
# the stage it corresponds to.
_STAGE_OF_KIND = {"router": "routed", "review": "verifying", "aggregate": "composing", "fallback": "composing"}


class KapUnavailable(Exception):
    """KAP did not answer: unreachable, refused the run, the run failed or took too long."""


def enabled() -> bool:
    return (settings.ASKAI_ENGINE or "").strip().lower() == "kap"


def configured() -> bool:
    return bool(settings.KAP_PLATFORM_URL and settings.KAP_PLATFORM_API_KEY and settings.KAP_TENANT_ID and settings.KAP_WORKFLOW_ID)


# --------------------------------------------------------------------- inputs
def render_history(turns: Optional[list], count: Optional[int] = None) -> str:
    """The last exchanges as plain text, oldest first: what the workflow's router
    and agents read to resolve "and in 2024?" or "why?"."""
    count = settings.KAP_HISTORY_TURNS if count is None else count
    lines = []
    for t in (turns or [])[-count:] if count > 0 else []:
        user = (t.get("user") or "").strip()[:MAX_TURN_TEXT]
        assistant = (t.get("assistant") or "").strip()[:MAX_TURN_TEXT]
        if user:
            lines.append(f"User: {user}")
        if assistant:
            lines.append(f"Assistant: {assistant}")
    return "\n".join(lines)


def stage_of(step: dict) -> Optional[str]:
    kind, label = step.get("kind"), (step.get("label") or "").lower()
    if kind == "agent":
        if "verif" in label:
            return "verifying"
        if "compos" in label:
            return "composing"
        return "retrieving"
    return _STAGE_OF_KIND.get(kind)


def trace_url(run: dict) -> Optional[str]:
    base = (settings.KAP_CONSOLE_URL or "").rstrip("/")
    if not base or not run.get("id"):
        return None
    # the workflow's Run history (designer) opened on this run, its question selected — not the bare run page
    wf = quote(str(run.get("workflow_id") or settings.KAP_WORKFLOW_ID), safe="")
    return f"{base}/workflows/{wf}?run={quote(str(run['id']), safe='')}" + (f"&v={quote(str(run['version']), safe='')}" if run.get("version") else "")


# --------------------------------------------------------------------- the answer
def part_title(part: dict) -> str:
    """Who a part of a multi-part answer is from, for the reader."""
    names = " ".join([part.get("label") or ""] + list(part.get("by") or [])).lower()
    return "Oxford Economics" if "oxford" in names else "SCEAI"


def json_part(part: dict) -> Optional[dict]:
    """The JSON object a side step wrote as its part (follow-ups, reading), else None."""
    text = (part.get("text") or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def follow_ups_of(part: dict) -> Optional[list]:
    """A follow-up step's suggestions when this part is one ({"follow_ups": [...]}), else None. Such a
    part feeds the reply's follow_ups, never its text."""
    obj = json_part(part)
    if obj is not None and isinstance(obj.get("follow_ups"), list):
        return [str(x).strip() for x in obj["follow_ups"] if str(x).strip()]
    return None


def reading_of(part: dict) -> Optional[str]:
    """The Reader Agent's plain-language retelling when this part is one ({"reading": "..."}), else None.
    "Read this for me": kept beside the answer (facts_payload.kap.reading), never shown as the answer."""
    obj = json_part(part)
    if obj is not None and isinstance(obj.get("reading"), str):
        return obj["reading"].strip()
    return None


def is_side_part(part: dict) -> bool:
    return follow_ups_of(part) is not None or reading_of(part) is not None


def answer_parts(run: dict) -> list:
    """The parts that are answer text (not empty, not follow-up suggestions, not the reading)."""
    return [p for p in ((run.get("outcome") or {}).get("parts") or []) if (p.get("text") or "").strip() and not is_side_part(p)]


def render_answer(run: dict) -> str:
    """One part: its text. Several (branches that ran side by side, such as SCEAI
    and Oxford): each under its source's name, in the workflow's order. The
    platform's own join uses step labels ("### Oxford_Economics_Connector"), which
    are names for builders, not for readers."""
    parts = answer_parts(run)
    if len(parts) <= 1:
        return (parts[0]["text"] if parts else run.get("answer") or "").strip()
    titles = [part_title(p) for p in parts]
    if len(set(titles)) < len(titles):  # two parts from one source: keep them apart by their steps
        titles = [p.get("label") or t for p, t in zip(parts, titles)]
    return "\n\n".join(f"**{t}**\n\n{p['text'].strip()}" for t, p in zip(titles, parts))


def parts_by_source(run: dict) -> dict[str, list]:
    """The answer's parts so far, by who they are from ("SCEAI", "Oxford Economics")."""
    out: dict[str, list] = {}
    for p in answer_parts(run):
        out.setdefault(part_title(p), []).append(p)
    return out


def half_of(run: dict, source: str) -> dict:
    """The run as if its answer were only `source`'s parts (one half of a combined answer): its answer text
    and its side parts (the reading, follow-ups), so "Read this for me" is offered on SCEAI's half too."""
    o = run.get("outcome") or {}
    answer = parts_by_source(run).get(source, [])
    parts = [p for p in o.get("parts") or [] if p in answer or (is_side_part(p) and part_title(p) == source)]
    by = list(dict.fromkeys(b for p in answer for b in p.get("by") or []))  # this half's agents, not the whole run's
    # this half's fallback, not the whole run's: "Oxford unavailable" must not hide SCEAI's facts and chart
    fallback = any(p.get("kind") == "fallback" for p in answer) if answer else bool(o.get("fallback"))
    return {**run, "outcome": {**o, "parts": parts, "by": by, "fallback": fallback}}


def side_steps_pending(run: dict, source: str) -> bool:
    """Whether a side step of `source`'s half (the Reader Agent, a follow-up step) is still to run: its part
    joins the answer later, so the half is not reported before it. Only steps whose label names the
    reader or the follow-ups count; a finished run has none."""
    if run.get("status") in TERMINAL:
        return False
    for s in run.get("steps") or []:
        label = (s.get("label") or "").lower()
        if s.get("status") in ("done", "failed", "skipped") or not any(w in label for w in SIDE_STEP_WORDS):
            continue
        if ("oxford" in label) == (source == "Oxford Economics"):
            return True
    return False


def oxford_tools(run: dict) -> list[str]:
    """The tools Oxford's steps called in this run (from outcome.data), for SourceAnswer.tools_used."""
    steps = ((run.get("outcome") or {}).get("data") or {}).get("steps") or []
    return list(dict.fromkeys(t.get("tool") for s in steps if "oxford" in (s.get("label") or "").lower() for t in s.get("tools") or [] if t.get("tool")))


def to_result(run: dict, question: str, session_state: dict, language: Optional[str]) -> dict:
    """A finished run as handle_message's result."""
    if run.get("status") != "succeeded":
        raise KapUnavailable(f"The workflow run {run.get('status')}: {run.get('error') or 'no reason given'}")
    return result_of(run, question, session_state, language)


def kap_ref(run: dict) -> dict:
    """Which KAP run produced an answer (facts_payload.kap): the frontend's trace line and its link to the run.
    For one half of a combined run (half_of), answered_by is that half's agents; agents are the whole run's."""
    o = run.get("outcome") or {}
    return {
        "run_id": run.get("id"),
        "workflow_id": run.get("workflow_id"),
        "version": run.get("version"),
        "trace_url": trace_url(run),
        "route": [t for r in (o.get("route") or []) for t in (r.get("to") or [])],
        # the agents of the answer text (a follow-up step is not one of them)
        "answered_by": list(dict.fromkeys(b for p in answer_parts(run) for b in p.get("by") or [])) or o.get("by") or [],
        # every agent the run went through, in order (the data agent fetched the figures the
        # composer wrote up): what the frontend's KAP trace line shows
        "agents": list(dict.fromkeys(s.get("label") for s in run.get("steps") or []
                                     if s.get("kind") == "agent" and s.get("status") == "done" and s.get("label"))),
        "checks": o.get("checks") or [],
        "verified": o.get("verified"),
        "parts": [{"source": part_title(p), "step": p.get("label"), "by": p.get("by") or []} for p in answer_parts(run)],
    }


def result_of(run: dict, question: str, session_state: dict, language: Optional[str]) -> dict:
    """handle_message's result from a run's answer so far (to_result checks that the run succeeded)."""
    answer = render_answer(run)
    if not answer:
        raise KapUnavailable("The workflow run produced no answer.")
    o = run.get("outcome") or {}
    payload: dict[str, Any] = {
        # A fallback's answer is a refusal or a "could not confirm": recorded as
        # unanswered, as the code engine records its own refusals.
        "ok": not o.get("fallback"),
        "engine": "kap",
        "facts": {},
        "citations": [],
        "kap": kap_ref(run),
    }
    suggested = [f for p in (o.get("parts") or []) for f in (follow_ups_of(p) or [])]
    has_follow_up_step = any(follow_ups_of(p) is not None for p in (o.get("parts") or []))
    reading = next((r for p in (o.get("parts") or []) for r in [reading_of(p)] if r), "")
    if reading:  # the Reader Agent's "Read this for me" retelling of the checked answer
        payload["kap"]["reading"] = reading
    if o.get("verified") is False:
        # The key the response and the message log read as "not verified".
        payload["_verifier_rejected_numbers"] = [c.get("note") for c in o.get("checks") or [] if not c.get("passed")]
    try:
        chart = kap_chart.chart_for(run, question)
    except Exception:  # a chart is never worth losing the answer over
        log.exception("chart for KAP run %s failed", run.get("id"))
        chart = None
    if chart:
        payload["chart"] = chart
    try:  # the panel under the answer and its sources, from the same tool results as the chart
        payload["facts"], payload["citations"] = kap_facts.facts_for(run)
    except Exception:
        log.exception("facts for KAP run %s failed", run.get("id"))
    result = {
        "answer": answer,
        "answer_for_history": answer,
        "facts_payload": payload,
        # The workflow keeps no slots of its own; the conversation it needs is the
        # history sent with each question.
        "session_state": dict(session_state or {}),
        "turn_slots": {},
        "language": language,
        # "Read this for me" is offered when the workflow's Reader Agent retold the answer (main /read serves it)
        "readable": bool(reading),
    }
    if reading:
        result["kap_reading"] = reading
    if has_follow_up_step:  # the workflow suggests next questions itself (main._follow_ups uses them)
        result["kap_follow_ups"] = suggested
    return result


# --------------------------------------------------------------------- the platform
class KapWorkflowClient:
    def __init__(self, client: Optional[httpx.Client] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.http = client or httpx.Client(base_url=settings.KAP_PLATFORM_URL.rstrip("/"), timeout=httpx.Timeout(15.0, connect=5.0),
                                           headers={"Authorization": f"Bearer {settings.KAP_PLATFORM_API_KEY}"})
        self.sleep, self.clock = sleep, clock

    @property
    def base(self) -> str:
        return f"/api/t/{settings.KAP_TENANT_ID}/workflow-runs"

    def _call(self, method: str, path: str, **kw: Any) -> dict:
        try:
            r = self.http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise KapUnavailable(f"The KAP platform could not be reached: {exc}") from exc
        if r.status_code >= 400:
            try:
                body = r.json()
                why = body.get("message") or body.get("detail") or r.text
            except ValueError:
                why = r.text
            raise KapUnavailable(f"The KAP platform refused the request ({r.status_code}): {str(why)[:300]}")
        return r.json()

    def start(self, question: str, context: str, meta: dict, workflow_id: Optional[str] = None) -> dict:
        wf = workflow_id or settings.KAP_WORKFLOW_ID
        body: dict[str, Any] = {"workflow_id": wf, "input": question, "trigger": "app",
                                "created_by": "askai", "context": context or None, "meta": meta}
        if settings.KAP_WORKFLOW_VERSION and wf == settings.KAP_WORKFLOW_ID:  # the others run their Published version
            body["version"] = settings.KAP_WORKFLOW_VERSION
        return self._call("POST", self.base, json=body)

    def feedback(self, message_id: str, rating: int, comment: Optional[str]) -> dict:
        """A user's rating of an answer, attached to the KAP workflow run that wrote it (found by message_id)."""
        return self._call("POST", f"{self.base}/feedback",
                          json={"message_id": message_id, "rating": rating, "comment": comment, "source": "askai"})

    def get(self, run_id: str, data: bool = False) -> dict:
        return self._call("GET", f"{self.base}/{run_id}", params={"include": "data"} if data else None)

    def with_data(self, run: dict) -> dict:
        """The finished run again with outcome.data (the agents' tool results, for the chart). Waits up
        to KAP_DATA_WAIT_S while a trace is still being linked; any failure keeps the run as it was."""
        deadline = self.clock() + settings.KAP_DATA_WAIT_S
        try:
            while True:
                full = self.get(run["id"], data=True)
                if ((full.get("outcome") or {}).get("data") or {}).get("ready") or self.clock() >= deadline:
                    return full
                self.sleep(0.5)
        except KapUnavailable:
            return run

    def cancel(self, run_id: str) -> None:
        try:
            self._call("POST", f"{self.base}/{run_id}/cancel")
        except KapUnavailable:
            pass  # best effort: the run's own time limit ends it too

    def events(self, run_id: str, on_event: Callable[[str, dict], None]) -> None:
        """Read the run's live events (Server-Sent Events) until the platform ends them. Any failure ends
        the reading quietly: the polling loop still delivers the answer."""
        try:
            with self.http.stream("GET", f"{self.base}/{run_id}/events", timeout=httpx.Timeout(settings.KAP_TIMEOUT_S + 5, connect=5.0)) as r:
                if r.status_code >= 400:
                    return
                name, data = "message", []
                for line in r.iter_lines():
                    line = line.rstrip("\r")
                    if line.startswith("event:"):
                        name = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].strip())
                    elif not line:  # a blank line ends a frame
                        if data:
                            try:
                                on_event(name, json.loads("\n".join(data)))
                            except ValueError:
                                pass
                        if name == "end":
                            return
                        name, data = "message", []
        except (httpx.HTTPError, OSError) as exc:
            log.info("live events of KAP run %s not followed: %s", run_id, exc)

    def follow(self, run_id: str, progress: Callable[[str, dict], None]) -> threading.Thread:
        """Relay the composer's words as they are written: the platform's `delta` and `replace` events
        become the pipeline's own (see _stage in app/core/graph_v2.py, and /chat's stream), so the
        frontend shows them with the code it already has. Other steps' text (follow-up suggestions) is
        not answer text and is not relayed."""
        def relay(name: str, data: dict) -> None:
            label = str(data.get("label") or "").lower()
            if name == "delta" and "compos" in label and data.get("text"):
                progress("delta", {"text": data["text"], "engine": "kap", "step": data.get("label")})
            elif name == "replace" and "compos" in label:
                progress("replace", {"reason": "rewrite", "engine": "kap", "step": data.get("label")})

        t = threading.Thread(target=self.events, args=(run_id, relay), daemon=True, name=f"kap-events-{run_id[:8]}")
        t.start()
        return t

    def run(self, question: str, context: str, meta: dict, progress: Optional[Callable[[str, dict], None]] = None,
            workflow_id: Optional[str] = None, on_update: Optional[Callable[[dict], None]] = None) -> dict:
        """Start the run and follow it to its end. Announces each step as it starts; on_update sees the
        run after every poll (the last time with its data), e.g. to show a finished branch early. With
        KAP_STREAM and a progress callback, the composer's words are relayed while it writes (follow)."""
        deadline = self.clock() + settings.KAP_TIMEOUT_S
        run = self.start(question, context, meta, workflow_id)
        follower = self.follow(run["id"], progress) if progress and settings.KAP_STREAM and run.get("status") not in TERMINAL else None
        announced: set[str] = set()
        try:
            while True:
                for s in run.get("steps") or []:
                    if s.get("status") in ("running", "waiting", "done") and s.get("node_id") not in announced:
                        announced.add(s.get("node_id"))
                        stage = stage_of(s)
                        if stage and progress:
                            progress(stage, {"engine": "kap", "step": s.get("label"), "run_id": run.get("id")})
                if run.get("status") in TERMINAL:
                    run = self.with_data(run) if run.get("status") == "succeeded" else run
                    if on_update:
                        on_update(run)
                    return run
                if on_update:
                    on_update(run)
                if self.clock() > deadline:
                    self.cancel(run["id"])
                    raise KapUnavailable(f"No answer from the KAP workflow within {settings.KAP_TIMEOUT_S:.0f} s.")
                self.sleep(settings.KAP_POLL_S)
                run = self.get(run["id"])
        finally:
            if follower is not None:  # the platform ends the stream with the run; the last words are relayed first
                follower.join(timeout=2.0)


def answer(question: str, *, session_id: str, message_id: str, history: Optional[list], session_state: Optional[dict],
           language: Optional[str] = None, progress: Optional[Callable[[str, dict], None]] = None,
           client: Optional[KapWorkflowClient] = None) -> dict:
    """handle_message's result, produced by the KAP workflow. Raises KapUnavailable."""
    run = run_workflow(question, session_id=session_id, message_id=message_id, history=history, progress=progress, client=client)
    return to_result(run, question, session_state or {}, language)


def run_workflow(question: str, *, session_id: str, message_id: str, history: Optional[list], workflow_id: Optional[str] = None,
                 progress: Optional[Callable[[str, dict], None]] = None, on_update: Optional[Callable[[dict], None]] = None,
                 client: Optional[KapWorkflowClient] = None) -> dict:
    """Run a workflow (KAP_WORKFLOW_ID unless given) to its end; the finished run, with its data.
    Raises KapUnavailable when KAP is not configured or the run did not succeed."""
    if not configured():
        raise KapUnavailable("The KAP engine is not configured (KAP_PLATFORM_URL, KAP_PLATFORM_API_KEY, KAP_TENANT_ID, KAP_WORKFLOW_ID).")
    if progress:
        progress("understanding", {"engine": "kap"})
    meta = {"source": "askai", "session_id": session_id, "message_id": message_id}
    own = client is None
    client = client or KapWorkflowClient()
    try:
        run = client.run(question, render_history(history), meta, progress, workflow_id=workflow_id, on_update=on_update)
    finally:
        if own:
            client.http.close()
    if run.get("status") != "succeeded":
        raise KapUnavailable(f"The workflow run {run.get('status')}: {run.get('error') or 'no reason given'}")
    return run


def run_combined(question: str, *, session_id: str, message_id: str, history: Optional[list],
                 on_half: Callable[[str, dict], None], progress: Optional[Callable[[str, dict], None]] = None,
                 client: Optional[KapWorkflowClient] = None) -> dict:
    """/ask source=combined: one run of KAP_COMBINED_WORKFLOW_ID. on_half(source, run) is called once per
    source ("SCEAI", "Oxford Economics") as soon as its branch has answered — SCEAI's with its data, for
    the chart — so each half is shown when it is ready, as /ask promises. Returns the finished run."""
    seen: set[str] = set()
    own = client is None
    client = client or KapWorkflowClient()

    def update(run: dict) -> None:
        for source in parts_by_source(run):
            if source not in seen and not side_steps_pending(run, source):  # SCEAI's half waits for its Reader step
                seen.add(source)
                data_ready = ((run.get("outcome") or {}).get("data") or {}).get("ready")
                on_half(source, client.with_data(run) if source == "SCEAI" and not data_ready else run)

    try:
        return run_workflow(question, session_id=session_id, message_id=message_id, history=history,
                            workflow_id=settings.KAP_COMBINED_WORKFLOW_ID, progress=progress, on_update=update, client=client)
    finally:
        if own:
            client.http.close()


def send_feedback(message_id: str, rating: int, comment: Optional[str], client: Optional[KapWorkflowClient] = None) -> bool:
    """Forward a rating to the KAP platform, so it shows on the workflow run that wrote the answer (console:
    the run page and Run history). Best effort, after the rating is stored here: an answer from another engine
    (no run for the message), a missing configuration or an unreachable platform is logged, never raised."""
    if not configured():
        return False
    own = client is None
    client = client or KapWorkflowClient()
    try:
        client.feedback(message_id, rating, comment)
        return True
    except KapUnavailable as exc:
        log.info("feedback for message %s not linked to a KAP run: %s", message_id, exc)
        return False
    finally:
        if own:
            client.http.close()
