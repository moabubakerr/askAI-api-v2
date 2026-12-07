"""Compare Ask AI's two engines on the same questions: the code engine and KAP workflows.

Ask AI picks its engine with ASKAI_ENGINE (code | kap), so the usual way is one run per
engine, each saved to a report, then a comparison of the two reports:

    # Ask AI running with ASKAI_ENGINE=code
    python scripts/compare_engines.py run --name code --url http://localhost:8000 \
        --csv ../../platform-api/samples/askai_poc/eval_askai_workflow.csv --out reports/code.csv
    # restart Ask AI with ASKAI_ENGINE=kap
    python scripts/compare_engines.py run --name kap --url http://localhost:8000 \
        --csv ../../platform-api/samples/askai_poc/eval_askai_workflow.csv --out reports/kap.csv
    python scripts/compare_engines.py compare reports/code.csv reports/kap.csv --out reports/compare.csv

Two Ask AI servers at once (one per engine) can be compared in one go:

    python scripts/compare_engines.py run --name code --url http://localhost:8000 \
        --name kap --url http://localhost:8001 --csv <eval.csv> --out reports/both.csv

The CSVs are the KAP evaluation sets: question, expected, must_include, must_not_include, tags.
must_include: groups separated by ';' must all appear, alternatives within a group by '|'
(case-insensitive). must_not_include: the answer fails if any of its groups appears.
Every question gets a fresh session, so answers do not depend on earlier questions.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx

REPORT_COLS = ["engine", "tags", "question", "passed", "missing", "unwanted", "answered_by", "seconds", "verified",
               "kap_run_id", "trace_url", "kap_error", "error", "answer"]


# ------------------------------------------------------------------ scoring
def groups(spec: str | None) -> list[list[str]]:
    """'a | b;c' → [['a', 'b'], ['c']]."""
    out = []
    for g in (spec or "").split(";"):
        alts = [a.strip().lower() for a in g.split("|") if a.strip()]
        if alts:
            out.append(alts)
    return out


def score(answer: str, must_include: str | None, must_not_include: str | None) -> tuple[bool, list[str], list[str]]:
    """(passed, missing groups, unwanted groups found)."""
    text = (answer or "").lower()
    missing = [" | ".join(g) for g in groups(must_include) if not any(a in text for a in g)]
    unwanted = [" | ".join(g) for g in groups(must_not_include) if any(a in text for a in g)]
    return (not missing and not unwanted and bool(text.strip())), missing, unwanted


def answered_by(body: dict[str, Any]) -> str:
    """Which engine produced the answer, from facts_payload (see app/api/main.py _answer)."""
    fp = body.get("facts_payload") or {}
    if fp.get("kap"):
        return "kap"
    if fp.get("kap_error"):
        return "code-fallback"
    return "code"


# ------------------------------------------------------------------ running
def read_questions(paths: Iterable[str]) -> list[dict[str, str]]:
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("question") or "").strip():
                    rows.append({k: (v or "").strip() for k, v in r.items() if k})
    return rows


def ask(client: httpx.Client, url: str, question: str) -> tuple[dict[str, Any] | None, float, str]:
    """(body, seconds, error)."""
    t0 = time.monotonic()
    try:
        r = client.post(url.rstrip("/") + "/chat", json={"message": question, "session_id": f"compare-{uuid.uuid4().hex[:12]}"})
        secs = time.monotonic() - t0
        if r.status_code != 200:
            return None, secs, f"HTTP {r.status_code}: {r.text[:300]}"
        return r.json(), secs, ""
    except httpx.HTTPError as exc:
        return None, time.monotonic() - t0, f"{type(exc).__name__}: {exc}"


def result_row(engine: str, q: dict[str, str], body: dict[str, Any] | None, secs: float, error: str) -> dict[str, Any]:
    answer = (body or {}).get("answer") or ""
    passed, missing, unwanted = score(answer, q.get("must_include"), q.get("must_not_include")) if body else (False, [], [])
    fp = (body or {}).get("facts_payload") or {}
    kap = fp.get("kap") or {}
    return {
        "engine": engine, "tags": q.get("tags", ""), "question": q["question"], "passed": passed,
        "missing": "; ".join(missing), "unwanted": "; ".join(unwanted),
        "answered_by": answered_by(body) if body else "", "seconds": round(secs, 2),
        "verified": (body or {}).get("verified", ""), "kap_run_id": kap.get("run_id", ""), "trace_url": kap.get("trace_url", ""),
        "kap_error": fp.get("kap_error", ""), "error": error, "answer": answer,
    }


def run_engines(engines: list[tuple[str, str]], questions: list[dict[str, str]], client: httpx.Client,
                log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    rows = []
    for i, q in enumerate(questions, 1):
        for name, url in engines:
            body, secs, err = ask(client, url, q["question"])
            row = result_row(name, q, body, secs, err)
            rows.append(row)
            mark = "PASS" if row["passed"] else ("ERR " if err else "FAIL")
            log(f"[{i}/{len(questions)}] {name:>6} {mark} {secs:5.1f}s  {q['question'][:70]}")
    return rows


# ------------------------------------------------------------------ reports
def write_rows(path: str, rows: list[dict[str, Any]], cols: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_rows(path: str) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["passed"] = str(r.get("passed")).lower() == "true"
        r["seconds"] = float(r.get("seconds") or 0)
    return rows


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for engine in dict.fromkeys(r["engine"] for r in rows):
        rs = [r for r in rows if r["engine"] == engine]
        secs = [r["seconds"] for r in rs if not r.get("error")]
        by: dict[str, int] = {}
        for r in rs:
            by[r.get("answered_by") or "error"] = by.get(r.get("answered_by") or "error", 0) + 1
        out.append({
            "engine": engine, "questions": len(rs), "passed": sum(r["passed"] for r in rs),
            "pass_rate": round(100 * sum(r["passed"] for r in rs) / len(rs)) if rs else 0,
            "errors": sum(bool(r.get("error")) for r in rs),
            "median_s": round(statistics.median(secs), 1) if secs else 0, "p90_s": round(pct(secs, 0.9), 1), "max_s": round(max(secs), 1) if secs else 0,
            "answered_by": ", ".join(f"{k} {v}" for k, v in sorted(by.items())),
        })
    return out


def side_by_side(rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """One line per question: each engine's verdict, time and missing facts; `differs` when the verdicts differ."""
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    by_q: dict[str, dict[str, Any]] = {}
    for r in rows:
        line = by_q.setdefault(r["question"], {"question": r["question"], "tags": r.get("tags", "")})
        e = r["engine"]
        line[f"{e}_passed"], line[f"{e}_s"] = r["passed"], r["seconds"]
        line[f"{e}_missing"] = r.get("missing") or r.get("error") or ""
        line[f"{e}_by"] = r.get("answered_by", "")
        line[f"{e}_answer"] = r.get("answer", "")
        if r.get("trace_url"):
            line["trace_url"] = r["trace_url"]
    lines = list(by_q.values())
    for line in lines:
        verdicts = {line.get(f"{e}_passed") for e in engines}
        line["differs"] = len(verdicts) > 1
    cols = ["question", "tags", "differs"] + [f"{e}_{k}" for e in engines for k in ("passed", "s", "by", "missing")] + ["trace_url"] + [f"{e}_answer" for e in engines]
    return cols, lines


def print_report(rows: list[dict[str, Any]], log: Callable[[str], None] = print) -> None:
    log("")
    log(f"{'engine':>8} {'passed':>9} {'rate':>5} {'errors':>6} {'median':>7} {'p90':>6} {'max':>6}  answered by")
    for s in summary(rows):
        log(f"{s['engine']:>8} {s['passed']:>4}/{s['questions']:<4} {s['pass_rate']:>4}% {s['errors']:>6} {s['median_s']:>6}s {s['p90_s']:>5}s {s['max_s']:>5}s  {s['answered_by']}")
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    if len(engines) < 2:
        return
    _, lines = side_by_side(rows)
    diff = [x for x in lines if x["differs"]]
    log(f"\n{len(diff)} of {len(lines)} questions where the engines disagree:")
    for x in diff:
        verdicts = "  ".join(f"{e}: {'pass' if x.get(f'{e}_passed') else 'FAIL'}" for e in engines)
        log(f"  - {x['question'][:80]}\n      {verdicts}")
        for e in engines:
            if not x.get(f"{e}_passed") and x.get(f"{e}_missing"):
                log(f"      {e} missing: {x[f'{e}_missing'][:150]}")


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ask the questions of one or more Ask AI servers")
    r.add_argument("--name", action="append", required=True, help="engine label (code, kap); repeat with --url")
    r.add_argument("--url", action="append", required=True, help="Ask AI base URL for the --name before it")
    r.add_argument("--csv", action="append", required=True, help="evaluation CSV (repeatable)")
    r.add_argument("--out", required=True, help="report CSV, one row per question and engine")
    r.add_argument("--limit", type=int, default=0, help="only the first N questions")
    r.add_argument("--tag", default="", help="only questions with this tag")
    r.add_argument("--timeout", type=float, default=180.0)
    c = sub.add_parser("compare", help="compare saved reports")
    c.add_argument("reports", nargs="+")
    c.add_argument("--out", default="", help="side-by-side CSV, one row per question")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        if len(a.name) != len(a.url):
            ap.error("give one --url for each --name")
        qs = read_questions(a.csv)
        if a.tag:
            qs = [q for q in qs if a.tag in (q.get("tags") or "").split(";")]
        if a.limit:
            qs = qs[: a.limit]
        with httpx.Client(timeout=a.timeout) as client:
            rows = run_engines(list(zip(a.name, a.url)), qs, client)
        write_rows(a.out, rows, REPORT_COLS)
        print_report(rows)
        print(f"\nSaved {a.out}")
        return 0

    rows = [row for p in a.reports for row in read_rows(p)]
    print_report(rows)
    if a.out:
        cols, lines = side_by_side(rows)
        write_rows(a.out, lines, cols)
        print(f"\nSaved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
