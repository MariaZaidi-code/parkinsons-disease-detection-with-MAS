"""FastAPI API for parkinsons-mas (Rameen's half)."""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .core.contract import (
    Case, RunRequest, REASONING_ALL, AGENT_NAMES,
    STOP_HUMAN_STOP, STOP_FINAL_ANSWER,
)
from .core.cancel import cancel_token
from .core.shared_state import state
from .core.message_bus import bus
from .core.memory import memory
from .core.llm import llm, bind_cancel
from .core.rag import rag
from .core.policy import policy
from .core.events import event_logger
from .core.config import settings
from .agents.diagnosis_agent import process_case
from .reasoning import REGISTRY
from .reasoning.common import reset_fallback
from .ml.ml_agent import ml_agent


app = FastAPI(title="parkinsons-mas", version="0.1.0")

# Wire the cancellation token into the LLM client so retries/backoff honour it.
bind_cancel(lambda: cancel_token.is_set())

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
RESULTS_DIR = os.path.abspath(RESULTS_DIR)


class RunBody(BaseModel):
    case_id: str
    method: str = "ml_only"


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_mode": __import__("os").environ.get("LLM_MODE", "mock"), "agents": list(AGENT_NAMES)}


@app.get("/api/llm/status")
def llm_status(probe: int = 1):
    """LLM readiness: provider chain, cooldown state, cache, last-run fallback.

    Use ``?probe=0`` for a cheap config-only poll (no network call).
    """
    out: dict[str, Any] = {
        "mode": settings.llm_mode,
        "model": settings.llm_model,
        "base_url": settings.llm_base_url,
        "key_set": bool(settings.llm_api_key),
        "timeout_s": settings.llm_timeout_s,
        "max_retries": settings.llm_max_retries,
        "json_mode": settings.llm_json_mode,
        "provider_chain": settings.llm_provider_chain,
        "providers": llm.provider_status(),
        "cache_on": llm.cache_enabled(),
        "cache_size": llm.cache_size(),
        "counts": llm.counts(),
        "recent": llm.recent(5),
        "last_provider": llm.last_provider(),
        "last_fallback": llm.last_fallback(),
        "last_reason": llm.last_reason(),
    }
    if probe:
        out["probe"] = llm.probe()
    return out


@app.get("/api/cases")
def cases(reveal: int = 0):
    """Case list. The gold label is hidden unless ``?reveal=1`` is passed so
    the UI cannot leak the answer before a run (honest evaluation)."""
    ml_agent._ensure_loaded()  # noqa: SLF001
    out = []
    for cid, c in ml_agent._cases.items():  # noqa: SLF001
        row: dict[str, Any] = {
            "case_id": cid,
            "subject_id": c["subject_id"],
            "recording_id": c["recording_id"],
        }
        if reveal:
            row["label"] = c["label"]
        out.append(row)
    return {"cases": out, "count": len(out), "labels_revealed": bool(reveal)}


@app.post("/api/run")
def run_case(body: RunBody):
    # Fresh fallback flag per run (consume-once tracking for fallback_used).
    reset_fallback()
    if cancel_token.is_set():
        cancel_token.reset()
    if body.method not in REGISTRY:
        raise HTTPException(status_code=400, detail=f"unknown method {body.method}")
    case_id = body.case_id
    # build Case from ml_agent case store
    ml_agent._ensure_loaded()  # noqa: SLF001
    c = ml_agent._cases.get(case_id)  # noqa: SLF001
    if c is None:
        raise HTTPException(status_code=404, detail="case not found")
    case = Case(case_id=case_id, subject_id=c["subject_id"], recording_id=c["recording_id"], llm_features=c.get("llm_features", {}), ranges=c.get("ranges", {}))
    state.set(f"case:{case_id}", {"subject_id": c["subject_id"], "recording_id": c["recording_id"], "llm_features": c.get("llm_features", {}), "ranges": c.get("ranges", {})})
    # process_case runs the data agent's observe step (which also logs OBSERVE/RAG).
    result = process_case(case_id, method=body.method, use_critic=True)
    state.set(f"result:{case_id}", result.model_dump())
    return result.model_dump()


@app.post("/api/stop")
def stop():
    cancel_token.set(reason="human_stop")
    bus.broadcast(sender="ui", type="stop.requested", payload={"reason": "human_stop"})
    return {"stopped": True, "reason": "human_stop"}


@app.get("/api/stream")
def stream():
    async def event_gen():
        queue: asyncio.Queue = asyncio.Queue()

        def cb(event):
            try:
                queue.put_nowait(event)
            except Exception:
                pass

        # subscribe_sse() already replays the pending backlog into cb (-> queue);
        # yielding pending_sse() again here would send every backlog message twice.
        bus.subscribe_sse(cb)
        try:
            while True:
                ev = await queue.get()
                yield f"data: {json.dumps(ev)}\n\n"
        except asyncio.CancelledError:
            bus.unsubscribe_sse(cb)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/memory")
def memory_endpoint():
    snap = memory.snapshot()
    return snap


@app.get("/api/results")
def results():
    path = os.path.join(RESULTS_DIR, "results.csv")
    md_path = os.path.join(RESULTS_DIR, "results.md")
    data = {"csv": None, "md": None}
    if os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        data["csv"] = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
    if os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            data["md"] = f.read()
    interp_path = os.path.join(RESULTS_DIR, "interpretation.md")
    if os.path.exists(interp_path):
        with open(interp_path, "r", encoding="utf-8") as f:
            data["interpretation"] = f.read()
    meta_path = os.path.join(RESULTS_DIR, "eval_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data["meta"] = json.load(f)
        except Exception:
            data["meta"] = None
    return data


@app.get("/api/report/{session_id}")
def report(session_id: str):
    from .agents.reporter_agent import write_report
    path = write_report(session_id)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="report not found")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return {"session_id": session_id, "path": path, "content": content}


@app.get("/api/methods")
def methods():
    return {"methods": list(REGISTRY.keys())}


@app.get("/api/rag")
def rag_lookup(q: str = "voice biomarkers", k: int = 3):
    items = rag.retrieve_context(q, k=max(1, min(int(k), 10)))
    return {"query": q, "items": items}


class AskBody(BaseModel):
    question: str
    case_id: str | None = None


@app.post("/api/ask")
def ask(body: AskBody):
    """Gemini-powered RAG Q&A over knowledge/ + optional case context.

    Answers only from retrieved excerpts; when the LLM endpoint is
    unreachable it returns the retrieved excerpts verbatim with
    ``fallback_used=true`` instead of failing.
    """
    q = body.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="question is empty")
    items = rag.retrieve_context(q, k=4)
    context = "\n\n".join(
        f"[{it.get('source_id', 'knowledge')}]\n{it.get('text', '')}" for it in items
    )
    case_note = ""
    if body.case_id:
        ml_agent._ensure_loaded()  # noqa: SLF001
        c = ml_agent._cases.get(body.case_id)  # noqa: SLF001
        if c is None:
            raise HTTPException(status_code=404, detail="case not found")
        feats = c.get("llm_features", {}) or {}
        preview = ", ".join(f"{k}={v}" for k, v in list(feats.items())[:12])
        case_note = (
            f"\n\nSelected case {body.case_id} "
            f"(subject {c['subject_id']}, recording {c['recording_id']}). "
            f"LLM feature preview: {preview}"
        )
    system = (
        "You are the explanation assistant of a Parkinson's voice-biomarker "
        "decision-support prototype for a university assignment. Answer ONLY "
        "from the context provided. If the context does not contain the "
        "answer, say so plainly. This is a teaching prototype, not a medical "
        "device: do not give medical advice or diagnostic conclusions about "
        "individual patients."
    )
    user = f"Context:\n{context}{case_note}\n\nQuestion: {q}"
    fallback_used = False
    answer = ""
    try:
        result = llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            tag="ask",
        )
        answer = (result.text or "").strip()
        # The mock client returns canned JSON — unwrap a prose field if present.
        try:
            obj = json.loads(answer)
            if isinstance(obj, dict):
                answer = str(
                    obj.get("reasoning") or obj.get("answer") or obj.get("text") or ""
                ).strip() or answer
        except Exception:
            pass
        if not answer:
            raise RuntimeError("empty LLM answer")
        if "mock deterministic response" in answer.lower():
            # Mock client canned reply — say so honestly instead of showing jargon.
            answer = (
                "LLM_MODE=mock is active, so no model generated this answer — the "
                "deterministic mock client replied instead. The sources listed "
                "below are real RAG retrievals for your question; set "
                "LLM_MODE=real (Gemini) for generated answers."
            )
    except Exception:
        fallback_used = True
        excerpts = "\n\n".join(
            f"- ({it.get('source_id', 'knowledge')}) {it.get('text', '')[:400]}"
            for it in items[:3]
        )
        answer = (
            "The LLM endpoint is currently unavailable, so here are the "
            "retrieved knowledge excerpts that best match your question "
            f"(rerun `python scripts/check_llm.py` to re-test connectivity):\n\n{excerpts}"
        )
    return {
        "question": q,
        "answer": answer,
        "sources": [it.get("source_id") for it in items],
        "mode": settings.llm_mode,
        "fallback_used": fallback_used,
    }


@app.get("/api/sessions")
def sessions():
    """List written reflection reports (replayable run sessions)."""
    from .agents.reporter_agent import _reports_dir  # noqa: SLF001

    reports_dir = _reports_dir()
    out: list[dict[str, Any]] = []
    if os.path.isdir(reports_dir):
        for name in sorted(os.listdir(reports_dir)):
            if not (name.startswith("reflection_") and name.endswith(".md")):
                continue
            path = os.path.join(reports_dir, name)
            out.append({
                "session_id": name[len("reflection_"):-len(".md")],
                "path": path,
                "mtime": os.path.getmtime(path),
            })
    out.sort(key=lambda s: s["mtime"], reverse=True)
    return {"sessions": out, "count": len(out)}


@app.get("/api/docs/architecture")
def docs_architecture():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "architecture.md")
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="architecture doc not found")
    with open(path, "r", encoding="utf-8") as f:
        return {"content": f.read()}


# ---------------------------------------------------------------------------
# Requirement Tracker: status derived ONLY from real events in logs/events.jsonl
# ---------------------------------------------------------------------------


def _load_events() -> list[dict]:
    """Read structured events from logs/events.jsonl (empty list if missing)."""
    path = event_logger.log_path
    if not os.path.exists(path):
        return []
    events: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    return events


def _match(events: list[dict], predicate) -> list[dict]:
    return [e for e in events if predicate(e)]


def _is_stub(events: list[dict]) -> bool:
    """True only when every matching event was produced by a stub."""
    return bool(events) and all(bool(e.get("is_stub")) for e in events)


def _last_event(events: list[dict]) -> dict | None:
    if not events:
        return None
    e = events[-1]
    return {
        "id": e.get("id"),
        "tag": e.get("tag"),
        "agent": e.get("agent"),
        "where": e.get("where"),
        "detail": e.get("detail"),
    }


@app.get("/api/tracker")
def tracker():
    events = _load_events()

    comm_all = {"COMM:request-response", "COMM:shared-state", "COMM:broadcast"}
    comm_present = {e["tag"] for e in events if e.get("tag") in comm_all}

    def tag_is(prefix: str):
        return lambda e: str(e.get("tag", "")).startswith(prefix)

    def tag_eq(t: str):
        return lambda e: e.get("tag") == t

    items: list[dict] = []

    # Communication (3 mechanisms): done only when all three tags observed.
    comm_events = [e for e in events if e.get("tag") in comm_all]
    comm_status = "idle"
    if comm_present:
        comm_status = "done" if comm_present == comm_all else "active"
    items.append({
        "item": "Communication (3 mechanisms)",
        "status": comm_status,
        "count": len(comm_events),
        "last_event": _last_event(comm_events),
        "is_stub": _is_stub(comm_events),
        "mechanisms": sorted(comm_present),
    })

    def simple(label: str, predicate, done_when=lambda evs: len(evs) >= 1):
        evs = _match(events, predicate)
        if not evs:
            status = "idle"
        elif done_when(evs):
            status = "done"
        else:
            status = "active"
        items.append({
            "item": label,
            "status": status,
            "count": len(evs),
            "last_event": _last_event(evs),
            "is_stub": _is_stub(evs),
        })

    simple("Coordination", tag_eq("COORD"))
    simple("Observation", tag_eq("OBSERVE"))
    simple("Reasoning", tag_is("REASON:"))

    # Loops: step counter + stop reason exposed; done when a stop reason exists.
    loop_events = _match(events, tag_is("LOOP:"))
    stop_events = _match(events, tag_is("STOP:"))
    loop_last = _last_event(loop_events)
    step = None
    stop_reason = None
    if loop_last:
        # tag looks like LOOP:<name> <step>/<max>
        try:
            part = str(loop_last["tag"]).split(" ", 1)
            if len(part) == 2 and "/" in part[1]:
                step_s, max_s = part[1].split("/", 1)
                step = {"current": int(step_s), "max": int(max_s)}
        except Exception:
            pass
    if stop_events:
        stop_reason = str(stop_events[-1].get("tag", "")).replace("STOP:", "", 1)
    if not loop_events and not stop_events:
        loop_status = "idle"
    elif stop_events or (step and step["current"] >= step["max"]):
        loop_status = "done"
    else:
        loop_status = "active"
    all_loop_events = loop_events + stop_events
    items.append({
        "item": "Loops",
        "status": loop_status,
        "count": len(loop_events),
        "last_event": _last_event(all_loop_events),
        "is_stub": _is_stub(all_loop_events),
        "step": step,
        "stop_reason": stop_reason,
    })

    simple("Adaptation", tag_eq("ADAPTATION"))
    simple("Memory (sensory, short-term, episodic)", tag_eq("MEMORY-USED"))
    simple("Reflection", tag_eq("REFLECTION"))
    simple("Hallucination guard", tag_eq("HALLUCINATION"))
    simple("RAG", tag_eq("RAG"))

    return {"items": items}
