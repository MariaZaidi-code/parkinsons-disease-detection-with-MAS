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
from .core.llm import llm
from .core.rag import rag
from .core.policy import policy
from .core.events import event_logger
from .core.config import settings
from .agents.diagnosis_agent import process_case
from .reasoning import REGISTRY
from .ml.ml_agent import ml_agent


app = FastAPI(title="parkinsons-mas", version="0.1.0")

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


@app.get("/api/cases")
def cases():
    ml_agent._ensure_loaded()  # noqa: SLF001
    out = []
    for cid, c in ml_agent._cases.items():  # noqa: SLF001
        out.append({"case_id": cid, "subject_id": c["subject_id"], "recording_id": c["recording_id"], "label": c["label"]})
    return {"cases": out, "count": len(out)}


@app.post("/api/run")
def run_case(body: RunBody):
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

        bus.subscribe_sse(cb)
        # send pending
        for ev in bus.pending_sse():
            yield f"data: {json.dumps(ev)}\n\n"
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
