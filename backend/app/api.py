"""FastAPI API for parkinsons-mas (Rameen's half)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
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
from .reasoning.common import reset_fallback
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


def _warmup() -> None:
    """Pre-load the ML pipeline + RAG index in the background.

    Without this, the first /api/cases call pays the full dataset/model
    load time and the UI's Run button sits disabled with no explanation.
    """
    try:
        ml_agent._ensure_loaded()  # noqa: SLF001
    except Exception:
        pass
    try:
        rag.ensure_index()
    except Exception:
        pass


threading.Thread(target=_warmup, daemon=True).start()


class RunBody(BaseModel):
    case_id: str
    method: str = "ml_only"


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_mode": settings.llm_mode, "agents": list(AGENT_NAMES)}


@app.get("/api/llm/status")
def llm_status(probe: int = 1):
    """LLM readiness: mode/model plus one tiny JSON probe (latency + JSON validity).

    Use ``?probe=0`` for a cheap config-only poll (no network call).
    """
    providers = llm._providers()  # noqa: SLF001 - status reporting
    out: dict[str, Any] = {
        "mode": settings.llm_mode,
        "model": settings.llm_model,
        "base_url": settings.llm_base_url,
        "providers": [p["name"] for p in providers],
        "provider_models": {p["name"]: p["model"] for p in providers},
        "key_set": any(bool(p["api_key"]) for p in providers),
        "timeout_s": settings.llm_timeout_s,
        "max_retries": settings.llm_max_retries,
        "json_mode": settings.llm_json_mode,
        "counts": llm.counts(),
        "recent": llm.recent(5),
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


_ASK_STOPWORDS = {
    "what", "why", "how", "when", "where", "which", "does", "did", "the",
    "and", "for", "are", "was", "were", "this", "that", "with", "from",
    "tell", "about", "explain", "please", "case", "answer", "question",
}

# Plain-English names for dataset features. User-facing answers must never
# contain raw column names or measurements — only these everyday words.
_FEATURE_PLAIN = {
    "locPctJitter": "jitter", "locAbsJitter": "jitter", "rapJitter": "jitter",
    "ppq5Jitter": "jitter", "ddpJitter": "jitter",
    "locShimmer": "shimmer", "locDbShimmer": "shimmer", "apq3Shimmer": "shimmer",
    "apq5Shimmer": "shimmer", "apq11Shimmer": "shimmer", "ddaShimmer": "shimmer",
    "meanAutoCorrHarmonicity": "harmonicity",
    "meanNoiseToHarmHarmonicity": "noise in the voice",
    "meanHarmToNoiseHarmonicity": "harmonicity",
    "RPDE": "voice complexity", "DFA": "voice steadiness", "PPE": "pitch irregularity",
    "minIntensity": "loudness control", "maxIntensity": "loudness control",
    "meanIntensity": "loudness control", "MDVP:Fo(Hz)": "pitch",
    "MDVP:Fhi(Hz)": "highest pitch", "MDVP:Flo(Hz)": "lowest pitch",
    "MDVP:Jitter(%)": "jitter", "MDVP:Jitter(Abs)": "jitter", "MDVP:RAP": "jitter",
    "MDVP:PPQ": "jitter", "Jitter:DDP": "jitter", "MDVP:Shimmer": "shimmer",
    "MDVP:Shimmer(dB)": "shimmer", "Shimmer:APQ3": "shimmer",
    "Shimmer:APQ5": "shimmer", "MDVP:APQ": "shimmer", "Shimmer:DDA": "shimmer",
    "NHR": "noise in the voice", "HNR": "harmonicity",
    "spread1": "pitch variation", "spread2": "pitch variation", "D2": "voice variation",
}

_JARGON_PLAIN = {
    "cosine similarity": "closeness",
    "tf-idf": "text matching",
    "feasibility score": "fit",
    "feasibility": "fit",
    "threshold": "cut-off point",
    "probabilities": "likelihoods",
    "probability": "likelihood",
    "cosine": "closeness",
    "tokens": "words",
    "token": "word",
}


def _plain_case_phrases(case: dict) -> str:
    """Describe a case's features qualitatively — never with values."""
    feats = case.get("llm_features") or {}
    ranges = case.get("ranges") or {}
    phrases: list[str] = []
    for name, value in list(feats.items())[:10]:
        bounds = ranges.get(name) or {}
        healthy, pd = bounds.get("healthy"), bounds.get("pd")
        if not (isinstance(healthy, (list, tuple)) and len(healthy) == 2
                and isinstance(pd, (list, tuple)) and len(pd) == 2):
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        word = _FEATURE_PLAIN.get(name, "this voice feature")
        in_healthy = healthy[0] <= v <= healthy[1]
        in_pd = pd[0] <= v <= pd[1]
        if in_pd and not in_healthy:
            phrases.append(f"{word} is in the range more typical of Parkinson's voices")
        elif in_healthy and not in_pd:
            phrases.append(f"{word} is in the typical healthy range")
        elif in_healthy and in_pd:
            phrases.append(f"{word} is in a range shared by both groups")
        else:
            phrases.append(f"{word} sits outside both typical ranges")
    # Many dataset columns map to the same plain feature (five jitter
    # variants, five shimmer variants) — say each distinct finding once.
    return "; ".join(list(dict.fromkeys(phrases))[:5])


def _plain_english(text: str) -> str:
    """Scrub an answer into plain words: no numbers, code names or jargon.

    Safety net on top of the LLM prompt instructions — whatever the model
    (or the extractive fallback) produces, the UI only ever shows normal
    English sentences.
    """
    if not text:
        return text
    out = text

    def _code_span(m: re.Match) -> str:
        inner = m.group(1)
        if re.search(r"\d", inner):
            return " "
        cleaned = inner.replace("_", " ").strip()
        return cleaned if cleaned else " "

    out = re.sub(r"`([^`]*)`", _code_span, out)
    out = re.sub(r"\b(?:knowledge|backend|docs)/[^\s)]+", "the library notes", out)
    for raw, plain in _FEATURE_PLAIN.items():
        out = out.replace(raw, plain)
    out = re.sub(r"\b[A-Za-z][A-Za-z0-9]*:[A-Za-z][^\s]*", " ", out)
    out = re.sub(r"\b([A-Za-z]+(?:_[A-Za-z]+)+)\b", lambda m: m.group(1).replace("_", " "), out)
    for jargon, plain in _JARGON_PLAIN.items():
        out = re.sub(rf"\b{re.escape(jargon)}\b", plain, out, flags=re.I)
    out = re.sub(r"\b\d[\d,]*(?:\.\d+)?(?:\s*(?:\.\.|-|–|—|to)\s*\d[\d,]*(?:\.\d+)?)?\s*%?", " ", out)
    out = re.sub(r"\b\.\d+\b", " ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    out = re.sub(r"(?m)^\s*[.,;:]\s*", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _extractive_answer(question: str, items: list[dict], case_note: str = "") -> str:
    """Assemble a grounded answer from retrieved passages (mock mode).

    Picks the lines with the strongest keyword overlap with the question
    (in original passage order) instead of calling a model that cannot run
    offline. Deterministic and always traceable to ``sources``.
    """
    if not items:
        base = "I could not find this in the project library, but here is what stands out in the selected case."
        if case_note.strip():
            return _plain_english(f"{base} For this case: {case_note.strip().rstrip('.')}.")
        return base
    keywords = {
        w for w in re.findall(r"[a-z0-9]+", question.lower())
        if len(w) > 2 and w not in _ASK_STOPWORDS
    }

    def _segments(item: dict) -> list[str]:
        # Markdown sources are hard-wrapped: join physical lines into
        # flowing text, keep the heading as its own segment, then split
        # on sentence boundaries so answers are whole sentences.
        segments: list[str] = []
        body_lines: list[str] = []

        def flush_body() -> None:
            if not body_lines:
                return
            flat = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
            body_lines.clear()
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", flat):
                sent = sent.strip()
                if sent:
                    segments.append(sent)

        for raw_line in (item.get("text") or "").splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                flush_body()
                heading = re.sub(r"^#{1,6}\s*", "", stripped).strip()
                if heading:
                    segments.append(heading)
                continue
            line = stripped.lstrip("-").strip()
            if line:
                body_lines.append(line)
        flush_body()
        return segments

    def _hits(segment: str) -> int:
        tokens = set(re.findall(r"[a-z0-9]+", segment.lower()))
        return sum(
            1 for kw in keywords
            if kw in tokens
            or any(len(t) >= 4 and (t.startswith(kw) or kw.startswith(t)) for t in tokens)
        )

    # Answer primarily from the top-ranked passage (it won retrieval for a
    # reason); only fall back to other passages when it has no segment
    # matching the question. Within the passage, keep its heading plus the
    # two best-matching body sentences in original order.
    lines: list[str] = []
    for item in items:
        segments = _segments(item)
        if not segments:
            continue
        first_line = next(
            (ln.strip() for ln in (item.get("text") or "").splitlines() if ln.strip()),
            "",
        )
        has_heading = first_line.startswith("#")
        heading = segments[0] if has_heading else None
        body = segments[1:] if has_heading else segments

        def _penalty(seg: str) -> int:
            # Prefer sentences a lay reader can follow as-is: no digits,
            # code names or file paths.
            return 2 if (re.search(r"\d", seg) or "`" in seg or "_" in seg or "/" in seg) else 0

        scored = [
            (_hits(seg) - _penalty(seg), i, seg)
            for i, seg in enumerate(body) if _hits(seg)
        ]
        if not scored and item is not items[0]:
            continue
        if scored:
            chosen = sorted(scored, key=lambda s: (-s[0], s[1]))[:2]
            chosen.sort(key=lambda s: s[1])
            body_lines = [seg for _, _, seg in chosen]
        else:
            body_lines = body[:2]
        lines = ([heading] if heading else []) + body_lines
        if lines:
            break
    if not lines:
        lines = _segments(items[0])[:2]
    parts = [line if line.endswith((".", "!", "?")) else line + "." for line in lines]
    answer = " ".join(parts)
    while len(answer) > 800 and len(parts) > 1:
        parts.pop()
        answer = " ".join(parts)
    if case_note.strip():
        answer = f"{answer}\n\nFor this case: {case_note.strip().rstrip('.')}."
    return _plain_english(answer)


@app.post("/api/ask")
def ask(body: AskBody):
    """RAG Q&A over knowledge/ + optional case context.

    Retrieval is relevance-filtered: questions with no matching passage get
    an honest no-match answer (empty ``sources``) instead of irrelevant
    context being forced into the prompt. Answers are written for a
    non-technical reader: plain everyday English, no numbers, scores,
    measurements, file names or technical jargon (enforced in the prompt
    and scrubbed on the way out). In real mode a hosted model (Groq when
    configured) writes the answer grounded only in the retrieved passages;
    when that endpoint is unreachable the answer falls back to plain
    library passages with ``fallback_used=true``. In mock mode the answer
    is assembled extractively from the retrieved passages.
    """
    q = body.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="question is empty")
    if not body.case_id and re.fullmatch(r"(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))[!. ]*", q.lower()):
        return {
            "question": q,
            "answer": (
                "Hello! I can explain the voice features in plain words, how "
                "the screening system reaches its answer, what the checker "
                "looks for, or what stands out in a selected case. Try asking: "
                "What is jitter? or How does the system decide?"
            ),
            "sources": [],
            "mode": settings.llm_mode,
            "fallback_used": False,
        }
    items = rag.retrieve_context(q, k=4)
    context = "\n\n".join(
        f"[{it.get('source_id', 'knowledge')}]\n{it.get('text', '')}" for it in items
    )
    case_phrases = ""
    case_note = ""
    if body.case_id:
        ml_agent._ensure_loaded()  # noqa: SLF001
        c = ml_agent._cases.get(body.case_id)  # noqa: SLF001
        if c is None:
            raise HTTPException(status_code=404, detail="case not found")
        # Qualitative only: raw measurements and ranges never enter the
        # prompt or the answer — the model (and reader) only see plain
        # descriptions like "jitter is in the typical healthy range".
        case_phrases = _plain_case_phrases(c)
        if case_phrases:
            case_note = (
                "\n\nAbout the selected case (describe only in plain words; "
                f"never quote values): {case_phrases}"
            )
    mode = str(settings.llm_mode).lower()
    sources = [it.get("source_id") for it in items]
    # No relevant passage and no case context: say so instead of forcing
    # irrelevant context into the prompt (the old top-k-always behaviour).
    if not items and not case_note:
        return {
            "question": q,
            "answer": (
                "No relevant passages were found in the knowledge base for "
                "this question. Try asking about voice biomarkers (jitter, "
                "shimmer, PPE, HNR/NHR), the agent pipeline, Tree-of-Thought, "
                "the Critic, or the memory layers."
            ),
            "sources": [],
            "mode": settings.llm_mode,
            "fallback_used": False,
        }
    if mode == "mock":
        # Offline default: answer extractively from the retrieved passages
        # (labelled MOCK in the UI) rather than the classification mock's
        # canned JSON, which never addressed the question at all.
        return {
            "question": q,
            "answer": _extractive_answer(q, items, case_phrases),
            "sources": sources,
            "mode": settings.llm_mode,
            "fallback_used": False,
        }
    system = (
        "You explain a Parkinson's voice-screening teaching prototype to a "
        "non-technical reader. Write in plain, everyday English with short, "
        "friendly sentences. Answer ONLY from the context provided; if the "
        "context does not contain the answer, say so plainly and suggest a "
        "related topic the reader could ask about instead.\n"
        "Strict rules:\n"
        "- Never include numbers, percentages, scores, measurements, units, "
        "file names, code names or dataset column names. If the context "
        "mentions a value, describe the idea in words instead (for example "
        "'a little higher than usual' rather than any figure).\n"
        "- Avoid technical jargon such as TF-IDF, cosine, threshold, "
        "feasibility, probability or tokens. Use simple names for voice "
        "features: jitter, shimmer, pitch, noise in the voice, voice "
        "complexity, pitch irregularity.\n"
        "- Aim for a short answer: a few sentences, or at most four short "
        "bullet points with no numbers.\n"
        "- This is a teaching prototype, not a medical device: do not give "
        "medical advice or diagnostic conclusions about individual patients."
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
        answer = _plain_english((result.text or "").strip())
        if not answer:
            raise RuntimeError("empty LLM answer")
        if "mock deterministic response" in answer.lower():
            raise RuntimeError("mock client cannot answer questions")
    except Exception:
        fallback_used = True
        answer = (
            "The AI service is unavailable right now, so here is what the "
            "project library says instead: "
            + _extractive_answer(q, items, case_phrases)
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
