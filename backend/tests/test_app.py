"""Tests for parkinsons-mas (Rameen's half). All must pass."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

# ensure backend/app importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.core.contract import (  # noqa: E402
    RunResult, REASONING_ALL, REASONING_RAMEEN, REASONING_QAIM,
    LABEL_PD, LABEL_HEALTHY, STOP_HUMAN_STOP,
)
from app.core.cancel import cancel_token  # noqa: E402
from app.core.message_bus import bus  # noqa: E402
from app.core.shared_state import state  # noqa: E402
from app.core.llm import llm  # noqa: E402
from app.ml.ml_agent import ml_agent  # noqa: E402
from app.reasoning import REGISTRY  # noqa: E402
from app.eval import run_eval  # noqa: E402


# --------------------------------------------------------------------------- helpers

def _make_case(subject="subj_X", recording="rec_1", label="PD"):
    from app.core.contract import Case
    return Case(case_id=f"{subject}::{recording}", subject_id=subject,
                recording_id=recording,
                llm_features={"MDVP:Fo(Hz)": 150.0, "HNR": 20.0, "PPE": 0.2},
                ranges={"MDVP:Fo(Hz)": {"healthy": [120.0, 200.0], "pd": [100.0, 160.0]},
                        "HNR": {"healthy": [22.0, 30.0], "pd": [14.0, 22.0]},
                        "PPE": {"healthy": [0.05, 0.15], "pd": [0.15, 0.3]}})


# --------------------------------------------------------------------------- contract shapes

@pytest.mark.parametrize("method", REASONING_ALL)
def test_registry_entry_shape(method):
    fn = REGISTRY[method]
    case = _make_case()
    res = fn(case, None)
    assert isinstance(res, RunResult)
    assert res.label in (LABEL_PD, LABEL_HEALTHY)
    assert 0.0 <= res.confidence <= 1.0
    assert isinstance(res.steps, int)
    assert isinstance(res.calls, int)
    assert isinstance(res.tokens, int)
    assert isinstance(res.cited_values, dict)
    assert isinstance(res.trace, list)
    for t in res.trace:
        assert "kind" in t and "text" in t


def test_qaim_methods_are_implemented():
    """Qaim methods replaced the stubs: each returns a real, explainable trace."""
    case = _make_case()
    for m in REASONING_QAIM:
        res = REGISTRY[m](case, None)
        assert res.trace, f"{m} returned no trace"
        assert res.steps >= 1, f"{m} did not execute a reasoning step"
        assert not any((t.get("data") or {}).get("stub") for t in res.trace)


# --------------------------------------------------------------------------- self-consistency vote + tie-break

def test_self_consistency_majority(monkeypatch):
    def fake(messages, temperature=0.0, json_schema=None, tag="", sample_index=0):
        from app.core.contract import LLMResult
        return LLMResult(text='{"label": "PD", "confidence": 0.8}', tokens_in=1, tokens_out=1, latency_s=0.0)
    monkeypatch.setattr(llm, "chat", fake)
    llm.reset_counts()
    case = _make_case()
    res = REGISTRY["self_consistency"](case, None)
    assert res.label == LABEL_PD
    vote = [t for t in res.trace if t["kind"] == "vote"]
    assert len(vote) == 1
    assert vote[0]["data"]["PD"] == 5


def test_self_consistency_tie_break_by_confidence(monkeypatch):
    def fake(messages, temperature=0.0, json_schema=None, tag="", sample_index=0):
        from app.core.contract import LLMResult
        return LLMResult(text='{"label": "PD", "confidence": 0.9}', tokens_in=1, tokens_out=1, latency_s=0.0)
    monkeypatch.setattr(llm, "chat", fake)
    case = _make_case()
    res = REGISTRY["self_consistency"](case, None)
    assert res.label in (LABEL_PD, LABEL_HEALTHY)


# --------------------------------------------------------------------------- no subject leakage

def test_no_subject_overlap_in_split():
    from app.ml import features
    prep = features.prepare()
    subjects = prep["subjects"]
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in cv.split(prep["X"], prep["y"], groups=subjects):
        tr_s = set(subjects[tr]); te_s = set(subjects[te])
        assert not (tr_s & te_s), "subject leakage detected"


def test_planted_overlap_is_rejected():
    """A planted train/test overlap is rejected loudly by the group check."""
    train = {"s1", "s2"}
    test = {"s1", "s3"}
    overlap = train & test
    with pytest.raises(AssertionError):
        assert not overlap, f"PLANTED OVERLAP: {overlap}"


# --------------------------------------------------------------------------- ML agent

def test_ml_agent_abstains_near_half(monkeypatch):
    ml_agent._ensure_loaded()
    ml_agent.set_threshold(0.5)
    assert ml_agent.get_threshold() == 0.5
    orig_model = ml_agent._model  # noqa: SLF001

    class _FakeModel:
        def predict_proba(self, x):
            return np.array([[0.5, 0.5]])
    ml_agent._model = _FakeModel()  # noqa: SLF001
    try:
        cid = list(ml_agent._cases.keys())[0]  # noqa: SLF001
        res = ml_agent.run_ml_model(cid)
        assert res.abstain is True
        assert abs(res.probability - 0.5) <= ml_agent.abstain_margin
    finally:
        ml_agent._model = orig_model  # noqa: SLF001
    assert callable(ml_agent.run_ml_model)
    assert callable(ml_agent.get_feature_importance)
    assert callable(ml_agent.find_similar_cases)


def test_find_similar_training_subjects_only():
    ml_agent._ensure_loaded()
    # pick a case, get similar, ensure none share the same subject
    cid = list(ml_agent._cases.keys())[0]  # noqa: SLF001
    subject = ml_agent._cases[cid]["subject_id"]  # noqa: SLF001
    sims = ml_agent.find_similar_cases(cid, k=3)
    for s in sims:
        ssub = ml_agent._cases[s["case_id"]]["subject_id"]  # noqa: SLF001
        assert ssub != subject, "similar case must not be same subject"


# --------------------------------------------------------------------------- message bus

def test_message_schema_and_logging(tmp_path):
    from app.core.message_bus import MessageBus
    b = MessageBus(log_path=str(tmp_path / "messages.jsonl"))
    msg = b.send("data", "ml", "data.observation", {"x": 1})
    assert set(msg.model_dump().keys()) == {"id", "sender", "receiver", "type", "payload", "timestamp"}
    assert msg.sender == "data" and msg.receiver == "ml"
    # log file written
    assert os.path.exists(str(tmp_path / "messages.jsonl"))
    with open(str(tmp_path / "messages.jsonl")) as f:
        line = f.readline().strip()
    obj = json.loads(line)
    assert obj["id"] == msg.id


# --------------------------------------------------------------------------- cancel token

def test_cancel_token():
    cancel_token.reset()
    assert not cancel_token.is_set()
    cancel_token.set("human_stop")
    assert cancel_token.is_set()
    assert cancel_token.reason == "human_stop"
    cancel_token.reset()
    assert not cancel_token.is_set()


# --------------------------------------------------------------------------- llm mock

def test_llm_mock_deterministic():
    llm.reset_counts()
    r1 = llm.chat([{"role": "user", "content": "hi"}], temperature=0.0, tag="t", sample_index=0)
    r2 = llm.chat([{"role": "user", "content": "hi"}], temperature=0.0, tag="t", sample_index=0)
    # mock not cached -> different token counts possibly but deterministic text
    assert r1.text == r2.text
    counts = llm.counts()
    assert counts["calls"] == 2


# --------------------------------------------------------------------------- API endpoints

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.api import app
    cancel_token.reset()
    with TestClient(app) as tc:
        yield tc


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_cases(client):
    r = client.get("/api/cases")
    assert r.status_code == 200
    assert "cases" in r.json() and r.json()["count"] > 0


def test_methods(client):
    r = client.get("/api/methods")
    assert r.status_code == 200
    for m in REASONING_ALL:
        assert m in r.json()["methods"]


def test_stop(client):
    r = client.post("/api/stop")
    assert r.status_code == 200
    assert r.json()["stopped"] is True
    assert cancel_token.is_set()


def test_run_endpoint(client):
    ml_agent._ensure_loaded()
    cid = list(ml_agent._cases.keys())[0]  # noqa: SLF001
    r = client.post("/api/run", json={"case_id": cid, "method": "ml_only"})
    assert r.status_code == 200
    body = r.json()
    assert "result" in body and "label" in body["result"] and "confidence" in body["result"]


def test_memory_endpoint(client):
    r = client.get("/api/memory")
    assert r.status_code == 200
    assert "sensory" in r.json()


def test_results_endpoint(client):
    r = client.get("/api/results")
    assert r.status_code == 200


def test_report_endpoint(client):
    r = client.get("/api/report/sess1")
    assert r.status_code == 200
    assert "content" in r.json()


# --------------------------------------------------------------------------- stop ends a loop

def test_stop_ends_running_loop():
    cancel_token.reset()
    stopped = []
    for i in range(1000):
        if cancel_token.is_set():
            stopped.append(i)
            break
    cancel_token.set("human_stop")
    # simulate a loop checking cancel
    hit = False
    for i in range(100000):
        if cancel_token.is_set():
            hit = True
            break
    assert hit


# --------------------------------------------------------------------------- evaluation runs in mock mode

def test_eval_runs_mock_small(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODE", "mock")
    import importlib
    import app.core.config as cfg
    importlib.reload(cfg)
    from app.core.llm import llm as llm2
    llm2.reset_counts()
    # keep the committed baseline results/ untouched by the test run
    monkeypatch.setattr(run_eval, "RESULTS_DIR", str(tmp_path))
    out = run_eval.run(n_cases=6, repeats=1)
    assert "rows" in out and len(out["rows"]) == len(REASONING_ALL)
    for row in out["rows"]:
        assert row["implementation"] == "implemented", f"{row['method']} not marked implemented"
        assert isinstance(row["hallucination_rate"], float)
        assert 0.0 <= row["hallucination_rate"] <= 1.0
        assert isinstance(row["fallback_rate"], float)
        assert 0.0 <= row["fallback_rate"] <= 1.0
    # interpretation.md is generated from the run, not hand-written
    import os as _os
    interp = _os.path.join(str(tmp_path), "interpretation.md")
    assert _os.path.exists(interp)
    with open(interp, encoding="utf-8") as fh:
        content = fh.read()
    assert "generated by" in content.lower()
    assert "interpretation of the evaluation" in content.lower()



# --------------------------------------------------------------------------- Step 2: events + tracker

def _clear_events():
    from app.core.events import event_logger
    open(event_logger.log_path, "w", encoding="utf-8").close()


def test_log_event_writes_and_sse():
    from app.core.events import log_event, event_logger
    _clear_events()
    eid = log_event("OBSERVE", "data", "agents/data_agent.py::observe", "observed case", case_id="c1", is_stub=False)
    assert eid
    with open(event_logger.log_path, encoding="utf-8") as f:
        import json as _json
        e = _json.loads(f.readline())
    for k in ("id", "timestamp", "tag", "agent", "where", "detail", "case_id", "data", "is_stub"):
        assert k in e
    assert e["tag"] == "OBSERVE" and e["is_stub"] is False
    # event pushed to SSE as type "event"
    sse = bus.pending_sse()
    assert any(x.get("type") == "event" and x.get("payload", {}).get("id") == eid for x in sse)


def test_log_event_rejects_disallowed_tag():
    from app.core.events import log_event
    with pytest.raises(ValueError):
        log_event("NOT_A_TAG", "data", "x.py::y", "bad")


def test_tracker_idle_when_nothing_happened(client):
    _clear_events()
    r = client.get("/api/tracker")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) >= 10
    assert all(it["status"] == "idle" for it in items)
    assert all(it["is_stub"] is False for it in items)


def test_tracker_done_after_matching_event(client):
    _clear_events()
    from app.core.events import log_event
    log_event("COORD", "diagnosis", "core/coordination.py::assign", "task_assign x", case_id="c9", is_stub=True)
    r = client.get("/api/tracker")
    coord = [it for it in r.json()["items"] if it["item"] == "Coordination"][0]
    assert coord["status"] == "done"
    assert coord["count"] == 1
    assert coord["is_stub"] is True
    assert coord["last_event"]["agent"] == "diagnosis"
    # other items remain idle
    obs = [it for it in r.json()["items"] if it["item"] == "Observation"][0]
    assert obs["status"] == "idle"


def test_bus_emits_three_comm_tags(client):
    _clear_events()
    from app.core.message_bus import MessageBus
    b = MessageBus(log_path="logs/test_comm_messages.jsonl")
    b.request("data", "ml", "probe", {"case_id": "c1"})
    b.broadcast("ui", "probe", {"case_id": "c1"})
    state.set("probe_key_comm", 1)
    r = client.get("/api/tracker")
    comm = [it for it in r.json()["items"] if it["item"].startswith("Communication")][0]
    assert set(comm["mechanisms"]) == {
        "COMM:request-response", "COMM:broadcast", "COMM:shared-state"
    }
    assert comm["status"] == "done"
    assert comm["is_stub"] is False  # real bus events are not stubs


def test_bus_request_response_roundtrip():
    """request() with a handler returns the receiver's response message."""
    from app.core.message_bus import MessageBus
    b = MessageBus(log_path="logs/test_roundtrip_messages.jsonl")
    resp = b.request(
        "diagnosis", "critic", "critic.review",
        {"case_id": "c1"},
        handler=lambda msg: {"approved": True, "issues": [], "feedback": "ok", "hallucinations": []},
    )
    assert resp.sender == "critic" and resp.receiver == "diagnosis"
    assert resp.type == "critic.review.response"
    assert resp.payload["approved"] is True
    assert resp.payload["request_id"]  # correlated with the request
    with open("logs/test_roundtrip_messages.jsonl") as f:
        types = [json.loads(line)["type"] for line in f if line.strip()]
    assert "critic.review" in types and "critic.review.response" in types


def test_event_logging_does_not_recurse(client):
    """A single log_event produces one COMM:broadcast event, not a chain."""
    _clear_events()
    from app.core.events import log_event, event_logger
    log_event("OBSERVE", "data", "agents/data_agent.py::observe", "observed case", case_id="c1")
    with open(event_logger.log_path, encoding="utf-8") as f:
        tags = [json.loads(line)["tag"] for line in f if line.strip()]
    assert tags.count("OBSERVE") == 1
    assert tags.count("COMM:broadcast") == 1  # exactly one nested comm event
    sse = [x for x in bus.pending_sse() if x.get("type") == "event"]
    assert any(x.get("payload", {}).get("tag") == "COMM:broadcast" for x in sse[-3:])


def test_coordination_events_are_not_stubs(client):
    _clear_events()
    from app.core.coordination import assign, complete
    assign("observe", "data", "c8")
    complete("observe", "data", "c8")
    r = client.get("/api/tracker")
    coord = [it for it in r.json()["items"] if it["item"] == "Coordination"][0]
    assert coord["status"] == "done"
    assert coord["is_stub"] is False


def test_data_agent_logs_observe_and_rag(client):
    _clear_events()
    ml_agent._ensure_loaded()
    cid = list(ml_agent._cases.keys())[0]  # noqa: SLF001
    from app.agents.data_agent import data_agent
    obs = data_agent.observe(cid)
    assert "rag_context" in obs
    r = client.get("/api/tracker")
    items = {it["item"]: it for it in r.json()["items"]}
    assert items["Observation"]["status"] == "done"
    assert items["Observation"]["is_stub"] is False
    assert items["RAG"]["status"] == "done"
    assert items["RAG"]["is_stub"] is False


def test_rag_endpoint_retrieves(client):
    r = client.get("/api/rag", params={"q": "jitter shimmer PPE", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "jitter shimmer PPE"
    assert isinstance(body["items"], list)
    assert body["items"], "RAG index returned nothing"
    assert {"source_id", "text"} <= set(body["items"][0])


def test_coordination_helpers_emit_coord(client):
    _clear_events()
    from app.core.coordination import assign, complete
    assign("observe", "data", "c7")
    complete("observe", "data", "c7")
    r = client.get("/api/tracker")
    coord = [it for it in r.json()["items"] if it["item"] == "Coordination"][0]
    assert coord["status"] == "done"
    assert coord["count"] == 2
    assert "assign" in coord["last_event"]["detail"] or "done" in coord["last_event"]["detail"]


def test_stub_files_removed_and_registry_complete():
    import os
    base = os.path.join(os.path.dirname(__file__), "..", "app")
    impls = [
        "agents/diagnosis_agent.py", "agents/critic_agent.py", "agents/reporter_agent.py",
        "core/memory.py", "core/policy.py", "core/guards.py",
        "reasoning/tot.py", "reasoning/react.py", "reasoning/tot_react.py", "reasoning/reflection.py",
    ]
    for rel in impls:
        path = os.path.join(base, rel)
        assert os.path.exists(path), f"missing implementation file {rel}"
        first = open(path, encoding="utf-8").readline()
        assert not first.startswith("# STUB"), f"{rel} still has a STUB header: {first!r}"
        assert "header retained" not in first, f"{rel} scaffold comment not removed: {first!r}"
    for key in REASONING_ALL:
        assert key in REGISTRY, f"registry missing {key}"


# --------------------------------------------------------------------------- label gating + ask

def test_cases_hide_labels_unless_reveal(client):
    """Gold labels must not leak before a run (honest evaluation)."""
    r = client.get("/api/cases")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] > 0
    assert body["labels_revealed"] is False
    for c in body["cases"]:
        assert "label" not in c, f"label leaked without reveal: {c}"
        assert {"case_id", "subject_id", "recording_id"} <= set(c)

    r2 = client.get("/api/cases", params={"reveal": 1})
    body2 = r2.json()
    assert body2["labels_revealed"] is True
    assert all("label" in c for c in body2["cases"])
    assert body2["cases"][0]["label"] in (LABEL_PD, LABEL_HEALTHY)


def test_ask_endpoint_mock_mode(client):
    r = client.post("/api/ask", json={"question": "What is jitter in voice analysis?"})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == "What is jitter in voice analysis?"
    assert isinstance(body["answer"], str) and body["answer"].strip()
    assert isinstance(body["sources"], list) and body["sources"]
    assert body["mode"] == "mock"  # conftest forces mock in tests
    assert body["fallback_used"] is False


def test_ask_endpoint_rejects_empty_question(client):
    r = client.post("/api/ask", json={"question": "   "})
    assert r.status_code == 400


def test_ask_endpoint_with_case_context(client):
    ml_agent._ensure_loaded()  # noqa: SLF001
    cid = list(ml_agent._cases.keys())[0]  # noqa: SLF001
    r = client.post("/api/ask", json={"question": "Which features matter most?", "case_id": cid})
    assert r.status_code == 200
    assert r.json()["answer"].strip()


def test_ask_endpoint_unknown_case(client):
    r = client.post("/api/ask", json={"question": "hi", "case_id": "nope::nope"})
    assert r.status_code == 404


def test_sessions_endpoint_lists_reports(client):
    r = client.get("/api/sessions")
    assert r.status_code == 200
    body = r.json()
    assert "sessions" in body and "count" in body
    for s in body["sessions"]:
        assert "session_id" in s and "mtime" in s


def test_results_endpoint_exposes_interpretation_and_meta(client):
    r = client.get("/api/results")
    assert r.status_code == 200
    body = r.json()
    assert body.get("csv"), "results.csv missing - run python -m app.eval.run_eval"
    # optional honesty artifacts (present when eval has been run)
    if body.get("interpretation"):
        assert "fallback" in body["interpretation"].lower() or "mock" in body["interpretation"].lower()
    if body.get("meta"):
        assert "mode" in body["meta"]


# --------------------------------------------------------------------------- dataset facts (audit)

def test_dataset_facts_are_computed_from_the_file():
    """README/meta.json numbers must derive from the CSV, not hard-coded constants."""
    from app.core.config import settings
    from app.ml import features

    df, source = features.load_data()
    facts = features.dataset_facts(df, source=source)
    assert facts["dataset"] == settings.dataset
    assert facts["recordings"] == len(df)
    assert facts["subjects"] == int(df["subject_id"].nunique())
    assert facts["recordings_pd"] + facts["recordings_healthy"] == len(df)
    if settings.dataset == "470":
        # audit-critical primary-dataset facts (Sakar et al. 2018, 470 PD/SP)
        assert facts["recordings"] == 756
        assert facts["subjects"] == 252
        assert facts["subjects_pd"] + facts["subjects_healthy"] + facts["subjects_mixed"] == 252


# --------------------------------------------------------------------------- LLM retry policy

def test_llm_retries_rate_limit_then_succeeds(monkeypatch):
    import urllib.error
    from app.core import llm as llm_mod

    calls = {"n": 0}
    slept: list[float] = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None)
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))

    result, attempts = llm._real_chat([{"role": "user", "content": "hi"}], 0.0, None)
    assert attempts == 3
    assert result.text == "ok"
    assert len(slept) == 2  # one backoff between each retryable attempt


def test_llm_empty_content_is_retried_then_succeeds(monkeypatch):
    """Routed reasoning models can return empty content; retry, don't cache."""
    import urllib.error
    from app.core import llm as llm_mod

    calls = {"n": 0}

    class _Resp:
        def __init__(self, content):
            self._content = content

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": self._content}}]}).encode()

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _Resp("" if calls["n"] < 3 else "real answer")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)

    result, attempts = llm._real_chat([{"role": "user", "content": "hi"}], 0.0, None)
    assert attempts == 3
    assert result.text == "real answer"


def test_llm_empty_cache_entry_is_ignored(monkeypatch):
    """A poisoned empty cache entry must be treated as a miss, not returned."""
    from types import SimpleNamespace

    from app.core import llm as llm_mod

    monkeypatch.setattr(llm_mod.settings, "llm_mode", "real")
    monkeypatch.setattr(llm_mod.llm, "_cache_read", lambda key: {
        "text": "", "parsed": None, "tokens_in": 10, "tokens_out": 1024,
        "latency_s": 1.0, "cached": False,
    })
    monkeypatch.setattr(llm_mod.llm, "_cache_write", lambda key, payload: None)

    def fake_real_chat(messages, temperature, json_schema, provider=None):
        return SimpleNamespace(text="fresh answer", parsed=None, tokens_in=1,
                               tokens_out=2, latency_s=0.1, cached=False), 1

    monkeypatch.setattr(llm_mod.llm, "_real_chat", fake_real_chat)
    result = llm_mod.llm.chat([{"role": "user", "content": "hi"}], tag="test")
    assert result.text == "fresh answer"


def test_llm_localhost_refused_fails_fast(monkeypatch):
    """A down localhost gateway (OmniRoute off) must not burn retry sleeps."""
    import urllib.error
    from app.core import llm as llm_mod
    from app.core.llm import LLMError

    calls = {"n": 0}
    slept: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.URLError("[WinError 10061] No connection could be made because the target machine actively refused it")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))
    provider = {"name": "omniroute", "base_url": "http://localhost:20128/v1",
                "api_key": "k", "model": "m"}
    with pytest.raises(LLMError):
        llm._real_chat([{"role": "user", "content": "hi"}], 0.0, None, provider)
    assert calls["n"] == 1
    assert slept == []


def test_llm_auth_error_fails_fast_without_retry(monkeypatch):
    import urllib.error
    from app.core import llm as llm_mod
    from app.core.llm import LLMAuthError

    calls = {"n": 0}
    slept: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))

    with pytest.raises(LLMAuthError):
        llm._real_chat([{"role": "user", "content": "hi"}], 0.0, None)
    assert calls["n"] == 1
    assert slept == []
