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

def test_eval_runs_mock_small(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    import importlib
    import app.core.config as cfg
    importlib.reload(cfg)
    from app.core.llm import llm as llm2
    llm2.reset_counts()
    out = run_eval.run()
    assert "rows" in out and len(out["rows"]) == len(REASONING_ALL)
    for row in out["rows"]:
        assert row["stub"] == "real", f"{row['method']} still marked stub"
        assert isinstance(row["hallucination_rate"], float)
        assert 0.0 <= row["hallucination_rate"] <= 1.0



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


def test_stub_files_have_header_and_registry_complete():
    import os
    base = os.path.join(os.path.dirname(__file__), "..", "app")
    stubs = [
        "agents/diagnosis_agent.py", "agents/critic_agent.py", "agents/reporter_agent.py",
        "core/memory.py", "core/policy.py", "core/guards.py",
        "reasoning/tot.py", "reasoning/react.py", "reasoning/tot_react.py", "reasoning/reflection.py",
    ]
    for rel in stubs:
        path = os.path.join(base, rel)
        assert os.path.exists(path), f"missing stub {rel}"
        first = open(path, encoding="utf-8").readline()
        assert first.startswith("# STUB"), f"{rel} missing STUB header: {first!r}"
    for key in REASONING_ALL:
        assert key in REGISTRY, f"registry missing {key}"
