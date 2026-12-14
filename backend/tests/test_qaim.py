"""Acceptance tests for Qaim's half: reasoning methods, critic, memory,
policy adaptation, diagnosis orchestration and the log-only reporter."""
from __future__ import annotations

import importlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.agents.critic_agent import critic  # noqa: E402
from app.agents.diagnosis_agent import process_case  # noqa: E402
from app.agents.reporter_agent import write_report  # noqa: E402
from app.core.cancel import cancel_token  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.contract import (  # noqa: E402
    Case,
    LABEL_HEALTHY,
    LABEL_PD,
    REASONING_QAIM,
    STOP_HUMAN_STOP,
    STOP_REASONS,
    TRACE_KIND_CRITIC,
    TRACE_KIND_REACT_ACTION,
    TRACE_KIND_REACT_OBSERVATION,
    TRACE_KIND_REACT_THOUGHT,
    TRACE_KIND_REVISION,
    TRACE_KIND_TOT_BRANCH,
)
from app.core.llm import llm  # noqa: E402
from app.core.memory import EpisodicMemory, memory  # noqa: E402
from app.core.policy import policy  # noqa: E402
from app.core.shared_state import state  # noqa: E402
from app.ml.ml_agent import ml_agent  # noqa: E402
from app.reasoning import REGISTRY  # noqa: E402


def _pick_case_a() -> str:
    """Resolve a real case id from the loaded dataset (works for both the
    vendored UCI CSV and the synthetic fixture - no hardcoded ids)."""
    ml_agent._ensure_loaded()  # noqa: SLF001
    for cid in ml_agent._cases:  # noqa: SLF001
        if ml_agent._cases[cid].get("llm_features"):  # noqa: SLF001
            return cid
    raise AssertionError("no cases with features available from the ML agent")


CASE_A = _pick_case_a()


def _real_case(case_id: str = CASE_A) -> Case:
    record = ml_agent.get_features(case_id)
    assert record.get("llm_features"), f"case {case_id} is unavailable"
    return Case(
        case_id=case_id,
        subject_id=str(record.get("subject_id") or case_id.split("::")[0]),
        recording_id=str(record.get("recording_id") or "unknown"),
        llm_features={str(k): float(v) for k, v in record["llm_features"].items()},
        ranges=record.get("ranges") or {},
    )


@pytest.fixture()
def clean_state():
    """Isolate tests that mutate the persisted policy and memories."""
    saved_policy = policy.get()
    saved_episodes = memory.episodic.entries()
    saved_short = memory.short_term.window()
    policy.reset()
    memory.episodic.clear()
    memory.short_term.clear()
    try:
        yield
    finally:
        policy.update(saved_policy.model_dump(), "test restore")
        memory.episodic._entries = saved_episodes
        memory.episodic._persist()
        memory.short_term._entries = saved_short


def _kinds(result):
    return [entry.get("kind") for entry in result.trace]


# ---------------------------------------------------------------------- reasoning

def test_qaim_methods_use_the_llm_and_cite_real_features(clean_state):
    case = _real_case()
    for method in REASONING_QAIM:
        result = REGISTRY[method](case, None)
        assert result.label in (LABEL_PD, LABEL_HEALTHY), method
        assert 0.0 <= result.confidence <= 1.0, method
        assert result.steps >= 1, method
        assert result.calls >= 1, f"{method} never called the LLM"
        assert result.tokens >= 0, method
        assert set(result.cited_values) <= set(case.llm_features), method
        assert result.trace, method


def test_tot_trace_has_one_branch_per_hypothesis(clean_state):
    result = REGISTRY["tot"](_real_case(), None)
    branches = [
        entry
        for entry in result.trace
        if entry.get("kind") == TRACE_KIND_TOT_BRANCH and "selected" in (entry.get("data") or {})
    ]
    assert len(branches) == 3
    assert {entry["data"]["branch"] for entry in branches} == {"PD", "HEALTHY", "UNCERTAIN"}
    assert sum(1 for entry in branches if entry["data"]["selected"]) == 1


def test_react_trace_has_thought_action_observation(clean_state):
    result = REGISTRY["react"](_real_case(), None)
    kinds = _kinds(result)
    assert TRACE_KIND_REACT_THOUGHT in kinds
    assert TRACE_KIND_REACT_ACTION in kinds
    assert TRACE_KIND_REACT_OBSERVATION in kinds
    tools = [entry["data"]["tool"] for entry in result.trace if entry.get("kind") == TRACE_KIND_REACT_ACTION]
    assert tools, "ReAct ran no tool"


def test_tot_react_combines_tot_branches_and_react_steps(clean_state):
    result = REGISTRY["tot_react"](_real_case(), None)
    kinds = _kinds(result)
    assert TRACE_KIND_TOT_BRANCH in kinds
    assert TRACE_KIND_REACT_THOUGHT in kinds
    assert TRACE_KIND_REACT_ACTION in kinds


def test_react_reflection_critic_and_revision_trace(clean_state):
    result = REGISTRY["react_reflection"](_real_case(), memory)
    kinds = _kinds(result)
    assert TRACE_KIND_CRITIC in kinds
    assert TRACE_KIND_REVISION in kinds
    revisions = sum(1 for entry in result.trace if entry.get("kind") == TRACE_KIND_REVISION)
    assert 1 <= revisions <= 2
    critic_entries = [entry for entry in result.trace if entry.get("kind") == TRACE_KIND_CRITIC]
    assert critic_entries[0]["data"]["approved"] is False
    assert result.cited_values


def test_react_stops_at_max_steps(monkeypatch, clean_state):
    def always_tool(messages, temperature=0.0, json_schema=None, tag="", sample_index=0):
        from app.core.contract import LLMResult
        text = json.dumps({"thought": "look again", "action": "get_features", "action_input": {}})
        return LLMResult(text=text, tokens_in=1, tokens_out=1, latency_s=0.0)

    monkeypatch.setattr(llm, "chat", always_tool)
    result = REGISTRY["react"](_real_case(), None)
    assert result.steps == 5
    final = [entry for entry in result.trace if entry.get("kind") == TRACE_KIND_REACT_OBSERVATION][-1]
    assert final["data"]["stop_reason"] == "max_steps"


def test_cancel_token_stops_react(clean_state):
    cancel_token.set("acceptance test")
    try:
        result = REGISTRY["react"](_real_case(), None)
    finally:
        cancel_token.reset()
    assert result.steps == 0
    assert result.confidence <= 0.5
    final = [entry for entry in result.trace if entry.get("kind") == TRACE_KIND_REACT_OBSERVATION][-1]
    assert final["data"]["stop_reason"] == STOP_HUMAN_STOP


# ---------------------------------------------------------------------- memory

def test_short_term_memory_is_marked_used(clean_state):
    case = _real_case()
    entry = memory.short_term.add(
        {"case_id": CASE_A, "method": "io", "label": "PD", "confidence": 0.8,
         "stop_reason": "max_revisions", "revisions": 2}
    )
    REGISTRY["react"](case, memory)
    assert f"short_term:{entry['id']}" in memory.used_entries


def test_episodic_similarity_search_orders_by_distance(tmp_path):
    store = EpisodicMemory(str(tmp_path / "episodic.json"))
    case = _real_case()
    near = dict(case.llm_features)
    far = {feature: value * 10.0 for feature, value in case.llm_features.items()}
    store.add({"case_id": "far", "features": far, "fix": "none"})
    store.add({"case_id": "near", "features": near, "fix": "re-run"})
    ranked = store.find_similar(case, k=2)
    assert [entry["case_id"] for entry in ranked] == ["near", "far"]
    assert ranked[0]["distance"] <= ranked[1]["distance"]


# ---------------------------------------------------------------------- policy

def test_policy_update_logs_adaptation(clean_state):
    before = policy.get()
    policy.update({"threshold": 0.41, "mandatory_tools": ["get_feature_importance"]}, "acceptance test")
    after = policy.get()
    assert after.threshold == pytest.approx(0.41)
    assert after.mandatory_tools == ["get_feature_importance"]
    assert after != before
    events = []
    with open(os.path.join(settings.logs_dir, "events.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    adaptation = [event for event in events if event.get("tag") == "ADAPTATION"]
    assert adaptation
    assert adaptation[-1]["data"]["reason"] == "acceptance test"


# ---------------------------------------------------------------------- diagnosis + reporter

def test_process_case_adapts_and_report_is_grounded(clean_state):
    case = _real_case()
    session_id = "pytest_qaim"
    state.set(f"session_start:{session_id}", 0.0)
    state.set(f"session_cases:{session_id}", [CASE_A, session_id])

    result = process_case(CASE_A, method="io", use_critic=True)

    assert result.stop_reason in STOP_REASONS
    assert result.revisions <= 2
    assert result.result.label in (LABEL_PD, LABEL_HEALTHY)
    assert result.result.trace
    assert 0.0 <= result.result.confidence <= 1.0

    adapted = policy.get()
    # Threshold must be a valid probability. Its value comes from either the
    # train-tuned threshold in models/meta.json or a later ADAPTATION event
    # (the direction depends on the tuned value, so no fixed side of 0.5).
    assert 0.0 <= adapted.threshold <= 1.0
    assert "get_feature_importance" in adapted.mandatory_tools
    assert "find_similar_cases" in adapted.mandatory_tools

    assert memory.episodic.entries(), "Critic rejection was not stored in episodic memory"
    assert any(entry.get("case_id") == CASE_A for entry in memory.episodic.entries())
    assert memory.short_term.window()

    ml_result = ml_agent.run_ml_model(CASE_A)
    review = critic.review(case, result.result)
    assert ml_result.label in (LABEL_PD, LABEL_HEALTHY)
    assert isinstance(review.approved, bool)

    path = write_report(session_id)
    try:
        text = open(path, "r", encoding="utf-8").read()
        assert "[log:" in text
        assert "[UNSUPPORTED]" not in text
        verification = critic.verify_report(path)
        assert verification["approved"] is True
        assert verification["unsupported"] == []
    finally:
        os.remove(path)
