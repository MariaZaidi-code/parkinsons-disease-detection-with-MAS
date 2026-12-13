# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""ReAct reasoning (registry key ``react``).

Thought -> Action -> Observation. The available tools are the contract tools
``get_features``, ``run_ml_model``, ``get_feature_importance``,
``find_similar_cases`` and ``retrieve_context``. Tools listed in
``policy.mandatory_tools`` are executed before the agent is free to choose.

Stopping conditions, each logged as ``[STOP:<reason>]``:

* the agent returns a final answer (``final_answer``),
* the final confidence is >= 0.85 (``confidence_reached``),
* five steps have been used (``max_steps``),
* the 30 s time limit is reached (``timeout``),
* the global CancelToken is set (``human_stop``).

LLM decisions are strict JSON validated with pydantic, with one retry; invalid
output falls back to a deterministic tool order and a range/ML-based answer.
"""
from __future__ import annotations

import json
import os
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..core.config import settings
from ..core.contract import (
    Case,
    RunResult,
    TRACE_KIND_REACT_ACTION,
    TRACE_KIND_REACT_OBSERVATION,
    TRACE_KIND_REACT_THOUGHT,
)
from ..core.guards import grounded_citations
from ..core.policy import policy
from ..ml.ml_agent import ml_agent
from .common import (
    call_json,
    check_cancel,
    evidence_summary,
    log_loop,
    log_reason,
    log_stop,
    make_result,
    memory_context,
    now,
    render_features,
    render_ml,
    sanitize_evidence,
    top_evidence,
)

REACT_MAX_STEPS = 5
REACT_TIME_LIMIT_S = 30.0
CONFIDENCE_TARGET = 0.85
REACT_TOOLS = (
    "get_features",
    "run_ml_model",
    "get_feature_importance",
    "find_similar_cases",
    "retrieve_context",
)
ACTIONS = REACT_TOOLS + ("final_answer",)


class ReactDecision(BaseModel):
    thought: str = ""
    action: Literal[
        "get_features",
        "run_ml_model",
        "get_feature_importance",
        "find_similar_cases",
        "retrieve_context",
        "final_answer",
    ]
    action_input: dict[str, Any] = Field(default_factory=dict)
    label: Literal["PD", "HEALTHY"] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    cited_values: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _final_requires_answer(self) -> "ReactDecision":
        if self.action == "final_answer" and (self.label is None or self.confidence is None):
            raise ValueError("final_answer requires label and confidence")
        return self


def _step_prompt(
    case: Case,
    observations: list[dict[str, Any]],
    pending_mandatory: list[str],
    done: list[str],
    memory_snippet: str,
    hypothesis: str | None,
) -> list[dict[str, Any]]:
    system = (
        "You are a ReAct diagnosis agent for Parkinson's voice screening. "
        "Think, choose exactly one action, then wait for the observation. "
        "Use only the tools listed. Return strict JSON only."
    )
    observation_text = "\n".join(
        f"- {obs['tool']}: {obs['summary']}" for obs in observations
    ) or "- none yet"
    tools_text = ", ".join(REACT_TOOLS)
    mandatory_text = ", ".join(pending_mandatory) if pending_mandatory else "none"
    memory_text = memory_snippet or "none"
    hypothesis_text = hypothesis or "none"
    user = f"""Case {case.case_id}.

Features with healthy / PD training ranges:
{render_features(case)}

Tools: {tools_text}
Tools already used: {', '.join(done) if done else 'none'}
Mandatory tools still required by policy: {mandatory_text}
ToT hypothesis to test (if any): {hypothesis_text}
Memory context:
{memory_text}

Observations so far:
{observation_text}

Choose one action:
- call a tool to gather evidence, or
- return final_answer with label (PD or HEALTHY), confidence 0..1 and cited_values
  (only feature names and values that appear in the case).

Return JSON exactly like:
{{"thought": "why this action", "action": "get_features", "action_input": {{}},
  "label": null, "confidence": null, "cited_values": {{}}}}
When answering:
{{"thought": "why the evidence supports the label", "action": "final_answer",
  "action_input": {{}}, "label": "PD", "confidence": 0.8,
  "cited_values": {{"MDVP:Jitter(%)": 0.0}}}}
Never mention a true label: none is provided."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _ensure_rag() -> None:
    from ..core.rag import rag

    if getattr(rag, "_docs", None):
        return
    knowledge_dir = os.environ.get("KNOWLEDGE_DIR", settings.knowledge_dir)
    path = os.path.join(knowledge_dir, "voice_biomarkers.md")
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            rag.index_texts([{"source_id": "knowledge/voice_biomarkers.md", "text": text}])
    except Exception:
        pass


def _execute_tool(tool: str, case: Case, action_input: dict[str, Any] | None = None) -> dict[str, Any]:
    action_input = action_input or {}
    if tool == "get_features":
        try:
            data = ml_agent.get_features(case.case_id)
        except Exception:
            data = {}
        features = data.get("llm_features") or dict(case.llm_features or {})
        summary = ", ".join(f"{k}={v:g}" for k, v in list(features.items())[:6])
        return {"tool": tool, "summary": summary or "no features returned", "data": data or {"llm_features": features}}
    if tool == "run_ml_model":
        try:
            result = ml_agent.run_ml_model(case.case_id)
            payload = result.model_dump()
            summary = f"P(PD)={result.probability:.3f}, label={result.label}, abstain={result.abstain}"
        except Exception as exc:
            payload = {"error": str(exc)}
            summary = f"tool failed: {exc}"
        return {"tool": tool, "summary": summary, "data": payload}
    if tool == "get_feature_importance":
        try:
            importance = ml_agent.get_feature_importance(case.case_id)[:5]
        except Exception:
            importance = []
        summary = ", ".join(f"{i['feature']} ({i['importance']:.3f})" for i in importance) or "no importance available"
        return {"tool": tool, "summary": summary, "data": {"importance": importance}}
    if tool == "find_similar_cases":
        try:
            k = int(action_input.get("k", 3) or 3)
        except (TypeError, ValueError):
            k = 3
        k = max(1, min(k, 10))
        try:
            similar = ml_agent.find_similar_cases(case.case_id, k=k)
        except Exception:
            similar = []
        summary = ", ".join(
            f"{s['case_id']} ({s['label']}, d={s['distance']})" for s in similar
        ) or "no similar training cases available"
        return {"tool": tool, "summary": summary, "data": {"similar": similar}}
    if tool == "retrieve_context":
        _ensure_rag()
        try:
            from ..core.rag import rag

            query = "voice biomarkers " + " ".join(list((case.llm_features or {}).keys())[:5])
            context = rag.retrieve_context(query, k=3)
        except Exception:
            context = []
        summary = " | ".join(item.get("text", "")[:160] for item in context) or "no context available"
        return {"tool": tool, "summary": summary, "data": {"context": context}}
    return {"tool": tool, "summary": "unknown tool", "data": {}}


def _fallback_action(
    observations: list[dict[str, Any]],
    done: list[str],
    summary: dict[str, Any],
) -> tuple[str, str]:
    tools_seen = {obs["tool"] for obs in observations}
    if "get_features" not in tools_seen and "get_features" not in done:
        return "get_features", "Fallback: inspect the case features first."
    if "run_ml_model" not in tools_seen and "run_ml_model" not in done:
        return "run_ml_model", "Fallback: obtain the ML probability before deciding."
    return (
        "final_answer",
        "Fallback: combine the feature range evidence and the ML output into a final answer.",
    )


def _final_from_summary(case: Case, summary: dict[str, Any] | None = None) -> tuple[str, float, dict[str, float]]:
    summary = summary or evidence_summary(case)
    label = summary["label"]
    confidence = max(0.5, min(0.95, float(summary["confidence"])))
    return label, confidence, top_evidence(case)


def run_react_core(
    case: Case,
    memory: Any,
    *,
    method: str = "react",
    hypothesis: str | None = None,
    max_steps: int = REACT_MAX_STEPS,
    time_limit_s: float = REACT_TIME_LIMIT_S,
) -> dict[str, Any]:
    """Run the ReAct loop and return the result plus loop diagnostics."""
    started = now()
    policy_state = policy.get()
    mandatory = [tool for tool in policy_state.mandatory_tools if tool in REACT_TOOLS]
    observations: list[dict[str, Any]] = []
    done: list[str] = []
    trace: list[dict[str, Any]] = []
    calls = 0
    tokens = 0
    steps = 0
    final: tuple[str, float, dict[str, float]] | None = None
    stop_reason: str | None = None
    memory_snippet, _ = memory_context(memory, case) if memory is not None else ("", [])

    if check_cancel():
        stop_reason = "human_stop"
    elif time_limit_s <= 0:
        stop_reason = "timeout"

    while stop_reason is None and steps < max_steps:
        if check_cancel():
            stop_reason = "human_stop"
            break
        if now() - started >= time_limit_s:
            stop_reason = "timeout"
            break
        steps += 1
        log_loop(method, steps, max_steps, case.case_id)

        pending = [tool for tool in mandatory if tool not in done]
        decision: ReactDecision | None = None
        if pending:
            action = pending[0]
            thought = f"Policy requires {action} for cases like this one; run it before free choice."
            action_input: dict[str, Any] = {}
            source = "policy"
        else:
            prompt = _step_prompt(case, observations, pending, done, memory_snippet, hypothesis)
            decision, delta_calls, delta_tokens, _errors = call_json(
                prompt, ReactDecision, tag=method, mark=method, case_id=case.case_id
            )
            calls += delta_calls
            tokens += delta_tokens
            if decision is not None:
                action = decision.action
                thought = decision.thought or f"Call {action}."
                action_input = decision.action_input or {}
                source = "llm"
            else:
                summary = evidence_summary(case)
                action, thought = _fallback_action(observations, done, summary)
                action_input = {}
                source = "fallback"

        trace.append(
            {
                "kind": TRACE_KIND_REACT_THOUGHT,
                "text": f"Thought: {thought}",
                "data": {"thought": thought, "action": action, "source": source, "step": steps},
            }
        )

        if action == "final_answer":
            if decision is not None and decision.label is not None and decision.confidence is not None:
                label = decision.label
                confidence = float(decision.confidence)
                cited = dict(decision.cited_values or {})
                if not cited:
                    cited = top_evidence(case)
                else:
                    # Drop any citation whose value does not match the case
                    # record (guards against LLM-invented numbers).
                    cited = grounded_citations(cited, case) or top_evidence(case)
            else:
                label, confidence, cited = _final_from_summary(case)
            final = (label, max(0.0, min(1.0, confidence)), cited)
            stop_reason = "confidence_reached" if confidence >= CONFIDENCE_TARGET else "final_answer"
            trace.append(
                {
                    "kind": TRACE_KIND_REACT_OBSERVATION,
                    "text": (
                        f"Observation: final answer {label} with confidence {confidence:.2f} "
                        f"({stop_reason})"
                    ),
                    "data": {"label": label, "confidence": confidence, "stop_reason": stop_reason},
                }
            )
            break

        observation = _execute_tool(action, case, action_input)
        observations.append(observation)
        if action not in done:
            done.append(action)
        trace.append(
            {
                "kind": TRACE_KIND_REACT_ACTION,
                "text": f"Action: {action}({json.dumps(action_input, default=str)})",
                "data": {"tool": action, "input": action_input, "step": steps},
            }
        )
        trace.append(
            {
                "kind": TRACE_KIND_REACT_OBSERVATION,
                "text": f"Observation from {action}: {observation['summary']}",
                "data": {"tool": action, "observation": observation["summary"], "raw": observation["data"]},
            }
        )
        if check_cancel():
            stop_reason = "human_stop"
            break

    if stop_reason is None:
        stop_reason = "max_steps"

    if final is None:
        label, confidence, cited = _final_from_summary(case)
        if stop_reason in ("timeout", "human_stop"):
            confidence = min(confidence, 0.5)
        final = (label, confidence, cited)
        trace.append(
            {
                "kind": TRACE_KIND_REACT_OBSERVATION,
                "text": f"Loop ended ({stop_reason}); fallback answer {label} with confidence {confidence:.2f}",
                "data": {"stop_reason": stop_reason, "label": label, "confidence": confidence},
            }
        )

    label, confidence, cited = final
    log_reason(
        method,
        case.case_id,
        detail=(
            f"{method}: {steps} step(s), tools={done or ['none']}, answer={label} "
            f"({confidence:.2f}), stop={stop_reason}"
        ),
        data={"steps": steps, "tools": done, "stop_reason": stop_reason, "label": label, "confidence": confidence},
    )
    log_stop(method, stop_reason, case.case_id, steps, data={"label": label, "confidence": confidence})

    result = make_result(
        label=label,
        confidence=confidence,
        steps=steps,
        calls=calls,
        tokens=tokens,
        cited_values=cited,
        trace=trace,
    )
    return {
        "result": result,
        "stop_reason": stop_reason,
        "observations": observations,
        "tools_used": done,
        "steps": steps,
        "calls": calls,
        "tokens": tokens,
        "final": {"label": label, "confidence": confidence, "cited_values": cited},
    }


def run(case: Case, memory: Any) -> RunResult:
    return run_react_core(case, memory, method="react")["result"]
