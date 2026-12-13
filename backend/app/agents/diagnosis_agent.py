# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Diagnosis Agent: method selection, orchestration, memory and adaptation.

``process_case(case_id, method, use_critic)`` drives the fixed coordination
order data -> ml -> diagnosis -> critic -> reporter through the shared
``assign``/``complete`` helpers, runs the requested reasoning method, drives the
Critic revision loop (maximum two revisions), updates memory and, after a
confirmed false negative or a Critic override, adapts the policy.

Returns the contract ``DiagnosisResult``:
``{result, revisions, stop_reason, memory_used}``.
"""
from __future__ import annotations

from typing import Any

from ..core.cancel import cancel_token
from ..core.contract import (
    Case,
    CriticReview,
    DiagnosisResult,
    RunResult,
    STOP_FINAL_ANSWER,
    STOP_HUMAN_STOP,
    STOP_MAX_REVISIONS,
    STOP_APPROVED,
)
from ..core.coordination import assign, complete
from ..core.events import log_event
from ..core.guards import guard_output
from ..core.memory import memory
from ..core.message_bus import bus
from ..core.policy import policy
from ..core.shared_state import state
from ..ml.ml_agent import ml_agent
from ..reasoning import REGISTRY
from ..reasoning.reflection import revise
from .critic_agent import critic
from .data_agent import data_agent

MAX_REVISIONS = 2


def _fallback_result(case: Case, reason: str) -> RunResult:
    label = "HEALTHY"
    confidence = 0.5
    cited: dict[str, float] = {}
    try:
        ml_result = ml_agent.run_ml_model(case.case_id)
        label = ml_result.label
        confidence = ml_result.probability if label == "PD" else 1.0 - ml_result.probability
        cited = {f: float(v) for f, v in list((case.llm_features or {}).items())[:3]}
    except Exception:
        pass
    trace = [
        {
            "kind": "cot_step",
            "text": f"Fallback after reasoning failure: {reason}",
            "data": {"fallback": True, "reason": reason},
        }
    ]
    return RunResult(
        label=label,
        confidence=max(0.0, min(1.0, confidence)),
        steps=1,
        calls=0,
        tokens=0,
        cited_values=cited,
        trace=trace,
    )


def _load_case(case_id: str) -> Case:
    raw = state.get(f"case:{case_id}")
    if isinstance(raw, Case):
        return raw
    record: dict[str, Any] = {}
    try:
        record = ml_agent.get_features(case_id) or {}
    except Exception:
        record = {}
    if isinstance(raw, dict):
        merged = dict(record)
        merged.update({k: v for k, v in raw.items() if v})
        record = merged
    subject = str(record.get("subject_id") or (case_id.split("::")[0] if "::" in case_id else case_id))
    recording = str(
        record.get("recording_id")
        or (case_id.split("::")[1] if "::" in case_id else "unknown")
    )
    llm_features: dict[str, float] = {}
    for feature, value in (record.get("llm_features") or {}).items():
        try:
            llm_features[str(feature)] = float(value)
        except (TypeError, ValueError):
            continue
    ranges: dict[str, dict[str, list[float]]] = {}
    for feature, bounds in (record.get("ranges") or {}).items():
        if not isinstance(bounds, dict):
            continue
        clean: dict[str, list[float]] = {}
        for label, interval in bounds.items():
            try:
                clean[str(label)] = [float(interval[0]), float(interval[1])]
            except (TypeError, ValueError, IndexError):
                continue
        if clean:
            ranges[str(feature)] = clean
    return Case(
        case_id=case_id,
        subject_id=subject,
        recording_id=recording,
        llm_features=llm_features,
        ranges=ranges,
    )


def _trace_stop(result: RunResult) -> str:
    for entry in reversed(result.trace or []):
        data = entry.get("data") or {}
        reason = data.get("stop_reason")
        if isinstance(reason, str) and reason:
            return reason
    return STOP_FINAL_ANSWER


def _critic_trace(review: Any, result: RunResult) -> dict[str, Any]:
    return {
        "kind": "critic",
        "text": (
            f"[REFLECTION] Critic {'approved' if review.approved else 'rejected'} "
            f"{result.label} ({result.confidence:.2f}). Feedback: {review.feedback}"
        ),
        "data": {
            "approved": review.approved,
            "issues": review.issues,
            "hallucinations": review.hallucinations,
            "feedback": review.feedback,
        },
    }


def _request_review(case: Case, result: RunResult) -> CriticReview:
    """Ask the Critic over the bus and validate the response message."""
    response = bus.request(
        sender="diagnosis",
        receiver="critic",
        type="critic.review",
        payload={
            "case_id": case.case_id,
            "label": result.label,
            "confidence": result.confidence,
        },
        handler=lambda _message: critic.review(case, result).model_dump(),
    )
    return CriticReview.model_validate(response.payload)


def process_case(
    case_id: str,
    method: str = "react_reflection",
    use_critic: bool = True,
    confirmed_false_negative: bool = False,
) -> DiagnosisResult:
    memory.begin_case()
    if cancel_token.is_set():
        result = _fallback_result(_load_case(case_id), "human stop before the run")
        log_event(
            tag="STOP:human_stop",
            agent="diagnosis",
            where="agents/diagnosis_agent.py::process_case",
            detail="[STOP:human_stop] run cancelled before reasoning",
            case_id=case_id,
            is_stub=False,
        )
        return DiagnosisResult(result=result, revisions=0, stop_reason=STOP_HUMAN_STOP, memory_used=[])

    case = _load_case(case_id)

    try:
        assign("observe", "data", case_id)
    except Exception:
        pass
    try:
        data_agent.observe(case_id)
    except Exception:
        memory.sensory.clear()
    try:
        complete("observe", "data", case_id)
    except Exception:
        pass

    policy_state = policy.get()
    try:
        ml_agent.set_threshold(policy_state.threshold)
    except Exception:
        pass

    try:
        assign("predict", "ml", case_id)
    except Exception:
        pass
    ml_result = None
    try:
        ml_result = ml_agent.run_ml_model(case_id)
    except Exception:
        ml_result = None
    try:
        complete("predict", "ml", case_id)
    except Exception:
        pass

    method_name = method or ""
    if method_name not in REGISTRY:
        preferred = policy_state.preferred_method
        method_name = preferred if preferred in REGISTRY else "ml_only"
    fn = REGISTRY[method_name]

    short_term_view = memory.short_term.window()
    similar = []
    try:
        similar = memory.episodic.find_similar(case, k=3)
    except Exception:
        similar = []

    try:
        assign("reason", "diagnosis", case_id)
    except Exception:
        pass
    try:
        result = fn(case, memory)
        result = guard_output(result)
    except Exception as exc:
        result = _fallback_result(case, f"{method_name} raised {type(exc).__name__}: {exc}")
        result = guard_output(result)
    initial_label = result.label
    initial_confidence = result.confidence
    revisions = sum(1 for entry in result.trace if entry.get("kind") == "revision")
    stop_reason = _trace_stop(result)
    try:
        complete("reason", "diagnosis", case_id)
    except Exception:
        pass

    review = None
    criticized = False
    rejected_any = any(
        entry.get("kind") == "critic" and not bool((entry.get("data") or {}).get("approved", True))
        for entry in result.trace
    )
    # Last critic verdict on the answer that is finally delivered. Stays True
    # when the critic never rejected anything (or never ran); flips to False
    # when the loop ends without approval so callers can flag the result.
    critic_approved = not rejected_any
    if use_critic and stop_reason != STOP_HUMAN_STOP and not cancel_token.is_set():
        criticized = True

        def _safe_review(res: RunResult) -> CriticReview:
            """Critic must never crash the run; bracketed with COORD events."""
            try:
                assign("review", "critic", case_id)
            except Exception:
                pass
            try:
                rev = _request_review(case, res)
            except Exception as exc:
                rev = CriticReview(
                    approved=False,
                    issues=[f"critic unavailable: {type(exc).__name__}"],
                    feedback="critic unavailable",
                    hallucinations=[],
                )
            try:
                complete("review", "critic", case_id)
            except Exception:
                pass
            return rev

        if method_name == "react_reflection":
            review = _safe_review(result)
            result = result.model_copy(update={"trace": list(result.trace) + [_critic_trace(review, result)]})
            rejected_any = rejected_any or not review.approved
            critic_approved = review.approved
            stop_reason = STOP_APPROVED if review.approved else STOP_MAX_REVISIONS
        else:
            while True:
                if cancel_token.is_set():
                    stop_reason = STOP_HUMAN_STOP
                    break
                log_event(
                    tag=f"LOOP:revision {revisions}/{MAX_REVISIONS}",
                    agent="diagnosis",
                    where="agents/diagnosis_agent.py::process_case",
                    detail=f"[LOOP] critic revision pass {revisions}/{MAX_REVISIONS} for {case_id}",
                    case_id=case_id,
                    is_stub=False,
                )
                review = _safe_review(result)
                critic_approved = review.approved
                result = result.model_copy(
                    update={"trace": list(result.trace) + [_critic_trace(review, result)]}
                )
                if review.approved:
                    if revisions > 0:
                        stop_reason = STOP_APPROVED
                    break
                rejected_any = True
                if revisions >= MAX_REVISIONS:
                    stop_reason = STOP_MAX_REVISIONS
                    break
                revisions += 1
                try:
                    result, _, _ = revise(case, result, review, revision_number=revisions)
                    result = guard_output(result)
                except Exception as exc:
                    log_event(
                        tag="REFLECTION",
                        agent="diagnosis",
                        where="agents/diagnosis_agent.py::process_case",
                        detail=f"[REFLECTION] revision {revisions} failed ({type(exc).__name__}: {exc}); keeping prior answer",
                        case_id=case_id,
                        is_stub=False,
                    )
                    stop_reason = STOP_MAX_REVISIONS
                    break

    if stop_reason == STOP_HUMAN_STOP or cancel_token.is_set():
        stop_reason = STOP_HUMAN_STOP

    critic_override = bool(criticized and rejected_any)
    adapt = bool(confirmed_false_negative or critic_override)
    if adapt:
        before = policy.get()
        change: dict[str, Any] = {}
        if before.threshold > 0.2:
            change["threshold"] = round(max(0.2, before.threshold - 0.05), 3)
        tools = list(before.mandatory_tools)
        for tool in ("get_feature_importance", "find_similar_cases"):
            if tool not in tools:
                tools.append(tool)
        change["mandatory_tools"] = tools
        reason = (
            "confirmed false negative" if confirmed_false_negative else "Critic overrode the first answer"
        )
        after = policy.update(change, reason=reason)
        state.set(f"policy:{case_id}", {"before": before.model_dump(), "after": after.model_dump()})

        entry = memory.episodic.add(
            {
                "case_id": case_id,
                "subject_id": case.subject_id,
                "features": case.llm_features,
                "method": method_name,
                "wrong_answer": initial_label,
                "wrong_confidence": initial_confidence,
                "feedback": review.feedback if review is not None else reason,
                "issues": list(review.issues) if review is not None else [],
                "hallucinations": list(review.hallucinations) if review is not None else [],
                "fix": (
                    f"revised to {result.label} at confidence {result.confidence:.2f} "
                    f"after {revisions} revision(s); policy threshold lowered to {after.threshold:.2f}"
                ),
                "stop_reason": stop_reason,
            }
        )
        log_event(
            tag="REFLECTION",
            agent="diagnosis",
            where="agents/diagnosis_agent.py::process_case",
            detail=(
                f"[REFLECTION] episodic memory entry written: id={entry['id']} "
                f"for case {case_id} ({reason})"
            ),
            case_id=case_id,
            data={"entry_id": entry["id"], "reason": reason, "fix": entry["fix"]},
            is_stub=False,
        )

    memory.short_term.add(
        {
            "case_id": case_id,
            "subject_id": case.subject_id,
            "method": method_name,
            "label": result.label,
            "confidence": float(result.confidence),
            "stop_reason": stop_reason,
            "revisions": revisions,
            "corrected": bool(critic_override),
        }
    )

    memory_used = list(memory.used_entries)
    try:
        assign("report", "reporter", case_id)
        complete("report", "reporter", case_id)
    except Exception:
        pass
    bus.send(
        sender="diagnosis",
        receiver="reporter",
        type="diagnosis.done",
        payload={
            "case_id": case_id,
            "method": method_name,
            "label": result.label,
            "confidence": result.confidence,
            "stop_reason": stop_reason,
            "revisions": revisions,
        },
    )

    log_event(
        tag=f"STOP:{stop_reason}",
        agent="diagnosis",
        where="agents/diagnosis_agent.py::process_case",
        detail=(
            f"[STOP:{stop_reason}] {method_name} finished {case_id} with {result.label} "
            f"({result.confidence:.2f}) after {revisions} revision(s)"
        ),
        case_id=case_id,
        data={
            "stop_reason": stop_reason,
            "revisions": revisions,
            "label": result.label,
            "confidence": result.confidence,
            "method": method_name,
            "memory_used": memory_used,
            "short_term_seen": len(short_term_view),
            "similar_episodes_seen": len(similar),
            "ml_probability": float(ml_result.probability) if ml_result is not None else None,
        },
        is_stub=False,
    )

    diagnosis = DiagnosisResult(
        result=result,
        revisions=revisions,
        stop_reason=stop_reason,
        memory_used=memory_used,
        critic_approved=critic_approved,
    )
    state.set(f"result:{case_id}", diagnosis.model_dump())
    return diagnosis
