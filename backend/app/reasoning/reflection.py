"""ReAct + Reflection (registry key ``react_reflection``).

The ReAct answer is reviewed by the Critic. If it is not approved, the concrete
feedback is sent back to the Diagnosis Agent, which revises the answer and the
Critic reviews again. The loop stops when the answer is approved, after two
revisions, or when the CancelToken is set. Every review and revision is tagged
``[REFLECTION]`` and traced with ``critic`` / ``revision`` entries.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..core.cancel import cancel_token
from ..core.contract import (
    Case,
    RunResult,
    TRACE_KIND_CRITIC,
    TRACE_KIND_REACT_OBSERVATION,
    TRACE_KIND_REVISION,
)
from ..core.guards import grounded_citations
from ..agents.critic_agent import critic
from .common import (
    call_json,
    check_cancel,
    evidence_summary,
    log_reason,
    log_stop,
    make_result,
    mark_fallback,
    render_features,
    render_ml,
    top_evidence,
)
from .react import run_react_core

MAX_REVISIONS = 2


class RevisionOutput(BaseModel):
    label: Literal["PD", "HEALTHY"]
    confidence: float = Field(ge=0.0, le=1.0)
    cited_values: dict[str, float] = Field(min_length=1)
    reasoning: str = ""


def _revise_with_llm(
    case: Case,
    result: RunResult,
    review: Any,
) -> tuple[RevisionOutput | None, int, int]:
    ml_text, _ = render_ml(case)
    system = (
        "You are the Diagnosis Agent revising a Parkinson's screening answer "
        "after Critic feedback. Address every named feature in the feedback. "
        "Return strict JSON only."
    )
    user = f"""Case {case.case_id}.

Features with healthy / PD training ranges:
{render_features(case)}

{ml_text}

Previous answer: {result.label} with confidence {result.confidence:.2f}
Critic issues: {'; '.join(review.issues) or 'none'}
Critic feedback: {review.feedback}
Hallucinations to remove: {'; '.join(review.hallucinations) or 'none'}

Revise the answer so it is consistent with the ML output and the feature ranges,
and cite only values that appear above.

Return JSON exactly:
{{"label": "PD" | "HEALTHY", "confidence": 0.0, "cited_values": {{"feature": 0.0}},
  "reasoning": "what changed and why"}}"""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    parsed, calls, tokens, _errors = call_json(
        messages, RevisionOutput, tag="react_reflection", mark="react_reflection", case_id=case.case_id
    )
    return parsed, calls, tokens


def _fallback_revision(case: Case, review: Any) -> RevisionOutput:
    summary = evidence_summary(case)
    confidence = max(0.6, float(summary["confidence"]))
    return RevisionOutput(
        label=summary["label"],
        confidence=min(0.95, confidence),
        cited_values=top_evidence(case),
        reasoning=(
            "Deterministic revision after invalid LLM output: re-derived the label from the "
            f"feature ranges and ML output to address: {'; '.join(review.issues[:3])}"
        ),
    )


def revise(case: Case, result: RunResult, review: Any, revision_number: int = 1) -> tuple[RunResult, int, int]:
    """Apply one Critic-driven revision and return ``(result, calls, tokens)``.

    Public helper shared by ``react_reflection`` and the Diagnosis Agent so the
    reflection behaviour is identical wherever the loop is driven from.
    """
    revised, calls, tokens = _revise_with_llm(case, result, review)
    if revised is None:
        mark_fallback()
        revised = _fallback_revision(case, review)
    trace = list(result.trace)
    trace.append(
        {
            "kind": TRACE_KIND_REVISION,
            "text": (
                f"[REFLECTION] Revision {revision_number}: {result.label} -> {revised.label}, "
                f"confidence {result.confidence:.2f} -> {revised.confidence:.2f}. "
                f"Addressed: {'; '.join(review.issues[:3]) or 'grounding'}"
            ),
            "data": {
                "revision": revision_number,
                "from_label": result.label,
                "to_label": revised.label,
                "from_confidence": result.confidence,
                "to_confidence": revised.confidence,
                "feedback": review.feedback,
                "reasoning": revised.reasoning,
            },
        }
    )
    return (
        make_result(
            label=revised.label,
            confidence=revised.confidence,
            steps=result.steps + 1,
            calls=result.calls + calls,
            tokens=result.tokens + tokens,
            cited_values=grounded_citations(revised.cited_values, case) or top_evidence(case),
            trace=trace,
            fallback_used=result.fallback_used,
        ),
        calls,
        tokens,
    )


def run(case: Case, memory: Any) -> RunResult:
    core = run_react_core(case, memory, method="react_reflection")
    result: RunResult = core["result"]
    stop_reason = core["stop_reason"]
    revisions = 0
    calls = result.calls
    tokens = result.tokens
    steps = result.steps
    trace = list(result.trace)

    if stop_reason != "human_stop" and not check_cancel():
        while True:
            if cancel_token.is_set():
                stop_reason = "human_stop"
                break
            review = critic.review(case, result)
            trace.append(
                {
                    "kind": TRACE_KIND_CRITIC,
                    "text": (
                        f"[REFLECTION] Critic {'approved' if review.approved else 'rejected'} the answer. "
                        f"Feedback: {review.feedback}"
                    ),
                    "data": {
                        "approved": review.approved,
                        "issues": review.issues,
                        "hallucinations": review.hallucinations,
                        "feedback": review.feedback,
                        "revision_number": revisions,
                    },
                }
            )
            result = result.model_copy(update={"trace": trace})
            if review.approved:
                stop_reason = "approved"
                break
            if revisions >= MAX_REVISIONS:
                stop_reason = "max_revisions"
                break

            revisions += 1
            result, _delta_calls, _delta_tokens = revise(case, result, review, revision_number=revisions)
            calls = result.calls
            tokens = result.tokens
            steps = result.steps
            trace = result.trace
    elif check_cancel():
        stop_reason = "human_stop"

    trace.append(
        {
            "kind": TRACE_KIND_REACT_OBSERVATION,
            "text": f"Reflection loop stopped: {stop_reason} after {revisions} revision(s).",
            "data": {"stop_reason": stop_reason, "revisions": revisions},
        }
    )
    final = make_result(
        label=result.label,
        confidence=result.confidence,
        steps=steps,
        calls=calls,
        tokens=tokens,
        cited_values=result.cited_values,
        trace=trace,
        fallback_used=result.fallback_used,
    )
    log_reason(
        "react_reflection",
        case.case_id,
        detail=(
            f"ReAct answer {final.label} ({final.confidence:.2f}) after {revisions} revision(s); "
            f"stop={stop_reason}"
        ),
        data={"revisions": revisions, "stop_reason": stop_reason, "label": final.label, "confidence": final.confidence},
    )
    log_stop("react_reflection", stop_reason, case.case_id, steps, data={"revisions": revisions})
    return final
