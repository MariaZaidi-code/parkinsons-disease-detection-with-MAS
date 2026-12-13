# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Tree of Thought (registry key ``tot``).

Three branches are proposed (PD, HEALTHY, UNCERTAIN). Each branch receives an
evidence list and a 0..1 feasibility score from the LLM, using only the
LLM-view features, their ranges and the ML output. The best branch is selected
with a stated reason. Every branch is recorded as a ``tot_branch`` trace entry.

LLM output is strict JSON validated with pydantic. One retry is allowed; if the
answer is still invalid, a deterministic range-based fallback is used and the
failure is logged.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..core.contract import Case, RunResult, TRACE_KIND_TOT_BRANCH
from .common import (
    call_json,
    evidence_summary,
    log_loop,
    log_reason,
    log_stop,
    make_result,
    render_features,
    render_ml,
    sanitize_evidence,
    top_evidence,
)

BRANCHES = ("PD", "HEALTHY", "UNCERTAIN")


class TotBranch(BaseModel):
    branch: Literal["PD", "HEALTHY", "UNCERTAIN"]
    evidence: list[str] = Field(default_factory=list)
    feasibility: float = Field(ge=0.0, le=1.0)


class TotOutput(BaseModel):
    branches: list[TotBranch]
    best: Literal["PD", "HEALTHY", "UNCERTAIN"]
    reason: str = ""

    @model_validator(mode="after")
    def _exactly_three_branches(self) -> "TotOutput":
        names = {b.branch for b in self.branches}
        if names != set(BRANCHES) or len(self.branches) != len(BRANCHES):
            raise ValueError("ToT must return exactly one branch for each of PD, HEALTHY and UNCERTAIN")
        return self


def _build_prompt(case: Case, ml_text: str) -> list[dict[str, Any]]:
    system = (
        "You are the diagnosis reasoning agent in a Parkinson's voice-screening "
        "multi-agent system. Build a Tree of Thought with exactly three branches: "
        "PD, HEALTHY and UNCERTAIN. Use only the features, ranges and ML output "
        "provided. Return strict JSON only."
    )
    user = f"""Case {case.case_id}.

Features with healthy / PD training ranges:
{render_features(case)}

{ml_text}

For each branch:
- list the evidence (feature names with values) that supports it,
- assign a feasibility score between 0 and 1,
- then choose the best branch and state the reason.

Return JSON exactly in this shape:
{{
  "branches": [
    {{"branch": "PD", "evidence": ["feature=value"], "feasibility": 0.0}},
    {{"branch": "HEALTHY", "evidence": ["feature=value"], "feasibility": 0.0}},
    {{"branch": "UNCERTAIN", "evidence": ["feature=value"], "feasibility": 0.0}}
  ],
  "best": "PD" | "HEALTHY" | "UNCERTAIN",
  "reason": "one sentence naming the decisive features"
}}
Never mention a true label: none is provided."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _fallback(case: Case) -> tuple[list[dict[str, Any]], str, str]:
    summary = evidence_summary(case)
    healthy = summary["healthy_support"]
    pd_count = summary["pd_support"]
    total = max(1, healthy + pd_count)
    pd_feasibility = pd_count / total
    healthy_feasibility = healthy / total
    uncertain_feasibility = max(0.05, 1.0 - max(pd_feasibility, healthy_feasibility))
    branches = [
        {"branch": "PD", "evidence": summary["pd_features"][:5], "feasibility": round(pd_feasibility, 3)},
        {"branch": "HEALTHY", "evidence": summary["healthy_features"][:5], "feasibility": round(healthy_feasibility, 3)},
        {"branch": "UNCERTAIN", "evidence": [], "feasibility": round(uncertain_feasibility, 3)},
    ]
    best = max(branches, key=lambda b: b["feasibility"])["branch"]
    if best == "UNCERTAIN":
        best = summary["label"]
    reason = (
        "deterministic fallback after invalid LLM output: "
        f"{pd_count} PD-like vs {healthy} healthy-like features; ML says {summary['label']}"
    )
    return branches, best, reason


def _resolve_label(best: str, case: Case) -> tuple[str, float]:
    if best in ("PD", "HEALTHY"):
        return best, 0.5
    summary = evidence_summary(case)
    return summary["label"], 0.5


def run(case: Case, memory: Any) -> RunResult:
    ml_text, _ = render_ml(case)
    prompt = _build_prompt(case, ml_text)
    parsed, calls, tokens, errors = call_json(
        prompt, TotOutput, tag="tot", mark="tot", case_id=case.case_id
    )

    if parsed is not None:
        branch_models = [b for b in parsed.branches]
        best = parsed.best
        reason = parsed.reason or "selected by the LLM from the branch feasibility scores"
        source = "llm"
    else:
        fallback_branches, best, reason = _fallback(case)
        branch_models = [TotBranch.model_validate(b) for b in fallback_branches]
        source = "fallback"

    trace: list[dict[str, Any]] = []
    selected_evidence: list[str] = []
    for branch in branch_models:
        evidence, _ = sanitize_evidence(case, branch.evidence, case.case_id)
        if branch.branch == best:
            selected_evidence = evidence
        trace.append(
            {
                "kind": TRACE_KIND_TOT_BRANCH,
                "text": (
                    f"Branch {branch.branch}: feasibility {branch.feasibility:.2f}; "
                    f"evidence: {', '.join(evidence) if evidence else 'no named feature'}"
                ),
                "data": {
                    "branch": branch.branch,
                    "evidence": evidence,
                    "feasibility": branch.feasibility,
                    "selected": branch.branch == best,
                    "source": source,
                },
            }
        )

    label, base_confidence = _resolve_label(best, case)
    selected = next((b for b in branch_models if b.branch == best), None)
    if selected is not None:
        confidence = selected.feasibility if label == best else selected.feasibility * base_confidence
    else:
        confidence = base_confidence
    confidence = max(0.0, min(1.0, confidence))
    trace.append(
        {
            "kind": TRACE_KIND_TOT_BRANCH,
            "text": f"Selected {best} -> answer {label}: {reason}",
            "data": {
                "branch": best,
                "label": label,
                "reason": reason,
                "feasibility": confidence,
                "source": source,
                "stop_reason": "final_answer",
            },
        }
    )

    cited = top_evidence(case)
    if selected_evidence:
        cited = {f: float(case.llm_features[f]) for f in selected_evidence if f in case.llm_features} or cited

    log_reason(
        "tot",
        case.case_id,
        detail=(
            f"ToT evaluated {len(branch_models)} branches; best={best} ({confidence:.2f}); "
            f"answer={label}"
        ),
        data={"best": best, "label": label, "confidence": confidence, "source": source},
    )
    log_loop("tot", 1, 1, case.case_id, detail="three branches, one selection")
    log_stop("tot", "final_answer", case.case_id, steps=len(branch_models) + 1,
             data={"label": label, "confidence": confidence, "errors": errors})

    return make_result(
        label=label,
        confidence=confidence,
        steps=len(branch_models) + 1,
        calls=calls,
        tokens=tokens,
        cited_values=cited,
        trace=trace,
    )
