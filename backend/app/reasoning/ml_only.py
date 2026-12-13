"""ML-only: ML Agent label and probability, no LLM."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_COT_STEP
from ..ml.ml_agent import ml_agent


def run(case: Case, memory: Any) -> RunResult:
    case_id = f"{case.subject_id}::{case.recording_id}"
    res = ml_agent.run_ml_model(case_id)
    steps = 1
    trace = [{"kind": TRACE_KIND_COT_STEP, "text": f"ML model: p={res.probability:.3f} -> {res.label}" + (" (abstain)" if res.abstain else ""), "data": {"method": "ml_only"}}]
    return RunResult(
        label=res.label,
        confidence=res.probability if res.label == "PD" else 1.0 - res.probability,
        steps=steps,
        calls=0,
        tokens=0,
        cited_values=case.llm_features or {},
        trace=trace,
    )
