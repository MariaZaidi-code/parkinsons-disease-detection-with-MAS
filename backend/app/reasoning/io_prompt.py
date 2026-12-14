"""Input-Output reasoning: answer only, temperature 0."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_COT_STEP
from ..core.llm import llm


def _build_prompt(case: Case) -> str:
    feats = case.llm_features or {}
    ranges = case.ranges or {}
    lines = ["You are screening for Parkinson's disease from voice features."]
    lines.append("Task: classify the recording as PD or HEALTHY. Answer with a JSON object only.")
    lines.append("Features (with healthy / PD training ranges):")
    for f, v in feats.items():
        r = ranges.get(f, {})
        h = r.get("healthy", [None, None])
        p = r.get("pd", [None, None])
        lines.append(f"  {f} = {v:.4f} (healthy {h[0]}..{h[1]}, PD {p[0]}..{p[1]})")
    lines.append("Return: {\"label\": \"PD\" | \"HEALTHY\", \"confidence\": 0..1}")
    lines.append("Never include the true label in your answer.")
    return "\n".join(lines)


def run(case: Case, memory: Any) -> RunResult:
    from .common import evidence_summary

    prompt = _build_prompt(case)
    messages = [{"role": "user", "content": prompt}]
    text = ""
    try:
        result = llm.chat(messages, temperature=0.0, json_schema=None, tag="io", sample_index=0)
        text = result.text.strip()
    except Exception as exc:
        # Transport failure: fall through to the deterministic range-based
        # answer instead of crashing the run (same policy as call_json).
        text = ""
        fallback = evidence_summary(case)
        return RunResult(
            label=str(fallback["label"]),
            confidence=float(fallback["confidence"]),
            steps=1,
            calls=llm.counts()["calls"],
            tokens=llm.counts()["tokens"],
            cited_values=dict(fallback["cited_values"]),
            fallback_used=True,
            trace=[{
                "kind": TRACE_KIND_COT_STEP,
                "text": f"llm.chat failed ({type(exc).__name__}: {exc}); deterministic range-based answer used",
                "data": {"method": "io", "error": str(exc)},
            }],
        )
    label = "HEALTHY"
    confidence = 0.5
    steps = 1
    calls = llm.counts()["calls"]
    tokens = llm.counts()["tokens"]
    parsed_ok = False
    try:
        import json
        parsed = json.loads(text)
        candidate = str(parsed.get("label", "HEALTHY"))
        if candidate in ("PD", "HEALTHY"):
            label = candidate
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
            parsed_ok = True
    except Exception:
        label = "HEALTHY"
        confidence = 0.5
    trace = [{"kind": TRACE_KIND_COT_STEP, "text": text, "data": {"method": "io"}}]
    return RunResult(
        label=label,
        confidence=confidence,
        steps=steps,
        calls=calls,
        tokens=tokens,
        cited_values=case.llm_features or {},
        fallback_used=not parsed_ok,
        trace=trace,
    )
