"""Zero-shot CoT: stepwise comparison of each feature to its range."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_COT_STEP
from ..core.llm import llm


def _build_prompt(case: Case) -> str:
    feats = case.llm_features or {}
    ranges = case.ranges or {}
    lines = ["You are screening for Parkinson's disease from voice features."]
    lines.append("Task: classify the recording as PD or HEALTHY using step-by-step reasoning.")
    lines.append("For each feature, compare its value to the healthy and PD training ranges.")
    lines.append("Then give a final JSON: {\"label\": \"PD\" | \"HEALTHY\", \"confidence\": 0..1}")
    lines.append("Features and ranges:")
    for f, v in feats.items():
        r = ranges.get(f, {})
        h = r.get("healthy", [None, None])
        p = r.get("pd", [None, None])
        lines.append(f"  {f} = {v:.4f} | healthy {h[0]}..{h[1]} | PD {p[0]}..{p[1]}")
    lines.append("Reason step by step, then output the JSON on the last line.")
    return "\n".join(lines)


def run(case: Case, memory: Any) -> RunResult:
    prompt = _build_prompt(case)
    messages = [{"role": "user", "content": prompt}]
    result = llm.chat(messages, temperature=0.0, json_schema=None, tag="zero_shot_cot", sample_index=0)
    text = result.text.strip()
    label = "HEALTHY"
    confidence = 0.5
    steps = 0
    import json, re
    # count step-like sentences
    for line in text.splitlines():
        if line.strip():
            steps += 1
    try:
        # find last JSON object
        obj_match = re.search(r"\{[^}]*\}", text)
        if obj_match:
            parsed = json.loads(obj_match.group(0))
            label = str(parsed.get("label", "HEALTHY"))
            confidence = float(parsed.get("confidence", 0.5))
            if label not in ("PD", "HEALTHY"):
                label = "HEALTHY"
            confidence = max(0.0, min(1.0, confidence))
    except Exception:
        pass
    trace = [{"kind": TRACE_KIND_COT_STEP, "text": text, "data": {"method": "zero_shot_cot"}}]
    return RunResult(
        label=label,
        confidence=confidence,
        steps=steps,
        calls=llm.counts()["calls"],
        tokens=llm.counts()["tokens"],
        cited_values=case.llm_features or {},
        trace=trace,
    )
