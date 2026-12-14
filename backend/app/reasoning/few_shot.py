"""Few-shot: 3 labelled training-subject examples, no CoT."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_COT_STEP
from ..core.llm import llm
from ..ml.ml_agent import ml_agent


def _examples() -> list[dict]:
    out = []
    for cid, c in ml_agent._cases.items():  # noqa: SLF001
        if len(out) >= 3:
            break
        out.append(c)
    return out


def _build_prompt(case: Case, examples: list[dict]) -> str:
    lines = ["You are screening for Parkinson's disease from voice features."]
    lines.append("Task: classify the recording as PD or HEALTHY.")
    lines.append("Examples:")
    for i, ex in enumerate(examples):
        feats = ex.get("llm_features", {})
        sample = {f: round(v, 3) for f, v in list(feats.items())[:5]}
        lines.append(f"  Example {i+1}: features={sample} -> label={ex['label']}")
    lines.append("Now classify this case (features with healthy/PD ranges):")
    feats = case.llm_features or {}
    ranges = case.ranges or {}
    for f, v in feats.items():
        r = ranges.get(f, {})
        h = r.get("healthy", [None, None])
        p = r.get("pd", [None, None])
        lines.append(f"  {f} = {v:.4f} | healthy {h[0]}..{h[1]} | PD {p[0]}..{p[1]}")
    lines.append("Return JSON only: {\"label\": \"PD\" | \"HEALTHY\", \"confidence\": 0..1}")
    return "\n".join(lines)


def run(case: Case, memory: Any) -> RunResult:
    examples = _examples()
    prompt = _build_prompt(case, examples)
    messages = [{"role": "user", "content": prompt}]
    text = ""
    try:
        result = llm.chat(messages, temperature=0.0, json_schema=None, tag="few_shot", sample_index=0)
        text = result.text.strip()
    except Exception:
        # Transport failure: fall through to the deterministic default below
        # (same policy as io_prompt / call_json); flagged via fallback_used.
        text = ""
    label = "HEALTHY"
    confidence = 0.5
    parsed_ok = False
    import json, re
    try:
        m = re.search(r"\{[^}]*\}", text)
        if m:
            parsed = json.loads(m.group(0))
            candidate = str(parsed.get("label", "HEALTHY"))
            if candidate in ("PD", "HEALTHY"):
                label = candidate
                confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
                parsed_ok = True
    except Exception:
        pass
    trace = [{"kind": TRACE_KIND_COT_STEP, "text": text, "data": {"method": "few_shot"}}]
    return RunResult(
        label=label,
        confidence=confidence,
        steps=1,
        calls=llm.counts()["calls"],
        tokens=llm.counts()["tokens"],
        cited_values=case.llm_features or {},
        fallback_used=not parsed_ok,
        trace=trace,
    )
