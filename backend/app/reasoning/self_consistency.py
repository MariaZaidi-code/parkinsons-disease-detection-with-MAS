"""Self-consistency: 5 independent CoT runs at temperature 0.7, majority vote."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_VOTE, TRACE_KIND_COT_STEP, LOG_TAG_SELF_CONSISTENCY
from ..core.llm import llm
from .zero_shot_cot import _build_prompt as _cot_prompt


def run(case: Case, memory: Any) -> RunResult:
    prompts = [_cot_prompt(case) for _ in range(5)]
    votes: list[str] = []
    confs: list[float] = []
    all_texts: list[str] = []
    steps = 0
    import json, re
    for i, p in enumerate(prompts):
        messages = [{"role": "user", "content": p}]
        try:
            result = llm.chat(messages, temperature=0.7, json_schema=None, tag="self_consistency", sample_index=i)
            text = result.text.strip()
        except Exception:
            # Transport failure for this sample: record it and cast NO vote
            # (a defaulted label would be a fake LLM vote).
            all_texts.append("(llm unavailable for this sample)")
            continue
        all_texts.append(text)
        steps += sum(1 for line in text.splitlines() if line.strip())
        try:
            m = re.search(r"\{[^}]*\}", text)
            if m:
                parsed = json.loads(m.group(0))
                candidate = str(parsed.get("label", "HEALTHY"))
                if candidate in ("PD", "HEALTHY"):
                    votes.append(candidate)
                    confs.append(max(0.0, min(1.0, float(parsed.get("confidence", 0.5)))))
        except Exception:
            pass

    if not votes:
        # No usable LLM answer at all: deterministic range-based fallback.
        from .common import evidence_summary

        summary = evidence_summary(case)
        trace = [
            {
                "kind": TRACE_KIND_COT_STEP,
                "text": "\n---\n".join(all_texts),
                "data": {"method": "self_consistency", "runs": len(prompts), "votes": 0},
            },
            {
                "kind": TRACE_KIND_VOTE,
                "text": "no usable LLM votes; deterministic range-based answer used",
                "data": {"vote_split": {"PD": 0, "HEALTHY": 0}, "fallback": True},
            },
        ]
        return RunResult(
            label=str(summary["label"]),
            confidence=float(summary["confidence"]),
            steps=steps,
            calls=llm.counts()["calls"],
            tokens=llm.counts()["tokens"],
            cited_values=dict(summary["cited_values"]),
            fallback_used=True,
            trace=trace,
        )

    # majority vote over usable votes
    pd_votes = votes.count("PD")
    healthy_votes = votes.count("HEALTHY")
    if pd_votes > healthy_votes:
        label = "PD"
    elif healthy_votes > pd_votes:
        label = "HEALTHY"
    else:
        # tie broken by mean confidence
        pd_conf = [c for v, c in zip(votes, confs) if v == "PD"]
        h_conf = [c for v, c in zip(votes, confs) if v == "HEALTHY"]
        pcm = sum(pd_conf) / len(pd_conf) if pd_conf else 0
        hcm = sum(h_conf) / len(h_conf) if h_conf else 0
        label = "PD" if pcm >= hcm else "HEALTHY"
    label_confs = [c for v, c in zip(votes, confs) if v == label]
    confidence = sum(label_confs) / len(label_confs) if label_confs else 0.5
    vote_split = {"PD": pd_votes, "HEALTHY": healthy_votes}
    trace = [
        {
            "kind": TRACE_KIND_COT_STEP,
            "text": "\n---\n".join(all_texts),
            "data": {"method": "self_consistency", "runs": len(prompts), "votes": len(votes)},
        },
        {"kind": TRACE_KIND_VOTE, "text": f"vote split {vote_split}; winner {label}", "data": vote_split},
    ]
    return RunResult(
        label=label,
        confidence=max(0.0, min(1.0, confidence)),
        steps=steps,
        calls=llm.counts()["calls"],
        tokens=llm.counts()["tokens"],
        cited_values=case.llm_features or {},
        fallback_used=False,
        trace=trace,
    )
