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
        result = llm.chat(messages, temperature=0.7, json_schema=None, tag="self_consistency", sample_index=i)
        text = result.text.strip()
        all_texts.append(text)
        steps += sum(1 for line in text.splitlines() if line.strip())
        label = "HEALTHY"
        conf = 0.5
        try:
            m = re.search(r"\{[^}]*\}", text)
            if m:
                parsed = json.loads(m.group(0))
                label = str(parsed.get("label", "HEALTHY"))
                conf = float(parsed.get("confidence", 0.5))
                if label not in ("PD", "HEALTHY"):
                    label = "HEALTHY"
                conf = max(0.0, min(1.0, conf))
        except Exception:
            pass
        votes.append(label)
        confs.append(conf)
    # majority vote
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
        {"kind": TRACE_KIND_COT_STEP, "text": "\n---\n".join(all_texts), "data": {"method": "self_consistency", "runs": 5}},
        {"kind": TRACE_KIND_VOTE, "text": f"vote split {vote_split}; winner {label}", "data": vote_split},
    ]
    return RunResult(
        label=label,
        confidence=max(0.0, min(1.0, confidence)),
        steps=steps,
        calls=llm.counts()["calls"],
        tokens=llm.counts()["tokens"],
        cited_values=case.llm_features or {},
        trace=trace,
    )
