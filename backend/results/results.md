# Evaluation Results

Reasoning technique | Correctness | Consistency | Execution time | Reasoning steps | LLM calls | Hallucination rate
---|---|---|---|---|---|---
io (real) | acc=0.5082 | 1.0 | 0.0003s | 1.0 | 61 | 0.0
zero_shot_cot (real) | acc=0.5574 | 1.0 | 0.0002s | 1.0 | 61 | 0.0
few_shot (real) | acc=0.541 | 1.0 | 0.0003s | 1.0 | 61 | 0.0
few_shot_cot (real) | acc=0.5902 | 1.0 | 0.0003s | 1.0 | 61 | 0.0
self_consistency (real) | acc=0.5574 | 1.0 | 0.0019s | 5.0 | 915 | 0.0
ml_only (real) | acc=0.8525 | 1.0 | 0.0126s | 1.0 | 0 | 0.0
tot (real) | acc=0.377 | 1.0 | 0.0585s | 4.0 | 122 | 0.0
react (real) | acc=0.8525 | 1.0 | 0.092s | 3.0 | 366 | 0.0
tot_react (real) | acc=0.8525 | 1.0 | 0.1528s | 7.0 | 488 | 0.0
react_reflection (real) | acc=0.8525 | 1.0 | 0.2109s | 4.61 | 562 | 0.0

All methods are real implementations; hallucination rate is the fraction of cases where the Critic found an ungrounded citation.
Data source: vendored UCI CSV (data/parkinsons.csv).
Evaluation cases are drawn from 10 held-out TEST subjects (models/meta.json); the ML model trained only on the remaining subjects, with its decision threshold tuned on train subjects only (train subjects only (inner subject-grouped CV)).
LLM mode: mock (`LLM_MODE=mock` returns deterministic canned reasoning, no API key needed).