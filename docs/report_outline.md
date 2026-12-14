# Report outline

Working title: **A multi-agent Parkinson's voice-screening prototype with
traceable reasoning, critique, memory and adaptation**.

## 1. Problem and scope

- Assignment: extend Rameen's multi-agent scaffold with the diagnosis half:
  reasoning, critique/reflection, memory, adaptation policy and a log-only
  reporter.
- Decision-support prototype only: one clinic, one vowel recording per subject;
  not a medical device.
- Inputs per case: voice features, healthy/PD training ranges, and the ML
  probability. The true label is never shown to the reasoning methods or the
  Critic.

## 2. System architecture

- FastAPI backend and React frontend (Rameen); shared event log
  (`logs/events.jsonl`) and requirement tracker derived from it.
- Agents: `data`, `ml`, `diagnosis`, `critic`, `reporter`, coordinated by
  `core/coordination.py` (`assign`/`complete`) and a message bus.
- Shared contract: `RunResult`, `CriticReview`, `DiagnosisResult`,
  `PolicyState`; labels are only `PD`/`HEALTHY`.
- Qaim half built here:
  - four reasoning methods: ToT, ReAct, ToT+ReAct, ReAct+reflection;
  - Critic with grounding/hallucination checks;
  - three-layer memory (sensory, short-term, episodic similarity search);
  - adaptation policy (threshold, mandatory tools, preferred method);
  - log-only reporter with citation verification;
  - input/output guards;
  - `process_case` orchestration with stop reasons and revisions.

## 3. Reasoning methods

- **ToT**: three branches (PD, HEALTHY, UNCERTAIN), evidence + feasibility,
  explicit selection; strict JSON with one retry and deterministic fallback.
- **ReAct**: thought -> action -> observation over `get_features`,
  `run_ml_model`, `get_feature_importance`, `find_similar_cases`,
  `retrieve_context`; mandatory tools from the policy run first; stop on
  final answer, confidence >= 0.85, 5 steps, 30 s timeout, or human stop.
- **ToT+ReAct**: ToT picks a hypothesis; ReAct gathers evidence and may revise
  it; the revision is recorded in the trace.
- **ReAct+reflection**: ReAct answer -> Critic review -> up to two revisions ->
  stop `approved` or `max_revisions`.
- Every method returns the contract `RunResult` with grounded
  `cited_values` and a trace whose kinds match `TRACE_KINDS`.

## 4. Critique, revision and adaptation

- `critic.review` checks label/range contradictions, ML disagreement,
  confidence calibration, unknown evidence names and hallucinations.
- Revision feedback is fed back via `revise`; revision count and trace entries
  are contract-visible.
- Adaptation triggers when the Critic overrides the first answer: threshold is
  lowered by 0.05 (floor 0.2), `get_feature_importance` and
  `find_similar_cases` become mandatory, and the event is logged with
  before/after state.
- Episodic memory stores the wrong answer, feedback, fix and feature signature;
  later cases retrieve it by range-normalised similarity.

## 5. Memory and reporting

- Short-term: sliding window of recent case outcomes, included in the ReAct
  prompt and marked `[MEMORY-USED]`.
- Episodic: persisted errors/fixes, ranked by feature distance; used entries
  appear in `DiagnosisResult.memory_used`.
- Reporter reads only `messages.jsonl` and `events.jsonl`, writes
  `reports/reflection_<session>.md`, cites a `[log:<id>]` for every statement,
  and marks unverifiable statements `[UNSUPPORTED]`.

## 6. Evaluation

- Setup: 20 recordings from 12 held-out TEST subjects (threshold tuned on
  train subjects only), 3 repeats per method, mock LLM (no API key), vendored
  UCI 470 data (756 recordings / 252 subjects) and the subject-grouped trained
  random forest; 10 methods evaluated by `python -m app.eval.run_eval --mode
  mock --n-cases 20 --repeats 3`.
- Result table (from `backend/results/results.csv`; `interpretation.md` in the
  same directory is generated from these numbers, never hand-written):

| Method | Accuracy | F1 | Time (s) | Steps | LLM calls | Halluc. rate | Fallback rate |
|--------|----------|----|----------|-------|-----------|--------------|---------------|
| io | 0.450 | 0.522 | 0.003 | 1.0 | 60 | 0.0 | 0.0 |
| zero_shot_cot | 0.600 | 0.636 | 0.005 | 1.0 | 60 | 0.0 | 0.0 |
| few_shot | 0.450 | 0.522 | 0.004 | 1.0 | 60 | 0.0 | 0.0 |
| few_shot_cot | 0.550 | 0.571 | 0.005 | 1.0 | 60 | 0.0 | 0.0 |
| self_consistency | 0.600 | 0.636 | 0.019 | 5.0 | 300 | 0.0 | 0.0 |
| ml_only | 0.650 | 0.588 | 0.042 | 1.0 | 0 | 0.0 | 0.0 |
| tot | 0.450 | 0.000 | 0.247 | 4.0 | 120 | 0.0 | 1.0 |
| react | 0.650 | 0.588 | 0.433 | 3.0 | 360 | 0.0 | 1.0 |
| tot_react | 0.650 | 0.588 | 0.718 | 7.0 | 480 | 0.0 | 1.0 |
| react_reflection | 0.650 | 0.588 | 0.713 | 3.8 | 456 | 0.0 | 1.0 |

- Honesty reading of the table: mock mode makes the *reasoning methods*
  deterministic and offline, so their accuracy measures the pipeline, not a
  language model. `fallback_rate` is measured per run: 1.0 for the four
  schema-strict methods because the mock LLM never returns schema-valid
  reasoning JSON (their deterministic fallbacks answer instead), 0.0 for the
  methods whose prompts the mock answers parseably, and 0.0 for `ml_only`
  (no LLM). The hallucination rate is measured by running the Critic's
  citation checks over each final answer. Treat the table as a pipeline
  smoke test, not evidence of clinical accuracy.
- Real mode (`--mode real`, key in `backend/.env`) was exercised end to end:
  when the endpoint answers, non-fallback results are recorded and the first
  non-fallback `react_reflection` answer is saved to
  `results/real_sample.json`; when it does not (rate limit / quota), every
  method degrades to its deterministic fallback, `fallback_rate` reports 1.0
  and `interpretation.md` says the endpoint was unreachable. `python
  scripts/check_llm.py` reports live connectivity, latency and JSON validity.
- Model quality is reported separately from the reasoning harness: grouped
  cross-validation and the subject-level holdout live in `models/meta.json`
  (accuracy is not inflated by the leaky random split, which is recorded
  there only as a labelled comparison).

## 7. Demo evidence

- `python -m app.demo` (or `make demo`) resets logs, policy and episodic memory
  for reproducibility; every number below was produced by the run on
  2026-12-14 in mock mode (transcript: `logs/demo_transcript.txt`, session
  `demo_20261214_125429`, report `reports/reflection_demo_20261214_125429.md`).
- Case selection: the top candidate `s17::s17_r0` had no failure (io HEALTHY
  0.74, Critic approved), so the demo used its work-plan fallback — the
  borderline case with the lowest ML confidence, `s194::s194_r0` (0.47) —
  which produced a natural failure; nothing is fabricated.
- Case A (`s194::s194_r0`, ground-truth HEALTHY): io first answers **PD 0.65
  (wrong)**; the Critic rejects it ("20 features lie inside the healthy
  range", "conflicts with the ML model: P(PD)=0.53 → HEALTHY"); revision 1
  flips the answer to **HEALTHY 0.90**, revision 2 addresses the residual
  overconfidence; final HEALTHY 0.90, stop `max_revisions`, 2 revisions. The
  adaptation policy triggers (threshold 0.70 → 0.65, mandatory tools
  `get_feature_importance` + `find_similar_cases`) and episodic memory stores
  the error (`epi_24589febc5`: wrong=PD 0.65, fix=HEALTHY 0.90).
- Case B (`s58::s58_r1`, ground-truth PD, chosen by feature similarity 0.733,
  never by its outcome): io baseline PD 0.55 (correct label, low confidence);
  the adapted ReAct+reflection answers PD 0.90 with both memory types cited
  (`short_term:st_42c9b7ba4c`, `episodic:epi_24589febc5`). The label stays
  PD — the demo claims improved calibration (0.55 → 0.90), not a label flip.
- Reporter: `reports/reflection_demo_20261214_125429.md` — Critic
  verification `approved=True`, 44 references, 0 unsupported, every bullet
  cited with `[log:<id>]`.
- Hallucination guard: a labelled negative control fabricates citations under
  a separate `guard_control::...` case id; the Critic rejects it and logs a
  real `HALLUCINATION` event, so the tracker shows the guard as done while the
  case report stays free of the control.
- Tracker after the demo: all ten items — Communication (3 mechanisms),
  Coordination, Observation, Reasoning, Loops, Adaptation, Memory, Reflection,
  Hallucination guard and RAG — are `done` with `is_stub=false`.
- Transcript: `logs/demo_transcript.txt`; report:
  `reports/reflection_demo_20261214_125429.md`.

## 8. Limitations and next steps

- Mock LLM cannot follow JSON schemas; deterministic fallbacks are used,
  logged, and surfaced per method as `fallback_rate`. Real mode is wired
  (Gemini via the OpenAI-compatible endpoint, key in git-ignored
  `backend/.env`) and was verified live; full real-mode evaluation depends on
  the endpoint's quota and degrades to `fallback_rate=1.0` when it is
  exhausted, which `interpretation.md` reports instead of hiding.
- The real UCI data IS present and used: primary is UCI 470 (756 recordings,
  252 subjects, vendored) with UCI 174 (195 recordings, 32 subjects) as the
  offline fallback; all reported dataset facts are computed from the file.
  Accuracy numbers come from subject-grouped evaluation only (see
  `models/meta.json`).
- The Critic's range-based contradiction check can flag mixed evidence even
  when the ML probability is high; this is visible in Case B and is a feature
  for calibration, not a failure.
- Eval numbers: `backend/results/results.csv` plus the generated
  `interpretation.md` and `eval_meta.json` (mode, cases, repeats, dataset
  facts); every table in this outline is copied from those files.
- The event-bus logging cycle is fixed in `core/message_bus.py`; the old
  `event_guard` harness has been removed.
- A git repository with a GitHub remote exists (`main` pushed); `make` is not
  available in this environment, so tests, eval and demo run with raw
  `python -m` / `pytest` commands.
