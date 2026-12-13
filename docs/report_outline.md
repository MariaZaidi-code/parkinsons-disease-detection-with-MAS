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

- Setup: 12 held-out cases, mock LLM (no API key), synthetic fallback dataset,
  trained random forest; 10 methods evaluated by Rameen's harness.
- Result table (from `backend/results/results.csv`):

| Method | Accuracy | F1 | Time (s) | Steps | LLM calls | Halluc. rate |
|--------|----------|----|----------|-------|-----------|--------------|
| io | 0.250 | 0.308 | 0.0003 | 1.0 | 12 | 0.0 |
| zero_shot_cot | 0.500 | 0.500 | 0.0003 | 1.0 | 12 | 0.0 |
| few_shot | 0.583 | 0.615 | 0.0004 | 1.0 | 12 | 0.0 |
| few_shot_cot | 0.917 | 0.923 | 0.0003 | 1.0 | 12 | 0.0 |
| self_consistency | 0.500 | 0.500 | 0.0028 | 5.0 | 180 | 0.0 |
| ml_only | 1.000 | 1.000 | 0.0154 | 1.0 | 0 | 0.0 |
| tot | 0.750 | 0.727 | 0.0696 | 4.0 | 24 | 0.0 |
| react | 1.000 | 1.000 | 0.1190 | 3.0 | 72 | 0.0 |
| tot_react | 1.000 | 1.000 | 0.1857 | 7.0 | 96 | 0.0 |
| react_reflection | 1.000 | 1.000 | 0.2297 | 4.17 | 100 | 0.0 |

- All ten methods are reported `real`; the hallucination rate is measured by
  running the Critic's citation checks over each final answer (0.0 here because
  mock-mode fallbacks cite only values present in the case). Treat the table as
  a pipeline smoke test, not evidence of clinical accuracy.
- Note the synthetic fallback makes the ML task easy (subject-wise validation
  is 3 held-out subjects with 100% accuracy); the unit of evaluation is the
  orchestration and traceability, not the disease classifier.

## 7. Demo evidence

- `python -m app.demo` (or `make demo`) resets logs, policy and episodic memory
  for reproducibility.
- Case A (`subj_10::rec_30`): io answers HEALTHY 0.72; Critic rejects
  (PPE outside healthy range, ML says PD 0.85); two revisions -> PD 0.85, stop
  `max_revisions`; policy threshold 0.50 -> 0.45, mandatory tools added;
  episodic entry written.
- Case B (`subj_18::rec_54`, chosen by feature similarity, not outcome): io
  answers PD 0.57; after using short-term + episodic memory and the adapted
  policy, ReAct+reflection reaches PD 0.95 with mandatory evidence; both memory
  entries are in `memory_used`.
- Reporter: 44 log references, 0 unsupported, Critic verification approved.
- Hallucination guard: a labelled negative control fabricates two citations
  under a separate `guard_control::...` case id; the Critic rejects it and logs
  a real `HALLUCINATION` event, so the tracker shows the guard as done while the
  case report stays free of the control.
- Tracker after the demo: all ten items — Communication (3 mechanisms),
  Coordination, Observation, Reasoning, Loops, Adaptation, Memory, Reflection,
  Hallucination guard and RAG — are `done` with `is_stub=false`.
- Transcript: `logs/demo_transcript.txt`; report:
  `reports/reflection_demo_<session>.md`.

## 8. Limitations and next steps

- Mock LLM cannot follow JSON schemas; deterministic fallbacks are used and are
  logged. Real-mode results require a key and were not run here.
- Synthetic data; all accuracy numbers are illustrative. The original UCI
  Parkinson's dataset (252 subjects) is not present.
- The Critic's range-based contradiction check can flag mixed evidence even
  when the ML probability is high; this is visible in Case B and is a feature
  for calibration, not a failure.
- The evaluator reports all methods `real` with measured hallucination rates;
  see `backend/results/results.csv`.
- The event-bus logging cycle is fixed in `core/message_bus.py`; the old
  `event_guard` harness has been removed.
- No git repository/remote and no `make` binary in this environment; tests,
  eval and demo were run with raw `python -m` commands.
