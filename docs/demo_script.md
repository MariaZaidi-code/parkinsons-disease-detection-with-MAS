# Demo script

## Purpose

Show end to end, in mock mode with no API key, that:

1. an initially wrong decision is caught by the Critic, revised, and produces a
   policy adaptation plus an episodic memory entry;
2. a later case uses short-term + episodic memory and the adapted policy to
   reach a better-calibrated decision;
3. the reporter writes a log-only report whose citations pass verification.

Nothing is hard-coded: the case IDs and outcomes are read from
`backend/results/demo_candidates.json` and recomputed from the current model on
every run.

## Prerequisites

- Working directory: `backend` (the demo also works from the repository root if
  the package is on `PYTHONPATH`, but `backend` is the tested path).
- Trained model artifacts: `models/rf_best.pkl`, `models/feature_cols.pkl`,
  `models/ranges.pkl`. If missing, run `python -m app.ml.train` once.
- Mock mode (default): no `.env`, no key.
- Optional: `python -m app.eval.run_eval` first to regenerate
  `results/demo_candidates.json` for the current model. The demo reads the top
  candidate and never assumes a particular case.

## Run

From the repository root, if `make` is available:

```bash
make demo
```

Equivalent raw command (used in this environment, which has no `make`):

```bash
cd backend
python -m app.demo
```

The demo:

- truncates `logs/messages.jsonl` and `logs/events.jsonl`;
- resets `memory/policy.json` and the episodic/short-term stores, so the run is
  reproducible and readable (it never resets the trained model);
- prints a transcript to the console, `backend/logs/demo_transcript.txt` and
  `logs/demo_transcript.txt`;
- writes the report to `backend/reports/reflection_demo_<session>.md` and copies
  it to `reports/reflection_demo_<session>.md`;
- exits non-zero on failure.

Expected runtime: a few seconds in mock mode.

## What the current run showed

The exact IDs change when `demo_candidates.json` changes; the following is the
recorded run on 2026-12-14 in mock mode (session `demo_20261214_125429`).

Setup:

- Top candidate: `s17::s17_r0` (listed as `io_healthy_or_low_confidence`).
- ML: P(PD)=0.550 -> HEALTHY; io baseline: HEALTHY 0.74; Critic approved —
  no natural failure on the top candidate.
- Work-plan fallback: the borderline candidate with the lowest ML confidence,
  `s194::s194_r0` (0.47). ML: P(PD)=0.530 -> HEALTHY; io baseline: PD 0.65;
  Critic rejected. Failure type: wrong label (the case is ground-truth
  HEALTHY), so the fallback was needed.
- Case B by feature similarity to Case A, never by outcome:
  `s58::s58_r1` (distance 0.365, similarity 0.733).

Case A (`s194::s194_r0`):

- The data agent's `observe()` emits the `OBSERVE` event (plus `RAG`) as soon
  as it loads the case; the reporter includes it.
- io first pass: PD 0.65 — wrong.
- Critic: `PD contradicts the record: 20 features lie inside the healthy
  range and outside the PD range` and `label PD conflicts with the ML model:
  P(PD)=0.53 with threshold 0.70 gives HEALTHY`.
- Revision 1: PD -> HEALTHY, 0.65 -> 0.90 (the answer is corrected).
- Revision 2: HEALTHY -> HEALTHY, 0.90 -> 0.90; the Critic flags the residual
  overconfidence (P(PD)=0.53 is within 0.05 of 0.5) but the label stands.
- Final: HEALTHY 0.90, stop `max_revisions`, revisions 2.
- Adaptation: threshold 0.70 -> 0.65; mandatory tools
  `['get_feature_importance', 'find_similar_cases']`; reason
  `Critic overrode the first answer`.
- Episodic entry: `epi_24589febc5` wrong=PD 0.65, fix=HEALTHY 0.90 after 2
  revisions; short-term entry `st_42c9b7ba4c`.

Case B (`s58::s58_r1`, ground-truth PD):

- Baseline io: PD 0.55 (correct label; Critic flags low confidence 0.55
  < 0.60).
- ML reference: P(PD)=0.860 -> PD (threshold 0.65 after adaptation).
- Adapted policy and memory: mandatory tools run first; the ReAct+reflection
  answer is PD 0.90.
- Memory used: `short_term:st_42c9b7ba4c` and `episodic:epi_24589febc5`,
  both marked `[MEMORY-USED]`.
- The label stays PD but confidence improves from 0.55 to 0.90, and the report
  shows the evidence/tools that support the same decision. Be precise about
  this: the demo does not claim a label flip on this candidate.

Reporter:

- Report path: `reports/reflection_demo_<session>.md` (current run:
  `reflection_demo_20261214_125429.md`).
- Critic verification: `approved=True`, 44 references, 0 unsupported.
- Sections: what I was asked / what I did / what I understood / what went wrong
  and how it was fixed / what I stored in memory / confidence / limitations.
- Every bullet has a `[log:<id>]` citation.

Hallucination guard negative control:

- After Case B, the demo feeds the Critic a deliberately fabricated `RunResult`
  for the same case, citing `PPE` with a wrong value and a feature that does not
  exist.
- The Critic rejects it and logs a real `HALLUCINATION` event under a synthetic
  `guard_control::...` case id, so it is labelled as a test, not as a case
  result, and the reporter's case filter keeps it out of the case report.
- The requirement tracker then shows `Hallucination guard: done,
  is_stub=false`; Observation and RAG turn done from the data agent's events,
  and Communication turns done from the orchestrator's request-response
  messages. After the run all ten tracker items are `done` with
  `is_stub=false`.

## Reading the output

- `[ADAPTATION]` shows the policy state before and after, and the reason.
- `[REFLECTION]` lines are Critic decisions, revisions and episodic writes.
- `[MEMORY-USED]` lines name the exact short-term/episodic entries that entered
  the prompt.
- `[STOP:<reason>]` lines are the only valid loop terminators
  (`final_answer`, `confidence_reached`, `max_steps`, `timeout`,
  `human_stop`, `approved`, `max_revisions`, `queue_empty`).
- `MEMORY-USED`, `ADAPTATION`, `REFLECTION` and `STOP` events all use
  `is_stub=false`, so the requirement tracker lights up.

## Caveats to state when presenting

- Mock mode: the mock LLM never returns the required strict JSON, so the
  schema-strict reasoning methods use their deterministic, logged fallbacks
  (`fallback_rate` in `results/results.csv` shows which methods). This is
  expected and proves the failure path works. With `LLM_MODE=real` and a
  valid key the same pipeline uses Gemini; if the endpoint is unreachable it
  degrades to the same fallbacks with `fallback_used=true`.
- Data: the real UCI 470 dataset is vendored and used (756 recordings, 252
  subjects, one clinic, one vowel; UCI 174 is the offline fallback selected
  with `DATASET=174`). The model is the subject-grouped trained random
  forest; metrics live in `models/meta.json`. Not a clinical-grade dataset —
  decision-support prototype only, NOT a medical device.
- The evaluator reports all ten methods with `implementation=implemented`,
  a measured hallucination rate and a fallback rate (see
  `results/results.csv`); interpretation.md is generated from that run.
- The console may render the em dash in the report preview as `?` on Windows
  cp1252; the file is UTF-8.
- The event-bus logging cycle is fixed in `core/message_bus.py`, so logs stay
  small (tens of KB) instead of growing recursively.
