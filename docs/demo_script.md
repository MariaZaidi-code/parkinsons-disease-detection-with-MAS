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
recorded run on 2026-12-12.

Setup:

- Top candidate: `subj_10::rec_30` (listed as `io_healthy_or_low_confidence`).
- ML: P(PD)=0.850 -> PD; io baseline: HEALTHY 0.72; Critic rejected.
- Failure type: wrong label, so no fallback candidate was needed.
- Case B by feature similarity to Case A, never by outcome:
  `subj_18::rec_54` (distance 0.869, similarity 0.535).

Case A:

- The data agent's `observe()` emits the `OBSERVE` event (plus `RAG`) as soon
  as it loads the case; the reporter includes it.
- io first pass: HEALTHY 0.72.
- Critic: `HEALTHY conflicts with key voice evidence: PPE=0.241517 above
  healthy max 0.22465` and `label HEALTHY conflicts with the ML model:
  P(PD)=0.85 with threshold 0.50 gives PD`.
- Revision 1: HEALTHY -> PD, 0.72 -> 0.85.
- Revision 2: PD -> PD, 0.85 -> 0.85; the Critic notes mixed range evidence
  (8 PD-like vs 11 healthy-like) and rejects the overconfidence.
- Final: PD 0.85, stop `max_revisions`, revisions 2.
- Adaptation: threshold 0.50 -> 0.45; mandatory tools
  `['get_feature_importance', 'find_similar_cases']`; reason
  `Critic overrode the first answer`.
- Episodic entry: wrong=HEALTHY 0.72, fix=revised to PD 0.85.

Case B:

- Baseline io: PD 0.57 (low confidence, Critic rejected).
- ML reference: P(PD)=0.990 -> PD.
- Adapted policy and memory: mandatory tools run first, then `get_features` and
  `run_ml_model`; the ReAct+reflection answer is PD 0.95.
- Memory used: one short-term entry and one episodic entry, both marked
  `[MEMORY-USED]`.
- The label stays PD but confidence improves from 0.57 to 0.95, and the report
  shows the evidence/tools that support the same decision. Be precise about
  this: the demo does not claim a label flip on this candidate.
- The Critic still flags mixed range evidence, so the stop is
  `max_revisions` and a second adaptation lowers the threshold to 0.40.

Reporter:

- Report path: `reports/reflection_demo_<session>.md`.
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
  reasoning methods use their deterministic, logged fallbacks. This is expected
  and proves the failure path works.
- Synthetic data: the original UCI dataset is absent and `ucimlrepo` is not
  installed, so the ML model is trained on the deterministic synthetic
  fallback. All probabilities are illustrative.
- The evaluator reports all ten methods `real` with a measured hallucination
  rate (see `results/results.csv`).
- The console may render the em dash in the report preview as `?` on Windows
  cp1252; the file is UTF-8.
- The event-bus logging cycle is fixed in `core/message_bus.py`, so logs stay
  small (tens of KB) instead of growing recursively.
