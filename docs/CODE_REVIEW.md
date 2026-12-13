# CODE_REVIEW.md - parkinsons-mas (Rameen + Qaim merge)

Date: 2026-12-13 (final pass). Scope: backend detection pipeline (agents,
reasoning methods, ML, evaluation, safety/coordination), frontend
integration, demo script, data/training honesty.
Method: three independent review passes (reasoning methods / agents+core /
ML+eval) over the merged tree, a fix session, and live verification.

**Status: all findings below are fixed or explicitly dispositioned.** Final
verification: 53/53 pytest green, demo exit 0, eval on held-out test subjects,
frontend `npm run build` green, live API smoke green.

---

## 1. Fixes applied

| # | Sev | Location | Issue | Fix |
|---|-----|----------|-------|-----|
| F1 | HIGH | `app/agents/diagnosis_agent.py` (observe/predict/reason/report) | `assign()`/`complete()` raise on cancel; cancel mid-run 500s the API (B1) | wrapped in try/except; cancel stops the run instead of crashing it |
| F2 | HIGH | `app/agents/diagnosis_agent.py` `revise()` (B2) | unguarded; exception inside a revision crashes the run | on exception: logs `[REFLECTION]`, sets `stop_reason=STOP_MAX_REVISIONS`, breaks |
| F3 | HIGH | `app/agents/diagnosis_agent.py` `_safe_review()` (B3) | critic exception propagates and kills the run | wrapped; failure yields `approved=False, issues=["critic unavailable..."]` |
| F4 | MED | `app/agents/diagnosis_agent.py` review loop (B5, I2) | critic work invisible to coordination/telemetry; no revision-loop events | COORD `assign/complete("review","critic")` around review; `LOOP:revision` events. Tracker 9/10 -> 10/10 |
| F5 | HIGH | `app/reasoning/common.py` `call_json()` | `llm.chat` transport exceptions escape -> every reasoning method can 500 | wrapped; failure falls through to the deterministic fallback |
| F6 | HIGH | `app/reasoning/react.py` (~304) | `cited_values` filtered by feature NAME only - LLM-invented values pass | `grounded_citations(cited, case)`; falls back to `top_evidence` |
| F7 | HIGH | `app/reasoning/reflection.py` `revise()` (~135) | revised answer stores ungrounded `cited_values` | `grounded_citations(...) or top_evidence(case)` |
| F8 | MED | `app/agents/critic_agent.py` `_range_evidence()` (~192) | PD-direction feature BELOW healthy range counted as PD support | counts as healthy support; named-PD list no longer polluted |
| F9 | MED | `app/demo.py` (`_load_candidates`/`_case`/`_choose_case_b`/io calls) | missing/corrupt candidates, unknown case id, <2 cases, offline `llm.chat` -> raw tracebacks | clean `SystemExit` messages saying what to run next |
| F10 | MED | `frontend/src/App.tsx`, `frontend/src/api.ts` | every Run hit the first case; no way to pick a case | header **CASE** selector fed by `/api/cases`; `triggerBackendRun(method, caseId?)` runs the selected case and reports its real subject id |
| F11 | HIGH | `data/parkinsons.csv` (vendored), `app/ml/features.py` | UCI id 470 unreachable -> always synthetic separable data (O1) | real UCI CSV vendored at `backend/data/parkinsons.csv`; loader prefers local CSV; recording ids like `phon_R01_S01_1` parsed into real subjects |
| F12 | HIGH | `app/ml/train.py` | final model fit on ALL data; eval subjects were in training (O2); threshold tuned on the test fold (O3); ranges from all labels (O4) | subject-level 70/30 holdout (22 train / 10 test); threshold tuned by inner subject-grouped CV on train only; feature ranges computed from the train split; all recorded in `backend/models/meta.json` |
| F13 | MED | `app/ml/ml_agent.py`, `app/core/policy.py` | runtime ignored the tuned threshold (policy hardcoded 0.5) | ml_agent loads `meta.json` (threshold, train ranges, test subjects); policy starts from the tuned threshold when it has no explicit adaptation |
| F14 | MED | `app/eval/run_eval.py` | evaluation picked borderline subjects across ALL subjects (O2/O5) | evaluates every recording (61) of the held-out test subjects only; `results.md` states data source, split and LLM mode |
| F15 | MED | `app/core/rag.py` | retrieval indexed all subjects incl. evaluation cases | held-out test subjects excluded from the corpus (labels were already absent) |
| F16 | MED | `app/reasoning/common.py` `call_json()` | prompt-injection guard `guard_input` existed but was never called (O6) | conversation sanitised before every LLM call; rewritten input logs a `GUARD:input` event |
| F17 | MED | `app/core/contract.py`, `app/agents/diagnosis_agent.py`, `frontend/src/api.ts` | unapproved answer delivered at `max_revisions` with no flag (O7) | new optional `DiagnosisResult.critic_approved` (default `True`); report shows `Critic: APPROVED / NOT APPROVED`; recorded in `docs/CONTRACT_CHANGES.md` |
| F18 | LOW | `app/reasoning/io_prompt.py` | direct `llm.chat` unguarded - `/api/run method=io` could 500 offline (O8) | wrapped; transport failure uses the deterministic range-based answer |
| F19 | LOW | `app/reasoning/react.py` tool runner | `k` parsed outside try - malformed value crashes the tool call (O9) | parsed in try/except, clamped to 1..10 |
| F20 | LOW | `frontend/vite.config.ts` | 1.08 MB single JS chunk (O10) | `manualChunks` splits three (480 kB) / recharts (520 kB) / vendor (15 kB) / app (65 kB) |
| F21 | LOW | `data/download_uci.py` | download script wrote to the wrong folder (root `data/` instead of `backend/data/`) and never extracted the zip | rewritten: writes `backend/data/parkinsons.csv` via ucimlrepo -> direct `.data` URL -> zip+extract |
| F22 | LOW | `.gitignore`, `.vscode/`, `README.md` | trained model/dataset ignored (fresh clone needed network+training); no VS Code run configs; README said "252 subjects" and "12 held-out cases" | model+meta+CSV committed (<300 KB); `.vscode/launch.json` with F5 configs incl. a Full Stack compound; README rewritten with a VS Code section and the real numbers |

Note: the earlier `react.py` multi-line import was normalized to a
parenthesized form while adding the `grounded_citations` import.

## 2. Disposition of the original open findings

| # | Was | Now |
|---|-----|-----|
| O1 HIGH synthetic-only data | **FIXED (F11)** - real UCI CSV vendored and used |
| O2 HIGH in-sample ML eval | **FIXED (F12/F14)** - subject holdout, eval on test subjects only |
| O3 HIGH threshold tuned on test | **FIXED (F12)** - tuned by inner CV on train subjects only |
| O4 MED label-leakage paths | **FIXED (F12/F13/F15)** - train-only ranges, test subjects out of retrieval, similar-cases restricted to train subjects. `/api/cases` still exposes `label` for the demo selector (documented, never used in prompts) |
| O5 MED eval n=12 | **FIXED (F14)** - 61 recordings of 10 held-out subjects |
| O6 MED guard_input dead code | **FIXED (F16)** |
| O7 MED unapproved answer delivered | **FIXED (F17)** - flagged end-to-end |
| O8 LOW io_prompt unguarded | **FIXED (F18)** |
| O9 LOW react k parse | **FIXED (F19)** |
| O10 LOW 1 MB chunk | **FIXED (F20)** |
| O11 LOW demo header mojibake | **DISPOSITIONED** - false positive: the header holds a proper en-dash; the "mojibake" was PowerShell's ANSI console rendering. A separate scan found and repaired genuine U+FFFD damage in `README.md` (now rewritten) |

## 3. Accuracy and data caveats (disclosed in results.md / README)

1. **Real data**: vendored UCI 470 CSV - 195 recordings, 32 subjects, one
   clinic, one vowel. Not a clinical-grade dataset; decision-support
   prototype only, NOT a medical device.
2. **Honest split**: model trained on 22 subjects, evaluated on 10 held-out
   subjects (61 recordings). Holdout: accuracy 0.82, AUC 0.955, threshold
   tuned on train only (`backend/models/meta.json -> holdout_test`).
3. **Mock LLM**: `LLM_MODE=mock` returns deterministic canned reasoning;
   token counts and call counts are real plumbing, not model output. Real
   mode needs a reachable OpenAI-compatible endpoint (`.env.example`).
4. **Reasoning-method accuracies under mock LLM** (e.g. `tot` 0.38) measure
   the plumbing against held-out labels, not LLM intelligence; with a real
   model the numbers will differ.

## 4. Verification evidence (final pass, 2026-12-13)

- `python -m pytest -q` -> **53 passed**
- `python -m app.demo` -> exit 0; Case A/B flow, policy adaptation, episodic
  memory reuse, hallucination control; dataset note reflects real counts
- `python -m app.ml.train` -> holdout acc 0.820 / AUC 0.955, meta.json written
- `python -m app.eval.run_eval` -> 61 held-out recordings x 10 methods;
  ml_only 0.8197, react/tot_react/react_reflection 0.8033, hallucination 0.0
- Live API: `/api/health` ok; 195 cases; `POST /api/run` tot (PD 0.95,
  `critic_approved=false`, 9 trace entries), react_reflection (PD 0.9, 21
  entries); `/api/tracker` 10/10 done; `/api/stream` SSE flowing
- Frontend: `npm run build` green (tsc + vite, chunk-split output)

## 5. Remaining before final review

- Push to GitHub (see git remote below) and keep the Documents copy in sync.
- `ABM assignment3_report.docx` (WhatsApp transfers folder) still unread -
  align report claims with the caveats in section 3.
