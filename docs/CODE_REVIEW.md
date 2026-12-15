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
| F11 | HIGH | `data/uci_470_pd_speech.csv`, `data/uci_174_parkinsons.csv` (vendored), `app/ml/features.py` | UCI id 470 unreachable -> always synthetic separable data (O1) | primary real UCI 470 CSV vendored at `backend/data/uci_470_pd_speech.csv` (756 recordings / 252 subjects) with UCI 174 (`uci_174_parkinsons.csv`, 195/32) as offline fallback, selected by `DATASET=470\|174`; loader normalises both to one schema and records `dataset_facts` computed from the file into `models/meta.json` |
| F12 | HIGH | `app/ml/train.py` | final model fit on ALL data; eval subjects were in training (O2); threshold tuned on the test fold (O3); ranges from all labels (O4) | subject-grouped evaluation: repeated StratifiedGroupKFold (5 folds x 3 repeats) over ALL subjects plus a subject-level 70/30 holdout (176 train / 76 test subjects); threshold tuned by inner subject-grouped CV on train only; feature ranges computed from the train split; grouped-CV, leaky-split (labelled) and real-gender comparisons all recorded in `backend/models/meta.json` |
| F13 | MED | `app/ml/ml_agent.py`, `app/core/policy.py` | runtime ignored the tuned threshold (policy hardcoded 0.5) | ml_agent loads `meta.json` (threshold, train ranges, test subjects); policy starts from the tuned threshold when it has no explicit adaptation |
| F14 | MED | `app/eval/run_eval.py` | evaluation picked borderline subjects across ALL subjects (O2/O5) | evaluates recordings of the held-out test subjects only (borderline-first), configurable via `--n-cases` (default 20) and `--repeats` (default 3); `results.md` states dataset, split, LLM mode and both `hallucination_rate` and `fallback_rate` |
| F15 | MED | `app/core/rag.py` | retrieval indexed all subjects incl. evaluation cases | held-out test subjects excluded from the corpus (labels were already absent) |
| F16 | MED | `app/reasoning/common.py` `call_json()` | prompt-injection guard `guard_input` existed but was never called (O6) | conversation sanitised before every LLM call; rewritten input logs a `GUARD:input` event |
| F17 | MED | `app/core/contract.py`, `app/agents/diagnosis_agent.py`, `frontend/src/api.ts` | unapproved answer delivered at `max_revisions` with no flag (O7) | new optional `DiagnosisResult.critic_approved` (default `True`); report shows `Critic: APPROVED / NOT APPROVED`; recorded in `docs/CONTRACT_CHANGES.md` |
| F18 | LOW | `app/reasoning/io_prompt.py` | direct `llm.chat` unguarded - `/api/run method=io` could 500 offline (O8) | wrapped; transport failure uses the deterministic range-based answer |
| F19 | LOW | `app/reasoning/react.py` tool runner | `k` parsed outside try - malformed value crashes the tool call (O9) | parsed in try/except, clamped to 1..10 |
| F20 | LOW | `frontend/vite.config.ts` | 1.08 MB single JS chunk (O10) | `manualChunks` splits three (480 kB) / recharts (520 kB) / vendor (15 kB) / app (65 kB) |
| F21 | LOW | `data/download_uci.py` | download script wrote to the wrong folder (root `data/` instead of `backend/data/`) and never extracted the zip | rewritten: dual-dataset (`--dataset 470\|174\|all`), ucimlrepo first (merges ids so `name` survives) -> direct URL -> `.rar` extraction via bsdtar; writes `backend/data/uci_470_pd_speech.csv` / `uci_174_parkinsons.csv`; tested for both datasets |
| F22 | LOW | `.gitignore`, `.vscode/`, `README.md` | trained model/dataset ignored (fresh clone needed network+training); no VS Code run configs; README said "252 subjects" and "12 held-out cases" | model+meta+both UCI CSVs committed; `.vscode/launch.json` with F5 configs incl. a Full Stack compound; README rewritten with a VS Code section and the real numbers |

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

1. **Real data**: primary vendored UCI 470 CSV - 756 recordings, 252
   subjects, one clinic, one vowel; offline fallback UCI 174 (195
   recordings, 32 subjects). Not a clinical-grade dataset; decision-support
   prototype only, NOT a medical device.
2. **Honest split**: subject-grouped evaluation - repeated grouped CV over
   all 252 subjects (recording accuracy 0.815 +/- 0.047, subject-level
   0.831 +/- 0.005) and a subject-level 70/30 holdout (176 train / 76 test
   subjects; holdout accuracy 0.746, AUC 0.803, threshold tuned on train
   subjects only). The leaky random split (0.849) is recorded in
   `models/meta.json` only as a labelled comparison, never as the headline.
3. **Mock LLM**: `LLM_MODE=mock` returns deterministic canned reasoning;
   token counts and call counts are real plumbing, not model output. Real
   mode is configured for Gemini via the OpenAI-compatible endpoint
   (`backend/.env`, git-ignored; presets in `.env.example`) and verified
   live with `python scripts/check_llm.py`.
4. **Reasoning-method accuracies under mock LLM** measure the plumbing
   against held-out labels, not LLM intelligence; `fallback_rate` in
   `results.csv` shows exactly which methods answered deterministically.

## 4. Verification evidence (audit pass, 2026-12-14)

- `python -m pytest -q` -> **63 passed** (tests forced to `LLM_MODE=mock`;
  eval test writes to a temp dir so it cannot clobber `results/`;
  includes dataset-facts, LLM retry/backoff and auth-fail-fast tests)
- `python -m app.eval.run_eval --mode mock --n-cases 20 --repeats 3` ->
  10 methods x 20 recordings from 12 held-out subjects; results.csv /
  results.md / interpretation.md (generated) / eval_meta.json written
- `python -m app.eval.run_eval --mode real ...` -> completes with
  `fallback_rate=1.0` and an honest "endpoint unavailable" interpretation
  while the endpoint is rate-limited; no crash (all direct `llm.chat`
  callers guarded)
- `python scripts/check_llm.py` -> live Gemini call OK (model
  `gemini-3.8-flash`, ~3.6 s, valid JSON, exit 0) when quota allows
- `python -m app.demo` -> exit 0 (mock, session `demo_20261214_125429`):
  top candidate `s17::s17_r0` approved (no failure), work-plan fallback
  `s194::s194_r0` shows a natural failure (io PD 0.65 wrong -> Critic
  rejection -> HEALTHY 0.90, threshold 0.70 -> 0.65, episodic
  `epi_24589febc5`), Case B `s58::s58_r1` uses both memory types (PD 0.55 ->
  PD 0.90); reporter `approved=True`, 44 refs, 0 unsupported; hallucination
  control fires; tracker all 10 done; dataset note reflects 756/252
- Live API: `/api/health` ok; **756 cases**; `/api/llm/status` (probe +
  config-only poll); `POST /api/run` degrades to `fallback_used=true` with
  a grounded deterministic answer when the LLM is unreachable
- Frontend: `npm run build` green (tsc + vite, chunk-split output)
- Playwright UI smoke (`channel=chrome`): 0 console errors, 0 failures —
  run pipeline, all 5 Page views (Overview / Past results / Ask a question /
  Performance report / Technical details), Ask answers via RAG fallback, scene
  camera preset dropdown; screenshots in `docs/screenshots/`

## 5. Remaining before final review

- `ABM assignment3_report.docx` (WhatsApp transfers folder, 12 Dec) is
  superseded: the current Word deliverables are
  `report/ABM_Assignment3_Project_Report.docx` and
  `report/ABM_Assignment3_Reflection_Report.docx` (generated 2026-12-14 from
  `results.csv` + `meta.json`); the requirement mapping is in
  `docs/REQUIREMENTS_MAP.md`.
- Gemini free-tier quota was exhausted during this pass (HTTP 429);
  rerun `python scripts/check_llm.py` and `run_eval --mode real` once it
  resets to capture `results/real_sample.json`.

## 6. Addendum: correctness/honesty audit pass (2026-12-14)

Fixes applied during the full audit (data -> LLM -> eval -> docs):

| # | Sev | Location | Issue | Fix |
|---|-----|----------|-------|-----|
| F23 | HIGH | `app/core/config.py` | plain pydantic `Settings()` never read `os.environ`; `load_dotenv` set variables that were ignored, so `LLM_MODE=real` (and every other env var) silently stayed at defaults - health looked correct only because it read `os.environ` directly | `get_settings()` now binds every field alias present in the environment explicitly, falling back to defaults on malformed values |
| F24 | HIGH | `app/core/llm.py` | real mode had no retries, fixed 60 s timeout, `response_format` always sent, no per-call record, one generic `RuntimeError` | retries with exponential backoff on 429/5xx/timeouts honouring `Retry-After` (`LLM_MAX_RETRIES`, `LLM_TIMEOUT_S`), typed errors (`LLMTimeoutError`/`LLMRateLimitError`/`LLMServerError`/`LLMAuthError`/`LLMBadRequestError`), `response_format` gated on `LLM_JSON_MODE`, every call appended to `logs/llm_calls.jsonl` (latency/tokens/cache/attempts), `probe()` for readiness checks |
| F25 | MED | `scripts/check_llm.py`, `app/api.py` | no way to ask "is the LLM actually reachable and does it return valid JSON?" | `python scripts/check_llm.py` (exit 0/1) and `GET /api/llm/status` (tiny JSON probe -> mode, model, latency, JSON validity; `?probe=0` for a cheap poll) |
| F26 | MED | `app/core/contract.py` + all reasoning methods + `guards.py` + `diagnosis_agent.py` | no signal for "a deterministic fallback answered instead of the LLM" | new optional `RunResult.fallback_used` (default `False`, recorded in `CONTRACT_CHANGES.md`), marked at every fallback site (call_json, io/react/tot/reflection/self_consistency, `_fallback_result`), propagated through `guard_output`, consumed once per run; eval aggregates it as `fallback_rate` |
| F27 | MED | `app/reasoning/few_shot.py`, `few_shot_cot.py`, `zero_shot_cot.py`, `self_consistency.py` | direct `llm.chat` unguarded - real mode crashed the eval on transport failure; self_consistency cast fake HEALTHY votes on failure | wrapped (deterministic default + `fallback_used`); self_consistency records no vote for failed samples and uses the evidence fallback only when zero votes are usable |
| F28 | MED | `app/eval/run_eval.py` | no CLI, misleading `(real)` labels, hand-written interpretation, no fallback signal | `--mode real\|mock`, `--n-cases` (20), `--repeats` (3); `stub` column replaced by `implementation=implemented`; `fallback_rate` column + chart; `interpretation.md` generated from the run; `eval_meta.json` (mode/cases/repeats/dataset facts); `results/real_sample.json` captured on the first non-fallback real answer |
| F29 | LOW | `backend/tests/conftest.py`, `tests/test_app.py` | tests relied on the F23 bug (always-mock) and the eval test overwrote the committed `results/` baseline | conftest forces `LLM_MODE=mock` before any app import; eval test writes to `tmp_path` |
| F30 | LOW | `docs/*`, `README.md`, `.env.example`, `knowledge/voice_biomarkers.md` | stale 174-era claims (synthetic fallback, "252 subjects not present", old case ids, "all methods reported real", 22/10 split) | README/architecture/report_outline/CONTRACT_CHANGES updated to the computed 470 facts; report tables copied from the regenerated results; `.env.example` documents `DATASET` + provider presets incl. Gemini; knowledge base gained the 470 feature vocabulary |
