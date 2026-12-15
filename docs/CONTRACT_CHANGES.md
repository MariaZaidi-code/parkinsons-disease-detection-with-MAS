# Contract changes

Two **optional, backward-compatible** fields were added to the shared interface
contract (`backend/app/core/contract.py`). Everything else is unchanged.

| Change | Field | Rationale | Approved |
|--------|-------|-----------|----------|
| Added optional field to `DiagnosisResult` | `critic_approved: bool = True` | The critic revision loop can end at `max_revisions` without approval; callers (API/UI/report) must be able to flag such answers instead of presenting them as verified. Defaults to `True`, so no existing construction site or test changes behaviour. | Yes (optional field only, default-preserving) |
| Added optional field to `RunResult` | `fallback_used: bool = False` | Every reasoning method must surface when a deterministic fallback decided the answer instead of the LLM (transport failure, schema-invalid output). Eval aggregates it as `fallback_rate`; the UI can show it. Defaults to `False`, so existing constructions and tests are unaffected. | Yes (optional field only, default-preserving) |
| Added optional fields to `LLMResult` | `provider: Optional[str] = None` | Records which provider (gemini/groq/mock/fallback) produced the LLM response. | Yes (optional field only, default-preserving) |
| Added optional fields to `LLMResult` | `fallback_used: Optional[bool] = None` | True when a fallback/mock produced this instead of the requested live provider. | Yes (optional field only, default-preserving) |
| Added optional fields to `LLMResult` | `reason: Optional[str] = None` | Why this provider/mode was used (e.g. "gemini 429", "all real providers unavailable"). | Yes (optional field only, default-preserving) |

## Scaffold and workflow deviations

These are deliberate, documented deviations from the handoff. None changes a
contract shape.

| Item | Deviation | Rationale |
|------|-----------|-----------|
| `Makefile` | Added an additive `demo` target (existing targets untouched). | The authoritative task requires `make demo`; the handoff says not to edit the `Makefile`. The target only wraps `python -m app.demo`. |
| `backend/tests/test_app.py` | Replaced `test_stub_methods_marked` with `test_qaim_methods_are_implemented`. | The old test asserted that Qaim methods make zero LLM calls and return no tokens, which is the definition of a stub. It is obsolete once the stubs are replaced. The replacement asserts a real trace, at least one reasoning step and no `stub` marker, so coverage is stricter rather than weaker. |
| `backend/app/agents/reporter_agent.py` | Empty-section sentences now name the session or case id; log selection keeps only entries whose case id belongs to the recorded session (plus session-level entries). | The Critic verifies a statement against its cited log entry; generic sentences had no shared content words and were flagged `[UNSUPPORTED]`. The case filter keeps synthetic controls and unrelated cases out of the report. |
| `backend/app/reasoning/reflection.py` | `RevisionOutput.cited_values` is required (at least one value). | A revision must cite evidence. This also stops the mock LLM's generic `{label, confidence}` reply from being accepted as a revision, so mock mode uses the documented deterministic fallback instead of an arbitrary label. |
| `backend/app/agents/diagnosis_agent.py` | The final `STOP:<reason>` event data also records `label`, `confidence` and `method`. | Lets the log-only reporter state the final decision without inventing it. Additive log payload only. |
| `backend/app/reasoning/common.py` `RevisionOutput` / stop payloads | No contract fields changed; all additions are internal pydantic models or event `data` payloads. | Keeps `RunResult`, `DiagnosisResult` and `CriticReview` exactly as specified. |
| `backend/tests/test_app.py` | Replaced `test_stub_files_have_header_and_registry_complete` with `test_stub_files_removed_and_registry_complete`. | The scaffold test required the `# STUB` headers to remain; all ten headers (plus their "header retained" comments) were removed once the files are real implementations. The flipped test now asserts the headers are **gone** and keeps the registry-completeness checks, so coverage is stricter rather than weaker. |
| `backend/app/api.py` `GET /api/cases` | Gold `label` is omitted unless `?reveal=1` is passed (`labels_revealed` flag in the response). | Prevents the UI from leaking the answer before a run (honest evaluation). Additive query parameter; existing consumers that need labels pass `reveal=1`. |
| Data and LLM mode | Primary dataset is the real UCI 470 file vendored at `backend/data/uci_470_pd_speech.csv` (756 recordings, 252 subjects; facts computed from the file into `models/meta.json -> dataset_facts`); offline fallback UCI 174 at `backend/data/uci_174_parkinsons.csv` (195 recordings, 32 subjects), selected by `DATASET=470\|174`. Training uses subject-grouped evaluation (repeated StratifiedGroupKFold over all subjects + a subject-level 70/30 holdout, threshold tuned on train subjects only). LLM defaults to `LLM_MODE=mock` (deterministic, no API key). | Honest, reproducible numbers that run offline on a fresh clone. Synthetic data remains only as a last-resort fallback if the CSV is deleted. |

## Rameen-owned completions

The following files were completed so the whole system is functional. These
edits do not change any contract shape.

| File | What was completed |
|------|--------------------|
| `backend/app/core/message_bus.py` | `_emit` stops the `COMM:*` logging cycle after one nested level, so `log_event -> bus.broadcast -> log_event` no longer recurses. `request()` accepts an optional synchronous `handler` that produces a real `<type>.response` message; the fire-and-forget default is unchanged. |
| `backend/app/core/coordination.py` | `assign()` / `complete()` now emit `COORD` events with `is_stub=false`, matching the real protocol they describe. |
| `backend/app/agents/data_agent.py` | `observe()` now logs the `OBSERVE` and `RAG` events the tracker requires, and attaches retrieved RAG context to the observation. |
| `backend/app/core/rag.py` | Added `ensure_index()` (knowledge notes + label-free training-subject summaries) and made `retrieve_context()` self-initialising. Chroma is opt-in (`RAG_USE_CHROMA=1`); TF-IDF is the deterministic offline default. |
| `backend/app/eval/run_eval.py` | All ten methods are reported as `real`; `hallucination_rate` is measured from the Critic's citation checks; token totals no longer mirror call counts; the policy resets before each run for reproducibility. |
| `backend/app/api.py` | Added `GET /api/rag`; removed the duplicate `data_agent.observe` call (the orchestrator runs it). Added `GET /api/llm/status` (LLM readiness probe), `POST /api/ask` (RAG Q&A with honest `fallback_used` degradation), `GET /api/sessions` (replayable reflection reports); `GET /api/results` now also returns `interpretation` + `meta`; `GET /api/cases` gained label gating (`?reveal=1`). |
| `backend/requirements.txt` | Version ranges replaced exact pins that no longer install (e.g. `numpy==1.26.4` on Python 3.13). |
| `backend/tests/conftest.py` | Import-path setup plus `LLM_MODE=mock` forced before any test imports the app (tests must never hit a live endpoint; `load_dotenv(override=False)` keeps the pre-set value). |
