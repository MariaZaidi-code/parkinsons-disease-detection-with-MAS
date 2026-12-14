# Architecture — parkinsons-mas

Multi-agent system that screens Parkinson's disease from voice features and
compares reasoning methods. Rameen owns data/ML/infrastructure/UI/evaluation;
Qaim owns reasoning agents/Critic/memory/adaptation/Reporter.

## Mermaid diagram

```mermaid
flowchart TD
    UI[UI / React] -->|POST /api/run| API[FastAPI api.py]
    API --> Bus[(Message Bus<br/>message_bus.py)]
    API --> State[(Shared State<br/>shared_state.py)]
    Bus --> DA[Data Agent<br/>agents/data_agent.py]
    Bus --> MA[ML Agent<br/>agents/ml_agent.py]
    DA --> ML[ML models<br/>ml/features.py train.py ensemble.py]
    MA --> ML
    DA --> SS[(Shared State)]
    MA --> SS
    Bus --> RM[Reasoning Methods<br/>reasoning/*.py]
    RM --> LLM[LLM Client<br/>core/llm.py<br/>mock + real + cache]
    RM --> RAG[(RAG Store<br/>core/rag.py)]
    RAG --> KB[knowledge/voice_biomarkers.md]
    RM --> MB[Memory<br/>core/memory.py Qaim]
    RM --> DX[Diagnosis Agent<br/>agents/diagnosis_agent.py Qaim]
    DX --> CR[Critic<br/>agents/critic_agent.py Qaim]
    DX --> RP[Reporter<br/>agents/reporter_agent.py Qaim]
    CT[CancelToken<br/>core/cancel.py] -.->|POST /api/stop| RM
    CT -.->|checked in loops| DX
    SSE[SSE /api/stream] <--> Bus
    Logs[(logs/messages.jsonl)] <--> Bus
```

## HTTP API (FastAPI `app/api.py`)

| Endpoint | Purpose |
|----------|---------|
| `GET /api/health` | Status + active `LLM_MODE` |
| `GET /api/llm/status?probe=0\|1` | LLM readiness: mode/model/counts + one tiny live JSON probe |
| `GET /api/cases[?reveal=1]` | Case list; gold `label` hidden unless `reveal=1` (honest evaluation) |
| `POST /api/run` | Run one case (`{case_id, method}`) through the pipeline |
| `POST /api/stop` | Human stop via `CancelToken` |
| `GET /api/stream` | SSE: bus messages + tagged events |
| `GET /api/memory` | Memory snapshot (sensory / short-term / episodic + used entries) |
| `GET /api/tracker` | Requirement gates derived only from `logs/events.jsonl` (loops, stop reasons, reflection …) |
| `GET /api/results` | `results.csv` rows + `results.md` + generated `interpretation` + `eval_meta` |
| `GET /api/report/{session}` | Write/fetch the log-only reflection report (replay) |
| `GET /api/sessions` | List written reflection reports (replay view) |
| `GET /api/methods` | Registered reasoning methods |
| `GET /api/rag?q=&k=` | Raw RAG retrieval |
| `POST /api/ask` | RAG Q&A (`{question, case_id?}`) — configured LLM in real mode, verbatim passages with `fallback_used` when unreachable, extractive passages in mock mode |
| `GET /api/docs/architecture` | This document |

## Layers

- **Message bus** (`core/message_bus.py`): direct send, request, broadcast,
  subscribe. Every message appended to `logs/messages.jsonl` and pushed to the
  SSE stream at `GET /api/stream`.
- **Shared state** (`core/shared_state.py`): thread-safe dict with lock;
  `get/set/update/snapshot`.
- **Agents**: each implements `observe()`, `decide()`, `act()` and communicates
  only through bus + shared state.
- **Memory** (`core/memory.py`, Qaim): sensory / short-term / episodic
  layers + `snapshot()` with `used_entries`.
- **RAG** (`core/rag.py`): indexes `knowledge/*.md` (voice biomarkers +
  system architecture) as heading-aware ~900-char chunks, resolved to
  absolute repo paths so any launch CWD works; `retrieve_context(query, k)`
  returns text with source ids ranked by TF-IDF cosine similarity and
  drops chunks below `RAG_MIN_SIMILARITY` (default 0.05) as "no relevant
  passage". Training-subject feature-mean dumps are not Q&A context (no
  explanatory text). Chroma embeddings are opt-in (`RAG_USE_CHROMA=1`).
- **LLM client** (`core/llm.py`): OpenAI-compatible chat; `LLM_MODE=mock`
  returns deterministic JSON; disk cache keyed by (prompt, temperature, sample
  index); counts calls/tokens/latency per case.
- **Cancel** (`core/cancel.py`): global `CancelToken`; every loop checks
  `is_set()`; `POST /api/stop` sets it; logs `[STOP:human_stop]`.
- **Reasoning methods** (`reasoning/`): `io`, `zero_shot_cot`, `few_shot`,
  `few_shot_cot`, `self_consistency`, `ml_only` (Rameen); `tot`, `react`,
  `tot_react`, `react_reflection` (Qaim). Each `run(case, memory) ->
  RunResult`.
- **Critic → Diagnosis loop** (Qaim): `critic.review()` returns
  `{approved, issues, feedback, hallucinations}`; diagnosis orchestrator drives
  revisions and reports stop reasons.

## Data / ML

- Primary source: UCI ID 470 *Parkinson's Disease Classification* (Sakar et
  al. 2018), vendored at `backend/data/uci_470_pd_speech.csv` (756
  recordings, 252 subjects, 752 features + gender). Offline fallback: UCI
  ID 174 (Little et al. 2007) at `backend/data/uci_174_parkinsons.csv` (195
  recordings, 32 subjects). Selected by `DATASET=470|174`; loaders normalise
  both to one schema (`name`, `subject_id`, `status`, features).
- Dataset facts (recordings, subjects, class counts) are computed from the
  loaded file (`features.dataset_facts`) and stored in `models/meta.json`.
- Splits grouped by subject id (StratifiedGroupKFold repeated / LOSO); no
  leakage. Scaling / feature-selection / threshold / class weights fit
  inside folds.
- `backend/app/ml/train.py` records baseline vs each improvement in
  `results/ml_experiments.json`.

## Disclaimer

Decision-support prototype, not a medical device. 252 subjects, single clinic,
one vowel. Not for clinical use.
