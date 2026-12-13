# Architecture â€” parkinsons.mas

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
- **RAG** (`core/rag.py`): indexes training-subject summaries plus
  `knowledge/voice_biomarkers.md`; `retrieve_context(query, k)` returns text
  with source ids; TF-IDF fallback if embeddings unavailable.
- **LLM client** (`core/llm.py`): OpenAI-compatible chat; `LLM_MODE=mock`
  returns deterministic JSON; disk cache keyed by (prompt, temperature, sample
  index); counts calls/tokens/latency per case.
- **Cancel** (`core/cancel.py`): global `CancelToken`; every loop checks
  `is_set()`; `POST /api/stop` sets it; logs `[STOP:human_stop]`.
- **Reasoning methods** (`reasoning/`): `io`, `zero_shot_cot`, `few_shot`,
  `few_shot_cot`, `self_consistency`, `ml_only` (Rameen); `tot`, `react`,
  `tot_react`, `react_reflection` (Qaim). Each `run(case, memory) ->
  RunResult`.
- **Critic â†’ Diagnosis loop** (Qaim): `critic.review()` returns
  `{approved, issues, feedback, hallucinations}`; diagnosis orchestrator drives
  revisions and reports stop reasons.

## Data / ML

- UCI ID 470 (Sakar et al. 2018) via `ucimlrepo`, fallback CSV/synthetic.
- Splits grouped by subject id (StratifiedGroupKFold / LOSO); no leakage.
- Scaling / feature-selection / threshold / class weights fit inside folds.
- `backend/app/ml/train.py` records baseline vs each improvement in
  `results/ml_experiments.json`.

## Disclaimer

Decision-support prototype, not a medical device. 252 subjects, single clinic,
one vowel. Not for clinical use.
