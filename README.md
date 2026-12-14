# parkinsons-mas

Multi-agent system that screens Parkinson's disease from voice features and
compares reasoning methods. University Assignment 3 — Agent-Based Modeling.

**Rameen's half:** data/ML, infrastructure, API, frontend, evaluation.
**Qaim's half:** diagnosis agent, critic, reporter, memory, policy, guards,
ToT/ReAct/reflection reasoning, demo script. Both halves are implemented.

> Disclaimer: decision-support prototype, NOT a medical device. Primary data:
> UCI 470 "Parkinson's Disease Classification" (Sakar et al. 2018) — 756
> recordings from 252 subjects, single clinic, one sustained vowel. Offline
> fallback: UCI 174 (Little et al. 2007) — 195 recordings from 32 subjects.
> Not for clinical use.

## Run in VS Code (recommended)

1. Open this folder in VS Code (`File > Open Folder...`).
2. Install extensions when prompted: **Python** (ms-python.python) and
   **ESLint/Volar** are enough; no others are required.
3. Press **F5** (or Run > Start Debugging) and pick a launch config:
   - **Full Stack (backend + frontend)** — starts both servers at once
   - **1. Backend (uvicorn :8000)** — API only
   - **2. Frontend (vite :5173)** — UI only
   - Also available: **Tests (pytest)**, **Demo (end-to-end)**,
     **Train model**, **Evaluation**
4. Open **http://localhost:5173** in your browser — the dark clinical
   workbench loads. The header **CASE** picker lists all 756 real recordings;
   hit **Run Diagnose** to stream a live pipeline run (agent bots, bus
   messages, telemetry, reasoning feed).
5. Stop with Shift+F5 (or close the terminal panels).

If F5 asks for an interpreter, choose any Python 3.10+ interpreter that has
`backend/requirements.txt` installed (step 2 below).

The backend API docs are at http://localhost:8000/docs and the live event
stream at http://localhost:8000/api/stream.

## Setup (manual, any terminal)

```bash
# 1. clone / open this folder
cd parkinsons-mas

# 2. install backend deps (Python 3.10+)
cd backend && pip install -r requirements.txt && cd ..

# 3. install frontend deps
cd frontend && npm install && cd ..

# 4. (optional) copy env and add your Groq key (recommended provider);
#    or export GROQ_API_KEY and the backend auto-configures Groq real mode.
#    LLM_MODE=mock also works with no key (deterministic, offline).
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env

# 5. (optional) retrain — NOT needed on a fresh clone: the trained model,
#    meta.json and the real UCI dataset are committed under backend/.
#    To refresh the dataset instead: python data/download_uci.py
cd backend && python -m app.ml.train && cd ..

# 6. run tests (63 passing)
cd backend && python -m pytest -q && cd ..

# 7. run backend  (terminal A)
cd backend && python -m uvicorn app.api:app --reload --port 8000
#   -> http://localhost:8000

# 8. run frontend (terminal B)
cd frontend && npm run dev
#   -> http://localhost:5173  (proxies /api to :8000)

# 9. (optional) evaluation + demo
cd backend && python -m app.eval.run_eval   # results in backend/results/
cd backend && python -m app.demo            # end-to-end transcript
```

On Windows use PowerShell equivalents (`Copy-Item`, separate terminals);
`make` targets exist but require GNU make — the plain commands above always
work.

## Environment variables

See `.env.example`. Key ones: `DATASET=470|174` (which UCI source to load),
`LLM_MODE=mock|real`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`,
`LLM_TEMPERATURE`. Recommended provider is Groq
(`https://api.groq.com/openai/v1`, model `llama-3.3-70b-versatile`); if
`GROQ_API_KEY` is present in the environment and no explicit `LLM_*` values
are set, the backend uses Groq in real mode automatically. In mock mode
everything runs with no API key and returns deterministic plausible JSON,
and Ask answers are assembled from the retrieved library passages.
Ask answers are always written in plain English — no numbers, scores or
technical jargon are shown to the reader.

## Data, training and evaluation honesty

Every number below is computed from the loaded file and stored in
`backend/models/meta.json -> dataset_facts` — nothing here is hard-coded.

- **Primary dataset (DATASET=470):** UCI 470 *Parkinson's Disease
  Classification* (Sakar et al. 2018), vendored at
  `backend/data/uci_470_pd_speech.csv` — 756 recordings, 252 subjects
  (3 recordings each; 188 PD / 64 healthy subjects; 564 / 192 recordings;
  752 numeric features + gender). Refresh with
  `python data/download_uci.py --dataset 470`.
- **Offline fallback (DATASET=174):** UCI 174 *Parkinsons* (Little et al.
  2007) at `backend/data/uci_174_parkinsons.csv` — 195 recordings, 32
  subjects (24 PD / 8 healthy), 23 features. Switch with `DATASET=174`
  (one line in `.env`).
- `python -m app.ml.train` uses **subject-grouped evaluation only**:
  - repeated grouped CV over ALL subjects (StratifiedGroupKFold 5 folds ×
    3 repeats): recording-level accuracy **0.815 ± 0.047**, ROC-AUC
    **0.839 ± 0.069**; subject-level accuracy **0.831 ± 0.005** (a
    subject's 3 recordings are averaged first)
  - a **leaky random split** (recordings shuffled across subjects) scores
    higher — 0.849 — and is recorded as *"leaky, not valid"* to show why
    grouping matters
  - **majority-class baseline:** 0.746 accuracy
  - subject-level 70/30 holdout (**176 train / 76 test subjects**), threshold
    tuned by inner grouped CV on train subjects only, feature ranges from
    the train split only → holdout accuracy **0.746**, balanced accuracy
    **0.737**, ROC-AUC **0.803** (threshold 0.70)
  - gender with/without comparison uses the **real** gender column (no
    synthetic gender is ever invented)
- `python -m app.eval.run_eval` evaluates every reasoning method on the
  held-out test subjects only (defaults: `--mode mock --n-cases 20
  --repeats 3`) and writes `results.csv` (incl. `hallucination_rate` and
  `fallback_rate`), `results.md`, charts, demo candidates, a **generated**
  `interpretation.md` and `eval_meta.json`. Use `--mode real` for live-LLM
  numbers (falls back honestly, with `fallback_rate=1.0`, if the endpoint is
  unreachable); `python scripts/check_llm.py` checks connectivity first.

## Run targets

- `make test` — pytest (63 passing)
- `make eval` — evaluation on the held-out test subjects
- `make demo` — end-to-end demo with transcript and reflection report
- `make run-backend` — uvicorn on :8000
- `make run-frontend` — Vite dev server

## Using the UI (localhost:5173)

Simple flow: **pick a case in the header → press RUN → read the result → ask
questions**. The gold label is hidden until the run finishes (the API only
returns it with `?reveal=1`). Tabs:

1. **Simulation Map** — 3D diorama (explicit camera buttons only; selecting an
   agent never moves the camera), agent status, PD-probability gauge, the real
   biomarkers cited by the last run, live reasoning trace, report + EHR export.
2. **Multi-Agent Bus** — live SSE message log.
3. **Reasoning Logs** — the assignment timeline: every tagged event in order.
4. **Memory & Replay** — requirement gates (loops with stop reasons),
   three-layer memory, and past reflection reports for replay.
5. **Ask & Explain** — RAG Q&A over the knowledge base (+ the selected case
   as plain-language context), answered in normal English with no numbers
   or jargon (Groq in real mode); falls back to plain library passages,
   flagged in the UI, when the LLM endpoint is down.
6. **Evaluation Reports** — results.csv table, charts, generated
   interpretation and eval metadata.

## Assignment requirements 1–13 → files

| # | Requirement | Files |
|---|-------------|-------|
| 1 | Repository scaffold | all folders + `__init__.py` |
| 2 | Data & ML | `backend/app/ml/{features,train,ensemble}.py`, `data/` |
| 3 | Agents (Rameen) | `backend/app/agents/{data_agent,ml_agent}.py` |
| 4 | Core | `backend/app/core/{message_bus,shared_state,llm,cancel,config,rag}.py` |
| 5 | Reasoning methods | `backend/app/reasoning/{io_prompt,zero_shot_cot,few_shot,few_shot_cot,self_consistency,ml_only}.py` |
| 6 | API | `backend/app/api.py` |
| 7 | Frontend | `frontend/` |
| 8 | Evaluation | `backend/app/eval/{run_eval,metrics}.py`, `backend/results/` |
| 9 | Docs | `README.md`, `docs/architecture.md`, `.env.example`, `Makefile` |
| 10 | Qaim modules | `backend/app/agents/{diagnosis_agent,critic_agent,reporter_agent}.py`, `backend/app/core/{memory,policy,guards}.py`, `backend/app/reasoning/{tot,react,tot_react,reflection}.py` |
| 11 | Tests | `backend/tests/` |
| 12 | Contract unchanged | `backend/app/core/contract.py` |
| 13 | Mock + real key mode | `backend/app/core/llm.py`, `.env.example` |

## Qaim's modules (all implemented)

The ten files once marked `# STUB` now contain the real implementations and
their scaffold headers have been removed (the scaffold test was flipped to
assert the headers are gone):

- `backend/app/agents/diagnosis_agent.py` — `process_case(case_id, method, use_critic)`
- `backend/app/agents/critic_agent.py` — `critic.review(case, result)` / `critic.verify_report(path)`
- `backend/app/agents/reporter_agent.py` — `reporter.write_report(session_id)`
- `backend/app/core/memory.py` — `memory.sensory/short_term/episodic`
- `backend/app/core/policy.py` — `policy.get()/policy.update()`
- `backend/app/core/guards.py` — input/output guards
- `backend/app/reasoning/tot.py` — `run(case, memory) -> RunResult`
- `backend/app/reasoning/react.py` — `run(case, memory) -> RunResult`
- `backend/app/reasoning/tot_react.py` — `run(case, memory) -> RunResult`
- `backend/app/reasoning/reflection.py` — `run(case, memory) -> RunResult`
- `backend/app/demo.py` — end-to-end demo (`make demo`)

All shapes come from `backend/app/core/contract.py`.

## Contract

`backend/app/core/contract.py` is the shared interface contract. Do not rename
or reshape anything; add optional fields only and note them in
`docs/CONTRACT_CHANGES.md`.

## Code review

See `docs/CODE_REVIEW.md` for the consolidated review: fixes applied
(crash guards, grounded citations, critic direction, holdout training,
prompt-injection guard wiring) and remaining caveats.
