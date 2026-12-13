# parkinsons-mas

Multi-agent system that screens Parkinson's disease from voice features and
compares reasoning methods. University Assignment 3 — Agent-Based Modeling.

**Rameen's half:** data/ML, infrastructure, API, frontend, evaluation.
**Qaim's half:** diagnosis agent, critic, reporter, memory, policy, guards,
ToT/ReAct/reflection reasoning, demo script. Both halves are implemented.

> Disclaimer: decision-support prototype, NOT a medical device. 195 recordings
> from 32 subjects (UCI 470, single clinic, one vowel). Not for clinical use.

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
   workbench loads. The header **CASE** picker lists all 195 real recordings;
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

# 4. (optional) copy env — LLM_MODE=mock is the default, no API key needed
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env

# 5. (optional) retrain — NOT needed on a fresh clone: the trained model,
#    meta.json and the real UCI dataset are committed under backend/.
#    To refresh the dataset instead: python data/download_uci.py
cd backend && python -m app.ml.train && cd ..

# 6. run tests (53 passing)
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

See `.env.example`. Key ones: `LLM_MODE=mock|real`, `LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_MODEL`, `LLM_TEMPERATURE`. In mock mode everything runs
with no API key and returns deterministic plausible JSON.

## Data, training and evaluation honesty

- The real UCI 470 dataset is vendored at `backend/data/parkinsons.csv`
  (195 recordings, 32 subjects). Refresh with `python data/download_uci.py`.
- `python -m app.ml.train` splits **subjects** 70/30 (22 train / 10 test),
  tunes the decision threshold on train subjects only, computes feature
  ranges from the train split only, and writes `backend/models/meta.json`.
- The committed model scores **accuracy 0.82 / AUC 0.955** on the 10
  held-out test subjects (`meta.json -> holdout_test`).
- `python -m app.eval.run_eval` evaluates every reasoning method on all 61
  recordings of the held-out test subjects and writes `results.csv`,
  `results.md`, charts and demo candidates. `results.md` states the data
  source, the split and the LLM mode.

## Run targets

- `make test` — pytest (53 passing)
- `make eval` — evaluation on held-out test subjects (61 recordings)
- `make demo` — end-to-end demo with transcript and reflection report
- `make run-backend` — uvicorn on :8000
- `make run-frontend` — Vite dev server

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

Each file still begins with its `# STUB` header line (a scaffold test checks
for it) but contains the real implementation:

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
