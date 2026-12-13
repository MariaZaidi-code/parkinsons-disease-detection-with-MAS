# HANDOFF_FOR_QAIM

You are taking over the Qaim half of **parkinsons-mas**. Rameen's half (data,
ML, infrastructure, API, frontend, evaluation) is complete and tested. This
document tells you exactly what to replace, what not to touch, and how to wire
your modules into the shared event/tracking layer.

---

## 1. Clone, install, run (under 10 commands)

```bash
git clone <repo-url> parkinsons-mas && cd parkinsons-mas
cp .env.example .env                 # leave LLM_MODE=mock — no API key needed
pip install -r backend/requirements.txt
python -m backend.app.ml.train       # creates models/rf_best.pkl (once)
python -m pytest backend/tests -q    # must stay green: 37 passed
python -m backend.app.eval.run_eval  # mock eval; stubs marked "stub" in results.csv
python -m uvicorn backend.app.api:app --reload --port 8000   # backend
cd frontend && npm install && npm run dev                    # frontend :5173
```

Real key later: set `LLM_MODE=real` plus `LLM_BASE_URL`, `LLM_API_KEY`,
`LLM_MODEL` in `.env`. Everything else is unchanged.

---

## 2. Files you replace / files you must not edit

### Replace (these are your STUB files — each starts with
`# STUB – owned by Qaim, replace with real implementation.`)

| File | Contract entry point |
|------|----------------------|
| `backend/app/agents/diagnosis_agent.py` | `process_case(case_id, method, use_critic) -> DiagnosisResult` |
| `backend/app/agents/critic_agent.py` | `critic.review(case, result) -> CriticReview` |
| `backend/app/agents/reporter_agent.py` | `reporter.write_report(session_id, ...) -> path` |
| `backend/app/core/memory.py` | `memory.sensory/short_term/episodic`, `snapshot()` |
| `backend/app/core/policy.py` | `policy.get() -> PolicyState`, `policy.update(change, reason)` |
| `backend/app/core/guards.py` | `guard_input`, `guard_output` |
| `backend/app/reasoning/tot.py` | `run(case, memory) -> RunResult` |
| `backend/app/reasoning/react.py` | `run(case, memory) -> RunResult` |
| `backend/app/reasoning/tot_react.py` | `run(case, memory) -> RunResult` |
| `backend/app/reasoning/reflection.py` | `run(case, memory) -> RunResult` (registry key `react_reflection`) |
| demo script (yours) | end-to-end demonstration |

### Do NOT edit (Rameen's files)

- `backend/app/core/contract.py` (shared contract — add optional fields only,
  and record them in `docs/CONTRACT_CHANGES.md`)
- `backend/app/core/{message_bus,shared_state,llm,cancel,config,rag,events,coordination}.py`
- `backend/app/core/guards.py` — wait, guards.py IS yours (stub above). This
  line means: Rameen owns the *other* core modules.
- `backend/app/ml/*` (features, train, ensemble, ml_agent)
- `backend/app/agents/data_agent.py`
- `backend/app/reasoning/{io_prompt,zero_shot_cot,few_shot,few_shot_cot,self_consistency,ml_only}.py`
- `backend/app/reasoning/__init__.py` (REGISTRY — keys are fixed; all exist)
- `backend/app/api.py`, `backend/app/eval/*`
- `frontend/**`, `README.md`, `Makefile`, `.env.example`

If you need a change in any Rameen file: add a NEW optional field/function in
the contract instead, and note it in `docs/CONTRACT_CHANGES.md`.

---

## 3. Shared interface contract (do not rename or reshape)

Labels are the strings `"PD"` and `"HEALTHY"`. Full pydantic models live in
`backend/app/core/contract.py`; the shapes you must honour:

```
Message:      {id, sender, receiver, type, payload, timestamp}
Agents:       data | ml | diagnosis | critic | reporter | ui
Case:         {case_id, subject_id, recording_id, llm_features:{name:value},
               ranges:{name:{healthy:[lo,hi], pd:[lo,hi]}}}   # NO true label
RunResult:    {label, confidence 0..1, steps, calls, tokens,
               cited_values:{feature:value}, trace:[{kind,text,data}]}
trace kinds:  cot_step | tot_branch | react_thought | react_action |
              react_observation | vote | critic | revision
CriticReview: {approved, issues:[str], feedback, hallucinations:[str]}
DiagnosisResult: {result:RunResult, revisions:int, stop_reason, memory_used:[str]}
PolicyState:  {threshold, mandatory_tools:[str], preferred_method}
Stop reasons: final_answer | confidence_reached | max_steps | timeout |
              human_stop | approved | max_revisions | queue_empty
Log tags:     [REFLECTION] [ADAPTATION] [SELF-CONSISTENCY] [MEMORY-USED]
              [HALLUCINATION] [STOP:<reason>]
```

ML tools (`backend/app/ml/ml_agent.py`): `get_features`, `run_ml_model`
(→ `{probability,label,abstain}`), `get_feature_importance`,
`find_similar_cases` (training subjects only), `set_threshold`, `get_threshold`.

RAG: `retrieve_context(query, k=3) -> [{source_id, text}]`.

### Optional additions from Step 2 (backwards compatible)

- `core/events.py::log_event(tag, agent, where, detail, case_id=None,
  data=None, is_stub=False) -> event_id` — writes `logs/events.jsonl` and
  pushes `{type:"event"}` to SSE.
- `core/coordination.py::assign(task, to, case_id)` / `complete(task, by,
  case_id)` — emit COORD events; `COORD_ORDER = [data, ml, diagnosis, critic,
  reporter]`.
- Bus auto-emits: `bus.request → COMM:request-response`,
  `bus.broadcast → COMM:broadcast`, `state.set/update → COMM:shared-state`.
- `GET /api/tracker` — Requirement Tracker (status derived ONLY from
  `logs/events.jsonl`).
- Allowed event tags: `COMM:request-response`, `COMM:shared-state`,
  `COMM:broadcast`, `COORD`, `OBSERVE`, `REASON:<method>`, `LOOP:<name>
  <step>/<max>`, `ADAPTATION`, `MEMORY-USED`, `REFLECTION`, `HALLUCINATION`,
  `SELF-CONSISTENCY`, `RAG`, `STOP:<reason>`.

---

## 4. How to use log_event(...) in your modules

Call it everywhere so the Requirement Tracker lights up from REAL events. Use
`is_stub=false` in real code (only stubs set it true).

```python
from ..core.events import log_event

log_event("OBSERVE", "data", "agents/data_agent.py::observe",
          "collected voice features", case_id=case_id, is_stub=False)
```

Per-module tags:

| Your module | Tags to emit |
|-------------|--------------|
| Critic (`critic_agent.py::review`) | `REFLECTION`, `HALLUCINATION` (when hallucinations found) |
| ReAct reasoning | `REASON:react`, `LOOP:react n/5`, `STOP:<reason>` on termination |
| ToT | `REASON:tot`, `LOOP:tot n/<max>`, `STOP:<reason>` |
| ToT+ReAct | `REASON:tot_react`, `LOOP:...`, `STOP:<reason>` |
| Reflection | `REFLECTION`, `REASON:react_reflection` |
| Policy (`policy.py::update`) | `ADAPTATION` |
| Memory (`memory.py`) | `MEMORY-USED` (when an entry influences a decision) |
| Diagnosis Agent | use `coordination.assign/complete` for `COORD`; final `STOP:<reason>` |
| Any RAG use | `RAG` |

The `where` field must be `module::function`, e.g.
`agents/critic_agent.py::review`.

---

## 5. Definition of done (your half)

- All 10 stub files replaced with real implementations; each still returns the
  exact contract shapes above (tests in `backend/tests/test_app.py` enforce this).
- `python -m pytest backend/tests -q` stays **green (37+ passed)** — you may ADD
  tests, never weaken existing assertions.
- `process_case` drives the fixed order with `assign`/`complete`
  (data → ml → reasoning → critic → reporter) and checks `cancel_token` in
  every loop.
- Every loop has an explicit stopping condition returning one of the stop
  reasons; human stop logs `[STOP:human_stop]`.
- `critic.review` detects weaknesses and the Diagnosis Agent revises at least
  once when not approved (revisions counter increments; trace gets a
  `revision` entry).
- Memory: short-term window + episodic `find_similar` actually influence a
  later decision; `memory_used` in the result and `[MEMORY-USED]` events.
- **Tracker items that must show `done` with `is_stub=false` in a real run:**
  Coordination, Observation, Reasoning, Loops (with stop_reason),
  Adaptation, Memory, Reflection, Hallucination guard.
  (Communication/RAG are Rameen's and already turn done from real events.)
- With `LLM_MODE=real` + a key: your reasoning methods produce valid JSON
  results; with `LLM_MODE=mock`: still runs end to end.
- Demo script shows: one initially wrong/suboptimal decision improved after
  feedback, and short-term + episodic memory changing a subsequent decision.

---

## 6. Files you must NOT touch — quick list

`backend/app/core/contract.py`, `message_bus.py`, `shared_state.py`,
`llm.py`, `cancel.py`, `config.py`, `rag.py`, `events.py`,
`coordination.py`, `backend/app/ml/*`, `backend/app/agents/data_agent.py`,
`backend/app/reasoning/{io_prompt,zero_shot_cot,few_shot,few_shot_cot,
self_consistency,ml_only,__init__}.py`, `backend/app/api.py`,
`backend/app/eval/*`, `frontend/**`, `README.md`, `Makefile`, `.env.example`.
