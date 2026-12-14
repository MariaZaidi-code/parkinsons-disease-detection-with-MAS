# Requirements map — ABM Assignment 3

Source of truth: **"ABM Assignment 3 — Parkinson's MAS Plan, Dataset & Work
Split"** (8-page brief, Dec 11 2026; WhatsApp transfers folder). This file maps
every numbered requirement from the brief to the code that implements it, with
honest status notes. Update it whenever a requirement moves.

Companion files: `docs/CONTRACT_CHANGES.md` (contract/API deviations),
`docs/CODE_REVIEW.md` (findings + evidence), `docs/report_outline.md`
(report body), `docs/screenshots/` (UI evidence).

## Section 4 — the 13 required components

| # | Requirement (brief) | Where implemented | Status / evidence |
|---|---------------------|-------------------|-------------------|
| 1 | **Agent communication** — message bus (direct request-response) plus shared state; every message logged with sender/receiver/type/payload; message log printed in the demo | `core/message_bus.py` (`send` / `request(handler=…)` / `broadcast` / `subscribe`), `core/shared_state.py`, `core/coordination.py` (`assign`/`complete`); every message appended to `logs/messages.jsonl` and pushed over SSE (`GET /api/stream`) | Done — three mechanisms (request-response, broadcast, pub/sub) + shared state; tracker category "Communication" turns `done` from real `COMM:*` events; demo prints the log (`logs/demo_transcript.txt`) |
| 2 | **Observation** — Data Agent reads the record and updates state; Diagnosis Agent observes ML output and tool results | `agents/data_agent.py::observe` (emits `OBSERVE` + `RAG`), `agents/ml_agent.py` (`run_ml_model` → probability/abstain), diagnosis trace entries record ML/tool observations | Done — `OBSERVE` events in `logs/events.jsonl`; test `test_data_agent_logs_observe_and_rag` |
| 3 | **Adaptation** — after feedback the decision threshold drops and extra tools are requested; adapts within the session | `core/policy.py` (`threshold`, `mandatory_tools`, `preferred_method`), triggered from the Critic outcome in `agents/diagnosis_agent.py`; emits `ADAPTATION` with before/after state | Done — trigger is a Critic override (brief says "after a false negative"; same mechanism, broader trigger — disclosed in `report_outline.md` §4). Demo shows threshold 0.50 → 0.45 → 0.40 and mandatory tools added |
| 4 | **Reasoning loops** — ReAct stops on final answer, confidence ≥ 0.85 or 5 steps; Critic loop stops when approved or after 2 revisions | `reasoning/react.py` (stop rules incl. 30 s timeout + `CancelToken`), `agents/diagnosis_agent.py` `MAX_REVISIONS = 2`, stop reasons enumerated in `core/contract.py` | Done — every loop returns an enumerated stop reason (`final_answer`, `confidence_reached`, `max_steps`, `timeout`, `human_stop`, `approved`, `max_revisions`); `LOOP:*` + `STOP:*` events; tests `test_react_stops_at_max_steps`, `test_cancel_token_stops_react` |
| 5 | **Input-Output** — one prompt with the feature values, answer only | `reasoning/io_prompt.py` | Done — eval row `io` |
| 6 | **Chain of Thought** — stepwise comparison of each key feature to its range; log stores a short step summary | `reasoning/zero_shot_cot.py`, `reasoning/few_shot_cot.py` (trace `cot_step` entries) | Done — eval rows `zero_shot_cot`, `few_shot_cot`; test `test_react_trace_has_thought_action_observation` family |
| 7 | **Few-Shot** — 3 labelled training recordings in the prompt; accuracy compared with zero-shot on the same cases | `reasoning/few_shot.py` (3 exemplars from training subjects only); eval runs `few_shot` and `zero_shot_cot` on the same case list | Done — both rows in `backend/results/results.csv` for a direct comparison |
| 8 | **CoT + Self-Consistency** — 5 independent runs at temperature 0.7, majority vote | `reasoning/self_consistency.py` (`llm.chat(..., temperature=0.7, sample_index=i)` × 5, majority with confidence tie-break) | Done — tests `test_self_consistency_majority`, `test_self_consistency_tie_break_by_confidence`; failed samples cast no vote (no fake votes) |
| 9 | **Tree of Thought** — three branches (PD, Healthy, Uncertain), each scored on evidence; best branch selected with a stated reason | `reasoning/tot.py` (branch `tot_branch` trace entries with selection reason) | Done — test `test_tot_trace_has_one_branch_per_hypothesis` |
| 10 | **ReAct** — Thought/Action/Observation with tools `get_features`, `run_ml_model`, `get_feature_importance`, `find_similar_cases`; stops by row 4 | `reasoning/react.py`, tools in `ml/ml_agent.py` + `core/rag.py::retrieve_context` | Done — test `test_react_trace_has_thought_action_observation`; policy can mandate tools (row 3) |
| 11 | **Memory** — short-term: last N messages/cases of the session; episodic: JSON file of past errors and fixes, read before similar cases | `core/memory.py` (sensory → short-term sliding window → episodic store + range-normalised `find_similar`), persisted under `memory/` | Done — `MEMORY-USED` events, `DiagnosisResult.memory_used`, `GET /api/memory`; tests `test_short_term_memory_is_marked_used`, `test_episodic_similarity_search_orders_by_distance` |
| 12 | **Reflection** — Critic scores the output, names the weakness, Diagnosis Agent revises; revised result is logged | `agents/critic_agent.py::review` (issues/feedback/hallucinations), `agents/diagnosis_agent.py` revision loop, `reasoning/reflection.py` (`react_reflection` method) | Done — `REFLECTION` events, `revision` trace entries, revisions counter in the contract; demo Case B shows a Critic override with feedback |
| 13 | **Comparative evaluation** — see Section 6 below | `app/eval/run_eval.py` → `backend/results/` | Done — all brief metrics present, plus extras |

## Section 5 — demo scenario

| Brief step | Where shown |
|------------|-------------|
| Case A: wrong first decision improved after feedback, threshold lowered, error+fix saved to episodic memory | `python -m app.demo` (mock, session `demo_20261214_125429`, transcript `logs/demo_transcript.txt`): the top candidate `s17::s17_r0` had no failure, so the demo's work-plan fallback picks the lowest-confidence borderline case `s194::s194_r0` (ground-truth HEALTHY). io first answers **PD 0.65 (wrong)** → the Critic rejects it with range + ML feedback → revision 1 flips to **HEALTHY 0.90** → threshold 0.70 → 0.65 with mandatory tools (adaptation) → episodic entry `epi_24589febc5` (wrong=PD, fix=HEALTHY). The brief's Healthy→PD direction is mirrored (PD→HEALTHY here); the mechanism — wrong answer, Critic feedback, revision, adaptation, episodic write — is shown live with nothing fabricated. |
| Case B: similar later case; short-term memory supplies the recent outcome, episodic supplies the stored fix; correct on first attempt | Same run — `s58::s58_r1` (ground-truth PD, chosen by feature similarity 0.733, never by outcome): io baseline PD 0.55 (correct label on first attempt); the adapted ReAct+reflection answers PD 0.90 citing both `short_term:st_42c9b7ba4c` and `episodic:epi_24589febc5` |
| Print message log, memory contents before/after, decision change | `logs/messages.jsonl` + `logs/events.jsonl`, `GET /api/memory`, transcript |

## Section 6 — evaluation plan

| Brief item | Build | Status |
|------------|-------|--------|
| ≥ 8 recordings from held-out subjects, incl. 2 borderline; same cases for every method | 20 recordings from 12 held-out **test** subjects (threshold tuned on train subjects only), one fixed case list shared by all methods | Done — exceeds the minimum |
| 7 methods (IO, CoT, Few-Shot CoT, CoT+Self-Consistency, ToT, ReAct, ReAct+Reflection) | 10 methods: the 7 required + `few_shot`, `ml_only` (ML baseline, explicitly requested), plus `self_consistency` separated from CoT | Done — superset |
| 3 repeats per method | `--repeats 3` (default) | Done |
| Correctness (accuracy + PD recall) | `accuracy`, `pd_recall` (+ `balanced_accuracy`, `f1`) | Done |
| Consistency (share of repeats with the same label) | `consistency` column | Done |
| Execution time, reasoning steps, LLM calls/tokens | `execution_time_s`, `reasoning_steps`, `llm_calls`, `tokens` | Done |
| Zero-shot vs few-shot comparison | `zero_shot_cot` vs `few_shot` rows on the same cases | Done |
| ML Agent alone as non-LLM baseline | `ml_only` row (0 LLM calls) | Done |
| Report interprets the table | `backend/results/interpretation.md` **generated** from the run (never hand-written); `report_outline.md` §6 copies it | Done |
| (Brief also implies hallucination measurement is useful) | `hallucination_rate` measured by running the Critic's citation checks over each final answer; `fallback_rate` shows which methods answered deterministically | Done — extra beyond brief |

Run: `cd backend && python -m app.eval.run_eval --mode mock --n-cases 20 --repeats 3`.

## Section 10 — deliverables checklist

| Deliverable | Where | Status |
|-------------|-------|--------|
| Executable source with all agent components | this repository (`backend/app/`, `frontend/`) | Done — 63 tests green |
| Architecture diagram (agents, communication, reasoning, memory, feedback loops) | Mermaid diagram in `docs/architecture.md` + sequence diagram in `docs/coordination.md` | Done — **as Mermaid/markdown, not a `.drawio` file** (brief names draw.io as the tool, not a required format) |
| Short technical report with design, techniques and findings | `report/ABM_Assignment3_Project_Report.docx` (generated 2026-12-14 from `results.csv` + `models/meta.json`, with the architecture diagram) + `report/ABM_Assignment3_Reflection_Report.docx`; `docs/report_outline.md` is the markdown source | Done — the older `ABM assignment3_report.docx` (12 Dec, synthetic-data era) is superseded |
| Screenshots or logs: communication, observation, adaptation, memory, reflection | `docs/screenshots/` (9 UI screenshots), `logs/messages.jsonl`, `logs/events.jsonl`, `logs/demo_transcript.txt` | Done |
| Comparison table with interpretation | `backend/results/results.csv` + generated `interpretation.md` + `eval_meta.json` | Done |
| Live demo and explanation of each component | `python -m app.demo` / `make demo`, `docs/demo_script.md` | Done |

## Dataset note (brief Section 1 vs build)

The brief fixes **UCI 174** (Oxford, 195 recordings / "31 people"; the CSV
itself yields 32 subject names — facts are computed from the file). The build
ships **UCI 470 as primary** (756 recordings / 252 subjects, Sakar et al. 2018,
vendored) with **UCI 174 as the offline fallback**, selectable via `DATASET=470|174`
(`backend/app/ml/features.py`, presets in `.env.example`). Both pitfalls the
brief calls out are handled and disclosed: **leakage** (subject-grouped splits
only — `test_no_subject_overlap_in_split`, `test_planted_overlap_is_rejected`;
headline numbers are grouped CV / subject holdout, never the leaky split) and
**imbalance** (stratified group-aware splits; recall and F1 reported, not
accuracy alone). This dataset choice predates this audit pass and is documented
in `README.md` and `docs/CONTRACT_CHANGES.md`.
