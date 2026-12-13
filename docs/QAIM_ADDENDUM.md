# QAIM_ADDENDUM — copy-paste this into your OpenCode prompt

Paste everything in the block below as the first message of your OpenCode
session inside the `parkinsons-mas` repo. It is a self-contained addendum to
`docs/HANDOFF_FOR_QAIM.md` (read that file too).

---

```
You are working on the Qaim half of the parkinsons-mas project (FastAPI +
React multi-agent Parkinson's voice-screening system). Rameen's half is DONE.
Work only on my half. First read docs/HANDOFF_FOR_QAIM.md in full.

RULES
- Do NOT edit Rameen's files: core/contract.py, message_bus.py, shared_state.py,
  llm.py, cancel.py, config.py, rag.py, events.py, coordination.py, ml/*,
  agents/data_agent.py, reasoning/{io_prompt,zero_shot_cot,few_shot,
  few_shot_cot,self_consistency,ml_only,__init__}.py, api.py, eval/*,
  frontend/**, README.md, Makefile, .env.example.
- Replace ONLY the STUB files (each starts with
  "# STUB – owned by Qaim, replace with real implementation" — keep that
  header line when you rewrite them): diagnosis_agent.py, critic_agent.py,
  reporter_agent.py, core/memory.py, core/policy.py, core/guards.py,
  reasoning/{tot,react,tot_react,reflection}.py, plus my demo script.
- Never fabricate results. MOCK mode (default, no .env) must run end to end;
  real mode only when LLM_MODE=real + key is set.
- Keep python -m pytest backend/tests -q green (37+ passed). You may add
  tests, never weaken existing assertions.

WHAT TO BUILD
1. diagnosis_agent.process_case: fixed order data -> ml -> reasoning ->
   critic -> reporter using coordination.assign/complete; check
   cancel_token in every loop; return DiagnosisResult exactly per contract.
2. critic.review: find weaknesses/hallucinations -> CriticReview; when not
   approved the diagnosis agent revises (revisions++ and a "revision" trace
   entry).
3. Real reasoning in reasoning/tot.py, react.py, tot_react.py, reflection.py
   (registry keys tot, react, tot_react, react_reflection): each run(case,
   memory) -> RunResult with trace kinds and explicit stop_reason
   (final_answer | confidence_reached | max_steps | timeout | human_stop |
   approved | max_revisions | queue_empty).
4. Real core/memory.py: short-term window + episodic find_similar that
   actually influence later decisions; snapshot() keeps the contract shape;
   emit [MEMORY-USED] via log_event when used.
5. Real core/policy.py: threshold/mandatory_tools/preferred_method with
   update() emitting ADAPTATION events.
6. Real core/guards.py: guard_input/guard_output (prompt-injection +
   output sanity, labels only "PD"/"HEALTHY").
7. reporter_agent.write_report -> markdown path + REFLECTION events.

EVENT LAYER (mandatory — the Requirement Tracker reads ONLY logs/events.jsonl)
- from ..core.events import log_event
- log_event(tag, agent, "module::function", detail, case_id=..., is_stub=False)
- Tags: OBSERVE, REASON:<method>, LOOP:<name> <step>/<max>, ADAPTATION,
  MEMORY-USED, REFLECTION, HALLUCINATION, SELF-CONSISTENCY, RAG,
  STOP:<reason>, COORD (via coordination.assign/complete). COMM:* is already
  auto-emitted by the bus — do not duplicate.
- Set is_stub=false everywhere in real code.

DEFINITION OF DONE
- 10 stubs replaced, tests green, eval runs with your methods marked real
  (not "stub") in results/results.csv.
- Tracker items show done with is_stub=false for: Coordination, Observation,
  Reasoning, Loops (step + stop_reason), Adaptation, Memory, Reflection,
  Hallucination guard.
- Demo shows (a) an initially wrong/suboptimal decision improved after
  feedback and (b) short-term + episodic memory changing a later decision.
- Commit in logical commits on main (never force-push); push to the shared
  remote when asked.

Report back: files changed, test count, eval result, and any contract fields
you added to docs/CONTRACT_CHANGES.md.
```

---

End of addendum. After your OpenCode session finishes, your definition of
done is the checklist in section 5 of `docs/HANDOFF_FOR_QAIM.md`.
