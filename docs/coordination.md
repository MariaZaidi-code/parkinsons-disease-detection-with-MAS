# Coordination Protocol

The Diagnosis Agent is the coordinator. It drives each case through a fixed
task order and every step is logged as a COORD event so the flow is visible in
`logs/events.jsonl`, the SSE stream, and the Requirement Tracker.

## Fixed task order (coordinator: Diagnosis Agent)

1. **data** — observe / collect sensory observation
2. **ml** — run ML model (probability, label, abstain)
3. **diagnosis** — run the selected reasoning method
4. **critic** — review result (approved / issues / hallucinations)
5. **reporter** — write reflection report

Each `task_assign` is followed by a `task_done` reply from the assigned agent. A
stop signal from `CancelToken` aborts the sequence and logs `STOP:<reason>`.

## Mermaid sequence diagram

```mermaid
sequenceDiagram
    participant DX as Diagnosis Agent (coordinator)
    participant DA as Data Agent
    participant MA as ML Agent
    participant CR as Critic Agent
    participant RP as Reporter Agent
    participant CT as CancelToken

    DX->>+DA: task_assign observe
    DA->>-DX: task_done observe
    DX->>+MA: task_assign run_ml
    MA->>-DX: task_done run_ml
    DX->>+DX: task_assign reasoning (method)
    DX-->>DX: task_done reasoning
    DX->>+CR: task_assign review
    CR->>-DX: task_done review
    DX->>+RP: task_assign report
    RP->>-DX: task_done report
    CT-->>DX: stop signal (human_stop / timeout)
    DX->>DX: log STOP:<reason>
```

## Events emitted

- `COORD` via `core/coordination.py::assign` / `::complete` (agent: `diagnosis`)
- `STOP:<reason>` via `core/cancel.py` when `CancelToken.set()` is called
- All tasks are also mirrored into shared state under `coord:<case_id>`

## Integration

Rameen's half provides `core/coordination.py` with helpers:
- `assign(task, to, case_id)` — emit COORD task_assign
- `complete(task, by, case_id)` — emit COORD task_done

Qaim's Diagnosis Agent stub must call these so the tracker's "Coordination"
item turns done with real (non-stub) events once replaced.
