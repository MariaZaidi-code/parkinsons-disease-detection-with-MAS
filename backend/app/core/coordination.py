"""Coordination protocol (visible in code and logs).

The Diagnosis Agent is the coordinator. It sends task_assign messages in a
fixed order (data -> ml -> reasoning -> critic -> reporter). Each agent replies
task_done. A stop signal comes from CancelToken. Helpers assign() and complete()
emit COORD events so the flow is observable in logs/events.jsonl and the SSE
stream, and surfaced by the Requirement Tracker.
"""
from __future__ import annotations

from typing import Optional

from .cancel import cancel_token
from .contract import (
    AGENT_CRITIC,
    AGENT_DATA,
    AGENT_DIAGNOSIS,
    AGENT_ML,
    AGENT_REPORTER,
)
from .events import log_event
from .message_bus import bus
from .shared_state import state

# Fixed coordination order owned by the Diagnosis Agent coordinator.
COORD_ORDER = [AGENT_DATA, AGENT_ML, AGENT_DIAGNOSIS, AGENT_CRITIC, AGENT_REPORTER]


class CoordinationProtocol:
    def __init__(self) -> None:
        self.active_tasks: dict[str, dict] = {}
        self._lock = __import__("threading").Lock()

    def assign(self, task: str, to: str, case_id: str) -> str:
        """Assign a task to an agent; emit COORD event; return event_id."""
        if cancel_token.is_set():
            raise RuntimeError("coordination stopped by CancelToken")
        with self._lock:
            self.active_tasks[case_id] = {
                "task": task,
                "to": to,
                "status": "assigned",
            }
        state.set(f"coord:{case_id}", self.active_tasks[case_id])
        return log_event(
            tag="COORD",
            agent=AGENT_DIAGNOSIS,
            where="core/coordination.py::assign",
            detail=f"task_assign {task} -> {to}",
            case_id=case_id,
            data={"task": task, "to": to, "order": COORD_ORDER},
            is_stub=False,
        )

    def complete(self, task: str, by: str, case_id: str) -> str:
        """Mark a task done by an agent; emit COORD event; return event_id."""
        with self._lock:
            cur = self.active_tasks.get(case_id, {})
            cur.update({"task": task, "by": by, "status": "done"})
            self.active_tasks[case_id] = cur
        state.set(f"coord:{case_id}", cur)
        return log_event(
            tag="COORD",
            agent=by,
            where="core/coordination.py::complete",
            detail=f"task_done {task} by {by}",
            case_id=case_id,
            data={"task": task, "by": by},
            is_stub=False,
        )

    def stopped(self) -> bool:
        return cancel_token.is_set()

    def snapshot(self, case_id: str) -> dict:
        with self._lock:
            return dict(self.active_tasks.get(case_id, {}))


coordination = CoordinationProtocol()


def assign(task: str, to: str, case_id: str) -> str:
    return coordination.assign(task, to, case_id)


def complete(task: str, by: str, case_id: str) -> str:
    return coordination.complete(task, by, case_id)
