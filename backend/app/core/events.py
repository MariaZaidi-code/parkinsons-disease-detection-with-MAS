"""Event layer: structured, tagged events emitted by every agent.

Each event is appended to logs/events.jsonl and pushed to the SSE stream as
type "event". Events carry an is_stub flag so the UI can badge stub-produced
activity, and a where field (module::function) so the Requirement Tracker can
point at the exact code location.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Any, Optional

from .config import settings
from .message_bus import bus

ALLOWED_TAGS = (
    "COMM:request-response",
    "COMM:shared-state",
    "COMM:broadcast",
    "COORD",
    "OBSERVE",
    "REASON:io",
    "REASON:zero_shot_cot",
    "REASON:few_shot",
    "REASON:few_shot_cot",
    "REASON:self_consistency",
    "REASON:ml_only",
    "REASON:tot",
    "REASON:react",
    "REASON:tot_react",
    "REASON:react_reflection",
    "LOOP:",
    "ADAPTATION",
    "MEMORY-USED",
    "REFLECTION",
    "HALLUCINATION",
    "SELF-CONSISTENCY",
    "RAG",
    "STOP:",
)


def _tag_ok(tag: str) -> bool:
    if tag in ALLOWED_TAGS:
        return True
    for prefix in ("LOOP:", "STOP:"):
        if tag.startswith(prefix):
            return True
    return False


class EventLogger:
    def __init__(self, log_path: str | None = None) -> None:
        self.log_path = log_path or os.path.join(
            settings.logs_dir, "events.jsonl"
        )
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)

    def log_event(
        self,
        tag: str,
        agent: str,
        where: str,
        detail: str,
        case_id: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
        is_stub: bool = False,
    ) -> str:
        if not _tag_ok(tag):
            raise ValueError(f"disallowed event tag: {tag}")
        event = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "tag": tag,
            "agent": agent,
            "where": where,
            "detail": detail,
            "case_id": case_id,
            "data": data or {},
            "is_stub": bool(is_stub),
        }
        line = json.dumps(event) + "\n"
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
        # Push to SSE stream as type "event" so the UI tracker lights up live.
        try:
            bus.broadcast(sender=agent, type="event", payload=event)
        except Exception:
            pass
        return event["id"]


event_logger = EventLogger()


def log_event(
    tag: str,
    agent: str,
    where: str,
    detail: str,
    case_id: Optional[str] = None,
    data: Optional[dict[str, Any]] = None,
    is_stub: bool = False,
) -> str:
    """Module-level helper used by every agent."""
    return event_logger.log_event(
        tag=tag, agent=agent, where=where, detail=detail,
        case_id=case_id, data=data, is_stub=is_stub,
    )
