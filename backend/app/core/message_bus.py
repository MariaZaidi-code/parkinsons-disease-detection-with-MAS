"""Message bus: direct request-response, broadcast, subscribe.

Every message is appended to logs/messages.jsonl and pushed to the SSE stream.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import defaultdict
from typing import Any, Callable

from .contract import Message, AGENT_NAMES

SSE_QUEUE_MAX = 1000
_tls = threading.local()


class MessageBus:
    def __init__(self, log_path: str = "logs/messages.jsonl") -> None:
        self.log_path = log_path
        self._lock = threading.Lock()
        self._handlers: dict[str, list[Callable[[Message], None]]] = defaultdict(list)
        self._sse_subscribers: list[Callable[[dict], None]] = []
        self._sse_lock = threading.Lock()
        self._pending: list[dict] = []
        self._msg_count = 0

    # -- low-level emit -------------------------------------------------
    def _emit(self, sender: str, receiver: str, type: str, payload: dict[str, Any],
              comm_tag: str | None = None) -> Message:
        msg = Message(
            id=str(uuid.uuid4()),
            sender=sender,
            receiver=receiver,
            type=type,
            payload=payload,
            timestamp=time.time(),
        )
        self._append_log(msg)
        self._push_sse(msg.model_dump())
        # Emit COMM:* event automatically for observable communication. The
        # guard stops the log_event -> broadcast -> log_event cycle at one
        # nested level: the COMM event itself is logged, but logging it does
        # not emit another COMM event.
        if comm_tag:
            if getattr(_tls, "in_comm_log", False):
                return msg
            _tls.in_comm_log = True
            try:
                from .events import log_event  # lazy: avoids circular import
                log_event(
                    tag=comm_tag,
                    agent=sender,
                    where="core/message_bus.py::_emit",
                    detail=f"{comm_tag} {sender} -> {receiver} ({type})",
                    case_id=payload.get("case_id") if isinstance(payload, dict) else None,
                    data=payload,
                    is_stub=False,
                )
            except Exception:
                pass
            finally:
                _tls.in_comm_log = False
        return msg

    def _append_log(self, msg: Message) -> None:
        import os

        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        line = msg.model_dump_json() + "\n"
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)

    def _push_sse(self, event: dict) -> None:
        with self._sse_lock:
            self._pending.append(event)
            if len(self._pending) > SSE_QUEUE_MAX:
                self._pending = self._pending[-SSE_QUEUE_MAX:]
            subscribers = list(self._sse_subscribers)
        for cb in subscribers:
            try:
                cb(event)
            except Exception:
                pass

    # -- public API ------------------------------------------------------
    def send(self, sender: str, receiver: str, type: str, payload: dict[str, Any] | None = None) -> Message:
        if sender not in AGENT_NAMES:
            raise ValueError(f"unknown sender {sender}")
        if receiver not in AGENT_NAMES:
            raise ValueError(f"unknown receiver {receiver}")
        return self._emit(sender, receiver, type, payload or {})

    def request(
        self,
        sender: str,
        receiver: str,
        type: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 30.0,
        handler: Callable[[Message], Any] | None = None,
    ) -> Message:
        """Request-response with an optional synchronous responder.

        The request is logged and announced with ``COMM:request-response``. If a
        ``handler`` callable is supplied, it is invoked with the request message
        and its return value is sent back as ``<type>.response`` from the
        receiver to the sender. The response message is returned. Without a
        handler the request message is returned (fire-and-forget behaviour used
        by the tracker/probe endpoints).
        """
        if sender not in AGENT_NAMES:
            raise ValueError(f"unknown sender {sender}")
        if receiver not in AGENT_NAMES:
            raise ValueError(f"unknown receiver {receiver}")
        msg = self._emit(sender, receiver, type, payload or {},
                         comm_tag="COMM:request-response")
        if handler is None:
            return msg
        reply = handler(msg)
        if not isinstance(reply, dict):
            reply = {"result": reply}
        return self._emit(
            receiver,
            sender,
            f"{type}.response",
            {"request_id": msg.id, **reply},
            comm_tag="COMM:request-response",
        )

    def broadcast(self, sender: str, type: str, payload: dict[str, Any] | None = None) -> Message:
        if sender not in AGENT_NAMES:
            raise ValueError(f"unknown sender {sender}")
        return self._emit(sender, "all", type, payload or {},
                          comm_tag="COMM:broadcast")

    def subscribe(self, agent_name: str, handler: Callable[[Message], None]) -> None:
        if agent_name not in AGENT_NAMES:
            raise ValueError(f"unknown agent {agent_name}")
        self._handlers[agent_name].append(handler)

    def dispatch(self, msg: Message) -> None:
        for handler in self._handlers.get(msg.receiver, []):
            try:
                handler(msg)
            except Exception:
                pass

    # -- SSE -------------------------------------------------------------
    def subscribe_sse(self, cb: Callable[[dict], None]) -> None:
        with self._sse_lock:
            self._sse_subscribers.append(cb)
            pending = list(self._pending)
        for event in pending:
            try:
                cb(event)
            except Exception:
                pass

    def unsubscribe_sse(self, cb: Callable[[dict], None]) -> None:
        with self._sse_lock:
            self._sse_subscribers = [c for c in self._sse_subscribers if c is not cb]

    def pending_sse(self) -> list[dict]:
        with self._sse_lock:
            return list(self._pending)


bus = MessageBus()
