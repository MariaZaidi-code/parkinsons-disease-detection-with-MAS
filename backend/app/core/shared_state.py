"""Shared state: dictionary with a lock."""
from __future__ import annotations

import threading
from typing import Any


class SharedState:
    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._lock = threading.RLock()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
        try:
            from .events import log_event  # lazy: avoids circular import
            log_event(
                tag="COMM:shared-state",
                agent="system",
                where="core/shared_state.py::set",
                detail=f"state.set {key!r}",
                data={"key": key},
                is_stub=False,
            )
        except Exception:
            pass

    def update(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._data.update(values)
        try:
            from .events import log_event  # lazy: avoids circular import
            log_event(
                tag="COMM:shared-state",
                agent="system",
                where="core/shared_state.py::update",
                detail=f"state.update {len(values)} keys",
                data={"keys": list(values.keys())},
                is_stub=False,
            )
        except Exception:
            pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            import copy

            return copy.deepcopy(self._data)


state = SharedState()
