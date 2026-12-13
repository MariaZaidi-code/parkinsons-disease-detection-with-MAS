"""Global cancellation token. Checked inside every loop; POST /api/stop sets it."""
from __future__ import annotations

import threading


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str = ""

    def set(self, reason: str = "human_stop") -> None:
        self._reason = reason
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def reset(self) -> None:
        self._event.clear()
        self._reason = ""

    @property
    def reason(self) -> str:
        return self._reason


# One global token shared by the whole app.
cancel_token = CancelToken()
