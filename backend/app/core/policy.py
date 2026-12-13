# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Adaptation policy: threshold, mandatory tools and preferred method.

The policy is persisted to ``memory/policy.json`` so adaptation survives a
restart. ``update`` logs the before/after values with the ``[ADAPTATION]`` tag
and calls ``ml_agent.set_threshold`` whenever the decision threshold changes.

Adaptation is kept separate from reflection and self-consistency: this module
only emits ``ADAPTATION`` events and never borrows their tags.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from .config import settings
from .contract import PolicyState
from ..ml.ml_agent import ml_agent

POLICY_FILENAME = "policy.json"
HISTORY_LIMIT = 100


def _policy_path() -> str:
    return os.path.join(os.environ.get("MEMORY_DIR", settings.memory_dir), POLICY_FILENAME)


class Policy:
    def __init__(self, path: str | None = None) -> None:
        self.path = path or _policy_path()
        self._lock = threading.RLock()
        self._state = PolicyState()
        self._history: list[dict[str, Any]] = []
        self._load()
        # No persisted policy (or an untouched default): prefer the threshold
        # tuned on the training split.
        if not os.path.exists(self.path):
            self._prefer_tuned_threshold()
            self._apply_threshold()

    # -- persistence ----------------------------------------------------
    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except Exception:
            return
        if isinstance(data, dict):
            stored = data.get("state") if isinstance(data.get("state"), dict) else data
            try:
                self._state = PolicyState.model_validate(stored)
            except Exception:
                self._state = PolicyState()
            history = data.get("history")
            if isinstance(history, list):
                self._history = [h for h in history if isinstance(h, dict)][-HISTORY_LIMIT:]
        self._prefer_tuned_threshold()
        self._apply_threshold()

    def _prefer_tuned_threshold(self) -> None:
        """When the policy has no explicit threshold adaptation, start from the
        threshold tuned on the training split (models/meta.json) instead of the
        hardcoded 0.5 default."""
        try:
            default = PolicyState().threshold
            if self._state.threshold != default:
                return
            if any("threshold" in (h.get("change") or {}) for h in self._history):
                return
            ml_agent._ensure_loaded()  # noqa: SLF001
            tuned = ml_agent.tuned_threshold  # noqa: SLF001
            if tuned is not None and tuned != default:
                self._state.threshold = float(tuned)
        except Exception:
            pass

    def _persist(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            payload = {"state": self._state.model_dump(), "history": self._history[-HISTORY_LIMIT:]}
            tmp = f"{self.path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def _apply_threshold(self) -> None:
        try:
            ml_agent.set_threshold(self._state.threshold)
        except Exception:
            pass

    # -- contract -------------------------------------------------------
    def get(self) -> PolicyState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def update(self, change: dict[str, Any], reason: str) -> PolicyState:
        """Apply a policy change, log ``[ADAPTATION]`` before/after, persist."""
        change = dict(change or {})
        with self._lock:
            before = self._state.model_copy(deep=True)
            if "threshold" in change:
                try:
                    threshold = float(change["threshold"])
                    self._state.threshold = max(0.0, min(1.0, threshold))
                except (TypeError, ValueError):
                    pass
            if "mandatory_tools" in change:
                tools = change["mandatory_tools"]
                if isinstance(tools, (list, tuple, set)):
                    self._state.mandatory_tools = [str(t) for t in tools]
            if "preferred_method" in change:
                method = change["preferred_method"]
                if isinstance(method, str) and method:
                    self._state.preferred_method = method
            after = self._state.model_copy(deep=True)
            changed = before.model_dump() != after.model_dump()
            record = {
                "timestamp": time.time(),
                "change": change,
                "reason": reason,
                "before": before.model_dump(),
                "after": after.model_dump(),
            }
            if changed:
                self._history.append(record)
                self._history = self._history[-HISTORY_LIMIT:]
                self._persist()
            if "threshold" in change and before.threshold != after.threshold:
                self._apply_threshold()
        if changed:
            self._log_adaptation(before, after, reason, change)
        return after

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(h) for h in self._history]

    def reset(self) -> PolicyState:
        with self._lock:
            self._state = PolicyState()
            self._history = []
            self._prefer_tuned_threshold()
            self._persist()
            self._apply_threshold()
            return self._state.model_copy(deep=True)

    # -- logging --------------------------------------------------------
    @staticmethod
    def _log_adaptation(
        before: PolicyState,
        after: PolicyState,
        reason: str,
        change: dict[str, Any],
    ) -> None:
        try:
            from .events import log_event

            before_d = before.model_dump()
            after_d = after.model_dump()
            log_event(
                tag="ADAPTATION",
                agent="diagnosis",
                where="core/policy.py::update",
                detail=(
                    "[ADAPTATION] policy changed: "
                    f"threshold {before_d['threshold']:.2f} -> {after_d['threshold']:.2f}, "
                    f"mandatory_tools {before_d['mandatory_tools']} -> {after_d['mandatory_tools']}, "
                    f"preferred_method {before_d['preferred_method']} -> {after_d['preferred_method']}; "
                    f"reason: {reason}"
                ),
                data={
                    "before": before_d,
                    "after": after_d,
                    "change": change,
                    "reason": reason,
                },
                is_stub=False,
            )
        except Exception:
            pass


policy = Policy()
