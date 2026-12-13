# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Three-layer memory: sensory, short-term and episodic.

* Sensory keeps the raw observations of the current case and is cleared at the
  start of every case.
* Short-term is a configurable sliding window of recent messages and case
  outcomes (``MEMORY_WINDOW_N`` environment variable, default 20).
* Episodic is persisted to ``memory/episodic.json`` and stores past errors:
  case signature, wrong answer, Critic feedback, the fix and a timestamp.
  ``find_similar`` ranks entries by similarity over the LLM-view features.

Every use of an entry in a decision is recorded in ``used_entries`` and emitted
as a ``[MEMORY-USED]`` event via ``mark_used``.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Any, Iterable

from .config import settings
from .contract import Case

DEFAULT_WINDOW_N = 20
EPISODIC_FILENAME = "episodic.json"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _memory_dir() -> str:
    return os.environ.get("MEMORY_DIR", settings.memory_dir)


def _episodic_path() -> str:
    return os.path.join(_memory_dir(), EPISODIC_FILENAME)


def _window_size() -> int:
    try:
        return max(1, int(os.environ.get("MEMORY_WINDOW_N", DEFAULT_WINDOW_N)))
    except (TypeError, ValueError):
        return DEFAULT_WINDOW_N


class SensoryMemory:
    """Raw observations of the current case; cleared per case."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def add(self, observation: dict[str, Any]) -> dict[str, Any]:
        entry = dict(observation or {})
        entry.setdefault("id", _new_id("sens"))
        entry.setdefault("timestamp", time.time())
        entry.setdefault("layer", "sensory")
        with self._lock:
            self._entries.append(entry)
        return entry

    def clear(self) -> None:
        with self._lock:
            self._entries = []

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(e) for e in self._entries]


class ShortTermMemory:
    """Sliding window of recent messages and case outcomes."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        item = dict(entry or {})
        item.setdefault("id", _new_id("st"))
        item.setdefault("timestamp", time.time())
        item.setdefault("layer", "short_term")
        with self._lock:
            self._entries.append(item)
            limit = _window_size()
            if len(self._entries) > limit:
                self._entries = self._entries[-limit:]
        return item

    def window(self, n: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            entries = [dict(e) for e in self._entries]
        if n is None:
            return entries
        return entries[-max(0, n):]

    def clear(self) -> None:
        with self._lock:
            self._entries = []


class EpisodicMemory:
    """Persisted history of errors and fixes with similarity search."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or _episodic_path()
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._load()

    # -- persistence ----------------------------------------------------
    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = data.get("entries", [])
            if isinstance(data, list):
                self._entries = [e for e in data if isinstance(e, dict)]
        except FileNotFoundError:
            self._entries = []
        except Exception:
            self._entries = []

    def _persist(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            payload = {"entries": self._entries}
            tmp = f"{self.path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
            os.replace(tmp, self.path)
        except Exception:
            pass

    # -- contract -------------------------------------------------------
    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        item = dict(entry or {})
        item.setdefault("id", _new_id("epi"))
        item.setdefault("timestamp", time.time())
        item.setdefault("layer", "episodic")
        features = item.get("features") or item.get("llm_features") or {}
        item["features"] = {str(k): float(v) for k, v in dict(features).items() if _is_number(v)}
        with self._lock:
            self._entries.append(item)
            self._persist()
        return dict(item)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(e) for e in self._entries]

    def clear(self) -> None:
        with self._lock:
            self._entries = []
            self._persist()

    def find_similar(self, case: Case, k: int = 3) -> list[dict[str, Any]]:
        """Rank stored episodes by feature-vector similarity to ``case``.

        Distance is a range-normalised Euclidean distance over the features the
        episode and the case share. Entries with no comparable features are
        returned last rather than dropped, so a stored fix for the same subject
        is never hidden by a missing feature.
        """
        target = dict(case.llm_features or {})
        ranges = case.ranges or {}
        scored: list[tuple[float, dict[str, Any]]] = []
        with self._lock:
            episodes = [dict(e) for e in self._entries]
        for episode in episodes:
            features = episode.get("features") or {}
            distance = _feature_distance(target, features, ranges)
            item = dict(episode)
            item["distance"] = round(float(distance), 6)
            item["similarity"] = round(1.0 / (1.0 + float(distance)), 6)
            scored.append((float(distance), item))
        scored.sort(key=lambda pair: pair[0])
        return [item for _, item in scored[: max(0, int(k))]]


class Memory:
    """Facade used by agents, the API and the report."""

    def __init__(self, episodic_path: str | None = None) -> None:
        self.sensory = SensoryMemory()
        self.short_term = ShortTermMemory()
        self.episodic = EpisodicMemory(episodic_path)
        self.used_entries: list[str] = []
        self._used_details: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    # -- lifecycle ------------------------------------------------------
    def begin_case(self) -> None:
        """Clear per-case memory and the used-entry ledger."""
        self.sensory.clear()
        with self._lock:
            self.used_entries = []
            self._used_details = []

    def mark_used(
        self,
        entry: dict[str, Any] | str,
        reason: str,
        agent: str = "diagnosis",
        where: str = "core/memory.py::mark_used",
        case_id: str | None = None,
    ) -> str:
        """Record and log that ``entry`` influenced a decision.

        Returns the ``[MEMORY-USED]`` event id so callers/reports can cite it.
        """
        if isinstance(entry, dict):
            entry_id = str(entry.get("id") or entry.get("case_id") or "unknown")
            layer = str(entry.get("layer", "episodic"))
            summary = _entry_summary(entry)
        else:
            entry_id = str(entry)
            layer = "episodic"
            summary = entry_id
        label = f"{layer}:{entry_id}"
        with self._lock:
            already_used = label in self.used_entries
            if not already_used:
                self.used_entries.append(label)
                self._used_details.append({"entry": label, "reason": reason, "summary": summary})
        if already_used:
            return label
        event_id = None
        try:
            from .events import log_event

            event_id = log_event(
                tag="MEMORY-USED",
                agent=agent,
                where=where,
                detail=f"[MEMORY-USED] {label} influenced the decision: {reason}",
                case_id=case_id,
                data={"entry": label, "reason": reason, "summary": summary, "layer": layer},
                is_stub=False,
            )
        except Exception:
            event_id = None
        return event_id or label

    # -- snapshot -------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            used = list(self.used_entries)
            used_details = [dict(d) for d in self._used_details]
        return {
            "sensory": self.sensory.entries(),
            "short_term": self.short_term.window(),
            "episodic": self.episodic.entries(),
            "used_entries": used,
            "used_details": used_details,
        }


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _entry_summary(entry: dict[str, Any]) -> str:
    keys = ("case_id", "wrong_answer", "feedback", "fix", "label", "confidence")
    parts = [f"{k}={entry[k]}" for k in keys if entry.get(k) not in (None, "", [])]
    return "; ".join(parts)[:400] or str(entry.get("id", "entry"))


def _feature_distance(
    target: dict[str, float],
    candidate: dict[str, float],
    ranges: dict[str, dict[str, list[float]]],
) -> float:
    shared = [f for f in target if f in candidate]
    if not shared:
        return float("inf")
    total = 0.0
    for feature in shared:
        scale = 1.0
        bounds = ranges.get(feature, {})
        healthy = bounds.get("healthy")
        pd_range = bounds.get("pd")
        if healthy and pd_range:
            width = max(abs(healthy[1] - healthy[0]), abs(pd_range[1] - pd_range[0]), 1e-9)
            scale = width if width > 0 else 1.0
        diff = (float(target[feature]) - float(candidate[feature])) / scale
        total += diff * diff
    return float(total ** 0.5)


memory = Memory()
