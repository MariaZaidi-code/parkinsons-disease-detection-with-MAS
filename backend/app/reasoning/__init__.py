"""Reasoning registry. Keys: io, zero_shot_cot, few_shot, few_shot_cot, self_consistency, ml_only (Rameen);
tot, react, tot_react, react_reflection (Qaim). All ten are implemented."""
from __future__ import annotations

from typing import Any, Callable

from ..core.contract import REASONING_ALL, REASONING_RAMEEN, REASONING_QAIM
from .io_prompt import run as io
from .zero_shot_cot import run as zero_shot_cot
from .few_shot import run as few_shot
from .few_shot_cot import run as few_shot_cot
from .self_consistency import run as self_consistency
from .ml_only import run as ml_only
from .tot import run as tot
from .react import run as react
from .tot_react import run as tot_react
from .reflection import run as react_reflection

REGISTRY: dict[str, Callable[[Any, Any], Any]] = {
    "io": io,
    "zero_shot_cot": zero_shot_cot,
    "few_shot": few_shot,
    "few_shot_cot": few_shot_cot,
    "self_consistency": self_consistency,
    "ml_only": ml_only,
    "tot": tot,
    "react": react,
    "tot_react": tot_react,
    "react_reflection": react_reflection,
}

__all__ = ["REGISTRY", "REASONING_ALL", "REASONING_RAMEEN", "REASONING_QAIM"]
