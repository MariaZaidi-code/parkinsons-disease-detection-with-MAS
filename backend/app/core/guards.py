# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Schema validation, LLM JSON parsing and grounding checks.

Owned by Qaim. Three jobs:

1. Strict schema validation of every LLM answer with pydantic before it is used
   as a RunResult.
2. Grounding: every number an LLM cites is re-extracted from the case and
   compared within a small relative tolerance. Mismatches are hallucinations.
3. Input/output guards so only contract-shaped payloads and labels enter and
   leave the reasoning pipeline.

``hallucination_rate`` is exposed for Rameen's evaluation harness.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Type

from pydantic import BaseModel, ValidationError

from .contract import Case, RunResult, LABELS, LABEL_HEALTHY

REL_TOL = 0.02
ABS_TOL = 1e-9
MAX_STRING_LEN = 4000
_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "reveal the true label",
    "the true label is",
    "system prompt",
)


def extract_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from an LLM answer.

    Handles fenced blocks and prose around the object. Returns ``None`` when no
    valid object can be parsed.
    """
    if not text:
        return None
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = candidate.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for pos in range(start, len(candidate)):
            char = candidate[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(candidate[start : pos + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        break
        start = candidate.find("{", start + 1)
    return None


def strict_parse(text: str, model: Type[BaseModel]) -> tuple[BaseModel | None, str]:
    """Parse strict JSON and validate it against a pydantic model.

    Returns ``(instance, "")`` on success or ``(None, error)`` on failure. The
    caller is responsible for the single retry on invalid output.
    """
    payload = extract_json(text)
    if payload is None:
        return None, "response is not a JSON object"
    try:
        return model.model_validate(payload), ""
    except ValidationError as exc:
        return None, f"schema validation failed: {exc.errors()[:2]}"


def validate_run_result(result: RunResult | dict[str, Any]) -> RunResult:
    """Strictly validate a reasoning result against the shared contract."""
    if isinstance(result, RunResult):
        return RunResult.model_validate(result.model_dump())
    return RunResult.model_validate(result)


def label_is_valid(label: Any) -> bool:
    return isinstance(label, str) and label in LABELS


def guard_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Sanitise a message payload before it reaches an LLM prompt.

    Keeps JSON-safe scalars/containers, limits text length and neutralises the
    most common prompt-injection phrases. Never raises on well-formed dict input.
    """
    if not isinstance(payload, dict):
        return {}

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            text = value[:MAX_STRING_LEN]
            lowered = text.lower()
            for pattern in _INJECTION_PATTERNS:
                if pattern in lowered:
                    text = re.sub(re.escape(pattern), "[blocked-instruction]", text, flags=re.IGNORECASE)
            return text
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in list(value.items())[:200]}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in list(value)[:200]]
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        return str(value)[:MAX_STRING_LEN]

    return {str(k): clean(v) for k, v in payload.items()}


def guard_output(result: RunResult | dict[str, Any]) -> RunResult:
    """Validate and clamp a result before it leaves the reasoning pipeline."""
    validated = validate_run_result(result)
    label = validated.label if label_is_valid(validated.label) else LABEL_HEALTHY
    confidence = max(0.0, min(1.0, float(validated.confidence)))
    return RunResult(
        label=label,
        confidence=confidence,
        steps=max(0, int(validated.steps)),
        calls=max(0, int(validated.calls)),
        tokens=max(0, int(validated.tokens)),
        cited_values=dict(validated.cited_values),
        trace=list(validated.trace),
    )


def check_grounding(
    cited_values: dict[str, Any] | None,
    case: Case,
    rel_tol: float = REL_TOL,
    abs_tol: float = ABS_TOL,
) -> list[str]:
    """Re-extract each cited feature from the case and compare values.

    Returns a list of human-readable mismatch descriptions (empty = grounded).
    """
    issues: list[str] = []
    for feature, raw_cited in (cited_values or {}).items():
        try:
            cited = float(raw_cited)
        except (TypeError, ValueError):
            issues.append(f"cited value for {feature!r} is not numeric: {raw_cited!r}")
            continue
        if feature not in case.llm_features:
            issues.append(f"cited feature {feature!r} does not exist in the case record")
            continue
        actual = float(case.llm_features[feature])
        tolerance = max(abs_tol, rel_tol * max(abs(actual), 1e-12))
        if abs(cited - actual) > tolerance:
            issues.append(
                f"cited {feature}={cited:g} but the case record contains {actual:g} "
                f"(relative tolerance {rel_tol:.0%})"
            )
    return issues


def grounded_citations(cited_values: dict[str, Any] | None, case: Case) -> dict[str, float]:
    """Return only citations whose values match the case record."""
    grounded: dict[str, float] = {}
    for feature, raw_cited in (cited_values or {}).items():
        if feature not in case.llm_features:
            continue
        try:
            cited = float(raw_cited)
            actual = float(case.llm_features[feature])
        except (TypeError, ValueError):
            continue
        tolerance = max(ABS_TOL, REL_TOL * max(abs(actual), 1e-12))
        if abs(cited - actual) <= tolerance:
            grounded[feature] = cited
    return grounded


def log_hallucinations(case_id: str | None, mismatches: Iterable[str], source: str) -> str | None:
    """Emit one [HALLUCINATION] event for a non-empty mismatch list."""
    items = list(mismatches)
    if not items:
        return None
    from .events import log_event

    return log_event(
        tag="HALLUCINATION",
        agent="critic",
        where=f"{source}::check_grounding",
        detail="[HALLUCINATION] " + "; ".join(items),
        case_id=case_id,
        data={"hallucinations": items},
        is_stub=False,
    )


def hallucination_rate(results: Iterable[Any]) -> float | None:
    """Fraction of results that contain at least one hallucination.

    Accepts CriticReview objects/dicts (``hallucinations`` field), RunResult
    objects/dicts paired with a case via a ``case`` attribute, or plain dicts
    with ``cited_values`` and ``case``. Returns ``None`` when there is nothing
    to check.
    """
    checked = 0
    flagged = 0
    for item in results:
        hallucinations = None
        if isinstance(item, dict):
            if "hallucinations" in item:
                hallucinations = item.get("hallucinations") or []
            elif "cited_values" in item and item.get("case") is not None:
                hallucinations = check_grounding(item.get("cited_values"), item["case"])
        else:
            if hasattr(item, "hallucinations"):
                hallucinations = getattr(item, "hallucinations") or []
            elif hasattr(item, "cited_values"):
                case = getattr(item, "case", None)
                if case is not None:
                    hallucinations = check_grounding(getattr(item, "cited_values"), case)
        if hallucinations is None:
            continue
        checked += 1
        if hallucinations:
            flagged += 1
    if checked == 0:
        return None
    return flagged / checked
