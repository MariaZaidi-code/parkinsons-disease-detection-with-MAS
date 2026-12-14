# Owned by Qaim. Shared helpers for the four reasoning methods.
"""Shared helpers: feature rendering, deterministic evidence, LLM JSON calls,
memory context, trace construction and loop/stop logging.

Kept deliberately small: the four reasoning methods differ in control flow, not
in how they talk to the LLM or the log.
"""
from __future__ import annotations

import contextvars
import time
from typing import Any, Type

from pydantic import BaseModel

from ..core.cancel import cancel_token
from ..core.contract import Case, LABEL_HEALTHY, LABEL_PD, RunResult
from ..core.events import log_event
from ..core.guards import guard_input, log_hallucinations, strict_parse
from ..core.llm import llm
from ..ml.ml_agent import ml_agent

PD_DIRECTION = {
    # UCI 174 vocabulary
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "RPDE", "PPE",
    # UCI 470 vocabulary (higher = more PD-like)
    "locPctJitter", "locAbsJitter", "rapJitter", "ppq5Jitter", "ddpJitter",
    "locShimmer", "locDbShimmer", "apq3Shimmer", "apq5Shimmer", "apq11Shimmer",
    "ddaShimmer", "meanNoiseToHarmHarmonicity",
    "RPDE", "PPE",
}
HEALTHY_DIRECTION = {
    # UCI 174 vocabulary
    "HNR", "DFA",
    # UCI 470 vocabulary (higher = healthier)
    "meanAutoCorrHarmonicity", "meanHarmToNoiseHarmonicity", "DFA",
}
KEY_FEATURES = (
    # UCI 174 vocabulary
    "MDVP:Jitter(%)", "MDVP:Shimmer", "NHR", "HNR", "PPE", "RPDE",
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "DFA",
    # UCI 470 vocabulary
    "locPctJitter", "locShimmer", "meanNoiseToHarmHarmonicity",
    "meanHarmToNoiseHarmonicity", "PPE", "RPDE", "DFA",
    "meanIntensity", "locAbsJitter", "apq3Shimmer",
)

# ------------------------------------------------- fallback_used tracking
# Set when a deterministic fallback decides an answer instead of the LLM;
# consumed (and cleared) when the RunResult is built, so the flag never
# leaks across runs. contextvars keep this correct per thread/task.
_fallback_flag: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "fallback_used", default=False
)


def mark_fallback() -> None:
    """Record that the current run used a deterministic fallback answer."""
    _fallback_flag.set(True)


def take_fallback() -> bool:
    """Return and clear the fallback flag (consume-once)."""
    value = bool(_fallback_flag.get())
    _fallback_flag.set(False)
    return value


def reset_fallback() -> None:
    """Clear any stale flag at the start of a run."""
    _fallback_flag.set(False)


# ---------------------------------------------------------------- rendering
def render_features(case: Case, limit: int | None = None) -> str:
    """Render LLM-view features with healthy/PD reference ranges."""
    lines: list[str] = []
    items = list((case.llm_features or {}).items())
    if limit is not None:
        items = items[:limit]
    for feature, value in items:
        bounds = (case.ranges or {}).get(feature, {})
        healthy = bounds.get("healthy") or [None, None]
        pd_range = bounds.get("pd") or [None, None]
        lines.append(
            f"  {feature} = {float(value):.4f} "
            f"(healthy {healthy[0]}..{healthy[1]}, PD {pd_range[0]}..{pd_range[1]})"
        )
    return "\n".join(lines) if lines else "  (no features available)"


def render_ml(case: Case) -> tuple[str, Any]:
    """Render the ML model output and top feature importances."""
    try:
        result = ml_agent.run_ml_model(case.case_id)
        text = (
            f"ML model: P(PD)={result.probability:.3f}, label={result.label}, "
            f"abstain={result.abstain}, threshold={ml_agent.get_threshold():.2f}"
        )
    except Exception as exc:
        result = None
        text = f"ML model unavailable: {exc}"
    try:
        importances = ml_agent.get_feature_importance(case.case_id)[:5]
    except Exception:
        importances = []
    if importances:
        text += "\nTop feature importances: " + ", ".join(
            f"{item['feature']} ({item['importance']:.3f})" for item in importances
        )
    return text, result


# ---------------------------------------------------------------- evidence
def evidence_summary(case: Case) -> dict[str, Any]:
    """Deterministic evidence from the LLM-view ranges.

    Used as the fallback when the LLM answer fails schema validation, and to
    sanity-check LLM branches. Returns support counts, named features and a
    rule-based label/confidence.
    """
    healthy_support = 0
    pd_support = 0
    pd_features: list[str] = []
    healthy_features: list[str] = []
    for feature, value in (case.llm_features or {}).items():
        bounds = (case.ranges or {}).get(feature)
        if not bounds:
            continue
        healthy = bounds.get("healthy") or [None, None]
        pd_range = bounds.get("pd") or [None, None]
        if None in healthy or None in pd_range:
            continue
        numeric = float(value)
        in_healthy = healthy[0] <= numeric <= healthy[1]
        in_pd = pd_range[0] <= numeric <= pd_range[1]
        if in_healthy and not in_pd:
            healthy_support += 1
            healthy_features.append(feature)
        elif in_pd and not in_healthy:
            pd_support += 1
            pd_features.append(feature)
        elif feature in PD_DIRECTION:
            if numeric > healthy[1]:
                pd_support += 1
                pd_features.append(feature)
            else:
                healthy_support += 1
                healthy_features.append(feature)
        elif feature in HEALTHY_DIRECTION:
            if numeric < healthy[0]:
                pd_support += 1
                pd_features.append(feature)
            else:
                healthy_support += 1
                healthy_features.append(feature)
    total = healthy_support + pd_support
    fraction = (pd_support - healthy_support) / total if total else 0.0
    label = LABEL_PD if fraction > 0.1 else LABEL_HEALTHY if fraction < -0.1 else LABEL_HEALTHY
    confidence = min(0.9, 0.55 + abs(fraction) * 0.5) if total else 0.5
    try:
        ml_result = ml_agent.run_ml_model(case.case_id)
        if not ml_result.abstain:
            label = ml_result.label
            confidence = max(confidence, ml_result.probability if label == LABEL_PD else 1.0 - ml_result.probability)
    except Exception:
        pass
    cited = {f: float(case.llm_features[f]) for f in (pd_features + healthy_features) if f in case.llm_features}
    return {
        "label": label,
        "confidence": max(0.0, min(1.0, confidence)),
        "healthy_support": healthy_support,
        "pd_support": pd_support,
        "pd_features": pd_features,
        "healthy_features": healthy_features,
        "cited_values": cited,
        "evidence": [
            f"{f}={float(case.llm_features[f]):g}" for f in (pd_features + healthy_features)[:6] if f in case.llm_features
        ],
    }


def top_evidence(case: Case, limit: int = 6) -> dict[str, float]:
    """Grounded cited values for the case (key features first)."""
    summary = evidence_summary(case)
    ordered = [f for f in KEY_FEATURES if f in case.llm_features]
    ordered += [f for f in summary["pd_features"] + summary["healthy_features"] if f not in ordered]
    return {f: float(case.llm_features[f]) for f in ordered[:limit]}


# ---------------------------------------------------------------- LLM
def _sanitise_conversation(
    messages: list[dict[str, Any]], case_id: str | None
) -> list[dict[str, Any]]:
    """Neutralise prompt-injection phrases in untrusted prompt text (memory
    entries, tool summaries, retrieved RAG text) before it reaches the LLM.
    Emits a ``GUARD:input`` event when anything was rewritten."""
    cleaned_msgs: list[dict[str, Any]] = []
    changed = False
    for message in messages:
        content = str(message.get("content", ""))
        cleaned = str(guard_input({"c": content}).get("c", content))
        if cleaned != content:
            changed = True
        cleaned_msgs.append({**message, "content": cleaned})
    if changed:
        log_event(
            tag="GUARD:input",
            agent="diagnosis",
            where="reasoning/common.py::call_json",
            detail="prompt-injection patterns neutralised in LLM input",
            case_id=case_id,
            data={"messages": len(cleaned_msgs)},
            is_stub=False,
        )
    return cleaned_msgs


def call_json(
    messages: list[dict[str, Any]],
    model: Type[BaseModel],
    tag: str,
    mark: str,
    case_id: str | None = None,
    temperature: float = 0.0,
    retries: int = 1,
) -> tuple[BaseModel | None, int, int, list[str]]:
    """Call the LLM and validate strict JSON, retrying once.

    Returns ``(parsed_or_None, calls, tokens, errors)``. On final failure a
    ``REASON:<mark>`` event records that the deterministic fallback was used.
    """
    counts_before = llm.counts()
    errors: list[str] = []
    parsed: BaseModel | None = None
    conversation = _sanitise_conversation(list(messages), case_id)
    for attempt in range(retries + 1):
        try:
            result = llm.chat(
                conversation,
                temperature=temperature,
                json_schema=model.model_json_schema(),
                tag=tag,
                sample_index=attempt,
            )
        except Exception as exc:
            # Transport / runtime failure: treat like a parse failure so the
            # deterministic fallback below runs instead of crashing the caller.
            errors.append(f"llm.chat failed: {type(exc).__name__}: {exc}")
            break
        parsed, error = strict_parse(result.text, model)
        if parsed is not None:
            break
        errors.append(error)
        conversation = conversation + [
            {"role": "assistant", "content": result.text[:2000]},
            {
                "role": "user",
                "content": (
                    f"Your previous answer was rejected: {error}. "
                    "Return only valid JSON that matches the required schema."
                ),
            },
        ]
    counts_after = llm.counts()
    calls = counts_after["calls"] - counts_before["calls"]
    tokens = counts_after["tokens"] - counts_before["tokens"]
    if parsed is None:
        mark_fallback()
        log_event(
            tag=f"REASON:{mark}",
            agent="diagnosis",
            where=f"reasoning/{mark}.py::run",
            detail=(
                f"LLM output failed schema validation after {retries + 1} attempts; "
                "deterministic fallback used"
            ),
            case_id=case_id,
            data={"errors": errors},
            is_stub=False,
        )
    return parsed, calls, tokens, errors


def call_text(
    messages: list[dict[str, Any]],
    tag: str,
    temperature: float = 0.0,
) -> tuple[str, int, int]:
    """Free-text LLM call used only for report phrasing; returns counts delta."""
    before = llm.counts()
    result = llm.chat(messages, temperature=temperature, json_schema=None, tag=tag, sample_index=0)
    after = llm.counts()
    return result.text, after["calls"] - before["calls"], after["tokens"] - before["tokens"]


def sanitize_evidence(
    case: Case,
    evidence: list[str],
    case_id: str,
) -> tuple[list[str], list[str]]:
    """Keep only evidence names that exist in the case; flag the rest."""
    known = set(case.llm_features or {})
    kept: list[str] = []
    unknown: list[str] = []
    for item in evidence or []:
        name = str(item)
        if name in known and name not in kept:
            kept.append(name)
        elif name not in known:
            unknown.append(name)
    if unknown:
        log_hallucinations(case_id, [f"evidence names unknown features: {', '.join(unknown)}"], "reasoning/common.py")
    return kept, unknown


# ---------------------------------------------------------------- memory
def memory_context(
    memory: Any,
    case: Case,
    *,
    max_short_term: int = 2,
    max_episodic: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Build a prompt snippet from short-term and episodic memory.

    Entries that enter the prompt are marked used, which emits ``[MEMORY-USED]``
    and records them in ``used_entries`` for the UI and the report.
    """
    if memory is None:
        return "", []
    used: list[dict[str, Any]] = []
    parts: list[str] = []
    try:
        recent = memory.short_term.window(max_short_term)
    except Exception:
        recent = []
    if recent:
        parts.append("Recent case outcomes (short-term memory):")
        for entry in recent:
            parts.append(
                "  - "
                + ", ".join(
                    f"{key}={entry.get(key)}"
                    for key in ("case_id", "method", "label", "confidence", "stop_reason", "revisions")
                    if entry.get(key) is not None
                )
            )
            used.append(entry)
            try:
                memory.mark_used(
                    entry,
                    "recent outcome included in the reasoning prompt",
                    where="reasoning/common.py::memory_context",
                    case_id=case.case_id,
                )
            except Exception:
                pass
    try:
        similar = memory.episodic.find_similar(case, k=max_episodic)
    except Exception:
        similar = []
    if similar:
        parts.append("Similar past errors and fixes (episodic memory):")
        for entry in similar:
            parts.append(
                f"  - {entry.get('case_id')}: wrong={entry.get('wrong_answer')}, "
                f"feedback={entry.get('feedback')}, fix={entry.get('fix')} "
                f"(distance={entry.get('distance')})"
            )
            used.append(entry)
            try:
                memory.mark_used(
                    entry,
                    "similar past error included in the reasoning prompt",
                    where="reasoning/common.py::memory_context",
                    case_id=case.case_id,
                )
            except Exception:
                pass
    return ("\n".join(parts), used) if parts else ("", [])


# ---------------------------------------------------------------- logging
def log_reason(method: str, case_id: str | None, detail: str, data: dict[str, Any] | None = None) -> None:
    try:
        log_event(
            tag=f"REASON:{method}",
            agent="diagnosis",
            where=f"reasoning/{method}.py::run",
            detail=detail,
            case_id=case_id,
            data=data or {},
            is_stub=False,
        )
    except Exception:
        pass


def log_loop(method: str, step: int, maximum: int, case_id: str | None, detail: str = "") -> None:
    try:
        log_event(
            tag=f"LOOP:{method} {step}/{maximum}",
            agent="diagnosis",
            where=f"reasoning/{method}.py::run",
            detail=detail or f"{method} step {step} of {maximum}",
            case_id=case_id,
            data={"step": step, "max": maximum},
            is_stub=False,
        )
    except Exception:
        pass


def log_stop(method: str, reason: str, case_id: str | None, steps: int, data: dict[str, Any] | None = None) -> None:
    try:
        log_event(
            tag=f"STOP:{reason}",
            agent="diagnosis",
            where=f"reasoning/{method}.py::run",
            detail=f"[STOP:{reason}] after {steps} step(s)",
            case_id=case_id,
            data={"stop_reason": reason, "steps": steps, **(data or {})},
            is_stub=False,
        )
    except Exception:
        pass


def check_cancel() -> bool:
    try:
        return cancel_token.is_set()
    except Exception:
        return False


# ---------------------------------------------------------------- result
def make_result(
    *,
    label: str,
    confidence: float,
    steps: int,
    calls: int,
    tokens: int,
    cited_values: dict[str, float],
    trace: list[dict[str, Any]],
    fallback_used: bool = False,
) -> RunResult:
    # OR with the thread-local flag so marks made anywhere in the run are
    # captured exactly once (take_fallback clears it).
    return RunResult(
        label=label,
        confidence=max(0.0, min(1.0, float(confidence))),
        steps=max(0, int(steps)),
        calls=max(0, int(calls)),
        tokens=max(0, int(tokens)),
        cited_values=dict(cited_values or {}),
        trace=list(trace or []),
        fallback_used=bool(fallback_used) or take_fallback(),
    )


def now() -> float:
    return time.monotonic()
