# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""ToT then ReAct (registry key ``tot_react``).

Tree of Thought selects a branch first; ReAct then executes the tool actions
that test that branch. The final answer is revised after the observations, and
the trace shows both phases. When the observation contradicts the ToT branch a
``revision`` trace entry records the correction.
"""
from __future__ import annotations

from typing import Any

from ..core.contract import Case, RunResult, TRACE_KIND_REACT_OBSERVATION, TRACE_KIND_REVISION
from .common import log_reason, log_stop, make_result
from .react import run_react_core
from .tot import run as run_tot


def run(case: Case, memory: Any) -> RunResult:
    tot_result = run_tot(case, None)
    branch = tot_result.label
    for entry in reversed(tot_result.trace):
        data = entry.get("data") or {}
        if "branch" in data:
            branch = str(data["branch"])
            break

    core = run_react_core(case, memory, method="tot_react", hypothesis=branch)
    react_result: RunResult = core["result"]
    stop_reason = core["stop_reason"]

    trace = list(tot_result.trace) + list(react_result.trace)
    revised = False
    if branch in ("PD", "HEALTHY") and react_result.label != branch:
        revised = True
        trace.append(
            {
                "kind": TRACE_KIND_REVISION,
                "text": (
                    f"Revision: ToT selected {branch}, but the ReAct observations "
                    f"support {react_result.label} (confidence {react_result.confidence:.2f}); "
                    f"the answer is revised to {react_result.label}."
                ),
                "data": {
                    "from": branch,
                    "to": react_result.label,
                    "reason": "ReAct observation contradicted the selected ToT branch",
                    "stop_reason": stop_reason,
                },
            }
        )
    else:
        trace.append(
            {
                "kind": TRACE_KIND_REACT_OBSERVATION,
                "text": (
                    f"ToT branch {branch} confirmed by ReAct observations; "
                    f"answer stays {react_result.label}."
                ),
                "data": {
                    "branch": branch,
                    "label": react_result.label,
                    "revised": False,
                    "stop_reason": stop_reason,
                },
            }
        )

    log_reason(
        "tot_react",
        case.case_id,
        detail=(
            f"ToT branch {branch} -> ReAct {core['steps']} step(s); "
            f"final {react_result.label} ({react_result.confidence:.2f}); revised={revised}; "
            f"stop={stop_reason}"
        ),
        data={"branch": branch, "revised": revised, "stop_reason": stop_reason},
    )
    log_stop(
        "tot_react",
        stop_reason,
        case.case_id,
        tot_result.steps + core["steps"],
        data={"branch": branch, "revised": revised},
    )

    return make_result(
        label=react_result.label,
        confidence=react_result.confidence,
        steps=tot_result.steps + core["steps"],
        calls=tot_result.calls + core["calls"],
        tokens=tot_result.tokens + core["tokens"],
        cited_values=react_result.cited_values,
        trace=trace,
    )
