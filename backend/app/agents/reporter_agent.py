"""Reporter agent: writes a reflection report from logs only.

``write_report(session_id)`` reads ``logs/messages.jsonl``, ``logs/events.jsonl``,
memory-use events and policy-change events, then writes
``reports/reflection_<session_id>.md``. Every statement carries ``[log:<id>]``.

The finished report is checked by the Critic (``critic.verify_report``): each
referenced id must exist and the statement must match that log entry.
Unsupported statements are flagged ``[UNSUPPORTED]`` in the report.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

from ..core.config import resolve_dir, settings
from ..core.events import log_event
from ..core.shared_state import state

DISCLAIMER = (
    "Decision-support prototype, not a medical device: 252 subjects, one clinic, "
    "one vowel; not for clinical use."
)


def _reports_dir() -> str:
    return resolve_dir("reports_dir", os.environ.get("REPORTS_DIR", settings.reports_dir))


def _logs_dir() -> str:
    return resolve_dir("logs_dir", os.environ.get("LOGS_DIR", settings.logs_dir))


def _read_jsonl(name: str) -> list[dict[str, Any]]:
    path = os.path.join(_logs_dir(), name)
    entries: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except Exception:
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return entries


def _case_id(entry: dict[str, Any]) -> str | None:
    payload = entry.get("payload")
    if isinstance(payload, dict) and payload.get("case_id"):
        return str(payload["case_id"])
    if entry.get("case_id"):
        return str(entry["case_id"])
    return None


def _select(entries: list[dict[str, Any]], session_id: str) -> list[dict[str, Any]]:
    start = state.get(f"session_start:{session_id}")
    cases = state.get(f"session_cases:{session_id}") or []
    case_set = {str(c) for c in cases}
    selected: list[dict[str, Any]] = []
    for entry in entries:
        if start is not None:
            try:
                if float(entry.get("timestamp", 0.0)) < float(start):
                    continue
            except (TypeError, ValueError):
                pass
        if case_set:
            entry_case = _case_id(entry)
            if entry_case is not None and entry_case not in case_set:
                continue
        elif session_id and session_id != "session":
            entry_case = _case_id(entry)
            if entry_case is not None and entry_case != session_id:
                continue
        selected.append(entry)
    return selected


def _payload_summary(payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)[:220]
    keep = ("case_id", "label", "confidence", "approved", "issues", "stop_reason", "revisions", "method", "tools")
    parts = []
    for key in keep:
        if key in payload:
            value = payload[key]
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value[:4])
            parts.append(f"{key}={value}")
    return "; ".join(parts) or json.dumps(payload, default=str)[:220]


def _line(entry: dict[str, Any]) -> str:
    if "tag" in entry:
        detail = str(entry.get("detail", "")).strip()
        return f"- {detail} [log:{entry.get('id')}]"
    return (
        f"- {entry.get('sender')} -> {entry.get('receiver')} "
        f"({entry.get('type')}): {_payload_summary(entry.get('payload'))} [log:{entry.get('id')}]"
    )


def _pick(entries: list[dict[str, Any]], predicate, limit: int = 12) -> list[dict[str, Any]]:
    return [entry for entry in entries if predicate(entry)][:limit]


def write_report(session_id: str) -> str:
    reports_dir = _reports_dir()
    os.makedirs(reports_dir, exist_ok=True)
    # Case ids contain "::" which is illegal in Windows filenames — sanitise
    # the filename only; the raw session_id stays inside the report content.
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", session_id) or "session"
    path = os.path.join(reports_dir, f"reflection_{safe_id}.md")

    report_event_id = log_event(
        tag="REFLECTION",
        agent="reporter",
        where="agents/reporter_agent.py::write_report",
        detail=f"[REFLECTION] reflection report requested for session {session_id}",
        case_id=session_id,
        data={
            "session_id": session_id,
            "disclaimer": DISCLAIMER,
            "requested_at": datetime.now(timezone.utc).isoformat(),
        },
        is_stub=False,
    )

    messages = _select(_read_jsonl("messages.jsonl"), session_id)
    events = _select(_read_jsonl("events.jsonl"), session_id)
    timeline = sorted(messages + events, key=lambda e: float(e.get("timestamp", 0.0)))
    cited = f"[log:{report_event_id}]"

    def section(entries: list[dict[str, Any]], empty_text: str) -> list[str]:
        if not entries:
            return [f"- {empty_text} (session {session_id}) {cited}"]
        return [_line(entry) for entry in entries]

    observations = _pick(timeline, lambda e: e.get("tag") == "OBSERVE", 4)
    reasoning = _pick(
        timeline,
        lambda e: str(e.get("tag", "")).startswith(("REASON:", "LOOP:")),
        10,
    )
    predictions = _pick(timeline, lambda e: e.get("type") == "data.observation", 4)
    reviews = _pick(
        timeline,
        lambda e: e.get("tag") == "REFLECTION" and "verify_report" not in str(e.get("where", "")),
        8,
    )
    stops = _pick(timeline, lambda e: str(e.get("tag", "")).startswith("STOP:"), 6)
    adaptations = _pick(timeline, lambda e: e.get("tag") == "ADAPTATION", 4)
    memory_events = _pick(timeline, lambda e: e.get("tag") == "MEMORY-USED", 8)
    hallucinations = _pick(timeline, lambda e: e.get("tag") == "HALLUCINATION", 4)
    final_stop = stops[-1] if stops else None

    lines: list[str] = [
        f"# Reflection Report — session {session_id}",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## What I was asked",
        f"- Produce a reflection report for session {session_id} from the recorded logs only. {cited}",
        "",
        "## What I did (ordered steps, tools and messages)",
    ]
    lines += section(observations, "No OBSERVE event was logged for this session.")
    lines += section(predictions, "No data->ml observation message was logged for this session.")
    lines += section(reasoning, "No reasoning event was logged for this session.")
    lines += section(reviews, "No Critic or reflection review was logged for this session.")
    lines += section(stops, "No loop stop was logged for this session.")
    lines += [
        "",
        "## What I understood",
    ]
    if final_stop is not None:
        lines.append(
            f"- The run ended with stop reason {final_stop.get('tag', '').replace('STOP:', '')} "
            f"and decision data {json.dumps(final_stop.get('data', {}), default=str)[:220]} [log:{final_stop.get('id')}]"
        )
    else:
        lines.append(f"- No final diagnosis was logged for session {session_id}. {cited}")
    lines += [
        "",
        "## What went wrong and how it was fixed",
    ]
    problems = hallucinations + adaptations + [
        entry for entry in reviews if not (entry.get("data") or {}).get("approved", True)
    ]
    problems = sorted(problems, key=lambda e: float(e.get("timestamp", 0.0)))
    lines += section(problems, "No failure, hallucination or adaptation was logged for this session.")
    lines += [
        "",
        "## What I stored in memory",
    ]
    memory_writes = [
        entry
        for entry in reviews
        if "episodic memory entry" in str(entry.get("detail", ""))
    ]
    memory_lines = section(memory_events, "No memory entry was used in a decision in this session.")
    memory_lines += section(memory_writes, "No episodic memory entry was written in this session.")
    lines += memory_lines
    lines += [
        "",
        "## How confident I am and why",
    ]
    if final_stop is not None:
        data = final_stop.get("data") or {}
        lines.append(
            f"- Final label {data.get('label', 'unknown')} for "
            f"{final_stop.get('case_id', session_id)} with confidence "
            f"{data.get('confidence', 'unknown')}; the stop reason and ML probability are recorded "
            f"in the same event [log:{final_stop.get('id')}]"
        )
    else:
        lines.append(
            f"- No confidence can be reported for session {session_id} because no diagnosis was logged. {cited}"
        )
    lines += [
        "",
        "## Limitations",
        f"- {DISCLAIMER} {cited}",
        f"- The report is limited to facts present in the message and event logs. {cited}",
        "",
    ]

    report_text = "\n".join(lines)

    from .critic_agent import critic

    verification = critic.verify_report(report_text)
    verification_id = verification.get("verification_event_id") or report_event_id
    unsupported_ids = {
        match
        for item in verification.get("unsupported", [])
        for match in __import__("re").findall(r"\[log:([^\]]+)\]", str(item))
    }
    if unsupported_ids:
        marked: list[str] = []
        for line in report_text.splitlines():
            if any(f"[log:{ref}]" in line for ref in unsupported_ids):
                line = line.rstrip() + " [UNSUPPORTED]"
            marked.append(line)
        report_text = "\n".join(marked)

    report_text = report_text.rstrip() + "\n\n## Verification\n"
    report_text += (
        f"- The Critic checked {len(verification.get('references', []))} log reference(s) in the report body; "
        f"{len(verification.get('unsupported', []))} were unsupported "
        f"[log:{verification_id}]\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(report_text)
    return path
