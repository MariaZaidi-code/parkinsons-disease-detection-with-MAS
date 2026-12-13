# STUB – owned by Qaim, replace with real implementation.
# Real implementation (header retained for Rameen's scaffold test).
"""Critic agent: reflection, evidence checks and grounding.

``review(case, result)`` checks a diagnosis against the ML model, the LLM-view
feature ranges and the cited values, then returns ``CriticReview``. Feedback is
always concrete and tied to named features so the Diagnosis Agent can revise.

The same agent verifies the Reporter: every ``[log:<id>]`` reference must exist
and the statement must match the referenced entry (``verify_report``).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from ..core.config import settings
from ..core.contract import Case, CriticReview, RunResult
from ..core.guards import check_grounding, log_hallucinations
from ..ml.ml_agent import ml_agent

PD_DIRECTION_FEATURES = {
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "RPDE",
    "PPE",
}
HEALTHY_DIRECTION_FEATURES = {"HNR", "DFA"}
KEY_EVIDENCE_FEATURES = (
    "MDVP:Jitter(%)",
    "MDVP:Shimmer",
    "NHR",
    "HNR",
    "PPE",
    "RPDE",
)
STOPWORDS = {
    "the", "and", "that", "with", "from", "this", "were", "was", "has", "have",
    "for", "are", "but", "not", "into", "then", "than", "case", "log", "step",
    "result", "agent", "which", "after", "before", "when", "where", "what",
}


class Critic:
    name = "critic"
    max_revisions = 2

    # -- public contract -------------------------------------------------
    def review(self, case: Case, result: RunResult) -> CriticReview:
        issues: list[str] = []
        hallucinations: list[str] = []

        if result.label not in ("PD", "HEALTHY"):
            issues.append(f"invalid label {result.label!r}; expected PD or HEALTHY")
        if not (0.0 <= float(result.confidence) <= 1.0):
            issues.append(f"confidence {result.confidence} is outside 0..1")
        if not result.trace:
            issues.append("result has no reasoning trace; the decision is not explainable")

        grounding = check_grounding(result.cited_values, case)
        if grounding:
            hallucinations.extend(grounding)
            log_hallucinations(case.case_id, grounding, "agents/critic_agent.py")

        healthy_support, pd_support, named = self._range_evidence(case)
        ml_result = self._ml_result(case)
        threshold = self._threshold()

        if result.label == "HEALTHY":
            key_flags = self._key_feature_flags(case, "HEALTHY")
            if pd_support >= 2 and pd_support > healthy_support:
                issues.append(
                    "HEALTHY contradicts the record: "
                    + ", ".join(named[:4])
                    + f" ({pd_support} features lie outside the healthy range in the PD direction)"
                )
            elif key_flags:
                issues.append(
                    "HEALTHY conflicts with key voice evidence: " + ", ".join(key_flags)
                )
        elif result.label == "PD":
            if healthy_support >= 2 and healthy_support > pd_support:
                issues.append(
                    "PD contradicts the record: "
                    + ", ".join(named[:4])
                    + f" ({healthy_support} features lie inside the healthy range and outside the PD range)"
                )

        if ml_result is not None:
            probability = float(ml_result.probability)
            ml_label = ml_result.label
            margin = abs(probability - threshold)
            if ml_label != result.label and margin >= 0.15:
                issues.append(
                    f"label {result.label} conflicts with the ML model: P(PD)={probability:.2f} "
                    f"with threshold {threshold:.2f} gives {ml_label}"
                )
            elif ml_result.abstain and result.confidence >= 0.85:
                issues.append(
                    f"confidence {result.confidence:.2f} is overconfident for an abstaining model "
                    f"(P(PD)={probability:.2f} is within {ml_agent.abstain_margin:.2f} of 0.5)"
                )

        if result.confidence < 0.60:
            issues.append(
                f"low confidence {result.confidence:.2f} (< 0.60); gather more evidence or revise"
            )
        if result.confidence >= 0.85 and (pd_support and healthy_support) and min(pd_support, healthy_support) >= 2:
            issues.append(
                f"confidence {result.confidence:.2f} is too high for mixed evidence "
                f"({pd_support} PD-like vs {healthy_support} healthy-like features)"
            )

        approved = not issues and not hallucinations
        feedback = self._feedback(approved, issues, hallucinations, named, ml_result, threshold)
        review = CriticReview(
            approved=approved,
            issues=issues,
            feedback=feedback,
            hallucinations=hallucinations,
        )
        self._log_review(case.case_id, review)
        return review

    # -- reporter verification ------------------------------------------
    def verify_report(self, report: str | os.PathLike[str]) -> dict[str, Any]:
        """Check every ``[log:<id>]`` reference in a reflection report.

        Returns ``{approved, issues, unsupported, references}``. A reference is
        unsupported when the id does not exist or the statement shares no
        meaningful token with the referenced log entry.
        """
        text = self._read_report(report)
        catalog = self._log_catalog()
        issues: list[str] = []
        unsupported: list[str] = []
        references: list[dict[str, Any]] = []
        for line in text.splitlines():
            ids = re.findall(r"\[log:([A-Za-z0-9_\-:]+)\]", line)
            if not ids:
                continue
            statement = re.sub(r"\[log:[^\]]+\]", "", line).strip()
            for ref in ids:
                entry = catalog.get(ref)
                ok, reason = self._statement_matches(statement, entry)
                references.append({"id": ref, "ok": ok, "reason": reason})
                if not ok:
                    unsupported.append(f"[log:{ref}] {reason}")
                    issues.append(f"unsupported reference [log:{ref}]: {reason}")
        if not references:
            issues.append("report contains no [log:<id>] references")
        approved = not issues
        result = {"approved": approved, "issues": issues, "unsupported": unsupported, "references": references}
        result["verification_event_id"] = self._log_verification(result)
        return result

    # -- evidence helpers -----------------------------------------------
    def _range_evidence(self, case: Case) -> tuple[int, int, list[str]]:
        healthy_support = 0
        pd_support = 0
        named: list[str] = []
        for feature, value in (case.llm_features or {}).items():
            bounds = (case.ranges or {}).get(feature)
            if not bounds:
                continue
            h = bounds.get("healthy") or [None, None]
            p = bounds.get("pd") or [None, None]
            if None in h or None in p:
                continue
            in_healthy = h[0] <= value <= h[1]
            in_pd = p[0] <= value <= p[1]
            if in_healthy:
                healthy_support += 1
            elif feature in PD_DIRECTION_FEATURES and value > h[1]:
                pd_support += 1
                named.append(feature)
            elif feature in HEALTHY_DIRECTION_FEATURES and value < h[0]:
                pd_support += 1
                named.append(feature)
            elif not in_pd and feature in PD_DIRECTION_FEATURES:
                # PD-direction value below the healthy minimum (and outside
                # the PD range): abnormally LOW, which is not PD evidence.
                healthy_support += 1
        return healthy_support, pd_support, named

    def _key_feature_flags(self, case: Case, label: str) -> list[str]:
        flags: list[str] = []
        for feature in KEY_EVIDENCE_FEATURES:
            if feature not in (case.llm_features or {}):
                continue
            value = float(case.llm_features[feature])
            bounds = (case.ranges or {}).get(feature) or {}
            healthy = bounds.get("healthy") or [None, None]
            if None in healthy:
                continue
            if label == "HEALTHY" and feature in PD_DIRECTION_FEATURES and value > healthy[1]:
                flags.append(f"{feature}={value:g} above healthy max {healthy[1]:g}")
            if label == "HEALTHY" and feature in HEALTHY_DIRECTION_FEATURES and value < healthy[0]:
                flags.append(f"{feature}={value:g} below healthy min {healthy[0]:g}")
        return flags

    def _ml_result(self, case: Case):
        try:
            return ml_agent.run_ml_model(case.case_id)
        except Exception:
            return None

    @staticmethod
    def _threshold() -> float:
        try:
            return float(ml_agent.get_threshold())
        except Exception:
            return 0.5

    @staticmethod
    def _feedback(
        approved: bool,
        issues: list[str],
        hallucinations: list[str],
        named: list[str],
        ml_result: Any,
        threshold: float,
    ) -> str:
        if approved:
            evidence = ", ".join(named[:3]) if named else "the feature ranges"
            return f"Approved: label, confidence and citations are consistent with {evidence} and the ML output."
        parts = list(issues)
        if hallucinations:
            parts.append("Remove or correct the ungrounded citations: " + "; ".join(hallucinations))
        if ml_result is not None:
            parts.append(
                f"Re-check P(PD)={float(ml_result.probability):.2f} against threshold {threshold:.2f} "
                f"and name the features that carry the decision."
            )
        return "Feedback: " + " | ".join(parts)

    # -- logging --------------------------------------------------------
    @staticmethod
    def _log_review(case_id: str, review: CriticReview) -> None:
        try:
            from ..core.events import log_event

            log_event(
                tag="REFLECTION",
                agent="critic",
                where="agents/critic_agent.py::review",
                detail=(
                    "[REFLECTION] "
                    + ("approved" if review.approved else "not approved")
                    + (f"; issues: {'; '.join(review.issues)}" if review.issues else "")
                    + (f"; hallucinations: {'; '.join(review.hallucinations)}" if review.hallucinations else "")
                ),
                case_id=case_id,
                data={
                    "approved": review.approved,
                    "issues": review.issues,
                    "hallucinations": review.hallucinations,
                    "feedback": review.feedback,
                },
                is_stub=False,
            )
        except Exception:
            pass

    @staticmethod
    def _log_verification(result: dict[str, Any]) -> str | None:
        try:
            from ..core.events import log_event

            return log_event(
                tag="REFLECTION",
                agent="critic",
                where="agents/critic_agent.py::verify_report",
                detail=(
                    "[REFLECTION] report verification "
                    + ("approved" if result["approved"] else f"found {len(result['unsupported'])} unsupported claims")
                ),
                data={
                    "approved": result["approved"],
                    "issues": result["issues"],
                    "unsupported": result["unsupported"],
                },
                is_stub=False,
            )
        except Exception:
            return None

    # -- report helpers --------------------------------------------------
    @staticmethod
    def _read_report(report: str | os.PathLike[str]) -> str:
        path = os.fspath(report)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return path

    @staticmethod
    def _log_catalog() -> dict[str, dict[str, Any]]:
        catalog: dict[str, dict[str, Any]] = {}
        logs_dir = settings.logs_dir
        for name in ("messages.jsonl", "events.jsonl"):
            path = os.path.join(logs_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            entry = json.loads(line)
                        except Exception:
                            continue
                        entry_id = entry.get("id")
                        if entry_id:
                            catalog[str(entry_id)] = entry
            except FileNotFoundError:
                continue
            except Exception:
                continue
        return catalog

    @staticmethod
    def _statement_matches(statement: str, entry: dict[str, Any] | None) -> tuple[bool, str]:
        if entry is None:
            return False, "referenced id does not exist in the message or event log"
        haystack = json.dumps(entry, default=str).lower()
        statement_tokens = {
            token
            for token in re.findall(r"[a-z0-9_.:%()\-]+", statement.lower())
            if len(token) >= 4 and token not in STOPWORDS
        }
        entry_tokens = {
            token
            for token in re.findall(r"[a-z0-9_.:%()\-]+", haystack)
            if len(token) >= 4 and token not in STOPWORDS
        }
        overlap = statement_tokens & entry_tokens
        distinctive = any(
            token in statement.lower()
            for token in (
                str(entry.get("case_id") or "").lower(),
                str(entry.get("type") or "").lower(),
                str(entry.get("tag") or "").lower(),
            )
            if token
        )
        if distinctive or len(overlap) >= 1:
            return True, f"matches log entry ({len(overlap)} shared terms)"
        return False, "statement does not match the referenced log entry"


critic = Critic()


def review(case: Case, result: RunResult) -> CriticReview:
    return critic.review(case, result)


def verify_report(report: str | os.PathLike[str]) -> dict[str, Any]:
    return critic.verify_report(report)
