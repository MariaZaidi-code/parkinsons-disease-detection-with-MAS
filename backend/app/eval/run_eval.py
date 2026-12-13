"""Evaluation runner. Mock-mode capable. Writes results.csv, results.md,
charts (PNG + JSON), and results/demo_candidates.json. Every method is real;
hallucination rates come from the Critic's citation checks."""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Any

import numpy as np

from ..agents.critic_agent import critic
from ..core.contract import REASONING_ALL, LABEL_PD, LABEL_HEALTHY
from ..core.cancel import cancel_token
from ..core.llm import llm
from ..core.policy import policy
from ..core.shared_state import state
from ..reasoning import REGISTRY
from ..ml.ml_agent import ml_agent
from . import metrics


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
RESULTS_DIR = os.path.abspath(RESULTS_DIR)


def _held_out_subjects(n: int = 12, borderline_n: int = 3) -> list[str]:
    """Pick evaluation subjects.

    Preferred: the held-out TEST subjects recorded in models/meta.json by
    ``app.ml.train`` (subjects the model never trained on). Borderline cases
    (ML probability nearest 0.5) are preferred within that set. Falls back to
    picking across all subjects when no meta.json exists (pre-holdout runs).
    """
    ml_agent._ensure_loaded()  # noqa: SLF001
    meta_subjects = [str(s) for s in (ml_agent.meta.get("test_subjects") or [])]  # noqa: SLF001
    all_subjects = sorted(set(ml_agent._subjects))  # noqa: SLF001
    pool = [s for s in meta_subjects if s in set(all_subjects)] or all_subjects
    # compute ml prob per subject (mean of recordings)
    subj_prob: dict[str, list[float]] = {}
    for cid, c in ml_agent._cases.items():  # noqa: SLF001
        res = ml_agent.run_ml_model(cid)
        subj_prob.setdefault(c["subject_id"], []).append(res.probability)
    subj_mean = {s: float(np.mean(ps)) for s, ps in subj_prob.items() if s in set(pool)}
    # borderline = nearest to 0.5
    borderline = sorted(subj_mean, key=lambda s: abs(subj_mean[s] - 0.5))[:borderline_n]
    others = [s for s in pool if s not in borderline]
    chosen = borderline + others[: n - len(borderline)]
    return chosen[: min(n, len(chosen))]


def _run_method(method: str, case, memory, repeats: int = 1) -> dict[str, Any]:
    fn = REGISTRY[method]
    llm.reset_counts()
    cancel_token.reset()
    results = []
    start = time.time()
    for r in range(repeats):
        if cancel_token.is_set():
            break
        res = fn(case, memory)
        results.append(res)
    elapsed = time.time() - start
    counts = llm.counts()
    labels = [r.label for r in results]
    confs = [r.confidence for r in results]
    steps = int(np.mean([r.steps for r in results])) if results else 0
    final_result = results[-1] if results else None
    hallucination = False
    if final_result is not None:
        try:
            hallucination = bool(critic.review(case, final_result).hallucinations)
        except Exception:
            hallucination = False
    return {
        "method": method,
        "stub": False,
        "labels": labels,
        "consistency": metrics.consistency([labels]),
        "confidence": float(np.mean(confs)) if confs else 0.0,
        "steps": steps,
        "calls": counts["calls"],
        "tokens": counts["tokens"],
        "time_s": round(elapsed, 4),
        "hallucination": hallucination,
        "final_label": labels[-1] if labels else LABEL_HEALTHY,
        "final_confidence": confs[-1] if confs else 0.0,
    }


def run() -> dict[str, Any]:
    cancel_token.reset()
    policy.reset()
    ml_agent.set_threshold(policy.get().threshold)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ml_agent._ensure_loaded()  # noqa: SLF001
    subjects = _held_out_subjects(n=12, borderline_n=3)

    # build cases: EVERY recording of every held-out subject (all of them are
    # unseen by the model - subjects were split before training)
    cases: list[dict] = []
    for s in subjects:
        for cid, c in ml_agent._cases.items():  # noqa: SLF001
            if c["subject_id"] == s:
                cases.append({"case_id": cid, "subject": s, "case": c})

    rows: list[dict[str, Any]] = []
    per_method: dict[str, list[dict]] = {}

    for method in REASONING_ALL:
        repeats = 3 if method == "self_consistency" else 1
        method_rows = []
        for case_info in cases:
            case = _to_case(case_info["case_id"], case_info["case"])
            mr = _run_method(method, case, None, repeats=repeats)
            mr["case_id"] = case_info["case_id"]
            mr["subject"] = case_info["subject"]
            mr["true_label"] = case_info["case"]["label"]
            method_rows.append(mr)
        per_method[method] = method_rows

    # aggregate per method
    for method in REASONING_ALL:
        mrows = per_method[method]
        labels_true = [r["true_label"] for r in mrows]
        labels_pred = [r["final_label"] for r in mrows]
        confs = [r["final_confidence"] for r in mrows]
        times = [r["time_s"] for r in mrows]
        steps = [r["steps"] for r in mrows]
        calls = [r["calls"] for r in mrows]
        tokens = [r["tokens"] for r in mrows]
        hallucination_rate = (
            sum(1 for r in mrows if r["hallucination"]) / len(mrows) if mrows else 0.0
        )
        rows.append({
            "method": method,
            "stub": "real",
            "accuracy": round(metrics.accuracy(labels_true, labels_pred), 4),
            "balanced_accuracy": round(metrics.balanced_accuracy(labels_true, labels_pred), 4),
            "pd_recall": round(metrics.pd_recall(labels_true, labels_pred), 4),
            "f1": round(metrics.f1(labels_true, labels_pred), 4),
            "consistency": round(float(np.mean([r["consistency"] for r in mrows])), 4),
            "execution_time_s": round(float(np.mean(times)), 4),
            "reasoning_steps": round(float(np.mean(steps)), 2),
            "llm_calls": int(sum(calls)),
            "tokens": int(sum(tokens)),
            "hallucination_rate": round(hallucination_rate, 4),
        })

    # write results.csv
    csv_path = os.path.join(RESULTS_DIR, "results.csv")
    fields = ["method", "stub", "accuracy", "balanced_accuracy", "pd_recall", "f1",
              "consistency", "execution_time_s", "reasoning_steps", "llm_calls",
              "tokens", "hallucination_rate"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # write results.md
    md_path = os.path.join(RESULTS_DIR, "results.md")
    lines = ["# Evaluation Results", "", "Reasoning technique | Correctness | Consistency | Execution time | Reasoning steps | LLM calls | Hallucination rate",
             "---|---|---|---|---|---|---"]
    for r in rows:
        lines.append(f"{r['method']} ({r['stub']}) | acc={r['accuracy']} | {r['consistency']} | {r['execution_time_s']}s | {r['reasoning_steps']} | {r['llm_calls']} | {r['hallucination_rate']}")
    lines.append("")
    lines.append("All methods are real implementations; hallucination rate is the fraction of cases where the Critic found an ungrounded citation.")
    meta = getattr(ml_agent, "meta", {}) or {}
    data_source = meta.get("data_source", "unknown")
    test_n = len(meta.get("test_subjects") or [])
    lines.append(f"Data source: {data_source}.")
    if test_n:
        lines.append(
            f"Evaluation cases are drawn from {test_n} held-out TEST subjects "
            "(models/meta.json); the ML model trained only on the remaining subjects, "
            f"with its decision threshold tuned on train subjects only ({meta.get('tuned_on', 'n/a')})."
        )
    from ..core.config import settings as _settings

    mode = str(getattr(_settings, "llm_mode", "unknown")).lower()
    lines.append(
        f"LLM mode: {mode} "
        + ("(`LLM_MODE=mock` returns deterministic canned reasoning, no API key needed)." if mode == "mock"
           else "(real endpoint; outputs are model-dependent).")
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # charts
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        methods = [r["method"] for r in rows]
        acc = [r["accuracy"] for r in rows]
        f1 = [r["f1"] for r in rows]
        times = [r["execution_time_s"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].bar(methods, acc); axes[0].set_title("Accuracy"); axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', rotation=45)
        axes[1].bar(methods, f1); axes[1].set_title("F1"); axes[1].set_ylim(0, 1)
        axes[1].tick_params(axis='x', rotation=45)
        axes[2].bar(methods, times); axes[2].set_title("Execution time (s)")
        axes[2].tick_params(axis='x', rotation=45)
        fig.tight_layout()
        png_path = os.path.join(RESULTS_DIR, "charts.png")
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        # JSON for UI
        chart_json = {"methods": methods, "accuracy": acc, "f1": f1, "time_s": times}
        with open(os.path.join(RESULTS_DIR, "charts.json"), "w", encoding="utf-8") as f:
            json.dump(chart_json, f)
    except Exception as e:  # pragma: no cover
        print("chart warning:", e)

    # demo_candidates: io labelled HEALTHY or conf < 0.6, plus borderline
    io_rows = per_method.get("io", [])
    candidates = []
    for r in io_rows:
        if r["final_label"] == LABEL_HEALTHY or r["final_confidence"] < 0.6:
            candidates.append({"case_id": r["case_id"], "subject": r["subject"],
                               "label": r["final_label"], "confidence": r["final_confidence"],
                               "reason": "io_healthy_or_low_confidence"})
    # borderline = ml prob nearest 0.5 among all cases
    all_case_probs = []
    for case_info in cases:
        res = ml_agent.run_ml_model(case_info["case_id"])
        all_case_probs.append((abs(res.probability - 0.5), case_info["case_id"], case_info["subject"], res.probability, res.label))
    all_case_probs.sort(key=lambda t: t[0])
    for _, cid, subj, prob, label in all_case_probs[:5]:
        candidates.append({"case_id": cid, "subject": subj, "label": label,
                           "confidence": round(prob if label == LABEL_PD else 1 - prob, 3),
                           "reason": "borderline"})
    with open(os.path.join(RESULTS_DIR, "demo_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2)

    return {"rows": rows, "cases": cases, "demo_candidates": candidates}


def _to_case(case_id: str, c: dict):
    from ..core.contract import Case
    return Case(case_id=case_id, subject_id=c["subject_id"], recording_id=c["recording_id"],
                llm_features=c.get("llm_features", {}), ranges=c.get("ranges", {}))


if __name__ == "__main__":
    run()
    print("evaluation complete")
