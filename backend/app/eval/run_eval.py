"""Evaluation runner. Mock- or real-mode capable.

Writes results.csv, results.md, charts (PNG + JSON), interpretation.md
(generated from the run, never hand-written), eval_meta.json and
results/demo_candidates.json. In real mode, the first non-fallback
react_reflection answer is saved as results/real_sample.json.

Usage (from backend/):
    python -m app.eval.run_eval                     # defaults: mock mode, 20 cases, 3 repeats
    python -m app.eval.run_eval --mode real --n-cases 10 --repeats 1
"""
from __future__ import annotations

import argparse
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


def _pick_cases(subjects: list[str], n_cases: int) -> list[dict]:
    """Round-robin recordings across subjects so case coverage stays broad."""
    by_subject: dict[str, list[dict]] = {s: [] for s in subjects}
    for cid, c in sorted(ml_agent._cases.items()):  # noqa: SLF001
        if c["subject_id"] in by_subject:
            by_subject[c["subject_id"]].append({"case_id": cid, "subject": c["subject_id"], "case": c})
    cases: list[dict] = []
    idx = 0
    while len(cases) < n_cases:
        added = False
        for s in subjects:
            rows = by_subject.get(s) or []
            if idx < len(rows):
                cases.append(rows[idx])
                added = True
                if len(cases) >= n_cases:
                    break
        if not added:
            break
        idx += 1
    return cases


def _run_method(method: str, case, memory, repeats: int = 1) -> dict[str, Any]:
    fn = REGISTRY[method]
    llm.reset_counts()
    cancel_token.reset()
    results = []
    start = time.time()
    for _ in range(repeats):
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
    fallback_rate = (
        float(np.mean([1.0 if getattr(r, "fallback_used", False) else 0.0 for r in results]))
        if results
        else 0.0
    )
    return {
        "method": method,
        "labels": labels,
        "consistency": metrics.consistency([labels]),
        "confidence": float(np.mean(confs)) if confs else 0.0,
        "steps": steps,
        "calls": counts["calls"],
        "tokens": counts["tokens"],
        "time_s": round(elapsed, 4),
        "hallucination": hallucination,
        "fallback_rate": round(fallback_rate, 4),
        "final_label": labels[-1] if labels else LABEL_HEALTHY,
        "final_confidence": confs[-1] if confs else 0.0,
        "fallback_used": bool(getattr(final_result, "fallback_used", False)) if final_result else True,
    }


def run(mode: str | None = None, n_cases: int = 20, repeats: int = 3) -> dict[str, Any]:
    from ..core.config import settings

    previous_mode = settings.llm_mode
    if mode in ("real", "mock"):
        settings.llm_mode = mode
        os.environ["LLM_MODE"] = mode
        # llm.py binds its own reference; keep it in sync if cfg was reloaded
        import sys

        llm_mod = sys.modules.get("app.core.llm")
        if llm_mod is not None and getattr(llm_mod, "settings", None) is not None:
            try:
                llm_mod.settings.llm_mode = mode  # type: ignore[attr-defined]
            except Exception:
                pass

    started_at = time.time()
    cancel_token.reset()
    policy.reset()
    ml_agent.set_threshold(policy.get().threshold)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ml_agent._ensure_loaded()  # noqa: SLF001
    subjects = _held_out_subjects(n=12, borderline_n=3)
    cases = _pick_cases(subjects, n_cases=max(1, int(n_cases)))
    repeats = max(1, int(repeats))

    rows: list[dict[str, Any]] = []
    per_method: dict[str, list[dict]] = {}
    real_sample: dict[str, Any] | None = None

    try:
        for method in REASONING_ALL:
            method_rows = []
            for case_info in cases:
                case = _to_case(case_info["case_id"], case_info["case"])
                mr = _run_method(method, case, None, repeats=repeats)
                mr["case_id"] = case_info["case_id"]
                mr["subject"] = case_info["subject"]
                mr["true_label"] = case_info["case"]["label"]
                method_rows.append(mr)
                if (
                    real_sample is None
                    and settings.llm_mode == "real"
                    and method == "react_reflection"
                    and not mr["fallback_used"]
                ):
                    real_sample = {
                        "method": method,
                        "case_id": mr["case_id"],
                        "subject": mr["subject"],
                        "label": mr["final_label"],
                        "confidence": mr["final_confidence"],
                        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
            per_method[method] = method_rows

        # aggregate per method
        for method in REASONING_ALL:
            mrows = per_method[method]
            labels_true = [r["true_label"] for r in mrows]
            labels_pred = [r["final_label"] for r in mrows]
            times = [r["time_s"] for r in mrows]
            steps = [r["steps"] for r in mrows]
            calls = [r["calls"] for r in mrows]
            tokens = [r["tokens"] for r in mrows]
            hallucination_rate = (
                sum(1 for r in mrows if r["hallucination"]) / len(mrows) if mrows else 0.0
            )
            fallback_rate = (
                float(np.mean([r["fallback_rate"] for r in mrows])) if mrows else 0.0
            )
            rows.append({
                "method": method,
                "implementation": "implemented",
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
                "fallback_rate": round(fallback_rate, 4),
            })

        # write results.csv
        csv_path = os.path.join(RESULTS_DIR, "results.csv")
        fields = ["method", "implementation", "accuracy", "balanced_accuracy", "pd_recall", "f1",
                  "consistency", "execution_time_s", "reasoning_steps", "llm_calls",
                  "tokens", "hallucination_rate", "fallback_rate"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

        # write results.md
        mode_now = str(settings.llm_mode).lower()
        meta = getattr(ml_agent, "meta", {}) or {}
        data_facts = meta.get("dataset_facts") or {}
        md_path = os.path.join(RESULTS_DIR, "results.md")
        lines = [
            "# Evaluation Results",
            "",
            "Generated by `python -m app.eval.run_eval "
            f"--mode {mode_now} --n-cases {len(cases)} --repeats {repeats}`.",
            "",
            "Method | Accuracy | Balanced acc. | PD recall | F1 | Consistency | Time | Steps | LLM calls | Tokens | Halluc. rate | Fallback rate",
            "---|---|---|---|---|---|---|---|---|---|---|---",
        ]
        for r in rows:
            lines.append(
                f"{r['method']} | {r['accuracy']} | {r['balanced_accuracy']} | {r['pd_recall']} | {r['f1']} "
                f"| {r['consistency']} | {r['execution_time_s']}s | {r['reasoning_steps']} "
                f"| {r['llm_calls']} | {r['tokens']} | {r['hallucination_rate']} | {r['fallback_rate']}"
            )
        lines.append("")
        lines.append(
            "`hallucination_rate` is the fraction of cases where the Critic found an "
            "ungrounded citation. `fallback_rate` is the fraction of runs where a "
            "deterministic fallback decided the answer instead of the LLM "
            "(1.0 under mock mode only when schema-invalid, and under real mode when "
            "the endpoint is unreachable or refuses)."
        )
        test_n = len(meta.get("test_subjects") or [])
        lines.append(
            f"Dataset: {meta.get('dataset', 'unknown')} "
            f"({data_facts.get('recordings', '?')} recordings, "
            f"{data_facts.get('subjects', '?')} subjects; source {meta.get('data_source', 'unknown')})."
        )
        if test_n:
            lines.append(
                f"Evaluation cases are drawn from held-out TEST subjects "
                "(models/meta.json); the ML model trained only on the remaining subjects, "
                f"with its decision threshold tuned on train subjects only ({meta.get('tuned_on', 'n/a')})."
            )
        lines.append(
            f"LLM mode: {mode_now} "
            + ("(`LLM_MODE=mock` returns deterministic canned reasoning, no API key needed)." if mode_now == "mock"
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
            fallback = [r["fallback_rate"] for r in rows]
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].bar(methods, acc); axes[0].set_title("Accuracy"); axes[0].set_ylim(0, 1)
            axes[0].tick_params(axis='x', rotation=45)
            axes[1].bar(methods, f1); axes[1].set_title("F1"); axes[1].set_ylim(0, 1)
            axes[1].tick_params(axis='x', rotation=45)
            axes[2].bar(methods, times); axes[2].set_title("Execution time (s)")
            axes[2].tick_params(axis='x', rotation=45)
            axes[3].bar(methods, fallback); axes[3].set_title("Fallback rate"); axes[3].set_ylim(0, 1)
            axes[3].tick_params(axis='x', rotation=45)
            fig.tight_layout()
            png_path = os.path.join(RESULTS_DIR, "charts.png")
            fig.savefig(png_path, dpi=120)
            plt.close(fig)
            # JSON for UI
            chart_json = {"methods": methods, "accuracy": acc, "f1": f1, "time_s": times,
                          "fallback_rate": fallback}
            with open(os.path.join(RESULTS_DIR, "charts.json"), "w", encoding="utf-8") as f:
                json.dump(chart_json, f)
        except Exception as e:  # pragma: no cover
            print("chart warning:", e)

        # interpretation.md - GENERATED from this run, never hand-written
        _write_interpretation(rows, mode_now, cases, repeats, meta, real_sample,
                              time.time() - started_at)

        # eval metadata for honesty checks / report regeneration
        with open(os.path.join(RESULTS_DIR, "eval_meta.json"), "w", encoding="utf-8") as f:
            json.dump({
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": mode_now,
                "n_cases": len(cases),
                "repeats": repeats,
                "subjects": sorted({c["subject"] for c in cases}),
                "dataset": meta.get("dataset"),
                "data_source": meta.get("data_source"),
                "dataset_facts": data_facts,
                "wall_s": round(time.time() - started_at, 2),
                "total_llm_calls": int(sum(r["llm_calls"] for r in rows)),
                "total_tokens": int(sum(r["tokens"] for r in rows)),
            }, f, indent=2)

        # real-mode sample: first non-fallback react_reflection answer
        sample_path = os.path.join(RESULTS_DIR, "real_sample.json")
        if real_sample is not None:
            with open(sample_path, "w", encoding="utf-8") as f:
                json.dump(real_sample, f, indent=2)
        elif os.path.exists(sample_path) and mode_now != "real":
            # stale sample from an older real run would be misleading next to mock output
            try:
                os.remove(sample_path)
            except OSError:
                pass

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
    finally:
        if mode in ("real", "mock"):
            settings.llm_mode = previous_mode
            os.environ["LLM_MODE"] = previous_mode

    return {"rows": rows, "cases": cases, "demo_candidates": candidates}


def _write_interpretation(
    rows: list[dict[str, Any]],
    mode: str,
    cases: list[dict],
    repeats: int,
    meta: dict[str, Any],
    real_sample: dict[str, Any] | None,
    wall_s: float,
) -> None:
    """Generate results/interpretation.md from the numbers actually produced."""
    facts = meta.get("dataset_facts") or {}
    by_acc = sorted(rows, key=lambda r: r["accuracy"], reverse=True)
    best, worst = by_acc[0], by_acc[-1]
    mean_hall = float(np.mean([r["hallucination_rate"] for r in rows])) if rows else 0.0
    mean_fb = float(np.mean([r["fallback_rate"] for r in rows])) if rows else 0.0
    zero_fb = [r["method"] for r in rows if r["fallback_rate"] == 0.0]
    full_fb = [r["method"] for r in rows if r["fallback_rate"] >= 1.0]
    perfect = [r["method"] for r in rows if r["accuracy"] >= 1.0]
    lines = [
        "# Interpretation of the evaluation",
        "",
        "This file is generated by `python -m app.eval.run_eval`; do not edit it by hand.",
        "",
        "## Run parameters",
        "",
        f"- LLM mode: **{mode}**"
        + (" (deterministic canned outputs; no API key, no network)" if mode == "mock"
           else " (live endpoint; outputs depend on the model and its availability)"),
        f"- Cases: **{len(cases)}** recordings from "
        f"**{len({c['subject'] for c in cases})}** subjects, **{repeats}** repeat(s) per method",
        f"- Dataset: **{meta.get('dataset', 'unknown')}** "
        f"({facts.get('recordings', '?')} recordings / {facts.get('subjects', '?')} subjects, "
        f"source: {meta.get('data_source', 'unknown')})",
        f"- Wall time: {wall_s:.1f}s",
        "",
        "## Results",
        "",
        "| Method | Accuracy | Balanced acc. | F1 | Consistency | Halluc. rate | Fallback rate |",
        "|--------|----------|---------------|----|-------------|--------------|---------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} "
            f"| {r['f1']:.3f} | {r['consistency']:.3f} | {r['hallucination_rate']:.3f} "
            f"| {r['fallback_rate']:.3f} |"
        )
    lines += [
        "",
        "## Observations (computed from this run)",
        "",
        f"- Highest accuracy: **{best['method']}** ({best['accuracy']:.3f}); "
        f"lowest: **{worst['method']}** ({worst['accuracy']:.3f}).",
        f"- Mean hallucination rate across methods: **{mean_hall:.3f}** "
        "(fraction of cases where the Critic found an ungrounded citation).",
        f"- Mean fallback rate across methods: **{mean_fb:.3f}** "
        "(fraction of runs where a deterministic fallback decided the answer).",
    ]
    if zero_fb:
        lines.append(f"- No fallbacks at all: {', '.join(zero_fb)}.")
    if full_fb:
        lines.append(
            f"- Always fell back: {', '.join(full_fb)} "
            + ("(expected: mock mode never returns schema-valid reasoning JSON)."
               if mode == "mock" else
               "(the LLM was unreachable for every call in this run - check "
               "`python scripts/check_llm.py`).")
        )
    if perfect:
        lines.append(
            f"- Perfect accuracy for: {', '.join(perfect)}. "
            "With few cases this can be luck; see the grouped cross-validation "
            "numbers in models/meta.json for the model's generalisation."
        )
    if mode == "mock":
        lines += [
            "",
            "## Honesty note",
            "",
            "Mock mode makes the *reasoning methods* deterministic and offline; their "
            "labels are canned outputs, so accuracy here measures the pipeline, not "
            "the LLM. ML-only numbers come from the real trained model. Rerun with "
            "`--mode real` for live-LLM numbers.",
        ]
    else:
        lines += [
            "",
            "## Honesty note",
            "",
            "Real mode: every non-fallback answer below came from the live endpoint; "
            "fallback_rate > 0 marks runs where the endpoint failed or refused and "
            "the deterministic path answered instead.",
        ]
    if real_sample is not None:
        lines += [
            "",
            "## Real-mode sample",
            "",
            f"- First non-fallback `react_reflection` answer: case `{real_sample['case_id']}` "
            f"-> **{real_sample['label']}** (confidence {real_sample['confidence']:.2f}), "
            f"captured {real_sample['captured_at']} (see `results/real_sample.json`).",
        ]
    elif mode == "real":
        lines += [
            "",
            "## Real-mode sample",
            "",
            "- None captured this run: every `react_reflection` answer came from the "
            "deterministic fallback (endpoint unavailable).",
        ]
    lines.append("")
    path = os.path.join(RESULTS_DIR, "interpretation.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _to_case(case_id: str, c: dict):
    from ..core.contract import Case
    return Case(case_id=case_id, subject_id=c["subject_id"], recording_id=c["recording_id"],
                llm_features=c.get("llm_features", {}), ranges=c.get("ranges", {}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reasoning-method evaluation")
    parser.add_argument("--mode", choices=["real", "mock"], default=None,
                        help="override LLM_MODE for this run (default: current setting)")
    parser.add_argument("--n-cases", type=int, default=20,
                        help="number of evaluation recordings (default: 20)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="repeats per method per case (default: 3)")
    args = parser.parse_args()
    out = run(mode=args.mode, n_cases=args.n_cases, repeats=args.repeats)
    print(f"evaluation complete: {len(out['rows'])} methods, {len(out['cases'])} cases")


if __name__ == "__main__":
    main()
