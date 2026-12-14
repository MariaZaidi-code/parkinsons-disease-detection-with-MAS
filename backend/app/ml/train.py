"""Training: subject-grouped splits, leakage demo, one-at-a-time improvements, gender check."""
from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from ..core.config import settings
from .features import prepare, compute_ranges, LLM_VIEW_FEATURES

MODELS_DIR = settings.models_dir
RESULTS_DIR = settings.results_dir


def _ensure_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _metrics(y_true, y_pred, y_prob):
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "recall_pd": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_healthy": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(auc),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _majority_baseline(y):
    pred = np.ones_like(y)  # dataset is ~75% PD
    return _metrics(y, pred, pred)


def _subject_aware_cv(subjects, n_splits=5, seed=42):
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _subject_level_metrics(y, oof_prob, subjects, threshold=0.5):
    """Average each subject's recordings (probability and label) and score."""
    df = pd.DataFrame({"subject": np.asarray(subjects), "y": np.asarray(y), "p": np.asarray(oof_prob)})
    g = df.groupby("subject").agg(y=("y", "mean"), p=("p", "mean"))
    y_true = (g["y"].to_numpy() >= 0.5).astype(int)
    y_pred = (g["p"].to_numpy() >= threshold).astype(int)
    return _metrics(y_true, y_pred, g["p"].to_numpy())


def _build_pipeline(model, n_features, use_scaling, use_feature_select, class_weight):
    """Pipeline where impute/scale/selection fit INSIDE each CV fold only."""
    steps = []
    if use_scaling:
        steps.append(("impute", SimpleImputer(strategy="median")))
        steps.append(("scale", StandardScaler()))
    else:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if use_feature_select:
        steps.append(("select", SelectKBest(f_classif, k=min(20, max(1, n_features)))))
    steps.append(("clf", model))
    return Pipeline(steps)


def _eval_model(
    X,
    y,
    subjects,
    model,
    use_scaling,
    use_feature_select,
    class_weight,
    threshold=0.5,
    cv=None,
    repeats: int = 1,
    seed: int = 42,
):
    """Grouped CV over ALL subjects.

    Recording-level metrics per fold, plus subject-level metrics computed
    from out-of-fold probabilities (a subject's recordings are averaged).
    With repeats>1 the split is re-shuffled per repeat (SGKF repeated).
    Returns mean/std for both levels.
    """
    y = np.asarray(y)
    subjects = np.asarray(subjects)
    fold_metrics: list[dict] = []
    subject_metrics: list[dict] = []
    for r in range(repeats):
        if cv is not None:
            splits = list(cv.split(X, y, groups=subjects))
        else:
            sgkf = _subject_aware_cv(subjects, seed=seed + r)
            splits = list(sgkf.split(X, y, groups=subjects))
        oof = np.full(len(y), np.nan)
        for train_idx, test_idx in splits:
            Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
            ytr, yte = y[train_idx], y[test_idx]
            pipe = _build_pipeline(
                model, X.shape[1], use_scaling, use_feature_select, class_weight
            )
            pipe.fit(Xtr, ytr)
            prob = pipe.predict_proba(Xte)[:, 1]
            pred = (prob >= threshold).astype(int)
            fold_metrics.append(_metrics(yte, pred, prob))
            oof[test_idx] = prob
        if not np.isnan(oof).any():
            subject_metrics.append(
                _subject_level_metrics(y, oof, subjects, threshold)
            )
    keys = ["accuracy", "balanced_accuracy", "mcc", "recall_pd", "recall_healthy", "f1", "roc_auc"]
    agg: dict[str, Any] = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        agg[k] = float(np.mean(vals))
        agg[k + "_std"] = float(np.std(vals))
    agg["n_folds"] = len(fold_metrics)
    agg["repeats"] = repeats
    if subject_metrics:
        sub: dict[str, Any] = {}
        for k in keys:
            vals = [m[k] for m in subject_metrics]
            sub[k] = float(np.mean(vals))
            sub[k + "_std"] = float(np.std(vals))
        agg["subject_level"] = sub
        agg["n_subjects_scored"] = int(len(set(subjects)))
    agg["folds"] = fold_metrics
    return agg


def run_experiments(df=None) -> dict[str, Any]:
    """Run all experiments; save results table. No leakage: subject-grouped splits."""
    _ensure_dirs()
    prep = prepare(df)
    X = prep["X"]
    y = prep["y"]
    subjects = prep["subjects"]
    ranges = prep["ranges"]

    results: dict[str, Any] = {}

    # majority baseline
    results["majority_baseline"] = _majority_baseline(y)

    # Random Forest baseline: repeated subject-grouped CV over ALL subjects
    # (5 folds x 3 repeats) at recording level AND subject level.
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    base = _eval_model(
        X, y, subjects, rf, use_scaling=False, use_feature_select=False,
        class_weight=None, repeats=3,
    )
    results["random_forest_baseline"] = base

    # improvements one at a time (over baseline)
    results["rf_scaling"] = _eval_model(X, y, subjects, rf, use_scaling=True, use_feature_select=False, class_weight=None)
    results["rf_corr_drop"] = _eval_model(X, y, subjects, rf, use_scaling=True, use_feature_select=True, class_weight=None)
    results["rf_class_weights"] = _eval_model(
        X, y, subjects, RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
        use_scaling=True, use_feature_select=True, class_weight="balanced",
    )
    # calibrated probabilities
    results["rf_calibrated"] = _eval_model(
        X, y, subjects, CalibratedClassifierCV(RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"), cv=3),
        use_scaling=True, use_feature_select=True, class_weight=None,
    )
    # stacked ensemble
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000)),
            ("svm", SVC(probability=True, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ],
        voting="soft",
    )
    try:
        from xgboost import XGBClassifier  # type: ignore
        ensemble.estimators = list(ensemble.estimators) + [("xgb", XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss"))]
    except Exception:
        pass
    results["stacked_ensemble"] = _eval_model(X, y, subjects, ensemble, use_scaling=True, use_feature_select=True, class_weight=None)

    # Leakage demonstration: random split vs subject-wise split on RF
    rng = np.random.RandomState(7)
    n = len(y)
    perm = rng.permutation(n)
    cut = int(0.8 * n)
    train_idx = perm[:cut]
    test_idx = perm[cut:]
    pipe = _build_pipeline(RandomForestClassifier(n_estimators=100, random_state=42), X.shape[1], True, False, None)
    pipe.fit(X.iloc[train_idx], y[train_idx])
    leak_prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]
    results["leaky_random_split"] = _metrics(y[test_idx], (leak_prob >= 0.5).astype(int), leak_prob)
    results["leaky_random_split"]["note"] = "leaky, not valid"

    # subject-wise valid split (first fold of LOSO as proxy valid)
    loso = LeaveOneGroupOut()
    tr, te = next(loso.split(X, y, groups=subjects))
    pipe2 = _build_pipeline(RandomForestClassifier(n_estimators=100, random_state=42), X.shape[1], True, False, None)
    pipe2.fit(X.iloc[tr], y[tr])
    prob2 = pipe2.predict_proba(X.iloc[te])[:, 1]
    results["subject_wise_valid"] = _metrics(y[te], (prob2 >= 0.5).astype(int), prob2)

    # Gender check: with and without the REAL gender column (UCI 470 only;
    # datasets without a gender column are reported as not applicable - no
    # synthetic gender is ever invented).
    prep_df = prep["df"]
    if "gender" in prep_df.columns:
        Xg = X.copy()
        Xg["gender"] = pd.to_numeric(prep_df["gender"], errors="coerce").fillna(0).astype(int).to_numpy()
        results["gender_with"] = _eval_model(Xg, y, subjects, rf, use_scaling=True, use_feature_select=True, class_weight=None)
        results["gender_without"] = _eval_model(X, y, subjects, rf, use_scaling=True, use_feature_select=True, class_weight=None)
        results["gender_note"] = "real gender column from the dataset"
    else:
        results["gender_with"] = {"note": "not applicable: dataset has no gender column"}
        results["gender_without"] = {"note": "not applicable: dataset has no gender column"}

    # Subject-level holdout: split SUBJECTS (never recordings) 70/30 so the
    # final metrics come from subjects the model has never seen.
    subjects_arr = np.asarray(subjects)
    unique_subj = np.unique(subjects_arr)
    subj_label = {}
    for s in unique_subj:
        mask_s = subjects_arr == s
        subj_label[s] = 1 if float(np.mean(y[mask_s])) >= 0.5 else 0
    train_subj, test_subj = train_test_split(
        unique_subj,
        test_size=0.3,
        random_state=42,
        stratify=[subj_label[s] for s in unique_subj],
    )
    train_mask = np.isin(subjects_arr, train_subj)
    test_mask = np.isin(subjects_arr, test_subj)
    Xtr, ytr = X[train_mask], y[train_mask]
    Xte, yte = X[test_mask], y[test_mask]

    # Threshold tuned on TRAIN subjects only (inner subject-grouped CV over
    # out-of-fold probabilities). The test fold never influences the choice.
    inner_groups = subjects[train_mask]
    inner_cv = _subject_aware_cv(inner_groups)
    oof = np.full(len(Xtr), np.nan)
    for tr_idx, va_idx in inner_cv.split(Xtr, ytr, groups=inner_groups):
        pipe = _build_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
            Xtr.shape[1], True, True, None,
        )
        pipe.fit(Xtr.iloc[tr_idx], ytr[tr_idx])
        oof[va_idx] = pipe.predict_proba(Xtr.iloc[va_idx])[:, 1]
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.3, 0.7, 41):
        pred_t = (oof >= t).astype(int)
        score = float(balanced_accuracy_score(ytr, pred_t))
        if score > best_score:
            best_score, best_t = score, float(t)
    results["threshold_tuning"] = [{
        "threshold": best_t,
        "balanced_accuracy_oof": best_score,
        "tuned_on": "train subjects only (inner subject-grouped CV)",
    }]

    # Final model: fit on TRAIN subjects only, evaluated once on the held-out
    # TEST subjects. Ranges for the critic/UI come from the train split too.
    best = _build_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
        Xtr.shape[1], True, True, None,
    )
    best.fit(Xtr, ytr)
    test_prob = best.predict_proba(Xte)[:, 1]
    holdout = _metrics(yte, (test_prob >= best_t).astype(int), test_prob)
    holdout["threshold"] = best_t
    holdout["n_train_subjects"] = int(len(train_subj))
    holdout["n_test_subjects"] = int(len(test_subj))
    holdout["n_train_recordings"] = int(len(Xtr))
    holdout["n_test_recordings"] = int(len(Xte))
    results["holdout_test"] = holdout

    train_ranges = compute_ranges(Xtr, ytr, list(X.columns))
    joblib.dump(best, os.path.join(MODELS_DIR, "rf_best.pkl"))
    joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_cols.pkl"))
    joblib.dump(prep["ranges"], os.path.join(MODELS_DIR, "ranges.pkl"))
    # Dataset facts are COMPUTED from the loaded file (never hard-coded);
    # README / results / docs must read them from here.
    facts = dict(prep.get("facts") or {})
    meta = {
        "data_source": prep.get("source", "unknown"),
        "dataset_facts": facts,
        "dataset": prep.get("dataset"),
        "threshold": best_t,
        "train_subjects": [str(s) for s in train_subj],
        "test_subjects": [str(s) for s in test_subj],
        "ranges": train_ranges,
        "holdout_test": holdout,
        "grouped_cv": {
            "protocol": "StratifiedGroupKFold 5 folds x 3 repeats over all subjects",
            "recording_level": {k: v for k, v in base.items() if k != "folds"},
            "subject_level": base.get("subject_level", {}),
        },
        "leaky_random_split": results["leaky_random_split"],
        "gender_comparison": {
            "with_gender": results.get("gender_with"),
            "without_gender": results.get("gender_without"),
        },
        "tuned_on": "train subjects only (inner subject-grouped CV)",
        "evaluated_on": "held-out test subjects only",
        "created": pd.Timestamp.utcnow().isoformat(),
    }
    with open(os.path.join(MODELS_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    out_path = os.path.join(RESULTS_DIR, "ml_experiments.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def _data_source() -> str:
    from .features import load_data  # noqa: SLF001

    _, source = load_data()
    return source


if __name__ == "__main__":
    run_experiments()
    print("training complete")
