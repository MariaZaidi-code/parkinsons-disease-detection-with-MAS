"""Stacked ensemble: Logistic Regression, SVM, Random Forest, XGBoost."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

try:  # xgboost optional
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False


def build_ensemble() -> StackingClassifier:
    base = [
        ("lr", LogisticRegression(max_iter=1000)),
        ("svm", SVC(probability=True, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
    if _HAS_XGB:
        base.append(("xgb", XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss")))
    return StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=1000),
        passthrough=False,
    )


def predict_proba(ensemble, X: np.ndarray) -> np.ndarray:
    prob = ensemble.predict_proba(X)
    if prob.ndim == 1:
        return prob
    return prob[:, 1]
