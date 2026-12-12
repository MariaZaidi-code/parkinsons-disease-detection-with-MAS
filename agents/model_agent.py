"""Agent 3: trains candidate classifiers and selects the best by F1."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .base import Agent, Message


class ModelAgent(Agent):
    def __init__(self, bus=None):
        super().__init__("model_agent", bus)
        self.model = None
        self.metrics: dict = {}
        self.feature_columns: list[str] = []

    def candidate_models(self):
        return {
            "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "logistic_regression": LogisticRegression(max_iter=1000),
            "svm": SVC(probability=True, kernel="rbf"),
        }

    def handle(self, message: Message):
        if message.msg_type == "train":
            return self.train(message.payload["X"], message.payload["y"],
                              message.payload["feature_columns"])
        raise ValueError(f"model_agent: unknown type '{message.msg_type}'")

    def train(self, X, y, feature_columns):
        self.feature_columns = list(feature_columns)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        results, best_name, best_model, best_score = {}, None, None, -1.0
        for name, model in self.candidate_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            results[name] = {
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "f1": round(float(f1_score(y_test, pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            }
            if results[name]["f1"] > best_score:
                best_name, best_model, best_score = name, model, results[name]["f1"]
        # Refit the winner on all data for prediction.
        best_model.fit(X, y)
        self.model, self.metrics = best_model, {
            "selected_model": best_name, "candidates": results,
        }
        return self.metrics
