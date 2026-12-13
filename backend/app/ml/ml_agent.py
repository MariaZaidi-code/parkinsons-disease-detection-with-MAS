"""ML Agent: exposes contract tools.

get_features(case_id) -> llm features + ranges
run_ml_model(case_id) -> {probability, label, abstain} (abstains near 0.5)
get_feature_importance(case_id) -> [{feature, importance, value}]
find_similar_cases(case_id, k=3) -> [{case_id, label, distance}]  (training subjects only)
set_threshold(x) / get_threshold()
"""
from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..core.config import settings
from ..core.contract import MLResult
from ..core.shared_state import state
from .features import prepare, build_case, LLM_VIEW_FEATURES


MODELS_DIR = settings.models_dir


class _MLAgent:
    def __init__(self) -> None:
        self.threshold: float = 0.5
        self.abstain_margin: float = 0.05
        self._model = None
        self._feature_cols: list[str] = []
        self._df: pd.DataFrame | None = None
        self._X: pd.DataFrame | None = None
        self._y: np.ndarray | None = None
        self._subjects: np.ndarray | None = None
        self._recording_ids: np.ndarray | None = None
        self._ranges: dict = {}
        self._cases: dict[str, dict] = {}  # case_id -> {subject, recording, row_index, llm_features, ranges, ml_features, label}
        self._loaded = False
        self.meta: dict[str, Any] = {}
        self.tuned_threshold: float | None = None
        self.test_subjects: set[str] = set()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        prep = prepare()
        self._df = prep["df"]
        self._X = prep["X"]
        self._y = prep["y"]
        self._subjects = prep["subjects"]
        self._recording_ids = prep["recording_ids"]
        self._ranges = prep["ranges"]
        self._feature_cols = prep["feature_cols"]

        model_path = os.path.join(MODELS_DIR, "rf_best.pkl")
        if os.path.exists(model_path):
            try:
                self._model = joblib.load(model_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load model '{model_path}': {exc}. The pickle "
                    "was written with a different scikit-learn version than "
                    "the one installed. Install the version pinned in "
                    "backend/requirements.txt, or retrain with "
                    "`python -m app.ml.train`."
                ) from exc
        else:
            self._model = None

        # Train-time metadata (from app.ml.train): tuned threshold, ranges
        # computed on the train split only, and the held-out test subjects.
        meta_path = os.path.join(MODELS_DIR, "meta.json")
        self.meta = {}
        if os.path.exists(meta_path):
            try:
                import json

                with open(meta_path, "r", encoding="utf-8") as f:
                    self.meta = json.load(f)
            except Exception:
                self.meta = {}
        if isinstance(self.meta.get("ranges"), dict) and self.meta["ranges"]:
            self._ranges = self.meta["ranges"]
        try:
            self.tuned_threshold = float(self.meta.get("threshold")) if self.meta.get("threshold") is not None else None
        except (TypeError, ValueError):
            self.tuned_threshold = None
        if self.tuned_threshold is not None:
            self.threshold = self.tuned_threshold
        self.test_subjects = {str(s) for s in self.meta.get("test_subjects", [])}

        # Build case store (training subjects only for find_similar_cases).
        for i, (_, row) in enumerate(self._df.iterrows()):
            sid = str(self._subjects[i])
            rid = str(self._recording_ids[i])
            case_id = f"{sid}::{rid}"
            label = "PD" if int(self._y[i]) == 1 else "HEALTHY"
            self._cases[case_id] = {
                "subject_id": sid,
                "recording_id": rid,
                "row_index": i,
                "label": label,
                **build_case(row, self._feature_cols, self._ranges),
            }
        self._loaded = True

    # -- contract tools -------------------------------------------------
    def get_features(self, case_id: str) -> dict[str, Any]:
        self._ensure_loaded()
        c = self._cases.get(case_id)
        if c is None:
            return {"case_id": case_id, "llm_features": {}, "ranges": {}}
        return {
            "case_id": case_id,
            "subject_id": c["subject_id"],
            "recording_id": c["recording_id"],
            "llm_features": c["llm_features"],
            "ranges": c["ranges"],
        }

    def run_ml_model(self, case_id: str) -> MLResult:
        self._ensure_loaded()
        c = self._cases.get(case_id)
        if c is None or self._model is None:
            return MLResult(probability=0.5, label="HEALTHY", abstain=True)
        x = self._df.iloc[[c["row_index"]]][self._feature_cols]
        prob = float(self._model.predict_proba(x)[:, 1][0])
        label = "PD" if prob >= self.threshold else "HEALTHY"
        abstain = abs(prob - 0.5) <= self.abstain_margin
        return MLResult(probability=prob, label=label, abstain=abstain)

    def get_feature_importance(self, case_id: str) -> list[dict[str, Any]]:
        self._ensure_loaded()
        c = self._cases.get(case_id)
        out: list[dict[str, Any]] = []
        if c is None or self._model is None:
            return out
        try:
            clf = self._model.named_steps.get("clf", self._model)
            imp = getattr(clf, "feature_importances_", None)
            if imp is None:
                return out
            row = self._df.iloc[c["row_index"]]
            pairs = sorted(zip(self._feature_cols, imp, row[self._feature_cols].to_numpy(dtype=float)), key=lambda t: -t[1])
            for f, i, v in pairs[:10]:
                out.append({"feature": f, "importance": float(i), "value": float(v)})
        except Exception:
            pass
        return out

    def find_similar_cases(self, case_id: str, k: int = 3) -> list[dict[str, Any]]:
        """Return k most similar TRAINING subjects only (never the case itself's recording)."""
        self._ensure_loaded()
        c = self._cases.get(case_id)
        if c is None:
            return []
        target_subject = c["subject_id"]
        target_ml = c.get("ml_features", {})
        # candidates: different subjects, train subjects only (held-out test
        # subjects are excluded so retrieval never sees evaluation cases)
        by_subject: dict[str, list[dict]] = {}
        for cid, cc in self._cases.items():
            if cc["subject_id"] == target_subject:
                continue
            if cc["subject_id"] in self.test_subjects:
                continue
            by_subject.setdefault(cc["subject_id"], []).append(cc)
        # use first recording per subject as representative
        reps = [v[0] for v in by_subject.values()]
        if not reps:
            return []
        # feature vector over LLM view for distance
        feats = list(target_ml.keys()) if target_ml else LLM_VIEW_FEATURES
        def vec(cc):
            return np.array([float(cc.get("ml_features", {}).get(f, 0.0)) for f in feats], dtype=float)
        tv = vec(c)
        dists = []
        for cc in reps:
            dv = vec(cc)
            d = float(np.linalg.norm(tv - dv)) if tv.size else 0.0
            dists.append((d, cc.get("case_id", cc["subject_id"] + "::" + cc["recording_id"]), cc["label"]))
        dists.sort(key=lambda t: t[0])
        return [{"case_id": cid, "label": label, "distance": round(d, 4)} for d, cid, label in dists[:k]]

    def set_threshold(self, x: float) -> None:
        self.threshold = float(x)
        state.set("ml.threshold", self.threshold)

    def get_threshold(self) -> float:
        return self.threshold


ml_agent = _MLAgent()
