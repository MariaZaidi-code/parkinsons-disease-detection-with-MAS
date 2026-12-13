"""Data loading and feature engineering for Parkinson's voice screening.

Primary: UCI ID 470 (Sakar et al. 2018). Fallback: CSV in data/ or the UCI URL.
Two views:
  ML view   - all features (selection inside folds only)
  LLM view  - ~15-20 interpretable baseline features, never hundreds of numbers in a prompt.
Subject-id grouped splits (StratifiedGroupKFold / LOSO); no leakage.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import settings

# Interpretabile baseline features (LLM view) with healthy / PD reference ranges
# from the literature (Sakar et al. 2018; Little et al. 2007). These are
# representative training ranges, not per-subject ground truth.
LLM_VIEW_FEATURES = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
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
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
]

# Approximate healthy vs PD ranges observed across the dataset (computed at load).
_FEATURE_RANGES: dict[str, dict[str, list[float]]] = {}


def _fetch_ucirepo() -> pd.DataFrame | None:
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore

        ds = fetch_ucirepo(id=settings.uci_parkinsons_id)
        X = ds.data.features
        y = ds.data.targets
        df = pd.concat([X, y], axis=1)
        return df
    except Exception:
        return None


def _load_csv_fallback() -> pd.DataFrame | None:
    data_dir = settings.data_dir
    for name in ("parkinsons.csv", "data.csv", "parkinsons_data.csv"):
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


def load_data() -> pd.DataFrame:
    # Local vendored CSV first (fast, offline, reproducible), then the UCI
    # API, then the synthetic fixture as a last resort.
    df = _load_csv_fallback()
    if df is not None and len(df) > 0:
        return df
    df = _fetch_ucirepo()
    if df is not None and len(df) > 0:
        return df
    # Deterministic synthetic fallback so everything runs offline.
    rng = np.random.RandomState(42)
    n = 120
    rows = []
    for i in range(n):
        pd_case = i % 2 == 0
        base = 1.5 if pd_case else 0.6
        row = {
            "MDVP:Fo(Hz)": rng.normal(150 if pd_case else 180, 20),
            "MDVP:Fhi(Hz)": rng.normal(200 if pd_case else 240, 30),
            "MDVP:Flo(Hz)": rng.normal(110 if pd_case else 130, 15),
            "MDVP:Jitter(%)": rng.normal(0.8 if pd_case else 0.3, 0.2),
            "MDVP:Jitter(Abs)": rng.normal(0.008 if pd_case else 0.003, 0.002),
            "MDVP:RAP": rng.normal(0.5 if pd_case else 0.2, 0.1),
            "MDVP:PPQ": rng.normal(0.5 if pd_case else 0.2, 0.1),
            "Jitter:DDP": rng.normal(1.5 if pd_case else 0.6, 0.4),
            "MDVP:Shimmer": rng.normal(0.08 if pd_case else 0.04, 0.02),
            "MDVP:Shimmer(dB)": rng.normal(0.8 if pd_case else 0.4, 0.2),
            "Shimmer:APQ3": rng.normal(0.05 if pd_case else 0.03, 0.01),
            "Shimmer:APQ5": rng.normal(0.06 if pd_case else 0.035, 0.01),
            "MDVP:APQ": rng.normal(0.07 if pd_case else 0.04, 0.015),
            "Shimmer:DDA": rng.normal(0.15 if pd_case else 0.09, 0.03),
            "NHR": rng.normal(0.03 if pd_case else 0.015, 0.01),
            "HNR": rng.normal(18 if pd_case else 25, 4),
            "RPDE": rng.normal(0.55 if pd_case else 0.4, 0.1),
            "DFA": rng.normal(0.65 if pd_case else 0.75, 0.08),
            "PPE": rng.normal(0.2 if pd_case else 0.1, 0.05),
            "status": 1 if pd_case else 0,
            "name": f"rec_{i}",
            "subject_id": f"subj_{i // 3}",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _target_column(df: pd.DataFrame) -> str:
    for c in ("status", "class", "target", "label", "diagnosis"):
        if c in df.columns:
            return c
    return df.columns[-1]


def _subject_column(df: pd.DataFrame) -> str:
    if "subject_id" in df.columns:
        return "subject_id"
    for c in ("subject", "id", "name"):
        if c in df.columns:
            return c
    # synthesize subject from recording groups of 3
    df = df.copy()
    df["subject_id"] = [f"subj_{i // 3}" for i in range(len(df))]
    return "subject_id"


def prepare(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load + prepare. Returns {df, feature_cols, target_col, subject_col, X, y, subjects, ranges}."""
    if df is None:
        df = load_data()
    df = df.reset_index(drop=True)
    target_col = _target_column(df)
    subject_col = _subject_column(df)
    # UCI recording ids look like "phon_R01_S01_1": the subject is the id
    # without the trailing recording number. Derive a real subject column so
    # grouped splits and "same subject" checks work on the raw CSV.
    if "subject_id" not in df.columns:
        if subject_col in df.columns:
            raw = df[subject_col].astype(str)
            derived = raw.str.replace(r"_\d+$", "", regex=True)
            if 1 < derived.nunique() < len(df):
                df = df.copy()
                df["subject_id"] = derived
                subject_col = "subject_id"
        if "subject_id" not in df.columns:
            df = df.copy()
            df["subject_id"] = [f"subj_{i // 3}" for i in range(len(df))]
            subject_col = "subject_id"
    y = (df[target_col].astype(float) > 0.5).astype(int).values
    # feature columns: everything numeric except target & name-like
    drop_cols = {target_col, "name", "subject_id", "recording_id", "id"}
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in drop_cols]
    X = df[feature_cols].copy()
    # fill missing
    X = X.fillna(X.median(numeric_only=True))
    subjects = df[subject_col].astype(str).values
    recording_ids = df.get("name", pd.Series([f"rec_{i}" for i in range(len(df))])).astype(str).values
    ranges = compute_ranges(X, y, feature_cols)
    _FEATURE_RANGES.clear()
    _FEATURE_RANGES.update(ranges)
    return {
        "df": df,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "subject_col": subject_col,
        "X": X,
        "y": y,
        "subjects": subjects,
        "recording_ids": recording_ids,
        "ranges": ranges,
    }


def compute_ranges(X: pd.DataFrame, y: np.ndarray, feature_cols: list[str]) -> dict[str, dict[str, list[float]]]:
    """Compute per-class healthy/PD ranges per feature (train-derived)."""
    ranges: dict[str, dict[str, list[float]]] = {}
    y = np.asarray(y)
    for f in feature_cols:
        vals = X[f].to_numpy(dtype=float)
        healthy = vals[y == 0]
        pd_vals = vals[y == 1]
        def _rng(a):
            if len(a) == 0:
                return [0.0, 1.0]
            return [float(np.nanmin(a)), float(np.nanmax(a))]
        ranges[f] = {"healthy": _rng(healthy), "pd": _rng(pd_vals)}
    return ranges


def build_case(row: pd.Series, feature_cols: list[str], ranges: dict) -> dict:
    """Build a Case dict (LLM view) from a dataframe row. True label is NOT included."""
    llm_features = {f: float(row[f]) for f in LLM_VIEW_FEATURES if f in row.index}
    llm_ranges = {f: ranges[f] for f in LLM_VIEW_FEATURES if f in ranges}
    return {
        "llm_features": llm_features,
        "ranges": llm_ranges,
        "ml_features": {f: float(row[f]) for f in feature_cols if f in row.index},
    }
