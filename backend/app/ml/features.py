"""Data loading and feature engineering for Parkinson's voice screening.

Primary: UCI ID 470 "Parkinson's Disease Classification" (Sakar et al. 2018,
756 recordings / 252 subjects / 753 features + gender). Fallback: UCI ID 174
"Parkinsons" (Little et al. 2007, 195 recordings / 32 subjects / 23 features).

The active source is selected by the DATASET setting (one-line switch):
  DATASET=470 -> data/uci_470_pd_speech.csv   (primary)
  DATASET=174 -> data/uci_174_parkinsons.csv  (offline fallback)

Two views per dataset:
  ML view   - all features (selection happens inside CV folds only)
  LLM view  - ~15-20 interpretable baseline features, never hundreds of
              numbers in a prompt.

Both loaders normalise to one schema: name (recording id), subject_id,
status (0/1), optional gender, plus numeric feature columns. Subject-grouped
splits (StratifiedGroupKFold / LOSO) therefore work identically for either
source and there is no subject leakage.

Every number reported about the dataset comes from dataset_facts(), which
computes it from the loaded file - never from hard-coded constants.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import settings

# ---------------------------------------------------------------------------
# Per-dataset vocabulary
# ---------------------------------------------------------------------------

DATASET_META: dict[str, dict[str, str]] = {
    "470": {
        "file": "uci_470_pd_speech.csv",
        "name": "Parkinson's Disease Classification",
        "citation": "Sakar et al. 2018, UCI ID 470, CC BY 4.0",
        "id_column": "id",
        "target_column": "class",
    },
    "174": {
        "file": "uci_174_parkinsons.csv",
        "name": "Parkinsons (voice recordings)",
        "citation": "Little et al. 2007, UCI ID 174, CC BY 4.0",
        "id_column": "name",
        "target_column": "status",
    },
}

# Interpretable baseline features (LLM view) per dataset. Kept deliberately
# small: the diagnosis prompt must stay readable. Reference ranges are
# computed from the training split at load time, not hard-coded.
LLM_VIEW_FEATURES_470: list[str] = [
    # jitter (frequency perturbation)
    "locPctJitter",
    "locAbsJitter",
    "rapJitter",
    "ppq5Jitter",
    "ddpJitter",
    # shimmer (amplitude perturbation)
    "locShimmer",
    "locDbShimmer",
    "apq3Shimmer",
    "apq5Shimmer",
    "apq11Shimmer",
    "ddaShimmer",
    # harmonicity
    "meanAutoCorrHarmonicity",
    "meanNoiseToHarmHarmonicity",
    "meanHarmToNoiseHarmonicity",
    # nonlinear dynamics
    "RPDE",
    "DFA",
    "PPE",
    # intensity
    "minIntensity",
    "maxIntensity",
    "meanIntensity",
]

LLM_VIEW_FEATURES_174: list[str] = [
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

# Backwards-compatible alias; build_case()/ml_agent re-resolve per dataset.
LLM_VIEW_FEATURES: list[str] = LLM_VIEW_FEATURES_470


def active_dataset() -> str:
    ds = str(settings.dataset).strip()
    return ds if ds in DATASET_META else "470"


def llm_view_features(dataset: str | None = None) -> list[str]:
    ds = dataset or active_dataset()
    return list(LLM_VIEW_FEATURES_470 if ds == "470" else LLM_VIEW_FEATURES_174)


# Approximate healthy vs PD ranges observed across the dataset (computed at load).
_FEATURE_RANGES: dict[str, dict[str, list[float]]] = {}


def _data_path(dataset: str | None = None) -> str | None:
    ds = dataset or active_dataset()
    meta = DATASET_META[ds]
    path = os.path.join(settings.data_dir, meta["file"])
    if os.path.exists(path):
        return path
    # legacy 174 filename kept as an alias so older checkouts still run
    if ds == "174":
        legacy = os.path.join(settings.data_dir, "parkinsons.csv")
        if os.path.exists(legacy):
            return legacy
    return None


def _fetch_ucirepo(dataset: str | None = None) -> pd.DataFrame | None:
    ds = dataset or active_dataset()
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore

        repo_id = int(DATASET_META[ds]["citation"].split("UCI ID ")[1].split(",")[0])
        fetched = fetch_ucirepo(id=repo_id)
        X = fetched.data.features
        y = fetched.data.targets
        df = pd.concat([X, y], axis=1)
        return df
    except Exception:
        return None


def _read_470_csv(path: str) -> pd.DataFrame:
    """Read a 470 CSV in either shipped format.

    The raw UCI file has a two-row section header (read with header=1);
    files re-saved by pandas/ucimlrepo have a single header row. Detect
    which one we have instead of assuming.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        first = fh.readline()
    first_field = first.split(",")[0].strip().lower()
    if first_field == "id":
        return pd.read_csv(path)  # single header row
    return pd.read_csv(path, header=1)  # original two-row header


def _normalise_470(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise UCI 470 to the common schema (name/subject_id/status)."""
    if "id" not in raw.columns or ("class" not in raw.columns and "status" not in raw.columns):
        raise ValueError("uci_470_pd_speech.csv is missing id/class columns")
    df = raw.copy()
    df["id"] = df["id"].astype(int)
    # Three recordings per subject; occurrence index gives a stable recording id.
    occurrence = df.groupby("id", sort=False).cumcount()
    df["subject_id"] = "s" + df["id"].astype(str)
    df["name"] = df["subject_id"] + "_r" + occurrence.astype(str)
    target = "class" if "class" in df.columns else "status"
    df["status"] = df[target].astype(int)
    if target != "status":
        df = df.drop(columns=[target])
    # gender stays as metadata; it is excluded from the default ML feature set
    # (the evaluation compares with/without gender explicitly).
    return df


# ucimlrepo returns shortened/duplicated names for UCI 174 (e.g. "MDVP:Fo"
# twice instead of "MDVP:Fo(Hz)" / "MDVP:Jitter(Abs)"); pandas then suffixes
# the duplicates with ".1" on save. Map them back to the canonical names used
# by the original parkinsons.data file so both sources share one vocabulary.
_UCI174_CANONICAL = {
    "MDVP:Fo": "MDVP:Fo(Hz)",
    "MDVP:Fhi": "MDVP:Fhi(Hz)",
    "MDVP:Flo": "MDVP:Flo(Hz)",
    "MDVP:Jitter": "MDVP:Jitter(%)",
    "MDVP:Jitter.1": "MDVP:Jitter(Abs)",
    "MDVP:Shimmer.1": "MDVP:Shimmer(dB)",
}


def _normalise_174(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df.rename(columns={k: v for k, v in _UCI174_CANONICAL.items() if k in df.columns})
    if "name" not in df.columns:
        df["name"] = [f"rec_{i}" for i in range(len(df))]
    df["subject_id"] = (
        df["name"].astype(str).str.replace(r"_\d+$", "", regex=True)
    )
    if "status" not in df.columns:
        for c in ("class", "target", "label"):
            if c in df.columns:
                df["status"] = df[c]
                break
    return df


def _synthetic(dataset: str | None = None) -> pd.DataFrame:
    """Deterministic synthetic fallback so everything runs offline.

    Column vocabulary matches the active dataset so downstream code never
    silently mixes feature sets. Clearly flagged: never used when a real
    vendored CSV exists.
    """
    ds = dataset or active_dataset()
    rng = np.random.RandomState(42)
    if ds == "470":
        n = 120
        rows = []
        for i in range(n):
            pd_case = i % 2 == 0
            j = 1.6 if pd_case else 0.5
            s = 0.09 if pd_case else 0.04
            row = {
                "locPctJitter": rng.normal(0.6 * j, 0.1),
                "locAbsJitter": rng.normal(0.006 * j, 0.001),
                "rapJitter": rng.normal(0.3 * j, 0.05),
                "ppq5Jitter": rng.normal(0.3 * j, 0.05),
                "ddpJitter": rng.normal(0.9 * j, 0.15),
                "locShimmer": rng.normal(0.05 * s / 0.04, 0.01),
                "locDbShimmer": rng.normal(0.5 * j, 0.1),
                "apq3Shimmer": rng.normal(0.03 * s / 0.04, 0.005),
                "apq5Shimmer": rng.normal(0.04 * s / 0.04, 0.005),
                "apq11Shimmer": rng.normal(0.05 * s / 0.04, 0.008),
                "ddaShimmer": rng.normal(0.09 * s / 0.04, 0.015),
                "meanAutoCorrHarmonicity": rng.normal(0.90 if pd_case else 0.94, 0.02),
                "meanNoiseToHarmHarmonicity": rng.normal(0.12 if pd_case else 0.07, 0.02),
                "meanHarmToNoiseHarmonicity": rng.normal(7 if pd_case else 12, 2),
                "RPDE": rng.normal(0.56 if pd_case else 0.45, 0.05),
                "DFA": rng.normal(0.66 if pd_case else 0.72, 0.04),
                "PPE": rng.normal(0.22 if pd_case else 0.12, 0.03),
                "minIntensity": rng.normal(55 if pd_case else 58, 3),
                "maxIntensity": rng.normal(88 if pd_case else 92, 3),
                "meanIntensity": rng.normal(72 if pd_case else 76, 3),
                "gender": int(i % 2),
                "status": 1 if pd_case else 0,
                "name": f"s{i // 3}_r{i % 3}",
                "subject_id": f"s{i // 3}",
            }
            rows.append(row)
        return pd.DataFrame(rows)
    # 174 vocabulary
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


def load_data(dataset: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load the active dataset. Returns (normalised df, source description).

    Order: vendored local CSV (fast, offline, reproducible) -> UCI API ->
    deterministic synthetic fixture (flagged in the returned source string).
    """
    ds = dataset or active_dataset()
    path = _data_path(ds)
    if path is not None:
        if ds == "470":
            df = _normalise_470(_read_470_csv(path))
        else:
            raw = pd.read_csv(path)
            df = _normalise_174(raw)
        if len(df) > 0:
            return df, f"vendored UCI CSV ({os.path.relpath(path)})"
    fetched = _fetch_ucirepo(ds)
    if fetched is not None and len(fetched) > 0:
        df = _normalise_470(fetched) if ds == "470" else _normalise_174(fetched)
        return df, "UCI API"
    return _synthetic(ds), "SYNTHETIC FIXTURE (no dataset file found)"


def _target_column(df: pd.DataFrame) -> str:
    for c in ("status", "class", "target", "label", "diagnosis"):
        if c in df.columns:
            return c
    return df.columns[-1]


def prepare(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load + prepare. Returns {df, feature_cols, target_col, subject_col, X,
    y, subjects, recording_ids, ranges, dataset, source, facts}."""
    source = "provided"
    if df is None:
        df, source = load_data()
    df = df.reset_index(drop=True)
    dataset = active_dataset()
    target_col = _target_column(df)

    # Normalised loaders provide subject_id; synthesise as a last resort so
    # grouped splits always have real groups.
    if "subject_id" not in df.columns:
        if "name" in df.columns:
            derived = df["name"].astype(str).str.replace(r"_\d+$", "", regex=True)
            if 1 < derived.nunique() < len(df):
                df = df.copy()
                df["subject_id"] = derived
        if "subject_id" not in df.columns:
            df = df.copy()
            df["subject_id"] = [f"subj_{i // 3}" for i in range(len(df))]
    subject_col = "subject_id"

    y = (df[target_col].astype(float) > 0.5).astype(int).values

    # Feature columns: numeric except target / ids / gender (gender is a
    # metadata column; the evaluation adds it back for the with-gender run).
    drop_cols = {target_col, "name", "subject_id", "recording_id", "id", "gender"}
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in drop_cols]
    X = df[feature_cols].copy()
    X = X.fillna(X.median(numeric_only=True))
    subjects = df[subject_col].astype(str).values
    recording_ids = df.get(
        "name", pd.Series([f"rec_{i}" for i in range(len(df))])
    ).astype(str).values
    ranges = compute_ranges(X, y, feature_cols)
    _FEATURE_RANGES.clear()
    _FEATURE_RANGES.update(ranges)
    facts = dataset_facts(df, dataset=dataset, source=source, n_features=len(feature_cols))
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
        "dataset": dataset,
        "source": source,
        "facts": facts,
    }


def dataset_facts(
    df: pd.DataFrame,
    dataset: str | None = None,
    source: str = "",
    n_features: int | None = None,
) -> dict[str, Any]:
    """Compute dataset facts FROM THE FILE ITSELF. Nothing hard-coded.

    README, results and meta.json must read these values instead of
    repeating constants that can drift.
    """
    ds = dataset or active_dataset()
    meta = DATASET_META.get(ds, {})
    y = (df["status"].astype(float) > 0.5).astype(int) if "status" in df.columns else None
    subjects = df["subject_id"].astype(str) if "subject_id" in df.columns else pd.Series(["?"] * len(df))

    facts: dict[str, Any] = {
        "dataset": ds,
        "dataset_name": meta.get("name", "unknown"),
        "citation": meta.get("citation", ""),
        "source": source,
        "recordings": int(len(df)),
        "subjects": int(subjects.nunique()),
        "n_features": int(n_features) if n_features is not None else None,
    }
    if y is not None:
        counts = y.value_counts().to_dict()
        facts["recordings_pd"] = int(counts.get(1, 0))
        facts["recordings_healthy"] = int(counts.get(0, 0))
        # subject-level class: majority of that subject's recordings
        tmp = pd.DataFrame({"subject": subjects.values, "y": y.values})
        subj_label = tmp.groupby("subject")["y"].mean().round().astype(int)
        sc = subj_label.value_counts().to_dict()
        facts["subjects_pd"] = int(sc.get(1, 0))
        facts["subjects_healthy"] = int(sc.get(0, 0))
        facts["subjects_mixed"] = int(
            (tmp.groupby("subject")["y"].nunique() > 1).sum()
        )
        facts["class_balance_recording"] = {
            "pd": facts["recordings_pd"],
            "healthy": facts["recordings_healthy"],
        }
    if "gender" in df.columns:
        gc = df["gender"].value_counts().to_dict()
        facts["gender_counts"] = {str(k): int(v) for k, v in gc.items()}
    return facts


def compute_ranges(
    X: pd.DataFrame, y: np.ndarray, feature_cols: list[str]
) -> dict[str, dict[str, list[float]]]:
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
    view = llm_view_features()
    llm_features = {f: float(row[f]) for f in view if f in row.index}
    llm_ranges = {f: ranges[f] for f in view if f in ranges}
    return {
        "llm_features": llm_features,
        "ranges": llm_ranges,
        "ml_features": {f: float(row[f]) for f in feature_cols if f in row.index},
    }
