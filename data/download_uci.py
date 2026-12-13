"""Download the UCI Parkinson's dataset (ID 470) into backend/data/.

Usage:
    python data/download_uci.py

The app loads backend/data/parkinsons.csv first (see app.ml.features),
so this script writes exactly there. Strategies, in order:

1. ucimlrepo (if installed and the network is up)
2. direct fetch of the classic parkinsons.data file
3. the UCI static zip, extracted to parkinsons.csv

A vendored backend/data/parkinsons.csv is already committed; re-run this
script only to refresh it.
"""
from __future__ import annotations

import io
import os
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "backend", "data")
OUT_CSV = os.path.join(DATA_DIR, "parkinsons.csv")
UCI_ID = 470
UCI_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/470/parkinsons+disease+classification.zip"


def _save_text(text: str) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    rows = text.count("\n")
    print(f"saved ~{rows} rows to {OUT_CSV}")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore

        ds = fetch_ucirepo(id=UCI_ID)
        import pandas as pd

        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv(OUT_CSV, index=False)
        print(f"saved {len(df)} rows to {OUT_CSV}")
        return
    except Exception as exc:  # network or missing package
        print(f"ucimlrepo failed ({exc}); trying direct URL...")
    try:
        import urllib.request

        with urllib.request.urlopen(UCI_DATA_URL, timeout=30) as resp:  # nosec
            text = resp.read().decode("utf-8", errors="replace")
        if "MDVP:Fo(Hz)" in text:
            _save_text(text)
            return
        raise ValueError("unexpected content from direct URL")
    except Exception as exc:
        print(f"direct URL failed ({exc}); trying UCI zip...")
    try:
        import urllib.request

        dest = os.path.join(DATA_DIR, "uci_download.zip")
        urllib.request.urlretrieve(UCI_ZIP_URL, dest)  # nosec
        with zipfile.ZipFile(dest) as zf:
            member = next(
                (n for n in zf.namelist() if n.lower().endswith("parkinsons.data")),
                None,
            )
            if member is None:
                raise ValueError(f"parkinsons.data not found in zip: {zf.namelist()}")
            text = zf.read(member).decode("utf-8", errors="replace")
        os.remove(dest)
        _save_text(text)
    except Exception as exc:
        print(f"download failed ({exc}); app falls back to synthetic data.")


if __name__ == "__main__":
    main()
