"""Download a UCI Parkinson's dataset into backend/data/ under its true name.

Usage:
    python data/download_uci.py --dataset 470   # primary (default)
    python data/download_uci.py --dataset 174   # offline fallback
    python data/download_uci.py --dataset all

Strategies, in order (per the assignment's requirement):
  1. ucimlrepo            (if installed and the network is up)
  2. direct UCI URL       (static archive; correct per-dataset slug)
  3. clear error message  (what failed, what to install, where to put the file)

Outputs:
  470 -> backend/data/uci_470_pd_speech.csv   (Sakar et al. 2018, 756x755)
  174 -> backend/data/uci_174_parkinsons.csv  (Little et al. 2007, 195x24)

Both files are vendored in the repo; re-run this script only to refresh.
Note: UCI serves dataset 470 as a .rar inside a zip; extraction uses the
Windows built-in bsdtar (libarchive) or any `unrar`/`7z` on PATH.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "backend", "data")

TARGETS = {
    "470": {
        "file": "uci_470_pd_speech.csv",
        "name": "Parkinson's Disease Classification (Sakar et al. 2018)",
        "ucimlrepo_id": 470,
        "zip_url": "https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip",
        "member": "pd_speech_features.rar",  # inside the zip
        "csv_member": "pd_speech_features.csv",  # inside the rar
        "header": 1,  # two-row header in the source CSV
    },
    "174": {
        "file": "uci_174_parkinsons.csv",
        "name": "Parkinsons voice recordings (Little et al. 2007)",
        "ucimlrepo_id": 174,
        "data_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data",
        "zip_url": "https://archive.ics.uci.edu/static/public/174/parkinsons.zip",
        "member": "parkinsons.data",
        "header": 0,
    },
}


def _http_get(url: str, timeout: int = 60) -> bytes:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec
        return resp.read()


def _write_csv(text_or_bytes, path: str, header: int) -> None:
    import pandas as pd

    if isinstance(text_or_bytes, bytes):
        text_or_bytes = text_or_bytes.decode("utf-8", "ignore")
    from io import StringIO

    df = pd.read_csv(StringIO(text_or_bytes), header=header)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved {len(df)} rows x {len(df.columns)} cols -> {path}")


def _extract_rar(rar_bytes: bytes, wanted_member: str) -> bytes:
    """Extract one member from an in-memory RAR using bsdtar/unrar/7z."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rar_path = os.path.join(tmp, "archive.rar")
        with open(rar_path, "wb") as fh:
            fh.write(rar_bytes)
        # 1) bsdtar (Windows built-in tar is libarchive-based)
        bsdtar = shutil.which("tar")
        if bsdtar:
            try:
                subprocess.run(
                    [bsdtar, "-xf", rar_path, "-C", tmp],
                    check=True, capture_output=True, timeout=120,
                )
                out = os.path.join(tmp, wanted_member)
                if os.path.exists(out):
                    with open(out, "rb") as fh:
                        return fh.read()
            except Exception:
                pass
        # 2) unrar / 7z on PATH
        for tool, args in (
            ("unrar", ["x", "-o+", rar_path, tmp + os.sep]),
            ("7z", ["x", f"-o{tmp}", rar_path]),
        ):
            exe = shutil.which(tool)
            if not exe:
                continue
            try:
                subprocess.run(
                    [exe, *args], check=True, capture_output=True, timeout=120
                )
                out = os.path.join(tmp, wanted_member)
                if os.path.exists(out):
                    with open(out, "rb") as fh:
                        return fh.read()
            except Exception:
                continue
    raise RuntimeError(
        "could not extract the RAR archive: no working bsdtar/unrar/7z found. "
        "Install 7-Zip (https://www.7-zip.org) or run on Windows 10+ where "
        "`tar` ships with libarchive, then re-run this script."
    )


def download(dataset: str) -> str:
    spec = TARGETS[dataset]
    out_path = os.path.join(DATA_DIR, spec["file"])

    # 1) ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore

        ds = fetch_ucirepo(id=spec["ucimlrepo_id"])
        import pandas as pd

        parts = []
        # ids carries the recording name (174: phon_R01_S01_1) - without it
        # subject grouping is impossible, so merge it when present.
        ids = getattr(ds.data, "ids", None)
        if ids is not None and len(ids):
            parts.append(ids.reset_index(drop=True))
        parts.append(ds.data.features.reset_index(drop=True))
        parts.append(ds.data.targets.reset_index(drop=True))
        df = pd.concat(parts, axis=1)
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"[ucimlrepo] saved {len(df)} rows -> {out_path}")
        return out_path
    except Exception as exc:
        print(f"[ucimlrepo] failed ({exc}); trying direct URL...")

    # 2) direct URL
    try:
        if "data_url" in spec:  # plain text file (174)
            blob = _http_get(spec["data_url"])
            _write_csv(blob, out_path, spec["header"])
            return out_path
        # zip (470 ships a rar inside the zip; 174 zip holds the .data)
        blob = _http_get(spec["zip_url"])
        zf = zipfile.ZipFile(io.BytesIO(blob))
        member = spec["member"]
        payload = zf.read(member)
        if member.endswith(".rar"):
            payload = _extract_rar(payload, spec["csv_member"])
            # Keep the ORIGINAL bytes (two-row section header) for provenance;
            # the loader detects the format either way.
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(out_path, "wb") as fh:
                fh.write(payload)
            rows = payload.count(b"\n")
            print(f"[direct URL] saved ~{rows} rows -> {out_path}")
        else:
            _write_csv(payload, out_path, spec["header"])
        return out_path
    except Exception as exc:
        print(f"[direct URL] failed: {exc}")

    # 3) clear error
    raise SystemExit(
        f"ERROR: could not download UCI dataset {dataset} ({spec['name']}).\n"
        f"  - check your network connection\n"
        f"  - optional: pip install ucimlrepo\n"
        f"  - or place the file manually at: {out_path}\n"
        f"  (the app keeps working offline as long as that file exists)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        choices=["470", "174", "all"],
        default="470",
        help="which UCI dataset to download (default: 470, the primary)",
    )
    args = ap.parse_args()
    keys = ["470", "174"] if args.dataset == "all" else [args.dataset]
    for k in keys:
        print(f"== dataset {k}: {TARGETS[k]['name']} ==")
        download(k)


if __name__ == "__main__":
    main()
