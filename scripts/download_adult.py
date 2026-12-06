"""
scripts/download_adult.py → downloads the Adult Income dataset into data/adult.csv

Usage (from the repo root, virtual environment active):
    python scripts/download_adult.py

The file is kept "raw" on purpose (missing values written as "?", target as text ">50K" / "<=50K"):
cleaning it is Agent Data's job.
"""

from pathlib import Path                         # → file paths that work on Windows and Linux

import pandas as pd                              # → tables of data
from sklearn.datasets import fetch_openml        # → downloads public datasets from openml.org

ROOT = Path(__file__).resolve().parents[1]       # → repository root (scripts/ is one level below)
OUT = ROOT / "data" / "adult.csv"                # → where the CSV is written (data/ is not pushed to Git)


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """→ Rename columns to match dataset.yaml: "education-num" → "education_num", "class" → "income"."""
    frame = frame.rename(columns=lambda c: c.replace("-", "_"))   # → hyphens are awkward in Python code
    return frame.rename(columns={"class": "income"})             # → the target column name used everywhere


def main() -> None:
    print("Downloading Adult Income from openml.org ...")
    frame = fetch_openml(name="adult", version=2, as_frame=True).frame   # → about 48,842 rows, 15 columns
    frame = prepare(frame)                                               # → apply our column names
    OUT.parent.mkdir(exist_ok=True)                                      # → create data/ if missing
    frame.to_csv(OUT, index=False, na_rep="?")                           # → missing values written as "?"
    print(f"Saved {len(frame)} rows and {frame.shape[1]} columns to {OUT}")


if __name__ == "__main__":                       # → run main() only when the file is executed directly
    main()
