"""
scripts/make_bad_dataset.py → builds the "bad file" for demo run 3

Usage (from the repo root, after python scripts/download_adult.py):
    python scripts/make_bad_dataset.py

Reads  data/adult.csv  and writes  data/demo/adult_bad.csv  with two defects:
    1. the column "education_num" is REMOVED: this is what stops the run (Agent Data raises
       "columns missing from the raw file" and the run turns red at the Data step).
    2. the text "unknown" is written in 50 cells of the numeric column "age": Agent Data would
       drop those rows, so on its own it does NOT stop the run.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "adult.csv"
OUT = ROOT / "data" / "demo" / "adult_bad.csv"
ROWS = 5000
SEED = 42
DROPPED_COLUMN = "education_num"
TEXT_ROWS = 50


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"{SOURCE} not found. Run: python scripts/download_adult.py")
    df = pd.read_csv(SOURCE).sample(n=ROWS, random_state=SEED).reset_index(drop=True)
    df["age"] = df["age"].astype("object")
    df.loc[df.sample(n=TEXT_ROWS, random_state=SEED).index, "age"] = "unknown"
    df = df.drop(columns=[DROPPED_COLUMN])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, na_rep="?")
    print(f"Wrote {OUT} ({len(df)} rows, {df.shape[1]} columns)")
    print(f"  defect 1: column '{DROPPED_COLUMN}' removed (stops the run at Agent Data)")
    print(f"  defect 2: {TEXT_ROWS} cells of 'age' contain the text 'unknown'")


if __name__ == "__main__":
    main()
