"""
scripts/make_demo_datasets.py → makes the demo files that simulate new data arriving over time

Usage (from the repo root, virtual environment active, after scripts/download_adult.py):
    python scripts/make_demo_datasets.py

It reads data/adult.csv and writes three files in data/demo/ (data/ is not pushed to Git):
    adult_batch1.csv  → 30,000 people picked at random: the "first data" (becomes model version 1)
    adult_update.csv  → all 48,842 people: "new people were added" (version 2, compared with version 1)
    adult_drift.csv   → everyone, but older and working longer hours: the population changed
                        (Agent QA detects the drift and the approval card shows a warning)

Each file is then uploaded like any new dataset:
    python scripts/upload_dataset.py data/demo/adult_batch1.csv
The bad file that must be stopped by Agent Data is made separately (Aya's part).
"""

from pathlib import Path                         # → file paths that work on Windows and Linux

import pandas as pd                              # → tables of data

ROOT = Path(__file__).resolve().parents[1]       # → repository root (scripts/ is one level below)
SOURCE = ROOT / "data" / "adult.csv"             # → the raw file written by download_adult.py
OUT = ROOT / "data" / "demo"                     # → where the demo files go
SEED = 42                                        # → same seed as dataset.yaml: the files are always the same
BATCH1_ROWS = 30_000                             # → size of the first batch
AGE_SHIFT = 8                                    # → drift file: everyone is 8 years older
HOURS_FACTOR = 1.15                              # → drift file: everyone works 15% more hours


def main() -> None:
    if not SOURCE.is_file():                     # → the source must exist first
        raise SystemExit(f"{SOURCE} not found: run python scripts/download_adult.py first")
    raw = pd.read_csv(SOURCE, keep_default_na=False)
    # → keep_default_na=False: the "?" and empty values stay exactly as they are (cleaning is Agent Data's job)
    OUT.mkdir(exist_ok=True)                     # → create data/demo/ if missing

    batch1 = raw.sample(n=BATCH1_ROWS, random_state=SEED)   # → 30,000 random people, always the same ones
    batch1.to_csv(OUT / "adult_batch1.csv", index=False)

    raw.to_csv(OUT / "adult_update.csv", index=False)       # → everyone: the first batch plus the new people

    drift = raw.copy()                                       # → never change the original table
    drift["age"] = (drift["age"] + AGE_SHIFT).clip(upper=90)
    # → older population; capped at 90 (the oldest age in the real data), so Agent Data keeps every row
    drift["hours_per_week"] = (drift["hours_per_week"] * HOURS_FACTOR).round().clip(1, 99).astype(int)
    # → longer working weeks; kept between 1 and 99, the limits Agent Data accepts
    drift.to_csv(OUT / "adult_drift.csv", index=False)

    for name in ("adult_batch1.csv", "adult_update.csv", "adult_drift.csv"):
        rows = sum(1 for _ in open(OUT / name, encoding="utf-8")) - 1   # → count the lines, minus the header
        print(f"{OUT / name}: {rows} rows")


if __name__ == "__main__":                       # → run main() only when the file is executed directly
    main()
