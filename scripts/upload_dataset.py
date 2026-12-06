"""
scripts/upload_dataset.py → drops a dataset file into the raw-data bucket

Usage:
    python scripts/upload_dataset.py data/adult.csv

Uses the "data-uploader" account, which can ONLY write to raw-data.
Later, this upload is what triggers the whole pipeline (MinIO webhook → GitHub Actions).
"""

import sys                                        # → read the file name given on the command line
from pathlib import Path                          # → file paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# → lets this script import agents.common when run from the repo root

from agents.common import s3_client               # → MinIO client with an account's own keys


def main() -> None:
    if len(sys.argv) != 2:                        # → exactly one argument expected
        sys.exit("Usage: python scripts/upload_dataset.py <path-to-csv>")
    path = Path(sys.argv[1])                      # → the file to upload
    if not path.is_file():
        sys.exit(f"File not found: {path}")
    s3 = s3_client("uploader")                    # → log in as data-uploader
    s3.upload_file(str(path), "raw-data", path.name)   # → copy the file to raw-data/<file name>
    print(f"Uploaded {path} to s3://raw-data/{path.name}")


if __name__ == "__main__":
    main()
