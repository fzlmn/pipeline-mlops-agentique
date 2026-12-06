"""
agents/data_agent.py → Agent Data                              (owner: Aya)

READS from the shared state:
    trigger        → {"bucket": "raw-data", "key": "<file name>"}: the new raw file
RETURNS (only these keys, see contracts/README.md):
    processed_uri  → where the clean dataset was written, e.g. "s3://processed-data/adult-income/4be1f0c3a9d2/data.parquet"
    dataset_hash   → "sha256:<64 hex chars>" of the clean dataset (dataset versioning)
    row_count      → number of rows after cleaning
    data_report    → what was found and done (missing values, duplicates, anomalies, validation)
    decisions      → list of decision(...) explaining each choice (shown in the IHM)
MUST DO (statement): missing values, duplicates, anomalies; dataset versioned with a hash in MinIO.
RIGHTS: s3_client("data") → can read raw-data and write processed-data, nothing else.
ON FAILURE: raise AgentError("clear message") → the pipeline stops and notifies.

For now run() returns FAKE values in the exact final format, so the orchestrator can be
built and tested before the real code exists. Aya replaces the FAKE block.
"""

from agents.common import AgentError, decision, load_dataset_config  # → shared helpers (see common.py)


def run(state: dict) -> dict:
    cfg = load_dataset_config()                       # → target column, expected columns, ...
    raw_key = state["trigger"]["key"]                 # → name of the file that was just uploaded
    if not raw_key:                                   # → nothing to process: stop the pipeline
        raise AgentError("Agent Data: no raw file in the trigger")

    # TODO (Aya): replace this FAKE block with the real work, for example:
    #   1. s3 = s3_client("data") and download s3://raw-data/<raw_key> into a pandas DataFrame
    #   2. replace "?" by missing values, count missing values per column, decide how to fill or drop them
    #   3. remove duplicate rows, detect anomalies (e.g. age < 17 or hours_per_week > 99)
    #   4. turn the target into 0/1 (cfg["positive_label"] → 1)
    #   5. validate with Great Expectations against cfg["expected_columns"]; if it fails → raise AgentError
    #   6. save as Parquet, compute its sha256, upload to processed-data/<cfg["name"]>/<hash[:12]>/data.parquet
    #   7. add one decision(...) per choice you made
    fake_hash = "sha256:" + "0" * 64                  # → placeholder hash
    return {
        "processed_uri": f"s3://processed-data/{cfg['name']}/{fake_hash[7:19]}/data.parquet",
        "dataset_hash": fake_hash,
        "row_count": 45175,
        "data_report": {
            "rows_in": 48842,                                      # → rows in the raw file
            "rows_out": 45175,                                     # → rows after cleaning
            "missing_values": {"workclass": 2799, "occupation": 2809, "native_country": 857},
            "duplicates_removed": 24,
            "anomalies_removed": 0,
            "validation": {"success": True, "checks_passed": 18, "checks_failed": 0},
        },
        "decisions": [
            decision("data", "FAKE: removed 24 duplicate rows", "exact duplicates add no information"),
            decision("data", "FAKE: dropped rows with missing workclass/occupation", "about 7% of rows, too few to impute safely"),
        ],
    }
