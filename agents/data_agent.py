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
RIGHTS: s3_client("data") → can read raw-data and write processed-data, nothing else.
ON FAILURE: raise AgentError("clear message") → the pipeline stops and notifies.

The work is split in small functions so each one can be tested alone:
    load_raw()   → read the raw CSV from MinIO
    clean()      → missing values, duplicates, anomalies, target 0/1  (no MinIO needed)
    validate()   → Great Expectations checks                           (no MinIO needed)
    save()       → Parquet + sha256 + upload to processed-data
    run()        → chains them and returns the contract fields
"""

import hashlib
import io

import pandas as pd

from agents.common import AgentError, decision, load_dataset_config, s3_client

# --- Anomaly rules: a row outside these limits is removed -------------------
# (kept as constants at the top so they are easy to find, explain and change)
AGE_MIN, AGE_MAX = 17, 100
HOURS_MIN, HOURS_MAX = 1, 99
EDUCATION_NUM_MIN, EDUCATION_NUM_MAX = 1, 16
UNKNOWN = "Unknown"          # → label used instead of a missing categorical value


# ============================================================================
# 1. Load
# ============================================================================
def load_raw(bucket: str, key: str) -> pd.DataFrame:
    """Download s3://<bucket>/<key> with Agent Data's own account and read it as a DataFrame."""
    s3 = s3_client("data")
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except Exception as e:                                   # → missing file, no rights, MinIO down...
        raise AgentError(f"Agent Data: cannot read s3://{bucket}/{key} ({e})")
    try:
        return pd.read_csv(io.BytesIO(obj["Body"].read()))
    except Exception as e:                                   # → not a CSV, empty file...
        raise AgentError(f"Agent Data: s3://{bucket}/{key} is not a readable CSV ({e})")


# ============================================================================
# 2. Clean
# ============================================================================
def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict, list]:
    """Return (clean DataFrame, report, decisions). Works on a copy, never touches the input."""
    target = cfg["target_column"]
    numeric = cfg["expected_columns"]["numeric"]
    categorical = cfg["expected_columns"]["categorical"]
    expected = set(numeric + categorical + [target])

    # The columns must be there before we can clean anything.
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise AgentError(f"Agent Data: columns missing from the raw file: {sorted(missing_cols)}")

    df = df[numeric + categorical + [target]].copy()         # → fixed column order, drops extra columns
    decisions = []
    rows_in = len(df)

    # --- text columns: remove stray spaces around the values -----------------
    for col in categorical + [target]:
        df[col] = df[col].astype("string").str.strip()

    # --- duplicates ----------------------------------------------------------
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = n_before - len(df)
    decisions.append(decision(
        "data", f"removed {duplicates_removed} duplicate rows",
        "exact duplicates add no information and can leak between train and test splits"))

    # --- missing values ------------------------------------------------------
    df[categorical] = df[categorical].replace("?", pd.NA)    # → this dataset writes "missing" as "?"
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")    # → non-numbers become missing
    df[target] = df[target].replace("?", pd.NA)

    missing_values = {c: int(n) for c, n in df.isna().sum().items() if n > 0}

    # target or numeric missing: cannot be filled honestly → drop those rows
    rows_unusable = df[[target] + numeric].isna().any(axis=1)
    n_unusable = int(rows_unusable.sum())
    if n_unusable:
        df = df[~rows_unusable].reset_index(drop=True)
        decisions.append(decision(
            "data", f"dropped {n_unusable} rows with a missing target or numeric value",
            "a missing target cannot be learned from and a made-up number would distort the model"))

    # categorical missing: keep the row, label it "Unknown"
    for col in categorical:
        n = int(df[col].isna().sum())
        if n:
            df[col] = df[col].fillna(UNKNOWN)
            decisions.append(decision(
                "data", f"filled {n} missing values in '{col}' with '{UNKNOWN}'",
                f"{n / len(df):.1%} of rows; keeping them avoids losing data and the model can "
                f"learn that 'unknown' is informative (dropping them could bias results)"))

    # --- anomalies -----------------------------------------------------------
    bad = (
        ~df["age"].between(AGE_MIN, AGE_MAX)
        | ~df["hours_per_week"].between(HOURS_MIN, HOURS_MAX)
        | ~df["education_num"].between(EDUCATION_NUM_MIN, EDUCATION_NUM_MAX)
        | (df["capital_gain"] < 0)
        | (df["capital_loss"] < 0)
    )
    anomalies_removed = int(bad.sum())
    if anomalies_removed:
        df = df[~bad].reset_index(drop=True)
    decisions.append(decision(
        "data",
        f"removed {anomalies_removed} rows with impossible values" if anomalies_removed
        else "checked for impossible values: none found",
        f"rules: age {AGE_MIN}-{AGE_MAX}, hours_per_week {HOURS_MIN}-{HOURS_MAX}, "
        f"education_num {EDUCATION_NUM_MIN}-{EDUCATION_NUM_MAX}, no negative capital gain/loss"))

    # --- target as 0/1 -------------------------------------------------------
    df[target] = (df[target] == cfg["positive_label"]).astype("int64")
    decisions.append(decision(
        "data", f"turned '{target}' into 0/1 ('{cfg['positive_label']}' = 1, everything else = 0)",
        "the model and the fairness metrics need a numeric target"))

    # --- types: plain Python types so the Parquet file is the same on every machine
    for col in numeric:
        df[col] = df[col].astype("int64")
    for col in categorical:
        df[col] = df[col].astype("object")

    report = {
        "rows_in": rows_in,
        "rows_out": len(df),
        "missing_values": missing_values,
        "duplicates_removed": duplicates_removed,
        "anomalies_removed": anomalies_removed,
    }
    return df, report, decisions


# ============================================================================
# 3. Validate (Great Expectations)
# ============================================================================
def validate(df: pd.DataFrame, cfg: dict) -> dict:
    """Run the Great Expectations checks. Return {"success", "checks_passed", "checks_failed", "failed"}."""
    import great_expectations as gx
    from great_expectations import expectations as gxe

    target = cfg["target_column"]
    numeric = cfg["expected_columns"]["numeric"]
    categorical = cfg["expected_columns"]["categorical"]
    all_cols = numeric + categorical + [target]

    checks = [("the file has exactly the expected columns",
               gxe.ExpectTableColumnsToMatchSet(column_set=all_cols, exact_match=True)),
              ("the file is not empty",
               gxe.ExpectTableRowCountToBeBetween(min_value=1))]
    for col in all_cols:
        checks.append((f"'{col}' has no missing value", gxe.ExpectColumnValuesToNotBeNull(column=col)))
    checks += [
        ("age is in the allowed range", gxe.ExpectColumnValuesToBeBetween(column="age", min_value=AGE_MIN, max_value=AGE_MAX)),
        ("hours_per_week is in the allowed range", gxe.ExpectColumnValuesToBeBetween(column="hours_per_week", min_value=HOURS_MIN, max_value=HOURS_MAX)),
        (f"'{target}' is only 0 or 1", gxe.ExpectColumnValuesToBeInSet(column=target, value_set=[0, 1])),
    ]

    context = gx.get_context(mode="ephemeral")              # → in memory, writes nothing to disk
    batch = (context.data_sources.add_pandas("clean_data")
             .add_dataframe_asset("clean")
             .add_batch_definition_whole_dataframe("whole")
             .get_batch(batch_parameters={"dataframe": df}))

    failed = [name for name, exp in checks if not batch.validate(exp).success]
    return {"success": not failed,
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "failed": failed}


# ============================================================================
# 4. Save
# ============================================================================
def save(df: pd.DataFrame, dataset_name: str) -> tuple[str, str]:
    """Write the clean data as Parquet, hash it, upload it. Return (processed_uri, dataset_hash)."""
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)                       # → needs pyarrow (already installed)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()                # → fingerprint of the exact bytes we upload
    key = f"{dataset_name}/{digest[:12]}/data.parquet"
    try:
        s3_client("data").put_object(Bucket="processed-data", Key=key, Body=data)
    except Exception as e:
        raise AgentError(f"Agent Data: cannot write s3://processed-data/{key} ({e})")
    return f"s3://processed-data/{key}", f"sha256:{digest}"


# ============================================================================
# 5. run(): the function the orchestrator calls
# ============================================================================
def run(state: dict) -> dict:
    cfg = load_dataset_config()
    raw_key = state["trigger"]["key"]
    if not raw_key:
        raise AgentError("Agent Data: no raw file in the trigger")
    bucket = state["trigger"].get("bucket", "raw-data")

    raw = load_raw(bucket, raw_key)
    df, report, decisions = clean(raw, cfg)
    if df.empty:
        raise AgentError("Agent Data: no rows left after cleaning")

    validation = validate(df, cfg)
    decisions.append(decision(
        "data",
        f"validated the clean data with Great Expectations: {validation['checks_passed']} checks passed, "
        f"{validation['checks_failed']} failed",
        "the data must match dataset.yaml before it can be used for training"))
    if not validation["success"]:
        raise AgentError(f"Agent Data: validation failed: {validation['failed']}")

    processed_uri, dataset_hash = save(df, cfg["name"])
    decisions.append(decision(
        "data", f"saved {len(df)} clean rows to {processed_uri}",
        f"versioned by content hash {dataset_hash[:19]}...: same data always gives the same hash"))

    report["validation"] = {k: validation[k] for k in ("success", "checks_passed", "checks_failed")}
    return {
        "processed_uri": processed_uri,
        "dataset_hash": dataset_hash,
        "row_count": len(df),
        "data_report": report,
        "decisions": decisions,
    }