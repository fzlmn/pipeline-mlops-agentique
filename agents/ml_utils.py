"""
agents/ml_utils.py → small helpers shared by Agent Training and Agent QA.

Both agents must see EXACTLY the same train/test split, so the split lives here, in one place:
the same data + the same seed always give the same rows in the test set.
"""

import hashlib
import io

import pandas as pd
from sklearn.model_selection import train_test_split

from agents.common import AgentError, split_s3_uri


def load_processed(s3, processed_uri: str, expected_hash: str | None = None) -> pd.DataFrame:
    """Download the clean Parquet file written by Agent Data and return it as a DataFrame.

    s3            → a client from s3_client("training") or s3_client("qa")
    expected_hash → the "sha256:..." from the state; if given, the file must match it
    """
    bucket, key = split_s3_uri(processed_uri)
    try:
        data = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as e:                                    # → missing file, no rights, MinIO down...
        raise AgentError(f"cannot read {processed_uri} ({e})")
    if expected_hash:
        actual = "sha256:" + hashlib.sha256(data).hexdigest()
        if actual != expected_hash:                           # → the file is not the one Agent Data hashed
            raise AgentError(f"{processed_uri} does not match dataset_hash "
                             f"(expected {expected_hash[:19]}..., got {actual[:19]}...)")
    return pd.read_parquet(io.BytesIO(data))


def feature_columns(cfg: dict) -> list[str]:
    """→ the input columns of the model, in a fixed order (numeric first, then categorical)."""
    return cfg["expected_columns"]["numeric"] + cfg["expected_columns"]["categorical"]


def split_data(df: pd.DataFrame, cfg: dict):
    """Return X_train, X_test, y_train, y_test, using test_size and random_seed from dataset.yaml.

    stratify keeps the same share of >50K people in train and test (the classes are unbalanced).
    """
    X = df[feature_columns(cfg)]
    y = df[cfg["target_column"]]
    return train_test_split(X, y, test_size=cfg["test_size"], random_state=cfg["random_seed"], stratify=y)