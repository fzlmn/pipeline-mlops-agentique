"""
agents/common.py → small helpers shared by all agents.

Every agent imports from here instead of repeating the same setup code:
  - the dataset settings (dataset.yaml)
  - a MinIO client logged in with THAT agent's own account (limited rights)
  - a standard way to record a decision (traceability, shown in the IHM)
  - a standard error that stops the pipeline
"""

import os                                    # → read environment variables (the keys from .env)
import subprocess                            # → run "git" to get the current commit
from datetime import datetime, timezone      # → timestamps in UTC
from pathlib import Path                     # → build file paths that work on Windows and Linux

import boto3                                 # → the S3 client library, works with MinIO
import yaml                                  # → reads .yaml files
from botocore.config import Config           # → extra S3 client settings
from dotenv import load_dotenv               # → loads the .env file into environment variables

ROOT = Path(__file__).resolve().parents[1]
# → the repository's root folder (agents/ is one level below it)

load_dotenv(ROOT / ".env")
# → read .env once, so os.environ contains the MinIO keys and service URLs


class AgentError(Exception):
    """→ Raise this when an agent cannot do its job (bad data, failed validation...).
    The orchestrator catches it, stops the pipeline and sends a notification."""


def load_dataset_config() -> dict:
    """→ Return dataset.yaml as a Python dict (target column, sensitive column, ...)."""
    with open(ROOT / "dataset.yaml", encoding="utf-8") as f:   # → open the file as UTF-8 text
        return yaml.safe_load(f)                                 # → turn the YAML into a dict


def s3_client(account: str):
    """→ Return a MinIO client logged in with one account's keys.

    account: "data", "training", "qa", "release" (an agent) or "uploader".
    Each account only has the rights defined in infra/minio/policies/.
    """
    prefix = "UPLOADER" if account == "uploader" else f"AGENT_{account.upper()}"
    # → builds the name used in .env, e.g. "AGENT_DATA" for account="data"
    return boto3.client(
        "s3",                                                        # → we want the S3 API
        endpoint_url=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),  # → our MinIO, not Amazon
        aws_access_key_id=os.environ[f"{prefix}_ACCESS_KEY"],        # → this account's login
        aws_secret_access_key=os.environ[f"{prefix}_SECRET_KEY"],    # → this account's password
        region_name="us-east-1",                                     # → any region works with MinIO
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        # → MinIO expects addresses like http://host/bucket/key ("path style")
    )


def use_mlflow_account(account: str) -> None:
    """→ Make every following MLflow call use this agent's own MLflow login.

    account: "training", "qa" or "release" (Agent Data doesn't use MLflow).
    Call it at the start of the agent's run(), before any mlflow.* call.
    Each account only has the rights set in infra/mlflow/init_accounts.py.
    """
    os.environ["MLFLOW_TRACKING_USERNAME"] = f"agent-{account}"
    # → MLflow sends this username with each request (e.g. "agent-training")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ[f"MLFLOW_{account.upper()}_PASSWORD"]
    # → and this password, read from .env (e.g. MLFLOW_TRAINING_PASSWORD)


def split_s3_uri(uri: str) -> tuple[str, str]:
    """→ "s3://processed-data/a/b.parquet" becomes ("processed-data", "a/b.parquet")."""
    without_scheme = uri.removeprefix("s3://")          # → "processed-data/a/b.parquet"
    bucket, _, key = without_scheme.partition("/")      # → split at the first "/"
    return bucket, key


def now() -> str:
    """→ Current time in UTC, ISO format, e.g. "2026-12-07T10:22:41Z"."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def decision(agent: str, what: str, why: str) -> dict:
    """→ One traceable decision, e.g. decision("data", "removed 24 duplicate rows", "exact duplicates").
    Each agent returns a list of these under the key "decisions"; the IHM shows them."""
    return {"agent": agent, "at": now(), "decision": what, "reason": why}


def run_metadata() -> dict:
    """→ Code version and author, stored with every model (required: dataset, code, metrics, author)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],     # → ask git for the current commit id
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:                                    # → git missing or not a repo
        commit = "unknown"
    author = os.getenv("GITHUB_ACTOR") or os.getenv("USERNAME") or os.getenv("USER") or "unknown"
    # → in GitHub Actions: who triggered the run; on your PC: your Windows user name
    return {"git_commit": commit, "author": author}
