"""
scripts/check_setup.py → checks the platform works AND that each agent's rights are limited

Usage (after "docker compose up -d --build"):
    python scripts/check_setup.py

1. MinIO: for every account it tries to list each bucket. An allowed bucket must work, a
   forbidden one must be refused.
2. MLflow: it checks that MLflow answers, that a request without login is refused, and that
   each agent's MLflow account can read and change only what it should. To test "change", it
   sets a harmless tag named "setup_check" on the experiment and on the model.
Together they prove the statement's rule "each agent only reaches its own tools".
"""

import os                                         # → read the URLs and passwords loaded from .env
import sys
from pathlib import Path

import requests                                   # → simple HTTP calls to MLflow's REST API
from botocore.exceptions import ClientError       # → the error boto3 raises when MinIO refuses

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # → so "agents" can be imported
from agents.common import load_dataset_config, s3_client         # → dataset names, MinIO client per account

BUCKETS = ["raw-data", "processed-data", "mlflow-artifacts"]
EXPECTED = {                                       # → which buckets each account may list
    "data": {"raw-data", "processed-data"},
    "training": {"processed-data"},
    "qa": {"processed-data"},
    "release": {"mlflow-artifacts"},
    "uploader": {"raw-data"},
}

MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")   # → the MLflow server
MLFLOW_EXPECTED = {   # → account: (may change the experiment?, may change the model?)
    "training": (True, True),                      # → logs runs, registers versions
    "qa": (False, False),                          # → read only
    "release": (False, True),                      # → may set the "production" alias on the model
}


def can_list(account: str, bucket: str) -> bool:
    """→ True if this account is allowed to list the bucket, False if MinIO refuses."""
    try:
        s3_client(account).list_objects_v2(Bucket=bucket, MaxKeys=1)   # → ask for at most 1 object
        return True
    except ClientError as err:
        if err.response["Error"]["Code"] in ("AccessDenied", "403"):   # → refused = no right
            return False
        raise                                                          # → any other error is a real problem


def login(account: str | None) -> tuple[str, str] | None:
    """→ The (username, password) MLflow expects for an agent, or None for "no login"."""
    if account is None:
        return None
    return f"agent-{account}", os.environ[f"MLFLOW_{account.upper()}_PASSWORD"]


def mlflow_call(method: str, path: str, account: str | None, **kwargs) -> int:
    """→ Send one request to MLflow's REST API as this account and return the HTTP status code.
    200 = allowed, 401 = no valid login, 403 = logged in but not allowed."""
    response = requests.request(method, f"{MLFLOW}/api/2.0/mlflow/{path}",
                                auth=login(account), timeout=10, **kwargs)
    return response.status_code


def report(account: str, what: str, expected: bool, result: bool) -> int:
    """→ Print one line of the table and return 1 if the result is not the expected one."""
    status = "OK" if result == expected else "PROBLEM"
    print(f"{account:<10} {what:<26} {'allow' if expected else 'deny':<9} "
          f"{'allowed' if result else 'denied':<9} {status}")
    return status == "PROBLEM"


def check_mlflow() -> int:
    """→ Check MLflow's login and each agent's rights; return the number of problems."""
    try:
        healthy = requests.get(f"{MLFLOW}/health", timeout=5).status_code == 200   # → no login needed
    except requests.RequestException:
        healthy = False
    print(f"\nMLflow at {MLFLOW}: {'OK' if healthy else 'NOT REACHABLE'}")
    if not healthy:
        return 1

    cfg = load_dataset_config()
    experiment, model = cfg["name"], cfg["model_name"]        # → created by the mlflow-init container
    read_experiment = ("GET", "experiments/get-by-name")
    params = {"params": {"experiment_name": experiment}}

    print(f"\n{'account':<10} {'MLflow action':<26} {'expected':<9} {'result':<9}")
    problems = report("no login", "read experiment", False,
                      mlflow_call(*read_experiment, None, **params) == 200)   # → must be refused (401)

    response = requests.get(f"{MLFLOW}/api/2.0/mlflow/experiments/get-by-name",
                            auth=login("training"), timeout=10, **params)
    experiment_id = response.json().get("experiment", {}).get("experiment_id") if response.ok else None
    # → the experiment's id, needed to test changes on it

    for account, (may_change_experiment, may_change_model) in MLFLOW_EXPECTED.items():
        problems += report(account, "read experiment", True,
                           mlflow_call(*read_experiment, account, **params) == 200)
        problems += report(account, "change experiment", may_change_experiment,
                           mlflow_call("POST", "experiments/set-experiment-tag", account,
                                       json={"experiment_id": experiment_id,
                                             "key": "setup_check", "value": "ok"}) == 200)
        problems += report(account, "change model", may_change_model,
                           mlflow_call("POST", "registered-models/set-tag", account,
                                       json={"name": model, "key": "setup_check", "value": "ok"}) == 200)
    return problems


def main() -> None:
    problems = 0                                   # → counts unexpected results
    print(f"{'account':<10} {'bucket':<18} {'expected':<9} {'result':<9}")
    for account, allowed in EXPECTED.items():
        for bucket in BUCKETS:
            expected = bucket in allowed           # → should this account be allowed?
            result = can_list(account, bucket)     # → what MinIO actually answered
            status = "OK" if result == expected else "PROBLEM"
            problems += status == "PROBLEM"
            print(f"{account:<10} {bucket:<18} {'allow' if expected else 'deny':<9} "
                  f"{'allowed' if result else 'denied':<9} {status}")

    problems += check_mlflow()

    print("\nAll checks passed." if problems == 0 else f"\n{problems} problem(s) found.")
    sys.exit(1 if problems else 0)                 # → non-zero exit code = failure (useful in CI)


if __name__ == "__main__":
    main()
