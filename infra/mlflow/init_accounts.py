"""
infra/mlflow/init_accounts.py → one-time setup of MLflow's logins, run by the mlflow-init container

Creates the experiment and the registered model, then one MLflow account per agent that uses
MLflow, with only the rights that agent needs ("each agent only reaches its own tools"):
    agent-training → EDIT experiment (log runs, models)   EDIT model (new versions, alias "staging")
    agent-qa       → READ experiment                       READ model (load candidate and production)
    agent-release  → READ experiment                       EDIT model (alias "production" after deploying)
Agent Data doesn't use MLflow, so it has no MLflow account.
Any other account, and anyone without a login, sees nothing (basic_auth.ini: NO_PERMISSIONS).
Safe to run again: existing accounts get their password from .env again, rights are set again.
"""

import os                                             # → read the passwords passed by docker-compose
import sys                                            # → exit with an error code if MLflow never answers
import time                                           # → wait between connection attempts

import yaml                                           # → read dataset.yaml (experiment and model names)
from mlflow import MlflowClient                       # → create the experiment and the registered model
from mlflow.exceptions import MlflowException         # → the error MLflow raises (e.g. "already exists")
from mlflow.server import get_app_client              # → client for MLflow's accounts-and-rights API

TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]      # → http://mlflow:5000 inside Docker
# → the admin login (MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD) is read by MLflow itself

with open(os.getenv("DATASET_CONFIG", "/init/dataset.yaml"), encoding="utf-8") as f:
    cfg = yaml.safe_load(f)                           # → dataset.yaml, mounted read-only by docker-compose
EXPERIMENT = cfg["name"]                              # → "adult-income": all training runs go here
MODEL = cfg["model_name"]                             # → "adult-income-classifier": the registered model

ACCOUNTS = {  # → username: (variable holding its password, right on the experiment, right on the model)
    "agent-training": ("MLFLOW_TRAINING_PASSWORD", "EDIT", "EDIT"),
    "agent-qa": ("MLFLOW_QA_PASSWORD", "READ", "READ"),
    "agent-release": ("MLFLOW_RELEASE_PASSWORD", "READ", "EDIT"),
}


def wait_for_mlflow(client: MlflowClient) -> None:
    """→ Retry for up to 60 seconds until MLflow accepts the admin login."""
    for _ in range(30):
        try:
            client.search_experiments(max_results=1)  # → any small request that needs a valid login
            return
        except Exception:                             # → not ready yet: wait 2 seconds and retry
            time.sleep(2)
    sys.exit("MLflow did not answer or refused the admin login (check MLFLOW_ADMIN_* in .env)")


def ensure_experiment(client: MlflowClient) -> str:
    """→ Return the experiment's id, creating the experiment the first time."""
    experiment = client.get_experiment_by_name(EXPERIMENT)        # → None if it doesn't exist yet
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(EXPERIMENT)                   # → returns the new id


def ensure_model(client: MlflowClient) -> None:
    """→ Create the registered model the first time (the versions come later, from Agent Training)."""
    try:
        client.create_registered_model(MODEL)
    except MlflowException as err:
        if err.error_code != "RESOURCE_ALREADY_EXISTS":           # → "already exists" is fine
            raise


def ensure_account(auth, username: str, password: str) -> None:
    """→ Create the account, or reset its password to the one in .env if it already exists."""
    try:
        auth.create_user(username, password)
    except MlflowException as err:
        if err.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        auth.update_user_password(username, password)


def set_right(auth, username: str, resource_type: str, resource_id: str, permission: str) -> None:
    """→ Give the account exactly this right on one resource (replaces the old right on a re-run)."""
    try:
        auth.grant_user_permission(username, resource_type, resource_id, permission)
    except MlflowException as err:
        if err.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        auth.revoke_user_permission(username, resource_type, resource_id)     # → remove the old right
        auth.grant_user_permission(username, resource_type, resource_id, permission)   # → set the new one


def main() -> None:
    client = MlflowClient(tracking_uri=TRACKING_URI)              # → logged in as the admin
    wait_for_mlflow(client)
    experiment_id = ensure_experiment(client)
    ensure_model(client)

    auth = get_app_client("basic-auth", tracking_uri=TRACKING_URI)   # → accounts-and-rights API, as admin
    for username, (password_var, experiment_right, model_right) in ACCOUNTS.items():
        ensure_account(auth, username, os.environ[password_var])
        set_right(auth, username, "experiment", experiment_id, experiment_right)
        # → right on the experiment, found by its id
        set_right(auth, username, "registered_model", MODEL, model_right)
        # → right on the registered model, found by its name
        print(f"{username}: experiment {experiment_right}, model {model_right}")

    print(f"MLflow setup done: experiment '{EXPERIMENT}', model '{MODEL}', 3 agent accounts with limited rights.")
    # → this line in "docker compose logs mlflow-init" means everything worked


if __name__ == "__main__":
    main()
