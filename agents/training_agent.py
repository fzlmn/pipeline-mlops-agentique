"""
agents/training_agent.py → Agent Training                      (owner: Aya)

READS from the shared state:
    processed_uri, dataset_hash   → the clean dataset written by Agent Data
RETURNS:
    mlflow_run_id  → id of the MLflow run that trained the model
    model_name     → name in the MLflow registry (dataset.yaml → model_name)
    model_version  → registry version number, as a string, e.g. "3"
    model_uri      → "models:/<model_name>/<model_version>"
    metrics        → {"accuracy": ..., "f1": ..., "roc_auc": ...} on the test split
    decisions      → list of decision(...)
MUST DO (statement): reproducible scikit-learn pipeline (fixed seed, pinned versions), MLflow logging.
ALSO REQUIRED (model registry metadata, statement 2.3): set these MLflow tags on the run:
    dataset_hash, processed_uri, git_commit, author   → use run_metadata() from common.py
    AND save the same values plus the metrics as "metadata.json" with mlflow.log_dict(...):
    MLflow stores that file in MinIO, so the registry in MinIO carries dataset, code, metrics
    and author (tags alone stay in MLflow's own database). Then give the new version the alias "staging".
RIGHTS: s3_client("training") → can read processed-data only. Models go to MLflow over HTTP
        (MLFLOW_TRACKING_URI in .env); MLflow stores them in MinIO itself.
        MLflow: call use_mlflow_account("training") first → account agent-training, which can
        log runs in the experiment cfg["name"] and add versions to the model cfg["model_name"].
ON FAILURE: raise AgentError("clear message").
"""

from agents.common import AgentError, decision, load_dataset_config  # → shared helpers


def run(state: dict) -> dict:
    cfg = load_dataset_config()                        # → model_name, random_seed, test_size, ...
    if not state.get("processed_uri"):                 # → Agent Data must have produced a dataset
        raise AgentError("Agent Training: no processed dataset in the state")

    # TODO (Aya): replace this FAKE block with the real work, for example:
    #   1. read the Parquet file from processed_uri with s3_client("training")
    #   2. split train/test with cfg["test_size"] and random_state=cfg["random_seed"]
    #   3. build a sklearn Pipeline (preprocessing + model), fit it
    #   4. use_mlflow_account("training"); mlflow.set_experiment(cfg["name"]); with mlflow.start_run(): log params,
    #      metrics, tags (dataset_hash, processed_uri, **run_metadata()), and
    #      mlflow.sklearn.log_model(..., registered_model_name=cfg["model_name"])
    #   5. mlflow.log_dict({"dataset_hash": ..., "processed_uri": ..., **run_metadata(), "metrics": metrics},
    #      "metadata.json")   → the metadata file, stored in MinIO by MLflow
    #   6. MlflowClient().set_registered_model_alias(cfg["model_name"], "staging", version)
    version = "1"                                      # → placeholder registry version
    return {
        "mlflow_run_id": "fake0000000000000000000000000000",
        "model_name": cfg["model_name"],
        "model_version": version,
        "model_uri": f"models:/{cfg['model_name']}/{version}",
        "metrics": {"accuracy": 0.853, "f1": 0.671, "roc_auc": 0.905},
        "decisions": [
            decision("training", "FAKE: trained a gradient boosting pipeline", "best F1 among 3 candidate models"),
        ],
    }
