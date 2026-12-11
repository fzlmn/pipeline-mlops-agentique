#!/bin/sh
# ============================================================================
# infra/minio/init.sh → one-time setup of MinIO, run by the minio-init container
# Creates the 3 buckets, turns on versioning, creates one account per agent and
# gives each account only the rights it needs ("each agent only reaches its own tools").
# Safe to run again: every step either skips or overwrites what already exists.
# ============================================================================

set -e
# → stop immediately if a command fails (so a broken setup is visible in the logs)

mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
# → register our server under the short name "local", logged in as admin

# --- 1. Buckets ---------------------------------------------------------------
mc mb --ignore-existing local/raw-data
# → raw-data: new datasets are dropped here; this bucket starts the pipeline
mc mb --ignore-existing local/processed-data
# → processed-data: clean datasets written by Agent Data
mc mb --ignore-existing local/mlflow-artifacts
# → mlflow-artifacts: models and run files stored by MLflow, plus release reports

mc version enable local/raw-data
# → keep every version of a file instead of overwriting it (dataset versioning)
mc version enable local/processed-data
# → same for clean datasets

# --- 2. Rights (policies) -----------------------------------------------------
for p in agent-data agent-training agent-qa agent-release data-uploader mlflow-server; do
  mc admin policy create local "$p" "/init/policies/$p.json"
done
# → load each JSON file from infra/minio/policies/ as a named policy (overwrites if it exists)

# --- 3. Accounts + attach their policy ---------------------------------------
add_user() {
  # → $1 = access key (login), $2 = secret key (password), $3 = policy name
  mc admin user add local "$1" "$2"
  # → create the account, or update its password if it already exists
  mc admin policy attach local "$3" --user "$1" || true
  # → give it its policy; "|| true" = don't fail if it was already attached on a previous run
}

add_user "$AGENT_DATA_ACCESS_KEY"     "$AGENT_DATA_SECRET_KEY"     agent-data
add_user "$AGENT_TRAINING_ACCESS_KEY" "$AGENT_TRAINING_SECRET_KEY" agent-training
add_user "$AGENT_QA_ACCESS_KEY"       "$AGENT_QA_SECRET_KEY"       agent-qa
add_user "$AGENT_RELEASE_ACCESS_KEY"  "$AGENT_RELEASE_SECRET_KEY"  agent-release
add_user "$UPLOADER_ACCESS_KEY"       "$UPLOADER_SECRET_KEY"       data-uploader
add_user "$MLFLOW_S3_ACCESS_KEY"      "$MLFLOW_S3_SECRET_KEY"      mlflow-server
# → one line per account, keys come from .env through docker-compose

# --- 4. Upload events: a new .csv in raw-data starts the pipeline (CI/CD trigger) ----------
# → the webhook target "PIPELINE" is defined in docker-compose.yml (MINIO_NOTIFY_WEBHOOK_*_PIPELINE).
#   Its id may appear in upper or lower case depending on the server version: try both.
#   A failure here only prints a warning: the rest of the platform keeps working without the trigger.
if mc event add local/raw-data arn:minio:sqs::PIPELINE:webhook --event put --suffix .csv --ignore-existing \
   || mc event add local/raw-data arn:minio:sqs::pipeline:webhook --event put --suffix .csv --ignore-existing; then
  echo "Upload event set: a new .csv in raw-data starts the pipeline."
else
  echo "WARNING: could not set the upload event; the CI/CD trigger is off (see docker compose logs minio)."
fi

echo "MinIO setup done: 3 buckets, 6 accounts with limited rights."
# → this line in "docker compose logs minio-init" means everything worked
