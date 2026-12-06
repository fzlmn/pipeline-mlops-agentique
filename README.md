# Agentic MLOps Pipeline

Projet 4 (Cloud & IA): an MLOps pipeline run by four specialized agents. A new dataset dropped in MinIO starts the run; Agent Data cleans and versions it, Agent Training trains a scikit-learn model tracked in MLflow, Agent QA tests it, a declarative quality gate checks the results, a human approves in the web interface, and only then Agent Release deploys the model on Kubernetes.

**Team:** Aya Anam (data and ML agents) · Fatima Zahra Ait Lamine (infrastructure, orchestration, quality gate, release)

## Status

| Part | Status |
| --- | --- |
| MinIO (buckets, per-agent accounts), MLflow (login, per-agent accounts) | Ready (`docker-compose.yml`) |
| Contracts between agents | Ready (`contracts/`) |
| Agent Data, Training, QA | Fake versions in `agents/`, real code in progress |
| Orchestrator (LangGraph), quality gate engine, IHM, Agent Release, CI/CD | In progress |

## Folder structure

| Path | Owner | What it is |
| --- | --- | --- |
| `docker-compose.yml` | Fatima Zahra | Starts MinIO and MLflow, plus their one-time setups |
| `.env.example` | Fatima Zahra | Template of all passwords; copy to `.env` |
| `dataset.yaml` | Both | Everything specific to the dataset (columns, seed, model name) |
| `requirements.txt` | Both | Python libraries with fixed versions |
| `infra/minio/init.sh` | Fatima Zahra | Creates buckets, turns on versioning, creates one account per agent |
| `infra/minio/policies/*.json` | Fatima Zahra | What each account is allowed to do |
| `infra/mlflow/Dockerfile` | Fatima Zahra | Image of the MLflow server, with its login system |
| `infra/mlflow/basic_auth.ini` | Fatima Zahra | MLflow login settings: no rights unless given |
| `infra/mlflow/init_accounts.py` | Fatima Zahra | Creates the experiment, the model and one MLflow account per agent |
| `contracts/` | Both | The hand-off formats between agents (read `contracts/README.md` first) |
| `agents/common.py` | Fatima Zahra | Shared helpers: config, MinIO client per account, decisions, errors |
| `agents/data_agent.py` | Aya | Agent Data |
| `agents/training_agent.py` | Aya | Agent Training |
| `agents/qa_agent.py` | Aya | Agent QA |
| `agents/release_agent.py` | Fatima Zahra | Agent Release |
| `quality_gate/policy.yaml` | Fatima Zahra | The declarative quality gate rules |
| `orchestrator/` | Fatima Zahra | LangGraph pipeline (coming) |
| `ui/` | Fatima Zahra | Web interface: runs, decisions, approval button (coming) |
| `k8s/` | Fatima Zahra | Kubernetes manifests for the deployed model (coming) |
| `.github/workflows/` | Fatima Zahra | CI/CD workflow that triggers the pipeline (coming) |
| `scripts/` | Both | Helper scripts (download, upload, checks) |
| `docs/` | Both | Notes and screenshots for the report |

## Quick start (Windows, PowerShell, from the repo folder)

Requirements: Docker Desktop running, Python 3.11 or 3.12, Git.

```powershell
# 1. Passwords: copy the template, then open .env and replace every "change-me"
Copy-Item .env.example .env

# 2. Start MinIO + MLflow (the first time downloads and builds images)
docker compose up -d --build
docker compose ps -a                   # minio and mlflow "running", minio-init and mlflow-init "exited (0)"
docker compose logs minio-init         # must end with "MinIO setup done"
docker compose logs mlflow-init        # must end with "MLflow setup done"

# 3. Python environment
python -m venv .venv
.venv\Scripts\Activate.ps1             # if refused: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

# 4. Check everything, including that each agent's rights are limited
python scripts/check_setup.py          # must end with "All checks passed."

# 5. Get the dataset and drop it into MinIO
python scripts/download_adult.py
python scripts/upload_dataset.py data/adult.csv

# 6. See the hand-offs between agents (works without any server)
python scripts/try_contracts.py
```

| Service | Address | Login |
| --- | --- | --- |
| MinIO console | http://localhost:9001 | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` from `.env` |
| MinIO S3 API | http://localhost:9000 | each agent's keys from `.env` |
| MLflow | http://localhost:5000 | `MLFLOW_ADMIN_USER` / `MLFLOW_ADMIN_PASSWORD` from `.env`; each agent has its own account |

## About the MinIO image

MinIO stopped publishing its Docker images in 2026 (they were removed from Docker Hub, and quay.io refuses anonymous downloads). We use **Silo** (`pgsty/silo`), a maintained fork of MinIO that works as a drop-in replacement: same S3 API, same `MINIO_*` settings, same `mc` client, full admin console.

## How we work with Git

- Each of us commits her own work from her own account, often, with clear messages (our Git history is graded).
- Each of us works in her own files (see the Owner column), so conflicts stay rare.
- Before pushing: `git pull --rebase`, then `git push`.
- Never commit `.env` or files in `data/` (`.gitignore` already blocks them).
