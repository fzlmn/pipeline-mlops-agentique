# Agentic MLOps Pipeline

An MLOps pipeline run by four specialized AI agents. When a new dataset arrives in object storage, the agents check and version the data, train a scikit-learn model, test it, and deploy it on Kubernetes once it passes a declarative quality gate and a human approves it. The project also compares this agentic pipeline with a classic, non-agentic one.

*Projet 4 "Concevoir le pipeline", Cloud & IA course (Pr. Mohammed Ameksa).*

## How it works

```mermaid
flowchart LR
    A["New dataset<br/>uploaded to MinIO"] --> B["Agent Data<br/>quality checks, cleaning,<br/>versioning with a hash"]
    B --> C["Agent Training<br/>scikit-learn pipeline,<br/>tracked in MLflow"]
    C --> D["Agent QA<br/>non-regression, robustness,<br/>fairness, drift"]
    D --> E{"Quality gate"}
    E -- "rule failed" --> X["Run stopped,<br/>team notified"]
    E -- "passed" --> F{"Human approval"}
    F -- "rejected" --> X
    F -- "approved" --> G["Agent Release<br/>image, progressive deployment<br/>on Kubernetes, rollback"]
```

Uploading a dataset to the `raw-data` bucket triggers the pipeline through CI/CD (GitHub Actions). The agents share one state, and each agent adds its decisions to a log: what it did and why. The web interface shows each run, the agents' decisions and the approval button. If an agent fails, the pipeline stops and notifies the team.

## The agents

| Agent | Responsibility | Main tools |
| --- | --- | --- |
| Data | Detects missing values, duplicates and anomalies, cleans the data, stores a versioned copy identified by its hash | pandas, Great Expectations |
| Training | Trains a reproducible scikit-learn pipeline (fixed seed, pinned dependencies) and logs parameters, metrics and the model | scikit-learn, MLflow |
| QA | Compares the candidate with the model in production, tests robustness and fairness, measures data drift | pytest, Fairlearn, Evidently |
| Release | Builds and pushes the model image, deploys it progressively on Kubernetes, rolls back if unhealthy, writes a report | Docker, Kubernetes |

## Security: each agent only reaches its own tools

The platform enforces this rule; it does not rely on convention. Each agent has its own MinIO account and its own MLflow account, limited to what its job needs:

| Agent | Object storage (MinIO) | Experiment tracking (MLflow) |
| --- | --- | --- |
| Data | Read `raw-data`, write `processed-data` | No account |
| Training | Read `processed-data` | Log runs, register model versions |
| QA | Read `processed-data` | Read only |
| Release | Read model files, write deployment reports | Download models, promote a version to `production` |

Only Agent Release can change the Kubernetes cluster, and only after human approval. No agent can delete a training run, so the history stays complete. Secrets live in a local `.env` file that is never committed, MLflow refuses any request without a valid login, and the services only accept connections from the local machine.

`scripts/check_setup.py` tests every one of these rights:

![Result of check_setup.py: every account is allowed or denied as expected](docs/check-setup.png)

## Quality gate

The promotion rules are declared in [`quality_gate/policy.yaml`](quality_gate/policy.yaml), not in code, so a threshold can change without touching the pipeline.

| Rule | Condition | If it fails |
| --- | --- | --- |
| Tests | No pytest test fails | Run rejected |
| Non-regression | Accuracy at least equal to the production model's (skipped on the first run) | Run rejected |
| Fairness | Demographic parity difference across `sex` below 0.1 | Run rejected |
| Robustness | The robustness test passes | Run rejected |
| Drift | Fewer than 10% of the columns drifted | Warning shown to the approver |

A run that passes every rule still waits for a human to approve it.

## Traceability

Every processed dataset is stored in MinIO under its SHA-256 hash. Every model in the registry records the hash of its dataset, the Git commit of the code that trained it, its metrics and its author, in a `metadata.json` file stored in MinIO.

## Use case

The pipeline runs on the [UCI Adult Income](https://www.openml.org/d/1590) dataset (48,842 rows): predict whether a person earns more than 50K a year, with `sex` as the sensitive attribute for the fairness checks. Everything specific to the dataset lives in [`dataset.yaml`](dataset.yaml), so the same pipeline can serve another tabular classification task by editing only that file.

## Tech stack

| Component | Technology |
| --- | --- |
| Orchestration | LangGraph |
| Object storage, dataset versions, model files | Silo (`pgsty/silo`), a maintained fork of MinIO |
| Experiment tracking and model registry | MLflow 3.18 |
| Machine learning | scikit-learn |
| Data quality, drift, fairness, tests | Great Expectations, Evidently, Fairlearn, pytest |
| Deployment | Docker, Kubernetes |
| CI/CD | GitHub Actions |

MinIO stopped publishing its Docker images in 2026. Silo replaces it with the same S3 API and the same settings.

## Project status

| Part | Status |
| --- | --- |
| Platform: object storage, experiment tracking, per-agent accounts, rights checks | Done |
| Contracts between agents, quality gate rules | Done |
| Agents Data, Training and QA | In progress |
| Orchestrator, quality gate engine, web interface | Planned |
| Agent Release on Kubernetes, CI/CD trigger | Planned |
| Agentic vs non-agentic comparison | Planned |

## Repository structure

```text
├── agents/              the four agents and their shared helpers
├── contracts/           hand-off formats between agents, with examples
├── quality_gate/        declarative promotion rules
├── infra/               MinIO and MLflow setup: buckets, accounts, rights
├── orchestrator/        LangGraph pipeline (coming)
├── ui/                  web interface: runs, decisions, approval (coming)
├── k8s/                 Kubernetes manifests (coming)
├── .github/workflows/   CI/CD trigger (coming)
├── scripts/             setup check, dataset download and upload, demos
├── docs/                screenshots and report material
├── dataset.yaml         everything specific to the dataset
└── docker-compose.yml   starts MinIO and MLflow locally
```

## Getting started

Requirements: Docker Desktop, Python 3.11 or 3.12 and Git. The commands below are for Windows PowerShell, from the repository folder.

```powershell
Copy-Item .env.example .env          # then replace every "change-me" (at least 12 characters)
docker compose up -d --build         # starts MinIO and MLflow, creates the buckets and accounts
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py        # must end with "All checks passed."
python scripts/download_adult.py     # downloads the dataset into data/
python scripts/upload_dataset.py data/adult.csv
python scripts/try_contracts.py      # runs the agents in order and prints the shared state
```

| Service | Address |
| --- | --- |
| MinIO console | http://localhost:9001 |
| MLflow | http://localhost:5000 |

The logins are in your `.env`. What each agent receives, returns and may access is described in [`contracts/README.md`](contracts/README.md).

## Team

- **Aya Anam:** Agents Data, Training and QA, and the agentic vs non-agentic comparison.
- **Fatima Zahra Ait Lamine:** infrastructure, orchestration, quality gate, web interface, Agent Release and CI/CD.
