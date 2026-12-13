<div align="center">

# Agentic MLOps Pipeline

**A machine learning pipeline run by four specialized AI agents, from raw data to a model served on Kubernetes, with least-privilege access, declarative quality gates and human approval before production.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?logo=langchain&logoColor=white)
![MinIO](https://img.shields.io/badge/MinIO%20S3-object%20storage-C72E49?logo=minio&logoColor=white)
<br/>
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-deployment-326CE5?logo=kubernetes&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-interface-FF4B4B?logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20development-orange)

[Overview](#overview) · [How it works](#how-it-works) · [Architecture](#architecture) · [Security](#security-model-least-privilege-per-agent) · [Quality gate](#declarative-quality-gate) · [Tech stack](#tech-stack) · [Getting started](#getting-started) · [Roadmap](#roadmap)

</div>

---

## Overview

Machine learning models lose accuracy as the data they see changes, so they must be retrained, tested and redeployed regularly. Done by hand, these steps are slow and error-prone. Fully automated, they can push a biased or weaker model to production without anyone noticing.

This project automates the whole lifecycle with a **multi-agent architecture**. Each step is owned by a specialized agent that has **its own role, its own tools and only the access rights it needs**. Promotion to production follows **explicit, declarative criteria** (the quality gate), and **a human approves** every release. Every decision an agent takes is logged with its reason, so each model in production can be traced back to the exact data, code and checks that produced it.

The project also answers a research question: **what does an agentic pipeline bring compared with a classic, script-based one?** Both versions run on the same data and are compared on time, traceability, error handling and human effort.

> **Status:** under active development (December 2026). The platform, the security model, the agent contracts, the quality gate and the LangGraph orchestrator are done; the agents, the interface, the CI/CD trigger and the Kubernetes release are being built. See the [roadmap](#roadmap).

## Key features

- **Event-driven:** uploading a new dataset to object storage triggers a run through CI/CD.
- **Four specialized agents:** Data, Training, QA and Release, orchestrated as a graph with a shared state.
- **Least privilege by design:** each agent has its own storage and tracking accounts, and a test suite proves every right.
- **Declarative quality gate:** promotion rules live in a YAML policy, not in code.
- **Human in the loop:** nothing reaches production without an explicit approval in the web interface.
- **Responsible AI checks:** fairness (Fairlearn), robustness and data drift (Evidently) are part of every run.
- **Full traceability:** datasets are versioned by hash, and each model records its dataset, Git commit, metrics and author.
- **Safe releases:** progressive deployment on Kubernetes with automatic rollback.

## How it works

```mermaid
flowchart LR
    A["New dataset<br/>uploaded to MinIO"] --> B["Agent Data<br/>validation, cleaning,<br/>versioning by hash"]
    B --> C["Agent Training<br/>reproducible scikit-learn<br/>pipeline, tracked in MLflow"]
    C --> D["Agent QA<br/>non-regression, robustness,<br/>fairness, drift"]
    D --> E{"Quality gate"}
    E -- "rule failed" --> X["Run stopped,<br/>team notified"]
    E -- "passed" --> F{"Human approval"}
    F -- "rejected" --> X
    F -- "approved" --> G["Agent Release<br/>image, progressive deployment,<br/>rollback if unhealthy"]
```

1. **Trigger.** A new file in the `raw-data` bucket sends an event that starts the pipeline through GitHub Actions.
2. **Agent Data** validates the file against the expected schema (Great Expectations), handles missing values, duplicates and anomalies, then stores the clean dataset in Parquet under its SHA-256 hash.
3. **Agent Training** trains a scikit-learn pipeline with a fixed seed and pinned dependencies, logs parameters and metrics in MLflow, and registers a new model version.
4. **Agent QA** compares the candidate with the model in production, runs the test suite, measures fairness across a sensitive attribute, tests robustness and detects data drift.
5. **Quality gate.** The QA report is checked against the rules in `quality_gate/policy.yaml`. A failed rule stops the run.
6. **Human approval.** The run pauses until someone approves or rejects it in the web interface, with every agent's decisions on screen.
7. **Agent Release** builds the model image, pushes it to the registry, rolls it out progressively on Kubernetes, rolls back if the new version is unhealthy, and writes a release report.

Any agent failure stops the pipeline and notifies the team.

## Architecture

```mermaid
flowchart TB
    USER(["Data producer"]) -- "upload" --> RAW

    subgraph STORAGE["Object storage (MinIO-compatible)"]
        RAW[("raw-data")]
        PROC[("processed-data")]
        ART[("mlflow-artifacts")]
    end

    RAW -- "bucket event" --> CI["GitHub Actions<br/>self-hosted runner"]
    CI --> ORCH["LangGraph orchestrator<br/>shared state + decision log"]

    subgraph AGENTS["Agents (each with its own credentials)"]
        DATA["Agent Data"]
        TRAIN["Agent Training"]
        QA["Agent QA"]
        REL["Agent Release"]
    end

    ORCH --> DATA & TRAIN & QA & REL
    ORCH --> GATE["Quality gate<br/>policy.yaml"]
    ORCH <--> UI["Streamlit interface<br/>runs, decisions, approval"]

    DATA -- "read" --> RAW
    DATA -- "write" --> PROC
    TRAIN -- "read" --> PROC
    TRAIN -- "log and register" --> MLF["MLflow<br/>tracking + model registry"]
    QA -- "load models" --> MLF
    MLF -- "stores models in" --> ART
    REL -- "download model" --> MLF
    REL -- "push image" --> REG["Container registry"]
    REL -- "rolling update" --> K8S["Kubernetes<br/>model API"]
    REG --> K8S
```

| Component | Role |
| --- | --- |
| Object storage | Three buckets with versioning: raw uploads, clean versioned datasets, model files |
| Orchestrator | Runs the agents in order, holds the shared state, stops on failure, waits for approval |
| MLflow | Experiment tracking and model registry, behind a login, storing its files in object storage |
| Quality gate | Evaluates the QA report against the declarative policy and returns `pass` or `reject` |
| Web interface | Tracks each run live, step by step, shows every agent's decisions and the QA results, and holds the approval button |
| Kubernetes | Serves the approved model behind an API, updated with rolling deployments |

## The agents

The agents communicate through one shared state. Each agent reads what it needs, returns only its own keys, and adds its decisions to the run log. The full contracts, with examples, are in [`contracts/`](contracts/README.md).

| Agent | Receives | Produces | Main tools |
| --- | --- | --- | --- |
| **Data** | The raw file that triggered the run | Clean Parquet dataset, its SHA-256 hash, a data quality report | pandas, Great Expectations |
| **Training** | The processed dataset | An MLflow run, metrics, a new registered model version | scikit-learn, MLflow |
| **QA** | The candidate model and the production model | A QA report: tests, metrics, fairness, robustness, drift | pytest, Fairlearn, Evidently |
| **Release** | The approved model version | The deployed image, rollout status, a release report | Docker, Kubernetes |

Every agent returns a list of decisions such as *"Removed 24 duplicate rows"* or *"Accuracy 0.86 ≥ production 0.85"*. Together they form an audit trail that the interface displays and the approver reads before deciding.

## Security model: least privilege per agent

Each agent can only reach its own tools. The platform enforces this with real credentials and permissions, not by convention.

| Agent | Object storage (MinIO) | Experiment tracking (MLflow) | Kubernetes |
| --- | --- | --- | --- |
| Data | Read `raw-data`, write `processed-data` | No access | No access |
| Training | Read `processed-data` | Log runs, register model versions | No access |
| QA | Read `processed-data` | Read only | No access |
| Release | Read model files, write release reports | Download models, promote a version to `production` | Deploys, **only after human approval** |

- **No deletion of history:** no agent can delete a training run in MLflow.
- **Authenticated tracking:** MLflow rejects every request without a valid login, and each agent has its own account.
- **Local-only services:** the storage and tracking services only accept connections from the host machine.
- **No secrets in Git:** credentials live in a local `.env` file, excluded from version control.

A test script, [`scripts/check_setup.py`](scripts/check_setup.py), tries every account against every resource and fails if any right is wider or narrower than intended:

<p align="center">
  <img src="docs/check-setup.png" alt="check_setup.py output: every account is allowed or denied exactly as expected" width="70%">
</p>

## Declarative quality gate

Promotion rules are data, not code. Changing a threshold means editing one YAML file, and every change is versioned in Git.

```yaml
rules:
  - id: not_worse_than_production
    field: accuracy_delta_vs_production   # candidate accuracy minus production accuracy
    operator: ">="
    threshold: 0
    on_fail: reject

  - id: fairness
    field: fairness.equalized_odds_difference
    operator: "<"
    threshold: 0.15
    on_fail: reject
```

| Rule | Condition | On failure |
| --- | --- | --- |
| Tests | No test of the QA suite fails | Reject |
| Non-regression | Accuracy at least equal to the production model's | Reject |
| Fairness | Equalized odds difference across `sex` below 0.15: the model's error rates are close for both groups | Reject |
| Demographic parity | Gap in positive predictions across `sex` below 0.1 | Warn the approver |
| Robustness | Accuracy drops by at most 0.03 with 5% noise on the numeric features | Reject |
| Drift | Fewer than 10% of the features drifted | Warn the approver |

A run that passes every rule still needs a human approval before release.

The policy is at version 2. Version 1 blocked on demographic parity below 0.1 and rejected the first model trained on real data. In Adult Income itself, 30.3% of men and 10.9% of women earn more than 50K, so every accurate model had a parity gap of 0.18 to 0.19. Version 2 blocks on equalized odds instead and keeps demographic parity as a warning for the approver. Every gate decision records the policy version it used.

## Traceability and reproducibility

- **Dataset versioning:** every clean dataset is stored under its SHA-256 hash, and bucket versioning keeps every uploaded file.
- **Model lineage:** each registered model records the dataset hash, the Git commit of the training code, its metrics and its author, in MLflow tags and in a `metadata.json` file stored in object storage.
- **Reproducible training:** fixed random seed, pinned library versions, and all dataset-specific settings in one file, [`dataset.yaml`](dataset.yaml).
- **Decision log:** every run keeps the ordered list of decisions taken by each agent, the gate result and the approval (who, when, comment).

## When does a run stop? The conditions

A run only reaches production if every condition below is met. Each one is checked by a different part of the pipeline, and a failed condition stops the run and notifies the team.

| Step | Condition | If it is not met |
| --- | --- | --- |
| Agent Data | The file exists in `raw-data` and is a readable CSV | Run **fails** at Data |
| Agent Data | Every column listed in `dataset.yaml` is present (extra columns are ignored) | Run **fails** at Data: `columns missing from the raw file` |
| Agent Data | At least one row is left after cleaning | Run **fails** at Data |
| Agent Data | The clean data passes every Great Expectations check (exact columns, no missing value, `age` 17–100, `hours_per_week` 1–99, target only 0 or 1) | Run **fails** at Data |
| Agent Training | The target has both classes, and the saved dataset matches its SHA-256 hash | Run **fails** at Training |
| Quality gate | No test of the QA suite fails | Run **rejected** |
| Quality gate | Accuracy is at least the production model's (skipped on the first run, when there is no production model) | Run **rejected** |
| Quality gate | Demographic parity difference across `sex` is below 0.1 | Run **rejected** |
| Quality gate | The robustness test passes | Run **rejected** |
| Quality gate | Fewer than 10% of the columns drifted | **Warning** shown to the approver, the run continues |
| Human approval | Someone approves in the interface | Run **rejected** if refused, nothing is deployed |
| Agent Release | The rollout completes and the API's `/health` reports the new version and `/predict` answers 0 or 1 | **Automatic rollback** to the previous version |

Some data problems are repaired instead of stopping the run. Agent Data records each repair in the decision log:

| Problem in the raw file | What Agent Data does |
| --- | --- |
| Exact duplicate rows | Removes them |
| Missing text value (`?`) | Replaces it with `Unknown` and keeps the row |
| Missing or non-numeric value in a number column, or a missing target | Drops the row, because a made-up number would distort the model |
| Impossible value (age outside 17–100, hours outside 1–99, education level outside 1–16, negative capital gain or loss) | Drops the row |
| Extra column | Ignores it |

This is why the demo's bad file has to **remove a column**: text written in a number column only costs a few rows and does not stop the run.

## Agentic vs classic pipeline

The same steps also run as a classic, non-agentic script on the same data. The two versions are compared on:

- **Time:** end-to-end duration of a run.
- **Traceability:** how much of each decision can be explained after the fact.
- **Error handling:** how each version reacts to bad data, a weaker model or a failed deployment.
- **Human effort:** the manual work each version needs.

The results will be published here and in the project report.

### The classic pipeline: `scripts/classic_pipeline.py`

One script runs **read → clean → train → deploy** in a row, with the same cleaning and model code as the agents (`agents.data_agent.clean` and `agents.training_agent`), so only the architecture differs. What it deliberately does not have:

| Agentic pipeline | Classic script |
| --- | --- |
| Four agents, each with its own account and limited rights | One script, one admin identity (your own `kubectl` login) |
| Great Expectations validation, QA, fairness, drift and robustness checks | Only the cleaning step's own checks |
| Declarative quality gate | None: a trained model is always deployed |
| Human approval before release | None |
| Decision log, MLflow tracking and model registry | Nothing is recorded, the model is only saved in a temporary folder |
| Smoke test and automatic rollback | None: a broken version stays deployed |
| Failure: stop, notification, red step in the interface | Failure: Python traceback in the terminal |

**How to run it** (from the repository folder, virtual environment active):

```powershell
python scripts/download_adult.py                                  # creates data/adult.csv

# Train only (no Docker or Kubernetes needed)
python scripts/classic_pipeline.py data/adult.csv --skip-deploy

# Full classic pipeline: train, build the image, push it, deploy
python scripts/classic_pipeline.py data/adult.csv
```

Example output of the training part on the full Adult file:

```text
cleaned: 48842 rows in, 48790 rows out
trained gradient_boosting: {'accuracy': 0.8704, 'f1': 0.7072, 'roc_auc': 0.9261}

Timings (seconds): read 0.1, clean 0.2, train 12.7, total 13.0
```

**Conditions to run it:** the CSV exists and has every column of `dataset.yaml`. Without `--skip-deploy` you also need Docker Desktop with Kubernetes on, the local registry started with `docker compose up -d`, and the cluster prepared once with `python scripts/setup_kubernetes.py`. If a condition is missing, the script crashes with a traceback and does nothing else.

### The bad file: `scripts/make_bad_dataset.py`

Builds `data/demo/adult_bad.csv` from `data/adult.csv` (5,000 random rows, fixed seed) with two defects:

1. **The column `education_num` is removed.** This is what stops the agentic run: Agent Data raises `columns missing from the raw file: ['education_num']`, the Data step turns red in the interface and the team is notified.
2. **The text `unknown` is written in 50 cells of `age`.** Agent Data treats them as missing numbers and drops those rows, so this defect alone would not stop the run. It shows a second kind of dirty data.

```powershell
python scripts/make_bad_dataset.py                                # writes data/demo/adult_bad.csv
python scripts/upload_dataset.py data/demo/adult_bad.csv          # agentic run: stops at Data
python scripts/classic_pipeline.py data/demo/adult_bad.csv --skip-deploy   # classic: traceback
```

The `data/` folder is not pushed to Git, so each team member regenerates the file with the script.

## Use case

The pipeline is demonstrated on the [UCI Adult Income](https://www.openml.org/d/1590) dataset (48,842 rows, 14 features): predict whether a person earns more than $50K a year, with `sex` as the sensitive attribute for the fairness checks. Nothing in the agents is tied to this dataset: everything specific to it lives in [`dataset.yaml`](dataset.yaml), so another tabular classification task only needs a new configuration.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Language | Python 3.12 |
| Machine learning | scikit-learn, pandas, NumPy, PyArrow |
| Orchestration | LangGraph |
| Experiment tracking and model registry | MLflow 3.18 (with authentication) |
| Object storage | MinIO-compatible S3 storage ([Silo](https://github.com/pgsty/silo), a maintained MinIO fork), boto3 |
| Data quality | Great Expectations |
| Model evaluation | pytest, Fairlearn, Evidently |
| Containers and deployment | Docker, Docker Compose, Kubernetes, container registry |
| CI/CD | GitHub Actions (self-hosted runner) |
| Interface | Streamlit |

## Project structure

```text
pipeline-mlops-agentique/
├── agents/                 # the four agents and their shared helpers
├── contracts/              # hand-off formats between agents, with full examples
├── quality_gate/           # declarative promotion policy
├── orchestrator/           # LangGraph pipeline
├── ui/                     # Streamlit interface: live run tracker, approval review, notifications
├── k8s/                    # Kubernetes manifests for the model API
├── infra/
│   ├── minio/              # buckets, versioning, per-agent accounts and policies
│   └── mlflow/             # MLflow image, authentication, per-agent accounts
├── .github/workflows/      # CI/CD trigger
├── scripts/                # setup checks, dataset download and upload, demo files,
│                           #   classic_pipeline.py (non-agentic baseline), make_bad_dataset.py
├── docs/                   # screenshots and report material
├── dataset.yaml            # everything specific to the dataset
├── docker-compose.yml      # local platform: object storage + MLflow
└── requirements.txt        # pinned Python dependencies
```

## Getting started

**Requirements:** Docker Desktop, Python 3.11 or 3.12, Git. The commands below are for Windows PowerShell.

```powershell
# 1. Clone the repository
git clone https://github.com/fzlmn/pipeline-mlops-agentique.git
cd pipeline-mlops-agentique

# 2. Create your secrets file, then replace every "change-me" (at least 12 characters each)
Copy-Item .env.example .env

# 3. Start the platform: object storage, MLflow, buckets and per-agent accounts
docker compose up -d --build

# 4. Install the Python dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 5. Verify the platform and every agent's rights
python scripts/check_setup.py          # ends with "All checks passed."

# 6. Load the dataset
python scripts/download_adult.py
python scripts/upload_dataset.py data/adult.csv

# 7. Run the automated tests (quality gate and pipeline)
python -m pytest

# 8. Run the pipeline: it stops at the human approval step, then deploys once approved
python -m orchestrator start --key adult.csv
python -m orchestrator list
python -m orchestrator approve <run_id> --by "Your Name"

# 9. Compare with the classic pipeline, and try the bad file (see "Agentic vs classic pipeline")
python scripts/classic_pipeline.py data/adult.csv --skip-deploy
python scripts/make_bad_dataset.py
python scripts/upload_dataset.py data/demo/adult_bad.csv     # the run stops at Agent Data
```

| Service | URL | Login |
| --- | --- | --- |
| Object storage console | http://localhost:9001 | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` |
| MLflow | http://localhost:5000 | `MLFLOW_ADMIN_USER` / `MLFLOW_ADMIN_PASSWORD` |

## Screenshots

<p align="center">
  <img src="docs/minio-buckets.png" alt="Object storage console with the three buckets" width="49%">
  <img src="docs/mlflow-home.png" alt="MLflow with the adult-income experiment" width="49%">
</p>

## Roadmap

- [x] Local platform: object storage with versioned buckets, MLflow with authentication
- [x] Least-privilege accounts for every agent, with an automated rights test
- [x] Agent contracts and shared state format
- [x] Declarative quality gate policy
- [x] Agent Data: validation, cleaning, versioning by hash
- [ ] Agent Training: reproducible training, MLflow logging, model registry
- [ ] Agent QA: non-regression, robustness, fairness, drift
- [x] Quality gate engine, with automated tests
- [x] LangGraph orchestrator with failure handling, notifications and a pause for human approval
- [x] Streamlit interface with human approval
- [x] Agent Release: image build, progressive deployment on Kubernetes, rollback
- [x] CI/CD trigger from the object storage event
- [x] Classic (non-agentic) pipeline script and bad-data demo file
- [ ] Agentic vs classic pipeline comparison

## Team

Built as Projet 4 "Concevoir le pipeline" of the Cloud & IA course (Pr. Mohammed Ameksa).

| Member | Contribution |
| --- | --- |
| **Fatima Zahra Ait Lamine** ([@fzlmn](https://github.com/fzlmn)) | Platform and security model, orchestration, quality gate, web interface, Agent Release, CI/CD |
| **Aya Anam** | Agents Data, Training and QA, agentic vs classic comparison |