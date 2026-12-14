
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
![Status](https://img.shields.io/badge/status-working%20end%20to%20end-brightgreen)
[![Tests](https://github.com/fzlmn/pipeline-mlops-agentique/actions/workflows/tests.yml/badge.svg)](https://github.com/fzlmn/pipeline-mlops-agentique/actions/workflows/tests.yml)

[Overview](#overview) · [How it works](#how-it-works) · [Architecture](#architecture) · [Security](#security-model-least-privilege-per-agent) · [Quality gate](#quality-gate) · [Demo results](#demo-results) · [Agentic vs classic](#agentic-vs-classic-pipeline) · [Getting started](#getting-started) · [Limitations](#limitations-and-future-work) · [Team](#team)

</div>

---

## Overview

Machine learning models lose accuracy as the data they see changes, so they must be retrained, tested and redeployed regularly. Done by hand, these steps are slow and error-prone. Fully automated, they can push a biased or weaker model to production without anyone noticing.

This project automates the whole lifecycle with a **multi-agent architecture**. Each step is owned by a specialized agent that has **its own role, its own tools and only the access rights it needs**. Promotion to production follows **explicit, declarative criteria** (the quality gate), and **a human approves** every release. Every decision an agent takes is logged with its reason, so each model in production can be traced back to the exact data, code and checks that produced it.

**Use case.** The pipeline is demonstrated on the [UCI Adult Income](https://www.openml.org/d/1590) dataset (48,842 rows, 14 features): predict whether a person earns more than $50K a year, with `sex` as the sensitive attribute for the fairness checks. Everything specific to the dataset (columns, target, sensitive attribute, model name, API example) lives in [`dataset.yaml`](dataset.yaml); only Agent Data's plausibility rules (age, hours worked, education level) are written for Adult Income, so another tabular classification task needs a new configuration and those rules adapted.

The project also answers a research question: **what does an agentic pipeline bring compared with a classic, script-based one?** Both versions run on the same data and are compared on time, traceability, error handling and human effort.

> **Status:** working end to end (December 2026). Uploading a dataset starts the pipeline through GitHub Actions; the four agents run, the quality gate and a human decide, and the approved model is served on Kubernetes. The [demo results](#demo-results) show a first deployment, a retraining after the data changed, bad data stopped at the first step and an automatic rollback. The [agentic vs classic comparison](#agentic-vs-classic-pipeline) is published below.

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

    RAW -- "bucket event" --> TRIG["Trigger relay"]
    TRIG -- "repository_dispatch" --> CI["GitHub Actions<br/>self-hosted runner"]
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
| Trigger relay | Receives the storage event for each uploaded CSV and starts the GitHub Actions workflow |
| Orchestrator | Runs the agents in order, holds the shared state, stops on failure, waits for approval |
| MLflow | Experiment tracking and model registry, behind a login, storing its files in object storage |
| Quality gate | Evaluates the QA report against the declarative policy and returns `pass` or `reject` |
| Web interface | Tracks each run live, step by step, shows every agent's decisions and the QA results, and holds the approval button |
| Container registry | Stores the model API images built by Agent Release |
| Kubernetes | Serves the approved model behind a FastAPI API (`/health`, `/predict`) on two pods, updated with rolling deployments |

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
- **Limited cluster account:** Agent Release logs in to Kubernetes with its own service account, restricted to the `adult-income` namespace ([`k8s/release-rbac.yaml`](k8s/release-rbac.yaml)).
- **Local-only services:** the storage and tracking services only accept connections from the host machine.
- **No secrets in Git:** credentials live in a local `.env` file, excluded from version control.

Two test scripts try every account against every resource and fail if any right is wider or narrower than intended: [`scripts/check_setup.py`](scripts/check_setup.py) for object storage and MLflow, [`scripts/setup_kubernetes.py`](scripts/setup_kubernetes.py) for the cluster.

<p align="center">
  <img src="docs/check-setup.png" alt="check_setup.py output: every account is allowed or denied exactly as expected" width="70%">
</p>
<p align="center">
  <img src="docs/silo-users.png" alt="One storage account per agent, each with its own policy" width="49%">
  <img src="docs/silo-policy-agent-data.png" alt="Agent Data's policy: read raw-data and processed-data, write only processed-data" width="49%">
</p>

## Quality gate

Promotion rules are data, not code. Changing a threshold means editing one YAML file, [`quality_gate/policy.yaml`](quality_gate/policy.yaml), and every change is versioned in Git.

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
| Non-regression | Accuracy at least equal to the production model's (skipped on the first run, when there is no production model) | Reject |
| Fairness | Equalized odds difference across `sex` below 0.15: the model's error rates are close for both groups | Reject |
| Demographic parity | Gap in positive predictions across `sex` below 0.1 | Warn the approver |
| Robustness | Accuracy drops by at most 0.03 with 5% noise on the numeric features | Reject |
| Drift | Fewer than 10% of the features drifted | Warn the approver |

A run that passes every rule still needs a human approval before release.

The policy is at version 2. Version 1 blocked on demographic parity below 0.1 and rejected the first model trained on real data. In Adult Income itself, 30.3% of men and 10.9% of women earn more than 50K, so every accurate model had a parity gap of 0.18 to 0.19. Version 2 blocks on equalized odds instead and keeps demographic parity as a warning for the approver. Every gate decision records the policy version it used.

## Human approval and web interface

The Streamlit interface is where a person follows the runs and decides what goes to production. It has three sections:

- **Overview:** a live tracker of the latest run (six steps, durations and latest events, refreshed every two seconds), the approval card when a run is waiting, the model in production and the recent runs.
- **Runs:** every run with its tracker and one tab each for the decision log, the data, the model and QA results, the gate decision, the release, the technical log and the full state.
- **Notifications:** every run that waits for approval, is deployed, rejected or failed, opened from the bell.

The approval card shows the candidate's scores next to the production model's, one card per check (tests, fairness, robustness, drift), the data summary, the lineage and the gate warnings. The approver must type their name and can add a comment. Approving starts Agent Release; rejecting ends the run with nothing deployed. Both are recorded in the decision log.

<p align="center">
  <img src="docs/run-in-progress.png" alt="The live tracker of a run in progress" width="49%">
  <img src="docs/notifications.png" alt="Every run event is notified and kept in the interface" width="49%">
</p>

## CI/CD

Uploading a CSV to `raw-data` is the only way data enters the pipeline, and it starts a run by itself: the storage sends an event to the trigger relay ([`infra/trigger/relay.py`](infra/trigger/relay.py)), which starts the GitHub Actions workflow with a `repository_dispatch` event.

- **Pipeline workflow** ([`.github/workflows/pipeline.yml`](.github/workflows/pipeline.yml)): started by the upload event or by hand from the Actions tab, never by a pull request. It runs on a self-hosted Windows runner, the PC that hosts the platform, one run at a time. The job runs Data, Training, QA and the quality gate, and ends when the run pauses for approval; it turns red if an agent failed or the gate rejected the model, and GitHub notifies by e-mail. Agent Release runs later, once the approval is given in the interface.
- **Tests workflow** ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)): runs the automated tests (quality gate, orchestrator, Agent Release, trigger, interface) on a GitHub-hosted machine at every push to `main` and every pull request.

<p align="center">
  <img src="docs/silo-raw-data-event.png" alt="The raw-data bucket sends an event for every uploaded CSV" width="49%">
  <img src="docs/github-actions-runs.png" alt="GitHub Actions: one Pipeline run per uploaded file" width="49%">
</p>

## Failure handling

A run only reaches production if every condition below is met. Each one is checked by a different part of the pipeline, and a failed condition stops the run and notifies the team.

| Step | Condition | If it is not met |
| --- | --- | --- |
| Agent Data | The file exists in `raw-data` and is a readable CSV | Run **fails** at Data |
| Agent Data | Every column listed in `dataset.yaml` is present (extra columns are ignored) | Run **fails** at Data: `columns missing from the raw file` |
| Agent Data | At least one row is left after cleaning | Run **fails** at Data |
| Agent Data | The clean data passes every Great Expectations check (exact columns, no missing value, `age` 17–100, `hours_per_week` 1–99, target only 0 or 1) | Run **fails** at Data |
| Agent Training | The target has both classes, and the saved dataset matches its SHA-256 hash | Run **fails** at Training |
| Quality gate | Every rule of the [quality gate](#quality-gate) | Run **rejected**, or a **warning** shown to the approver for parity and drift |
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

## Traceability and reproducibility

- **Dataset versioning:** every clean dataset is stored under its SHA-256 hash, and bucket versioning keeps every uploaded file.
- **Model lineage:** each registered model records the dataset hash, the Git commit of the training code, its metrics and its author, in MLflow tags and in a `metadata.json` file stored in object storage.
- **Reproducible training:** fixed random seed, pinned library versions, and all dataset-specific settings in one file, [`dataset.yaml`](dataset.yaml).
- **Decision log:** every run keeps the ordered list of decisions taken by each agent, the gate result and the approval (who, when, comment).

<p align="center">
  <img src="docs/silo-processed-data-hashes.png" alt="One folder per dataset version, named after its hash" width="49%">
  <img src="docs/mlflow-run-details.png" alt="A training run with its parameters, scores and lineage tags" width="49%">
</p>
<p align="center">
  <img src="docs/mlflow-runs.png" alt="MLflow runs with their scores and registered versions" width="49%">
  <img src="docs/mlflow-model-v3-production.png" alt="Version 3 carries the production alias" width="49%">
</p>

## Demo results

Five runs on 13 December 2026, each started by uploading a file to `raw-data`. The demo files are cut from Adult Income by [`scripts/make_demo_datasets.py`](scripts/make_demo_datasets.py) and [`scripts/make_bad_dataset.py`](scripts/make_bad_dataset.py) to simulate data arriving over time.

| Run | File uploaded | What the pipeline did | Result |
| --- | --- | --- | --- |
| 1 | `adult_batch1.csv`: 30,000 people | The gate (policy v1) rejected the model: parity gap 0.189 (limit 0.1), accuracy drop under noise 0.021 (limit 0.02) | **Rejected**, nothing deployed. The analysis led to policy v2 |
| 2 | `adult_batch1.csv` again | Gate v2 passed, with a warning on the parity gap. Approved by a person | **Version 2 deployed**: accuracy 0.870, F1 0.709, ROC AUC 0.923 |
| 3 | `adult_drift.csv`: an older population working longer hours | Drift on 14% of the columns (warning). On the new population the new model beat production by 0.0025 accuracy. Approved | **Version 3 replaced version 2** with a rolling update, no downtime |
| 4 | `adult_bad.csv`: a column removed, text in a number column | Agent Data stopped the run: `columns missing from the raw file: ['education_num']` | **Failed at Data**, team notified, production untouched |
| 5 | `adult_drift.csv`, with a deliberately broken release | The new pods never became ready within 60 seconds | **Automatic rollback**, version 3 kept serving |

<p align="center">
  <img src="docs/gate-rejected.png" alt="Run 1: the quality gate rejects the model under policy v1" width="49%">
  <img src="docs/approval-card.png" alt="Run 2: the approval card with the scores, the checks and the parity warning" width="49%">
</p>
<p align="center">
  <img src="docs/run-deployed.png" alt="Run 2: all six steps done, version 2 deployed" width="49%">
  <img src="docs/approval-card-drift.png" alt="Run 3: drift and parity warnings, the new model compared with production" width="49%">
</p>
<p align="center">
  <img src="docs/bad-file-stopped.png" alt="Run 4: Agent Data stops the bad file" width="49%">
  <img src="docs/rollback.png" alt="Run 5: the broken version is rolled back automatically" width="49%">
</p>

**The model served on Kubernetes**

<p align="center">
  <img src="docs/api-predict.png" alt="The model API answers a prediction request" width="49%">
  <img src="docs/kubernetes-pods.png" alt="The deployment and its two pods on Kubernetes" width="49%">
</p>

## Agentic vs classic pipeline

To measure what the agentic architecture brings, the same steps also run as a classic, non-agentic script on the same data.

### The classic pipeline

[`scripts/classic_pipeline.py`](scripts/classic_pipeline.py) runs **read → clean → train → deploy** in a row, with the same cleaning and model code as the agents (`agents.data_agent.clean` and `agents.training_agent`), so only the architecture differs. It has no quality gate, no human approval, no tracking, no smoke test and no rollback, and it runs with one admin identity (your own `kubectl` login). The comparison table below details each difference.

### Comparison results

The comparison used the **same three files** as the demo: `adult_batch1.csv` (30,000 people), `adult_drift.csv` (48,842 people, an older population) and `adult_bad.csv` (defective file). The agentic pipeline was started by uploading each file to `raw-data` (demo of 13 December 2026). The classic script was run with `--skip-deploy`, so it does not replace the production model:

```bash
python scripts/classic_pipeline.py data/demo/adult_batch1.csv --skip-deploy
python scripts/classic_pipeline.py data/demo/adult_drift.csv --skip-deploy
python scripts/classic_pipeline.py data/demo/adult_bad.csv --skip-deploy
```

#### Measurements

| File | Agentic pipeline | Classic pipeline |
| --- | --- | --- |
| `adult_batch1.csv` (30,000 rows) | **3 min 11 s** before the approval (Data 16 s, Training 2 min 14 s, QA 41 s, gate 0 s) | **9.9 s** (read 0.1 s, clean 0.1 s, train 9.7 s). 29,980 rows kept |
| `adult_drift.csv` (48,842 rows) | **3 min 39 s** before the approval (Data 20 s, Training 2 min 11 s, QA 1 min 08 s) | **13.0 s** (read 0.1 s, clean 0.2 s, train 12.7 s). 48,790 rows kept |
| `adult_bad.csv` (column removed) | Stopped at Agent Data in **4 s**, team notified, production untouched | Immediate crash with a Python traceback: `AgentError: columns missing from the raw file: ['education_num']` |

| Model obtained | `adult_batch1.csv` | `adult_drift.csv` |
| --- | --- | --- |
| Agentic pipeline | accuracy 0.8702, F1 0.7086, ROC AUC 0.923 | accuracy 0.8699, F1 0.7052, ROC AUC 0.9264 |
| Classic pipeline | accuracy 0.8702, F1 0.7086, ROC AUC 0.923 | accuracy 0.8699, F1 0.7052, ROC AUC 0.9264 |

<p align="center">
  <img src="docs/classic-batch1.png" alt="Classic pipeline on adult_batch1: cleaning, training and timings" width="49%">
  <img src="docs/classic-drift.png" alt="Classic pipeline on adult_drift: cleaning, training and timings" width="49%">
</p>
<p align="center">
  <img src="docs/classic-bad-traceback.png" alt="Classic pipeline on adult_bad: Python traceback, no notification" width="70%">
</p>

#### Comparison table

| Criterion | Agentic pipeline | Classic pipeline |
| --- | --- | --- |
| **Run duration** | 3 min 11 s to 3 min 39 s before the approval | 9.9 s to 13.0 s |
| **Model quality** | Identical (same metrics, same cleaning and training code) | Identical |
| **Trigger** | Automatic: uploading the file to `raw-data` starts the run through GitHub Actions | Manual: the command must be run by hand for each file |
| **Defective file** | Stopped at Agent Data in 4 s, red step in the interface, notification, run kept in the history | Python traceback in the terminal, no notification, nothing kept |
| **Data drift** | Measured with Evidently (14% of the columns for `adult_drift`), warning shown to the approver | Not measured: the new file is treated like any other |
| **Weaker or unfair model** | Rejected by the quality gate (non-regression, fairness, robustness), nothing is deployed | No gate: a trained model is always deployed |
| **Failed deployment** | Smoke test, then automatic rollback (demo run 5: version 3 kept serving) | No check: a broken version stays deployed |
| **Traceability** | Shared state, decision log per agent, MLflow tracking, `metadata.json` (dataset, commit, metrics, author) | Terminal output only, model saved in a temporary folder |
| **Access rights** | 6 restricted accounts, only Agent Release can modify the cluster, and only after approval | One admin identity |
| **Human control** | Approval button before production | None |

#### Interpretation

**1. The classic pipeline is about 17 to 19 times faster, but it does much less.** It reads, cleans and trains (9.9 s and 13.0 s). The agentic pipeline takes 3 min 11 s and 3 min 39 s before the approval, because it adds Great Expectations validation, storing the dataset under its hash, MLflow tracking and registration, and the whole QA step (tests, comparison with production, fairness, robustness, drift). These minutes are not wasted: they buy the checks that make the model trustworthy. For a retraining that only happens from time to time, three automatic minutes before a human approval are negligible.

**2. Model quality is the same.** Both pipelines produce exactly the same metrics on the same data, because they reuse the same cleaning and training code. The agentic architecture does not improve the model itself. What it brings is **control**: knowing whether the model can go to production, and being able to prove it.

**3. Both detect the defective file, but not in the same way.** The classic script reuses Agent Data's cleaning function, so it also sees the missing column. The difference is what happens next: the agentic pipeline stops cleanly in 4 s, marks the step red, notifies the team and keeps a record of the run. The classic script crashes with a Python traceback in a terminal that nobody is necessarily watching, and nothing is kept. In a pipeline that starts automatically, this difference is decisive.

**4. The real risks are the ones the classic script does not cover.** It has no quality gate, so a weaker, unfair or noise-sensitive model would be deployed without anyone knowing. It has no smoke test and no rollback, so a broken version would stay in production. The agentic demo shows these protections at work: run 1 was rejected by the quality gate (parity gap 0.189 and accuracy drop 0.021 under noise), and run 5 was rolled back automatically. These behaviours of the classic script follow from its design (see the comparison table above) and were not tested on a real deployment, because the comparison uses `--skip-deploy`.

**5. Traceability and security.** For a model in production, the agentic pipeline makes it possible to find the dataset (hash), the commit, the metrics, the author and every agent decision. With the classic script, only what stayed on the terminal screen can be found. On access rights, a single admin identity can do everything in the classic script; in the agentic pipeline, each agent only reaches its own tools, and the cluster can only be modified after human approval.

**6. Limits of the comparison.**

- The timings were measured on **two different machines** (the agentic pipeline on Fatima's Windows PC with Docker Desktop, the classic script on Aya's Fedora PC): they give orders of magnitude, not an exact measure.
- Each file was run **only once** per pipeline.
- The agentic training time includes MLflow tracking and exchanges with object storage, which the classic script does not have.
- The classic script's behaviour with an unfair model or a failed deployment comes from its design and was not measured on a real deployment.

**Conclusion.** The classic pipeline wins on speed and simplicity, and is enough for a one-off experiment. As soon as a model must be retrained regularly and served in production, the agentic pipeline is preferable: it costs a few minutes of automatic computation and one approval click, and it brings quality and fairness checks, automatic rollback, limited rights and complete traceability.

## Getting started

**Requirements:** Docker Desktop with Kubernetes turned on (Settings → Kubernetes), Python 3.12, Git. The commands below are for Windows PowerShell, from the repository folder.

```powershell
# 1. Clone the repository
git clone https://github.com/fzlmn/pipeline-mlops-agentique.git
cd pipeline-mlops-agentique

# 2. Create your secrets file, then replace every "change-me" (at least 12 characters each)
Copy-Item .env.example .env

# 3. Start the platform: object storage, MLflow, image registry, trigger, buckets and per-agent accounts
docker compose up -d --build

# 4. Install the Python dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 5. Check every storage and MLflow account's rights
python scripts/check_setup.py          # ends with "All checks passed."

# 6. Prepare Kubernetes once: namespace, Agent Release's limited account, rights check
python scripts/setup_kubernetes.py     # ends with "All checks passed."

# 7. Run the automated tests
python -m pytest

# 8. Open the interface (keep this window open)
streamlit run ui/app.py
```

**Run the pipeline by hand.** In a second window (virtual environment active), load the dataset and start a run. It stops at the human approval step: approve it in the interface, or from the command line.

```powershell
python scripts/download_adult.py                       # creates data/adult.csv
python scripts/upload_dataset.py data/adult.csv        # puts it in the raw-data bucket
python -m orchestrator start --key adult.csv           # Data, Training, QA, quality gate, then waits
python -m orchestrator list                            # every run and its status
python -m orchestrator approve <run_id> --by "Your Name"
```

**Turn on the CI/CD trigger** (once), so that each upload starts a run by itself:

1. On GitHub, **Settings → Actions → Runners → New self-hosted runner**, choose Windows and follow the commands shown. Start the runner with `.\run.cmd` and keep its window open.
2. In **Settings → Secrets and variables → Actions → Variables**, add `PIPELINE_DIR` with the full path of your repository folder.
3. Create a fine-grained GitHub token for this repository only, with the permission **Contents: Read and write**. Put it in `.env` as `GITHUB_DISPATCH_TOKEN`, then restart the trigger with `docker compose up -d --build trigger`.

From then on, `python scripts/upload_dataset.py <file>` is enough: do not also start the run by hand.

| Service | URL | Login |
| --- | --- | --- |
| Web interface | [http://localhost:8501](http://localhost:8501) | None |
| Object storage console | [http://localhost:9001](http://localhost:9001) | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` |
| MLflow | [http://localhost:5000](http://localhost:5000) | `MLFLOW_ADMIN_USER` / `MLFLOW_ADMIN_PASSWORD` |
| Model API (after the first release) | [http://localhost:30080/docs](http://localhost:30080/docs) | None |

## Running the demos

The demo files are made from `data/adult.csv` (created by `python scripts/download_adult.py`) with a fixed seed, so every team member gets the same files. The `data/` folder is not pushed to Git.

```powershell
python scripts/make_demo_datasets.py    # data/demo/adult_batch1.csv, adult_update.csv, adult_drift.csv
python scripts/make_bad_dataset.py      # data/demo/adult_bad.csv
```

| Scenario | What to do | What to look at |
| --- | --- | --- |
| First deployment | `python scripts/upload_dataset.py data/demo/adult_batch1.csv`, then approve | The live tracker, the approval card, then `/health` on the model API |
| Retraining after drift | Upload `data/demo/adult_drift.csv`, then approve | The drift warning, the comparison with production, the rolling update |
| Bad data | Upload `data/demo/adult_bad.csv` | The run fails at Data and the team is notified; production is untouched |
| Automatic rollback | In `.env`, set `RELEASE_DEMO_BROKEN_VERSION=true` and `RELEASE_ROLLOUT_TIMEOUT=60s`, restart the interface, upload a file whose model passes the gate (for example `adult_drift.csv` again), then approve | The release rolls back and the previous version keeps serving. Put `.env` back to `false` and `120s` afterwards |
| Classic pipeline | `python scripts/classic_pipeline.py data/demo/adult_batch1.csv --skip-deploy` | The timings and the metrics, to compare with the agentic run |

**The classic script.** `--skip-deploy` stops after training, with no Docker or Kubernetes needed. Without it, the script also builds the image, pushes it and deploys it onto the same `adult-income-api` deployment as the agentic pipeline, so it replaces the model in production. Its conditions: the CSV exists and has every column of `dataset.yaml`. Without `--skip-deploy` you also need Docker Desktop with Kubernetes on, the local registry started with `docker compose up -d`, and the cluster prepared once with `python scripts/setup_kubernetes.py`. If a condition is missing, the script crashes with a traceback and does nothing else.

**The bad file.** [`scripts/make_bad_dataset.py`](scripts/make_bad_dataset.py) builds `data/demo/adult_bad.csv` from `data/adult.csv` (5,000 random rows, fixed seed) with two defects:

1. **The column `education_num` is removed.** This is what stops the agentic run: Agent Data raises `columns missing from the raw file: ['education_num']`, the Data step turns red in the interface and the team is notified.
2. **The text `unknown` is written in 50 cells of `age`.** Agent Data treats them as missing numbers and drops those rows, so this defect alone would not stop the run. It shows a second kind of dirty data.

## Project structure

```text
pipeline-mlops-agentique/
├── agents/                 # the four agents and their shared helpers
├── contracts/              # hand-off formats between agents, with full examples
├── orchestrator/           # LangGraph pipeline, run storage, notifications, command line
├── quality_gate/           # declarative promotion policy and its engine
├── ui/                     # Streamlit interface: live run tracker, approval review, notifications
├── serving/                # model API image (FastAPI)
├── k8s/                    # Kubernetes manifests: namespace, Agent Release's account, deployment, service
├── infra/
│   ├── minio/              # buckets, versioning, per-agent accounts and policies, upload event
│   ├── mlflow/             # MLflow image, authentication, per-agent accounts
│   └── trigger/            # relays the upload event to GitHub Actions
├── .github/workflows/      # pipeline.yml (runs the pipeline), tests.yml (runs the tests)
├── scripts/                # setup checks, dataset download and upload, demo files,
│                           #   classic_pipeline.py (non-agentic baseline), verify_pipeline.py
├── tests/                  # model quality tests run by Agent QA
├── docs/                   # screenshots
├── dataset.yaml            # everything specific to the dataset
├── docker-compose.yml      # local platform: object storage, MLflow, image registry, trigger
└── requirements.txt        # pinned Python dependencies
```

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
| Model serving | FastAPI |
| Containers and deployment | Docker, Docker Compose, Kubernetes, container registry |
| CI/CD | GitHub Actions (self-hosted runner) |
| Interface | Streamlit |

## Limitations and future work

- **Comparison with production.** The candidate and the production model are compared on the test rows of the new file. If that file repeats people the production model was trained on, the comparison favours production. When we checked it with the full Adult file after the first batch, 4,801 of the 9,758 test rows had been used to train production, which then scored 0.8765 against 0.8704 for a model that is not actually worse. A fixed held-out test set kept apart for every comparison would remove this bias.
- **Fairness.** In the data itself, 30.3% of men and 10.9% of women earn more than 50K, so no accurate model meets demographic parity below 0.1. Policy v2 blocks on equalized odds below 0.15 and keeps parity as a warning. These limits are the team's choices; reducing the bias during training (Fairlearn mitigation) is future work.
- **Local setup.** Kubernetes runs on a single Docker Desktop node and GitHub Actions uses a self-hosted runner on the same PC.
- **Training data.** Each run trains only on the uploaded file; past data is not accumulated.
- **Rule-based agents.** The agents follow explicit rules. An LLM-based Agent Data that understands an unknown dataset and proposes its target and cleaning would make the pipeline more general.

## Team

Built as Projet 4 "Concevoir le pipeline" of the Cloud & IA course (Pr. Mohammed Ameksa).

| Member | Contribution |
| --- | --- |
| **Fatima Zahra Ait Lamine** ([@fzlmn](https://github.com/fzlmn)) | Platform and security model, orchestration, quality gate, web interface, Agent Release, CI/CD |
| **Aya Anam** ([@ayaaas](https://github.com/ayaaas)) | Agents Data, Training and QA, classic pipeline and agentic vs classic comparison |
