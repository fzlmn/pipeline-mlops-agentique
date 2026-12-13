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

[Overview](#overview) · [How it works](#how-it-works) · [Architecture](#architecture) · [Security](#security-model-least-privilege-per-agent) · [Quality gate](#declarative-quality-gate) · [Demo results](#demo-results) · [Tech stack](#tech-stack) · [Getting started](#getting-started) · [Roadmap](#roadmap)

</div>

---

## Overview

Machine learning models lose accuracy as the data they see changes, so they must be retrained, tested and redeployed regularly. Done by hand, these steps are slow and error-prone. Fully automated, they can push a biased or weaker model to production without anyone noticing.

This project automates the whole lifecycle with a **multi-agent architecture**. Each step is owned by a specialized agent that has **its own role, its own tools and only the access rights it needs**. Promotion to production follows **explicit, declarative criteria** (the quality gate), and **a human approves** every release. Every decision an agent takes is logged with its reason, so each model in production can be traced back to the exact data, code and checks that produced it.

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
| Quality gate | Equalized odds difference across `sex` is below 0.15 (the model's error rates are close for both groups) | Run **rejected** |
| Quality gate | Demographic parity difference across `sex` is below 0.1 | **Warning** shown to the approver, the run continues |
| Quality gate | Accuracy drops by at most 0.03 when 5% noise is added to the numeric columns | Run **rejected** |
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

## Agentic vs classic pipeline

The same steps also run as a classic, non-agentic script on the same data. The two versions are compared on:

- **Time:** end-to-end duration of a run.
- **Traceability:** how much of each decision can be explained after the fact.
- **Error handling:** how each version reacts to bad data, a weaker model or a failed deployment.
- **Human effort:** the manual work each version needs.

The results are in the section [Résultats de la comparaison](#résultats-de-la-comparaison) below and in the project report.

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

### Résultats de la comparaison

La comparaison a été faite sur les **mêmes trois fichiers** que la démo : `adult_batch1.csv` (30 000 personnes), `adult_drift.csv` (48 842 personnes, population plus âgée) et `adult_bad.csv` (fichier défectueux). Le pipeline agentique a été lancé par un dépôt de fichier dans `raw-data` (démo du 13 décembre 2026). Le script classique a été lancé avec `--skip-deploy`, pour ne pas remplacer le modèle de production :

```powershell
python scripts/classic_pipeline.py data/demo/adult_batch1.csv --skip-deploy
python scripts/classic_pipeline.py data/demo/adult_drift.csv --skip-deploy
python scripts/classic_pipeline.py data/demo/adult_bad.csv --skip-deploy
```

#### Mesures

| Fichier | Pipeline agentique | Pipeline classique |
| --- | --- | --- |
| `adult_batch1.csv` (30 000 lignes) | **3 min 11 s** avant l'approbation (Data 16 s, Training 2 min 14 s, QA 41 s, porte qualité 0 s) | **9,0 s** (lecture 0,1 s, nettoyage 0,1 s, entraînement 8,8 s). 29 980 lignes conservées |
| `adult_drift.csv` (48 842 lignes) | **3 min 39 s** avant l'approbation (Data 20 s, Training 2 min 11 s, QA 1 min 08 s) | **12,6 s** (lecture 0,1 s, nettoyage 0,2 s, entraînement 12,2 s). 48 790 lignes conservées |
| `adult_bad.csv` (colonne retirée) | Arrêt à l'agent Data en **4 s**, équipe notifiée, production intacte | Plantage immédiat avec une trace Python : `AgentError: columns missing from the raw file: ['education_num']` |

| Modèle obtenu | `adult_batch1.csv` | `adult_drift.csv` |
| --- | --- | --- |
| Pipeline agentique | accuracy 0,8702, F1 0,7086, ROC AUC 0,923 | accuracy 0,8699, F1 0,7052, ROC AUC 0,9264 |
| Pipeline classique | accuracy 0,8702, F1 0,7086, ROC AUC 0,923 | accuracy 0,8699, F1 0,7052, ROC AUC 0,9264 |

<p align="center">
  <img src="docs/classic-batch1.png" alt="Pipeline classique sur adult_batch1 : nettoyage, entraînement et temps" width="49%">
  <img src="docs/classic-drift.png" alt="Pipeline classique sur adult_drift : nettoyage, entraînement et temps" width="49%">
</p>
<p align="center">
  <img src="docs/classic-bad-traceback.png" alt="Pipeline classique sur adult_bad : trace Python, aucune notification" width="70%">
</p>

#### Tableau comparatif

| Critère | Pipeline agentique | Pipeline classique |
| --- | --- | --- |
| **Durée d'un run** | 3 min 11 s à 3 min 39 s avant l'approbation | 9,0 s à 12,6 s |
| **Qualité du modèle** | Identique (mêmes métriques, même code de nettoyage et d'entraînement) | Identique |
| **Déclenchement** | Automatique : le dépôt du fichier dans `raw-data` lance le run via GitHub Actions | Manuel : il faut lancer la commande à la main pour chaque fichier |
| **Fichier défectueux** | Arrêt à l'agent Data en 4 s, étape rouge dans l'interface, notification, run conservé dans l'historique | Trace Python dans le terminal, aucune notification, aucune trace conservée |
| **Dérive des données** | Mesurée avec Evidently (14 % des colonnes pour `adult_drift`), avertissement affiché à l'approbateur | Non mesurée : le nouveau fichier est traité comme n'importe quel autre |
| **Modèle plus faible ou injuste** | Rejeté par la porte qualité (non-régression, équité, robustesse), rien n'est déployé | Aucune porte : un modèle entraîné est toujours déployé |
| **Déploiement défaillant** | Test de fumée puis retour arrière automatique (démo run 5 : la version 3 continue de servir) | Aucun contrôle : une version défaillante reste déployée |
| **Traçabilité** | État partagé, journal de décisions par agent, suivi MLflow, `metadata.json` (jeu de données, commit, métriques, auteur) | Affichage dans le terminal uniquement, modèle enregistré dans un dossier temporaire |
| **Droits d'accès** | 6 comptes restreints, seul l'agent Release modifie le cluster, et seulement après approbation | Une seule identité administrateur |
| **Contrôle humain** | Bouton d'approbation avant la production | Aucun |

#### Interprétation

**1. Le pipeline classique est environ 17 à 21 fois plus rapide, mais il fait beaucoup moins.** Il lit, nettoie et entraîne (9,0 s et 12,6 s). Le pipeline agentique prend 3 min 11 s et 3 min 39 s avant l'approbation, car il ajoute la validation Great Expectations, l'enregistrement du jeu de données sous son hash, le suivi et l'enregistrement dans MLflow, puis toute l'étape QA (tests, comparaison avec la production, équité, robustesse, dérive). Ces minutes ne sont pas du temps perdu : elles achètent les contrôles qui permettent de faire confiance au modèle. À l'échelle d'un réentraînement qui n'arrive que de temps en temps, trois minutes automatiques avant une approbation humaine sont négligeables.

**2. La qualité du modèle est la même.** Les deux pipelines donnent exactement les mêmes métriques sur les mêmes données, car ils réutilisent le même code de nettoyage et d'entraînement. L'architecture agentique n'améliore donc pas le modèle lui-même. Ce qu'elle apporte, c'est la **maîtrise** : savoir si le modèle peut aller en production, et pouvoir le prouver.

**3. Les deux détectent le fichier défectueux, mais pas de la même façon.** Le script classique réutilise la fonction de nettoyage de l'agent Data, donc il voit lui aussi la colonne manquante. La différence est ce qui se passe ensuite : le pipeline agentique s'arrête proprement en 4 s, marque l'étape en rouge, notifie l'équipe et garde une trace du run. Le script classique plante avec une trace Python dans un terminal que personne ne regarde forcément, et rien n'est conservé. Dans un pipeline lancé automatiquement, cette différence est décisive.

**4. Les vrais risques sont ceux que le script classique ne couvre pas.** Il n'a pas de porte qualité, donc un modèle moins bon, injuste ou fragile au bruit serait déployé sans que personne ne le sache. Il n'a pas de test de fumée ni de retour arrière, donc une version cassée resterait en production. La démo agentique montre ces protections en action : le run 1 a été rejeté par la porte qualité (parité de 0,189 et chute de 0,021 sous bruit), et le run 5 a été annulé automatiquement. Ces comportements du script classique découlent de sa conception (voir le tableau « The classic pipeline ») et n'ont pas été testés en déploiement réel, puisque la comparaison utilise `--skip-deploy`.

**5. Traçabilité et sécurité.** Pour un modèle en production, le pipeline agentique permet de retrouver le jeu de données (hash), le commit, les métriques, l'auteur et chaque décision des agents. Avec le script classique, on ne retrouve que ce qui est resté affiché dans le terminal. Côté droits, une seule identité administrateur peut tout faire dans le script classique ; dans le pipeline agentique, chaque agent n'accède qu'à ses outils, et le cluster n'est modifiable qu'après approbation humaine.

**6. Limites de la comparaison.**

- Les temps ont été mesurés sur **deux machines différentes** (le pipeline agentique sur le PC Windows de Fatima avec Docker Desktop, le script classique sur le PC Fedora d'Aya) : ils donnent des ordres de grandeur, pas une mesure exacte.
- Chaque fichier a été exécuté **une seule fois** par pipeline.
- Le temps d'entraînement du pipeline agentique inclut le suivi MLflow et les échanges avec le stockage, que le script classique n'a pas.
- Le comportement du script classique face à un modèle injuste ou à un déploiement défaillant vient de sa conception et n'a pas été mesuré en déploiement réel.

**Conclusion.** Le pipeline classique gagne sur la vitesse et la simplicité, et suffit pour une expérience ponctuelle. Dès qu'un modèle doit être réentraîné régulièrement et servi en production, le pipeline agentique est préférable : il coûte quelques minutes de calcul automatique et un clic d'approbation, et il apporte des contrôles de qualité, de l'équité, un retour arrière automatique, des droits limités et une traçabilité complète.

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

**Model served on Kubernetes**

<p align="center">
  <img src="docs/api-predict.png" alt="The model API answers a prediction request" width="49%">
  <img src="docs/kubernetes-pods.png" alt="The deployment and its two pods on Kubernetes" width="49%">
</p>

**Storage and security**

<p align="center">
  <img src="docs/silo-users.png" alt="One storage account per agent, each with its own policy" width="49%">
  <img src="docs/silo-raw-data-event.png" alt="The raw-data bucket sends an event for every uploaded CSV" width="49%">
</p>
<p align="center">
  <img src="docs/silo-policy-agent-data.png" alt="Agent Data's policy: read raw-data and processed-data, write only processed-data" width="49%">
  <img src="docs/silo-processed-data-hashes.png" alt="One folder per dataset version, named after its hash" width="49%">
</p>

**Tracking and model registry**

<p align="center">
  <img src="docs/mlflow-runs.png" alt="MLflow runs with their scores and registered versions" width="49%">
  <img src="docs/mlflow-model-v3-production.png" alt="Version 3 carries the production alias" width="49%">
</p>
<p align="center">
  <img src="docs/mlflow-run-details.png" alt="A training run with its parameters, scores and lineage tags" width="49%">
  <img src="docs/notifications.png" alt="Every run event is notified and kept in the interface" width="49%">
</p>

## Limitations

- **Comparison with production.** The candidate and the production model are compared on the test rows of the new file. If that file repeats people the production model was trained on, the comparison favours production. When we checked it with the full Adult file after the first batch, 4,801 of the 9,758 test rows had been used to train production, which then scored 0.8765 against 0.8704 for a model that is not actually worse. A fixed held-out test set kept apart for every comparison would remove this bias.
- **Fairness.** In the data itself, 30.3% of men and 10.9% of women earn more than 50K, so no accurate model meets demographic parity below 0.1. Policy v2 blocks on equalized odds below 0.15 and keeps parity as a warning. These limits are the team's choices; reducing the bias during training (Fairlearn mitigation) is future work.
- **Local setup.** Kubernetes runs on a single Docker Desktop node and GitHub Actions uses a self-hosted runner on the same PC.
- **Training data.** Each run trains only on the uploaded file; past data is not accumulated.
- **Rule-based agents.** The agents follow explicit rules. An LLM-based Agent Data that understands an unknown dataset and proposes its target and cleaning would make the pipeline more general.

## Roadmap

- [x] Local platform: object storage with versioned buckets, MLflow with authentication
- [x] Least-privilege accounts for every agent, with an automated rights test
- [x] Agent contracts and shared state format
- [x] Declarative quality gate policy
- [x] Agent Data: validation, cleaning, versioning by hash
- [x] Agent Training: reproducible training, MLflow logging, model registry
- [x] Agent QA: non-regression, robustness, fairness, drift
- [x] Quality gate engine, with automated tests
- [x] LangGraph orchestrator with failure handling, notifications and a pause for human approval
- [x] Streamlit interface with human approval
- [x] Agent Release: image build, progressive deployment on Kubernetes, rollback
- [x] CI/CD trigger from the object storage event
- [x] Classic (non-agentic) pipeline script and bad-data demo file
- [x] End-to-end demo: deployment, retraining after drift, bad data stopped, automatic rollback
- [x] Agentic vs classic pipeline comparison

## Team

Built as Projet 4 "Concevoir le pipeline" of the Cloud & IA course (Pr. Mohammed Ameksa).

| Member | Contribution |
| --- | --- |
| **Fatima Zahra Ait Lamine** ([@fzlmn](https://github.com/fzlmn)) | Platform and security model, orchestration, quality gate, web interface, Agent Release, CI/CD |
| **Aya Anam** ([@ayaaas](https://github.com/ayaaas)) | Agents Data, Training and QA, classic pipeline and agentic vs classic comparison |