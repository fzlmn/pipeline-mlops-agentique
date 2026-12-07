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
RIGHTS: s3_client("training") reads processed-data only; MLflow account agent-training.
ON FAILURE: raise AgentError("clear message").

The work is split in small functions so each one can be tested alone:
    build_pipeline()   → preprocessing + one model (no MinIO, no MLflow)
    select_model()     → compare the candidates with cross-validation on the TRAIN split only
    evaluate()         → accuracy / F1 / ROC-AUC on the TEST split
    run()              → chains everything, logs to MLflow, registers the model, sets alias "staging"
"""

import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agents.common import (AgentError, decision, load_dataset_config, run_metadata, s3_client,
                           use_mlflow_account)
from agents.ml_utils import load_processed, split_data

CV_FOLDS = 3                      # → cross-validation folds used to compare the candidate models


# ============================================================================
# 1. Pipeline: preprocessing + model in ONE object (so QA and the API use the same steps)
# ============================================================================
def candidate_models(seed: int) -> dict:
    """→ the models we compare. Same seed everywhere, so the result is reproducible."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, n_jobs=-1,
                                                random_state=seed),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def build_pipeline(cfg: dict, model) -> Pipeline:
    """→ Pipeline = scale numbers + one-hot encode text columns, then the model."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), cfg["expected_columns"]["numeric"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cfg["expected_columns"]["categorical"]),
        # → handle_unknown="ignore": an unseen category does not crash the API; sparse_output=False: dense output (needed by gradient boosting)
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


# ============================================================================
# 2. Choose the best candidate (looking at the TRAIN split only, never the test split)
# ============================================================================
def select_model(cfg: dict, X_train, y_train) -> tuple[str, dict]:
    """Return (name of the best model, {name: mean cross-validated F1})."""
    seed = cfg["random_seed"]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    scores = {}
    for name, model in candidate_models(seed).items():
        pipe = build_pipeline(cfg, model)
        scores[name] = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean())
    best = max(scores, key=scores.get)
    return best, scores


# ============================================================================
# 3. Evaluate on the test split
# ============================================================================
def evaluate(pipe: Pipeline, X_test, y_test) -> dict:
    """→ accuracy, f1 and roc_auc on data the model has never seen."""
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }


# ============================================================================
# 4. run(): the function the orchestrator calls
# ============================================================================
def run(state: dict) -> dict:
    cfg = load_dataset_config()
    if not state.get("processed_uri"):
        raise AgentError("Agent Training: no processed dataset in the state")
    decisions = []

    # --- data ----------------------------------------------------------------
    try:
        df = load_processed(s3_client("training"), state["processed_uri"], state.get("dataset_hash"))
    except AgentError as e:
        raise AgentError(f"Agent Training: {e}")
    if df[cfg["target_column"]].nunique() < 2:
        raise AgentError("Agent Training: the target has only one class, nothing to learn")
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    decisions.append(decision(
        "training", f"split the data: {len(X_train)} rows for training, {len(X_test)} for testing",
        f"test_size={cfg['test_size']}, random_seed={cfg['random_seed']}, stratified on the target "
        f"(same split in Agent QA, so the test rows are never used for training)"))

    # --- choose the model (train split only) -----------------------------------
    best_name, cv_scores = select_model(cfg, X_train, y_train)
    ranking = ", ".join(f"{n} {s:.3f}" for n, s in sorted(cv_scores.items(), key=lambda kv: -kv[1]))
    decisions.append(decision(
        "training", f"chose {best_name}",
        f"best mean F1 in {CV_FOLDS}-fold cross-validation on the training split ({ranking}); "
        f"F1 is used because only about 24% of people earn >50K, so accuracy alone is misleading"))

    # --- final fit and test ------------------------------------------------------
    pipe = build_pipeline(cfg, candidate_models(cfg["random_seed"])[best_name])
    pipe.fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    decisions.append(decision(
        "training", f"evaluated on the test split: accuracy {metrics['accuracy']}, F1 {metrics['f1']}, "
                    f"ROC-AUC {metrics['roc_auc']}",
        "these numbers were never used to choose the model, so they are an honest estimate"))

    # --- MLflow ----------------------------------------------------------------
    use_mlflow_account("training")                       # → must come before any mlflow.* call
    try:
        mlflow.set_experiment(cfg["name"])
        meta = run_metadata()                            # → git_commit + author
        with mlflow.start_run(run_name=f"{best_name}-{state['dataset_hash'][7:19]}") as active:
            mlflow.log_params({
                "model_type": best_name,
                "random_seed": cfg["random_seed"],
                "test_size": cfg["test_size"],
                "n_train": len(X_train),
                "n_test": len(X_test),
                "sklearn_version": sklearn.__version__,
                "numpy_version": np.__version__,
            })
            mlflow.log_metrics(metrics)
            mlflow.log_metrics({f"cv_f1_{n}": round(s, 4) for n, s in cv_scores.items()})
            mlflow.set_tags({                            # → required registry metadata
                "dataset_hash": state["dataset_hash"],
                "processed_uri": state["processed_uri"],
                **meta,
            })
            mlflow.log_dict({                            # → metadata.json, stored in MinIO by MLflow
                "dataset_hash": state["dataset_hash"],
                "processed_uri": state["processed_uri"],
                **meta,
                "metrics": metrics,
            }, "metadata.json")
            info = mlflow.sklearn.log_model(
                pipe, name="model",
                registered_model_name=cfg["model_name"],
                serialization_format="cloudpickle",   # → MLflow 3's default (skops) refuses gradient boosting models
                signature=infer_signature(X_train.head(50), pipe.predict(X_train.head(50))),
            )
            run_id = active.info.run_id
        version = str(info.registered_model_version)
        MlflowClient().set_registered_model_alias(cfg["model_name"], "staging", version)
    except AgentError:
        raise
    except Exception as e:                               # → MLflow down, wrong password, no rights...
        raise AgentError(f"Agent Training: MLflow failed ({type(e).__name__}: {e})")

    decisions.append(decision(
        "training", f"registered {cfg['model_name']} version {version} and gave it the alias 'staging'",
        f"run {run_id} stores the dataset hash, git commit {meta['git_commit']} and author "
        f"'{meta['author']}' as tags and in metadata.json"))

    return {
        "mlflow_run_id": run_id,
        "model_name": cfg["model_name"],
        "model_version": version,
        "model_uri": f"models:/{cfg['model_name']}/{version}",
        "metrics": metrics,
        "decisions": decisions,
    }