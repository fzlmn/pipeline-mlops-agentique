"""
serving/app.py → the model API that Agent Release deploys on Kubernetes

The Docker image built by Agent Release contains this file and ONE model version (in /model),
downloaded from MLflow. Endpoints:
    GET  /health   → is the model loaded? Kubernetes calls it to know if a new version is ready
    POST /predict  → {"rows": [{...one person...}, ...]} → a 0/1 prediction and a probability per row
    GET  /         → which model and version this API serves
"""

import os                                          # → read the settings given by the Kubernetes deployment

import mlflow.sklearn                              # → load the scikit-learn pipeline saved by Agent Training
import pandas as pd                                # → the model expects a table (DataFrame)
from fastapi import FastAPI, HTTPException         # → the web framework
from mlflow.models import Model                    # → read the model's signature (its input columns)
from pydantic import BaseModel                     # → checks the shape of the request body

MODEL_DIR = os.getenv("MODEL_DIR", "/model")       # → where the Dockerfile copied the model
MODEL_NAME = os.getenv("MODEL_NAME", "unknown")
MODEL_VERSION = os.getenv("MODEL_VERSION", "unknown")
FAIL_HEALTHCHECK = os.getenv("FAIL_HEALTHCHECK", "false").lower() == "true"
# → demo switch: "true" makes /health fail, to show that Kubernetes keeps the old version and
#   Agent Release rolls back (set by RELEASE_DEMO_BROKEN_VERSION in .env)

model = mlflow.sklearn.load_model(MODEL_DIR)       # → loaded once, when the container starts
COLUMNS = Model.load(MODEL_DIR).signature.inputs.input_names()   # → the columns the model was trained on

app = FastAPI(title="Adult income classifier", version=MODEL_VERSION)


class PredictRequest(BaseModel):
    rows: list[dict]                               # → one dictionary per person: column name → value


@app.get("/")
def info() -> dict:
    return {"model": MODEL_NAME, "version": MODEL_VERSION, "inputs": COLUMNS}


@app.get("/health")
def health() -> dict:
    if FAIL_HEALTHCHECK:                           # → simulated broken version (demo only)
        raise HTTPException(status_code=503, detail="health check disabled for the rollback demo")
    return {"status": "ok", "model": MODEL_NAME, "version": MODEL_VERSION}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    if not request.rows:
        raise HTTPException(status_code=422, detail="send at least one row")
    table = pd.DataFrame(request.rows)
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:                                    # → a clear error instead of a crash inside the model
        raise HTTPException(status_code=422, detail=f"missing columns: {missing}")
    table = table[COLUMNS]                         # → same column order as in training; extra columns ignored
    predictions = model.predict(table)
    probabilities = model.predict_proba(table)[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "predictions": [int(p) for p in predictions],             # → 1 = earns more than 50K
        "probabilities": None if probabilities is None else [round(float(p), 4) for p in probabilities],
    }
