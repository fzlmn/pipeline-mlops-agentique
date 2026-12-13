"""
scripts/classic_pipeline.py → the CLASSIC (non-agentic) pipeline, for the comparison

Usage (from the repo root, virtual environment active):
    python scripts/classic_pipeline.py data/demo/adult_batch1.csv
    python scripts/classic_pipeline.py data/demo/adult_batch1.csv --skip-deploy   (no Docker / Kubernetes)

The same four steps as the agentic pipeline, one after the other in a single script:
    read → clean → train → deploy
What it deliberately does NOT have (this is what the comparison measures):
    - no agents and no separate accounts: it runs with ONE admin identity (your own kubectl login)
    - no Great Expectations validation, no QA, no fairness / drift / robustness checks
    - no quality gate and no human approval: if training finishes, the model is deployed
    - no decision log, no MLflow, no model registry: the model is just saved in a folder
    - no automatic rollback: if the new version is broken, nobody puts the old one back
To keep the comparison fair, the cleaning and the model code are REUSED from the agents
(agents.data_agent.clean, agents.training_agent), so only the architecture differs.
"""

import argparse                                   # → read the command line
import shutil                                     # → copy the serving files
import subprocess                                 # → run docker and kubectl
import sys
import tempfile                                   # → temporary build folder for the image
import time                                       # → time each step
from pathlib import Path
from string import Template                       # → fills the ${...} values of k8s/*.yaml

import mlflow.sklearn                             # → only used to SAVE the model in the format the API loads
import pandas as pd
from mlflow.models import infer_signature

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# → lets this script import agents.* when run from the repo root

from agents.common import load_dataset_config                       # noqa: E402
from agents.data_agent import clean                                 # noqa: E402
from agents.ml_utils import split_data                              # noqa: E402
from agents.training_agent import (build_pipeline, candidate_models, evaluate,   # noqa: E402
                                   select_model)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "localhost:5001"                       # → same local registry as Agent Release
NAMESPACE = "adult-income"
DEPLOYMENT = "adult-income-api"
IMAGE_NAME = "adult-income-classifier"


def run(args: list[str], what: str, input_text: str | None = None) -> None:
    """→ Run a command; on failure just crash (a classic script has no recovery logic)."""
    result = subprocess.run(args, input=input_text, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"{what} failed:\n{result.stderr or result.stdout}")


def deploy(pipe, X_train, tag: str) -> None:
    """→ Save the model, build and push the image, then kubectl apply. No approval, no smoke test."""
    cfg = load_dataset_config()
    image = f"{REGISTRY}/{IMAGE_NAME}:{tag}"
    with tempfile.TemporaryDirectory() as folder:
        build = Path(folder)
        for name in ("Dockerfile", "app.py", "requirements.txt"):
            shutil.copy(ROOT / "serving" / name, build / name)
        mlflow.sklearn.save_model(
            pipe, str(build / "model"), serialization_format="cloudpickle",
            signature=infer_signature(X_train.head(50), pipe.predict(X_train.head(50))))
        run(["docker", "build", "-t", image, "--build-arg", f"MODEL_NAME={cfg['model_name']}",
             "--build-arg", f"MODEL_VERSION={tag}", str(build)], "docker build")
    run(["docker", "push", image], "docker push")
    values = {"MODEL_NAME": cfg["model_name"], "MODEL_VERSION": tag, "DATASET_HASH": "not tracked",
              "GIT_COMMIT": "not tracked", "MLFLOW_RUN_ID": "not tracked",
              "PIPELINE_RUN_ID": "classic", "APPROVED_BY": "nobody (no approval step)",
              "IMAGE": image, "FAIL_HEALTHCHECK": "false"}
    manifests = "\n---\n".join(Template((ROOT / "k8s" / f).read_text(encoding="utf-8")).substitute(values)
                               for f in ("deployment.yaml", "service.yaml"))
    run(["kubectl", "-n", NAMESPACE, "apply", "-f", "-"], "kubectl apply", input_text=manifests)
    # → plain "kubectl": your own admin login, not the restricted agent-release account


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic pipeline: read, clean, train, deploy")
    parser.add_argument("csv", help="raw CSV file, e.g. data/demo/adult_batch1.csv")
    parser.add_argument("--skip-deploy", action="store_true", help="stop after training")
    args = parser.parse_args()

    cfg = load_dataset_config()
    timings: dict[str, float] = {}
    total = time.time()

    t = time.time()                               # --- 1. read
    raw = pd.read_csv(args.csv)
    timings["read"] = time.time() - t

    t = time.time()                               # --- 2. clean (same code as Agent Data)
    df, report, _ = clean(raw, cfg)
    timings["clean"] = time.time() - t
    print(f"cleaned: {report['rows_in']} rows in, {report['rows_out']} rows out")

    t = time.time()                               # --- 3. train (same code as Agent Training)
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    best, _ = select_model(cfg, X_train, y_train)
    pipe = build_pipeline(cfg, candidate_models(cfg["random_seed"])[best])
    pipe.fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    timings["train"] = time.time() - t
    print(f"trained {best}: {metrics}")           # → nothing compares it with the production model

    if not args.skip_deploy:                      # --- 4. deploy, whatever the metrics are
        t = time.time()
        deploy(pipe, X_train, tag=f"classic-{int(time.time())}")
        timings["deploy"] = time.time() - t
        print("deployed (no approval, no smoke test, no rollback)")

    timings["total"] = time.time() - total
    print("\nTimings (seconds): " + ", ".join(f"{k} {v:.1f}" for k, v in timings.items()))


if __name__ == "__main__":
    main()