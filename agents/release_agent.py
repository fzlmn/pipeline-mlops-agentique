"""
agents/release_agent.py → Agent Release                        (owner: Fatima Zahra)

READS from the shared state:
    model_name, model_version, model_uri, mlflow_run_id, dataset_hash, run_id, gate_decision, metrics
    approval  → {"approved": true, "by": "...", "at": "..."}: MUST be approved, or nothing happens
RETURNS:
    release   → image, deployment, status ("deployed" | "rolled_back"), rolled_back, report_uri, ...
    decisions → list of decision(...)
STEPS (statement: build, push, progressive deployment on Kubernetes, rollback, report):
    1. download the approved model version from MLflow
    2. build the API image (serving/) with that model inside, push it to the local registry
    3. apply k8s/deployment.yaml + k8s/service.yaml: Kubernetes replaces the pods one by one
    4. wait for the rollout, then smoke-test the API (/health and /predict)
    5. healthy → alias "production" on the model in MLflow; unhealthy → roll back to the previous version
    6. write a Markdown release report to s3://mlflow-artifacts/release-reports/
RIGHTS: the ONLY agent allowed to change the Kubernetes cluster, and only after human approval.
        Kubernetes: its own account (k8s/agent-release.kubeconfig, made by scripts/setup_kubernetes.py),
        limited to the "adult-income" namespace.
        MLflow: use_mlflow_account("release") → can download models and set the alias "production".
        MinIO: s3_client("release") → can write release reports only.
"""

import json                                        # → escape values safely inside the YAML template
import os
import shutil                                      # → copy the serving files into the build folder
import subprocess                                  # → run docker and kubectl
import tempfile                                    # → a throwaway build folder
import time
from pathlib import Path
from string import Template                        # → fills the ${...} placeholders of the YAML files

import mlflow
import requests                                    # → smoke-test the deployed API
from mlflow import MlflowClient

from agents.common import (ROOT, AgentError, decision, load_dataset_config, now, s3_client,
                           use_mlflow_account)

DEPLOYMENT = "adult-income-api"                    # → name used in k8s/deployment.yaml and service.yaml


def settings() -> dict:
    """→ Release settings from .env (read at run time, with the defaults used in the project)."""
    return {
        "registry": os.getenv("RELEASE_REGISTRY", "localhost:5001"),
        "namespace": os.getenv("RELEASE_NAMESPACE", "adult-income"),
        "kubeconfig": ROOT / os.getenv("RELEASE_KUBECONFIG", "k8s/agent-release.kubeconfig"),
        "api_url": os.getenv("RELEASE_API_URL", "http://localhost:30080"),
        "rollout_timeout": os.getenv("RELEASE_ROLLOUT_TIMEOUT", "120s"),
        "broken_demo": os.getenv("RELEASE_DEMO_BROKEN_VERSION", "false").lower() == "true",
    }


def sh(args: list[str], input_text: str | None = None, timeout: int = 900) -> tuple[bool, str]:
    """→ Run a command (docker, kubectl); return (succeeded?, its output or error text)."""
    result = subprocess.run(args, input=input_text, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def must(args: list[str], what: str, **kwargs) -> str:
    """→ Like sh(), but stops the agent with a clear message if the command fails."""
    ok, output = sh(args, **kwargs)
    if not ok:
        raise AgentError(f"Agent Release: {what} failed: {output[-500:]}")
    return output


def kubectl(cfg: dict, *args: str) -> list[str]:
    """→ A kubectl command run with Agent Release's own limited account, in its namespace."""
    return ["kubectl", "--kubeconfig", str(cfg["kubeconfig"]), "-n", cfg["namespace"], *args]


def download_model(model_uri: str, destination: Path) -> None:
    """→ Download the approved model version from MLflow into destination/ (with its MLmodel file)."""
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=str(destination)))
    if not (destination / "MLmodel").exists():     # → some MLflow versions add a sub-folder
        found = next(local.rglob("MLmodel"), None)
        if found is None:
            raise AgentError(f"Agent Release: no MLmodel file in {model_uri}")
        for item in found.parent.iterdir():
            shutil.move(str(item), destination / item.name)


def git_commit_of(run_id: str) -> str:
    """→ The Git commit that trained the model (a tag Agent Training set on its MLflow run)."""
    try:
        return MlflowClient().get_run(run_id).data.tags.get("git_commit", "unknown")
    except Exception:
        return "unknown"


def render_manifests(state: dict, image: str, cfg: dict) -> str:
    """→ k8s/deployment.yaml + k8s/service.yaml with every ${...} filled for this version."""
    values = {
        "MODEL_NAME": state["model_name"],
        "MODEL_VERSION": str(state["model_version"]),
        "DATASET_HASH": state.get("dataset_hash", "unknown"),
        "GIT_COMMIT": state.get("_git_commit", "unknown"),
        "MLFLOW_RUN_ID": state.get("mlflow_run_id", "unknown"),
        "PIPELINE_RUN_ID": state.get("run_id", "unknown"),
        "APPROVED_BY": (state.get("approval") or {}).get("by", "unknown"),
        "IMAGE": image,
        "FAIL_HEALTHCHECK": "true" if cfg["broken_demo"] else "false",
    }
    safe = {key: json.dumps(str(value))[1:-1] for key, value in values.items()}
    # → json.dumps escapes quotes and backslashes, so a name like O"Neil can't break the YAML
    files = [ROOT / "k8s" / "deployment.yaml", ROOT / "k8s" / "service.yaml"]
    return "\n---\n".join(Template(f.read_text(encoding="utf-8")).substitute(safe) for f in files)


def smoke_test(cfg: dict, version: str, example: list[dict]) -> tuple[bool, str]:
    """→ Call the deployed API: /health must report the new version, /predict must answer 0 or 1."""
    deadline = time.time() + 30                    # → the service may need a few seconds to switch pods
    while time.time() < deadline:
        try:
            health = requests.get(f"{cfg['api_url']}/health", timeout=5)
            if health.ok and health.json().get("version") == version:
                answer = requests.post(f"{cfg['api_url']}/predict", json={"rows": example}, timeout=10)
                predictions = answer.json().get("predictions") if answer.ok else None
                if predictions and all(p in (0, 1) for p in predictions):
                    return True, f"/health reports version {version}, /predict answered {predictions}"
                return False, f"/predict answered {answer.status_code}: {answer.text[:200]}"
        except requests.RequestException:
            pass                                   # → not reachable yet: try again
        time.sleep(3)
    return False, f"the API at {cfg['api_url']} never reported version {version}"


def roll_back(cfg: dict, first_release: bool) -> str:
    """→ Put the previous version back (or remove a first version that never worked)."""
    if first_release:                              # → nothing to go back to
        must(kubectl(cfg, "delete", "deployment", DEPLOYMENT), "removing the unhealthy first version")
        return "removed the unhealthy first version (there was no previous version)"
    must(kubectl(cfg, "rollout", "undo", f"deployment/{DEPLOYMENT}"), "rollback")
    sh(kubectl(cfg, "rollout", "status", f"deployment/{DEPLOYMENT}", f"--timeout={cfg['rollout_timeout']}"))
    return "rolled back to the previous version, which kept serving during the attempt"


def write_report(state: dict, release: dict, steps: list[str]) -> str:
    """→ Save a Markdown release report in MinIO and return its address."""
    approval = state.get("approval") or {}
    gate = state.get("gate_decision") or {}
    metrics = state.get("metrics") or {}
    key = f"release-reports/{state['model_name']}-v{state['model_version']}-{state.get('run_id', 'manual')}.md"
    report = "\n".join([
        f"# Release report: {state['model_name']} version {state['model_version']}",
        "",
        f"- **Result:** {release['status']}",
        f"- **Pipeline run:** {state.get('run_id')}",
        f"- **Image:** {release['image']}",
        f"- **Deployment:** {release['namespace']}/{release['deployment']} (previous image: {release['previous_image']})",
        f"- **Approved by:** {approval.get('by')} at {approval.get('at')} ({approval.get('comment') or 'no comment'})",
        f"- **Quality gate:** {gate.get('decision')}, policy version {gate.get('policy_version')}, "
        f"warnings: {', '.join(gate.get('warnings', [])) or 'none'}",
        f"- **Metrics:** " + ", ".join(f"{k} {v}" for k, v in metrics.items()),
        f"- **Dataset:** {state.get('dataset_hash')}",
        f"- **Code:** commit {state.get('_git_commit')}, MLflow run {state.get('mlflow_run_id')}",
        f"- **Finished:** {now()}",
        "",
        "## Steps",
        "",
        *[f"1. {step}" for step in steps],
        "",
    ])
    s3_client("release").put_object(Bucket="mlflow-artifacts", Key=key, Body=report.encode("utf-8"),
                                     ContentType="text/markdown")
    return f"s3://mlflow-artifacts/{key}"


def run(state: dict) -> dict:
    approval = state.get("approval") or {}            # → the human decision from the IHM
    if not approval.get("approved"):                  # → safety rule from the statement
        raise AgentError("Agent Release: no human approval, refusing to touch the cluster")

    cfg = settings()
    if not cfg["kubeconfig"].exists():
        raise AgentError("Agent Release: no Kubernetes login. Run: python scripts/setup_kubernetes.py")
    use_mlflow_account("release")
    name, version = state["model_name"], str(state["model_version"])
    image = f"{cfg['registry']}/{name}:{version}"
    state = {**state, "_git_commit": git_commit_of(state.get("mlflow_run_id", ""))}
    decisions = [decision("release", "checked the human approval",
                          f"approved by {approval.get('by')}: {approval.get('comment') or 'no comment'}")]
    steps = []

    # --- 1-2. model → image → registry -------------------------------------------------------
    with tempfile.TemporaryDirectory() as folder:
        build = Path(folder)
        for file in ("Dockerfile", "app.py", "requirements.txt"):
            shutil.copy(ROOT / "serving" / file, build / file)
        (build / "model").mkdir()
        download_model(state["model_uri"], build / "model")
        steps.append(f"downloaded {state['model_uri']} from MLflow")
        must(["docker", "build", "-t", image, "--build-arg", f"MODEL_NAME={name}",
              "--build-arg", f"MODEL_VERSION={version}", str(build)], "docker build")
    must(["docker", "push", image], "docker push (is the registry running? docker compose up -d)")
    steps.append(f"built and pushed {image}")
    decisions.append(decision("release", f"built and pushed {image}", "the image contains exactly the approved version"))

    # --- 3-4. rolling update on Kubernetes, then smoke test ---------------------------------
    ok, previous = sh(kubectl(cfg, "get", "deployment", DEPLOYMENT, "-o",
                              "jsonpath={.spec.template.spec.containers[0].image}"))
    first_release = not ok                         # → no deployment yet: this is the first version
    previous_image = previous if ok else "none"
    must(kubectl(cfg, "apply", "-f", "-"), "kubectl apply", input_text=render_manifests(state, image, cfg))
    steps.append(f"applied a rolling update (previous image: {previous_image})")
    started = time.time()
    rolled_out, rollout_output = sh(kubectl(cfg, "rollout", "status", f"deployment/{DEPLOYMENT}",
                                            f"--timeout={cfg['rollout_timeout']}"))
    seconds = round(time.time() - started)
    if rolled_out:
        healthy, check = smoke_test(cfg, version, load_dataset_config().get("api_example", []))
    else:
        healthy, check = False, f"the new pods never became ready within {cfg['rollout_timeout']}"
    steps.append(f"rollout {'completed' if rolled_out else 'failed'} in {seconds}s; smoke test: {check}")

    # --- 5. promote or roll back ----------------------------------------------------------
    if healthy:
        MlflowClient().set_registered_model_alias(name, "production", version)
        steps.append(f"set the MLflow alias 'production' on version {version}")
        decisions.append(decision("release", f"deployed version {version} and marked it production",
                                  f"rollout completed in {seconds}s, {check}"))
    else:
        outcome = roll_back(cfg, first_release)
        steps.append(outcome)
        decisions.append(decision("release", f"rolled back version {version}", f"{check}; {outcome}"))

    release = {
        "image": image,
        "deployment": DEPLOYMENT,
        "namespace": cfg["namespace"],
        "status": "deployed" if healthy else "rolled_back",
        "rolled_back": not healthy,
        "previous_image": previous_image,
        "api_url": cfg["api_url"],
        "rollout_seconds": seconds,
        "smoke_test": check,
    }

    # --- 6. report ------------------------------------------------------------------------------
    release["report_uri"] = write_report(state, release, steps)
    decisions.append(decision("release", "saved the release report", release["report_uri"]))
    return {"release": release, "decisions": decisions}
