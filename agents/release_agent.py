"""
agents/release_agent.py → Agent Release                        (owner: Fatima Zahra)

READS from the shared state:
    model_name, model_version, model_uri, mlflow_run_id, dataset_hash
    approval  → {"approved": true, "by": "...", "at": "..."}: MUST be approved, or nothing happens
RETURNS:
    release   → {"image": ..., "deployment": ..., "status": "deployed" | "rolled_back", "report_uri": ...}
    decisions → list of decision(...)
MUST DO (statement): build the image, push it, progressive (rolling) deployment on Kubernetes,
    rollback if the new version is unhealthy, deployment report.
RIGHTS: the ONLY agent allowed to change the Kubernetes cluster, and only after human approval.
        MLflow: use_mlflow_account("release") → account agent-release: can download models and
        set the alias "production" on a version, cannot log runs.
"""

from agents.common import AgentError, decision  # → shared helpers


def run(state: dict) -> dict:
    approval = state.get("approval") or {}            # → the human decision from the IHM
    if not approval.get("approved"):                  # → safety rule from the statement
        raise AgentError("Agent Release: no human approval, refusing to touch the cluster")

    # TODO (Fatima Zahra, week 1 → 2): use_mlflow_account("release"), download the model, build the
    # Docker image, push to the local registry, kubectl apply with a rolling update, watch the rollout,
    # roll back if unhealthy, set the alias "production" on the deployed version,
    # write a Markdown report to s3://mlflow-artifacts/release-reports/
    image = f"localhost:5001/{state['model_name']}:{state['model_version']}"   # → placeholder image name
    return {
        "release": {
            "image": image,
            "deployment": "adult-income-api",
            "status": "deployed",
            "rolled_back": False,
            "report_uri": f"s3://mlflow-artifacts/release-reports/{state['model_name']}-v{state['model_version']}.md",
        },
        "decisions": [
            decision("release", f"FAKE: deployed {image}", f"approved by {approval.get('by', '?')}"),
        ],
    }
