"""
scripts/verify_pipeline.py → checks that the agentic pipeline really works, and that a human
is asked for permission on EVERY run before anything is deployed

Usage (from the repo root, virtual environment active, platform started with docker compose up -d):
    python scripts/upload_dataset.py data/adult.csv          # once, so the file is in raw-data
    python scripts/verify_pipeline.py --key adult.csv
    python scripts/verify_pipeline.py --key adult.csv --runs 3     # more runs = more proof

What it does, for each run:
    1. starts a run on s3://raw-data/<key>
    2. checks that the run STOPPED at "waiting_approval" (Agent Release has not run, nothing deployed)
    3. checks that the decision log shows Data, Training, QA and the quality gate
    4. REJECTS the run with a comment, and checks that the status becomes "rejected"
       and that still nothing was deployed
It never approves anything, so it never touches Kubernetes. At the end it looks at MinIO and MLflow
and prints what you should see in the two browser consoles.
Exit code 0 = everything as expected, 1 = something is wrong.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os                                                       # noqa: E402

import requests                                                 # noqa: E402

from agents.common import load_dataset_config, s3_client, use_mlflow_account   # noqa: E402
from orchestrator.service import answer_approval, start_run     # noqa: E402

problems: list[str] = []
reached_approval = 0          # → runs that really paused for a human
gate_rejected = 0             # → runs the quality gate stopped before the approval step


def check(ok: bool, good: str, bad: str) -> bool:
    """→ Print one result line and remember failures."""
    print(f"  {'OK  ' if ok else 'FAIL'} {good if ok else bad}")
    if not ok:
        problems.append(bad)
    return ok


def check_services() -> None:
    print("\n[1] Services")
    minio = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
    mlflow_url = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    for name, url in (("MinIO", f"{minio}/minio/health/live"), ("MLflow", f"{mlflow_url}/health")):
        try:
            ok = requests.get(url, timeout=5).status_code < 500   # → any answer below 500 = the server is up
        except requests.RequestException:
            ok = False
        check(ok, f"{name} answers at {url}", f"{name} does not answer at {url} (docker compose up -d)")


def check_run(key: str, number: int) -> None:
    print(f"\n[2.{number}] Run {number} on raw-data/{key}")
    run = start_run({"bucket": "raw-data", "key": key, "triggered_by": "verify_pipeline.py"})
    state = run["state"]
    run_id, status = run["run_id"], state.get("status")
    print(f"  run id: {run_id}, status: {status}")

    if status == "failed":
        check(False, "", f"run failed before the approval: {state.get('error')}")
        return
    if status == "rejected" and state.get("gate_decision", {}).get("decision") == "reject":
        global gate_rejected
        gate_rejected += 1
        print(f"  NOTE the quality gate rejected this model ({state['gate_decision']['failed_rules']}); "
              "the approval step was not reached, which is also correct (nothing deployed).")
        check(not state.get("release"), "nothing was deployed", "a release exists although the gate rejected")
        return

    global reached_approval
    reached_approval += status == "waiting_approval"
    check(status == "waiting_approval", "the run is paused at the human approval step",
          f"the run did not wait for approval (status: {status})")
    check(run["waiting_at"] == ["approval"], "LangGraph is waiting at the 'approval' node",
          f"unexpected waiting point: {run['waiting_at']}")
    check(not state.get("release"), "Agent Release has NOT run (nothing deployed)",
          "Agent Release ran before any human approval")
    check(not state.get("approval"), "no approval recorded yet", "an approval exists without a human")

    agents = {d["agent"] for d in state.get("decisions", [])}
    for expected in ("data", "training", "qa", "quality_gate"):
        check(expected in agents, f"decision log has entries from '{expected}'",
              f"decision log has nothing from '{expected}'")
    check(bool(state.get("dataset_hash")) and bool(state.get("model_version")),
          f"dataset {str(state.get('dataset_hash'))[:19]}... and model v{state.get('model_version')} recorded",
          "dataset hash or model version missing from the state")

    # Reject: the run must end without deploying anything.
    final = answer_approval(run_id, approved=False, by="verify_pipeline.py",
                            comment="automatic verification, not a real release")["state"]
    check(final.get("status") == "rejected", "after a rejection the status is 'rejected'",
          f"status after rejection: {final.get('status')}")
    check(not final.get("release"), "still nothing deployed after the rejection",
          "a release exists after a rejection")


def show_storage_and_tracking() -> None:
    print("\n[3] What was stored")
    cfg = load_dataset_config()
    try:
        s3 = s3_client("qa")                               # → read-only on processed-data
        keys = [o["Key"] for o in s3.list_objects_v2(Bucket="processed-data").get("Contents", [])]
        check(bool(keys), f"processed-data holds {len(keys)} file(s), e.g. {keys[0] if keys else ''}",
              "processed-data is empty")
    except Exception as e:
        check(False, "", f"cannot list processed-data ({type(e).__name__}: {e})")
    try:
        from mlflow import MlflowClient
        use_mlflow_account("qa")                           # → read-only MLflow account
        versions = MlflowClient().search_model_versions(f"name='{cfg['model_name']}'")
        check(bool(versions), f"MLflow registry has {len(versions)} version(s) of {cfg['model_name']}",
              f"no registered model named {cfg['model_name']}")
        for v in sorted(versions, key=lambda v: int(v.version))[-3:]:
            tag = v.tags.get("dataset_hash") or MlflowClient().get_run(v.run_id).data.tags.get("dataset_hash", "?")
            print(f"       version {v.version}  aliases {list(v.aliases)}  dataset {tag[:19]}...")
    except Exception as e:
        check(False, "", f"cannot read MLflow ({type(e).__name__}: {e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the agentic pipeline and its human approval")
    parser.add_argument("--key", default="adult.csv", help="file already uploaded to raw-data")
    parser.add_argument("--runs", type=int, default=2, help="how many runs to try (each must ask for approval)")
    args = parser.parse_args()

    check_services()
    if not problems:
        for n in range(1, args.runs + 1):
            check_run(args.key, n)
        show_storage_and_tracking()

    print("\nIn the browser now:")
    print("  MinIO  http://localhost:9001 → raw-data (your CSV), processed-data/adult-income/<hash>/data.parquet,")
    print("         mlflow-artifacts (model files)")
    print("  MLflow http://localhost:5000 → experiment 'adult-income', one run per pipeline run with metrics")
    print("         and tags; Models → adult-income-classifier, alias 'staging' (never 'production' here)")
    print("  UI     streamlit run ui/app.py → the rejected runs, with every agent's decisions")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    if reached_approval == 0:                    # → nothing proved that a human is asked
        print(f"\nSERVICES OK, BUT THE APPROVAL STEP WAS NOT VERIFIED: the quality gate stopped "
              f"{gate_rejected} run(s) before it.\nFix the gate (see the rejected rules above) and run again.")
        sys.exit(2)
    print(f"\nALL CHECKS PASSED: {reached_approval} run(s) paused for a human approval and nothing was deployed.")


if __name__ == "__main__":
    main()