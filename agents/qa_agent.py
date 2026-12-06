"""
agents/qa_agent.py → Agent QA                                  (owner: Aya)

READS from the shared state:
    processed_uri, dataset_hash   → the clean dataset
    model_uri, model_version, mlflow_run_id, metrics → the candidate model
RETURNS:
    qa_report  → a dict in EXACTLY the format of contracts/qa_report.example.json
                 (the quality gate reads it through quality_gate/policy.yaml, so field names matter)
    decisions  → list of decision(...)
MUST DO (statement): non-regression tests (pytest), comparison with the model in production,
    robustness, fairness (Fairlearn); drift (Evidently) is suggested.
    The production model is the MLflow alias "production" of the same model name.
    On the first run there is none: put "production": null and "accuracy_delta_vs_production": null.
RIGHTS: s3_client("qa") → can read processed-data only. Models are loaded through MLflow.
        MLflow: call use_mlflow_account("qa") first → account agent-qa, read only
        (it can load models and read runs, but cannot log runs or change the model registry).
ON FAILURE: raise AgentError("clear message") only if QA itself crashes.
    A model that fails a check is NOT an error: report it, the quality gate decides.
"""

from agents.common import AgentError, decision, load_dataset_config, now  # → shared helpers


def run(state: dict) -> dict:
    cfg = load_dataset_config()                        # → sensitive_column, model_name, ...
    if not state.get("model_uri"):                     # → Agent Training must have produced a model
        raise AgentError("Agent QA: no candidate model in the state")

    # TODO (Aya): replace this FAKE block with the real work, for example:
    #   1. use_mlflow_account("qa"), then load the candidate with mlflow.sklearn.load_model(state["model_uri"])
    #      and the test data
    #   2. run the pytest suite (pytest.main([...])) and count passed / failed tests
    #   3. load "models:/<model_name>@production" if it exists and compare accuracy
    #   4. Evidently: drift between the previous dataset and this one → drift_share
    #   5. Fairlearn: demographic_parity_difference / equalized_odds_difference on cfg["sensitive_column"]
    #   6. robustness: add small noise to numeric columns, check accuracy barely moves
    qa_report = {
        "candidate": {
            "model_name": state["model_name"],
            "model_version": state["model_version"],
            "mlflow_run_id": state["mlflow_run_id"],
        },
        "dataset_hash": state["dataset_hash"],
        "tests": {"passed": 12, "failed": 0, "failed_names": []},
        "metrics": state["metrics"],
        "production": None,                            # → FAKE: pretend this is the first run
        "accuracy_delta_vs_production": None,
        "drift": {"drift_share": 0.07, "drifted_columns": ["capital_gain"]},
        "fairness": {
            "sensitive_column": cfg["sensitive_column"],
            "demographic_parity_difference": 0.08,
            "equalized_odds_difference": 0.06,
        },
        "robustness": {"passed": True, "details": "FAKE: accuracy drops by 0.004 with 5% noise"},
        "created_at": now(),
    }
    return {
        "qa_report": qa_report,
        "decisions": [
            decision("qa", "FAKE: no production model yet", "first run, comparison skipped"),
        ],
    }
