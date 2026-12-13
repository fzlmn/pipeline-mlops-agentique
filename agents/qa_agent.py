"""
agents/qa_agent.py → Agent QA                                  (owner: Aya)

READS from the shared state:
    processed_uri, dataset_hash   → the clean dataset
    model_uri, model_name, model_version, mlflow_run_id, metrics → the candidate model
RETURNS:
    qa_report  → EXACTLY the format of contracts/qa_report.example.json
    decisions  → list of decision(...)
RIGHTS: s3_client("qa") reads processed-data only; MLflow account agent-qa is READ ONLY.
ON FAILURE: AgentError only if QA itself crashes. A model that fails a check is NOT an error:
    it is reported, and the quality gate decides.

Small functions, each testable alone:
    run_tests()           → pytest suite in tests/test_model_quality.py
    compare_production()  → candidate vs the model with alias "production"
    compute_drift()       → Evidently (with a simple fallback)
    compute_fairness()    → Fairlearn
    check_robustness()    → accuracy with noise on numeric columns
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow import MlflowClient
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.metrics import accuracy_score, f1_score

from agents.common import AgentError, ROOT, decision, load_dataset_config, now, s3_client, use_mlflow_account
from agents.ml_utils import feature_columns, load_processed, split_data

NOISE_LEVEL = 0.05          # → each numeric value is multiplied by (1 + noise), noise ~ 5% (relative noise)
MAX_ACCURACY_DROP = 0.03    # → robustness passes if accuracy falls by 0.03 or less (policy v2)MAX_ACCURACY_DROP = 0.02    # → robustness passes if accuracy falls by 0.02 or less
DRIFT_THRESHOLD = 0.1       # → same threshold Evidently uses for a column to count as drifted
TESTS_FILE = ROOT / "tests" / "test_model_quality.py"


# ============================================================================
# 1. pytest: non-regression tests
# ============================================================================
class _Plugin:
    """→ gives the fixtures to the tests and counts the results."""

    def __init__(self, model, X_test, y_test, cfg, metrics):
        self._values = dict(model=model, X_test=X_test, y_test=y_test, cfg=cfg, metrics=metrics)
        self.passed, self.failed = 0, []

    @pytest.fixture
    def model(self): return self._values["model"]
    @pytest.fixture
    def X_test(self): return self._values["X_test"]
    @pytest.fixture
    def y_test(self): return self._values["y_test"]
    @pytest.fixture
    def cfg(self): return self._values["cfg"]
    @pytest.fixture
    def metrics(self): return self._values["metrics"]

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and report.failed):
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed.append(report.nodeid.split("::")[-1])


def run_tests(model, X_test, y_test, cfg, metrics) -> dict:
    plugin = _Plugin(model, X_test, y_test, cfg, metrics)
    pytest.main([str(TESTS_FILE), "-q", "-p", "no:cacheprovider", "--import-mode=importlib",
                 "--disable-warnings", "--no-header", "-rN"], plugins=[plugin])
    return {"passed": plugin.passed, "failed": len(plugin.failed), "failed_names": plugin.failed}


# ============================================================================
# 2. Comparison with the production model
# ============================================================================
def find_production(client: MlflowClient, model_name: str):
    """→ the model version that has the alias 'production', or None on the first run."""
    try:
        return client.get_model_version_by_alias(model_name, "production")
    except Exception:
        return None


def compare_production(client, cfg, X_test, y_test, candidate_accuracy):
    """Return (production dict or None, accuracy_delta or None, production model version or None)."""
    prod = find_production(client, cfg["model_name"])
    if prod is None:
        return None, None, None
    prod_model = mlflow.sklearn.load_model(f"models:/{cfg['model_name']}/{prod.version}")
    pred = prod_model.predict(X_test)
    prod_acc = round(float(accuracy_score(y_test, pred)), 4)
    prod_f1 = round(float(f1_score(y_test, pred)), 4)
    return ({"model_version": str(prod.version), "accuracy": prod_acc, "f1": prod_f1},
            round(float(candidate_accuracy - prod_acc), 4) + 0.0, prod)   # → "+ 0.0" turns -0.0 into 0.0


# ============================================================================
# 3. Drift
# ============================================================================
def _drift_fallback(ref, cur, cols_num, cols_cat) -> tuple[float, list]:
    """Same idea as Evidently, written by hand: normalised Wasserstein (numbers), Jensen-Shannon (text)."""
    drifted = []
    for c in cols_num:
        scale = ref[c].std() or 1.0
        if wasserstein_distance(ref[c], cur[c]) / scale >= DRIFT_THRESHOLD:
            drifted.append(c)
    for c in cols_cat:
        cats = sorted(set(ref[c]) | set(cur[c]))
        p = ref[c].value_counts(normalize=True).reindex(cats, fill_value=0)
        q = cur[c].value_counts(normalize=True).reindex(cats, fill_value=0)
        if jensenshannon(p, q) >= DRIFT_THRESHOLD:
            drifted.append(c)
    return len(drifted) / (len(cols_num) + len(cols_cat)), drifted


def compute_drift(ref, cur, cfg) -> tuple[dict, str]:
    """Return ({"drift_share", "drifted_columns"}, tool name). Evidently first, fallback if it breaks."""
    cols = feature_columns(cfg)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        snap = Report([DataDriftPreset()]).run(current_data=cur[cols], reference_data=ref[cols]).dict()
        share, drifted = None, []
        for m in snap["metrics"]:
            if m["metric_name"].startswith("DriftedColumnsCount"):
                share = float(m["value"]["share"])
            elif m["config"].get("type", "").endswith("ValueDrift"):
                method, thr, val = m["config"].get("method", ""), m["config"]["threshold"], m["value"]
                is_drift = val >= thr if "distance" in method.lower() else val < thr   # → p-value tests drift when small
                if is_drift:
                    drifted.append(m["config"]["column"])
        if share is None:
            raise ValueError("no drift share in the Evidently report")
        return {"drift_share": round(share, 4), "drifted_columns": drifted}, "Evidently"
    except Exception:
        share, drifted = _drift_fallback(ref, cur, cfg["expected_columns"]["numeric"],
                                         cfg["expected_columns"]["categorical"])
        return {"drift_share": round(share, 4), "drifted_columns": drifted}, "built-in fallback"


# ============================================================================
# 4. Fairness
# ============================================================================
def compute_fairness(model, X_test, y_test, cfg) -> dict:
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
    sensitive = cfg["sensitive_column"]
    pred = model.predict(X_test)
    groups = X_test[sensitive]
    return {
        "sensitive_column": sensitive,
        "demographic_parity_difference": round(float(
            demographic_parity_difference(y_test, pred, sensitive_features=groups)), 4),
        "equalized_odds_difference": round(float(
            equalized_odds_difference(y_test, pred, sensitive_features=groups)), 4),
    }


# ============================================================================
# 5. Robustness
# ============================================================================
def check_robustness(model, X_test, y_test, cfg) -> dict:
    """Add small RELATIVE noise to the numeric columns; accuracy should barely move.

    Relative (value x (1 + noise)) and not additive: capital_gain is 0 for 90% of people, and adding
    noise to a 0 would invent a capital gain that cannot exist, which is not a realistic error."""
    rng = np.random.default_rng(cfg["random_seed"])
    noisy = X_test.copy()
    for c in cfg["expected_columns"]["numeric"]:
        noisy[c] = noisy[c] * (1 + rng.normal(0, NOISE_LEVEL, size=len(noisy)))
    clean_acc = accuracy_score(y_test, model.predict(X_test))
    noisy_acc = accuracy_score(y_test, model.predict(noisy))
    drop = round(float(clean_acc - noisy_acc), 4)
    return {"passed": bool(drop <= MAX_ACCURACY_DROP),
            "details": f"accuracy changes by {-drop:+.4f} when {NOISE_LEVEL:.0%} relative noise is added to numeric "
                       f"columns (allowed drop: {MAX_ACCURACY_DROP})"}


# ============================================================================
# 6. run()
# ============================================================================
def run(state: dict) -> dict:
    cfg = load_dataset_config()
    if not state.get("model_uri"):
        raise AgentError("Agent QA: no candidate model in the state")
    decisions = []

    try:
        s3 = s3_client("qa")
        df = load_processed(s3, state["processed_uri"], state.get("dataset_hash"))
        _, X_test, _, y_test = split_data(df, cfg)           # → the SAME test rows as Agent Training
        use_mlflow_account("qa")
        client = MlflowClient()
        model = mlflow.sklearn.load_model(state["model_uri"])

        # 1. tests
        tests = run_tests(model, X_test, y_test, cfg, state["metrics"])
        decisions.append(decision(
            "qa", f"ran the pytest suite: {tests['passed']} passed, {tests['failed']} failed",
            "non-regression tests on the candidate (valid outputs, unseen categories, beats the baseline, "
            "metrics match training)" + (f"; failed: {tests['failed_names']}" if tests["failed_names"] else "")))

        # 2. production comparison
        candidate_acc = float(accuracy_score(y_test, model.predict(X_test)))
        production, delta, prod_version = compare_production(client, cfg, X_test, y_test, candidate_acc)
        decisions.append(decision(
            "qa",
            "no model has the alias 'production' yet: comparison skipped" if production is None
            else f"compared with production version {production['model_version']}: accuracy delta {delta:+.4f}",
            "first run, the quality gate skips this rule" if production is None
            else "both models are scored on the same test rows"))

        # 3. drift (previous dataset vs this one; on the first run: train rows vs test rows)
        X_train, X_test_all, _, _ = split_data(df, cfg)
        ref, cur, ref_name = X_train, X_test_all, "the training rows vs the test rows (first run)"
        if prod_version is not None:
            prod_run = client.get_run(prod_version.run_id)
            prod_uri, prod_hash = prod_run.data.tags.get("processed_uri"), prod_run.data.tags.get("dataset_hash")
            if prod_uri and prod_hash and prod_hash != state["dataset_hash"]:
                ref = load_processed(s3, prod_uri)[feature_columns(cfg)]
                cur, ref_name = df[feature_columns(cfg)], f"the production dataset {prod_hash[:19]}... vs the new one"
        drift, tool = compute_drift(ref, cur, cfg)
        decisions.append(decision(
            "qa", f"measured drift with {tool}: {drift['drift_share']:.0%} of columns drifted",
            f"compared {ref_name}; drifted columns: {drift['drifted_columns'] or 'none'}"))

        # 4. fairness
        fairness = compute_fairness(model, X_test, y_test, cfg)
        decisions.append(decision(
            "qa", f"fairness on '{fairness['sensitive_column']}': demographic parity difference "
                  f"{fairness['demographic_parity_difference']}, equalized odds difference "
                  f"{fairness['equalized_odds_difference']}",
            "measured with Fairlearn on the test rows; the gate rejects an equalized odds gap of 0.15 or more and warns on a parity gap of 0.1 or more"))

        # 5. robustness
        robustness = check_robustness(model, X_test, y_test, cfg)
        decisions.append(decision("qa", f"robustness {'passed' if robustness['passed'] else 'FAILED'}",
                                  robustness["details"]))
    except AgentError:
        raise
    except Exception as e:                                   # → QA itself crashed (not a failed check)
        raise AgentError(f"Agent QA: crashed ({type(e).__name__}: {e})")

    qa_report = {
        "candidate": {"model_name": state["model_name"], "model_version": state["model_version"],
                      "mlflow_run_id": state["mlflow_run_id"]},
        "dataset_hash": state["dataset_hash"],
        "tests": tests,
        "metrics": state["metrics"],
        "production": production,
        "accuracy_delta_vs_production": delta,
        "drift": drift,
        "fairness": fairness,
        "robustness": robustness,
        "created_at": now(),
    }
    return {"qa_report": qa_report, "decisions": decisions}
def run_tests(model, X_test, y_test, cfg, metrics) -> dict:
    if not TESTS_FILE.exists():                      # → never pass silently if the file is missing
        raise AgentError(f"Agent QA: test file not found: {TESTS_FILE}")
    plugin = _Plugin(model, X_test, y_test, cfg, metrics)
    pytest.main([str(TESTS_FILE), "-q", "-p", "no:cacheprovider", "--import-mode=importlib",
                 "--disable-warnings", "--no-header", "-rN"], plugins=[plugin])
    if plugin.passed + len(plugin.failed) == 0:      # → pytest started but ran nothing
        raise AgentError("Agent QA: pytest ran 0 tests")
    return {"passed": plugin.passed, "failed": len(plugin.failed), "failed_names": plugin.failed}