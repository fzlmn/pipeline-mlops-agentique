"""
quality_gate/tests/test_gate.py → automated tests of the quality gate engine

Run them from the repository folder:   python -m pytest
Each test builds a QA report, runs the gate on the real policy.yaml, and checks the decision.
"""

import copy                                        # → copy the example report before changing it
import json
from pathlib import Path

import pytest                                      # → the test framework

from quality_gate.gate import evaluate, load_policy

ROOT = Path(__file__).resolve().parents[2]         # → the repository folder
EXAMPLE = json.loads((ROOT / "contracts" / "qa_report.example.json").read_text(encoding="utf-8"))
# → the example QA report from the contracts: a good model that should pass


@pytest.fixture
def report():
    """→ A fresh copy of the good example report for each test."""
    return copy.deepcopy(EXAMPLE)


@pytest.fixture
def policy():
    """→ The real rules of the project."""
    return load_policy()


def test_policy_file_is_valid(policy):
    assert {rule["id"] for rule in policy["rules"]} == {
        "tests_pass", "not_worse_than_production", "fairness", "demographic_parity", "robustness", "drift"}


def test_good_model_passes(report, policy):
    result = evaluate(report, policy)
    assert result["decision"] == "pass"
    assert result["failed_rules"] == [] and result["warnings"] == []
    assert len(result["checked_rules"]) == 6       # → every rule was checked


def test_failed_test_rejects(report, policy):
    report["tests"]["failed"] = 2
    assert evaluate(report, policy)["failed_rules"] == ["tests_pass"]


def test_worse_than_production_rejects(report, policy):
    report["accuracy_delta_vs_production"] = -0.02  # → new model 2 points worse
    result = evaluate(report, policy)
    assert result["decision"] == "reject" and result["failed_rules"] == ["not_worse_than_production"]


def test_unfair_model_rejects(report, policy):
    report["fairness"]["equalized_odds_difference"] = 0.2   # → the model's errors differ a lot between groups
    result = evaluate(report, policy)
    assert result["decision"] == "reject" and result["failed_rules"] == ["fairness"]


def test_parity_gap_only_warns(report, policy):
    report["fairness"]["demographic_parity_difference"] = 0.19   # → like the real data: 30% of men vs 11% of women
    result = evaluate(report, policy)
    assert result["decision"] == "pass" and result["warnings"] == ["demographic_parity"]


def test_robustness_failure_rejects(report, policy):
    report["robustness"]["passed"] = False
    assert evaluate(report, policy)["failed_rules"] == ["robustness"]


def test_drift_only_warns(report, policy):
    report["drift"]["drift_share"] = 0.3           # → a lot of drift, but the rule only warns
    result = evaluate(report, policy)
    assert result["decision"] == "pass" and result["warnings"] == ["drift"]


def test_first_run_skips_production_comparison(report, policy):
    report["production"] = None                    # → no model in production yet
    report["accuracy_delta_vs_production"] = None
    result = evaluate(report, policy)
    line = next(r for r in result["checked_rules"] if r["id"] == "not_worse_than_production")
    assert result["decision"] == "pass" and line["skipped"] is True


def test_missing_value_rejects(report, policy):
    del report["fairness"]                         # → QA forgot the fairness check
    result = evaluate(report, policy)
    assert result["decision"] == "reject" and "fairness" in result["failed_rules"]


def test_wrong_type_rejects(report, policy):
    report["tests"]["failed"] = "none"             # → text instead of a number
    assert "tests_pass" in evaluate(report, policy)["failed_rules"]


def test_bad_policy_is_refused(tmp_path):
    bad = tmp_path / "policy.yaml"
    bad.write_text("version: 1\nrules:\n  - {id: x, field: a, operator: '=~', threshold: 1, on_fail: reject}\n",
                   encoding="utf-8")
    with pytest.raises(ValueError):                # → an unknown operator is caught when loading
        load_policy(bad)
