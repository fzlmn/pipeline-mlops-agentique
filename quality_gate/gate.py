"""
quality_gate/gate.py → the quality gate engine: checks a QA report against policy.yaml

The rules live in quality_gate/policy.yaml, not here: this file only knows HOW to check a rule.
For each rule it reads one value in the QA report (e.g. "fairness.demographic_parity_difference"),
compares it with the threshold, and records the result. Then:
    any failed rule with on_fail: reject → decision "reject" (nothing is deployed)
    a failed rule with on_fail: warn     → still "pass", but the warning is shown to the approver
Safety first: a value that is missing from the report counts as a FAILED rule, unless the rule
says skip_if_missing (e.g. no production model to compare with on the very first run).

Usage from Python:
    from quality_gate.gate import evaluate, load_policy
    gate_decision = evaluate(qa_report, load_policy())
"""

import operator                                    # → Python's comparison functions (==, <, >= ...)
from datetime import datetime, timezone            # → timestamp of the decision
from pathlib import Path                           # → build the path to policy.yaml

import yaml                                        # → read policy.yaml

ROOT = Path(__file__).resolve().parents[1]         # → the repository folder
DEFAULT_POLICY = ROOT / "quality_gate" / "policy.yaml"   # → the policy used by the pipeline

OPERATORS = {                                      # → the operators a rule may use, and what they mean
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
ON_FAIL = {"reject", "warn"}                       # → the two allowed reactions to a failed rule
MISSING = object()                                 # → marker for "this field is not in the report"


def load_policy(path: Path = DEFAULT_POLICY) -> dict:
    """→ Read policy.yaml and check that every rule is well written (fail early, not mid-run)."""
    with open(path, encoding="utf-8") as f:
        policy = yaml.safe_load(f)
    for rule in policy.get("rules", []):
        for key in ("id", "field", "operator", "threshold", "on_fail"):
            if key not in rule:
                raise ValueError(f"policy.yaml: rule {rule.get('id', '?')} has no '{key}'")
        if rule["operator"] not in OPERATORS:
            raise ValueError(f"policy.yaml: rule {rule['id']} uses unknown operator {rule['operator']!r}")
        if rule["on_fail"] not in ON_FAIL:
            raise ValueError(f"policy.yaml: rule {rule['id']} has on_fail {rule['on_fail']!r} (reject or warn)")
    path = Path(path).resolve()
    policy["_file"] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    # → remember which file the rules came from, e.g. "quality_gate/policy.yaml" (for traceability)
    return policy


def read_field(report: dict, dotted_path: str):
    """→ Follow a dotted path in the report: "fairness.demographic_parity_difference"
    reads report["fairness"]["demographic_parity_difference"]. Returns MISSING if absent."""
    value = report
    for part in dotted_path.split("."):
        if not isinstance(value, dict) or part not in value:
            return MISSING
        value = value[part]
    return MISSING if value is None else value     # → null in the report counts as missing


def check_rule(rule: dict, report: dict) -> dict:
    """→ Check one rule and return its line for "checked_rules"."""
    value = read_field(report, rule["field"])
    line = {"id": rule["id"], "field": rule["field"], "value": None if value is MISSING else value}
    if value is MISSING:
        if rule.get("skip_if_missing", False):
            return {**line, "ok": True, "skipped": True, "reason": "value missing, rule skipped"}
        return {**line, "ok": False, "reason": "value missing from the QA report"}   # → fail safe
    try:
        ok = OPERATORS[rule["operator"]](value, rule["threshold"])   # → e.g. 0.08 < 0.1 → True
    except TypeError:                              # → e.g. comparing a text with a number
        return {**line, "ok": False, "reason": f"cannot compare {value!r} with {rule['threshold']!r}"}
    return {**line, "ok": bool(ok)}


def evaluate(qa_report: dict, policy: dict) -> dict:
    """→ Check every rule of the policy against the QA report and return the gate decision
    (the format of contracts/gate_decision.example.json)."""
    checked, failed, warnings = [], [], []
    for rule in policy["rules"]:
        line = check_rule(rule, qa_report)
        checked.append(line)
        if not line["ok"]:
            (warnings if rule["on_fail"] == "warn" else failed).append(rule["id"])
            # → a "warn" rule only adds a warning; a "reject" rule blocks the release
    return {
        "decision": "reject" if failed else "pass",
        "failed_rules": failed,
        "warnings": warnings,
        "checked_rules": checked,
        "policy_file": policy.get("_file", "quality_gate/policy.yaml"),
        "policy_version": policy.get("version"),   # → which version of the rules decided
        "decided_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
