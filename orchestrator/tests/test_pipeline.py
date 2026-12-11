"""
orchestrator/tests/test_pipeline.py → automated tests of the orchestrator's rules

Run them from the repository folder:   python -m pytest
These tests check the ORCHESTRATOR (order, pause, failures, rights), not the agents' ML work.
So every agent is replaced by a stand-in that returns the example values of
contracts/pipeline_state.example.json: the tests need neither MinIO, MLflow nor data, and
they stay valid whatever the real agents do. Some tests then swap one stand-in for a broken or
cheating version to check the safety rules.
"""

import copy
import json
from pathlib import Path

import pytest

from agents import data_agent, qa_agent, release_agent, training_agent
from agents.common import AgentError, decision
from orchestrator import notify as notify_module
from orchestrator.service import answer_approval, get_run, list_runs, start_run

TRIGGER = {"bucket": "raw-data", "key": "adult.csv", "triggered_by": "test"}
ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((ROOT / "contracts" / "pipeline_state.example.json").read_text(encoding="utf-8"))
# → a complete example run from the contracts: the stand-ins return its values

STAND_INS = [  # → (agent module, agent name, keys the stand-in returns)
    (data_agent, "data", ["processed_uri", "dataset_hash", "row_count", "data_report"]),
    (training_agent, "training", ["mlflow_run_id", "model_name", "model_version", "model_uri", "metrics"]),
    (qa_agent, "qa", ["qa_report"]),
    (release_agent, "release", ["release"]),
]


def stand_in(name: str, keys: list[str]):
    """→ A fake agent: returns its keys from the example run, plus one decision."""
    def run(state: dict) -> dict:
        output = {key: copy.deepcopy(EXAMPLE[key]) for key in keys}
        output["decisions"] = [decision(name, f"TEST: {name} done", "stand-in agent for the tests")]
        return output
    return run


@pytest.fixture(autouse=True)
def stand_in_agents(monkeypatch):
    """→ autouse: applied to every test. Replaces the real agents by their stand-ins."""
    for module, name, keys in STAND_INS:
        monkeypatch.setattr(module, "run", stand_in(name, keys))


@pytest.fixture
def db(tmp_path, monkeypatch):
    """→ A temporary database of runs and notification log for each test, no webhook."""
    monkeypatch.setattr(notify_module, "LOG_FILE", tmp_path / "notifications.log")
    monkeypatch.delenv("NOTIFY_WEBHOOK_URL", raising=False)
    return tmp_path / "runs.db"


def notifications(db):
    """→ The statuses notified during the test, in order."""
    log = db.parent / "notifications.log"
    return [json.loads(line)["status"] for line in log.read_text(encoding="utf-8").splitlines()]


def agents_in_log(state):
    """→ Who wrote in the decision log, in order (an agent may log several decisions in a row)."""
    return list(dict.fromkeys(d["agent"] for d in state["decisions"]))


def test_good_run_waits_for_approval_then_deploys(db):
    run = start_run(TRIGGER, db_path=db)
    state = run["state"]
    assert state["status"] == "waiting_approval" and run["waiting_at"] == ["approval"]
    assert "release" not in state                  # → nothing deployed before the approval

    run = answer_approval(run["run_id"], approved=True, by="Fatima Zahra", comment="looks good", db_path=db)
    state = run["state"]
    assert state["status"] == "succeeded" and run["waiting_at"] == []
    assert state["approval"]["approved"] is True and state["approval"]["by"] == "Fatima Zahra"
    assert state["release"]["status"] == "deployed" and "finished_at" in state
    assert agents_in_log(state) == ["orchestrator", "data", "training", "qa", "quality_gate", "human", "release"]
    assert notifications(db) == ["waiting_approval", "succeeded"]


def test_human_rejection_stops_before_release(db):
    run = start_run(TRIGGER, db_path=db)
    state = answer_approval(run["run_id"], approved=False, by="Aya", comment="wait for more data",
                            db_path=db)["state"]
    assert state["status"] == "rejected" and "release" not in state
    assert notifications(db)[-1] == "rejected"


def test_quality_gate_rejection_skips_approval(db, monkeypatch):
    real_run = qa_agent.run

    def unfair_qa(state):                          # → same QA, but the model is unfair
        output = real_run(state)
        output["qa_report"]["fairness"]["demographic_parity_difference"] = 0.25
        return output

    monkeypatch.setattr(qa_agent, "run", unfair_qa)
    run = start_run(TRIGGER, db_path=db)
    state = run["state"]
    assert state["status"] == "rejected" and run["waiting_at"] == []
    assert state["gate_decision"]["failed_rules"] == ["fairness"]
    assert "approval" not in state and "release" not in state


def test_agent_failure_stops_pipeline_and_notifies(db, monkeypatch):
    def broken_training(state):
        raise AgentError("Agent Training: processed dataset is empty")

    monkeypatch.setattr(training_agent, "run", broken_training)
    state = start_run(TRIGGER, db_path=db)["state"]
    assert state["status"] == "failed"
    assert state["error"]["agent"] == "training"
    assert "qa_report" not in state                # → QA never ran
    assert notifications(db) == ["failed"]


def test_unexpected_crash_is_also_caught(db, monkeypatch):
    monkeypatch.setattr(data_agent, "run", lambda state: 1 / 0)   # → a bug, not an AgentError
    state = start_run(TRIGGER, db_path=db)["state"]
    assert state["status"] == "failed" and state["error"]["agent"] == "data"
    assert state["error"]["message"].startswith("unexpected ZeroDivisionError")   # → readable reason


def test_agent_cannot_write_other_agents_keys(db, monkeypatch):
    real_run = data_agent.run

    def cheating_data(state):                      # → tries to approve the release itself
        return {**real_run(state), "approval": {"approved": True, "by": "Agent Data"}}

    monkeypatch.setattr(data_agent, "run", cheating_data)
    state = start_run(TRIGGER, db_path=db)["state"]
    assert state["status"] == "failed" and "approval" not in state
    assert "does not own" in state["error"]["message"]


def test_finished_run_cannot_be_approved(db):
    run = start_run(TRIGGER, db_path=db)
    answer_approval(run["run_id"], approved=False, by="Aya", db_path=db)
    with pytest.raises(ValueError):
        answer_approval(run["run_id"], approved=True, by="Aya", db_path=db)


def test_runs_are_listed_newest_first(db):
    first = start_run(TRIGGER, db_path=db)["run_id"]
    second = start_run(TRIGGER, db_path=db)["run_id"]
    ids = [run["run_id"] for run in list_runs(db_path=db)]
    assert set(ids) == {first, second} and get_run("run-unknown", db_path=db) is None
