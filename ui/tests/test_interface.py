"""
ui/tests/test_interface.py → automated tests of the web interface

Run them from the repository folder:   python -m pytest
The first tests check the progress tracker logic (which step is done, current, stopped...).
The last ones open the real page with Streamlit's test tool, on a temporary database filled by
the orchestrator with stand-in agents: no MinIO, MLflow or browser needed.
"""

import copy
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest           # → runs a Streamlit page without a browser

from agents import data_agent, qa_agent, release_agent, training_agent
from agents.common import AgentError, decision
from orchestrator import notify as notify_module
from orchestrator.service import answer_approval, start_run
from ui import components as c

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "ui" / "app.py")                  # → AppTest needs the full path
EXAMPLE = json.loads((ROOT / "contracts" / "pipeline_state.example.json").read_text(encoding="utf-8"))
TRIGGER = {"bucket": "raw-data", "key": "adult.csv", "triggered_by": "test"}
STAND_INS = [  # → (agent module, agent name, keys the stand-in returns), as in the orchestrator tests
    (data_agent, "data", ["processed_uri", "dataset_hash", "row_count", "data_report"]),
    (training_agent, "training", ["mlflow_run_id", "model_name", "model_version", "model_uri", "metrics"]),
    (qa_agent, "qa", ["qa_report"]),
    (release_agent, "release", ["release"]),
]


@pytest.fixture(autouse=True)
def stand_in_agents(monkeypatch):
    """→ Every agent replaced by a stand-in returning the example values of the contracts."""
    for module, name, keys in STAND_INS:
        def run(state, name=name, keys=keys):
            output = {key: copy.deepcopy(EXAMPLE[key]) for key in keys}
            output["decisions"] = [decision(name, f"TEST: {name} done", "stand-in agent")]
            return output
        monkeypatch.setattr(module, "run", run)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """→ A temporary database and notification log; the page reads them too (ORCHESTRATOR_DB)."""
    monkeypatch.setattr(notify_module, "LOG_FILE", tmp_path / "notifications.log")
    monkeypatch.delenv("NOTIFY_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_DB", str(tmp_path / "runs.db"))
    return tmp_path / "runs.db"


def statuses(run):
    return [s["status"] for s in c.step_states(run["state"], run["waiting_at"])]


# --- tracker logic ---------------------------------------------------------------------------------
def test_tracker_waiting_run_is_at_the_approval_step(db):
    run = start_run(TRIGGER, run_id="run-test-waiting")
    assert run["run_id"] == "run-test-waiting"     # → the id chosen by the interface is kept
    assert statuses(run) == ["done", "done", "done", "done", "current", "pending"]
    assert "Waiting for your approval · step 5 of 6" in c.tracker(run)


def test_tracker_deployed_run_has_all_steps_done(db):
    run = start_run(TRIGGER)
    run = answer_approval(run["run_id"], approved=True, by="Fatima Zahra")
    assert statuses(run) == ["done"] * 6
    assert "100%" in c.tracker(run)


def test_tracker_shows_where_a_failed_run_stopped(db, monkeypatch):
    def broken(state):
        raise AgentError("column 'age' is missing")
    monkeypatch.setattr(training_agent, "run", broken)
    run = start_run(TRIGGER)
    assert statuses(run) == ["done", "stopped", "skipped", "skipped", "skipped", "skipped"]
    assert "Failed at Training" in c.tracker(run)


def test_tracker_rejected_by_a_human(db):
    run = start_run(TRIGGER)
    run = answer_approval(run["run_id"], approved=False, by="Aya Anam")
    assert statuses(run) == ["done", "done", "done", "done", "stopped", "skipped"]


def test_run_values_are_shown_as_text_not_html():
    assert c.esc('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"


def test_durations_are_readable():
    assert [c.duration(s) for s in (8, 75, 5000, 90000)] == ["8 s", "1 min 15 s", "1 h 23 min", "1 d 1 h"]


# --- the page itself -------------------------------------------------------------------------------
def page(view="Overview") -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["view"] = view
    return app.run()


def test_page_opens_on_an_empty_database(db):
    app = page()
    assert not app.exception
    assert "Run the pipeline" in [b.label for b in app.button]


def test_every_section_opens_with_runs_in_all_states(db, monkeypatch):
    waiting = start_run(TRIGGER)["run_id"]
    answer_approval(start_run(TRIGGER)["run_id"], approved=True, by="Fatima Zahra")
    answer_approval(start_run(TRIGGER)["run_id"], approved=False, by="Aya Anam")
    monkeypatch.setattr(training_agent, "run", lambda state: (_ for _ in ()).throw(AgentError("broken")))
    start_run(TRIGGER)
    for view in ("Overview", "Runs", "Notifications"):
        app = page(view)
        assert not app.exception, f"{view}: {app.exception}"
    app = page("Overview")
    assert any(waiting in m.value for m in app.markdown)   # → the waiting run is reviewed
    assert "Approve and deploy" in [b.label for b in app.button]


def test_approval_needs_a_name(db):
    start_run(TRIGGER)
    app = page("Overview")
    next(b for b in app.button if b.label == "Approve and deploy").click().run()
    assert any("Write your name" in e.value for e in app.error)
