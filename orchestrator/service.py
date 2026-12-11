"""
orchestrator/service.py → start, resume and read pipeline runs

The command line (python -m orchestrator ...), the web interface and the CI/CD trigger all use
these functions, so a run behaves the same whoever starts it.

Every run is saved in a SQLite file (orchestrator/runs.db by default, ignored by Git), one
"thread" per run. That is what lets a run wait for approval for hours and continue afterwards.
"""

import os                                          # → read ORCHESTRATOR_DB
import secrets                                     # → random part of the run id
import sqlite3                                     # → the database file holding the runs
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv                     # → load .env (passwords, NOTIFY_WEBHOOK_URL...)
from langgraph.checkpoint.sqlite import SqliteSaver   # → saves the state after every step
from langgraph.types import Command                # → used to resume a paused run with the answer

from agents.common import decision, now
from orchestrator.graph import build_graph

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DEFAULT_DB = ROOT / "orchestrator" / "runs.db"


def open_pipeline(db_path: str | Path | None = None):
    """→ The compiled graph, connected to the database of runs."""
    path = Path(db_path or os.getenv("ORCHESTRATOR_DB") or DEFAULT_DB)
    connection = sqlite3.connect(path, check_same_thread=False)
    # → check_same_thread=False: the web interface may use the connection from another thread
    return build_graph().compile(checkpointer=SqliteSaver(connection))


def config(run_id: str) -> dict:
    """→ LangGraph finds a saved run by its "thread_id": we use the run id."""
    return {"configurable": {"thread_id": run_id}}


def new_run_id() -> str:
    """→ e.g. "run-20261207-142530-a3f9": readable date + 4 random characters."""
    return f"run-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def start_run(trigger: dict, db_path=None, run_id: str | None = None) -> dict:
    """→ Start a new run and execute it until it ends or pauses for approval.
    trigger: {"bucket": "raw-data", "key": "adult.csv", "triggered_by": "..."}
    run_id: optional; the web interface chooses it so it can follow the run while it executes."""
    pipeline = open_pipeline(db_path)
    run_id = run_id or new_run_id()
    initial = {
        "run_id": run_id,
        "trigger": trigger,
        "status": "running",
        "started_at": now(),
        "decisions": [decision("orchestrator", "started the pipeline",
                               f"new file s3://{trigger.get('bucket')}/{trigger.get('key')} "
                               f"({trigger.get('triggered_by', 'manual')})")],
    }
    pipeline.invoke(initial, config(run_id))       # → runs Data, Training, QA, the gate... then stops
    return get_run(run_id, db_path)


def answer_approval(run_id: str, approved: bool, by: str, comment: str = "", db_path=None) -> dict:
    """→ Give the human answer to a run that waits for approval, and let it continue."""
    run = get_run(run_id, db_path)
    if run is None:
        raise ValueError(f"no run named {run_id}")
    if run["state"].get("status") != "waiting_approval":
        raise ValueError(f"{run_id} is not waiting for approval (status: {run['state'].get('status')})")
    pipeline = open_pipeline(db_path)
    pipeline.invoke(Command(resume={"approved": approved, "by": by, "comment": comment}), config(run_id))
    # → Command(resume=...) wakes up the paused approval step with this answer
    return get_run(run_id, db_path)


def get_run(run_id: str, db_path=None) -> dict | None:
    """→ The saved state of one run, or None if it doesn't exist."""
    snapshot = open_pipeline(db_path).get_state(config(run_id))
    if not snapshot.values:
        return None
    return {"run_id": run_id, "state": snapshot.values, "waiting_at": list(snapshot.next)}
    # → waiting_at: the step the run is paused at (["approval"]), or [] when it has ended


def list_runs(db_path=None) -> list[dict]:
    """→ Every run, newest first, with its status (for the interface and the "list" command)."""
    pipeline = open_pipeline(db_path)
    run_ids = {c.config["configurable"]["thread_id"] for c in pipeline.checkpointer.list(None)}
    runs = [get_run(run_id, db_path) for run_id in run_ids]
    return sorted((r for r in runs if r), key=lambda r: r["state"].get("started_at", ""), reverse=True)
