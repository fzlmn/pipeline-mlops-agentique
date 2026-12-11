"""
scripts/try_contracts.py → runs the four agents in order on a shared state, without any server

Usage:
    python scripts/try_contracts.py

It shows how the hand-offs work: each agent receives the whole state, returns only its new keys,
and those keys are merged in. "decisions" lists are added end to end (that becomes the IHM's log).
While the agents are FAKE, this needs neither MinIO nor MLflow. When Aya's real agents are in,
the same script becomes a quick end-to-end test. The real orchestrator (LangGraph) does the same
merge, plus error handling and the human approval pause: see "python -m orchestrator".
"""

import json                                        # → print the final state as JSON
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                      # → so "agents" can be imported

from agents import data_agent, qa_agent, release_agent, training_agent   # → the four agents
from agents.common import now                                           # → timestamp helper
from quality_gate.gate import evaluate, load_policy                     # → the real quality gate


def merge(state: dict, update: dict) -> dict:
    """→ Add an agent's output to the state; decisions are appended, other keys overwritten."""
    decisions = state.get("decisions", []) + update.pop("decisions", [])   # → keep every decision in order
    return {**state, **update, "decisions": decisions}


def main() -> None:
    state = {                                      # → what the trigger provides at the start
        "run_id": "local-try",
        "trigger": {"bucket": "raw-data", "key": "adult.csv", "triggered_by": "manual"},
        "decisions": [],
        "status": "running",
    }
    for agent in (data_agent, training_agent, qa_agent):    # → Data → Training → QA
        state = merge(state, agent.run(state))

    state["gate_decision"] = evaluate(state["qa_report"], load_policy())   # → checks policy.yaml
    state["approval"] = {"approved": True, "by": "Fatima Zahra", "at": now(), "comment": "local test"}
    # → placeholder for the human clicking "Approve" in the IHM

    state = merge(state, release_agent.run(state))   # → only runs because approval is True
    state["status"] = "succeeded"
    print(json.dumps(state, indent=2))             # → the full shared state after a run


if __name__ == "__main__":
    main()
