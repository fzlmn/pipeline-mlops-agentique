"""
orchestrator/graph.py → the pipeline as a LangGraph graph

    data → training → qa → quality gate → human approval → release → finish
                                      ↘ reject ↘ rejected / any failure → finish

Each box is a "node": a function that receives the shared state and returns only the keys it
changes. LangGraph merges them into the state and saves the state after every node (in a SQLite
file, see service.py), so a run can stop at the approval step and continue later, even after
the program was closed.

Rules enforced here (from the statement and contracts/README.md):
    - an agent that fails (raises an error) stops the pipeline, and the team is notified;
    - an agent may only return its own keys (anything else stops the run);
    - a rejected quality gate stops the run; nothing is deployed;
    - Agent Release only runs after a human approved.
"""

import operator                                    # → operator.add = "join two lists"
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph   # → the graph builder and its start/end points
from langgraph.types import interrupt              # → pauses the run until a human answers

from agents import data_agent, qa_agent, release_agent, training_agent
from agents.common import AgentError, decision, now
from orchestrator.notify import notify
from quality_gate.gate import evaluate, load_policy


class PipelineState(TypedDict, total=False):
    """→ The shared state (see contracts/README.md). total=False: keys appear as the run goes."""
    run_id: str
    trigger: dict
    status: str                                    # → running, waiting_approval, rejected, failed, succeeded
    started_at: str
    finished_at: str
    error: dict                                    # → which agent failed and why
    processed_uri: str
    dataset_hash: str
    row_count: int
    data_report: dict
    mlflow_run_id: str
    model_name: str
    model_version: str
    model_uri: str
    metrics: dict
    qa_report: dict
    gate_decision: dict
    approval: dict
    release: dict
    decisions: Annotated[list, operator.add]
    # → "Annotated[list, operator.add]": when a node returns "decisions", LangGraph ADDS them
    #   to the existing list instead of replacing it, so the log keeps every decision in order


AGENTS = {                                         # → node name: (agent module, keys it may return)
    "data": (data_agent, {"processed_uri", "dataset_hash", "row_count", "data_report"}),
    "training": (training_agent, {"mlflow_run_id", "model_name", "model_version", "model_uri", "metrics"}),
    "qa": (qa_agent, {"qa_report"}),
    "release": (release_agent, {"release"}),
}


def failure(agent: str, message: str) -> dict:
    """→ What a node returns when its agent failed: the run is marked failed, with the reason."""
    return {
        "status": "failed",
        "error": {"agent": agent, "message": message, "at": now()},
        "decisions": [decision("orchestrator", f"stopped the pipeline at Agent {agent.capitalize()}", message)],
    }


def agent_node(name: str):
    """→ Build the node that runs one agent, with error handling and the "own keys only" check."""
    module, own_keys = AGENTS[name]

    def node(state: PipelineState) -> dict:
        try:
            output = module.run(dict(state))       # → the agent gets a copy: it cannot edit the state itself
        except AgentError as err:                  # → the agent stopped on purpose, with a clear message
            return failure(name, str(err))
        except Exception as err:                   # → any unexpected crash: say what kind of error it was
            return failure(name, f"unexpected {type(err).__name__}: {err}")
            # → e.g. "unexpected KeyError: 'AGENT_DATA_ACCESS_KEY'" (a missing line in .env)
        foreign = set(output) - own_keys - {"decisions"}
        if foreign:                                # → the agent tried to write keys it doesn't own
            return failure(name, f"returned keys it does not own: {sorted(foreign)}")
        return output

    return node


def gate_node(state: PipelineState) -> dict:
    """→ Check the QA report against quality_gate/policy.yaml."""
    result = evaluate(state["qa_report"], load_policy())
    if result["decision"] == "reject":
        why = "failed rules: " + ", ".join(result["failed_rules"])
        return {"gate_decision": result, "status": "rejected",
                "decisions": [decision("quality_gate", "rejected the model", why)]}
    why = "all rules passed" + (f", warnings: {', '.join(result['warnings'])}" if result["warnings"] else "")
    notify(state["run_id"], "waiting_approval",
           f"model {state.get('model_name')} v{state.get('model_version')} passed the quality gate; "
           "waiting for a human approval")
    return {"gate_decision": result, "status": "waiting_approval",
            "decisions": [decision("quality_gate", "passed the model", why)]}


def approval_node(state: PipelineState) -> dict:
    """→ Pause the run until a human approves or rejects it (in the interface or the CLI).
    interrupt() saves the run and stops here; the answer comes back when the run is resumed.
    Nothing is placed before interrupt(): LangGraph runs this node again from the top on resume."""
    answer = interrupt({
        "question": f"Deploy model {state.get('model_name')} version {state.get('model_version')}?",
        "gate_decision": state.get("gate_decision"),
    })
    approved = bool(answer.get("approved"))
    approval = {"approved": approved, "by": answer.get("by", "unknown"), "at": now(),
                "comment": answer.get("comment", "")}
    return {
        "approval": approval,
        "status": "running" if approved else "rejected",
        "decisions": [decision("human", "approved the release" if approved else "rejected the release",
                               approval["comment"] or f"by {approval['by']}")],
    }


def finish_node(state: PipelineState) -> dict:
    """→ Last step of every run: set the final status and notify the team."""
    status = state.get("status", "running")
    release = state.get("release") or {}
    if status == "running":                        # → nothing stopped the run
        status = "failed" if release.get("rolled_back") else "succeeded"
    if status == "failed":
        error = state.get("error") or {"agent": "release", "message": "new version unhealthy, rolled back"}
        message = error["message"]
        if not message.lower().startswith("agent"):   # → say which agent, unless the message already does
            message = f"Agent {error['agent'].capitalize()}: {message}"
    elif status == "rejected":
        gate = state.get("gate_decision") or {}
        message = ("quality gate rejected: " + ", ".join(gate.get("failed_rules", []))
                   if gate.get("decision") == "reject" else "release rejected by a human")
    else:
        message = f"deployed {release.get('image')} ({release.get('deployment')})"
    notify(state["run_id"], status, message)
    return {"status": status, "finished_at": now()}


def go_on_or_finish(next_node: str):
    """→ Routing after a step: continue to next_node, or go straight to "finish" if the run
    failed or was rejected (that is how one failure stops the whole pipeline)."""
    def route(state: PipelineState) -> str:
        return "finish" if state.get("status") in ("failed", "rejected") else next_node
    return route


def build_graph() -> StateGraph:
    """→ Assemble the nodes and the arrows between them."""
    graph = StateGraph(PipelineState)
    for name in AGENTS:
        graph.add_node(name, agent_node(name))     # → data, training, qa, release
    graph.add_node("quality_gate", gate_node)
    graph.add_node("approval", approval_node)
    graph.add_node("finish", finish_node)

    graph.add_edge(START, "data")                  # → every run starts with Agent Data
    steps = ["data", "training", "qa", "quality_gate", "approval", "release"]
    for current, following in zip(steps, steps[1:]):
        graph.add_conditional_edges(current, go_on_or_finish(following), [following, "finish"])
        # → after each step: either the next step, or "finish" if something stopped the run
    graph.add_edge("release", "finish")            # → after Release, always finish
    graph.add_edge("finish", END)
    return graph
