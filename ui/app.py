"""
ui/app.py → the web interface: follow the runs, read every decision, approve or reject releases

Start it from the repository folder (with .venv active and Docker running):
    streamlit run ui/app.py
then open http://localhost:8501

It calls the same functions as the command line (orchestrator/service.py), so approving here is
exactly the same as "python -m orchestrator approve". Streamlit runs this whole file again from the
top after every click: each run of the file redraws the page with the latest state.
"""

import json                                        # → read the notifications history
import sys
from pathlib import Path

import pandas as pd                                # → tables
import streamlit as st                             # → the web interface library

ROOT = Path(__file__).resolve().parents[1]         # → the repository folder
sys.path.insert(0, str(ROOT))                      # → so "orchestrator" and "agents" can be imported

from orchestrator.notify import LOG_FILE           # noqa: E402  → the notifications history file
from orchestrator.service import answer_approval, list_runs, start_run   # noqa: E402

STATUS_COLORS = {"running": "blue", "waiting_approval": "orange", "succeeded": "green",
                 "rejected": "red", "failed": "red"}   # → color of each status on the page

st.set_page_config(page_title="Agentic MLOps Pipeline", page_icon="⚙️", layout="wide")


def badge(status: str) -> str:
    """→ The status written in color, e.g. green "succeeded" (Streamlit's :color[text] syntax)."""
    return f":{STATUS_COLORS.get(status, 'gray')}[**{status}**]"


def show_decisions(state: dict) -> None:
    """→ The decision log: who decided what, when and why."""
    rows = [{"Time (UTC)": d.get("at"), "Agent": d.get("agent"), "Decision": d.get("decision"),
             "Reason": d.get("reason")} for d in state.get("decisions", [])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_gate(state: dict) -> None:
    """→ The quality gate result, rule by rule."""
    gate = state.get("gate_decision")
    if not gate:
        st.info("The quality gate has not run for this run.")
        return
    st.markdown(f"Decision: {badge('succeeded' if gate['decision'] == 'pass' else 'rejected')} "
                f"({gate['decision']}) · policy version {gate.get('policy_version')} · `{gate.get('policy_file')}`")
    rows = [{"Rule": r["id"], "Value checked": r["field"], "Value": r.get("value"),
             "Result": "skipped" if r.get("skipped") else ("passed" if r["ok"] else "FAILED"),
             "Note": r.get("reason", "")} for r in gate["checked_rules"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if gate.get("warnings"):
        st.warning("Warnings for the approver: " + ", ".join(gate["warnings"]))


def show_model(state: dict) -> None:
    """→ The model's metrics and the QA results that matter for the decision."""
    metrics = state.get("metrics") or {}
    qa = state.get("qa_report") or {}
    if not metrics and not qa:
        st.info("No model was trained in this run.")
        return
    st.markdown(f"**Model:** `{state.get('model_name')}` version {state.get('model_version')} · "
                f"dataset `{str(state.get('dataset_hash', ''))[:19]}…`")
    columns = st.columns(4)
    for column, name in zip(columns, ("accuracy", "f1", "roc_auc")):
        column.metric(name, metrics.get(name, "–"))   # → one big number per metric
    columns[3].metric("vs production", qa.get("accuracy_delta_vs_production") or "first model")
    tests = qa.get("tests") or {}
    fairness = qa.get("fairness") or {}
    drift = qa.get("drift") or {}
    robustness = qa.get("robustness") or {}
    st.dataframe(pd.DataFrame([
        {"Check": "Tests", "Result": f"{tests.get('passed', '–')} passed, {tests.get('failed', '–')} failed"},
        {"Check": f"Fairness across '{fairness.get('sensitive_column', '–')}'",
         "Result": f"demographic parity difference {fairness.get('demographic_parity_difference', '–')}"},
        {"Check": "Robustness", "Result": "passed" if robustness.get("passed") else "failed or not run"},
        {"Check": "Data drift", "Result": f"{drift.get('drift_share', '–')} of the columns drifted"},
    ]), hide_index=True, width="stretch")


def show_approval_form(run_id: str) -> None:
    """→ The human decision: the only way a model reaches production."""
    st.warning("This model passed the quality gate. It is deployed only if a person approves it.")
    with st.form(f"approval-{run_id}"):
        name = st.text_input("Your name", key="approver")
        comment = st.text_area("Comment (recorded in the decision log)", key="comment")
        approve_col, reject_col = st.columns(2)
        approve = approve_col.form_submit_button("Approve and deploy", type="primary", width="stretch")
        reject = reject_col.form_submit_button("Reject", width="stretch")
    if approve or reject:
        if not name.strip():
            st.error("Write your name: every approval records who decided.")
            return
        with st.spinner("Agent Release is deploying the model..." if approve else "Recording the rejection..."):
            try:
                answer_approval(run_id, approved=bool(approve), by=name.strip(), comment=comment.strip())
            except ValueError as err:              # → e.g. someone answered in the meantime
                st.error(str(err))
                return
        st.rerun()                                 # → redraw the page with the run's new status


# ---------------------------------------------------------------------------------------------
# Sidebar: start a run by hand, and the latest notifications
# ---------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Start a run")
    with st.form("start"):
        bucket = st.text_input("Bucket", value="raw-data")
        key = st.text_input("File in the bucket", value="adult.csv")
        started = st.form_submit_button("Run the pipeline", type="primary", width="stretch")
    if started:
        with st.spinner("Agents Data, Training and QA are working, then the quality gate decides..."):
            try:
                new_run = start_run({"bucket": bucket, "key": key, "triggered_by": "web interface"})
                st.session_state["selected"] = new_run["run_id"]   # → show the new run straight away
            except Exception as err:              # → e.g. the database file is locked
                st.error(f"Could not start the run: {err}")
        st.rerun()

    if st.button("Refresh", width="stretch"):
        st.rerun()                                 # → reload the runs (e.g. one started by CI/CD)

    st.header("Notifications")
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-8:] if LOG_FILE.exists() else []
    if not lines:
        st.caption("No notification yet.")
    for line in reversed(lines):                   # → newest first
        entry = json.loads(line)                   # → one notification: at, run_id, status, message
        st.markdown(f"{badge(entry['status'])} `{entry['run_id']}`  \n{entry['message']}")

# ---------------------------------------------------------------------------------------------
# Main page: all runs, then the selected run in detail
# ---------------------------------------------------------------------------------------------
st.title("Agentic MLOps Pipeline")
st.caption("Data → Training → QA → quality gate → human approval → Release. "
           "Every agent's decision is logged; nothing is deployed without an approval.")

runs = list_runs()
if not runs:
    st.info("No run yet. Start one from the sidebar, or upload a dataset to the raw-data bucket.")
    st.stop()                                      # → nothing else to draw

statuses = [r["state"].get("status") for r in runs]
counts = st.columns(4)
counts[0].metric("Runs", len(runs))
counts[1].metric("Waiting for approval", statuses.count("waiting_approval"))
counts[2].metric("Deployed", statuses.count("succeeded"))
counts[3].metric("Rejected or failed", statuses.count("rejected") + statuses.count("failed"))

st.dataframe(pd.DataFrame([{
    "Run": r["run_id"],
    "Status": r["state"].get("status"),
    "Started (UTC)": r["state"].get("started_at"),
    "File": f"{r['state']['trigger'].get('bucket')}/{r['state']['trigger'].get('key')}",
    "Model version": r["state"].get("model_version", "–"),
    "Quality gate": (r["state"].get("gate_decision") or {}).get("decision", "–"),
} for r in runs]), hide_index=True, width="stretch")

run_ids = [r["run_id"] for r in runs]
selected = st.session_state.get("selected")
chosen = st.selectbox("Run details", run_ids, index=run_ids.index(selected) if selected in run_ids else 0,
                      format_func=lambda rid: f"{rid} · {dict(zip(run_ids, statuses))[rid]}")
st.session_state["selected"] = chosen
run = next(r for r in runs if r["run_id"] == chosen)
state = run["state"]

st.subheader(chosen)
st.markdown(f"Status: {badge(state.get('status', ''))} · file `{state['trigger'].get('bucket')}/"
            f"{state['trigger'].get('key')}` · started {state.get('started_at')} · "
            f"finished {state.get('finished_at', '–')} · started by {state['trigger'].get('triggered_by', '–')}")

if state.get("status") == "failed" and state.get("error"):
    st.error(f"Stopped at Agent {state['error']['agent'].capitalize()}: {state['error']['message']}")
if state.get("status") == "waiting_approval":
    show_approval_form(chosen)
if state.get("approval"):
    a = state["approval"]
    st.markdown(f"**Human decision:** {'approved' if a['approved'] else 'rejected'} by {a['by']} "
                f"at {a['at']}" + (f" · “{a['comment']}”" if a.get("comment") else ""))

log_tab, gate_tab, model_tab, release_tab, raw_tab = st.tabs(
    ["Decision log", "Quality gate", "Model and QA", "Release", "Full state"])
with log_tab:
    show_decisions(state)
with gate_tab:
    show_gate(state)
with model_tab:
    show_model(state)
with release_tab:
    if state.get("release"):
        st.json(state["release"])
    else:
        st.info("Nothing deployed in this run.")
with raw_tab:
    st.json(state, expanded=False)                 # → the whole shared state, as stored
