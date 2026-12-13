"""
ui/app.py → the web interface: start runs, follow them step by step, approve or reject releases

Start it from the repository folder (with .venv active and Docker running):
    streamlit run ui/app.py        → then open http://localhost:8501

Three sections:
    Overview       → start a run, the live progress of the latest run, what waits for your decision,
                     key numbers, the model in production, model quality over time
    Runs           → every run, and the full detail of the one you select
    Notifications  → everything the pipeline reported (the bell shows how many are new)

Runs are executed in a separate background process ("python -m orchestrator ..."), the same command
GitHub Actions uses. So clicking around the page can never interrupt a run, and the page simply
reads the progress the pipeline saves after every step (every 2 seconds while a run moves). The page
also notices by itself, within 5 seconds, a run started elsewhere (GitHub Actions, the command line).
"""

import json
import os
import subprocess                                  # → start the pipeline in the background
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt                               # → charts (installed with Streamlit)
import pandas as pd
import requests                                    # → check that the services answer
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]         # → the repository folder
sys.path.insert(0, str(ROOT))                      # → so "orchestrator", "quality_gate" can be imported

from ui import components as c                     # noqa: E402  → ui/components.py: colors, tracker, cards
from orchestrator.notify import LOG_FILE           # noqa: E402  → the notifications history
from orchestrator.service import get_run, list_runs, new_run_id   # noqa: E402
from quality_gate.gate import load_policy          # noqa: E402  → thresholds shown in the review

LOG_DIR = ROOT / "orchestrator" / "logs"           # → technical log of each background run (ignored by Git)
API_URL = os.getenv("RELEASE_API_URL", "http://localhost:30080")
SERVICES = {                                       # → name: address that answers when the service is up
    "MinIO": f"{os.getenv('MINIO_ENDPOINT', 'http://localhost:9000')}/minio/health/live",
    "MLflow": f"{os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')}/health",
    "Registry": f"http://{os.getenv('RELEASE_REGISTRY', 'localhost:5001')}/v2/",
    "Model API": f"{API_URL}/health",
}

st.set_page_config(page_title="Agentic MLOps Pipeline", page_icon="⚙️", layout="wide")
st.markdown(c.CSS, unsafe_allow_html=True)        # → the page style (colors, cards, tracker)

for name, default in {"view": "Overview", "seen_at": None, "notes_since": None, "last_view": None,
                      "watch": None, "selected": None, "sent": {}, "launched": {}}.items():
    st.session_state.setdefault(name, default)     # → remembered while this browser tab stays open


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
def launch(args: list[str], log_name: str) -> None:
    """→ Run "python -m orchestrator <args>" in the background, its output going to a log file."""
    LOG_DIR.mkdir(exist_ok=True)
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
               if os.name == "nt" else {"start_new_session": True})
    # → a separate process group: closing or reloading the page doesn't stop the run
    with open(LOG_DIR / f"{log_name}.log", "a", encoding="utf-8") as log:
        subprocess.Popen([sys.executable, "-m", "orchestrator", *args], cwd=ROOT, stdout=log,
                         stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **options)


@st.cache_data(ttl=15, show_spinner=False)
def service_health() -> dict[str, bool]:
    """→ Which services answer right now (checked at most every 15 seconds)."""
    health = {}
    for name, url in SERVICES.items():
        try:
            health[name] = requests.get(url, timeout=0.8).status_code < 500
        except requests.RequestException:
            health[name] = False
    return health


def notifications() -> list[dict]:
    """→ Every notification ever sent, newest first."""
    if not LOG_FILE.exists():
        return []
    entries = []
    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue                               # → skip a damaged line instead of crashing the page
    return entries[::-1]


def is_unread(entry: dict, limit=None) -> bool:
    """→ New since you last opened the notifications (or in the last 24 hours on a fresh tab)."""
    moment = c.parse_time(entry.get("at"))
    limit = limit or st.session_state.seen_at or c.since(24)
    return bool(moment and moment > limit)


def signature() -> tuple:
    """→ A short summary of everything on the page: when it changes, the page must be redrawn."""
    return tuple((r["run_id"], r["state"].get("status")) for r in list_runs()), len(notifications())


def card_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="card-title">{c.esc(title)}</div>'
                + (f'<div class="card-sub">{c.esc(subtitle)}</div>' if subtitle else ""), unsafe_allow_html=True)


def facts(pairs: list[tuple[str, object]]) -> None:
    """→ A two-column list of labels and values."""
    rows = "".join(f"<dt>{c.esc(k)}</dt><dd>{c.esc(v)}</dd>" for k, v in pairs if v not in (None, ""))
    st.markdown(f'<dl class="facts">{rows}</dl>', unsafe_allow_html=True)


def go_to(view: str, run_id: str | None = None) -> None:
    """→ Switch section (used as a button callback, before the page is drawn again)."""
    st.session_state.view = view
    if run_id:
        st.session_state.selected = run_id


def thresholds() -> dict:
    """→ The quality gate thresholds, read from policy.yaml (shown next to each QA value)."""
    try:
        return {rule["id"]: rule["threshold"] for rule in load_policy()["rules"]}
    except Exception:
        return {}


# ------------------------------------------------------------------------------------------------
# Live progress of one run
# ------------------------------------------------------------------------------------------------
def tracker_body(run_id: str, title: str) -> None:
    """→ The tracker card; redrawn every 2 seconds while the run is moving."""
    run = get_run(run_id)
    with st.container(key="card_tracker"):
        if run is None:                            # → the background process is still loading
            started = st.session_state.launched.get(run_id, 0)
            card_header(title, f"{run_id} · starting the pipeline…" if time.time() - started < 120
                        else f"{run_id} · not found")
            st.progress(0)
            return
        state = run["state"]
        trigger = state.get("trigger", {})
        st.markdown(
            f'<div class="card-title">{c.esc(title)} &nbsp;{c.badge(state.get("status"))}</div>'
            f'<div class="card-sub">{c.esc(run_id)} · file {c.esc(trigger.get("bucket"))}/{c.esc(trigger.get("key"))}'
            f' · started {c.esc(c.short_time(state.get("started_at")))} by {c.esc(trigger.get("triggered_by", "–"))}</div>'
            + c.tracker(run), unsafe_allow_html=True)
        release, gate = state.get("release") or {}, state.get("gate_decision") or {}
        if state.get("status") == "failed" and state.get("error"):
            st.error(f"Stopped at Agent {state['error']['agent'].capitalize()}: {state['error']['message']}",
                     icon=":material/error:")
        elif release.get("rolled_back"):
            st.error(f"The new version was unhealthy ({release.get('smoke_test')}). Agent Release rolled back: "
                     f"the previous version keeps serving ({release.get('previous_image')}).", icon=":material/undo:")
        elif state.get("status") == "rejected" and gate.get("decision") == "reject":
            st.warning("The quality gate rejected the model. Failed rules: " + ", ".join(gate.get("failed_rules", [])),
                       icon=":material/gpp_bad:")

    status = state.get("status")
    previous = st.session_state.get(f"last_status_{run_id}")
    st.session_state[f"last_status_{run_id}"] = status
    if previous is not None and previous != status:
        st.rerun()                                 # → the status changed: redraw the whole page


@st.fragment(run_every=timedelta(seconds=2))
def live_tracker(run_id: str, title: str) -> None:
    """→ Same card, but Streamlit redraws only this part of the page every 2 seconds."""
    tracker_body(run_id, title)


def tracker(run_id: str, title: str) -> None:
    """→ Show the tracker, refreshing it by itself while the run is still moving."""
    run = get_run(run_id)
    moving = (run is None or run["state"].get("status") == "running"
              or run_id in st.session_state.sent and run["state"].get("status") == "waiting_approval")
    if moving:
        live_tracker(run_id, title)
    else:
        tracker_body(run_id, title)


@st.fragment(run_every=timedelta(seconds=5))
def watch_for_changes() -> None:
    """→ Every 5 seconds: if a run started, moved or ended anywhere (GitHub Actions, the command line,
    another tab), redraw the whole page. Draws nothing itself."""
    now_signature = signature()
    if st.session_state.get("signature") not in (None, now_signature):
        st.session_state.signature = now_signature
        st.rerun()
    st.session_state.signature = now_signature


# ------------------------------------------------------------------------------------------------
# The approval review: everything needed to decide
# ------------------------------------------------------------------------------------------------
def review(run: dict) -> None:
    state, run_id = run["state"], run["run_id"]
    qa, gate = state.get("qa_report") or {}, state.get("gate_decision") or {}
    metrics, data = state.get("metrics") or {}, state.get("data_report") or {}
    limits = thresholds()
    with st.container(key="card_review"):
        card_header(f"Approval needed · {state.get('model_name')} version {state.get('model_version')}",
                    f"Passed the quality gate at {c.short_time(gate.get('decided_at'))} · run {run_id}. "
                    "Nothing is deployed until a person approves.")
        if run_id in st.session_state.sent:
            if time.time() - st.session_state.sent[run_id] < 60:
                st.info("Decision sent. The pipeline is continuing: follow it in the tracker above.",
                        icon=":material/hourglass_top:")
                return
            del st.session_state.sent[run_id]      # → still waiting after a minute: the decision failed
            st.error("The decision did not go through. Open this run in Runs → Technical log to see why, "
                     "then decide again.", icon=":material/error:")

        delta = qa.get("accuracy_delta_vs_production")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", metrics.get("accuracy", "–"),
                  delta=f"{delta:+.4f} vs production" if isinstance(delta, (int, float)) else None)
        m2.metric("F1 score", metrics.get("f1", "–"))
        m3.metric("ROC AUC", metrics.get("roc_auc", "–"))
        production = qa.get("production") or {}
        checked = production.get("model_version")
        m4.metric("Compared with production", f"v{checked}" if checked else "none yet")
        live = next((r["state"].get("model_version") for r in runs if r["state"].get("status") == "succeeded"), None)
        if live and str(live) != str(checked):     # → another version was deployed after this QA ran
            st.warning(f"Production changed since this model was checked: QA compared it with "
                       f"{'v' + str(checked) if checked else 'no model'}, and version {live} is in production now. "
                       f"Approving replaces version {live} with version {state.get('model_version')}.",
                       icon=":material/history:")

        tests, fairness = qa.get("tests") or {}, qa.get("fairness") or {}
        robustness, drift = qa.get("robustness") or {}, qa.get("drift") or {}
        eod, dpd = fairness.get("equalized_odds_difference"), fairness.get("demographic_parity_difference")
        share = drift.get("drift_share")
        fair_limit, parity_limit = limits.get("fairness", 0.15), limits.get("demographic_parity", 0.1)
        drift_limit = limits.get("drift", 0.1)
        number = lambda v: isinstance(v, (int, float))   # → True for a real measured value
        fairness_verdict = ("fail" if not number(eod) or eod >= fair_limit      # → blocks, like the gate
                            else "warn" if not number(dpd) or dpd >= parity_limit   # → only a warning
                            else "pass")
        st.markdown('<div class="checks">' + "".join([
            c.check_card("Tests", f"{tests.get('passed', '–')} passed · {tests.get('failed', '–')} failed",
                         "pass" if tests.get("failed") == 0 else "fail", "pytest suite on the candidate model"),
            c.check_card("Fairness", f"{eod if eod is not None else '–'}", fairness_verdict,
                         f"error gap across '{fairness.get('sensitive_column', '?')}', must stay < {fair_limit}; "
                         f"parity gap {dpd if dpd is not None else '–'} (warning from {parity_limit})"),
            c.check_card("Robustness", "stable" if robustness.get("passed") else "unstable",
                         "pass" if robustness.get("passed") else "fail",
                         robustness.get("details", "accuracy under noisy inputs")),
            c.check_card("Data drift", f"{share if share is not None else '–'}",
                         "pass" if isinstance(share, (int, float)) and share < drift_limit else "warn",
                         f"share of drifted columns; warning from {drift_limit}"),
        ]) + "</div>", unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.markdown("**Data used**")
            validation = data.get("validation") or {}
            missing = data.get("missing_values") or {}
            facts([("Rows in → out", f"{data.get('rows_in', '–')} → {data.get('rows_out', '–')}"),
                   ("Duplicates removed", data.get("duplicates_removed")),
                   ("Anomalies removed", data.get("anomalies_removed")),
                   ("Missing values handled", sum(v for v in missing.values() if isinstance(v, (int, float)))
                    if missing else None),
                   ("Great Expectations", f"{validation.get('checks_passed', '–')} passed, "
                                          f"{validation.get('checks_failed', '–')} failed" if validation else None)])
        with right:
            st.markdown("**Where it comes from**")
            facts([("Dataset", str(state.get("dataset_hash", ""))[:23] + "…"),
                   ("Clean file", state.get("processed_uri")),
                   ("MLflow run", state.get("mlflow_run_id")),
                   ("Policy", f"{gate.get('policy_file')} v{gate.get('policy_version')}"),
                   ("Started by", state.get("trigger", {}).get("triggered_by"))])
        if gate.get("warnings"):
            readable = {"demographic_parity": f"parity gap of {dpd} between groups (warning from {parity_limit})",
                        "drift": f"data drift on {share} of the columns (warning from {drift_limit})"}
            st.warning("The quality gate passed with warnings: "
                       + "; ".join(readable.get(w, w) for w in gate["warnings"]),
                       icon=":material/warning:")

        with st.form(f"decision-{run_id}", border=False):
            name_col, comment_col = st.columns([1, 2])
            name = name_col.text_input("Your name", key=f"name-{run_id}")
            comment = comment_col.text_input("Comment (saved in the decision log)", key=f"comment-{run_id}")
            yes, no, _ = st.columns([1.3, 1, 2.5])
            approve = yes.form_submit_button("Approve and deploy", type="primary", icon=":material/rocket_launch:",
                                             width="stretch")
            reject = no.form_submit_button("Reject", icon=":material/block:", width="stretch")
        if approve or reject:
            if not name.strip():
                st.error("Write your name: every decision records who took it.")
                return
            args = ["approve" if approve else "reject", run_id, "--by", name.strip(), "--comment", comment.strip()]
            launch(args, run_id)                   # → the decision continues in the background process
            st.session_state.sent[run_id] = time.time()
            st.session_state.watch = run_id
            st.toast("Approved: Agent Release is deploying the model." if approve else "Rejected: nothing will be deployed.",
                     icon=":material/check_circle:" if approve else ":material/block:")
            time.sleep(1)
            st.rerun()


# ------------------------------------------------------------------------------------------------
# Header: title, service health, notification bell, sections
# ------------------------------------------------------------------------------------------------
runs = list_runs()
entries = notifications()
view = st.session_state.view or "Overview"
if view == "Notifications" and st.session_state.last_view != "Notifications":
    st.session_state.notes_since = st.session_state.seen_at or c.since(24)
    # → entering the notifications page: what was new until now stays highlighted during this visit
st.session_state.last_view = view
if view == "Notifications":
    st.session_state.seen_at = datetime.now(timezone.utc)   # → opening the page marks everything as read
unread = sum(is_unread(e) for e in entries)
watch_for_changes()

title_col, chips_col, bell_col = st.columns([5, 5, 1.1], vertical_alignment="center")
title_col.markdown('<div class="app-title">Agentic MLOps Pipeline</div>'
                   '<div class="app-sub">Data → Training → QA → Quality gate → Human approval → Release</div>',
                   unsafe_allow_html=True)
chips_col.markdown('<div class="chips">' + "".join(c.chip(n, ok) for n, ok in service_health().items())
                   + "</div>", unsafe_allow_html=True)
bell_col.button(str(unread), icon=":material/notifications:", key="bell", width="stretch",
                type="primary" if unread else "secondary", on_click=go_to, args=("Notifications",),
                help="Notifications")

st.segmented_control("Section", ["Overview", "Runs", "Notifications"], key="view",
                     label_visibility="collapsed", required=True,
                     format_func=lambda v: {"Overview": ":material/dashboard: Overview",
                                            "Runs": ":material/list_alt: Runs",
                                            "Notifications": ":material/notifications: Notifications"}[v])


# ------------------------------------------------------------------------------------------------
# Overview
# ------------------------------------------------------------------------------------------------
def start_card() -> None:
    with st.container(key="card_start"):
        card_header("Start a run", "Runs the pipeline on a file of the raw-data bucket. Uploading a .csv to "
                                   "MinIO also starts a run by itself, through GitHub Actions.")
        bucket_col, key_col, run_col, refresh_col = st.columns([2.2, 2.2, 1.5, 1.1], vertical_alignment="bottom")
        bucket = bucket_col.text_input("Bucket", value="raw-data")
        key = key_col.text_input("File in the bucket", value="adult.csv")
        clicked = run_col.button("Run the pipeline", type="primary", icon=":material/play_arrow:", width="stretch")
        if refresh_col.button("Refresh", icon=":material/refresh:", width="stretch"):
            service_health.clear()
            st.rerun()
    if clicked:
        if not key.strip():
            st.error("Write the name of a file in the bucket.")
            return
        run_id = new_run_id()
        launch(["start", "--bucket", bucket.strip(), "--key", key.strip(), "--by", "web interface",
                "--run-id", run_id], run_id)
        st.session_state.watch = st.session_state.selected = run_id
        st.session_state.launched[run_id] = time.time()
        st.toast(f"Run {run_id} started", icon=":material/play_circle:")
        time.sleep(1)
        st.rerun()


def kpis() -> None:
    statuses = [r["state"].get("status") for r in runs]
    st.markdown('<div class="kpis">' + "".join([
        c.kpi_card("Runs", len(runs), "last 7 days, per day", c.TEAL, c.runs_per_day(runs, None)),
        c.kpi_card("Waiting for approval", statuses.count("waiting_approval"), "need a human decision",
                   c.ORANGE, c.runs_per_day(runs, {"waiting_approval"})),
        c.kpi_card("Deployed", statuses.count("succeeded"), "released on Kubernetes", c.GREEN,
                   c.runs_per_day(runs, {"succeeded"})),
        c.kpi_card("Stopped", statuses.count("rejected") + statuses.count("failed"),
                   f"{statuses.count('rejected')} rejected · {statuses.count('failed')} failed", c.RED,
                   c.runs_per_day(runs, {"rejected", "failed"})),
    ]) + "</div>", unsafe_allow_html=True)


def production_card() -> None:
    deployed = [r for r in runs if r["state"].get("status") == "succeeded"]
    with st.container(key="card_production"):
        card_header("Model in production", "The last version approved and deployed on Kubernetes")
        if not deployed:
            st.markdown("No model deployed yet. Approve a run to deploy the first version.")
            return
        state = deployed[0]["state"]
        release, metrics = state.get("release") or {}, state.get("metrics") or {}
        api_up = service_health().get("Model API", False)
        st.markdown(f'<div class="kpi-value" style="color:{c.GREEN}">v{c.esc(state.get("model_version"))}</div>'
                    f'<div class="card-sub">{c.esc(state.get("model_name"))} · deployed '
                    f'{c.esc(c.short_time(state.get("finished_at")))} · {c.chip("API", api_up)}</div>',
                    unsafe_allow_html=True)
        facts([("Accuracy · F1 · ROC AUC", f"{metrics.get('accuracy', '–')} · {metrics.get('f1', '–')} · "
                                           f"{metrics.get('roc_auc', '–')}"),
               ("Image", release.get("image")), ("Approved by", (state.get("approval") or {}).get("by")),
               ("Release report", release.get("report_uri"))])
        st.link_button("Try the API", f"{API_URL}/docs", icon=":material/open_in_new:")


def quality_chart() -> None:
    rows = [{"Started": r["state"].get("started_at"), "Run": r["run_id"], "Version": r["state"].get("model_version"),
             "Metric": name, "Value": value}
            for r in runs for name, value in (r["state"].get("metrics") or {}).items() if isinstance(value, (int, float))]
    with st.container(key="card_quality"):
        card_header("Model quality over runs", "Test-set scores of every model trained, deployed or not")
        if not rows:
            st.markdown("No model trained yet.")
            return
        frame = pd.DataFrame(rows)
        frame["Started"] = pd.to_datetime(frame["Started"])
        chart = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2.5).encode(
            x=alt.X("Started:T", title=None),
            y=alt.Y("Value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("Metric:N", scale=alt.Scale(range=[c.ORANGE, c.TEAL, c.GREEN]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Run", "Version", "Metric", alt.Tooltip("Value:Q", format=".4f")],
        ).properties(height=230).configure_view(strokeWidth=0).configure(background="#FFFFFF")
        st.altair_chart(chart, width="stretch")


def recent_runs() -> None:
    with st.container(key="card_recent"):
        card_header("Recent runs")
        rows = "".join(
            f'<tr><td class="mono">{c.esc(r["run_id"])}</td><td>{c.badge(r["state"].get("status"))}</td>'
            f'<td>{c.esc(c.day_time(r["state"].get("started_at")))}</td>'
            f'<td>{c.esc(r["state"].get("trigger", {}).get("triggered_by", "–"))}</td>'
            f'<td>{c.esc(r["state"].get("model_version", "–"))}</td></tr>' for r in runs[:5])
        st.markdown('<table class="mini"><tr><th>Run</th><th>Status</th><th>Started</th><th>Started by</th>'
                    f'<th>Model</th></tr>{rows}</table>', unsafe_allow_html=True)
        st.button("See all runs", icon=":material/arrow_forward:", on_click=go_to, args=("Runs",))


if view == "Overview":
    start_card()
    watched = st.session_state.watch or (runs[0]["run_id"] if runs else None)
    if watched:
        tracker(watched, "Latest run")
    waiting = [r for r in runs if r["state"].get("status") == "waiting_approval"]
    if waiting:
        followed = [r for r in waiting if r["run_id"] == watched]
        review((followed or waiting)[0])           # → the run you are following, else the newest one waiting
        if len(waiting) > 1:
            st.button(f"{len(waiting) - 1} more run(s) waiting for a decision", icon=":material/arrow_forward:",
                      on_click=go_to, args=("Runs",))
    kpis()
    if runs:
        left, right = st.columns([1, 1.6])
        with left:
            production_card()
        with right:
            quality_chart()
        recent_runs()


# ------------------------------------------------------------------------------------------------
# Runs
# ------------------------------------------------------------------------------------------------
def run_details(run_id: str) -> None:
    tracker(run_id, "Run progress")
    run = get_run(run_id)
    if run is None:
        return
    state = run["state"]
    if state.get("status") == "waiting_approval":
        review(run)
    approval = state.get("approval")
    if approval:
        text = (f"{'Approved' if approval.get('approved') else 'Rejected'} by {approval.get('by')} on "
                f"{c.day_time(approval.get('at'))}" + (f" · “{approval.get('comment')}”" if approval.get("comment") else ""))
        if approval.get("approved"):
            st.success(text, icon=":material/verified_user:")
        else:
            st.warning(text, icon=":material/block:")

    with st.container(key="card_details"):
        log_tab, data_tab, model_tab, gate_tab, release_tab, tech_tab, raw_tab = st.tabs(
            ["Decision log", "Data", "Model and QA", "Quality gate", "Release", "Technical log", "Full state"])
        with log_tab:
            st.dataframe(pd.DataFrame([{"Time": c.short_time(d.get("at")), "Agent": d.get("agent"),
                                        "Decision": d.get("decision"), "Reason": d.get("reason")}
                                       for d in state.get("decisions", [])]), hide_index=True, width="stretch")
        with data_tab:
            data = state.get("data_report") or {}
            if not data:
                st.info("Agent Data has not reported yet.")
            else:
                validation = data.get("validation") or {}
                facts([("Rows in", data.get("rows_in")), ("Rows out", data.get("rows_out")),
                       ("Duplicates removed", data.get("duplicates_removed")),
                       ("Anomalies removed", data.get("anomalies_removed")),
                       ("Great Expectations", f"{validation.get('checks_passed')} passed, "
                                              f"{validation.get('checks_failed')} failed" if validation else None),
                       ("Clean file", state.get("processed_uri")), ("Dataset hash", state.get("dataset_hash"))])
                missing = data.get("missing_values") or {}
                if missing:
                    st.markdown("**Missing values per column**")
                    st.bar_chart(pd.Series(missing, name="missing values"), color=c.ORANGE, height=200)
        with model_tab:
            metrics, qa = state.get("metrics") or {}, state.get("qa_report") or {}
            if not metrics:
                st.info("No model trained in this run.")
            else:
                cols = st.columns(len(metrics))
                for col, (name, value) in zip(cols, metrics.items()):
                    col.metric(name, value)
                if qa:
                    st.json({k: qa.get(k) for k in ("tests", "fairness", "robustness", "drift", "production",
                                                     "accuracy_delta_vs_production")}, expanded=False)
        with gate_tab:
            gate = state.get("gate_decision")
            if not gate:
                st.info("The quality gate has not run for this run.")
            else:
                verdict = (c.pill("Passed", c.GREEN, "#E7F6EC") if gate["decision"] == "pass"
                           else c.pill("Rejected", c.RED, "#FDECEC"))
                st.markdown(f"Decision: {verdict} · policy <code>{c.esc(gate.get('policy_file'))}</code> version "
                            f"{c.esc(gate.get('policy_version'))} · decided {c.esc(c.day_time(gate.get('decided_at')))}",
                            unsafe_allow_html=True)
                rules = pd.DataFrame([{"Rule": r["id"], "Value checked": r["field"], "Value": str(r.get("value")),
                                       "Result": "skipped" if r.get("skipped") else ("passed" if r["ok"] else "FAILED"),
                                       "Note": r.get("reason", "")} for r in gate["checked_rules"]])
                tones = {"passed": f"color:{c.GREEN};font-weight:600", "FAILED": f"color:{c.RED};font-weight:700",
                         "skipped": f"color:{c.MUTED}"}
                st.dataframe(rules.style.map(lambda v: tones.get(v, ""), subset=["Result"]),
                             hide_index=True, width="stretch")
        with release_tab:
            release = state.get("release")
            if not release:
                st.info("Nothing deployed in this run.")
            else:
                facts([("Result", release.get("status")), ("Image", release.get("image")),
                       ("Deployment", f"{release.get('namespace', '')}/{release.get('deployment', '')}"),
                       ("Previous image", release.get("previous_image")),
                       ("Rollout time", c.duration(release.get("rollout_seconds"))),
                       ("Smoke test", release.get("smoke_test")), ("Report", release.get("report_uri"))])
                if release.get("status") == "deployed":
                    st.link_button("Try the API", f"{release.get('api_url', API_URL)}/docs",
                                   icon=":material/open_in_new:")
        with tech_tab:
            log_file = LOG_DIR / f"{run_id}.log"
            if log_file.exists():
                st.code("\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]) or "(empty)",
                        language=None)
            else:
                st.info("Only runs started from this interface keep a technical log here. "
                        "Runs started by GitHub Actions have theirs in the Actions tab.")
        with raw_tab:
            st.json(state, expanded=False)


if view == "Runs":
    with st.container(key="card_runs"):
        card_header("All runs", "Click a row to see its progress and details")
        choice = st.segmented_control("Show", ["All", "Running", "Waiting", "Deployed", "Rejected", "Failed"],
                                      default="All", key="runs_filter", label_visibility="collapsed", required=True)
        wanted = {"Running": "running", "Waiting": "waiting_approval", "Deployed": "succeeded",
                  "Rejected": "rejected", "Failed": "failed"}.get(choice)
        shown = [r for r in runs if wanted is None or r["state"].get("status") == wanted]
        table = pd.DataFrame([{
            "Run": r["run_id"], "Status": c.STATUS.get(r["state"].get("status"), (r["state"].get("status"),))[0],
            "Started (UTC)": c.day_time(r["state"].get("started_at")),
            "File": f"{r['state']['trigger'].get('bucket')}/{r['state']['trigger'].get('key')}",
            "Model": r["state"].get("model_version", "–"),
            "Quality gate": (r["state"].get("gate_decision") or {}).get("decision", "–"),
            "Started by": r["state"]["trigger"].get("triggered_by", "–")} for r in shown])
        colors = {label: f"color:{color};background-color:{bg};font-weight:600"
                  for label, color, bg in c.STATUS.values()}
        ids = [r["run_id"] for r in shown]
        event = st.dataframe(table.style.map(lambda v: colors.get(v, ""), subset=["Status"]) if len(table) else table,
                             hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                             key=f"runs_table_{choice}_{len(ids)}")
        # → the key changes when the list changes, so an old row selection never points to another run
        if event.selection.rows:
            st.session_state.selected = ids[event.selection.rows[0]]
    selected = st.session_state.selected
    just_started = choice == "All" and selected in st.session_state.launched
    if selected not in ids and not just_started:
        selected = ids[0] if ids else None
    if selected:
        run_details(selected)
    else:
        st.info("No run yet. Start one from the Overview.")


# ------------------------------------------------------------------------------------------------
# Notifications
# ------------------------------------------------------------------------------------------------
if view == "Notifications":
    with st.container(key="card_notifications"):
        head, action = st.columns([4, 1], vertical_alignment="center")
        with head:
            fresh = sum(is_unread(e, st.session_state.notes_since) for e in entries)
            card_header("Notifications", f"{fresh} new since your last visit · {len(entries)} in total · newest first")
        if action.button("Mark all as read", icon=":material/done_all:", width="stretch"):
            st.session_state.notes_since = datetime.now(timezone.utc)
            st.rerun()
        kind = st.segmented_control("Show", ["All", "Waiting for approval", "Deployed", "Rejected", "Failed"],
                                    default="All", key="notes_filter", label_visibility="collapsed", required=True)
        wanted = {"Waiting for approval": "waiting_approval", "Deployed": "succeeded",
                  "Rejected": "rejected", "Failed": "failed"}.get(kind)
        shown = [e for e in entries if wanted is None or e.get("status") == wanted][:100]
        if not shown:
            st.markdown("Nothing here yet.")
        new = [e for e in shown if is_unread(e, st.session_state.notes_since)]
        st.markdown("".join(c.notification_card(e, e in new) for e in shown), unsafe_allow_html=True)
