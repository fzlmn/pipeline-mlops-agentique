"""
ui/components.py → the visual building blocks of the interface

Colors, status badges, the run progress tracker, KPI cards, small charts and notification cards.
Each function returns a piece of HTML; ui/app.py places them on the page. Every value that comes
from a run (file names, agent messages...) goes through esc() first, so it is shown as text and
can never be interpreted as HTML.
"""

import html
from datetime import datetime, timedelta, timezone

# --- colors (same palette everywhere) -----------------------------------------------------------
ORANGE, TEAL, GREEN, RED, AMBER = "#F26A21", "#0D4B5C", "#16A34A", "#DC2626", "#D97706"
INK, MUTED, LINE, PAGE = "#1E2430", "#6B7280", "#E7E9EE", "#F4F5F7"

STATUS = {  # → run status: (label shown, text color, background color)
    "running": ("Running", TEAL, "#E3EFF2"),
    "waiting_approval": ("Waiting for approval", ORANGE, "#FFF0E6"),
    "succeeded": ("Deployed", GREEN, "#E7F6EC"),
    "rejected": ("Rejected", AMBER, "#FEF3E2"),
    "failed": ("Failed", RED, "#FDECEC"),
}

# → the six steps of a run, in order: (key in the graph, label, what it does, agent name in the log)
STEPS = [
    ("data", "Data", "Clean and validate", "data"),
    ("training", "Training", "Train and register", "training"),
    ("qa", "QA", "Test the model", "qa"),
    ("quality_gate", "Quality gate", "Check the rules", "quality_gate"),
    ("approval", "Approval", "Human decision", "human"),
    ("release", "Release", "Deploy on Kubernetes", "release"),
]


def esc(value) -> str:
    """→ Make any value safe to put inside HTML."""
    return html.escape("" if value is None else str(value))


def parse_time(text: str | None) -> datetime | None:
    """→ "2026-12-11T16:58:35Z" → a datetime (UTC), or None."""
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def short_time(text: str | None) -> str:
    """→ "2026-12-11T16:58:35Z" → "16:58:35"."""
    moment = parse_time(text)
    return moment.strftime("%H:%M:%S") if moment else "–"


def day_time(text: str | None) -> str:
    """→ "2026-12-11T16:58:35Z" → "11 Dec · 16:58"."""
    moment = parse_time(text)
    return moment.strftime("%d %b · %H:%M") if moment else "–"


def duration(seconds: float | None) -> str:
    """→ 75 → "1 min 15 s", 5000 → "1 h 23 min"."""
    if seconds is None or seconds < 0:
        return ""
    seconds = int(round(seconds))
    if seconds >= 86400:
        return f"{seconds // 86400} d {seconds % 86400 // 3600} h"
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def pill(text: str, color: str, background: str) -> str:
    """→ A colored pill with any text."""
    return f'<span class="badge" style="color:{color};background:{background}">{esc(text)}</span>'


def badge(status: str | None) -> str:
    """→ A colored pill with the run status, e.g. a green "Deployed"."""
    label, color, background = STATUS.get(status or "", (status or "unknown", MUTED, "#F1F2F4"))
    return f'<span class="badge" style="color:{color};background:{background}">{esc(label)}</span>'


# ------------------------------------------------------------------------------------------------
# Run progress tracker (like a parcel tracking page)
# ------------------------------------------------------------------------------------------------
def step_states(state: dict, waiting_at: list[str]) -> list[dict]:
    """→ For each of the six steps: its status (done, current, stopped, pending, skipped) and times."""
    status = state.get("status")
    gate = state.get("gate_decision") or {}
    approval = state.get("approval") or {}
    release = state.get("release") or {}
    error = state.get("error") or {}
    done = {
        "data": bool(state.get("processed_uri")),
        "training": bool(state.get("model_version")),
        "qa": bool(state.get("qa_report")),
        "quality_gate": gate.get("decision") == "pass",
        "approval": approval.get("approved") is True,
        "release": release.get("status") == "deployed",
    }
    stopped = {
        "quality_gate": gate.get("decision") == "reject",
        "approval": approval.get("approved") is False,
        "release": bool(release.get("rolled_back")),
    }
    last_decision = {}                             # → agent → time of its last decision
    for d in state.get("decisions", []):
        last_decision[d.get("agent")] = d.get("at")

    steps, previous_end = [], parse_time(state.get("started_at"))
    now = datetime.now(timezone.utc)
    for key, label, subtitle, agent in STEPS:
        end = parse_time(last_decision.get(agent))
        if error.get("agent") == key or stopped.get(key):
            step_status = "stopped"
        elif done[key]:
            step_status = "done"
        elif status in ("running", "waiting_approval") and waiting_at and waiting_at[0] == key:
            step_status = "current"
        elif status in ("running", "waiting_approval"):
            step_status = "pending"
        else:
            step_status = "skipped"                # → the run ended before this step

        if step_status in ("done", "stopped") and end:
            took = (end - previous_end).total_seconds() if previous_end else None
            when = f"{end:%H:%M:%S}" + (f" · {duration(took)}" if took is not None else "")
        elif step_status == "current":
            waited = (now - previous_end).total_seconds() if previous_end else None
            when = ("waiting for you" if key == "approval" else "in progress") + \
                   (f" · {duration(waited)}" if waited is not None else "")
        else:
            when = {"pending": "waiting", "skipped": "not reached"}.get(step_status, "")
        steps.append({"key": key, "label": label, "subtitle": subtitle, "status": step_status, "when": when})
        if end and step_status in ("done", "stopped"):
            previous_end = end
    return steps


def tracker(run: dict, feed_size: int = 4) -> str:
    """→ The progress tracker of one run: headline, progress bar, six steps, latest events."""
    state, steps = run["state"], step_states(run["state"], run.get("waiting_at", []))
    status = state.get("status")
    done_count = sum(s["status"] == "done" for s in steps)
    percent = 100 if status == "succeeded" else round(100 * done_count / len(steps))
    current = next((s for s in steps if s["status"] == "current"), None)
    stopped = next((s for s in steps if s["status"] == "stopped"), None)
    position = next((i + 1 for i, s in enumerate(steps) if s["status"] in ("current", "stopped")), done_count)
    headline = {
        "running": f"In progress · step {position} of 6: {current['label'] if current else ''}",
        "waiting_approval": "Waiting for your approval · step 5 of 6",
        "succeeded": "Deployed · all 6 steps done",
        "rejected": f"Stopped at {stopped['label'] if stopped else 'a step'} · rejected",
        "failed": f"Failed at {stopped['label'] if stopped else 'a step'}"
                  + (" · rolled back" if (state.get("release") or {}).get("rolled_back") else ""),
    }.get(status, esc(status))
    _, color, _ = STATUS.get(status, ("", MUTED, ""))

    icons = {"done": "✓", "stopped": "✕", "current": "", "skipped": "–"}
    cells = []
    for number, step in enumerate(steps, start=1):
        icon = icons.get(step["status"], str(number))
        cells.append(
            f'<div class="trk-step {step["status"]}">'
            f'<div class="trk-dot">{icon}</div>'
            f'<div class="trk-label">{esc(step["label"])}</div>'
            f'<div class="trk-sub">{esc(step["subtitle"])}</div>'
            f'<div class="trk-when">{esc(step["when"])}</div></div>')

    feed = state.get("decisions", [])[-feed_size:][::-1]   # → newest first
    events = "".join(
        f'<li><span class="ev-time">{short_time(d.get("at"))}</span>'
        f'<span class="ev-agent">{esc(d.get("agent"))}</span>'
        f'<span class="ev-text">{esc(d.get("decision"))}</span></li>' for d in feed)
    return (
        f'<div class="trk">'
        f'<div class="trk-top"><span class="trk-headline" style="color:{color}">{esc(headline)}</span>'
        f'<span class="trk-pct">{percent}%</span></div>'
        f'<div class="trk-bar"><div class="trk-fill" style="width:{percent}%;background:{color}"></div></div>'
        f'<div class="trk-steps">{"".join(cells)}</div>'
        f'<div class="trk-feed-title">Latest events</div><ul class="trk-feed">{events}</ul></div>')


# ------------------------------------------------------------------------------------------------
# KPI cards and small charts
# ------------------------------------------------------------------------------------------------
def runs_per_day(runs: list[dict], statuses: set[str] | None, days: int = 7) -> list[int]:
    """→ How many runs (optionally of some statuses) started on each of the last `days` days."""
    today = datetime.now(timezone.utc).date()
    counts = [0] * days
    for run in runs:
        started = parse_time(run["state"].get("started_at"))
        if started and (statuses is None or run["state"].get("status") in statuses):
            age = (today - started.date()).days
            if 0 <= age < days:
                counts[days - 1 - age] += 1
    return counts


def sparkline(values: list[int], color: str) -> str:
    """→ Seven small bars (one per day), drawn as SVG."""
    width, height, gap = 112, 34, 4
    bar = (width - gap * (len(values) - 1)) / len(values)
    top = max(values) or 1
    bars = []
    for i, value in enumerate(values):
        h = max(3, height * value / top) if value else 3
        opacity = 1 if value else 0.25
        bars.append(f'<rect x="{i * (bar + gap):.1f}" y="{height - h:.1f}" width="{bar:.1f}" '
                    f'height="{h:.1f}" rx="2" fill="{color}" opacity="{opacity}"/>')
    return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(bars)}</svg>'


def kpi_card(title: str, value, caption: str, color: str, series: list[int]) -> str:
    return (f'<div class="kpi"><div class="kpi-title">{esc(title)}</div>'
            f'<div class="kpi-row"><div><div class="kpi-value" style="color:{color}">{esc(value)}</div>'
            f'<div class="kpi-caption">{esc(caption)}</div></div>{sparkline(series, color)}</div></div>')


def check_card(title: str, value: str, verdict: str, note: str) -> str:
    """→ A small result card for the approval review: verdict is "pass", "warn", "fail" or "info"."""
    colors = {"pass": (GREEN, "#E7F6EC", "Passed"), "warn": (AMBER, "#FEF3E2", "Warning"),
              "fail": (RED, "#FDECEC", "Failed"), "info": (TEAL, "#E3EFF2", "Info")}
    color, background, label = colors.get(verdict, colors["info"])
    return (f'<div class="check" style="border-top:3px solid {color}">'
            f'<div class="check-head"><span>{esc(title)}</span>'
            f'<span class="badge" style="color:{color};background:{background}">{label}</span></div>'
            f'<div class="check-value">{esc(value)}</div><div class="check-note">{esc(note)}</div></div>')


def chip(name: str, ok: bool) -> str:
    """→ A service health pill: green dot if it answers, red if not."""
    color = GREEN if ok else RED
    return (f'<span class="chip"><span class="dot" style="background:{color}"></span>{esc(name)}'
            f'<span class="chip-state" style="color:{color}">{"up" if ok else "down"}</span></span>')


def notification_card(entry: dict, unread: bool) -> str:
    """→ One notification in the notifications page."""
    status = entry.get("status")
    label, color, background = STATUS.get(status, (status, MUTED, "#F1F2F4"))
    moment = parse_time(entry.get("at"))
    when = moment.strftime("%d %b %Y · %H:%M:%S") if moment else entry.get("at", "")
    return (f'<div class="note{" unread" if unread else ""}" style="border-left:4px solid {color}">'
            f'<div class="note-head">{badge(status)}<span class="note-run">{esc(entry.get("run_id"))}</span>'
            + ('<span class="new">New</span>' if unread else '') +
            f'<span class="note-time">{esc(when)}</span></div>'
            f'<div class="note-text">{esc(entry.get("message"))}</div></div>')


def since(hours: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=hours)


# ------------------------------------------------------------------------------------------------
# Page style
# ------------------------------------------------------------------------------------------------
CSS = f"""
<style>
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none; }}
[class*="st-key-card"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px;
  padding: 20px 22px 18px; box-shadow: 0 1px 3px rgba(16,24,40,.05); }}
.st-key-card_review {{ border-left: 5px solid {ORANGE}; }}
.card-title {{ font-size: 1.02rem; font-weight: 700; color: {INK}; margin: 0 0 2px; }}
.card-sub {{ color: {MUTED}; font-size: .86rem; margin-bottom: 10px; }}
.app-title {{ font-size: 1.75rem; font-weight: 800; color: {INK}; line-height: 1.15; }}
.app-sub {{ color: {MUTED}; font-size: .9rem; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem;
  font-weight: 650; white-space: nowrap; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; background: #fff; border: 1px solid {LINE};
  border-radius: 10px; padding: 6px 10px; font-size: .82rem; color: {INK}; font-weight: 600; }}
.chip-state {{ font-weight: 600; font-size: .75rem; }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

.trk-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
.trk-headline {{ font-weight: 750; font-size: 1.05rem; }}
.trk-pct {{ font-weight: 700; color: {INK}; font-size: .95rem; }}
.trk-bar {{ height: 8px; background: #EEF0F3; border-radius: 99px; overflow: hidden; margin-bottom: 22px; }}
.trk-fill {{ height: 100%; border-radius: 99px; transition: width .6s ease; }}
.trk-steps {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 0; }}
.trk-step {{ position: relative; text-align: center; padding: 0 6px; }}
.trk-step::before {{ content: ""; position: absolute; top: 17px; left: -50%; width: 100%; height: 3px;
  background: #E4E7EC; z-index: 0; }}
.trk-step:first-child::before {{ display: none; }}
.trk-step.done::before, .trk-step.stopped::before, .trk-step.current::before {{ background: {GREEN}; }}
.trk-dot {{ position: relative; z-index: 1; width: 36px; height: 36px; margin: 0 auto 8px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .95rem;
  background: #F1F2F4; color: {MUTED}; border: 2px solid #E4E7EC; }}
.trk-step.done .trk-dot {{ background: {GREEN}; color: #fff; border-color: {GREEN}; }}
.trk-step.stopped .trk-dot {{ background: {RED}; color: #fff; border-color: {RED}; }}
.trk-step.current .trk-dot {{ background: #fff; border: 3px solid {ORANGE};
  box-shadow: 0 0 0 6px rgba(242,106,33,.15); animation: pulse 1.4s ease-in-out infinite; }}
.trk-step.current .trk-dot::after {{ content: ""; width: 12px; height: 12px; border-radius: 50%;
  background: {ORANGE}; }}
.trk-step.skipped .trk-dot {{ border-style: dashed; }}
@keyframes pulse {{ 0%,100% {{ box-shadow: 0 0 0 4px rgba(242,106,33,.18); }}
  50% {{ box-shadow: 0 0 0 10px rgba(242,106,33,.06); }} }}
.trk-label {{ font-weight: 700; color: {INK}; font-size: .92rem; }}
.trk-sub {{ color: {MUTED}; font-size: .76rem; }}
.trk-when {{ color: {INK}; font-size: .76rem; margin-top: 4px; font-variant-numeric: tabular-nums; }}
.trk-step.current .trk-when {{ color: {ORANGE}; font-weight: 650; }}
.trk-step.stopped .trk-when {{ color: {RED}; font-weight: 650; }}
.trk-feed-title {{ margin-top: 20px; font-size: .78rem; font-weight: 700; color: {MUTED};
  text-transform: uppercase; letter-spacing: .04em; }}
.trk-feed {{ list-style: none; padding: 0; margin: 6px 0 0; }}
.trk-feed li {{ display: flex; gap: 12px; padding: 7px 0; border-bottom: 1px dashed {LINE}; font-size: .86rem; }}
.trk-feed li:last-child {{ border-bottom: none; }}
.ev-time {{ color: {MUTED}; font-variant-numeric: tabular-nums; min-width: 64px; }}
.ev-agent {{ font-weight: 700; color: {TEAL}; min-width: 92px; }}
.ev-text {{ color: {INK}; }}

.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }}
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 1px 3px rgba(16,24,40,.05); }}
.kpi-title {{ color: {MUTED}; font-size: .84rem; font-weight: 600; }}
.kpi-row {{ display: flex; justify-content: space-between; align-items: flex-end; margin-top: 6px; }}
.kpi-value {{ font-size: 1.9rem; font-weight: 800; line-height: 1.1; }}
.kpi-caption {{ color: {MUTED}; font-size: .76rem; }}

.checks {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 12px; }}
.check {{ background: #FBFBFC; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 14px; }}
.check-head {{ display: flex; justify-content: space-between; align-items: center; font-size: .82rem;
  font-weight: 650; color: {MUTED}; gap: 6px; }}
.check-value {{ font-size: 1.15rem; font-weight: 750; color: {INK}; margin-top: 6px; }}
.check-note {{ font-size: .76rem; color: {MUTED}; }}

.note {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; }}
.note.unread {{ box-shadow: 0 0 0 2px rgba(242,106,33,.18); }}
.note-head {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
.new {{ background: {ORANGE}; color: #fff; font-size: .7rem; font-weight: 700; padding: 2px 8px;
  border-radius: 999px; text-transform: uppercase; letter-spacing: .04em; }}
.note-run {{ font-family: ui-monospace, monospace; font-size: .8rem; color: {TEAL}; }}
.note-time {{ margin-left: auto; color: {MUTED}; font-size: .8rem; }}
.note-text {{ margin-top: 6px; color: {INK}; font-size: .9rem; }}

.mini {{ width: 100%; border-collapse: collapse; font-size: .86rem; margin-bottom: 10px; }}
.mini th {{ text-align: left; color: {MUTED}; font-weight: 600; padding: 6px 8px; border-bottom: 1px solid {LINE}; }}
.mini td {{ padding: 8px; border-bottom: 1px solid {LINE}; color: {INK}; }}
.mini tr:last-child td {{ border-bottom: none; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem; color: {TEAL}; }}
.facts {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; font-size: .86rem; }}
.facts dt {{ color: {MUTED}; }} .facts dd {{ margin: 0; color: {INK}; font-weight: 600; overflow-wrap: anywhere; }}
</style>
"""
