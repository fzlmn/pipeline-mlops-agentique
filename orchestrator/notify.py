"""
orchestrator/notify.py → tells the team when a run needs attention or ends

Every notification is:
    1. printed in the terminal (or in the GitHub Actions log),
    2. added to orchestrator/notifications.log (one JSON line each; the interface can read it),
    3. sent to a chat channel if NOTIFY_WEBHOOK_URL is set in .env (optional: a Slack or
       Discord "incoming webhook" URL).
A notification that fails to send never stops the pipeline: it is only reported.
"""

import json                                        # → write each notification as one JSON line
import os                                          # → read NOTIFY_WEBHOOK_URL
from pathlib import Path

import requests                                    # → send the message to the webhook

from agents.common import now                      # → timestamp helper shared with the agents

LOG_FILE = Path(__file__).resolve().parent / "notifications.log"   # → ignored by Git (*.log)


def notify(run_id: str, status: str, message: str) -> None:
    """→ Send one notification, e.g. notify("run-...", "failed", "Agent Data: file has no rows")."""
    entry = {"at": now(), "run_id": run_id, "status": status, "message": message}
    text = f"[pipeline] {run_id} {status.upper()}: {message}"
    print(text)                                    # → visible in the terminal / CI log
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")          # → append, never overwrite: it is a history

    url = os.getenv("NOTIFY_WEBHOOK_URL", "").strip()
    if url:
        try:
            requests.post(url, json={"text": text, "content": text}, timeout=5)
            # → "text" is the field Slack reads, "content" the one Discord reads
        except requests.RequestException as err:
            print(f"[pipeline] notification not sent: {err}")   # → report it, keep the pipeline going
