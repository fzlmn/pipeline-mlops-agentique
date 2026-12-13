"""
infra/trigger/relay.py → the CI/CD trigger: turns a MinIO upload into a GitHub Actions run

    new .csv in raw-data → MinIO sends an event here → this service asks GitHub to start the
    "Pipeline" workflow (a "repository_dispatch" event) → the self-hosted runner on your PC runs it

It runs in the "trigger" container and has no port open on your PC: only MinIO, inside Docker,
can call it (http://trigger:8080/minio-event), and only with the shared TRIGGER_AUTH_TOKEN.
Only the Python standard library is used, so the image needs nothing else installed.
"""

import json                                        # → read MinIO's event, write GitHub's request
import os                                          # → read the settings passed by docker-compose
import urllib.error
import urllib.request                              # → call GitHub's API
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer   # → a tiny web server
from urllib.parse import unquote_plus              # → MinIO URL-encodes file names ("my%20file.csv")

AUTH_TOKEN = os.environ.get("TRIGGER_AUTH_TOKEN", "")      # → shared secret: MinIO sends it with each event
GITHUB_TOKEN = os.environ.get("GITHUB_DISPATCH_TOKEN", "")  # → lets this service start workflows on GitHub
REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "fzlmn/pipeline-mlops-agentique")
GITHUB_API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
MAX_BODY = 1_000_000                                       # → a MinIO event is a few KB; never read more than 1 MB
EVENT_TYPE = "dataset-uploaded"                    # → the name .github/workflows/pipeline.yml listens for


def uploads_in(event: dict) -> list[tuple[str, str]]:
    """→ The (bucket, file name) of every upload described in a MinIO event."""
    found = []
    for record in event.get("Records", []):
        s3 = record.get("s3", {})
        bucket = s3.get("bucket", {}).get("name")
        key = s3.get("object", {}).get("key")
        if bucket and key:
            found.append((bucket, unquote_plus(key)))
    return found


def dispatch(bucket: str, key: str) -> tuple[bool, str]:
    """→ Ask GitHub to start the Pipeline workflow for this file. Returns (started?, explanation)."""
    if not GITHUB_TOKEN:
        return False, "GITHUB_DISPATCH_TOKEN is empty in .env, nothing was sent to GitHub"
    body = json.dumps({"event_type": EVENT_TYPE, "client_payload": {"bucket": bucket, "key": key}})
    request = urllib.request.Request(
        f"{GITHUB_API}/repos/{REPOSITORY}/dispatches", data=body.encode(), method="POST",
        headers={"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status == 204, f"GitHub answered {response.status}"   # → 204 = accepted
    except urllib.error.HTTPError as err:          # → e.g. 401 bad token, 404 wrong repository
        return False, f"GitHub refused ({err.code}): {err.read()[:200].decode(errors='replace')}"
    except urllib.error.URLError as err:           # → no internet, DNS...
        return False, f"GitHub unreachable: {err.reason}"


class Handler(BaseHTTPRequestHandler):
    """→ Answers MinIO's calls."""

    def answer(self, code: int, text: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(text.encode())

    def do_GET(self) -> None:
        self.answer(200, "ok") if self.path == "/health" else self.answer(404, "unknown path")

    def do_POST(self) -> None:
        if self.path != "/minio-event":
            return self.answer(404, "unknown path")
        try:
            length = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
        except ValueError:
            return self.answer(400, "bad Content-Length")
        body = self.rfile.read(length)
        # → read the body BEFORE answering, even when the token is wrong: Windows resets a connection
        #   that is closed with unread data, and the sender would get an error instead of the 401
        sent = self.headers.get("Authorization", "")
        if not AUTH_TOKEN or sent not in (f"Bearer {AUTH_TOKEN}", AUTH_TOKEN):
            return self.answer(401, "missing or wrong token")   # → only MinIO knows the token
        try:
            event = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self.answer(400, "the body is not JSON")
        for bucket, key in uploads_in(event):
            started, why = dispatch(bucket, key)
            print(f"[trigger] s3://{bucket}/{key}: {'pipeline started' if started else 'NOT started'} ({why})",
                  flush=True)                      # → visible with: docker compose logs trigger
        self.answer(200, "ok")                     # → always 200: MinIO's job (delivering the event) is done

    def log_message(self, *args) -> None:
        pass                                       # → keep the logs to our own lines only


if __name__ == "__main__":
    print(f"[trigger] listening on :8080, will start workflows on {REPOSITORY}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
