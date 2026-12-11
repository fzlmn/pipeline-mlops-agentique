"""
infra/trigger/tests/test_relay.py → automated tests of the CI/CD trigger

Run them from the repository folder:   python -m pytest
A fake "GitHub" server records what the relay sends, so no real token or internet is needed.
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # → so "relay" can be imported
import relay                                       # noqa: E402

MINIO_EVENT = {"Records": [{"eventName": "s3:ObjectCreated:Put",
                            "s3": {"bucket": {"name": "raw-data"}, "object": {"key": "adult%202026-12.csv"}}}]}


def serve(handler_class) -> ThreadingHTTPServer:
    """→ Start a web server on a free port, in the background."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def github(monkeypatch):
    """→ A fake GitHub API that records every dispatch it receives."""
    received = []

    class FakeGitHub(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append({"path": self.path, "auth": self.headers["Authorization"],
                             "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = serve(FakeGitHub)
    monkeypatch.setattr(relay, "GITHUB_API", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(relay, "GITHUB_TOKEN", "github-test-token")
    monkeypatch.setattr(relay, "AUTH_TOKEN", "minio-test-token")
    yield received
    server.shutdown()


def post(relay_server, body: dict, token: str | None) -> int:
    """→ Send an event to the relay like MinIO does; return the HTTP status."""
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})
    request = urllib.request.Request(f"http://127.0.0.1:{relay_server.server_port}/minio-event",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as err:
        return err.code


def test_upload_starts_the_pipeline_workflow(github):
    server = serve(relay.Handler)
    assert post(server, MINIO_EVENT, "minio-test-token") == 200
    server.shutdown()
    assert len(github) == 1
    call = github[0]
    assert call["path"] == "/repos/fzlmn/pipeline-mlops-agentique/dispatches"
    assert call["auth"] == "Bearer github-test-token"
    assert call["body"] == {"event_type": "dataset-uploaded",
                            "client_payload": {"bucket": "raw-data", "key": "adult 2026-12.csv"}}


def test_wrong_token_is_refused(github):
    server = serve(relay.Handler)
    assert post(server, MINIO_EVENT, "guess") == 401
    assert post(server, MINIO_EVENT, None) == 401
    server.shutdown()
    assert github == []                            # → nothing was sent to GitHub


def test_event_without_upload_does_nothing(github):
    server = serve(relay.Handler)
    assert post(server, {"EventName": "test"}, "minio-test-token") == 200
    server.shutdown()
    assert github == []


def test_missing_github_token_is_reported(monkeypatch):
    monkeypatch.setattr(relay, "GITHUB_TOKEN", "")
    started, why = relay.dispatch("raw-data", "adult.csv")
    assert started is False and "GITHUB_DISPATCH_TOKEN" in why
