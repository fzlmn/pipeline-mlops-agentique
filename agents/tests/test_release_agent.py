"""
agents/tests/test_release_agent.py → automated tests of Agent Release's decisions

Run them from the repository folder:   python -m pytest
They don't need Docker, Kubernetes, MLflow or MinIO: every command is replaced by a recorder
that answers like the real tool would. They check WHAT Agent Release decides: refuse without
approval, deploy and promote a healthy version, roll back an unhealthy one, always write a report.
"""

import json

import pytest
import yaml

from agents import release_agent
from agents.common import AgentError

STATE = {
    "run_id": "run-test", "model_name": "adult-income-classifier", "model_version": "3",
    "model_uri": "models:/adult-income-classifier/3", "mlflow_run_id": "abc123",
    "dataset_hash": "sha256:" + "a" * 64, "metrics": {"accuracy": 0.86},
    "gate_decision": {"decision": "pass", "policy_version": 1, "warnings": []},
    "approval": {"approved": True, "by": 'Fatima "FZ" Zahra', "at": "2026-12-11T15:00:00Z", "comment": "ok"},
}


class FakeTools:
    """→ Plays docker, kubectl, MLflow and MinIO; records what Agent Release asked for."""

    def __init__(self, existing_deployment=True, rollout_ok=True, smoke_ok=True):
        self.existing_deployment, self.rollout_ok, self.smoke_ok = existing_deployment, rollout_ok, smoke_ok
        self.commands, self.aliases, self.reports = [], [], []

    def sh(self, args, input_text=None, timeout=900):
        self.commands.append(args)
        text = " ".join(args)
        if "get deployment" in text:
            return (True, "localhost:5001/adult-income-classifier:2") if self.existing_deployment else (False, "NotFound")
        if "rollout status" in text and len([c for c in self.commands if "rollout" in c and "status" in c]) == 1:
            return (self.rollout_ok, "deployment successfully rolled out" if self.rollout_ok else "timed out")
        return True, ""

    def ran(self, *words):
        """→ Did Agent Release run a command containing all these words?"""
        return any(all(w in args for w in words) for args in self.commands)


@pytest.fixture
def tools(monkeypatch, tmp_path):
    """→ Replace every outside tool by FakeTools (healthy by default)."""
    fake = FakeTools()
    kubeconfig = tmp_path / "agent-release.kubeconfig"
    kubeconfig.write_text("fake", encoding="utf-8")
    monkeypatch.setattr(release_agent, "settings", lambda: {
        "registry": "localhost:5001", "namespace": "adult-income", "kubeconfig": kubeconfig,
        "api_url": "http://localhost:30080", "rollout_timeout": "5s", "broken_demo": False})
    monkeypatch.setattr(release_agent, "sh", lambda *a, **k: fake.sh(*a, **k))
    monkeypatch.setattr(release_agent, "use_mlflow_account", lambda account: None)
    monkeypatch.setattr(release_agent, "download_model", lambda uri, dest: (dest / "MLmodel").write_text("x"))
    monkeypatch.setattr(release_agent, "git_commit_of", lambda run_id: "1234567")
    monkeypatch.setattr(release_agent, "smoke_test",
                        lambda cfg, version, example: (fake.smoke_ok, "smoke test result"))

    class FakeMlflowClient:
        def set_registered_model_alias(self, name, alias, version):
            fake.aliases.append((name, alias, version))

    class FakeS3:
        def put_object(self, Bucket, Key, Body, ContentType):
            fake.reports.append((Bucket, Key, Body.decode()))

    monkeypatch.setattr(release_agent, "MlflowClient", FakeMlflowClient)
    monkeypatch.setattr(release_agent, "s3_client", lambda account: FakeS3())
    return fake


def test_refuses_without_approval():
    with pytest.raises(AgentError):
        release_agent.run({**STATE, "approval": {"approved": False}})


def test_manifests_are_filled_and_safe():
    cfg = {"broken_demo": False}
    text = release_agent.render_manifests({**STATE, "_git_commit": "1234567"}, "localhost:5001/m:3", cfg)
    deployment, service = list(yaml.safe_load_all(text))   # → valid YAML despite the quotes in the name
    pod = deployment["spec"]["template"]
    assert pod["spec"]["containers"][0]["image"] == "localhost:5001/m:3"
    assert deployment["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    assert pod["metadata"]["annotations"]["mlops/approved-by"] == 'Fatima "FZ" Zahra'
    assert pod["metadata"]["annotations"]["mlops/dataset-hash"] == STATE["dataset_hash"]
    assert service["spec"]["ports"][0]["nodePort"] == 30080


def test_healthy_version_is_deployed_and_promoted(tools):
    result = release_agent.run(STATE)["release"]
    assert result["status"] == "deployed" and result["rolled_back"] is False
    assert tools.ran("docker", "build") and tools.ran("docker", "push") and tools.ran("apply")
    assert ("adult-income-classifier", "production", "3") in tools.aliases
    assert not tools.ran("undo")
    assert result["previous_image"] == "localhost:5001/adult-income-classifier:2"
    bucket, key, body = tools.reports[0]
    assert bucket == "mlflow-artifacts" and key.startswith("release-reports/") and "deployed" in body


def test_unhealthy_version_is_rolled_back(tools):
    tools.rollout_ok = False                       # → the new pods never become ready
    result = release_agent.run(STATE)["release"]
    assert result["status"] == "rolled_back" and result["rolled_back"] is True
    assert tools.ran("rollout", "undo")
    assert tools.aliases == []                     # → the broken version is NOT marked production
    assert "rolled_back" in tools.reports[0][2]


def test_failed_smoke_test_also_rolls_back(tools):
    tools.smoke_ok = False                         # → pods ready, but /predict answers nonsense
    assert release_agent.run(STATE)["release"]["status"] == "rolled_back"
    assert tools.ran("rollout", "undo")


def test_unhealthy_first_version_is_removed(tools):
    tools.existing_deployment, tools.rollout_ok = False, False   # → nothing to roll back to
    result = release_agent.run(STATE)["release"]
    assert result["status"] == "rolled_back" and tools.ran("delete", "deployment")
    assert not tools.ran("undo")


def test_uses_only_its_own_kubernetes_login(tools):
    release_agent.run(STATE)
    kubectl_calls = [c for c in tools.commands if c[0] == "kubectl"]
    assert kubectl_calls and all("--kubeconfig" in c and "adult-income" in c for c in kubectl_calls)
