"""
scripts/setup_kubernetes.py → one-time Kubernetes setup for Agent Release, then a rights check

Usage (Docker Desktop's Kubernetes running, kubectl pointed at it):
    python scripts/setup_kubernetes.py

1. With YOUR admin access, it creates the "adult-income" namespace and Agent Release's own
   account (k8s/namespace.yaml, k8s/release-rbac.yaml).
2. It writes k8s/agent-release.kubeconfig: the file Agent Release uses to log in to the cluster
   with that limited account (ignored by Git: it contains the account's token).
3. It checks, as Agent Release, what the account may and may not do, like check_setup.py does
   for MinIO and MLflow. Must end with "All checks passed."
Safe to run again.
"""

import base64                                      # → the token and certificate come base64-encoded
import subprocess                                  # → run kubectl
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "adult-income"
KUBECONFIG = ROOT / "k8s" / "agent-release.kubeconfig"
EXPECTED_CONTEXT = "docker-desktop"

CHECKS = [  # → (action as Agent Release, expected answer, what it shows)
    (["create", "deployments", "-n", NAMESPACE], True, "deploy the model API"),
    (["patch", "deployments", "-n", NAMESPACE], True, "update it (rolling update, rollback)"),
    (["create", "services", "-n", NAMESPACE], True, "expose it"),
    (["create", "deployments", "-n", "default"], False, "deploy outside its namespace"),
    (["get", "secrets", "-n", NAMESPACE], False, "read secrets"),
    (["create", "pods/exec", "-n", NAMESPACE], False, "open a shell in a pod"),
    (["delete", "nodes"], False, "touch the cluster's machines"),
    (["create", "namespaces"], False, "create namespaces"),
]


def kubectl(*args: str, kubeconfig: Path | None = None) -> subprocess.CompletedProcess:
    """→ Run kubectl, as you (admin) by default, or with another kubeconfig file."""
    command = ["kubectl"] + (["--kubeconfig", str(kubeconfig)] if kubeconfig else []) + list(args)
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_or_exit(*args: str) -> str:
    result = kubectl(*args)
    if result.returncode != 0:
        sys.exit(f"kubectl {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def main() -> None:
    context = run_or_exit("config", "current-context")
    if context != EXPECTED_CONTEXT:                # → avoid installing this in your minikube by mistake
        sys.exit(f'kubectl points at "{context}". Run: kubectl config use-context {EXPECTED_CONTEXT}')

    run_or_exit("apply", "-f", str(ROOT / "k8s" / "namespace.yaml"))
    run_or_exit("apply", "-f", str(ROOT / "k8s" / "release-rbac.yaml"))
    print(f'Namespace "{NAMESPACE}" and account "agent-release" are in place.')

    token = ""
    for _ in range(15):                            # → Kubernetes fills the token a moment after creation
        token = run_or_exit("get", "secret", "agent-release-token", "-n", NAMESPACE, "-o", "jsonpath={.data.token}")
        if token:
            break
        time.sleep(2)
    if not token:
        sys.exit("The token of agent-release was not created. Run the script again in a minute.")
    ca = run_or_exit("get", "secret", "agent-release-token", "-n", NAMESPACE, "-o", "jsonpath={.data.ca\\.crt}")
    server = run_or_exit("config", "view", "--minify", "--raw", "-o", "jsonpath={.clusters[0].cluster.server}")

    KUBECONFIG.write_text(f"""# k8s/agent-release.kubeconfig → Agent Release's login to the cluster (written by setup_kubernetes.py)
# Contains a token: never commit it (it is in .gitignore).
apiVersion: v1
kind: Config
clusters:
  - name: {EXPECTED_CONTEXT}
    cluster:
      server: {server}
      certificate-authority-data: {ca}
users:
  - name: agent-release
    user:
      token: {base64.b64decode(token).decode()}
contexts:
  - name: agent-release
    context:
      cluster: {EXPECTED_CONTEXT}
      user: agent-release
      namespace: {NAMESPACE}
current-context: agent-release
""", encoding="utf-8")
    print(f"Wrote {KUBECONFIG.relative_to(ROOT)} (Agent Release's login, ignored by Git).\n")

    problems = 0
    print(f"{'Agent Release may...':<36} {'expected':<9} {'result':<9}")
    for action, expected, label in CHECKS:
        answer = kubectl("auth", "can-i", *action, kubeconfig=KUBECONFIG).stdout.strip() == "yes"
        status = "OK" if answer == expected else "PROBLEM"
        problems += status == "PROBLEM"
        print(f"{label:<36} {'allow' if expected else 'deny':<9} {'allowed' if answer else 'denied':<9} {status}")
    print("\nAll checks passed." if problems == 0 else f"\n{problems} problem(s) found.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
