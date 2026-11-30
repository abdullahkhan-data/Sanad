"""Static checks on the deployment manifests (no cluster needed).

CI also renders them with kustomize and validates them against the Kubernetes schemas
(kubeconform). These tests pin the security properties that schema validation cannot see: the
"restricted" Pod Security Standard, OpenShift restricted-v2 compatibility of the overlay,
resource limits, probes and NetworkPolicy coverage.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "k8s"
WORKLOAD_KINDS = {"Deployment", "StatefulSet"}

if not K8S.is_dir():  # e.g. tests run from an sdist, which does not ship deploy/
    pytest.skip("deploy/k8s is not present", allow_module_level=True)


def _docs(path: Path) -> list[dict[str, Any]]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


def _base_resources() -> list[dict[str, Any]]:
    kustomization = yaml.safe_load((K8S / "kustomization.yaml").read_text(encoding="utf-8"))
    return [doc for name in kustomization["resources"] for doc in _docs(K8S / name)]


def _workloads(resources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in resources if r["kind"] in WORKLOAD_KINDS]


def _remove(doc: dict[str, Any], pointer: str) -> None:
    *parents, leaf = pointer.strip("/").split("/")
    node = doc
    for part in parents:
        node = node[part]
    assert leaf in node, f"patch removes missing path {pointer}"
    del node[leaf]


def test_every_manifest_parses() -> None:
    files = sorted(K8S.rglob("*.yaml"))
    assert len(files) >= 10
    for path in files:
        for doc in _docs(path):
            assert "kind" in doc, path


def test_kustomization_lists_every_base_manifest() -> None:
    listed = set(yaml.safe_load((K8S / "kustomization.yaml").read_text("utf-8"))["resources"])
    on_disk = {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert listed == on_disk


@pytest.mark.parametrize("workload", _workloads(_base_resources()), ids=lambda w: w["kind"])
def test_workloads_meet_restricted_pod_security(workload: dict[str, Any]) -> None:
    pod = workload["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    assert pod.get("automountServiceAccountToken") is False
    for key in ("hostNetwork", "hostPID", "hostIPC"):
        assert not pod.get(key)
    assert all("hostPath" not in v for v in pod.get("volumes", []))
    for container in pod["containers"]:
        ctx = container["securityContext"]
        assert ctx["allowPrivilegeEscalation"] is False
        assert ctx["capabilities"]["drop"] == ["ALL"]
        assert not ctx.get("privileged")
        assert "add" not in ctx["capabilities"]
        assert container["resources"]["limits"]["memory"]
        assert container["resources"]["requests"]
        assert "livenessProbe" in container
        assert "readinessProbe" in container
        image = container["image"]
        assert ":" in image.rsplit("/", 1)[-1]
        assert not image.endswith(":latest")


def test_api_has_no_fixed_uid_and_a_read_only_root() -> None:
    api = next(w for w in _workloads(_base_resources()) if w["metadata"]["name"] == "sanad-api")
    pod = api["spec"]["template"]["spec"]
    assert "runAsUser" not in pod["securityContext"]
    container = pod["containers"][0]
    assert "runAsUser" not in container["securityContext"]
    assert container["securityContext"]["readOnlyRootFilesystem"] is True


def test_openshift_overlay_removes_every_fixed_id() -> None:
    """restricted-v2 assigns UIDs, GIDs and fsGroups from the namespace range."""
    overlay = yaml.safe_load((K8S / "openshift" / "kustomization.yaml").read_text("utf-8"))
    assert "../" in overlay["resources"]
    workloads = {w["metadata"]["name"]: copy.deepcopy(w) for w in _workloads(_base_resources())}
    for patch in overlay["patches"]:
        target = workloads[patch["target"]["name"]]
        for op in yaml.safe_load(patch["patch"]):
            assert op["op"] == "remove"
            _remove(target, op["path"])
    for name, workload in workloads.items():
        pod = workload["spec"]["template"]["spec"]
        contexts = [pod["securityContext"]] + [c["securityContext"] for c in pod["containers"]]
        for ctx in contexts:
            for key in ("runAsUser", "runAsGroup", "fsGroup"):
                assert key not in ctx, f"{name} still sets {key} under OpenShift"


def test_namespace_enforces_restricted() -> None:
    (namespace,) = _docs(K8S / "namespace.yaml")
    assert namespace["metadata"]["labels"]["pod-security.kubernetes.io/enforce"] == "restricted"


def test_every_component_has_an_ingress_network_policy() -> None:
    resources = _base_resources()
    policies = [r for r in resources if r["kind"] == "NetworkPolicy"]
    assert any(p["spec"]["podSelector"] == {} for p in policies), "default deny is missing"
    covered = {
        p["spec"]["podSelector"].get("matchLabels", {}).get("app.kubernetes.io/component")
        for p in policies
    }
    components = {
        w["spec"]["template"]["metadata"]["labels"]["app.kubernetes.io/component"]
        for w in _workloads(resources)
    }
    assert components <= covered


def test_compose_services_pin_images_and_drop_privileges() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    for name, service in compose["services"].items():
        assert "no-new-privileges:true" in service.get("security_opt", []), name
        image = service.get("image", "")
        assert image, name
        assert not image.endswith(":latest"), name
    for name in ("api", "qdrant", "ollama", "vllm"):
        ports = compose["services"][name].get("ports", [])
        assert all(str(p).startswith("127.0.0.1:") for p in ports), name
