"""CPU-only tests for native prerequisites; never start Ray or model workers."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from omni_flow.deploy import native_preflight as native
from omni_flow.data_flow.client import native_preflight as client_native
from omni_flow.ci import preflight
from omni_flow.ci.executor import NodeBinding


@pytest.fixture
def prerequisites(tmp_path, monkeypatch):
    for key in ("OMNI_FLOW_V2_TRANSFER_LIBRARY", "OMNI_FLOW_V2_DAEMON", "OMNI_FLOW_V2_NATIVE_PYTHONPATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OMNI_FLOW_DATA_FLOW_VERSION", "v2")
    library = tmp_path / "libtransfer.so"
    library.touch()
    daemon = tmp_path / "omni-data-flow-v2"
    daemon.touch()
    daemon.chmod(0o755)
    monkeypatch.setattr(native.ctypes, "CDLL", lambda path: SimpleNamespace(omniFlowCompletionABI=lambda: 1, omniFlowTransportABI=lambda: 1))
    monkeypatch.setattr(client_native.importlib, "import_module", lambda name: SimpleNamespace(Client=object, __file__="installed/native.so"))
    monkeypatch.setattr(native.shutil, "which", lambda name: str(daemon))
    return dict(native_transfer_library=str(library)), daemon


def test_installed_daemon_and_python_package_do_not_require_env(prerequisites):
    mm, _ = prerequisites
    assert all(check["passed"] for check in native.check_native_prerequisites([mm]))


def test_missing_native_components_are_reported_together(prerequisites, monkeypatch):
    monkeypatch.setattr(native.shutil, "which", lambda name: None)
    def missing(name):
        raise ImportError("missing extension")
    monkeypatch.setattr(client_native.importlib, "import_module", missing)
    checks = native.check_native_prerequisites([{}])
    assert len(checks) == 3
    assert not any(check["passed"] for check in checks)
    assert "OMNI_FLOW_V2_TRANSFER_LIBRARY" in checks[0]["detail"]
    assert "OMNI_FLOW_V2_DAEMON" in checks[1]["detail"]
    assert "OMNI_FLOW_V2_NATIVE_PYTHONPATH" in checks[2]["detail"]


def test_nonexecutable_daemon_and_unloadable_library(prerequisites, monkeypatch):
    mm, daemon = prerequisites
    daemon.chmod(0o644)
    def broken(path):
        raise OSError("GLIBCXX_3.4.30 not found")
    monkeypatch.setattr(native.ctypes, "CDLL", broken)
    checks = native.check_native_prerequisites([mm])
    assert not checks[0]["passed"] and "GLIBCXX" in checks[0]["detail"]
    assert not checks[1]["passed"]


def test_config_overrides_invalid_environment(prerequisites, monkeypatch):
    mm, daemon = prerequisites
    monkeypatch.setenv("OMNI_FLOW_V2_DAEMON", "/missing/daemon")
    monkeypatch.setenv("OMNI_FLOW_V2_TRANSFER_LIBRARY", "/missing/library")
    mm["native_binary"] = str(daemon)
    assert all(check["passed"] for check in native.check_native_prerequisites([mm]))


@pytest.mark.parametrize("abi", [0, 2])
def test_unpatched_transfer_sdk_is_rejected(prerequisites, monkeypatch, abi):
    mm, _ = prerequisites
    monkeypatch.setattr(native.ctypes, "CDLL", lambda path: SimpleNamespace(omniFlowCompletionABI=lambda: abi))
    checks = native.check_native_prerequisites([mm])
    assert not checks[0]["passed"]
    assert "pinned patched TransferEngine" in checks[0]["detail"]


def test_explicit_bad_daemon_does_not_fall_back_to_path(prerequisites, monkeypatch):
    mm, _ = prerequisites
    monkeypatch.setenv("OMNI_FLOW_V2_DAEMON", "/missing/daemon")
    assert not native.check_native_prerequisites([mm])[1]["passed"]


def test_missing_memory_manager_skips_checks(prerequisites):
    assert native.check_native_prerequisites([]) == []


def _deployment():
    capability = SimpleNamespace(status="supported", resource="resource.yaml", deployments=["local"])
    node = SimpleNamespace(id="service", lifecycle="command", working_directory=None, env={"OMNI_FLOW_V2_NATIVE_PYTHONPATH": "/native"})
    suite = SimpleNamespace(suite=SimpleNamespace(deployment="local"), deployment=SimpleNamespace(strategy="local", nodes=[node]))
    return SimpleNamespace(platforms={"gpu": capability}), suite


def test_ci_probes_binding_worker_env_and_caches(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    calls = []
    def run(self, command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(succeeded=True, stdout='{"native_checks": []}', stderr="")
    monkeypatch.setattr(preflight.BindingExecutor, "run", run)
    binding = NodeBinding(id="service", host="worker.example", workdir="/checkout", transport="ssh")
    cache, checks = {}, []
    for _ in range(2):
        preflight._native_deployment_preflight(tmp_path, manifest, suite, {"service": binding}, None, checks, "model.suite", cache)
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert 'source omni_flow/deploy/create_env.sh && "$PYTHON"' in command
    assert "omni_flow.deploy.native_preflight resource.yaml" in command
    assert kwargs["node"] == binding and kwargs["cwd"] == "/checkout"
    assert kwargs["env"]["OMNI_FLOW_V2_NATIVE_PYTHONPATH"] == "/native"
    assert all(check["passed"] for check in checks)


def test_ci_blocks_on_native_probe_failure(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    monkeypatch.setattr(preflight.BindingExecutor, "run", lambda *a, **kw: SimpleNamespace(succeeded=False, stdout="missing native", stderr=""))
    checks = []
    with pytest.raises(RuntimeError, match="native preflight failed"):
        preflight._native_deployment_preflight(tmp_path, manifest, suite, {}, None, checks, "model.suite", {})
    assert not checks[0]["passed"]


def test_ci_probes_resource_only_remote_native_environment(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    suite.deployment.strategy = "distributed"
    node = suite.deployment.nodes[0]
    node.lifecycle = "resource_only"
    monkeypatch.setenv("OMNI_FLOW_V2_DAEMON", "/shared/daemon")
    monkeypatch.setenv("OMNI_FLOW_V2_NATIVE_PYTHONPATH", "/parent/native")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/shared/sdk-lib")
    monkeypatch.setenv("OMNI_FLOW_PYTHON_BIN", "/shared/runtime/bin/python")
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    binding = NodeBinding(id=node.id, host="decode.example", transport="ssh", workdir="/checkout")
    calls = []
    def run(self, command, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(succeeded=False, stdout="remote native missing", stderr="")
    monkeypatch.setattr(preflight.BindingExecutor, "run", run)
    checks = []
    with pytest.raises(RuntimeError, match="remote native missing"):
        preflight._native_deployment_preflight(tmp_path, manifest, suite, {node.id: binding}, None, checks, "remote", {})
    assert calls[0]["node"] == binding
    assert calls[0]["env"]["OMNI_FLOW_V2_DAEMON"] == "/shared/daemon"
    assert calls[0]["env"]["LD_LIBRARY_PATH"] == "/shared/sdk-lib"
    assert calls[0]["env"]["OMNI_FLOW_PYTHON_BIN"] == "/shared/runtime/bin/python"
    assert calls[0]["env"]["PYTHONNOUSERSITE"] == "1"
    assert calls[0]["env"]["OMNI_FLOW_V2_NATIVE_PYTHONPATH"] == "/native"
    assert not checks[0]["passed"]


def test_selected_model_checks_native_before_model_readiness(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    manifest.platforms["gpu"].config = None
    (tmp_path / "resource.yaml").write_text("resources: {}\n")
    monkeypatch.setattr(preflight, "load_manifest", lambda path: manifest)
    monkeypatch.setattr(preflight, "apply_pipeline_overrides", lambda value, model: value)
    monkeypatch.setattr(preflight, "build_execution_plan", lambda *a, **kw: SimpleNamespace(suites=[suite]))
    monkeypatch.setattr(preflight, "validate_deployment_environment", lambda deployment: None)
    monkeypatch.setattr(preflight.BindingExecutor, "run", lambda *a, **kw: SimpleNamespace(succeeded=False, stdout="OMNI_FLOW_V2_DAEMON missing", stderr=""))
    model = dict(name="example", manifest="ci.yaml", level="gpu")
    checks = []
    reports = preflight._model_preflight(
        tmp_path, [model], {preflight._model_signature(model)}, {}, None, {}, {},
        checks, {}, check_model_resources=True,
    )
    assert not reports[0]["passed"]
    assert "OMNI_FLOW_V2_DAEMON missing" in reports[0]["error"]
    assert checks[0]["name"].startswith("native_data_flow:")


def test_native_probe_selects_node_accelerator_profile(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    manifest.platforms["npu"] = SimpleNamespace(status="supported", resource="npu.yaml", deployments=["local"])
    suite.deployment.nodes[0].resources = SimpleNamespace(accelerator_type="gpu")
    calls = []
    def run(self, command, **kwargs):
        calls.append(command)
        return SimpleNamespace(succeeded=True, stdout="ok", stderr="")
    monkeypatch.setattr(preflight.BindingExecutor, "run", run)
    preflight._native_deployment_preflight(tmp_path, manifest, suite, {}, None, [], "mixed", {})
    assert len(calls) == 1 and "npu.yaml" not in calls[0]


def test_native_probe_does_not_retry_failed_ssh(tmp_path, monkeypatch):
    manifest, suite = _deployment()
    binding = NodeBinding(id="service", host="decode.example", transport="ssh")
    def forbidden(*args, **kwargs):
        pytest.fail("native probe must not connect after SSH preflight failed")
    monkeypatch.setattr(preflight.BindingExecutor, "run", forbidden)
    with pytest.raises(RuntimeError, match="failed SSH target"):
        preflight._native_deployment_preflight(tmp_path, manifest, suite, {"service": binding}, None, [], "remote", {}, ssh_status={binding.ssh_target: False})


def test_create_env_supplies_native_path_to_fresh_worker_python(tmp_path):
    # Exercise the actual launch environment, not a mutation of CI's sys.path.
    extension = tmp_path / "omni_flow_data_flow_v2_native.py"
    extension.write_text("class Client: pass\n")
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, OMNI_FLOW_PYTHON_BIN=sys.executable, OMNI_FLOW_V2_NATIVE_PYTHONPATH=str(tmp_path))
    result = subprocess.run(
        ["bash", "-c", 'source omni_flow/deploy/create_env.sh >/dev/null && "$PYTHON" -c \'import omni_flow_data_flow_v2_native as n; print(n.__file__)\''],
        cwd=root, env=env, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(extension)
