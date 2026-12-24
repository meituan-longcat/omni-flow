from __future__ import annotations

import subprocess
import os
import sys
from pathlib import Path

import pytest
import yaml

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.discovery import discover_example_stages
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.lifecycle import DeploymentLifecycle
from omni_flow.ci.manifest import (
    Manifest,
    load_manifest,
    validate_deployment_environment,
)
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.preflight import (
    _registered_submodule_check,
    _ssh_probe,
    run_preflight,
)
from omni_flow.ci import pipeline


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml"
DEEPSEEK_CI = ROOT / "omni_flow/examples/deepseek_v2_llm_only/ci"
RESOURCE_TEMPLATE = DEEPSEEK_CI / "resources/remote_pd.json"
WORKER_SSH_SETUP = ROOT / "omni_flow/ci/setup_worker_ssh.sh"


def test_pd_dispatcher_suite_catalog_matches_declared_manifest():
    result = subprocess.run(['env', '-i', 'PATH=' + os.environ['PATH'], 'bash', '-c',
        'source "$1"; printf "%s\\n" "$DEEPSEEK_PD_DEFAULT_SUITES" "$DEEPSEEK_PD_ALLOWED_SUITES"',
        'pd-catalog', str(DEEPSEEK_CI/'resources/remote_pd.env')],
        capture_output=True, text=True, check=True)
    declared = {suite['id'] for suite in yaml.safe_load(MANIFEST.read_text())['suites']}
    for line in result.stdout.splitlines():
        suites = line.split(',')
        assert len(suites) == len(set(suites))
        assert set(suites) == declared


def test_preflight_allows_initialized_submodule_identity_drift(monkeypatch):
    monkeypatch.setattr(
        "omni_flow.ci.preflight.repository_submodule_status",
        lambda _root: [
            {
                "path": "sglang",
                "initialized": True,
                "matches_gitlink": False,
                "head_sha": "recorded-head",
                "index_sha": "recorded-index",
                "actual_sha": "local-implementation",
            }
        ],
    )
    monkeypatch.setattr(
        "omni_flow.ci.preflight.repository_submodule_files",
        lambda _root: ["sglang/python/sglang/__init__.py"],
    )

    detail, passed = _registered_submodule_check(ROOT)

    assert passed is True
    assert "identity drift allowed" in detail
    assert "local-implementation" in detail


def test_preflight_still_rejects_uninitialized_submodule(monkeypatch):
    monkeypatch.setattr(
        "omni_flow.ci.preflight.repository_submodule_status",
        lambda _root: [
            {
                "path": "sglang",
                "initialized": False,
                "matches_gitlink": False,
            }
        ],
    )

    detail, passed = _registered_submodule_check(ROOT)

    assert passed is False
    assert "source unavailable" in detail


def test_worker_ssh_setup_is_strict_and_verifies_passwordless_login():
    script = WORKER_SSH_SETUP.read_text(encoding="utf-8")
    assert "ssh-copy-id" in script
    assert "ssh-keygen -t ed25519" in script
    assert "StrictHostKeyChecking=yes" in script
    assert "UserKnownHostsFile=$known_hosts" in script
    assert "BatchMode=yes" in script
    assert "OMNI_CI_SSH_ACCEPT_HOST_KEY" in script


def test_local_deepseek_shm_contract_matches_eleven_gib_hosts():
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    resource = yaml.safe_load(
        (ROOT / "omni_flow/examples/deepseek_v2_llm_only/resource.yaml").read_text(
            encoding="utf-8"
        )
    )
    local_node = manifest["deployments"]["local_single"]["nodes"][0]
    memory_manager = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory_manager["cpu_capacity_gb"] == 4
    assert local_node["resources"]["shared_memory_gb"] == 7


class _RecordingExecutor(Executor):
    def __init__(self) -> None:
        self.calls = []

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        self.calls.append((node, command, dict(env or {})))
        return CommandResult(command, node.id, 0, 0.0, 1.0, "", "")


def test_remote_pd_manifest_covers_all_four_gpu_topologies_with_owned_harness(monkeypatch):
    # Inspect the unbound template even when CI runs inside a PD environment.
    monkeypatch.delenv("OMNI_CI_PD_RUN_ID", raising=False)
    manifest = load_manifest(MANIFEST)
    deployment = manifest.deployments["remote_pd_2node_4gpu"]
    suites = [
        next(item for item in manifest.suites if item.id == f"remote_pd_{topology}")
        for topology in ("p1d1", "p1d2", "p2d1")
    ]
    suite = suites[0]
    perf_run = next(run for run in suite.runs if run.id == "pd_stress")
    accuracy_runs = [
        next(run for run in suite.runs if run.id == run_id)
        for run_id in ("gsm8k_rule_accuracy", "mmlu_pro_accuracy")
    ]
    for run in accuracy_runs:
        assert 'state="$OMNI_CI_DEPLOYMENT_ARTIFACT_DIR/pd_2node/active.env"' in run.command
        assert '. "$state"' in run.command
        assert 'test "$RUN_ID" = "$OMNI_CI_PD_RUN_ID"' in run.command
        assert 'test "$RUN_STATUS" = running' in run.command
        assert (
            '--url "http://$ENTRY_HOST:$ENTRY_PORT/v1/chat/completions"'
            in run.command
        )
        assert 'test -n "$ENTRY_HOST"' in run.command
    assert 'export OMNI_FLOW_PD_CONCURRENCY="$measured_concurrency"' in perf_run.command
    assert "OMNI_FLOW_PD_CONCURRENCY=32" not in perf_run.command
    assert deployment.nodes[0].lifecycle == "resource_only"
    assert deployment.nodes[1].lifecycle == "command"
    command_text = "\n".join(
        filter(
            None,
            [
                deployment.nodes[1].start,
                deployment.nodes[1].ready,
                deployment.nodes[1].stop,
                perf_run.command,
            ],
        )
    )
    assert (
        "omni_flow/examples/deepseek_v2_llm_only/run_pd.sh"
    ) in command_text
    for action in ('start "$topology"', 'benchmark "$topology"', "stop"):
        assert action in command_text
    assert 'bash "$harness" status' not in perf_run.command
    assert "DEEPSEEK_CI_PERF_PREWARMUP" in perf_run.command
    assert "DEEPSEEK_CI_PERF_WARMUP" in perf_run.command
    assert 'OMNI_FLOW_PD_REQUEST_TIMEOUT="600"' in perf_run.command
    assert "OMNI_CI_PD_WARMUP" not in perf_run.command
    assert "OMNI_FLOW_PD_ANALYSIS_LOG_OFFSET" in perf_run.command
    assert "warmup-analysis.json" in perf_run.command
    assert "warmup_merge.py" in perf_run.command
    assert perf_run.performance.warmup.minimum_successes == 5
    output_tokens = perf_run.performance.metrics["output_tokens"]
    assert output_tokens.path == "summary.approx_output_tokens"
    assert output_tokens.statistic == "value"
    assert output_tokens.minimum == 1
    assert "OMNI_FLOW_PD_USE_EXISTING_RAY" in deployment.nodes[1].env
    assert deployment.nodes[1].env["OMNI_FLOW_PD_USE_EXISTING_RAY"] == "0"
    assert deployment.nodes[1].env["OMNI_FLOW_PD_TOPOLOGY_PORT_STRIDE"] == "300"
    assert deployment.nodes[1].env["OMNI_FLOW_PD_SSH_KNOWN_HOSTS"]
    assert deployment.nodes[1].env["OMNI_FLOW_PD_SSH_IDENTITY"]
    remote_ports = set(deployment.nodes[0].service_ports)
    orchestrator_ports = set(deployment.nodes[1].service_ports)
    for offset in (0, 300, 600):
        assert {26380 + offset, 28031 + offset} <= remote_ports
        assert set(range(29001 + offset, 29007 + offset)) <= remote_ports
        assert {
            26380 + offset,
            27379 + offset,
            28031 + offset,
            28181 + offset,
        } <= orchestrator_ports
        assert set(range(29001 + offset, 29007 + offset)) <= orchestrator_ports
    assert "omni_flow/ci/strict_ssh" in command_text
    assert suite.log_analysis is not None
    assert suite.log_analysis.directories == ["pd_2node/${OMNI_CI_PD_RUN_ID}/logs"]
    assert suite.log_analysis.max_file_bytes == 96 * 1024 * 1024

    config = yaml.safe_load((ROOT / "omni_flow/ci/pipeline.yaml").read_text())
    assert "models" not in config
    stages = discover_example_stages(ROOT, config["discovery"])
    stage = next(item for item in stages if item["suite"] == "remote_pd_p1d1")
    assert stage["name"] == "deepseek_v2_llm_only"
    assert stage["variant"] == "remote_pd_2node_4gpu"
    assert stage["trigger"] == "weekly"
    assert {
        item["suite"] for item in stages if item["name"] == "deepseek_v2_llm_only"
    } >= {"remote_pd_p1d1", "remote_pd_p1d2", "remote_pd_p2d1"}


def test_deepseek_has_no_mutable_default_model_revision(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_CI_MODEL_REVISION", raising=False)
    manifest = load_manifest(MANIFEST)
    assert manifest.runtime.model_revision == "unconfigured"


def test_pd_launcher_wait_timeout_is_configurable():
    script = (
        ROOT / "omni_flow/examples/deepseek_v2_llm_only/run_pd.sh"
    ).read_text(encoding="utf-8")
    assert 'OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S="${OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S:-1200}"' in script
    assert '--wait-timeout "${OMNI_FLOW_PD_LAUNCH_WAIT_TIMEOUT_S}"' in script


def test_pd_service_start_timeout_covers_distributed_deployment_window():
    script = (
        ROOT / "omni_flow/examples/deepseek_v2_llm_only/run_pd.sh"
    ).read_text(encoding="utf-8")
    assert 'OMNI_FLOW_PD_START_TIMEOUT_S="${OMNI_FLOW_PD_START_TIMEOUT_S:-1800}"' in script
    assert "--wait-timeout 600" not in script


def test_short_pd_run_id_is_required_before_runtime(monkeypatch):
    deployment = load_manifest(MANIFEST).deployments["remote_pd_2node_4gpu"]
    monkeypatch.setenv("DEEPSEEK_CI_MODEL_REVISION", "deepseek-test-sha")
    monkeypatch.setenv("OMNI_CI_PD_KNOWN_HOSTS", "/tmp/known-hosts")
    monkeypatch.setenv("OMNI_CI_PD_SSH_IDENTITY", "/tmp/id-ci")
    monkeypatch.delenv("OMNI_CI_PD_RUN_ID", raising=False)
    with pytest.raises(EnvironmentError, match="OMNI_CI_PD_RUN_ID is unset"):
        validate_deployment_environment(deployment)
    monkeypatch.setenv("OMNI_CI_PD_RUN_ID", "x" * 25)
    with pytest.raises(EnvironmentError, match="exceeds 24"):
        validate_deployment_environment(deployment)
    monkeypatch.setenv("OMNI_CI_PD_RUN_ID", "pd-ci_0817")
    validate_deployment_environment(deployment)


def test_pd_ssh_wrapper_keeps_strict_options_first(tmp_path):
    known_hosts = tmp_path / "known_hosts"
    identity = tmp_path / "identity"
    known_hosts.write_text("fixture\n", encoding="utf-8")
    identity.write_text("fixture\n", encoding="utf-8")
    wrapper = ROOT / "omni_flow/ci/strict_ssh/ssh"
    completed = subprocess.run(
        [
            str(wrapper),
            "-G",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "example.invalid",
        ],
        env={
            "PATH": "/usr/bin:/bin",
            "OMNI_FLOW_PD_SSH_KNOWN_HOSTS": str(known_hosts),
            "OMNI_FLOW_PD_SSH_IDENTITY": str(identity),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    settings = completed.stdout.casefold()
    assert "stricthostkeychecking true" in settings
    assert f"userknownhostsfile {known_hosts}".casefold() in settings


def test_pd_ssh_wrapper_rejects_non_socket_control_path(tmp_path):
    known_hosts = tmp_path / "known_hosts"
    identity = tmp_path / "identity"
    control_path = tmp_path / "not-a-socket"
    for path in (known_hosts, identity, control_path):
        path.write_text("fixture\n", encoding="utf-8")
    wrapper = ROOT / "omni_flow/ci/strict_ssh/ssh"

    completed = subprocess.run(
        [str(wrapper), "-G", "example.invalid"],
        env={
            "PATH": "/usr/bin:/bin",
            "OMNI_FLOW_PD_SSH_KNOWN_HOSTS": str(known_hosts),
            "OMNI_FLOW_PD_SSH_IDENTITY": str(identity),
            "OMNI_FLOW_PD_SSH_CONTROL_PATH": str(control_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "existing absolute socket" in completed.stderr


def test_ssh_probe_timeout_is_a_structured_failure(monkeypatch):
    binding = NodeBinding(
        "remote", "192.0.2.10", "/srv/omni-flow", {"ssh_user": "ci"}, "ssh"
    )

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], timeout=20, output="partial")

    monkeypatch.setattr("omni_flow.ci.preflight.subprocess.run", timeout)
    result = _ssh_probe(binding)
    assert result.returncode == 124
    assert result.stdout == "partial"
    assert "timed out after 20 seconds" in result.stderr


def test_resource_only_remote_node_never_executes_ssh_lifecycle(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "pd_contract",
            "deployments": {
                "remote": {
                    "strategy": "distributed",
                    "nodes": [
                        {
                            "id": "remote_decode",
                            "role": "decode",
                            "lifecycle": "resource_only",
                        },
                        {
                            "id": "orchestrator",
                            "role": "orchestrator",
                            "depends_on": ["remote_decode"],
                            "start": "launch ${nodes.remote_decode.ssh_target}",
                            "stop": "stop-local",
                            "env": {"REMOTE": "${nodes.remote_decode.ssh_target}"},
                        },
                    ],
                }
            },
            "suites": [
                {
                    "id": "pd",
                    "trigger": "weekly",
                    "level": "perf",
                    "deployment": "remote",
                    "runs": [{"id": "bench", "command": "true"}],
                }
            ],
        }
    )
    plan = build_execution_plan(manifest, "perf").suites[0]
    inventory = {
        "remote_decode": NodeBinding(
            "remote_decode",
            "192.0.2.10",
            "/srv/omni-flow",
            {"ssh_user": "ci"},
            "ssh",
        ),
        "orchestrator": NodeBinding(
            "orchestrator", "127.0.0.1", str(ROOT), {}, "local"
        ),
    }
    executor = _RecordingExecutor()
    store = ArtifactStore(
        RunContext("pd-unit", tmp_path, "pd_contract", "remote", "perf")
    )
    lifecycle = DeploymentLifecycle(plan, executor, inventory, store)
    lifecycle.start()
    lifecycle.stop()

    assert [(call[0].id, call[1]) for call in executor.calls] == [
        ("orchestrator", "launch ci@192.0.2.10"),
        ("orchestrator", "stop-local"),
    ]
    assert executor.calls[0][2]["REMOTE"] == "ci@192.0.2.10"
    assert executor.calls[0][2]["OMNI_CI_SUITE_ID"] == "pd"


def test_preflight_reports_ssh_auth_failure_without_starting(tmp_path, monkeypatch):
    model_root = tmp_path / "model"
    model_root.mkdir()
    model_config = model_root / "config.json"
    model_config.write_text("{}\n", encoding="utf-8")
    asset_manifest = tmp_path / "assets.yaml"
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    known_hosts = tmp_path / "known_hosts"
    identity = tmp_path / "id_ci"
    known_hosts.write_text("example.invalid ssh-ed25519 AAAA\n", encoding="utf-8")
    identity.write_text("placeholder\n", encoding="utf-8")

    values = {
        "OMNI_CI_REPO_ROOT": str(ROOT),
        "OMNI_CI_PD_LOCAL_DATA_IP": "10.0.0.1",
        "OMNI_CI_PD_REMOTE_MGMT_HOST": "192.0.2.10",
        "OMNI_CI_PD_REMOTE_USER": "ci",
        "OMNI_CI_PD_REMOTE_DATA_IP": "10.0.0.2",
        "OMNI_CI_PD_KNOWN_HOSTS": str(known_hosts),
        "OMNI_CI_PD_SSH_IDENTITY": str(identity),
        "OMNI_CI_PD_RUN_ID": "pd-auth-test",
        "DEEPSEEK_CI_MODEL_REVISION": "deepseek-test-sha",
        "OMNI_FLOW_MODEL_ROOT": str(model_root),
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)

    ssh_calls = []

    def reject_auth(binding):
        ssh_calls.append(binding.ssh_target)
        return subprocess.CompletedProcess(
            ["ssh"], 255, stdout="", stderr="Permission denied (publickey)."
        )

    monkeypatch.setattr("omni_flow.ci.preflight._ssh_probe", reject_auth)
    monkeypatch.setattr(
        "omni_flow.ci.preflight._allocation_ports_available",
        lambda allocation, ports: (True, "ports available"),
    )
    monkeypatch.setattr(
        "omni_flow.ci.preflight._benchmark_preflight",
        lambda *args, **kwargs: {"checks": [], "report": {"all_available": True}},
    )
    monkeypatch.setattr(
        "omni_flow.ci.preflight._local_accelerator_inventory",
        lambda: {
            "platform": "gpu",
            "devices": [
                {
                    "index": str(index),
                    "name": "H20",
                    "memory_total_mb": "143360",
                    "memory_free_mb": "143360",
                    "utilization_percent": "0",
                    "driver_version": "test",
                }
                for index in range(2)
            ],
        },
    )

    discovered = discover_example_stages(ROOT)
    model = {
        **next(item for item in discovered if item["suite"] == "remote_pd_p1d1"),
        "model_revision": "deepseek-test-sha",
        "model_ready_checks": [str(model_config)],
    }
    config = {
        "schema_version": "1.0",
        "dataset_root": str(tmp_path),
        "asset_manifest": str(asset_manifest),
        "artifact_root": str(tmp_path / "artifacts"),
        "discovery": {"root": "omni_flow/examples", "run_by_default": False},
        "resource_inventory": str(RESOURCE_TEMPLATE),
        "preflight": {
            "min_artifact_free_gb": 0,
            "min_dataset_free_gb": 0,
            "min_shm_free_gb": 0,
            "ports": [],
        },
    }
    report = run_preflight(
        config,
        root=ROOT,
        discovered_models=[model],
        selected_models=[model],
    )
    assert report["passed"] is False
    assert ssh_calls == ["ci@192.0.2.10"]
    failed = [item for item in report["checks"] if item["name"].startswith("ssh:")]
    assert failed and failed[0]["passed"] is False
    assert "Permission denied" in failed[0]["detail"]


def test_pipeline_preflight_only_never_constructs_model_runner(tmp_path, monkeypatch):
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(tmp_path / "assets.yaml"),
                "discovery": {"root": "omni_flow/examples", "run_by_default": False},
                "resource_inventory": str(RESOURCE_TEMPLATE),
            }
        ),
        encoding="utf-8",
    )
    constructed = []

    class _ForbiddenRunner:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))
            raise AssertionError("preflight-only must not construct a SuiteRunner")

    monkeypatch.setattr(pipeline, "SuiteRunner", _ForbiddenRunner)
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *args, **kwargs: {
            "schema_version": "1.0",
            "passed": False,
            "checks": [
                {
                    "name": "ssh:decode",
                    "passed": False,
                    "detail": "Permission denied (publickey).",
                }
            ],
            "machine_fingerprint": "test-machine",
        },
    )
    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "pd-preflight-unit",
            "--model",
            "deepseek_v2_llm_only",
            "--tier",
            "weekly",
            "--preflight-only",
        ]
    )
    assert rc == 1
    assert constructed == []


def test_pd_python_selection_preserves_ssh_policy_wrapper(tmp_path):
    wrapper = tmp_path / "ssh"
    wrapper.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
    wrapper.chmod(0o755)
    interpreter_dir = tmp_path / "python-bin"
    interpreter_dir.mkdir()
    interpreter = interpreter_dir / "python"
    interpreter.symlink_to(sys.executable)
    shadow_ssh = interpreter_dir / "ssh"
    shadow_ssh.write_text("#!/bin/sh\nexit 98\n", encoding="utf-8")
    shadow_ssh.chmod(0o755)
    completed = subprocess.run(
        [
            "bash", "-c",
            'source "$1" --help >/dev/null; [[ "${SSH[0]}" == "$2" && "${OMNI_FLOW_PD_SSH_BINARY}" == "$2" ]]',
            "pd-policy-test",
            str(ROOT / "omni_flow/examples/deepseek_v2_llm_only/run_pd.sh"),
            str(wrapper),
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.defpath}",
            "OMNI_FLOW_PD_PYTHON_BIN": str(interpreter),
            "OMNI_FLOW_PD_RUN_ROOT": str(tmp_path / "runs"),
        },
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_pd_preflight_uses_preserved_ssh_binary(tmp_path, monkeypatch):
    from omni_flow.examples.deepseek_v2_llm_only import pd_preflight

    wrapper = tmp_path / "policy-ssh"
    wrapper.write_text("#!/bin/sh\nprintf 'selected-policy'\n", encoding="utf-8")
    wrapper.chmod(0o755)
    shadow = tmp_path / "ssh"
    shadow.write_text("#!/bin/sh\nexit 98\n", encoding="utf-8")
    shadow.chmod(0o755)
    monkeypatch.setenv("OMNI_FLOW_PD_SSH_BINARY", str(wrapper))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert pd_preflight._ssh("unused.invalid", "ignored") == "selected-policy"
