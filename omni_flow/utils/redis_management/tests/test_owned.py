from __future__ import annotations

import json
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.manifest import Manifest, load_manifest
from omni_flow.utils.redis_management.owned import (
    _RESET_QUIESCENCE_TIMEOUT_S,
    ManagedRedis,
    ManagedRedisError,
)
from omni_flow.ci.runner import SuiteRunner


class _FakeModelExecutor(Executor):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        self.calls.append((node.id, command, dict(env or {})))
        return CommandResult(command, node.id, 0, 0, 1, "fake response", "")


def test_reset_reflushes_late_writes_until_database_is_quiescent(
    tmp_path, monkeypatch
):
    context = RunContext("managed-late-write", tmp_path, "fixture", "local", "smoke")
    managed = ManagedRedis(ArtifactStore(context))
    managed._ownership = {
        "status": "ready",
        "pid": 123,
        "host": "127.0.0.1",
        "port": 45678,
    }
    sizes = iter([1, 0, 3, 0, 0, 0])
    flushes = []
    monkeypatch.setattr(
        "omni_flow.utils.redis_management.owned._process_alive", lambda _pid: True
    )
    monkeypatch.setattr(
        "omni_flow.utils.redis_management.owned._ownership_mismatch",
        lambda _ownership, _run_id: None,
    )
    monkeypatch.setattr(
        "omni_flow.utils.redis_management.owned._redis_integer_command",
        lambda _host, _port, _command: next(sizes),
    )
    monkeypatch.setattr(
        "omni_flow.utils.redis_management.owned._redis_ok_command",
        lambda _host, _port, command: flushes.append(command),
    )
    monkeypatch.setattr("omni_flow.utils.redis_management.owned.time.sleep", lambda _s: None)

    report = managed.reset_database(boundary="old->new")

    assert report["keys_before"] == 1
    assert report["keys_removed"] == 4
    assert report["keys_after"] == 0
    assert report["flush_attempts"] == 2
    assert report["stable_zero_checks"] == 3
    assert flushes == [("FLUSHDB",), ("FLUSHDB",)]


def test_reset_deadline_covers_asynchronous_accelerator_shutdown_tail():
    assert _RESET_QUIESCENCE_TIMEOUT_S >= 30.0


def _local_manifest(*, restart_policy: str = "once") -> Manifest:
    return Manifest.model_validate(
        {
            "name": "managed-fixture",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {"nodes": [{"id": "service", "start": "fake-model-start"}]}
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": restart_policy,
                    "runs": [{"id": "request", "command": "fake-request"}],
                }
            ],
        }
    )


@pytest.mark.skipif(
    shutil.which("redis-server") is None, reason="redis-server unavailable"
)
def test_fake_model_receives_run_owned_redis_and_shm(tmp_path):
    executor = _FakeModelExecutor()
    context = RunContext("managed-fake", tmp_path, "managed-fixture", "local", "smoke")
    summary = SuiteRunner(_local_manifest(), context, executor=executor).run("smoke")

    assert summary["verdict"] == "passed"
    assert summary["managed_redis"]["status"] == "stopped"
    assert summary["managed_redis"]["port"] not in {6379, 16379}
    assert summary["owned_shm"]["status"] == "stopped"
    assert not Path(summary["owned_shm"]["path"]).exists()
    start_env = next(
        env for _, command, env in executor.calls if command == "fake-model-start"
    )
    run_env = next(
        env for _, command, env in executor.calls if command == "fake-request"
    )
    assert start_env["REDIS_HOST"] == run_env["REDIS_HOST"] == "127.0.0.1"
    assert start_env["REDIS_PORT"] == run_env["REDIS_PORT"]
    assert start_env["OMNI_FLOW_SHM_PREFIX"] == run_env["OMNI_FLOW_SHM_PREFIX"]
    ownership = json.loads(
        (tmp_path / "managed-fake/managed_redis/ownership.json").read_text()
    )
    assert ownership["run_id"] == "managed-fake"
    assert ownership["status"] == "stopped"


@pytest.mark.skipif(
    shutil.which("redis-server") is None, reason="redis-server unavailable"
)
def test_real_runner_does_not_replace_shared_redis_listeners(tmp_path):
    before = {port: _redis_process_id(port) for port in (6379, 16379)}
    manifest = _local_manifest(restart_policy="never")
    manifest.suites[0].runs[0].command = (
        'test "$REDIS_PORT" != 6379; test "$REDIS_PORT" != 16379; '
        'test -f "$OMNI_FLOW_SHM_PREFIX/.omni-ci-owner.json"; '
        "printf '%s' \"$REDIS_PORT\""
    )
    context = RunContext("managed-real", tmp_path, manifest.name, "local", "smoke")
    summary = SuiteRunner(manifest, context).run("smoke")
    after = {port: _redis_process_id(port) for port in (6379, 16379)}

    assert summary["verdict"] == "passed"
    assert summary["managed_redis"]["port"] not in {6379, 16379}
    assert before == after


@pytest.mark.skipif(
    shutil.which("redis-server") is None or shutil.which("redis-cli") is None,
    reason="redis-server/redis-cli unavailable",
)
def test_runner_resets_private_redis_between_suites(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "managed-boundary-fixture",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {"nodes": [{"id": "service", "start": "true"}]}
            },
            "suites": [
                {
                    "id": "first",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "seed",
                            "command": 'redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" SET stale-session present',
                        }
                    ],
                },
                {
                    "id": "second",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "assert-clean",
                            "command": 'test "$(redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" DBSIZE)" = 0',
                        }
                    ],
                },
            ],
        }
    )
    context = RunContext(
        "managed-suite-boundary", tmp_path, manifest.name, "local", "smoke"
    )

    summary = SuiteRunner(manifest, context).run("smoke")

    assert summary["verdict"] == "passed"
    resets = summary["managed_redis"]["resets"]
    assert len(resets) == 1
    assert resets[0]["boundary"] == "first->second"
    assert resets[0]["keys_removed"] == 1
    assert resets[0]["keys_after"] == 0
    assert json.loads(
        (tmp_path / "managed-suite-boundary/managed_redis/resets.json").read_text()
    ) == resets


@pytest.mark.skipif(
    shutil.which("redis-server") is None or shutil.which("redis-cli") is None,
    reason="redis-server/redis-cli unavailable",
)
def test_runner_resets_private_redis_between_per_run_deployments(tmp_path):
    manifest = _local_manifest(restart_policy="per_run")
    manifest.deployments["local"].nodes[0].start = "true"
    manifest.deployments["local"].nodes[0].stop = "true"
    manifest.suites[0].runs = [
        manifest.suites[0].runs[0].model_copy(
            update={
                "id": "seed",
                "command": (
                    'redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" '
                    "SET stale-session present"
                ),
            }
        ),
        manifest.suites[0].runs[0].model_copy(
            update={
                "id": "assert-clean",
                "command": (
                    'test "$(redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" '
                    'DBSIZE)" = 0'
                ),
            }
        ),
    ]
    context = RunContext(
        "managed-per-run-boundary", tmp_path, manifest.name, "local", "smoke"
    )

    summary = SuiteRunner(manifest, context).run("smoke")

    assert summary["verdict"] == "passed"
    resets = summary["managed_redis"]["resets"]
    assert len(resets) == 1
    assert resets[0]["boundary"] == (
        "smoke.seed.001->smoke.assert-clean.001"
    )
    assert resets[0]["keys_removed"] == 1
    assert resets[0]["keys_after"] == 0
    assert json.loads(
        (
            tmp_path
            / "managed-per-run-boundary/managed_redis/resets.json"
        ).read_text()
    ) == resets


def test_remote_pd_explicitly_does_not_start_generic_redis(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "remote-fixture",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "remote": {
                    "strategy": "distributed",
                    "managed_redis": False,
                    "nodes": [{"id": "orchestrator", "start": "fake-remote-start"}],
                }
            },
            "suites": [
                {
                    "id": "remote",
                    "trigger": "weekly",
                    "level": "perf",
                    "deployment": "remote",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "request",
                            "command": "fake-remote-request",
                            "env": {"REDIS_PORT": "27379"},
                        }
                    ],
                }
            ],
        }
    )
    executor = _FakeModelExecutor()
    context = RunContext(
        "remote-no-generic-redis", tmp_path, manifest.name, "remote", "perf"
    )
    summary = SuiteRunner(
        manifest,
        context,
        executor=executor,
        inventory={"orchestrator": NodeBinding("orchestrator", transport="local")},
    ).run("perf")

    assert summary["verdict"] == "passed"
    assert summary["managed_redis"]["status"] == "not_required"
    assert summary["owned_shm"]["status"] == "not_required"
    assert not (tmp_path / "remote-no-generic-redis/managed_redis").exists()
    run_env = next(
        env for _, command, env in executor.calls if command == "fake-remote-request"
    )
    assert run_env["REDIS_PORT"] == "27379"


def test_deepseek_remote_pd_owns_its_27379_redis():
    manifest = load_manifest("omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml")
    deployment = manifest.deployments["remote_pd_2node_4gpu"]
    assert deployment.managed_redis is False
    assert deployment.uses_managed_redis() is False
    orchestrator = next(node for node in deployment.nodes if node.id == "orchestrator")
    assert orchestrator.env["REDIS_PORT"] == "27379"


def test_example_start_scripts_do_not_force_shared_redis_ports():
    checked = 0
    for path in Path("omni_flow/examples").rglob("start*.sh"):
        if "runs" in path.parts:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if "--redis-port" in line:
                checked += 1
                assert "${REDIS_PORT" in line, f"{path}: {line}"
            if "--redis-host" in line:
                assert "${REDIS_HOST" in line, f"{path}: {line}"
    assert checked >= 10


@pytest.mark.skipif(
    shutil.which("redis-server") is None, reason="redis-server unavailable"
)
def test_resume_refuses_pid_without_matching_run_marker(tmp_path):
    foreign = subprocess.Popen(["sleep", "30"])
    try:
        context = RunContext("owned-resume", tmp_path, "model", "local", "smoke")
        store = ArtifactStore(context)
        manager = ManagedRedis(store)
        manager.root.mkdir(parents=True)
        stat_fields = (
            Path(f"/proc/{foreign.pid}/stat").read_text().rsplit(")", 1)[1].split()
        )
        store.atomic_write_json(
            manager.marker_path,
            {
                "schema_version": "1.0",
                "run_id": context.run_id,
                "pid": foreign.pid,
                "process_start_ticks": stat_fields[19],
                "executable": str(Path(f"/proc/{foreign.pid}/exe").resolve()),
                "host": "127.0.0.1",
                "port": 40000,
                "status": "ready",
            },
        )
        with pytest.raises(ManagedRedisError, match="exact run ownership"):
            manager.start()
        assert foreign.poll() is None
    finally:
        foreign.terminate()
        foreign.wait(timeout=5)


def _redis_process_id(port: int) -> str | None:
    """Read Redis INFO process_id when a non-authenticated listener exists."""
    request = b"*2\r\n$4\r\nINFO\r\n$6\r\nserver\r\n"
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5) as connection:
            connection.sendall(request)
            response = connection.recv(65536).decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in response.splitlines():
        if line.startswith("process_id:"):
            return line.partition(":")[2].strip()
    return None
