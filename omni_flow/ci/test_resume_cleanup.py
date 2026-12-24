from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import yaml
import pytest

from omni_flow.ci.cleanup import cleanup_runtime
from omni_flow.ci import pipeline
from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.owned_ray_tmp import OwnedRayTempDirectory


def test_cleanup_waits_for_owned_process_exit_after_kill(monkeypatch):
    from omni_flow.ci import cleanup

    identities = iter(["original-start", "original-start", "original-start", "original-start", None])
    sleeps = []
    signals = []
    monkeypatch.setattr(cleanup, "_processes", lambda: [(99999999, "owned-worker")])
    monkeypatch.setattr(cleanup, "_belongs_to_run", lambda *_: True)
    monkeypatch.setattr(cleanup, "_process_identity", lambda _: next(identities))
    monkeypatch.setattr(cleanup, "_gpu_process_ids", lambda: set())
    monkeypatch.setattr(cleanup.os, "kill", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(cleanup.time, "sleep", sleeps.append)

    report = cleanup_runtime(["owned-worker"], run_id="owned")

    assert report["matched_processes"][0]["escalated"] == "KILL"
    assert sleeps == [0.2, 0.05, 0.05]


def test_cleanup_does_not_wait_for_reused_pid(monkeypatch):
    from omni_flow.ci import cleanup

    identities = iter(["original-start", "new-start"])
    sleeps = []
    monkeypatch.setattr(cleanup, "_processes", lambda: [(99999999, "owned-worker")])
    ownership = iter([True, False])
    monkeypatch.setattr(cleanup, "_belongs_to_run", lambda *_: next(ownership))
    monkeypatch.setattr(cleanup, "_process_identity", lambda _: next(identities))
    monkeypatch.setattr(cleanup, "_gpu_process_ids", lambda: set())
    monkeypatch.setattr(cleanup.os, "kill", lambda *_: None)
    monkeypatch.setattr(cleanup.time, "sleep", sleeps.append)

    report = cleanup_runtime(["owned-worker"], run_id="owned")

    assert "escalated" not in report["matched_processes"][0]
    assert sleeps == [0.2]


def test_cleanup_fails_if_owned_process_does_not_exit(monkeypatch):
    from omni_flow.ci import cleanup

    monkeypatch.setattr(cleanup, "_processes", lambda: [(99999999, "owned-worker")])
    monkeypatch.setattr(cleanup, "_belongs_to_run", lambda *_: True)
    monkeypatch.setattr(cleanup, "_process_identity", lambda _: "original-start")
    monkeypatch.setattr(cleanup, "_gpu_process_ids", lambda: set())
    monkeypatch.setattr(cleanup.os, "kill", lambda *_: None)
    monkeypatch.setattr(cleanup.time, "sleep", lambda _: None)
    clock = iter([0.0, 61.0])
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: next(clock))

    with pytest.raises(RuntimeError, match="did not exit"):
        cleanup_runtime(["owned-worker"], run_id="owned")


def test_cleanup_waits_for_gpu_context_after_process_exit(monkeypatch):
    from omni_flow.ci import cleanup

    identities = iter(["original-start", None, None, None])
    gpu_pids = iter([{99999999, 88888888}, {88888888}])
    sleeps = []
    monkeypatch.setattr(cleanup, "_processes", lambda: [(99999999, "owned-worker")])
    monkeypatch.setattr(cleanup, "_belongs_to_run", lambda *_: True)
    monkeypatch.setattr(cleanup, "_process_identity", lambda _: next(identities))
    monkeypatch.setattr(cleanup, "_gpu_process_ids", lambda: next(gpu_pids))
    monkeypatch.setattr(cleanup.os, "kill", lambda *_: None)
    monkeypatch.setattr(cleanup.time, "sleep", sleeps.append)

    cleanup_runtime(["owned-worker"], run_id="owned")

    assert sleeps == [0.2, 0.05]


def test_match_all_owned_cleanup_never_touches_a_foreign_marker():
    owned_environment = os.environ.copy()
    owned_environment["OMNI_CI_RUN_ID"] = "resume-owned-unit"
    foreign_environment = os.environ.copy()
    foreign_environment["OMNI_CI_RUN_ID"] = "resume-foreign-unit"
    owned = subprocess.Popen(["sleep", "30"], env=owned_environment)
    foreign = subprocess.Popen(["sleep", "30"], env=foreign_environment)
    try:
        report = cleanup_runtime(
            [],
            run_id="resume-owned-unit",
            cleanup_shm=False,
            match_all_owned=True,
        )
        owned.wait(timeout=5)
        assert owned.returncode is not None
        assert foreign.poll() is None
        assert {item["pid"] for item in report["matched_processes"]} == {owned.pid}
        assert report["match_all_owned"] is True
        assert report["global_ray_stop"] is False
    finally:
        if owned.poll() is None:
            owned.terminate()
            owned.wait(timeout=5)
        if foreign.poll() is None:
            foreign.terminate()
            foreign.wait(timeout=5)


@pytest.mark.parametrize("command_name", [
    "tritonserver", "triton_python_backend_stub",
])
def test_default_cleanup_includes_owned_external_inference_processes(command_name):
    from uuid import uuid4
    from omni_flow.ci.manifest import RuntimeSpec

    run_id = f"external-inference-cleanup-{uuid4().hex}"
    owned_environment = {**os.environ, "OMNI_CI_RUN_ID": run_id}
    foreign_environment = {**os.environ, "OMNI_CI_RUN_ID": f"foreign-{run_id}"}
    # Actual OS process/marker checks, without loading a model or using GPUs.
    # argv[0] reproduces the external executable names in a ShellRole pipeline.
    executable = shutil.which("sleep")
    assert executable is not None
    owned = subprocess.Popen([command_name, "30"], executable=executable, env=owned_environment)
    foreign = subprocess.Popen([command_name, "30"], executable=executable, env=foreign_environment)
    try:
        report = cleanup_runtime(RuntimeSpec().cleanup_patterns, run_id=run_id, cleanup_shm=False)
        assert {item["pid"] for item in report["matched_processes"]} == {owned.pid}
        owned.wait(timeout=5)
        assert foreign.poll() is None
    finally:
        for process in (owned, foreign):
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


def test_cleanup_never_deletes_paths_by_fuzzy_run_id_name():
    run_id = "a"
    foreign = Path(tempfile.mkdtemp(prefix=f"foreign-{run_id}-", dir="/tmp"))
    sentinel = foreign / "owned-by-someone-else"
    sentinel.write_text("preserve", encoding="utf-8")
    try:
        report = cleanup_runtime((), run_id=run_id, cleanup_shm=True)
        assert sentinel.read_text(encoding="utf-8") == "preserve"
        assert report["removed_shared_memory"] == []
        assert report["legacy_shared_memory_cleanup_skipped"] is True
    finally:
        shutil.rmtree(foreign)


def test_pipeline_resume_reclaims_exact_local_stage_before_preflight(tmp_path):
    manifest_path = tmp_path / "examples/model/ci.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "name": "resume_model",
                "runtime": {
                    "accelerator_cleanup": False,
                    "cleanup_shm": False,
                    "cleanup_patterns": ["this-pattern-is-intentionally-irrelevant"],
                },
                "deployments": {
                    "local": {
                        "strategy": "local",
                        "nodes": [{"id": "service", "start": "true"}],
                    }
                },
                "suites": [
                    {
                        "id": "smoke",
                        "trigger": "pr",
                        "level": "smoke",
                        "deployment": "local",
                        "runs": [{"id": "request", "command": "true"}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    stage = {
        "stage_id": "model.resume_model.smoke.deadbeef00",
        "name": "resume_model",
        "manifest": "examples/model/ci.yaml",
        "suite": "smoke",
        "suites": ["smoke"],
        "level": "smoke",
        "variant": "local",
        "trigger": "pr",
        "artifact_key": "model-deadbeef00",
    }
    stage_run_id = pipeline._stage_run_id("resume-pipeline", stage)
    stage_parent = (
        tmp_path / "artifacts/resume-pipeline/models/resume_model/model-deadbeef00"
    )
    ray_tmp = OwnedRayTempDirectory(
        ArtifactStore(
            RunContext(
                stage_run_id,
                stage_parent,
                "resume_model",
                "local",
                "smoke",
            )
        )
    )
    ray_tmp.start()
    foreign_ray_tmp = OwnedRayTempDirectory(
        ArtifactStore(
            RunContext(
                "foreign-stage-run",
                tmp_path / "artifacts/foreign",
                "resume_model",
                "local",
                "smoke",
            )
        )
    )
    foreign_ray_tmp.start()
    environment = os.environ.copy()
    environment["OMNI_CI_RUN_ID"] = stage_run_id
    process = subprocess.Popen(["sleep", "30"], env=environment)
    try:
        report = pipeline._resume_reclaim_local_stages(
            tmp_path,
            tmp_path / "artifacts/resume-pipeline",
            "resume-pipeline",
            [stage],
        )
        process.wait(timeout=5)
        assert report["passed"] is True
        assert report["stages"][0]["status"] == "reclaimed"
        assert report["stages"][0]["port_release"]["status"] == "not_required"
        assert report["stages"][0]["run_id"] == stage_run_id
        assert {
            item["pid"]
            for item in report["stages"][0]["processes"]["matched_processes"]
        } == {process.pid}
        assert report["stages"][0]["owned_ray_tmp"]["status"] == "stopped"
        assert not ray_tmp.path.exists()
        assert foreign_ray_tmp.path.is_dir()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        if foreign_ray_tmp.path.exists() or foreign_ray_tmp.path.is_symlink():
            foreign_ray_tmp.stop()


def test_pipeline_resume_fails_closed_while_declared_port_is_occupied(tmp_path):
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    port = held.getsockname()[1]
    held.listen()
    manifest_path = tmp_path / "examples/model/ci.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "name": "resume_port_model",
                "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
                "deployments": {
                    "local": {
                        "strategy": "local",
                        "managed_redis": False,
                        "cleanup_timeout_s": 0.1,
                        "nodes": [
                            {
                                "id": "service",
                                "start": "true",
                                "service_ports": [port],
                            }
                        ],
                    }
                },
                "suites": [
                    {
                        "id": "smoke",
                        "trigger": "pr",
                        "level": "smoke",
                        "deployment": "local",
                        "runs": [{"id": "request", "command": "true"}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    stage = {
        "stage_id": "model.resume_port_model.smoke.deadbeef00",
        "name": "resume_port_model",
        "manifest": "examples/model/ci.yaml",
        "suite": "smoke",
        "suites": ["smoke"],
        "level": "smoke",
        "variant": "local",
        "trigger": "pr",
        "artifact_key": "model-deadbeef00",
    }
    try:
        report = pipeline._resume_reclaim_local_stages(
            tmp_path,
            tmp_path / "artifacts/resume-port-pipeline",
            "resume-port-pipeline",
            [stage],
        )
    finally:
        held.close()

    assert report["passed"] is False
    assert report["stages"][0]["status"] == "cleanup_failed"
    release = report["stages"][0]["port_release"]
    assert release["status"] == "timeout"
    assert release["occupied_ports"] == [port]


def _assert_preflight_port_probes(monkeypatch, port, *, available):
    import shlex
    import sys
    from types import SimpleNamespace

    from omni_flow.ci import preflight

    assert preflight._port_available("127.0.0.1", port) is available
    binding = SimpleNamespace(resolved_transport="local", attributes={}, ssh_target="test-host")
    allocation = SimpleNamespace(to_binding=lambda: binding)
    assert preflight._allocation_ports_available(allocation, [port])[0] is available

    # Run the actual remote Python payload against these same real sockets,
    # replacing only SSH transport; no external host is contacted.
    run = subprocess.run

    def local_remote_payload(command, **kwargs):
        assert command[0] == "ssh"
        payload = shlex.split(command[-1])
        assert payload[:2] == ["python3", "-c"]
        return run([sys.executable, *payload[1:]], **kwargs)

    binding.resolved_transport = "ssh"
    with monkeypatch.context() as scoped:
        scoped.setattr(preflight.subprocess, "run", local_remote_payload)
        assert preflight._allocation_ports_available(allocation, [port])[0] is available


def test_port_probe_allows_service_rebind_while_closed_connection_is_in_time_wait(monkeypatch):
    import errno
    import time

    import pytest

    from omni_flow.ci.cleanup import _local_port_available, wait_for_local_ports_released

    # Like aiohttp on POSIX, the service listener permits address reuse.
    # The server actively closes first, placing its port (not the client's)
    # in TIME_WAIT after the orderly FIN handshake.
    with socket.socket() as listener, socket.socket() as client:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        client.settimeout(2)
        client.connect(("127.0.0.1", port))
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(2)
            connection.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
            client.shutdown(socket.SHUT_WR)
            assert connection.recv(1) == b""

    def in_time_wait():
        return any(
            row.split()[1].endswith(f":{port:04X}") and row.split()[3] == "06"
            for row in Path("/proc/net/tcp").read_text().splitlines()[1:]
        )

    deadline = time.monotonic() + 1
    while not in_time_wait() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert in_time_wait(), "test must exercise an actual server-side TIME_WAIT socket"
    with socket.socket() as old_probe:
        with pytest.raises(OSError) as caught:
            old_probe.bind(("127.0.0.1", port))
        assert caught.value.errno == errno.EADDRINUSE
    assert _local_port_available(port)
    _assert_preflight_port_probes(monkeypatch, port, available=True)
    result = wait_for_local_ports_released([port], timeout_s=0.2)
    assert result["passed"] is True
    assert result["status"] == "released"


def test_reusable_port_probe_still_rejects_active_local_and_wildcard_listeners(monkeypatch):
    from omni_flow.ci.cleanup import _local_port_available, wait_for_local_ports_released

    for host in ("127.0.0.1", "0.0.0.0"):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            assert not _local_port_available(port), host
            _assert_preflight_port_probes(monkeypatch, port, available=False)
            result = wait_for_local_ports_released([port], timeout_s=0.02, poll_interval_s=0.01)
            assert result["passed"] is False
            assert result["occupied_ports"] == [port]
        assert _local_port_available(port)
        _assert_preflight_port_probes(monkeypatch, port, available=True)


def test_cleanup_does_not_kill_or_wait_for_same_marker_reused_gpu_pid(monkeypatch):
    import signal
    from omni_flow.ci import cleanup

    identities = iter(["original-start", "replacement-start", "replacement-start"])
    signals = []
    monkeypatch.setattr(cleanup, "_processes", lambda: [(99999999, "owned-worker")])
    monkeypatch.setattr(cleanup, "_belongs_to_run", lambda *_: True)
    monkeypatch.setattr(cleanup, "_process_identity", lambda _: next(identities))
    monkeypatch.setattr(cleanup, "_gpu_process_ids", lambda: {99999999})
    monkeypatch.setattr(cleanup.os, "kill", lambda pid, sig: signals.append(sig))
    monkeypatch.setattr(cleanup.time, "sleep", lambda _: None)

    report = cleanup_runtime(["owned-worker"], run_id="owned")
    assert signals == [signal.SIGTERM]
    assert "escalated" not in report["matched_processes"][0]
