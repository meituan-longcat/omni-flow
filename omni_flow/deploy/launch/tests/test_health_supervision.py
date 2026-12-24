"""Tests for launch health supervision, busy-vs-hung probing, and restart readiness."""
from __future__ import annotations

from types import SimpleNamespace
import importlib
import pytest

launch = importlib.import_module("omni_flow.deploy.launch.launch")
from omni_flow.deploy.launch.shell_role import (
    ShellRoleActor,
    _is_healthy_status_response,
    _is_ready_status_response,
)
from omni_flow.deploy.launch.worker import RayWorkerGroup


def test_extract_ray_actor_state_handles_direct_and_nested_dicts():
    assert RayWorkerGroup.extract_ray_actor_state({"State": "ALIVE"}) == "ALIVE"
    assert RayWorkerGroup.extract_ray_actor_state({"abc": {"State": "DEAD"}}) == "DEAD"
    assert RayWorkerGroup.extract_ray_actor_state({}) is None
    assert RayWorkerGroup.extract_ray_actor_state(None) is None


def test_ray_worker_group_is_worker_alive_honors_false_return(monkeypatch):
    group = RayWorkerGroup.__new__(RayWorkerGroup)
    worker = SimpleNamespace(is_alive=lambda: False)
    assert group._is_worker_alive(worker) is False

    worker_ok = SimpleNamespace(
        is_alive=lambda: True,
        get_status_endpoint=lambda: ("10.0.0.5", 19002),
    )
    assert group._is_worker_alive(worker_ok) is True
    assert worker_ok._omni_status_endpoint == ("10.0.0.5", 19002)


def test_monitor_control_plane_probe_distinguishes_busy_from_unhealthy(monkeypatch):
    actor = SimpleNamespace(
        is_alive=lambda: True,
        _omni_status_endpoint=("127.0.0.1", 19001),
    )
    monitor = launch.GroupRestartMonitor("g", [], [], None, None)

    # Busy and healthy -> alive.
    monkeypatch.setattr(
        monitor,
        "_query_status_endpoint",
        lambda ip, port, timeout=3.0: {"status": "ready", "alive": True, "healthy": True, "busy": True},
    )
    assert monitor._is_actor_alive(actor) is True

    # Stalled or fatal -> not alive.
    monkeypatch.setattr(
        monitor,
        "_query_status_endpoint",
        lambda ip, port, timeout=3.0: {"status": "ready", "alive": False, "healthy": False, "health_state": "stalled"},
    )
    assert monitor._is_actor_alive(actor) is False


def test_shell_role_status_helpers_and_post_ready_unhealthy_detection():
    assert _is_ready_status_response({"status": "ready", "healthy": True, "alive": True}) is True
    assert _is_ready_status_response({"status": "ready", "healthy": False, "alive": False}) is False
    assert _is_healthy_status_response({"status": "ready", "healthy": True, "busy": True}) is True
    assert _is_healthy_status_response({"status": "ready", "healthy": False}) is False
    assert _is_healthy_status_response(None) is None

    actor = ShellRoleActor.__new__(ShellRoleActor)
    actor.role_name = "triton"
    actor._started = True
    actor._exit_code = None
    actor._proc = SimpleNamespace(poll=lambda: None)
    actor._observed_ready = True
    actor._query_role_healthy = lambda: True
    assert actor.is_alive() is True

    actor._query_role_healthy = lambda: False
    assert actor.is_alive() is False

    # Transient probe None after ready does not kill a live process.
    actor._query_role_healthy = lambda: None
    assert actor.is_alive() is True
    assert actor.is_alive() is True
    # 3rd consecutive timeout fails liveness so permanent ZMQ hangs trigger restart.
    assert actor.is_alive() is False

    # Healthy response resets consecutive timeout counter.
    actor._query_role_healthy = lambda: True
    assert actor.is_alive() is True
    actor._query_role_healthy = lambda: None
    assert actor.is_alive() is True


def test_shell_role_caches_address_and_invalidates_on_probe_failure():
    actor = ShellRoleActor.__new__(ShellRoleActor)
    actor.role_name = "triton"
    actor._cached_role_addr = None
    resolves = []
    zmq_reply = [{"status": "ready", "healthy": True, "alive": True}]

    def _resolve():
        resolves.append(1)
        return ("10.0.0.7", 19007)

    actor._resolve_role_address = _resolve
    actor._zmq_status_request = lambda ip, port, timeout=3.0: zmq_reply[0]

    assert actor._query_role_healthy() is True
    assert actor._query_role_healthy() is True
    assert len(resolves) == 1

    # Timeout invalidates cached address so next probe re-resolves.
    zmq_reply[0] = None
    assert actor._query_role_healthy() is None
    assert actor._cached_role_addr is None
    zmq_reply[0] = {"status": "ready", "healthy": True, "alive": True}
    assert actor._query_role_healthy() is True
    assert len(resolves) == 2


def test_process_role_handle_reads_status_endpoint_from_ready_file(tmp_path):
    from omni_flow.deploy.launch.worker import ProcessRoleHandle

    ready_file = tmp_path / "role.ready"
    handle = ProcessRoleHandle(
        name="worker_0",
        node_id="local-node",
        owner_token="tok",
        popen=SimpleNamespace(poll=lambda: None),
        ready_file=ready_file,
    )
    assert handle.is_ready() is False
    ready_file.write_text('{"ready": true, "pid": 123, "status_endpoint": ["127.0.0.1", 19009]}\n', encoding="utf-8")
    assert handle.is_ready() is True
    assert handle._omni_status_endpoint == ("127.0.0.1", 19009)
