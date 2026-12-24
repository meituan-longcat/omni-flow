"""Unit tests for shared compute-role health tracking and role-family health hooks."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
import pytest

from omni_flow.control_flow.sdk.health import (
    ComputeHealthTracker,
    is_fatal_device_error,
    stall_timeout_from_config,
)


def test_compute_health_tracker_separates_idle_busy_stalled_and_fatal():
    now = [100.0]
    tracker = ComputeHealthTracker(stall_timeout_seconds=30.0, clock=lambda: now[0])

    idle = tracker.evaluate()
    assert idle.healthy is True
    assert idle.state == "idle"
    assert idle.busy is False

    # Idle for a long time must remain healthy.
    now[0] = 500.0
    still_idle = tracker.evaluate()
    assert still_idle.healthy is True
    assert still_idle.state == "idle"

    # Active work making progress stays healthy (busy).
    tracker.begin_work()
    now[0] = 520.0
    busy = tracker.evaluate()
    assert busy.healthy is True
    assert busy.state == "busy"
    assert busy.busy is True
    assert busy.stall_seconds == pytest.approx(20.0)

    tracker.record_progress()
    now[0] = 545.0
    busy_after_progress = tracker.evaluate()
    assert busy_after_progress.healthy is True
    assert busy_after_progress.state == "busy"
    assert busy_after_progress.progress_seq == 1
    assert busy_after_progress.stall_seconds == pytest.approx(25.0)

    # No progress beyond stall timeout -> stalled (unhealthy).
    now[0] = 560.0
    stalled = tracker.evaluate()
    assert stalled.healthy is False
    assert stalled.state == "stalled"
    assert "no progress" in stalled.detail

    # Progress resumes -> healthy again.
    tracker.record_progress()
    recovered = tracker.evaluate()
    assert recovered.healthy is True
    assert recovered.state == "busy"

    # Fatal error latches even when work ends.
    tracker.end_work()
    tracker.mark_fatal("CUDA illegal memory access")
    fatal = tracker.evaluate()
    assert fatal.healthy is False
    assert fatal.state == "fatal"
    assert "illegal memory access" in fatal.detail


def test_compute_health_tracker_track_work_marks_fatal_on_device_error():
    tracker = ComputeHealthTracker(stall_timeout_seconds=10.0)

    with pytest.raises(ValueError):
        with tracker.track_work():
            raise ValueError("bad request input")
    assert tracker.evaluate().healthy is True
    assert tracker.evaluate().state == "idle"

    with pytest.raises(RuntimeError):
        with tracker.track_work():
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
    report = tracker.evaluate()
    assert report.healthy is False
    assert report.state == "fatal"
    assert is_fatal_device_error(RuntimeError("NCCL unhandled system error"))


def test_stall_timeout_from_config_validation():
    assert stall_timeout_from_config(None) is None
    assert stall_timeout_from_config({"health_stall_timeout_seconds": 45}) == 45.0
    assert stall_timeout_from_config({"backend_params": {"health_stall_timeout_seconds": 12.5}}) == 12.5
    with pytest.raises(ValueError):
        stall_timeout_from_config({"health_stall_timeout_seconds": 0})
    with pytest.raises(ValueError):
        stall_timeout_from_config({"health_stall_timeout_seconds": True})


def test_sglang_engine_adapter_health_detail_and_progress():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter

    live_proc = SimpleNamespace(pid=101, is_alive=lambda: True, exitcode=None)
    crashed_proc = SimpleNamespace(pid=102, is_alive=lambda: False, exitcode=-11)
    clean_proc = SimpleNamespace(pid=103, is_alive=lambda: False, exitcode=0)

    tm = SimpleNamespace(
        _subprocess_watchdog=SimpleNamespace(_processes=[live_proc, clean_proc]),
        gracefully_exit=False,
        last_receive_tstamp=1234.5,
    )
    adapter = SglangEngineAdapter(SimpleNamespace(tokenizer_manager=tm))
    assert adapter.is_healthy() is True
    assert adapter.last_progress_timestamp() == 1234.5

    tm._subprocess_watchdog._processes.append(crashed_proc)
    ok, detail = adapter.health_detail()
    assert ok is False
    assert "102" in detail and "-11" in detail


def test_diffusion_role_check_backend_health_surfaces_failed_status():
    pytest.importorskip("omni_flow_data_flow_v2_native")
    from omni_flow.compute_flow.diffusion.backbone.protocol import BackendHealth, BackendStatus
    from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase

    role = DiffusionV2RoleBase.__new__(DiffusionV2RoleBase)
    role.config = {"health_stall_timeout_seconds": 30.0}
    role._admission = SimpleNamespace(active_request_count=0)
    backend = SimpleNamespace(status=lambda: BackendStatus(BackendHealth.READY, ""))
    role.diffusion_orchestrator = SimpleNamespace(backend=backend, adapter=None)

    healthy = role._check_backend_health()
    assert healthy["healthy"] is True
    assert healthy["state"] == "idle"

    backend.status = lambda: BackendStatus(BackendHealth.FAILED, "SGLang subprocess failed")
    unhealthy = role._check_backend_health()
    assert unhealthy["healthy"] is False
    assert unhealthy["state"] == "fatal"
    assert "subprocess failed" in unhealthy["detail"]


def test_entry_http_server_health_and_ready_endpoints():
    from omni_flow.compute_flow.entry.http_adapter import HttpServer

    server = HttpServer("127.0.0.1", 0, loop=None, role_name="entry")
    state = {
        "status": "ready",
        "alive": True,
        "healthy": True,
        "ready": True,
        "health_state": "busy",
        "busy": True,
        "progress_seq": 7,
        "stall_seconds": 1.2,
        "health_detail": "",
    }
    server.set_health_provider(lambda: dict(state))

    health_resp = asyncio.run(server._health(None))
    ready_resp = asyncio.run(server._ready(None))
    assert health_resp.status == 200
    assert ready_resp.status == 200

    # Draining: alive & healthy, but not ready.
    state.update({"status": "draining", "ready": False})
    assert asyncio.run(server._health(None)).status == 200
    assert asyncio.run(server._ready(None)).status == 503

    # Stalled / fatal: both /health and /ready return 503.
    state.update({"alive": False, "healthy": False, "health_state": "stalled", "health_detail": "hung"})
    assert asyncio.run(server._health(None)).status == 503
    assert asyncio.run(server._ready(None)).status == 503


def test_role_impl_health_snapshot_and_status_route_single_eval():
    pytest.importorskip("omni_flow.control_flow._native")
    from omni_flow.control_flow.sdk.role import RoleImpl

    role = RoleImpl.__new__(RoleImpl)
    role.name = "test_role"
    role.instance_id = "127.0.0.1:9001"
    role.boot_id = "boot-1"
    role.ip = "127.0.0.1"
    role.port = 9001
    role.config = {"health_stall_timeout_seconds": 30.0}
    role.max_running_requests = 8
    role._started = True
    role._start_error = None
    role.http_server = SimpleNamespace(_running=True, _routes={"/_role_status_": object()})
    role._shutdown = SimpleNamespace(status="running")
    role._admission = SimpleNamespace(
        active_request_count=2,
        role_status=lambda _shutdown_status: "ready",
    )

    calls = []
    tracker = role._get_health_tracker()
    tracker.begin_work(2)
    orig_check = role._check_backend_health

    def counted_check():
        calls.append(1)
        return orig_check()

    role._check_backend_health = counted_check
    status = asyncio.run(role._handle_status())
    assert len(calls) == 1
    assert status["status"] == "ready"
    assert status["alive"] is True
    assert status["healthy"] is True
    assert status["ready"] is True
    assert status["busy"] is True
    assert role.get_status_endpoint() == ("127.0.0.1", 9001)

    tracker.mark_fatal("CUDA device-side assert")
    unhealthy = asyncio.run(role._handle_status())
    assert unhealthy["alive"] is False
    assert unhealthy["healthy"] is False
    assert unhealthy["ready"] is False
    assert unhealthy["health_state"] == "fatal"
    assert role.is_alive() is False


def test_compute_health_tracker_idle_to_external_active_no_false_stall():
    now = [100.0]
    tracker = ComputeHealthTracker(stall_timeout_seconds=30.0, clock=lambda: now[0])
    # Idle for 600s before any request arrives.
    now[0] = 700.0
    assert tracker.evaluate(external_active=0).state == "idle"

    # First externally tracked request arrives at t=700 -> must NOT falsely stall!
    first = tracker.evaluate(external_active=1)
    assert first.healthy is True
    assert first.state == "busy"
    assert first.stall_seconds == pytest.approx(0.0)

    # Still active with no progress past timeout -> stalled.
    now[0] = 735.0
    stalled = tracker.evaluate(external_active=1)
    assert stalled.healthy is False
    assert stalled.state == "stalled"

    # Returns idle, then later new request resets stall clock again.
    now[0] = 900.0
    assert tracker.evaluate(external_active=0).state == "idle"
    now[0] = 1500.0
    second = tracker.evaluate(external_active=1)
    assert second.healthy is True
    assert second.stall_seconds == pytest.approx(0.0)


def test_compute_role_default_stall_timeouts():
    from omni_flow.control_flow.sdk.role import RoleImpl
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
    from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
    from omni_flow.compute_flow.decoder.vae_decoder.base import ImageDecoderRole
    from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
    from omni_flow.compute_flow.decoder.audio_decoder.offline_role import OfflineAudioDecoderRole
    from omni_flow.compute_flow.decoder.action_decoder.role import ActionDecoderRole

    assert RoleImpl._DEFAULT_HEALTH_STALL_TIMEOUT_S is None
    assert LlmBackend._DEFAULT_HEALTH_STALL_TIMEOUT_S == 180.0
    assert BatchedEncoderRoleBase._DEFAULT_HEALTH_STALL_TIMEOUT_S == 120.0
    assert DiffusionV2RoleBase._DEFAULT_HEALTH_STALL_TIMEOUT_S == 300.0
    assert ImageDecoderRole._DEFAULT_HEALTH_STALL_TIMEOUT_S == 180.0
    assert TtsAudioDecoderRole._DEFAULT_HEALTH_STALL_TIMEOUT_S == 180.0
    assert OfflineAudioDecoderRole._DEFAULT_HEALTH_STALL_TIMEOUT_S == 180.0
    assert ActionDecoderRole._DEFAULT_HEALTH_STALL_TIMEOUT_S == 180.0

    role = LlmBackend.__new__(LlmBackend)
    role.config = {}
    assert role._get_health_tracker().stall_timeout_seconds == 180.0

    role_override = LlmBackend.__new__(LlmBackend)
    role_override.config = {"health_stall_timeout_seconds": 42.0}
    assert role_override._get_health_tracker().stall_timeout_seconds == 42.0


def test_role_impl_health_sync_and_local_mm_liveness():
    pytest.importorskip("omni_flow.control_flow._native")
    from omni_flow.control_flow.sdk.role import RoleImpl

    class _FakeReg:
        def __init__(self):
            self.status = "healthy"
            self.touches = 0

        def touch_liveness(self):
            self.touches += 1

        def compare_and_set_status(self, expected, new_status):
            if self.status == expected:
                self.status = new_status
                return True
            return False

    mm_reply = [{"healthy": True, "ready": True, "state": "idle"}]

    class _FakeMM:
        async def request_async(self, method):
            assert method == "liveness"
            return mm_reply[0]

    role = RoleImpl.__new__(RoleImpl)
    role.name = "sync_role"
    role.config = {}
    role._started = True
    role._start_error = None
    role._local_mm_health = (True, "", "")
    role._health_downgraded_status = False
    role.http_server = SimpleNamespace(_running=True, _routes={})
    role._shutdown = SimpleNamespace(status="running")
    role._admission = SimpleNamespace(
        active_request_count=0,
        role_status=lambda _s: "ready",
    )
    role.memory_manager = _FakeMM()
    role.server_register = _FakeReg()

    # Healthy -> touches liveness and keeps status healthy.
    asyncio.run(role._refresh_local_mm_health_async())
    role._sync_health_to_registry()
    assert role.server_register.status == "healthy"
    assert role.server_register.touches == 1

    # Local MM stalls -> health_snapshot unhealthy + registry CAS downgraded to unhealthy.
    mm_reply[0] = {"healthy": False, "ready": False, "state": "stalled", "detail": "rdma hung"}
    asyncio.run(role._refresh_local_mm_health_async())
    snap = role.health_snapshot()
    assert snap["healthy"] is False
    assert snap["alive"] is False
    assert snap["health_state"] == "mm_stalled"
    assert "rdma hung" in snap["health_detail"]
    role._sync_health_to_registry()
    assert role.server_register.status == "unhealthy"
    assert role._health_downgraded_status is True

    # If drained externally, recovery must NOT clobber draining status!
    role.server_register.status = "draining"
    mm_reply[0] = {"healthy": True, "ready": True, "state": "idle"}
    asyncio.run(role._refresh_local_mm_health_async())
    role._sync_health_to_registry()
    assert role.server_register.status == "draining"

    # Normal recovery from unhealthy -> restores healthy via CAS.
    role.server_register.status = "unhealthy"
    role._health_downgraded_status = True
    role._sync_health_to_registry()
    assert role.server_register.status == "healthy"
    assert role._health_downgraded_status is False


def test_entry_http_server_livez_endpoint():
    from omni_flow.compute_flow.entry.http_adapter import HttpServer

    server = HttpServer("127.0.0.1", 0, loop=None, role_name="entry")
    state = {
        "status": "draining",
        "alive": True,
        "healthy": True,
        "ready": False,
        "health_state": "idle",
        "health_detail": "",
    }
    server.set_liveness_provider(lambda: dict(state))
    resp = asyncio.run(server._livez(None))
    assert resp.status == 200

    state.update({"alive": False, "healthy": False, "health_state": "fatal", "health_detail": "dead"})
    resp = asyncio.run(server._livez(None))
    assert resp.status == 503


def test_llm_backend_native_progress_prevents_false_stall_under_continuous_load():
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    from omni_flow.control_flow.sdk.health import ComputeHealthTracker

    now = [100.0]
    role = LlmBackend.__new__(LlmBackend)
    role.config = {"health_stall_timeout_seconds": 180.0}
    role._health_tracker = ComputeHealthTracker(stall_timeout_seconds=180.0, clock=lambda: now[0])
    role._engine_adapter = SimpleNamespace(
        health_detail=lambda: (True, ""),
        last_progress_timestamp=lambda: None,
    )
    role._admission = SimpleNamespace(active_request_count=3, completed_request_count=0)
    role.transport = SimpleNamespace(_native=SimpleNamespace(data_frames_sent=0))

    snap0 = role._check_backend_health()
    assert snap0["healthy"] is True
    assert snap0["state"] == "busy"

    # Simulate 300s of continuous native traffic (active_request_count never hits 0,
    # tokenizer_manager.last_receive_tstamp stays None), advancing completed/sent counters.
    for step in range(1, 6):
        now[0] += 60.0
        role._admission.completed_request_count += 10
        role.transport._native.data_frames_sent += 50
        snap = role._check_backend_health()
        assert snap["healthy"] is True, f"false stall at step {step}: {snap}"
        assert snap["state"] == "busy"

    # When both native counters stop advancing for > 180s while requests remain active -> stalled.
    now[0] += 181.0
    stalled = role._check_backend_health()
    assert stalled["healthy"] is False
    assert stalled["state"] == "stalled"


def test_diffusion_role_step_progress_prevents_false_stall_during_long_generation():
    from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
    from omni_flow.control_flow.sdk.health import ComputeHealthTracker

    now = [200.0]
    role = DiffusionV2RoleBase.__new__(DiffusionV2RoleBase)
    role.config = {"health_stall_timeout_seconds": 300.0}
    role._health_tracker = ComputeHealthTracker(stall_timeout_seconds=300.0, clock=lambda: now[0])
    role.diffusion_orchestrator = SimpleNamespace(
        completed_batch_count=0,
        backend=None,
        adapter=None,
    )
    role._admission = SimpleNamespace(active_request_count=4, completed_request_count=0)
    role.transport = SimpleNamespace(_native=SimpleNamespace(data_frames_sent=0))

    snap0 = role._check_backend_health()
    assert snap0["healthy"] is True
    assert snap0["state"] == "busy"

    for step in range(1, 25):
        now[0] += 20.0
        role.diffusion_orchestrator.completed_batch_count = step
        snap = role._check_backend_health()
        assert snap["healthy"] is True, f"false stall at denoise step {step}: {snap}"
        assert snap["state"] == "busy"

    now[0] += 301.0
    stalled = role._check_backend_health()
    assert stalled["healthy"] is False
    assert stalled["state"] == "stalled"
