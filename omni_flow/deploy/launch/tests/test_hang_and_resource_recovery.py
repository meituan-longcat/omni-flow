"""Targeted failure-mode, hang-prevention, and abnormal resource recovery tests
for deploy/launch and kv_pool_barrier."""
from __future__ import annotations

import os
import threading
import time
import types
from unittest.mock import patch

import pytest

from omni_flow.compute_flow.utils import kv_pool_barrier
from omni_flow.deploy.launch import launch as launch_mod
from omni_flow.deploy.launch import process_fence, worker as worker_mod
from omni_flow.deploy.launch.log_relay import _PipeChannel
from omni_flow.deploy.launch.resource_conversion import (
    OperationAbortedError,
    ResourceConversionExecutor,
)


class _FakeRedis:
    def __init__(self, fail_reads: bool = False) -> None:
        self._kv: dict[str, object] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self.fail_reads = fail_reads

    def incrby(self, key: str, amount: int) -> int:
        val = int(self._kv.get(key, 0)) + int(amount)
        self._kv[key] = str(val)
        return val

    def expire(self, key: str, ttl: int) -> bool:
        return True

    def set(self, key: str, value: str) -> bool:
        self._kv[key] = value
        return True

    def get(self, key: str):
        if self.fail_reads and not key.endswith(":abort"):
            raise ConnectionError("redis unreachable")
        return self._kv.get(key)

    def hsetnx(self, key: str, field: str, value: str) -> int:
        bucket = self._hashes.setdefault(key, {})
        if field in bucket:
            return 0
        bucket[field] = value
        return 1

    def hget(self, key: str, field: str):
        return self._hashes.get(key, {}).get(field)

    def hgetall(self, key: str):
        if self.fail_reads:
            raise ConnectionError("redis unreachable")
        return dict(self._hashes.get(key, {}))


def test_shutdown_launch_result_releases_master_ports_and_retains_unreleased_gang_allocations():
    class _OkMonitor:
        _role_actors = []
        _attempt_actors = []
        _mm_actors = []
        _attempt_mm_actors = []

        def stop(self, timeout=None):
            return True

    released_allocs: list[str] = []

    class _FakeScheduler:
        def try_acquire_or_renew_leader(self, leader_id, ttl_ms):
            return {"leader_id": leader_id, "epoch": 7}

        def release_gang_allocation(self, leader_id, epoch, alloc_id):
            if alloc_id == "alloc-fail":
                raise RuntimeError("transient redis write failure")
            released_allocs.append(alloc_id)

    mm_actor = types.SimpleNamespace(name="mm-0")
    role_actor = types.SimpleNamespace(name="role-0")
    fake_wg = types.SimpleNamespace(_master_port="39876")
    with worker_mod._MASTER_PORT_CLAIM_LOCK:
        worker_mod._MASTER_PORT_CLAIMS.add(39876)

    terminated_batches: list[list[object]] = []

    def _fake_terminate(actors, timeout=60.0):
        terminated_batches.append(list(actors))

    result = {
        "monitors": [_OkMonitor()],
        "roles": {"llm": {"actors": [role_actor], "worker_groups": [fake_wg]}},
        "mm_actors": [mm_actor],
        "cluster_scheduler": _FakeScheduler(),
        "cluster_leader_id": "leader-0",
        "cluster_leader_epoch": 7,
        "gang_allocations": ["alloc-ok", "alloc-fail"],
        "placement_groups": ["pg-1"],
    }

    with patch.object(launch_mod, "terminate_actors", side_effect=_fake_terminate):
        with pytest.raises(RuntimeError, match="transient redis write failure"):
            launch_mod.shutdown_launch_result(result)

    assert [role_actor] in terminated_batches
    assert [mm_actor] in terminated_batches
    assert released_allocs == ["alloc-ok"]
    assert result["gang_allocations"] == ["alloc-fail"]
    assert result["placement_groups"] == ["pg-1"]
    with worker_mod._MASTER_PORT_CLAIM_LOCK:
        assert 39876 not in worker_mod._MASTER_PORT_CLAIMS


def test_terminate_actors_runs_stop_concurrently_and_drains_all_fences():
    stopped = []
    lock = threading.Lock()

    class _SlowActor:
        def __init__(self, name: str):
            self.name = name

        def stop(self, timeout=None):
            time.sleep(0.25)
            with lock:
                stopped.append(self.name)

    drained_fences = []

    class _Fence:
        def __init__(self, name: str, fail: bool = False):
            self.name = name
            self.fail = fail

        def drain(self, timeout: float):
            drained_fences.append(self.name)
            if self.fail:
                raise TimeoutError(f"{self.name} timed out")

    actors = [_SlowActor(f"a{i}") for i in range(4)]
    f1 = _Fence("f1", fail=True)
    f2 = _Fence("f2", fail=False)
    actors[0]._omni_deploy_owner = (os.environ.get("OMNI_FLOW_NODE_ID") or __import__("socket").gethostname(), "tok-1")
    actors[0]._omni_deploy_fences = ((f1, ("tok-1",)), (f2, ("tok-2",)))

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="f1 timed out"):
        process_fence.terminate_actors(actors, timeout=5.0)
    elapsed = time.monotonic() - started

    assert len(stopped) == 4
    assert elapsed < 0.85, f"expected concurrent stop (<0.85s), took {elapsed:.2f}s"
    assert drained_fences == ["f1", "f2"]
    # Failed fence f1 stays retained for retry; drained fence f2 is cleared.
    assert actors[0]._omni_deploy_fences == ((f1, ("tok-1",)),)


def test_kv_pool_barrier_wait_and_capacity_abort_and_redis_circuit_breaker(monkeypatch):
    redis = _FakeRedis()
    monkeypatch.setenv(kv_pool_barrier.ENV_KV_BARRIERS, "omni_flow:kv_barrier:g0:0:0:ep1:2")
    monkeypatch.setenv(kv_pool_barrier.ENV_KV_CAPACITY_GROUPS, "omni_flow:kv_capacity:g0:0:0:ep1:2")

    def _trigger_abort():
        time.sleep(0.08)
        kv_pool_barrier.abort("rank 1 OOM", redis_client=redis, device_id=0)

    t = threading.Thread(target=_trigger_abort, daemon=True)
    t.start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="rank 1 OOM"):
        kv_pool_barrier.wait(timeout=30.0, poll_interval=0.02, redis_client=redis, device_id=0)
    assert time.monotonic() - started < 1.0
    t.join(timeout=1.0)

    with pytest.raises(RuntimeError, match="rank 1 OOM"):
        kv_pool_barrier.negotiate_device_capacity(
            member_id="m0",
            pool_id="p0",
            free_bytes=1024 * 1024,
            bytes_per_token=64,
            mem_fraction_static=0.8,
            reserve_bytes=0,
            timeout=30.0,
            poll_interval=0.02,
            redis_client=redis,
            device_id=0,
        )

    broken_redis = _FakeRedis(fail_reads=True)
    with pytest.raises(RuntimeError, match="consecutive Redis errors"):
        kv_pool_barrier.wait(timeout=30.0, poll_interval=0.005, redis_client=broken_redis, device_id=0)


def test_group_restart_monitor_mm_quarantine_probe_times_out_promptly(monkeypatch):
    import sys

    closed = []
    started_ev = threading.Event()

    class _HangingClient:
        def __init__(self, sock):
            self.sock = sock

        def call_json(self, _payload):
            started_ev.set()
            time.sleep(2.0)
            return "{}"

        def close(self):
            closed.append(self.sock)

    monkeypatch.setitem(
        sys.modules,
        "omni_flow_data_flow_v2_native",
        types.SimpleNamespace(Client=_HangingClient),
    )
    mm = types.SimpleNamespace(get_client_config=lambda: {"socket": "/tmp/fake-mm.sock"})
    mon = launch_mod.GroupRestartMonitor(
        group_name="g",
        mm_actors=[mm],
        role_actors=[],
        restart_group_fn=lambda *_args: None,
        restart_roles_fn=None,
        probe_timeout=0.15,
    )
    started = time.monotonic()
    assert mon._mm_has_quarantined_state() is False
    assert time.monotonic() - started < 1.0
    assert started_ev.is_set()
    assert closed == ["/tmp/fake-mm.sock"]


def test_log_relay_channel_exits_promptly_even_with_active_writer(tmp_path):
    log_file = tmp_path / "relay.log"
    saved_fd = os.open(str(log_file), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
    # Use a non-stdio dummy fd duplicated from /dev/null so we don't mutate pytest's stdout.
    dummy_fd = os.open(os.devnull, os.O_WRONLY)
    stop_writer = threading.Event()
    try:
        ch = _PipeChannel(
            target_fds=[dummy_fd],
            saved_fd=saved_fd,
            pipe_bytes=64 * 1024,
            batch_bytes=4096,
            flush_interval_s=0.02,
        )
        # Simulate an orphan child holding an open write end and writing continuously.
        orphan_write_fd = os.dup(dummy_fd)

        def _spam():
            while not stop_writer.is_set():
                try:
                    os.write(orphan_write_fd, b"log-line\n")
                except OSError:
                    break
                time.sleep(0.005)

        writer = threading.Thread(target=_spam, daemon=True)
        writer.start()
        time.sleep(0.03)
        started = time.monotonic()
        ch._stop.set()
        ch.close(timeout=1.0)
        elapsed = time.monotonic() - started
        assert not ch._thread.is_alive()
        assert elapsed < 1.0
    finally:
        stop_writer.set()
        try:
            os.close(orphan_write_fd)
        except Exception:
            pass
        try:
            os.close(dummy_fd)
        except Exception:
            pass


def test_resource_conversion_executor_stop_interrupts_wait_drain_ack():
    class _FakeJournal:
        def drain_acknowledged(self, command):
            return False

    executor = ResourceConversionExecutor(
        journal=_FakeJournal(),
        backend=object(),
        handles={},
        poll_interval_s=0.05,
        drain_ack_timeout_s=30.0,
    )

    def _stop_soon():
        time.sleep(0.08)
        executor._stop.set()

    t = threading.Thread(target=_stop_soon, daemon=True)
    t.start()
    started = time.monotonic()
    with pytest.raises(OperationAbortedError, match="executor shutdown"):
        executor._wait_drain_ack({"operation_id": "op-1", "target": {"instance_id": "inst-1"}})
    assert time.monotonic() - started < 1.0
    t.join(timeout=1.0)


def test_dispatch_remote_start_command_fails_fast_on_dead_node_and_compensates_on_timeout():
    class _DeadNodeScheduler:
        def __init__(self):
            self.dispatched = []

        def try_acquire_or_renew_leader(self, leader_id, ttl_ms):
            return {"leader_id": leader_id, "epoch": 1}

        def dispatch_command(self, leader_id, epoch, node_id, cmd):
            self.dispatched.append(cmd)

        def get_receipt(self, cmd_id):
            return None

        def live_nodes(self):
            return []

    sched = _DeadNodeScheduler()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="went offline"):
        worker_mod._dispatch_remote_start_command(
            scheduler=sched,
            leader_id="l0",
            epoch=1,
            node_id="dead-node",
            process_id="p0",
            allocation_id="a0",
            role="llm",
            layer=0,
            executable="python",
            args=[],
            env={"OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok-x"},
            accelerator_ids=[0],
            timeout=10.0,
        )
    assert time.monotonic() - started < 1.0

    class _LiveHangingScheduler(_DeadNodeScheduler):
        def live_nodes(self):
            return [{"node_id": "live-node"}]

    sched2 = _LiveHangingScheduler()
    orig_monotonic = worker_mod.time.monotonic
    calls = {"n": 0}

    def _fast_monotonic():
        calls["n"] += 1
        return 100.0 if calls["n"] <= 2 else 200.0

    with patch.object(worker_mod.time, "monotonic", side_effect=_fast_monotonic):
        with pytest.raises(TimeoutError, match="Timed out waiting"):
            worker_mod._dispatch_remote_start_command(
                scheduler=sched2,
                leader_id="l0",
                epoch=1,
                node_id="live-node",
                process_id="p1",
                allocation_id="a1",
                role="llm",
                layer=0,
                executable="python",
                args=[],
                env={"OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok-y"},
                accelerator_ids=[0],
                timeout=5.0,
            )
    assert [c["kind"] for c in sched2.dispatched] == ["start_process", "stop_process"]
    assert sched2.dispatched[1]["process_id"] == "p1"


def test_wait_worker_groups_ready_cancels_siblings_and_invokes_on_failure():
    class _HangingWG:
        def __init__(self):
            self.cancelled = False

        def block_until_all_workers_alive(self, timeout=300, stop_event=None):
            assert stop_event is not None
            if stop_event.wait(timeout):
                self.cancelled = True
                return
            raise TimeoutError("should have been interrupted")

    class _CrashingWG:
        def block_until_all_workers_alive(self, timeout=300, stop_event=None):
            time.sleep(0.05)
            raise RuntimeError("rank 1 OOM during init")

    hanging = _HangingWG()
    crashing = _CrashingWG()
    failures: list[BaseException] = []

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="rank 1 OOM"):
        launch_mod._wait_worker_groups_ready(
            [hanging, crashing], timeout=30, on_failure=failures.append
        )
    assert time.monotonic() - started < 1.0
    assert hanging.cancelled is True
    assert len(failures) == 1
