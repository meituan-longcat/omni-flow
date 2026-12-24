"""Tests for cluster fault reclamation, remote liveness, and declarative ratio allocation."""

from __future__ import annotations

import importlib
import shutil
import socket
import subprocess
import tempfile
import textwrap
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from omni_flow.control_flow import native as cf_native
from omni_flow.deploy.launch.cluster_reconciler import (
    ClusterReconciler,
    build_allocation_policy_from_config,
)
from omni_flow.deploy.launch.config import parse_resource_config
from omni_flow.deploy.launch.node_agent import NodeAgent
from omni_flow.deploy.launch.worker import RemoteProcessRoleHandle

launch = importlib.import_module("omni_flow.deploy.launch.launch")


class _FakePopen:
    def __init__(self, pid: int, exit_code: int | None = None):
        self.pid = pid
        self._code = exit_code
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._code

    def terminate(self):
        self.terminated = True
        if self._code is None:
            self._code = -15

    def kill(self):
        self.killed = True
        if self._code is None:
            self._code = -9

    def wait(self, timeout=None):
        return self._code if self._code is not None else 0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _node_desc(node_id: str, ip: str, gpus: int = 8) -> Dict[str, Any]:
    return {
        "node_id": node_id,
        "host_ip": ip,
        "cpu_microcores": 64_000_000,
        "accelerator_kind": "GPU",
        "accelerator_ids": list(range(gpus)),
        "labels": {},
        "heartbeat_ts": int(time.time()),
    }


def test_config_supports_zero_min_with_ratio_and_validates_bounds(tmp_path):
    valid_yaml = tmp_path / "ratio.yaml"
    valid_yaml.write_text(
        textwrap.dedent(
            """
            resources:
              cluster_allocation:
                mode: ratio_auto
                node_evict_grace_seconds: 25
                reconcile_cooldown_seconds: 3
              resource_groups:
                - name: prefill_group
                  min_group_count: 1
                  target_ratio: 2
                  priority: 20
                  roles:
                    - name: llm_prefill
                      resource: { accelerator: 1 }
                - name: decode_group
                  min_group_count: 1
                  target_ratio: 2
                  priority: 30
                  roles:
                    - name: llm
                      resource: { accelerator: 1 }
                - name: long_prefill_group
                  min_group_count: 0
                  max_group_count: 2
                  target_ratio: 1
                  priority: 10
                  roles:
                    - name: llm_prefill_long
                      resource: { accelerator: 1 }
            """
        ),
        encoding="utf-8",
    )
    parsed = parse_resource_config(str(valid_yaml))
    assert parsed["resources"]["cluster_allocation"]["mode"] == "ratio_auto"
    assert parsed["resources"]["cluster_allocation"]["node_evict_grace_seconds"] == 25
    groups = parsed["resources"]["resource_groups"]
    policy = build_allocation_policy_from_config(
        parsed, groups, ray_strategy_fn=launch._ray_strategy
    )
    assert policy["mode"] == "ratio_auto"
    by_name = {g["group_name"]: g for g in policy["groups"]}
    assert by_name["long_prefill_group"]["min_group_count"] == 0
    assert by_name["long_prefill_group"]["max_group_count"] == 2
    assert by_name["long_prefill_group"]["target_ratio"] == 1.0

    bad_bounds = tmp_path / "bad_bounds.yaml"
    bad_bounds.write_text(
        textwrap.dedent(
            """
            resources:
              resource_groups:
                - name: g
                  min_group_count: 2
                  max_group_count: 1
                  roles:
                    - name: llm
                      resource: { accelerator: 1 }
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_group_count"):
        parse_resource_config(str(bad_bounds))


def test_node_agent_blocks_local_restart_for_multinode_mm_and_monitored_roles():
    reported: List[tuple[str, List[Dict[str, Any]]]] = []
    stop_order: List[str] = []

    class _StubScheduler:
        def __init__(self):
            self.allocs: Dict[str, Any] = {"pg_ep16_0": {"allocation_id": "pg_ep16_0"}}

        def list_allocations(self):
            return dict(self.allocs)

        def report_node_processes(self, node_id, records, ttl_seconds):
            reported.append((node_id, list(records)))

    sched = _StubScheduler()
    spawned: Dict[str, _FakePopen] = {}
    next_pid = [1000]

    def spawn_fn(cmd, env):
        next_pid[0] += 1
        p = _FakePopen(next_pid[0])
        spawned[env.get("PROC_TAG", str(next_pid[0]))] = p
        return p

    def drain_fn(token, timeout):
        stop_order.append(token)

    agent = NodeAgent(
        sched,
        node_id="n0",
        host_ip="10.0.0.1",
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        auto_restart_crashed=True,
        spawn_fn=spawn_fn,
        drain_fn=drain_fn,
    )

    for pid_name, role, env_extra in [
        ("mm_0", "memory_manager", {"PROC_TAG": "mm", "OMNI_FLOW_PROCESS_KIND": "mm", "OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok_mm"}),
        ("rank_0", "llm", {"PROC_TAG": "multinode", "OMNI_FLOW_NODE_WORLD_SIZE": "2", "OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok_rank"}),
        ("mon_0", "entry", {"PROC_TAG": "monitored", "OMNI_FLOW_SUPERVISED_BY_MONITOR": "1", "OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok_mon"}),
    ]:
        rec = agent.handle_command({
            "kind": "start_process",
            "command_id": f"cmd-{pid_name}",
            "epoch": 1,
            "process_id": pid_name,
            "allocation_id": "pg_ep16_0",
            "role": role,
            "layer": 0,
            "executable": "python3",
            "args": ["-c", "pass"],
            "env": env_extra,
            "accelerator_ids": [],
        })
        assert rec["ok"] is True

    spawned["mm"]._code = 137
    spawned["multinode"]._code = 1
    spawned["monitored"]._code = 1
    restarted = agent.supervise_local_processes()
    assert restarted == []
    assert reported, "expected NodeAgent to publish crashed process statuses"
    latest = {r["process_id"]: r for r in reported[-1][1]}
    assert latest["rank_0"]["alive"] is False and latest["rank_0"]["exit_code"] == 1
    assert latest["mm_0"]["alive"] is False and latest["mm_0"]["exit_code"] == 137

    # stop_allocation must drain roles BEFORE MM.
    stop_order.clear()
    rec = agent.handle_command({
        "kind": "stop_allocation",
        "command_id": "cmd-stop-alloc",
        "epoch": 2,
        "allocation_id": "pg_ep16_0",
        "timeout_seconds": 10,
    })
    assert rec["ok"] is True
    assert stop_order[-1] == "tok_mm"
    assert set(stop_order[:-1]) == {"tok_rank", "tok_mon"}

    # Re-start a process, then simulate Leader eviction while partitioned: orphan self-fence cleans it up.
    agent.handle_command({
        "kind": "start_process",
        "command_id": "cmd-orphan",
        "epoch": 3,
        "process_id": "orphan_role",
        "allocation_id": "pg_evicted_0",
        "role": "llm",
        "layer": 0,
        "executable": "python3",
        "args": [],
        "env": {"PROC_TAG": "orphan", "OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok_orphan"},
        "accelerator_ids": [],
    })
    evicted = agent.reconcile_orphaned_allocations()
    assert evicted == ["pg_evicted_0"]
    assert spawned["orphan"].terminated is True


def test_remote_handles_detect_process_crash_and_skip_dead_node_stop(monkeypatch):
    live_state = {"nodes": [{"node_id": "n0"}], "procs": {"n0": []}}
    dispatched = []

    class _Sched:
        def live_nodes(self):
            return list(live_state["nodes"])

        def get_node_processes(self, node_id):
            return list(live_state["procs"].get(node_id, []))

        def current_leader(self):
            return {"leader_id": "lead", "epoch": 1}

        def dispatch_command(self, leader, epoch, node_id, cmd):
            dispatched.append((node_id, cmd))

        def get_receipt(self, cmd_id):
            return None

    sched = _Sched()
    role_h = RemoteProcessRoleHandle(
        name="role_llm_n0",
        node_id="n0",
        owner_token="tok",
        process_id="role_llm_n0",
        scheduler=sched,
        leader_id="lead",
        epoch=1,
    )
    mm_h = launch.RemoteMemoryManagerHandle(
        actor_name="mm_n0",
        mm_name="mm_n0",
        node_id="n0",
        owner_token="tok_mm",
        scheduler=sched,
        leader_id="lead",
        epoch=1,
        redis_host="127.0.0.1",
        redis_port=6379,
        redis_db=0,
        redis_password=None,
    )
    assert role_h.is_alive() is True
    assert mm_h.ping() is True

    # Host still alive, but remote process crashed -> both handles report dead immediately.
    live_state["procs"]["n0"] = [
        {"process_id": "role_llm_n0", "alive": False, "healthy": False},
        {"process_id": "mm_n0", "alive": True, "healthy": False},
    ]
    assert role_h.is_alive() is False
    assert mm_h.ping() is False

    # Monitor ZMQ probe returning None reports False (guarded by failure_threshold).
    monitor = launch.GroupRestartMonitor("g", [], [], None, None, failure_threshold=2, failure_window=0.01)
    actor = SimpleNamespace(is_alive=lambda: True, _omni_status_endpoint=("127.0.0.1", 19099))
    monkeypatch.setattr(monitor, "_query_status_endpoint", lambda ip, port, timeout=3.0: None)
    assert monitor._is_actor_alive(actor) is False

    # Whole node goes dead -> stop() must NOT block or dispatch to dead node.
    live_state["nodes"] = []
    role_h.stop(timeout=30.0)
    mm_h.stop(timeout=30.0)
    assert dispatched == []


@pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not available")
def test_real_redis_fault_reclamation_and_ratio_reconciler_e2e():
    port = _free_port()
    tmpdir = tempfile.mkdtemp(prefix="omni_reconciler_test_")
    redis_proc = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no", "--dir", tmpdir],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.4)
        sched = cf_native().ClusterScheduler(f"redis://127.0.0.1:{port}/0", "reconcile-e2e")
        lease = sched.try_acquire_or_renew_leader("leader-0", 30_000)
        assert lease is not None

        for i in range(5):
            sched.heartbeat_node(_node_desc(f"n{i}", f"10.0.0.{i + 1}", 8), 30)

        policy = {
            "mode": "ratio_auto",
            "node_evict_grace_seconds": 10,
            "reconcile_cooldown_seconds": 0,
            "groups": [
                {
                    "group_name": "decode_group",
                    "nodes_needed": 2,
                    "accelerators_per_node": 8,
                    "cpu_microcores_per_node": 8_000_000,
                    "accelerator_kind": "GPU",
                    "placement_strategy": "STRICT_SPREAD",
                    "label_selector": {},
                    "min_group_count": 1,
                    "max_group_count": None,
                    "target_ratio": 1.0,
                    "priority": 30,
                },
                {
                    "group_name": "prefill_group",
                    "nodes_needed": 1,
                    "accelerators_per_node": 8,
                    "cpu_microcores_per_node": 8_000_000,
                    "accelerator_kind": "GPU",
                    "placement_strategy": "STRICT_SPREAD",
                    "label_selector": {},
                    "min_group_count": 1,
                    "max_group_count": None,
                    "target_ratio": 2.0,
                    "priority": 20,
                },
                {
                    "group_name": "long_prefill_group",
                    "nodes_needed": 1,
                    "accelerators_per_node": 8,
                    "cpu_microcores_per_node": 8_000_000,
                    "accelerator_kind": "GPU",
                    "placement_strategy": "STRICT_SPREAD",
                    "label_selector": {},
                    "min_group_count": 0,
                    "max_group_count": 1,
                    "target_ratio": 1.0,
                    "priority": 10,
                },
            ],
        }
        sched.set_allocation_policy(policy)

        launched: List[Dict[str, Any]] = []
        evicted: List[tuple[str, str]] = []
        reconciler = ClusterReconciler(
            sched,
            leader_id="leader-0",
            launch_allocation_fn=lambda alloc: launched.append(alloc),
            on_allocation_evicted=lambda aid, g: evicted.append((aid, g)),
            stop_timeout_s=5.0,
        )

        # Initial reconcile on 5 raw nodes: 1 decode (2 nodes) + 2 prefill (2 nodes) + 1 long_prefill (1 node).
        res1 = reconciler.reconcile_once(now_ts=1000)
        assert len(res1["launched"]) == 4
        counts = {}
        for a in launched:
            counts[a["group_name"]] = counts.get(a["group_name"], 0) + 1
        assert counts == {"decode_group": 1, "prefill_group": 2, "long_prefill_group": 1}

        snap = sched.cluster_pool_snapshot(1000)
        assert snap["nodes_alive"] == 5
        assert snap["accelerators_total"] == 40
        assert snap["accelerators_used"] == 40
        assert snap["accelerators_free"] == 0
        assert snap["degraded_allocations"] == []

        # Simulate one host of the 2-node decode_group dying.
        decode_alloc = next(a for a in launched if a["group_name"] == "decode_group")
        dead_node_id = decode_alloc["bundles"][0]["node_id"]
        surviving_node_id = decode_alloc["bundles"][1]["node_id"]
        import redis as pyredis
        rclient = pyredis.Redis(host="127.0.0.1", port=port)
        rclient.delete(f"omni:cluster:reconcile-e2e:node:{dead_node_id}")
        rclient.close()

        # At t=1005: degraded detected, grace=10s -> NOT evicted yet.
        res2 = reconciler.reconcile_once(now_ts=1005)
        assert res2["evicted"] == []
        snap_deg = sched.cluster_pool_snapshot(1005)
        assert len(snap_deg["degraded_allocations"]) == 1
        assert snap_deg["degraded_allocations"][0]["dead_nodes"] == [dead_node_id]
        assert snap_deg["degraded_allocations"][0]["surviving_nodes"] == [surviving_node_id]

        # Surviving peer's NodeAgent handles stop_allocation and returns ok receipt.
        surviving_agent = NodeAgent(
            sched,
            node_id=surviving_node_id,
            host_ip="10.0.0.2",
            accelerator_kind="GPU",
            accelerator_ids=list(range(8)),
            poll_interval_s=0.05,
            spawn_fn=lambda cmd, env: _FakePopen(9999),
            drain_fn=lambda tok, to: None,
        )
        surviving_agent.start()
        try:
            # At t=1016 (>= 1005 + 10): reconciler fences surviving_node_id, evicts decode_alloc,
            # and keeps surviving_node_id free (NOT grabbed by prefill) because decode_group floor is unmet.
            launched.clear()
            res3 = reconciler.reconcile_once(now_ts=1016)
            assert res3["evicted"] == [decode_alloc["allocation_id"]]
            assert evicted == [(decode_alloc["allocation_id"], "decode_group")]
            assert res3["launched"] == []
            snap_free = sched.cluster_pool_snapshot(1016)
            assert snap_free["accelerators_free"] == 8

            # Just ONE replacement raw node joins -> decode_group floor immediately recovers on (surviving, n_new_0)!
            sched.heartbeat_node(_node_desc("n_new_0", "10.0.0.20", 8), 30)
            launched.clear()
            res4 = reconciler.reconcile_once(now_ts=1020)
            assert len(res4["launched"]) == 1
            assert launched[0]["group_name"] == "decode_group"
            assert sorted(b["node_id"] for b in launched[0]["bundles"]) == sorted([surviving_node_id, "n_new_0"])
        finally:
            surviving_agent.stop(timeout=3.0)
    finally:
        redis_proc.terminate()
        redis_proc.wait(timeout=3)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not available")
def test_native_http_snapshot_and_cluster_policy_routes_e2e(monkeypatch):
    import asyncio
    import json
    import threading
    import urllib.request
    from omni_flow.compute_flow.entry.http_adapter import HttpServer

    redis_port = _free_port()
    http_port = _free_port()
    tmpdir = tempfile.mkdtemp(prefix="omni_http_policy_test_")
    redis_proc = subprocess.Popen(
        ["redis-server", "--port", str(redis_port), "--save", "", "--appendonly", "no", "--dir", tmpdir],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    try:
        time.sleep(0.4)
        monkeypatch.setenv("OMNI_DEPLOYMENT_ID", "http-policy-e2e")
        sched = cf_native().ClusterScheduler(f"redis://127.0.0.1:{redis_port}/0", "http-policy-e2e")
        sched.try_acquire_or_renew_leader("lead-http", 30_000)
        sched.heartbeat_node(_node_desc("node-a", "10.1.0.1", 4), 30)
        sched.set_allocation_policy({
            "mode": "manual",
            "node_evict_grace_seconds": 30,
            "reconcile_cooldown_seconds": 5,
            "groups": [{
                "group_name": "prefill_group",
                "nodes_needed": 1,
                "accelerators_per_node": 2,
                "cpu_microcores_per_node": 4_000_000,
                "accelerator_kind": "GPU",
                "placement_strategy": "PACK",
                "label_selector": {},
                "min_group_count": 1,
                "max_group_count": 4,
                "target_ratio": 2.0,
                "priority": 10,
            }],
        })
        reg = cf_native().NativeServiceRegistry.connect("entry", "127.0.0.1", 19998, 1, redis_port=redis_port)
        reg.heartbeat()
        srv = HttpServer("127.0.0.1", http_port, loop=loop)
        srv.register_route("GET", "/resources/snapshot", cf_native().RustImplementation("core.resources.snapshot", None, None, None, reg))
        srv.register_route("GET", "/resources/cluster_policy", cf_native().RustImplementation("core.resources.cluster_policy", None, None, None, reg))
        srv.register_route("POST", "/resources/cluster_policy", cf_native().RustImplementation("core.resources.cluster_policy", None, None, None, reg))
        srv.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/resources/snapshot", timeout=5) as resp:
                snap = json.loads(resp.read().decode())
            assert snap["success"] is True
            assert snap["cluster_pool"]["nodes_alive"] == 1
            assert snap["cluster_pool"]["accelerators_free"] == 4
            assert snap["cluster_pool"]["group_quotas"][0]["group_name"] == "prefill_group"

            patch = json.dumps({
                "mode": "ratio_auto",
                "node_evict_grace_seconds": 20,
                "groups": [{"group_name": "prefill_group", "target_ratio": 3.0, "min_group_count": 2}],
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{http_port}/resources/cluster_policy",
                data=patch,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                updated = json.loads(resp.read().decode())
            assert updated["success"] is True
            assert updated["policy"]["mode"] == "ratio_auto"
            assert updated["policy"]["node_evict_grace_seconds"] == 20
            assert updated["policy"]["groups"][0]["target_ratio"] == 3.0
            assert updated["policy"]["groups"][0]["min_group_count"] == 2
            assert updated["policy"]["groups"][0]["nodes_needed"] == 1

            with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/resources/cluster_policy", timeout=5) as resp:
                fetched = json.loads(resp.read().decode())
            assert fetched["policy"]["mode"] == "ratio_auto"

            # Empty groups array must NOT wipe existing policy groups.
            empty_patch = json.dumps({"groups": []}).encode()
            req_empty = urllib.request.Request(
                f"http://127.0.0.1:{http_port}/resources/cluster_policy",
                data=empty_patch,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_empty, timeout=5) as resp:
                after_empty = json.loads(resp.read().decode())
            assert len(after_empty["policy"]["groups"]) == 1

            # Invalid non-integer max_group_count must return HTTP 400 (not silently clear limit).
            bad_patch = json.dumps({
                "groups": [{"group_name": "prefill_group", "max_group_count": "not-an-int"}],
            }).encode()
            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{http_port}/resources/cluster_policy",
                data=bad_patch,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_bad, timeout=5)
            assert exc_info.value.code == 400
        finally:
            srv.stop()
            reg.stop()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=3)
        loop.close()
        redis_proc.terminate()
        redis_proc.wait(timeout=3)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_reconciler_stops_monitor_before_fencing_and_monitor_defers_dead_host():
    from omni_flow.deploy.launch.cluster_reconciler import ClusterReconciler
    from omni_flow.deploy.launch.launch import GroupRestartMonitor

    events = []

    class _FakeSched:
        def try_acquire_or_renew_leader(self, lid, ttl):
            return {"leader_id": lid, "epoch": 1}

        def get_allocation_policy(self):
            return {"mode": "manual", "node_evict_grace_seconds": 30, "reconcile_cooldown_seconds": 0, "groups": []}

        def sync_degraded_allocations(self, lid, ep, ts, grace):
            return [{
                "allocation_id": "pg_g_0",
                "group_name": "g",
                "dead_nodes": ["n1"],
                "surviving_nodes": ["n0"],
                "degraded_for_seconds": 35,
                "ready_for_eviction": True,
            }]

        def dispatch_command(self, lid, ep, nid, cmd):
            events.append(("dispatch_stop_allocation", nid, cmd["kind"]))
            self._last_cmd = cmd["command_id"]

        def live_nodes(self):
            return [{"node_id": "n0"}]

        def get_receipt(self, cid):
            return {"ok": True}

        def force_evict_degraded_allocation(self, lid, ep, aid):
            events.append(("force_evict", aid))

    rec = ClusterReconciler(
        _FakeSched(),
        leader_id="l0",
        on_before_fence_allocation=lambda aid, g: events.append(("before_fence", aid)),
        on_allocation_evicted=lambda aid, g: events.append(("after_evict", aid)),
    )
    rec.reconcile_once(now_ts=100)
    assert events == [
        ("before_fence", "pg_g_0"),
        ("dispatch_stop_allocation", "n0", "stop_allocation"),
        ("force_evict", "pg_g_0"),
        ("after_evict", "pg_g_0"),
    ]

    restarted = []

    class _DeadMM:
        def ping(self):
            return False

    mon = GroupRestartMonitor(
        group_name="g_0",
        mm_actors=[_DeadMM()],
        role_actors=[],
        restart_group_fn=lambda m, r: restarted.append(True) or ([], [], {}),
        restart_roles_fn=lambda m, r, names: [],
        check_interval=0.05,
        failure_threshold=1,
        failure_window=0.01,
        dead_node_defer_fn=lambda: True,
    )
    mon.start()
    time.sleep(0.18)
    mon.stop(timeout=2.0)
    assert restarted == [], "GroupRestartMonitor must defer dead-host reclamation to ClusterReconciler"


def test_node_agent_graceful_drain_http_probes_and_multinode_drain_allocation():
    import json
    import urllib.error
    import urllib.request
    from omni_flow.deploy.launch.node_agent import NodeAgent

    events = []
    status_calls = {"count": 0}

    class _FakePopen:
        def __init__(self, pid):
            self.pid = pid
            self._code = None

        def poll(self):
            return self._code

        def terminate(self):
            events.append(("terminate", self.pid))
            self._code = 0

        def wait(self, timeout=None):
            self._code = 0
            return 0

        def kill(self):
            self._code = -9

    class _FakeSched:
        def __init__(self):
            self.draining = []
            self.deregistered = []
            self.commands = []
            self.receipts = []

        def heartbeat_node(self, node, ttl):
            return None

        def try_acquire_or_renew_leader(self, cid, ttl, min_epoch=0):
            return {"leader_id": cid, "epoch": 1}

        def pop_command(self, node_id):
            return self.commands.pop(0) if self.commands else None

        def publish_receipt(self, receipt):
            self.receipts.append(receipt)

        def report_node_processes(self, node_id, records, ttl):
            return None

        def list_allocations(self):
            return {}

        def mark_node_draining(self, notice):
            self.draining.append(notice)

        def deregister_node(self, node_id):
            self.deregistered.append(node_id)

    sched = _FakeSched()
    pids = iter([101, 102])

    def fake_spawn(cmd, env):
        return _FakePopen(next(pids))

    def fake_role_drain(ep, reason, timeout):
        events.append(("role_drain", ep, reason))
        return True

    def fake_role_status(ep, timeout):
        status_calls["count"] += 1
        # Busy on first poll, idle on second poll -> confirms in-flight drain wait works!
        busy = status_calls["count"] == 1
        return {"healthy": True, "alive": True, "busy": busy, "running_requests": 1 if busy else 0}

    agent = NodeAgent(
        sched,
        node_id="n0",
        host_ip="10.0.0.1",
        cpu_microcores=4_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0],
        spawn_fn=fake_spawn,
        drain_fn=lambda tok, t: None,
        role_probe_fn=lambda ep, t: (True, "idle"),
        mm_probe_fn=lambda ep, t: (True, "idle"),
        role_drain_fn=fake_role_drain,
        role_status_fn=fake_role_status,
    )
    # Start MM first (pid 101) and Role second (pid 102) so we prove Role -> MM teardown order!
    agent.handle_command({
        "kind": "start_process", "command_id": "c-mm", "epoch": 1,
        "process_id": "mm-0", "allocation_id": "pg_ep_0", "role": "memory_manager",
        "layer": 0, "executable": "python", "args": [], "env": {"OMNI_FLOW_PROCESS_KIND": "mm"},
        "accelerator_ids": [],
    })
    agent.handle_command({
        "kind": "start_process", "command_id": "c-role", "epoch": 1,
        "process_id": "role-0", "allocation_id": "pg_ep_0", "role": "llm_prefill",
        "layer": 0, "executable": "python", "args": [],
        "env": {"OMNI_FLOW_HEALTH_ENDPOINT": "10.0.0.1:22001"},
        "accelerator_ids": [0],
    })

    # 1. Leader-dispatched drain_allocation drains role -> waits for idle -> terminates Role (102) BEFORE MM (101).
    rec = agent.handle_command({
        "kind": "drain_allocation", "command_id": "c-drain", "epoch": 1,
        "allocation_id": "pg_ep_0", "timeout_seconds": 5,
    })
    assert rec["ok"] is True
    assert ("role_drain", "10.0.0.1:22001", "drain_allocation") in events
    term_order = [ev[1] for ev in events if ev[0] == "terminate"]
    assert term_order == [102, 101], f"Role must terminate before MM, got {term_order}"

    # 2. HTTP /ready returns 200 before drain, POST /drain marks draining & deregisters, /ready -> 503.
    port = agent.start_health_server("127.0.0.1", 0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as resp:
            assert resp.status == 200
        req = urllib.request.Request(f"http://127.0.0.1:{port}/drain?timeout=3&reason=k8s_prestop", method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode())
            assert payload["ok"] is True
            assert payload["deregistered"] is True
        assert sched.draining and sched.draining[-1]["reason"] == "k8s_prestop"
        assert sched.deregistered == ["n0"]
        # Idempotent second drain (e.g. SIGTERM arriving right after preStop) and no re-heartbeat.
        second = agent.graceful_drain(reason="sigterm", timeout_seconds=3.0)
        assert second["already_drained"] is True
        assert sched.deregistered == ["n0"]
        assert agent._heartbeat_and_elect() is None
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2)
            raise AssertionError("/ready must return 503 while draining")
        except urllib.error.HTTPError as err:
            assert err.code == 503
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            assert resp.status == 200
    finally:
        agent.stop_health_server()


@pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not available")
def test_reconciler_drains_multinode_gang_immediately_and_executes_stateful_scale_in():
    import socket
    import subprocess
    import threading
    import types
    from omni_flow.control_flow import native as cf_native
    from omni_flow.deploy.launch.cluster_reconciler import (
        ClusterReconciler,
        extract_allocation_load_states,
    )
    from omni_flow.deploy.launch.node_agent import NodeAgent

    # Verify dict-form NativeRoleMeta.load + KV pool occupancy parsing.
    extracted = extract_allocation_load_states(
        {
            "llm_prefill": {
                "r0": types.SimpleNamespace(
                    ip="10.10.0.1",
                    load={
                        "running_requests": 3,
                        "queued_requests": 1,
                        "dp": {
                            "0": {
                                "running_requests": 3,
                                "resources": {
                                    "kv": {"load": {"capacity": 100, "available": 20}},
                                },
                            }
                        },
                    },
                )
            }
        },
        {"pg_prefill_0": {"bundles": [{"node_id": "n0", "host_ip": "10.10.0.1"}]}},
    )
    assert extracted["pg_prefill_0"]["running_requests"] == 3
    assert extracted["pg_prefill_0"]["queued_requests"] == 1
    assert abs(extracted["pg_prefill_0"]["cache_hotness"] - 0.8) < 1e-6

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    rport = sock.getsockname()[1]
    sock.close()
    proc = subprocess.Popen(
        ["redis-server", "--port", str(rport), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        url = f"redis://127.0.0.1:{rport}/0"
        sched = None
        for _ in range(50):
            try:
                sched = cf_native().ClusterScheduler(url, "scale_in_test")
                sched.live_nodes()
                break
            except Exception:
                time.sleep(0.05)
        assert sched is not None

        for idx in range(3):
            sched.heartbeat_node({
                "node_id": f"n{idx}",
                "host_ip": f"10.10.0.{idx + 1}",
                "cpu_microcores": 16_000_000,
                "accelerator_kind": "GPU",
                "accelerator_ids": [0, 1],
                "labels": {},
                "heartbeat_ts": int(time.time()),
            }, 60)
        lease = sched.try_acquire_or_renew_leader("leader-0", 30_000)
        epoch = int(lease["epoch"])

        policy = {
            "mode": "ratio_auto",
            "node_evict_grace_seconds": 30,
            "reconcile_cooldown_seconds": 0,
            "groups": [
                {
                    "group_name": "prefill",
                    "nodes_needed": 1,
                    "accelerators_per_node": 2,
                    "cpu_microcores_per_node": 4_000_000,
                    "accelerator_kind": "GPU",
                    "placement_strategy": "STRICT_PACK",
                    "label_selector": {},
                    "min_group_count": 1,
                    "max_group_count": None,
                    "target_ratio": 1.0,
                    "priority": 50,
                },
                {
                    "group_name": "decode",
                    "nodes_needed": 1,
                    "accelerators_per_node": 2,
                    "cpu_microcores_per_node": 4_000_000,
                    "accelerator_kind": "GPU",
                    "placement_strategy": "STRICT_PACK",
                    "label_selector": {},
                    "min_group_count": 1,
                    "max_group_count": None,
                    "target_ratio": 1.0,
                    "priority": 60,
                },
            ],
        }
        sched.set_allocation_policy(policy)

        # Commit 2 prefill (n0 busy, n1 idle/cold) + 1 decode (n2 at floor=1).
        for aid, gname, idx in (("pg_prefill_0", "prefill", 0), ("pg_prefill_1", "prefill", 1), ("pg_decode_0", "decode", 2)):
            sched.commit_gang_allocation("leader-0", {
                "allocation_id": aid,
                "group_name": gname,
                "epoch": epoch,
                "bundles": [{
                    "bundle_index": 0,
                    "node_id": f"n{idx}",
                    "host_ip": f"10.10.0.{idx + 1}",
                    "cpu_microcores": 4_000_000,
                    "accelerator_kind": "GPU",
                    "accelerator_ids": [0, 1],
                }],
                "attached_members": [],
            })

        # Spawn a background responder thread representing NodeAgent on n1 handling drain_allocation.
        received_cmds = []
        stop_bg = threading.Event()

        def _n1_agent_loop():
            while not stop_bg.is_set():
                cmd = sched.pop_command("n1")
                if cmd is not None:
                    received_cmds.append(cmd)
                    sched.publish_receipt({
                        "command_id": cmd["command_id"],
                        "epoch": cmd["epoch"],
                        "node_id": "n1",
                        "ok": True,
                        "error": None,
                        "pid": None,
                    })
                time.sleep(0.02)

        bg = threading.Thread(target=_n1_agent_loop, daemon=True)
        bg.start()
        try:
            observed_costs = []
            rec = ClusterReconciler(
                sched,
                leader_id="leader-0",
                metrics_provider=lambda _allocs: {
                    "pg_prefill_0": {"running_requests": 6, "queued_requests": 1, "active_sessions": 2, "cache_hotness": 0.9, "exclusive_cache_ratio": 0.8, "protected": False},
                    "pg_prefill_1": {"running_requests": 0, "queued_requests": 0, "active_sessions": 0, "cache_hotness": 0.0, "exclusive_cache_ratio": 0.0, "protected": False},
                    "pg_decode_0": {"running_requests": 0, "queued_requests": 0, "active_sessions": 0, "cache_hotness": 0.0, "exclusive_cache_ratio": 0.0, "protected": False},
                },
                on_deletion_costs_updated=lambda costs: observed_costs.append(costs),
                stop_timeout_s=5.0,
                acquire_leader=False,
            )
            # 1. Active stateful scale-in evicts idle cold surplus pg_prefill_1 on n1 (protects busy n0 and floor n2).
            res = rec.reconcile_scale_in({"evict_allocation_count": 1}, now_ts=int(time.time()), drain_timeout_s=5.0)
            assert res["evicted"] == ["pg_prefill_1"]
            assert res["selected_node_ids"] == ["n1"]
            assert received_cmds and received_cmds[0]["kind"] == "drain_allocation"
            assert "pg_prefill_1" not in sched.list_allocations()
            stored_costs = sched.get_deletion_costs()
            assert stored_costs["n1"] < 0
            assert stored_costs["n2"] >= 10_000
            assert observed_costs and observed_costs[-1]["n1"] < 0

            # 2. Verify HA Leader attachment on NodeAgent invokes reconciler automatically.
            ticks = []
            class _StubRec:
                def reconcile_once(self):
                    ticks.append(True)
            agent = NodeAgent(sched, node_id="leader-0", host_ip="10.10.0.10", accelerator_kind="GPU", accelerator_ids=[])
            agent.attach_reconciler(_StubRec(), tick_interval_s=0.05)
            agent._leader_lease = {"leader_id": "leader-0", "epoch": epoch}
            agent._step_workload(run_leader_tick=True)
            assert ticks == [True]
        finally:
            stop_bg.set()
            bg.join(timeout=2.0)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_extract_allocation_load_states_filters_non_kv_pools_and_avoids_colocated_double_count():
    import types
    from omni_flow.deploy.launch.cluster_reconciler import extract_allocation_load_states

    inv = {
        "llm_prefill": {
            "prefill-0": types.SimpleNamespace(
                ip="10.20.0.1",
                instance_id="prefill-0",
                load={
                    "running_requests": 4,
                    "queued_requests": 2,
                    "dp": {
                        "0": {
                            "running_requests": 4,
                            "resources": {
                                "weights": {"kinds": ["weight"], "load": {"capacity": 1000, "available": 0}},
                                "tmp": {"kinds": ["tmp"], "load": {"capacity": 500, "available": 0}},
                                "kv": {"kinds": ["kv"], "load": {"capacity": 100, "available": 75}},
                            },
                        }
                    },
                },
            ),
            "unattached-shared": types.SimpleNamespace(
                ip="10.20.0.2",
                instance_id="unattached-0",
                load={"running_requests": 6, "queued_requests": 0, "dp": {}},
            ),
        }
    }
    allocs = {
        "alloc_a": {
            "bundles": [{"node_id": "n0", "host_ip": "10.20.0.1"}],
            "attached_members": ["prefill-0"],
        },
        "alloc_b": {
            "bundles": [{"node_id": "n0", "host_ip": "10.20.0.1"}],
            "attached_members": ["other-member"],
        },
        "alloc_c": {"bundles": [{"node_id": "n1", "host_ip": "10.20.0.2"}], "attached_members": []},
        "alloc_d": {"bundles": [{"node_id": "n1", "host_ip": "10.20.0.2"}], "attached_members": []},
    }
    states = extract_allocation_load_states(inv, allocs)
    # Exact attached_members attribution and weight/tmp pools excluded -> 25% KV hotness, not 98%!
    assert states["alloc_a"]["running_requests"] == 4
    assert states["alloc_a"]["queued_requests"] == 2
    assert abs(states["alloc_a"]["cache_hotness"] - 0.25) < 1e-6
    assert states["alloc_b"]["running_requests"] == 0
    # Co-located unattached allocations split host load rather than double-counting 6+6=12.
    assert states["alloc_c"]["running_requests"] == 3
    assert states["alloc_d"]["running_requests"] == 3
