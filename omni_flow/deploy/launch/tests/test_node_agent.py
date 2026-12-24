from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from omni_flow.deploy.launch.node_agent import NodeAgent, allocate_gang_with_layers
from omni_flow.deploy.launch.resource_conversion import (
    ManagedReplicaHandle,
    NodeAgentConversionBackend,
    ResourceConversionExecutor,
)


class _FakeScheduler:
    def __init__(self) -> None:
        self.leader: Optional[Dict[str, Any]] = None
        self.epoch = 0
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.allocations: Dict[str, Dict[str, Any]] = {}
        self.commands: Dict[str, List[Dict[str, Any]]] = {}
        self.receipts: Dict[str, Dict[str, Any]] = {}
        self.node_processes: Dict[str, List[Dict[str, Any]]] = {}

    def report_node_processes(self, node_id: str, records: List[Dict[str, Any]], ttl_seconds: int) -> None:
        self.node_processes[node_id] = [dict(rec) for rec in records]

    def get_node_processes(self, node_id: str) -> List[Dict[str, Any]]:
        return [dict(rec) for rec in self.node_processes.get(node_id, [])]

    def expire_leader(self) -> None:
        self.leader = None

    def try_acquire_or_renew_leader(self, candidate_id: str, lease_ttl_ms: int):
        if self.leader is not None:
            if self.leader["leader_id"] == candidate_id:
                return dict(self.leader)
            return None
        self.epoch += 1
        self.leader = {"leader_id": candidate_id, "epoch": self.epoch}
        return dict(self.leader)

    def current_leader(self):
        return dict(self.leader) if self.leader else None

    def heartbeat_node(self, node: Dict[str, Any], ttl_seconds: int) -> None:
        self.nodes[node["node_id"]] = dict(node)

    def live_nodes(self) -> List[Dict[str, Any]]:
        return [self.nodes[k] for k in sorted(self.nodes)]

    def list_allocations(self) -> Dict[str, Dict[str, Any]]:
        return dict(self.allocations)

    def plan_gang_allocation(self, request, nodes, occupied_devices, occupied_cpu, epoch):
        strategy = str(request.get("placement_strategy") or "STRICT_SPREAD").upper()
        per = request["accelerators_per_node"]
        need = request["nodes_needed"]
        bundles = []
        if strategy in {"PACK", "STRICT_PACK"}:
            for node in nodes:
                used = set(occupied_devices.get(node["node_id"], []))
                free = [d for d in node["accelerator_ids"] if d not in used]
                slots = len(free) // per if per > 0 else need
                if strategy == "STRICT_PACK" and slots < need:
                    continue
                for s in range(min(slots, need - len(bundles))):
                    bundles.append({
                        "bundle_index": len(bundles),
                        "node_id": node["node_id"],
                        "host_ip": node["host_ip"],
                        "cpu_microcores": request["cpu_microcores_per_node"],
                        "accelerator_kind": request["accelerator_kind"],
                        "accelerator_ids": free[s * per:(s + 1) * per] if per > 0 else [],
                    })
                if len(bundles) >= need:
                    break
        else:
            picked = []
            for node in nodes:
                used = set(occupied_devices.get(node["node_id"], []))
                free = [d for d in node["accelerator_ids"] if d not in used]
                if len(free) >= per:
                    picked.append((node, free))
            if strategy == "STRICT_SPREAD":
                assert len(picked) >= need
                for i, (node, free) in enumerate(picked[:need]):
                    bundles.append({
                        "bundle_index": i,
                        "node_id": node["node_id"],
                        "host_ip": node["host_ip"],
                        "cpu_microcores": request["cpu_microcores_per_node"],
                        "accelerator_kind": request["accelerator_kind"],
                        "accelerator_ids": free[:per],
                    })
            else:
                offsets = [0] * len(picked)
                while len(bundles) < need:
                    progressed = False
                    for idx, (node, free) in enumerate(picked):
                        if len(bundles) >= need:
                            break
                        start = offsets[idx] * per
                        if per == 0 or start + per <= len(free):
                            bundles.append({
                                "bundle_index": len(bundles),
                                "node_id": node["node_id"],
                                "host_ip": node["host_ip"],
                                "cpu_microcores": request["cpu_microcores_per_node"],
                                "accelerator_kind": request["accelerator_kind"],
                                "accelerator_ids": free[start:start + per] if per > 0 else [],
                            })
                            offsets[idx] += 1
                            progressed = True
                    if not progressed:
                        break
        assert len(bundles) == need
        return {
            "allocation_id": request["allocation_id"],
            "group_name": request["group_name"],
            "epoch": epoch,
            "bundles": bundles,
            "attached_members": [],
        }

    def commit_gang_allocation(self, leader_id: str, allocation: Dict[str, Any]) -> None:
        assert self.leader and self.leader["leader_id"] == leader_id
        self.allocations[allocation["allocation_id"]] = dict(allocation)

    def attach_member(self, leader_id: str, epoch: int, allocation_id: str, member_id: str) -> None:
        self.allocations[allocation_id]["attached_members"].append(member_id)

    def release_gang_allocation(self, leader_id: str, epoch: int, allocation_id: str) -> None:
        self.allocations.pop(allocation_id, None)

    def dispatch_command(self, leader_id: str, epoch: int, node_id: str, command: Dict[str, Any]) -> None:
        assert self.leader and self.leader["leader_id"] == leader_id and self.leader["epoch"] == epoch
        self.commands.setdefault(node_id, []).append(command)

    def pop_command(self, node_id: str):
        q = self.commands.get(node_id) or []
        return q.pop(0) if q else None

    def publish_receipt(self, receipt: Dict[str, Any]) -> None:
        self.receipts[receipt["command_id"]] = receipt

    def get_receipt(self, command_id: str):
        return self.receipts.get(command_id)


@dataclass
class _FakePopen:
    pid: int
    cmd: List[str]
    env: Dict[str, str]
    returncode: Optional[int] = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_leader_failover_stale_epoch_rejection_and_crash_restart():
    scheduler = _FakeScheduler()
    spawned: List[_FakePopen] = []
    drained: List[str] = []

    def fake_spawn(cmd, env):
        proc = _FakePopen(pid=1000 + len(spawned), cmd=cmd, env=dict(env))
        spawned.append(proc)
        return proc

    agent_a = NodeAgent(
        scheduler,
        node_id="node-a",
        host_ip="10.0.0.1",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        spawn_fn=fake_spawn,
        drain_fn=lambda tok, _t: drained.append(tok),
    )
    agent_b = NodeAgent(
        scheduler,
        node_id="node-b",
        host_ip="10.0.0.2",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        spawn_fn=fake_spawn,
        drain_fn=lambda tok, _t: drained.append(tok),
    )

    # Agent A becomes leader (epoch 1), Agent B stays standby.
    agent_a.step()
    agent_b.step()
    assert agent_a.is_leader and agent_a.leader_lease["epoch"] == 1
    assert not agent_b.is_leader

    # Allocate EP16 (2 nodes x 8 GPUs) with layer 0 + co-located layer 1 member.
    plan = allocate_gang_with_layers(
        scheduler,
        "node-a",
        1,
        allocation_id="ep16-0",
        group_name="decode",
        nodes_needed=2,
        accelerators_per_node=8,
        cpu_microcores_per_node=8_000_000,
        accelerator_kind="GPU",
        layer_members=["decode-l0", "encoder-l1"],
    )
    assert len(plan["bundles"]) == 2
    assert scheduler.allocations["ep16-0"]["attached_members"] == ["decode-l0", "encoder-l1"]

    # Leader A dies -> lease expires -> Agent B automatically takes over at epoch 2.
    scheduler.expire_leader()
    agent_b.step()
    assert agent_b.is_leader and agent_b.leader_lease["epoch"] == 2

    # Stale command from old epoch 1 is rejected by Agent B.
    stale_receipt = agent_b.handle_command({
        "kind": "stop_process",
        "command_id": "stale-1",
        "epoch": 1,
        "process_id": "p0",
        "owner_token": "tok",
        "timeout_seconds": 10,
    })
    assert stale_receipt["ok"] is False
    assert "stale leader epoch" in stale_receipt["error"]

    # Start a process at epoch 2, simulate crash, verify auto-restart drains old owner token.
    start_receipt = agent_b.handle_command({
        "kind": "start_process",
        "command_id": "start-1",
        "epoch": 2,
        "process_id": "decode-0",
        "allocation_id": "ep16-0",
        "role": "decode",
        "layer": 0,
        "executable": "/usr/bin/python3",
        "args": ["-m", "worker"],
        "env": {},
        "accelerator_ids": [0, 1],
    })
    assert start_receipt["ok"] is True
    assert spawned[0].env["CUDA_VISIBLE_DEVICES"] == "0,1"
    old_token = spawned[0].env["OMNI_FLOW_DEPLOY_PROCESS_OWNER"]

    spawned[0].returncode = 137  # OOM / SIGKILL crash
    restarted = agent_b.supervise_local_processes()
    assert restarted == ["decode-0"]
    assert drained == [old_token]
    assert len(spawned) == 2
    assert spawned[1].env["OMNI_FLOW_DEPLOY_PROCESS_OWNER"] != old_token


def test_node_agent_conversion_backend_runs_without_ray():
    scheduler = _FakeScheduler()
    spawned: List[_FakePopen] = []
    drained: List[str] = []
    agent = NodeAgent(
        scheduler,
        node_id="node-0",
        host_ip="10.0.0.1",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        spawn_fn=lambda cmd, env: (spawned.append(_FakePopen(pid=2000 + len(spawned), cmd=cmd, env=dict(env))) or spawned[-1]),
        drain_fn=lambda tok, _t: drained.append(tok),
    )
    agent.step()
    assert agent.is_leader

    # Wrap dispatch_command so the local agent immediately executes queued commands.
    orig_dispatch = scheduler.dispatch_command
    def dispatch_and_run(leader_id, epoch, node_id, cmd):
        orig_dispatch(leader_id, epoch, node_id, cmd)
        agent.step()
    scheduler.dispatch_command = dispatch_and_run

    scope = {"deployment_id": "dep", "resource_group": "grp"}
    gpu0 = {"quantities": {'["node-0","accelerator","GPU",0]': 1}}
    operation = {
        "operation_id": "conv-rayless-1",
        "plan": {
            "inventory_version": 1,
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [{"instance": {"instance_id": "prefill-0", "boot_id": "b0"}, "resources": gpu0}],
            "add": [{"role": "decode", "resources": gpu0}],
        },
        "inventory": {
            "scope": scope,
            "version": 1,
            "instances": {
                "prefill-0": {
                    "scope": scope,
                    "identity": {"instance_id": "prefill-0", "boot_id": "b0"},
                    "role": "prefill",
                    "resources": gpu0,
                }
            },
            "templates": {},
        },
    }

    class _Journal:
        def __init__(self):
            self.op = operation
            self.completed = None
        def active(self):
            return self.op
        def drain_acknowledged(self, _cmd):
            return True
        def complete(self, op_id, completion):
            self.completed = (op_id, completion)
            self.op = None
            return {"version": 2}
        def record_failure(self, _op_id, _msg):
            raise AssertionError("should not fail")

    scheduler.allocations["alloc-old"] = {"allocation_id": "alloc-old", "bundles": [], "attached_members": []}
    handles = {
        "prefill-0": ManagedReplicaHandle(
            instance_id="prefill-0",
            boot_id="b0",
            role="prefill",
            role_actors=[{"node_id": "node-0", "process_id": "prefill-0", "owner_token": "old-tok"}],
            placement_group="alloc-old",
        )
    }
    backend = NodeAgentConversionBackend(
        scheduler=scheduler,
        leader_id="node-0",
        epoch_provider=lambda: agent.leader_lease["epoch"],
        launch_spec_fn=lambda role, resources, sc: {
            "node_id": "node-0",
            "process_id": f"{role}-new-0",
            "allocation_id": "alloc-new",
            "executable": "/usr/bin/python3",
            "args": ["-m", role],
            "env": {},
            "accelerator_ids": [0],
            "descriptor": {
                "scope": sc,
                "identity": {"instance_id": f"{role}-new-0", "boot_id": "b1"},
                "role": role,
                "resources": resources,
            },
        },
    )
    journal = _Journal()
    executor = ResourceConversionExecutor(journal, backend, handles, poll_interval_s=0.05)
    res = executor.poll_once()
    assert res["version"] == 2
    assert "alloc-old" not in scheduler.allocations
    assert "old-tok" in drained
    assert len(spawned) == 1
    assert spawned[0].env["CUDA_VISIBLE_DEVICES"] == "0"


def test_node_agent_health_http_aggregates_roles_and_mm_strictly():
    import json
    import urllib.error
    import urllib.request

    scheduler = _FakeScheduler()
    spawned: List[_FakePopen] = []
    role_ok = [True]
    mm_ok = [True]

    def fake_spawn(cmd, env):
        proc = _FakePopen(pid=3000 + len(spawned), cmd=cmd, env=dict(env))
        spawned.append(proc)
        return proc

    agent = NodeAgent(
        scheduler,
        node_id="node-h0",
        host_ip="127.0.0.1",
        cpu_microcores=8_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0],
        spawn_fn=fake_spawn,
        drain_fn=lambda _t, _s: None,
        role_probe_fn=lambda _ep, _to: (role_ok[0], "healthy" if role_ok[0] else "stalled"),
        mm_probe_fn=lambda _ep, _to: (mm_ok[0], "ready" if mm_ok[0] else "mm socket closed"),
    )
    agent.step()
    agent.handle_command({
        "kind": "start_process",
        "command_id": "s-role",
        "epoch": 1,
        "process_id": "decode-0",
        "allocation_id": "a0",
        "role": "decode",
        "layer": 0,
        "executable": "/usr/bin/python3",
        "args": [],
        "env": {"OMNI_FLOW_HEALTH_ENDPOINT": "127.0.0.1:9001"},
        "accelerator_ids": [0],
    })
    agent.handle_command({
        "kind": "start_process",
        "command_id": "s-mm",
        "epoch": 1,
        "process_id": "mm-0",
        "allocation_id": "a0",
        "role": "memory_manager",
        "layer": 0,
        "executable": "/usr/bin/omni_mm",
        "args": [],
        "env": {"OMNI_FLOW_HEALTH_ENDPOINT": "/tmp/mm-0.sock"},
        "accelerator_ids": [0],
    })

    port = agent.start_health_server("127.0.0.1", 0)
    try:
        url = f"http://127.0.0.1:{port}/health"
        with urllib.request.urlopen(url, timeout=3) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode())
            assert body["healthy"] is True
            assert len(body["components"]) == 2

        # Any single Role short-term failure marks the whole node 503 unhealthy.
        role_ok[0] = False
        try:
            urllib.request.urlopen(url, timeout=3)
            raise AssertionError("expected 503 when role is unhealthy")
        except urllib.error.HTTPError as err:
            assert err.code == 503
            body = json.loads(err.read().decode())
            assert body["healthy"] is False

        # Role recovers, MM fails -> still 503 unhealthy.
        role_ok[0] = True
        mm_ok[0] = False
        try:
            urllib.request.urlopen(url, timeout=3)
            raise AssertionError("expected 503 when MM is unhealthy")
        except urllib.error.HTTPError as err:
            assert err.code == 503
            body = json.loads(err.read().decode())
            assert body["healthy"] is False
            mm_comp = [c for c in body["components"] if c["kind"] == "mm"][0]
            assert mm_comp["healthy"] is False
    finally:
        agent.stop_health_server()


def test_probe_mm_socket_health_checks_base_tmp_and_global_allocations(monkeypatch):
    import json
    import sys
    import types
    from omni_flow.deploy.launch.node_agent import probe_mm_socket_health

    calls = []

    class _FakeMMClient:
        def __init__(self, socket_path, replies):
            self._socket = socket_path
            self._replies = replies
            self.closed = False

        def call_json(self, payload):
            req = json.loads(payload)
            calls.append(req["method"])
            return json.dumps(self._replies[req["method"]])

        def close(self):
            self.closed = True

    def _install(replies):
        mod = types.SimpleNamespace(Client=lambda sock: _FakeMMClient(sock, replies))
        monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", mod)

    # All healthy + global busy -> (True, "busy")
    _install({
        "health": {"ready": True},
        "tmp_health": {"healthy": True, "busy": False, "probe_allocated_bytes": 64},
        "global_health": {"healthy": True, "busy": True, "probe_allocated_bytes": 4096},
    })
    ok, detail = probe_mm_socket_health("/tmp/fake.sock")
    assert ok is True
    assert detail == "busy"
    assert calls == ["health", "tmp_health", "global_health"]

    # tmp_health fails -> immediate False
    calls.clear()
    _install({
        "health": {"ready": True},
        "tmp_health": {"healthy": False, "busy": False, "detail": "tmp allocator corrupted"},
        "global_health": {"healthy": True, "busy": False},
    })
    ok, detail = probe_mm_socket_health("/tmp/fake.sock")
    assert ok is False
    assert "tmp_health failed" in detail
    assert calls == ["health", "tmp_health"]

    # global_health fails -> immediate False
    calls.clear()
    _install({
        "health": {"ready": True},
        "tmp_health": {"healthy": True, "busy": False},
        "global_health": {"healthy": False, "busy": False, "detail": "global pool stuck"},
    })
    ok, detail = probe_mm_socket_health("/tmp/fake.sock")
    assert ok is False
    assert "global_health failed" in detail
    assert calls == ["health", "tmp_health", "global_health"]
def test_remote_role_and_mm_dispatch_across_two_nodes():
    from omni_flow.deploy.launch.launch import create_placement_group
    from omni_flow.deploy.launch.worker import (
        ClassWithInitArgs,
        RayWorkerGroup,
        RemoteProcessRoleHandle,
    )
    from omni_flow.deploy.launch.process_fence import terminate_actors

    scheduler = _FakeScheduler()
    scheduler.heartbeat_node(
        {
            "node_id": "node-local",
            "host_ip": "10.0.0.1",
            "cpu_microcores": 8_000_000,
            "accelerator_kind": "GPU",
            "accelerator_ids": [0, 1],
            "labels": {},
            "heartbeat_ts": 100,
        },
        15,
    )
    scheduler.heartbeat_node(
        {
            "node_id": "node-remote",
            "host_ip": "10.0.0.2",
            "cpu_microcores": 8_000_000,
            "accelerator_kind": "GPU",
            "accelerator_ids": [0, 1],
            "labels": {},
            "heartbeat_ts": 100,
        },
        15,
    )
    lease = scheduler.try_acquire_or_renew_leader("node-local", 10_000)
    assert lease is not None

    group = {
        "name": "ep16_group",
        "accelerator_kind": "GPU",
        "_layout": {
            "num_nodes": 2,
            "acc_per_node": 2,
            "cpu_per_bundle": [4, 4],
        },
    }
    pg = create_placement_group(
        group,
        0,
        scheduler=scheduler,
        leader_id=lease["leader_id"],
        leader_epoch=lease["epoch"],
    )
    assert len(pg.bundles) == 2
    assert {b.node_id for b in pg.bundles} == {"node-local", "node-remote"}
    assert pg.node_hosts["node-remote"] == "10.0.0.2"

    # Verify remote NodeAgent executes StartProcess / StopProcess via receipts.
    spawned = []
    remote_agent = NodeAgent(
        scheduler,
        node_id="node-remote",
        host_ip="10.0.0.2",
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        spawn_fn=lambda cmd, env: (spawned.append((cmd, env)) or _FakePopen(9001, cmd, env)),
        drain_fn=lambda token, timeout: None,
    )

    # Pre-run a thread that pumps the remote agent once for start & stop commands.
    stop_flag = False
    import threading
    def _pump():
        while not stop_flag:
            cmd = scheduler.pop_command("node-remote")
            if cmd is not None:
                scheduler.publish_receipt(remote_agent.handle_command(cmd))
            else:
                import time as _time
                _time.sleep(0.02)

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    try:
        pg.local_node_id = "node-local"
        remote_bundle_idx = next(b.bundle_index for b in pg.bundles if b.node_id == "node-remote")
        wg = RayWorkerGroup(
            role_name="llm",
            role_config={
                "_bundle_slices": [[remote_bundle_idx]],
                "_bundle_local_ids": [[[0, 1]]],
                "_layer": 0,
            },
            pg_info=pg,
            worker_class=ClassWithInitArgs(dict, k="v"),
            replica_idx=0,
            group_name="ep16_group",
        )
        workers = wg.get_workers()
        assert len(workers) == 1
        assert isinstance(workers[0], RemoteProcessRoleHandle)
        assert workers[0].is_alive() is True
        assert len(spawned) == 1
        cmd, env = spawned[0]
        assert "--spec-env" in cmd
        assert "OMNI_FLOW_ROLE_SPEC_B64" in env
        assert env["CUDA_VISIBLE_DEVICES"] == "0,1"

        terminate_actors(workers, timeout=5.0)
        assert workers[0].is_alive() is False
    finally:
        stop_flag = True
        t.join(timeout=2.0)


def test_allocate_gang_with_layers_filters_by_label_selector():
    scheduler = _FakeScheduler()
    agent_prefill = NodeAgent(
        scheduler,
        node_id="node-prefill",
        host_ip="10.0.0.10",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        labels={"omni_flow.role": "prefill"},
    )
    agent_decode = NodeAgent(
        scheduler,
        node_id="node-decode",
        host_ip="10.0.0.11",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        labels={"omni_flow.role": "decode"},
    )
    agent_prefill.step()
    agent_decode.step()
    leader = scheduler.current_leader()
    assert leader is not None

    decode_plan = allocate_gang_with_layers(
        scheduler,
        leader["leader_id"],
        leader["epoch"],
        allocation_id="pg_decode_0",
        group_name="decode_grp",
        nodes_needed=1,
        accelerators_per_node=2,
        cpu_microcores_per_node=2_000_000,
        accelerator_kind="GPU",
        layer_members=[],
        label_selector={"omni_flow.role": "decode"},
    )
    assert len(decode_plan["bundles"]) == 1
    assert decode_plan["bundles"][0]["node_id"] == "node-decode"
    assert decode_plan["bundles"][0]["host_ip"] == "10.0.0.11"

    prefill_plan = allocate_gang_with_layers(
        scheduler,
        leader["leader_id"],
        leader["epoch"],
        allocation_id="pg_prefill_0",
        group_name="prefill_grp",
        nodes_needed=1,
        accelerators_per_node=2,
        cpu_microcores_per_node=2_000_000,
        accelerator_kind="GPU",
        layer_members=[],
        label_selector={"omni_flow.role": "prefill"},
    )
    assert prefill_plan["bundles"][0]["node_id"] == "node-prefill"

    import pytest
    with pytest.raises(RuntimeError, match="label_selector"):
        allocate_gang_with_layers(
            scheduler,
            leader["leader_id"],
            leader["epoch"],
            allocation_id="pg_missing_0",
            group_name="missing_grp",
            nodes_needed=1,
            accelerators_per_node=1,
            cpu_microcores_per_node=1_000_000,
            accelerator_kind="GPU",
            layer_members=[],
            label_selector={"omni_flow.role": "nonexistent"},
        )


def test_allocate_gang_packs_multiple_bundles_onto_single_multi_gpu_node():
    scheduler = _FakeScheduler()
    agent_decode = NodeAgent(
        scheduler,
        node_id="node-decode",
        host_ip="10.0.0.11",
        cpu_microcores=16_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        labels={"omni_flow.role": "decode"},
    )
    agent_decode.step()
    leader = scheduler.current_leader()
    assert leader is not None

    packed = allocate_gang_with_layers(
        scheduler,
        leader["leader_id"],
        leader["epoch"],
        allocation_id="pg_p1d2_decode_0",
        group_name="decode_p1d2",
        nodes_needed=2,
        accelerators_per_node=1,
        cpu_microcores_per_node=2_000_000,
        accelerator_kind="GPU",
        layer_members=[],
        label_selector={"omni_flow.role": "decode"},
        placement_strategy="PACK",
    )
    assert [b["node_id"] for b in packed["bundles"]] == ["node-decode", "node-decode"]
    assert [b["accelerator_ids"] for b in packed["bundles"]] == [[0], [1]]


def test_cpu_only_role_hides_inherited_accelerators_and_drain_clamps_timeout(monkeypatch):
    import urllib.request

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    captured_envs: List[Dict[str, str]] = []
    drain_timeouts: List[float] = []

    class _FakePopen:
        pid = 12345
        def poll(self): return None

    scheduler = _FakeScheduler()
    agent = NodeAgent(
        scheduler,
        node_id="node-cpu-iso",
        host_ip="127.0.0.1",
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        spawn_fn=lambda _cmd, env: (captured_envs.append(dict(env)), _FakePopen())[1],
        drain_fn=lambda _tok, _to: None,
    )
    agent._start_process({
        "process_id": "cpu-only-entry",
        "allocation_id": "alloc-entry",
        "role": "entry",
        "executable": "python3",
        "args": [],
        "env": {},
        "accelerator_ids": [],
    })
    assert captured_envs[0]["CUDA_VISIBLE_DEVICES"] == ""
    assert "ASCEND_RT_VISIBLE_DEVICES" not in captured_envs[0]

    orig_drain = agent.graceful_drain
    def _recording_drain(reason: str = "http_drain", timeout_seconds: float = 25.0):
        drain_timeouts.append(timeout_seconds)
        return {"ok": True, "timeout": timeout_seconds}
    agent.graceful_drain = _recording_drain  # type: ignore[method-assign]

    port = agent.start_health_server("127.0.0.1", 0)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/drain?timeout=999999&reason=test",
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
        req_nan = urllib.request.Request(
            f"http://127.0.0.1:{port}/drain?timeout=nan&reason=test",
            method="POST",
        )
        with urllib.request.urlopen(req_nan, timeout=5) as resp:
            assert resp.status == 200
    finally:
        agent.stop_health_server()
        agent.graceful_drain = orig_drain  # type: ignore[method-assign]
    assert drain_timeouts == [300.0, 25.0]


def test_remote_handles_tolerate_transient_redis_failover_errors_in_is_alive():
    from omni_flow.deploy.launch.launch import RemoteMemoryManagerHandle
    from omni_flow.deploy.launch.worker import RemoteProcessRoleHandle

    class _FlakyScheduler:
        def __init__(self):
            self.mode = "raise"

        def live_nodes(self):
            if self.mode == "raise":
                raise RuntimeError("Redis: MasterNameNotFoundBySentinel")
            if self.mode == "absent":
                return [{"node_id": "other-node"}]
            return [{"node_id": "node-1"}]

        def get_node_processes(self, node_id):
            if self.mode == "raise":
                raise RuntimeError("Redis: MasterNameNotFoundBySentinel")
            if self.mode == "proc_dead":
                return [{"process_id": "proc-1", "alive": False, "healthy": False}]
            return [{"process_id": "proc-1", "alive": True, "healthy": True}]

    sched = _FlakyScheduler()
    mm = RemoteMemoryManagerHandle(
        scheduler=sched,
        node_id="node-1",
        actor_name="mm-1",
        mm_name="mm-1",
        owner_token="tok",
        leader_id="leader-1",
        epoch=1,
        redis_host="127.0.0.1",
        redis_port=6379,
        redis_db=0,
        redis_password=None,
    )
    role = RemoteProcessRoleHandle(
        scheduler=sched,
        node_id="node-1",
        process_id="proc-1",
        owner_token="tok",
        leader_id="leader-1",
        epoch=1,
        name="role-1",
    )

    # Transient Redis failover errors must NOT falsely mark healthy remote handles dead.
    assert mm.is_alive() is True
    assert role.is_alive() is True

    # Definitive node absence or dead process state MUST still report False.
    sched.mode = "absent"
    assert mm.is_alive() is False
    assert role.is_alive() is False

    sched.mode = "proc_dead"
    assert role.is_alive() is False


def test_node_agent_without_leader_election_does_not_steal_leader_lease():
    sched = _FakeScheduler()
    reconciler_lease = sched.try_acquire_or_renew_leader("launcher-reconciler", 10_000)
    assert reconciler_lease is not None
    worker = NodeAgent(
        sched,
        node_id="worker-only",
        host_ip="10.0.0.9",
        participate_leader_election=False,
    )
    worker.step()
    assert not worker.is_leader
    assert worker.leader_lease is None
    assert sched.leader == {"leader_id": "launcher-reconciler", "epoch": 1}
    # Even after the launcher lease expires (e.g. during Redis Sentinel failover),
    # a non-reconciling worker agent must NOT hijack leadership.
    sched.leader = None
    worker.step()
    assert not worker.is_leader
    assert sched.leader is None


def test_connect_cluster_scheduler_uses_explicit_sentinel_endpoints(monkeypatch):
    import json
    from omni_flow.deploy.launch import launch as launch_mod
    from omni_flow import control_flow as cf_mod

    captured = {}

    class _StubScheduler:
        def __init__(self, url: str, namespace: str):
            captured["url"] = url
            captured["namespace"] = namespace

        def try_acquire_or_renew_leader(self, leader_id: str, ttl_ms: int):
            return {"leader_id": leader_id, "epoch": 1}

    class _StubNative:
        ClusterScheduler = _StubScheduler

    monkeypatch.setattr(cf_mod, "native", lambda: _StubNative)
    monkeypatch.delenv("OMNI_FLOW_REDIS_CONNECTION", raising=False)
    _, _, epoch = launch_mod._connect_cluster_scheduler(
        redis_host="10.0.0.1",
        redis_port=16379,
        deployment_id="ha-ns",
        redis_service="svc-ha",
        redis_sentinels=["10.0.0.1:26389", "10.0.0.2:26389", "10.0.0.3:26389"],
        redis_sentinel_port=None,
    )
    assert epoch == 1
    assert captured["namespace"] == "ha-ns"
    parsed = json.loads(captured["url"])
    assert parsed["topology"] == "sentinel"
    assert parsed["service"] == "svc-ha"
    assert len(parsed["endpoints"]) == 3
    assert all(":26389" in ep for ep in parsed["endpoints"])


def test_probe_mm_socket_liveness_single_rpc_and_legacy_fallback(monkeypatch):
    import json
    import sys
    import types
    from omni_flow.deploy.launch.node_agent import probe_mm_socket_liveness

    calls = []

    class _FakeClient:
        def __init__(self, replies):
            self._replies = replies

        def call_json(self, payload):
            req = json.loads(payload)
            method = req["method"]
            calls.append(method)
            if method not in self._replies:
                raise RuntimeError(f"unknown variant `{method}`")
            return json.dumps(self._replies[method])

        def close(self):
            pass

    def _install(replies):
        mod = types.SimpleNamespace(Client=lambda _sock: _FakeClient(replies))
        monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", mod)

    _install({"liveness": {"healthy": True, "ready": True, "busy": True, "state": "busy"}})
    ok, detail = probe_mm_socket_liveness("/tmp/fake.sock")
    assert ok is True
    assert detail == "busy"
    assert calls == ["liveness"]

    calls.clear()
    _install({
        "liveness": {
            "healthy": False,
            "ready": False,
            "busy": True,
            "state": "stalled",
            "detail": "transfer scheduler stalled",
        }
    })
    ok, detail = probe_mm_socket_liveness("/tmp/fake.sock")
    assert ok is False
    assert "stalled" in detail
    assert calls == ["liveness"]

    calls.clear()
    _install({"health": {"ready": True}})
    ok, detail = probe_mm_socket_liveness("/tmp/fake.sock")
    assert ok is True
    assert calls == ["liveness", "health"]


def test_node_agent_resolves_health_endpoint_file_for_mm_and_role(tmp_path, monkeypatch):
    from pathlib import Path
    from omni_flow.deploy.launch.mm_runner import _write_health_endpoint_file as write_mm_ep
    from omni_flow.deploy.launch.role_runner import _write_health_endpoint_file as write_role_ep
    from omni_flow.deploy.launch.node_agent import NodeAgent

    scheduler = _FakeScheduler()
    spawned_envs = {}
    mm_healthy = [True]
    role_healthy = [True]
    mm_probed = []
    role_probed = []
    drained = []

    def _fake_spawn(cmd, env):
        role_name = env.get("TEST_PROC_NAME", "unknown")
        spawned_envs[role_name] = dict(env)
        return _FakePopen(pid=2000 + len(spawned_envs), cmd=cmd, env=env)

    agent = NodeAgent(
        scheduler,
        node_id="node-ep",
        host_ip="10.0.0.9",
        cpu_microcores=8_000_000,
        accelerator_kind="GPU",
        accelerator_ids=[0, 1],
        spawn_fn=_fake_spawn,
        drain_fn=lambda _tok, _t: None,
        mm_probe_fn=lambda ep, _t: (mm_probed.append(ep), (mm_healthy[0], "ok" if mm_healthy[0] else "mm hung"))[1],
        role_probe_fn=lambda ep, _t: (role_probed.append(ep), (role_healthy[0], "healthy" if role_healthy[0] else "role stalled"))[1],
        role_drain_fn=lambda ep, reason, _t: (drained.append((ep, reason)), True)[1],
        role_status_fn=lambda ep, _t: {"running_requests": 0, "busy": False},
    )
    agent.handle_command({
        "command_id": "cmd-mm",
        "epoch": 1,
        "kind": "start_process",
        "process_id": "mm-0",
        "allocation_id": "alloc-ep",
        "role": "memory_manager",
        "layer": 0,
        "executable": "python3",
        "args": [],
        "env": {"TEST_PROC_NAME": "mm"},
    })
    agent.handle_command({
        "command_id": "cmd-role",
        "epoch": 1,
        "kind": "start_process",
        "process_id": "prefill-0",
        "allocation_id": "alloc-ep",
        "role": "prefill",
        "layer": 0,
        "executable": "python3",
        "args": [],
        "env": {"TEST_PROC_NAME": "role"},
    })
    mm_ep_file = spawned_envs["mm"]["OMNI_FLOW_HEALTH_ENDPOINT_FILE"]
    role_ep_file = spawned_envs["role"]["OMNI_FLOW_HEALTH_ENDPOINT_FILE"]
    assert mm_ep_file and role_ep_file

    # Before ready, processes report process_alive without calling probes.
    assert agent.health_summary()["healthy"] is True
    assert mm_probed == [] and role_probed == []

    # Runners write endpoint files once ready.
    monkeypatch.setenv("OMNI_FLOW_HEALTH_ENDPOINT_FILE", mm_ep_file)
    write_mm_ep("/tmp/test-mm.sock")
    monkeypatch.setenv("OMNI_FLOW_HEALTH_ENDPOINT_FILE", role_ep_file)
    write_role_ep("10.0.0.9:19123")

    summary = agent.health_summary()
    assert summary["healthy"] is True
    assert mm_probed == ["/tmp/test-mm.sock"]
    assert role_probed == ["10.0.0.9:19123"]

    # MM hangs -> NodeAgent health_summary and published scheduler status immediately report unhealthy!
    mm_healthy[0] = False
    summary = agent.health_summary()
    assert summary["healthy"] is False
    agent._publish_process_statuses()
    mm_rec = [r for r in scheduler.get_node_processes("node-ep") if r["process_id"] == "mm-0"][0]
    assert mm_rec["healthy"] is False
    assert "mm hung" in mm_rec["health_detail"]

    # Graceful drain uses the resolved role endpoint too.
    agent._drain_local_roles_for_allocation("alloc-ep", reason="test", wait_timeout_s=1.0)
    assert ("10.0.0.9:19123", "test") in drained

    # Stopping processes cleans up temporary endpoint files.
    agent.stop_all_processes(timeout_seconds=2.0)
    assert not Path(mm_ep_file).exists()
    assert not Path(role_ep_file).exists()
