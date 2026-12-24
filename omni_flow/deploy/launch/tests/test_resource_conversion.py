from __future__ import annotations

import pytest

from omni_flow.deploy.launch.resource_conversion import (
    ManagedReplicaHandle,
    ResourceConversionExecutor,
)


class _FakeJournal:
    def __init__(self, operation, ack_ready=True):
        self._operation = operation
        self._ack_ready = ack_ready
        self.completed = None
        self.failed = None

    def active(self):
        return self._operation

    def drain_acknowledged(self, command):
        return self._ack_ready

    def complete(self, operation_id, completion):
        self.completed = (operation_id, completion)
        self._operation = None
        return {"version": 2, "instances": {m["identity"]["instance_id"]: m for m in completion["launched"]}}

    def record_failure(self, operation_id, message):
        self.failed = (operation_id, message)
        self._operation = None


class _FakeBackend:
    def __init__(self, fail_on_launch=False):
        self.events = []
        self.fail_on_launch = fail_on_launch

    def wait_instance_quiet(self, instance_id, operation_id, quiet_period_seconds, timeout_s):
        self.events.append(("quiet", instance_id, operation_id, quiet_period_seconds))

    def release_full_weights_and_kv(self, instance_id, handle):
        self.events.append(("release_weights_kv", instance_id))

    def terminate_and_reclaim_placement(self, instance_id, handle):
        self.events.append(("terminate_reclaim", instance_id))

    def launch_replacement(self, role, resources, scope):
        if self.fail_on_launch:
            raise RuntimeError("boom on launch")
        self.events.append(("launch", role, resources))
        inst_id = f"{role}-new-0"
        descriptor = {
            "scope": scope,
            "identity": {"instance_id": inst_id, "boot_id": "boot-new"},
            "role": role,
            "resources": resources,
        }
        handle = ManagedReplicaHandle(instance_id=inst_id, boot_id="boot-new", role=role)
        return descriptor, handle


def _sample_operation():
    scope = {"deployment_id": "dep", "resource_group": "grp"}
    gpu0 = {"quantities": {'["node-0","accelerator","GPU",0]': 1}}
    return {
        "operation_id": "conv-1",
        "plan": {
            "inventory_version": 1,
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [
                {"instance": {"instance_id": "prefill-0", "boot_id": "b0"}, "resources": gpu0}
            ],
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


def test_conversion_executes_full_release_before_launch_and_commits():
    journal = _FakeJournal(_sample_operation())
    backend = _FakeBackend()
    handles = {
        "prefill-0": ManagedReplicaHandle(instance_id="prefill-0", boot_id="b0", role="prefill")
    }
    executor = ResourceConversionExecutor(journal, backend, handles, poll_interval_s=0.05)
    result = executor.poll_once()
    assert result["version"] == 2
    assert backend.events == [
        ("quiet", "prefill-0", "conv-1", 0),
        ("release_weights_kv", "prefill-0"),
        ("terminate_reclaim", "prefill-0"),
        ("launch", "decode", {"quantities": {'["node-0","accelerator","GPU",0]': 1}}),
    ]
    assert "prefill-0" not in handles
    assert "decode-new-0" in handles
    assert journal.completed is not None
    assert journal.failed is None


def test_conversion_records_failure_without_claiming_completion():
    journal = _FakeJournal(_sample_operation())
    backend = _FakeBackend(fail_on_launch=True)
    handles = {
        "prefill-0": ManagedReplicaHandle(instance_id="prefill-0", boot_id="b0", role="prefill")
    }
    executor = ResourceConversionExecutor(journal, backend, handles, poll_interval_s=0.05)
    with pytest.raises(RuntimeError, match="boom on launch"):
        executor.poll_once()
    assert journal.completed is None
    assert journal.failed == ("conv-1", "boom on launch")


def test_conversion_keeps_reservation_after_physical_teardown_failure():
    recorded = []

    class _AwareJournal(_FakeJournal):
        def record_failure(self, operation_id, message, keep_reserved=False):
            recorded.append((operation_id, message, keep_reserved))
            self.failed = (operation_id, message)

    journal = _AwareJournal(_sample_operation())
    backend = _FakeBackend(fail_on_launch=True)
    handles = {
        "prefill-0": ManagedReplicaHandle(instance_id="prefill-0", boot_id="b0", role="prefill")
    }
    executor = ResourceConversionExecutor(journal, backend, handles, poll_interval_s=0.05)
    with pytest.raises(RuntimeError, match="boom on launch"):
        executor.poll_once()
    assert recorded == [("conv-1", "boom on launch", True)]


def test_node_agent_backend_waits_for_real_admission_quiet():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    polls = iter([
        {"running_requests": 2, "resource_receiver": {"operation_id": "conv-1", "admission_quiet": False}},
        {"running_requests": 0, "resource_receiver": {"operation_id": "conv-1", "admission_quiet": True}},
    ])
    seen = []

    def _probe(host, port, timeout_s):
        seen.append((host, port))
        return next(polls)

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="leader",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda *_: {},
        status_probe_fn=_probe,
    )
    handle = ManagedReplicaHandle(
        instance_id="10.0.0.1:9000",
        boot_id="b0",
        role="prefill",
        status_endpoint=("10.0.0.1", 9000),
    )
    backend.wait_instance_quiet("10.0.0.1:9000", "conv-1", 0, 5.0, handle=handle)
    assert seen == [("10.0.0.1", 9000), ("10.0.0.1", 9000)]


def test_build_resource_placement_binding_canonical_keys():
    from omni_flow.deploy.launch.worker import build_resource_placement_binding

    binding = build_resource_placement_binding(
        {"deployment_id": "dep-1", "resource_group": "default"},
        node_id="worker39",
        accelerator_kind="GPU",
        physical_device_ids=[1, 0],
        execution_group_id="llm:replica:0:0",
        execution_members=2,
        node_rank=1,
    )
    assert binding["scope"] == {"deployment_id": "dep-1", "resource_group": "default"}
    assert binding["execution_id"] == "llm:replica:0:0"
    assert binding["node_id"] == "worker39"
    assert binding["node_rank"] == 1
    assert binding["node_count"] == 2
    assert binding["cpu_per_node"] == 0.0
    assert binding["accelerator_kind"] == "GPU"
    assert binding["accelerator_ids"] == [0, 1]

    cpu_only = build_resource_placement_binding(
        {"deployment_id": "dep-1", "resource_group": "default"},
        node_id="worker17",
        accelerator_kind="GPU",
        physical_device_ids=[],
        cpu_microcores=2_000_000,
        execution_group_id="entry:replica:0:0",
    )
    assert cpu_only["accelerator_ids"] == []
    assert cpu_only["cpu_per_node"] == 2.0
    assert cpu_only["node_count"] == 1


def test_node_agent_backend_live_replacement_discovery_and_leader_refresh():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    dispatched = []
    retired_seen = []
    launched_seen = []

    class _FakeScheduler:
        def current_leader(self):
            return {"leader_id": "new-leader-39", "epoch": 7}

        def dispatch_command(self, leader_id, epoch, node_id, cmd):
            dispatched.append((leader_id, epoch, node_id, cmd))

        def get_receipt(self, cmd_id):
            return {"command_id": cmd_id, "ok": True, "pid": 43210}

    live_desc = {
        "scope": {"deployment_id": "dep-1", "resource_group": "default"},
        "identity": {"instance_id": "10.0.0.2:18888", "boot_id": "boot-new"},
        "role": "llm",
        "resources": {"quantities": {'["worker39","accelerator","GPU",0]': 1}},
        "exclusive_resources": ['["worker39","accelerator","GPU",0]'],
    }

    backend = NodeAgentConversionBackend(
        scheduler=_FakeScheduler(),
        leader_id="old-leader-17",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda role, res, scope: {
            "node_id": "worker39",
            "process_id": "conv_llm_worker39_abcd",
            "allocation_id": "shared-alloc",
            "owns_allocation": False,
            "executable": "/usr/bin/python3",
            "args": ["-m", "omni_flow.deploy.launch.role_runner", "--spec-env"],
            "env": {"OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok-new"},
            "accelerator_ids": [0],
            "ready_redis_key": "omni:launch:role_ready:conv_llm_worker39_abcd",
        },
        status_probe_fn=lambda host, port, timeout_s: {
            "ready": True,
            "instance_id": f"{host}:{port}",
            "boot_id": "boot-new",
            "resource_descriptor": live_desc,
        },
        on_retire_handle=lambda h: retired_seen.append(h.instance_id),
        on_launched_handle=lambda r, h: launched_seen.append((r, h.instance_id, h.placement_group)),
    )
    backend._wait_ready_redis_payload = lambda key, timeout_s: {
        "ready": True,
        "pid": 43210,
        "status_endpoint": ["10.0.0.2", 18888],
    }

    desc, new_handle = backend.launch_replacement(
        "llm",
        {"quantities": {'["worker39","accelerator","GPU",0]': 1}},
        {"deployment_id": "dep-1", "resource_group": "default"},
    )
    assert desc == live_desc
    assert dispatched[0][0] == "new-leader-39"
    assert dispatched[0][1] == 7
    assert new_handle.instance_id == "10.0.0.2:18888"
    assert new_handle.placement_group is None
    assert new_handle.raw_actor is not None
    assert launched_seen == [("llm", "10.0.0.2:18888", None)]

    backend.terminate_and_reclaim_placement("10.0.0.2:18888", new_handle)
    assert retired_seen == ["10.0.0.2:18888"]
    assert dispatched[1][0] == "new-leader-39"
    assert dispatched[1][1] == 7


def test_redis_ha_topology_evaluation():
    import json
    from omni_flow.utils.redis_management.deployment import evaluate_ha_topology

    direct = evaluate_ha_topology("redis://127.0.0.1:6379/0")
    assert direct["auto_failover_ready"] is False
    assert direct["status"] == "single_point"

    two_nodes = evaluate_ha_topology(json.dumps({
        "topology": "sentinel",
        "endpoints": ["redis://10.0.0.1:26379/0", "redis://10.0.0.2:26379/0"],
        "service": "omni",
    }))
    assert two_nodes["auto_failover_ready"] is False
    assert two_nodes["status"] == "degraded_insufficient_quorum"

    three_nodes = evaluate_ha_topology(json.dumps({
        "topology": "sentinel",
        "endpoints": [
            "redis://10.0.0.1:26379/0",
            "redis://10.0.0.2:26379/0",
            "redis://10.0.0.3:26379/0",
        ],
        "service": "omni",
    }))
    assert three_nodes["auto_failover_ready"] is True
    assert three_nodes["status"] == "ha_ready"


def test_group_restart_monitor_mm_detach_attach_prevents_false_restart():
    import importlib
    from types import SimpleNamespace

    launch_mod = importlib.import_module("omni_flow.deploy.launch.launch")
    restarted = []
    old_mm = SimpleNamespace(ping=lambda: False)
    new_mm = SimpleNamespace(ping=lambda: True)

    monitor = launch_mod.GroupRestartMonitor(
        group_name="g0",
        mm_actors=[old_mm],
        role_actors=[],
        restart_group_fn=lambda *_: restarted.append("group"),
        restart_roles_fn=lambda *_: restarted.append("roles"),
        failure_threshold=1,
        failure_window=0.01,
    )
    assert monitor.detach_mm_actor(old_mm) is True
    assert monitor.detach_mm_actor(old_mm) is False
    assert monitor._is_mm_alive() is True
    monitor.attach_mm_actor(new_mm)
    assert monitor._is_mm_alive() is True
    assert restarted == []


def test_executor_calls_prepare_nodes_between_retire_and_launch():
    events = []
    scope = {"deployment_id": "dep-1", "resource_group": "default"}
    inventory = {
        "scope": scope,
        "version": 1,
        "instances": {
            "old-1": {
                "identity": {"instance_id": "old-1", "boot_id": "b0"},
                "role": "llm_prefill",
                "resources": {"quantities": {'["w1","accelerator","GPU",0]': 1, '["w1","accelerator","GPU",1]': 1}},
            }
        },
    }

    class _Journal:
        def drain_acknowledged(self, command):
            events.append(("drain_ack", command["target"]["instance_id"]))
            return True

        def complete(self, op_id, completion):
            events.append("complete")
            return {"operation_id": op_id, "status": "completed", **completion}

        def record_failure(self, *args, **kwargs):
            events.append(("fail", args))

    class _Backend:
        def wait_instance_quiet(self, instance_id, op_id, quiet_seconds, timeout_s, handle=None):
            events.append(("quiet", instance_id))

        def release_full_weights_and_kv(self, instance_id, handle):
            events.append(("release", instance_id))

        def terminate_and_reclaim_placement(self, instance_id, handle):
            events.append(("terminate", instance_id))

        def prepare_nodes_for_replacement(self, plan, inventory):
            events.append("prepare_nodes")

        def launch_replacement(self, role, resources, scope):
            events.append(("launch", role))
            desc = {
                "scope": scope,
                "identity": {"instance_id": f"new-{len(events)}", "boot_id": f"b-{len(events)}"},
                "role": role,
                "resources": resources,
                "exclusive_resources": list(resources.get("quantities", {}).keys()),
            }
            return desc, ManagedReplicaHandle(
                instance_id=desc["identity"]["instance_id"],
                boot_id=desc["identity"]["boot_id"],
                role=role,
            )

    executor = ResourceConversionExecutor(
        journal=_Journal(),
        backend=_Backend(),
        handles={"old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b0", role="llm_prefill")},
    )
    op = {
        "operation_id": "op-cross-tp",
        "inventory": inventory,
        "plan": {
            "inventory_version": 1,
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [{
                "instance": {"instance_id": "old-1", "boot_id": "b0"},
                "resources": {"quantities": {'["w1","accelerator","GPU",0]': 1, '["w1","accelerator","GPU",1]': 1}},
            }],
            "add": [
                {"role": "llm", "resources": {"quantities": {'["w1","accelerator","GPU",0]': 1}}},
                {"role": "llm", "resources": {"quantities": {'["w1","accelerator","GPU",1]': 1}}},
            ],
        },
    }
    result = executor.execute_operation(op)
    assert result["status"] == "completed"
    assert events.index(("terminate", "old-1")) < events.index("prepare_nodes") < events.index(("launch", "llm"))
    assert events[-1] == "complete"


def test_remote_mm_handle_ignores_stale_owner_token(monkeypatch):
    import importlib
    import json

    launch_mod = importlib.import_module("omni_flow.deploy.launch.launch")
    deploy_mod = importlib.import_module("omni_flow.utils.redis_management.deployment")
    payloads = [
        json.dumps({"owner_token": "old-dead-tok", "port": 11111, "ipc_path": "/tmp/stale.sock", "pid": 1}).encode(),
        json.dumps({"owner_token": "fresh-tok", "port": 22222, "ipc_path": "/tmp/fresh.sock", "pid": 2}).encode(),
    ]

    class _FakeRedis:
        def get(self, _key):
            return payloads.pop(0) if len(payloads) > 1 else payloads[0]

        def close(self):
            pass

    monkeypatch.setattr(deploy_mod, "connect_primary_client", lambda *a, **kw: _FakeRedis())
    handle = launch_mod.RemoteMemoryManagerHandle(
        actor_name="mm_actor_test",
        mm_name="mm_test",
        node_id="w1",
        owner_token="fresh-tok",
        scheduler=None,
        leader_id="l1",
        epoch=1,
        redis_host="127.0.0.1",
        redis_port=6379,
        redis_db=0,
        redis_password=None,
        redis_connection="redis://127.0.0.1:6379/0",
    )
    port, ipc_path = handle.get_mm_info(timeout=5.0)
    assert port == 22222
    assert ipc_path == "/tmp/fresh.sock"
    assert handle.get_pid() == 2


def test_build_resource_placement_binding_unwraps_enum_kind():
    from enum import Enum
    from omni_flow.deploy.launch.worker import build_resource_placement_binding

    class _Kind(Enum):
        GPU = "GPU"

    binding = build_resource_placement_binding(
        {"deployment_id": "dep-1", "resource_group": "default"},
        node_id="worker17",
        accelerator_kind=_Kind.GPU,
        physical_device_ids=[1, 0, 1],
        execution_group_id="llm:replica:0:0",
        execution_members=1,
        node_rank=0,
    )
    assert binding["accelerator_kind"] == "GPU"
    assert binding["accelerator_ids"] == [0, 1]
    assert binding["node_id"] == "worker17"
    assert binding["scope"] == {"deployment_id": "dep-1", "resource_group": "default"}


def test_query_role_status_calls_native_rpc(monkeypatch):
    from omni_flow.control_flow.sdk import transport_zmq

    calls = []

    class _FakeNative:
        def native_rpc_call(self, endpoint, route, payload, timeout_ms):
            calls.append((endpoint, route, payload, timeout_ms))
            return {"ready": True, "healthy": True}

    monkeypatch.setattr(transport_zmq, "native", lambda: _FakeNative())
    resp = transport_zmq.query_role_status("10.0.0.2", 18888, timeout=2.5)
    assert resp == {"ready": True, "healthy": True}
    assert calls == [("tcp://10.0.0.2:18888", transport_zmq.ROUTE_STATUS, {}, 2500)]


def test_node_agent_backend_forwards_prepare_nodes_return_value_and_rebinds_companions():
    from omni_flow.deploy.launch.resource_conversion import (
        ManagedReplicaHandle,
        NodeAgentConversionBackend,
        ResourceConversionExecutor,
    )

    rebound_calls = []

    def _prepare(plan, inventory):
        return {
            "relaunch_companions": [
                {"old_instance_id": "entry-0", "role": "entry", "resources": {"quantities": {}}, "node_id": "n0"}
            ],
            "retired_companions": {"entry-0": {"role": "entry"}},
        }

    def _rebind(specs, retired, scope, handles, journal):
        rebound_calls.append((specs, retired, scope))

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="leader",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda r, res, sc: {},
        on_prepare_nodes_for_replacement=_prepare,
        on_rebind_recycled_companions=_rebind,
    )
    prepared = backend.prepare_nodes_for_replacement({}, {})
    assert isinstance(prepared, dict)
    assert len(prepared["relaunch_companions"]) == 1

    class _FakeJournal:
        def __init__(self):
            self.completed = None

        def record_drain_ack(self, cmd):
            return {"acknowledged": True}

        def complete(self, op_id, payload):
            self.completed = (op_id, payload)
            return {"version": 2}

    backend.wait_instance_quiet = lambda inst_id, op_id, quiet, timeout, handle=None: None
    backend.release_full_weights_and_kv = lambda inst_id, h: None
    backend.terminate_and_reclaim_placement = lambda inst_id, h: None
    backend.launch_replacement = lambda role, res, sc: (
        {"identity": {"instance_id": "new-1", "boot_id": "b-new"}},
        ManagedReplicaHandle(instance_id="new-1", boot_id="b-new", role=role),
    )

    journal = _FakeJournal()
    executor = ResourceConversionExecutor(
        journal=journal,
        backend=backend,
        handles={"old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b-old", role="llm_prefill")},
    )
    executor._wait_drain_ack = lambda cmd: None
    op = {
        "operation_id": "op-1",
        "inventory": {
            "scope": {"deployment_id": "d", "resource_group": "g"},
            "instances": {"old-1": {"role": "llm_prefill"}},
        },
        "plan": {
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [{"instance": {"instance_id": "old-1", "boot_id": "b-old"}, "resources": {}}],
            "add": [{"role": "llm", "resources": {}}],
        },
    }
    executor.execute_operation(op)
    assert len(rebound_calls) == 1
    assert rebound_calls[0][0][0]["role"] == "entry"


def test_executor_waits_for_all_removals_quiet_before_any_teardown():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    events = []

    class _FakeJournal:
        def record_drain_ack(self, cmd):
            return {"acknowledged": True}

        def record_failure(self, *args, **kwargs):
            events.append(("record_failure", args, kwargs))

        def complete(self, op_id, payload):
            events.append(("complete", op_id))
            return {"version": 2}

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="leader",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda r, res, sc: {},
    )

    def _wait_quiet(inst_id, op_id, quiet, timeout, handle=None):
        events.append(("wait_quiet", inst_id))
        if inst_id == "old-2":
            raise RuntimeError("second instance drain failed")

    backend.wait_instance_quiet = _wait_quiet
    backend.release_full_weights_and_kv = lambda inst_id, h: events.append(("release", inst_id))
    backend.terminate_and_reclaim_placement = lambda inst_id, h: events.append(("terminate", inst_id))

    executor = ResourceConversionExecutor(
        journal=_FakeJournal(),
        backend=backend,
        handles={
            "old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b1", role="llm_prefill"),
            "old-2": ManagedReplicaHandle(instance_id="old-2", boot_id="b2", role="llm_prefill"),
        },
    )
    executor._wait_drain_ack = lambda cmd: None
    op = {
        "operation_id": "op-all-quiet",
        "inventory": {
            "scope": {"deployment_id": "d", "resource_group": "g"},
            "instances": {
                "old-1": {"role": "llm_prefill"},
                "old-2": {"role": "llm_prefill"},
            },
        },
        "plan": {
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [
                {"instance": {"instance_id": "old-1", "boot_id": "b1"}, "resources": {}},
                {"instance": {"instance_id": "old-2", "boot_id": "b2"}, "resources": {}},
            ],
            "add": [{"role": "llm", "resources": {}}],
        },
    }
    with pytest.raises(RuntimeError, match="second instance drain failed"):
        executor.execute_operation(op)
    assert ("wait_quiet", "old-1") in events
    assert ("wait_quiet", "old-2") in events
    assert not any(ev[0] in ("release", "terminate") for ev in events), events


def test_executor_rolls_back_partial_phase3_replacements_on_launch_failure():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    terminated = []
    launch_attempts = []

    class _FakeJournal:
        def record_drain_ack(self, cmd):
            return {"acknowledged": True}

        def record_failure(self, *args, **kwargs):
            pass

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="leader",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda r, res, sc: {},
    )
    backend.wait_instance_quiet = lambda inst_id, op_id, quiet, timeout, handle=None: None
    backend.release_full_weights_and_kv = lambda inst_id, h: None
    backend.terminate_and_reclaim_placement = lambda inst_id, h: terminated.append(inst_id)

    def _launch(role, res, sc):
        idx = len(launch_attempts)
        launch_attempts.append(role)
        if idx == 1:
            raise RuntimeError("second replacement OOM")
        return (
            {"identity": {"instance_id": f"new-{idx}", "boot_id": f"bn-{idx}"}},
            ManagedReplicaHandle(instance_id=f"new-{idx}", boot_id=f"bn-{idx}", role=role),
        )

    backend.launch_replacement = _launch
    executor = ResourceConversionExecutor(
        journal=_FakeJournal(),
        backend=backend,
        handles={"old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b1", role="llm_prefill")},
    )
    executor._wait_drain_ack = lambda cmd: None
    op = {
        "operation_id": "op-rollback",
        "inventory": {
            "scope": {"deployment_id": "d", "resource_group": "g"},
            "instances": {"old-1": {"role": "llm_prefill"}},
        },
        "plan": {
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [{"instance": {"instance_id": "old-1", "boot_id": "b1"}, "resources": {}}],
            "add": [
                {"role": "llm", "resources": {}},
                {"role": "llm", "resources": {}},
            ],
        },
    }
    with pytest.raises(RuntimeError, match="second replacement OOM"):
        executor.execute_operation(op)
    assert "old-1" in terminated
    assert "new-0" in terminated, f"partial Phase 3 replacement must be rolled back: {terminated}"


def test_worker_handles_expose_node_id_and_fail_fast_on_startup_error():
    from omni_flow.deploy.launch.worker import (
        ProcessRoleHandle,
        RemoteProcessRoleHandle,
        WorkerGroup,
        WorkerStartupError,
    )

    local_h = ProcessRoleHandle(name="r0", node_id="node-local", owner_token="tok-1")
    remote_h = RemoteProcessRoleHandle(
        name="r1",
        node_id="node-remote",
        owner_token="tok-2",
        process_id="p1",
        scheduler=None,
        leader_id="l0",
        epoch=1,
    )
    assert local_h.node_id == "node-local"
    assert remote_h.node_id == "node-remote"

    class _CrashingWorker:
        name = "crash-worker"
        _popen = None

        def is_ready(self):
            raise WorkerStartupError("remote cuda init failed")

    launcher = object.__new__(WorkerGroup)
    launcher._workers = [_CrashingWorker()]
    with pytest.raises(WorkerStartupError, match="remote cuda init failed"):
        launcher.block_until_all_workers_alive(timeout=10)


def test_node_agent_stop_fences_both_tokens_and_start_replaces_duplicate():
    from omni_flow.deploy.launch.node_agent import NodeAgent, OWNER_ENV

    drained_tokens = []
    spawned = []

    class _FakePopen:
        def __init__(self, pid):
            self.pid = pid
            self.terminated = False
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = 0

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    def _fake_spawn(cmd, env):
        p = _FakePopen(1000 + len(spawned))
        spawned.append((p, env))
        return p

    agent = NodeAgent(
        scheduler=None,
        node_id="n0",
        host_ip="127.0.0.1",
        spawn_fn=_fake_spawn,
        drain_fn=lambda tok, _timeout: drained_tokens.append(tok),
    )
    agent._start_process({
        "process_id": "dup-proc",
        "allocation_id": "alloc-0",
        "role": "llm",
        "executable": "python3",
        "args": ["-c", "pass"],
        "env": {OWNER_ENV: "tok-old"},
    })
    first_popen = spawned[0][0]
    # Starting the same process_id again must stop the first incarnation cleanly.
    agent._start_process({
        "process_id": "dup-proc",
        "allocation_id": "alloc-0",
        "role": "llm",
        "executable": "python3",
        "args": ["-c", "pass"],
        "env": {OWNER_ENV: "tok-new"},
    })
    assert first_popen.terminated is True
    assert "tok-old" in drained_tokens

    # Stopping with a rotated token must drain BOTH managed.owner_token and caller token.
    drained_tokens.clear()
    agent._stop_process("dup-proc", "tok-rotated", 5.0)
    assert set(drained_tokens) == {"tok-new", "tok-rotated"}


def test_cpu_affinity_config_rejects_unknown_fields_and_python_cache_route_handles_spans():
    from pydantic import ValidationError
    from omni_flow.deploy.launch.config import CpuAffinityConfig
    from omni_flow.compute_flow.entry.cache_route import build_sequence_hash_ids

    with pytest.raises(ValidationError):
        CpuAffinityConfig(enabled=True, unexpected_typo_field=1)

    # Literal pad token 99 at index 0, adjacent images at [1..3] and [3..5].
    seq = build_sequence_hash_ids(
        full_text_ids=[99, 99, 99, 99, 99, 7],
        pad_token_id=99,
        modality_hash_ids=[1001, 2002],
        modality_token_lens=[2, 2],
        modality_offsets=[1, 3],
        modality_source_lengths=[2, 2],
    )
    assert seq[0] == 99
    assert seq[1] == ((1001 ^ (0 * 2654435761)) & 0x7FFFFFFF)
    assert seq[2] == ((1001 ^ (1 * 2654435761)) & 0x7FFFFFFF)
    assert seq[3] == ((2002 ^ (0 * 2654435761)) & 0x7FFFFFFF)
    assert seq[4] == ((2002 ^ (1 * 2654435761)) & 0x7FFFFFFF)
    assert seq[5] == 7


def test_node_agent_orphan_reconcile_skips_synthetic_debounces_and_guards_empty_leader():
    from omni_flow.deploy.launch.node_agent import NodeAgent, OWNER_ENV

    state = {"allocs": {}, "leader": None}
    spawned = {}

    class _FakeSched:
        def list_allocations(self):
            return dict(state["allocs"])

        def current_leader(self):
            return state["leader"]

    class _FakePopen:
        def __init__(self, pid):
            self.pid = pid
            self.terminated = False
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = 0

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    def _spawn(cmd, env):
        p = _FakePopen(2000 + len(spawned))
        spawned[env[OWNER_ENV]] = p
        return p

    agent = NodeAgent(
        scheduler=_FakeSched(),
        node_id="n0",
        host_ip="127.0.0.1",
        spawn_fn=_spawn,
        drain_fn=lambda _tok, _t: None,
    )
    agent._start_process({
        "process_id": "conv-role",
        "allocation_id": "conv-alloc-1234",
        "role": "llm",
        "executable": "python3",
        "args": [],
        "env": {OWNER_ENV: "tok-conv"},
    })
    agent._start_process({
        "process_id": "gang-role",
        "allocation_id": "pg_real_0",
        "role": "llm",
        "executable": "python3",
        "args": [],
        "env": {OWNER_ENV: "tok-gang"},
    })
    # 1. Empty allocations + no active leader (Redis restart/failover) must NOT evict.
    assert agent.reconcile_orphaned_allocations(min_consecutive_misses=2) == []
    assert not spawned["tok-gang"].terminated
    assert not spawned["tok-conv"].terminated

    # 2. Leader present: first miss debounces, second miss evicts ONLY gang-role (never conv-alloc-*).
    state["leader"] = {"leader_id": "leader-0", "epoch": 1}
    assert agent.reconcile_orphaned_allocations(min_consecutive_misses=2) == []
    assert not spawned["tok-gang"].terminated
    assert agent.reconcile_orphaned_allocations(min_consecutive_misses=2) == ["pg_real_0"]
    assert spawned["tok-gang"].terminated is True
    assert spawned["tok-conv"].terminated is False


def test_launch_replacement_terminates_half_started_process_on_readiness_failure():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    dispatched = []

    class _FakeSched:
        def dispatch_command(self, leader_id, epoch, node_id, cmd):
            dispatched.append((node_id, cmd))

        def get_receipt(self, cmd_id):
            return {"command_id": cmd_id, "ok": True, "pid": 4321}

    backend = NodeAgentConversionBackend(
        scheduler=_FakeSched(),
        leader_id="leader-0",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda r, res, sc: {
            "node_id": "node-1",
            "process_id": "conv_llm_half",
            "allocation_id": "pg_0",
            "executable": "python3",
            "args": [],
            "env": {"OMNI_FLOW_DEPLOY_PROCESS_OWNER": "tok-half"},
            "ready_redis_key": "omni:launch:role_ready:conv_llm_half",
        },
        ready_timeout_s=1.0,
    )
    backend._wait_ready_redis_payload = lambda key, timeout: (_ for _ in ()).throw(
        TimeoutError("readiness timed out")
    )
    with pytest.raises(TimeoutError, match="readiness timed out"):
        backend.launch_replacement("llm", {}, {"deployment_id": "d", "resource_group": "g"})
    kinds = [cmd["kind"] for _, cmd in dispatched]
    assert kinds == ["start_process", "stop_process"], dispatched
    assert dispatched[1][1]["process_id"] == "conv_llm_half"


def test_executor_invokes_post_failure_reconcile_only_after_physical_mutation():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    reconcile_calls = []

    class _FakeJournal:
        def record_drain_ack(self, cmd):
            return {"acknowledged": True}

        def record_failure(self, *args, **kwargs):
            pass

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="l",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda r, res, sc: {},
    )
    backend.wait_instance_quiet = lambda inst_id, op_id, quiet, timeout, handle=None: None
    backend.release_full_weights_and_kv = lambda inst_id, h: None
    backend.terminate_and_reclaim_placement = lambda inst_id, h: None
    backend.launch_replacement = lambda role, res, sc: (_ for _ in ()).throw(RuntimeError("oom"))
    executor = ResourceConversionExecutor(
        journal=_FakeJournal(),
        backend=backend,
        handles={"old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b1", role="llm")},
        on_post_failure_reconcile=lambda: reconcile_calls.append("reconciled"),
    )
    executor._wait_drain_ack = lambda cmd: None
    op = {
        "operation_id": "op-rec",
        "inventory": {"scope": {"deployment_id": "d", "resource_group": "g"}, "instances": {"old-1": {"role": "llm"}}},
        "plan": {
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [{"instance": {"instance_id": "old-1", "boot_id": "b1"}, "resources": {}}],
            "add": [{"role": "llm", "resources": {}}],
        },
    }
    with pytest.raises(RuntimeError, match="oom"):
        executor.execute_operation(op)
    assert reconcile_calls == ["reconciled"]


def test_npu_accelerator_probe_visibility_env_and_numa_discovery(monkeypatch):
    import subprocess as _sub
    from omni_flow.deploy.launch.node_agent import NodeAgent, _probe_local_accelerators
    from omni_flow.utils import cpu_affinity

    monkeypatch.delenv("OMNI_FLOW_ACCELERATOR_KIND", raising=False)
    monkeypatch.delenv("OMNI_FLOW_ACCELERATOR_IDS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,2")
    assert _probe_local_accelerators() == ("NPU", [0, 2])

    captured_envs = []

    class _FakePopen:
        pid = 999
        def poll(self): return None

    agent = NodeAgent(
        scheduler=None,
        node_id="npu-node-0",
        host_ip="10.0.0.1",
        accelerator_kind="NPU",
        accelerator_ids=[0, 1, 2, 3],
        spawn_fn=lambda cmd, env: (captured_envs.append(dict(env)), _FakePopen())[1],
        drain_fn=lambda _t, _to: None,
    )
    agent._start_process({
        "process_id": "npu-role-0",
        "allocation_id": "pg_npu_0",
        "role": "llm",
        "executable": "python3",
        "args": [],
        "env": {},
        "accelerator_ids": [1, 3],
    })
    assert captured_envs[0]["ASCEND_RT_VISIBLE_DEVICES"] == "1,3"
    assert captured_envs[0]["ASCEND_VISIBLE_DEVICES"] == "1,3"
    assert "CUDA_VISIBLE_DEVICES" not in captured_envs[0]

    monkeypatch.setattr(
        _sub,
        "run",
        lambda *a, **kw: type("R", (), {"stdout": "PCIe Bus Info : 0000:c1:00.0\n"})(),
    )
    monkeypatch.setattr(cpu_affinity, "_read_text", lambda p: "1")
    assert cpu_affinity.discover_accelerator_numa_nodes([0], accelerator_kind="NPU") == {0: 1}


def test_conversion_executor_runs_multi_instance_phases_in_parallel_and_rolls_back_siblings():
    import threading
    import time
    from omni_flow.deploy.launch.resource_conversion import (
        ManagedReplicaHandle,
        ResourceConversionExecutor,
    )

    class _Journal:
        def __init__(self):
            self.completed = None
            self.failed = None

        def active(self):
            return None

        def drain_acknowledged(self, command):
            return True

        def complete(self, op_id, completion):
            self.completed = (op_id, completion)
            return {"ok": True}

        def record_failure(self, op_id, message, keep_reserved=False):
            self.failed = (op_id, message, keep_reserved)

    class _ParallelBackend:
        def __init__(self, fail_second_launch=False):
            self.fail_second_launch = fail_second_launch
            self.lock = threading.Lock()
            self.active_teardowns = 0
            self.max_teardowns = 0
            self.active_launches = 0
            self.max_launches = 0
            self.rolled_back = []

        def wait_instance_quiet(self, instance_id, op_id, quiet_s, timeout_s, handle=None):
            time.sleep(0.05)

        def release_full_weights_and_kv(self, instance_id, handle):
            pass

        def terminate_and_reclaim_placement(self, instance_id, handle):
            with self.lock:
                self.active_teardowns += 1
                self.max_teardowns = max(self.max_teardowns, self.active_teardowns)
                if instance_id.startswith("new-"):
                    self.rolled_back.append(instance_id)
            time.sleep(0.08)
            with self.lock:
                self.active_teardowns -= 1

        def launch_replacement(self, role, resources, scope):
            with self.lock:
                self.active_launches += 1
                self.max_launches = max(self.max_launches, self.active_launches)
            time.sleep(0.08)
            with self.lock:
                self.active_launches -= 1
            if self.fail_second_launch and role == "llm_fail":
                raise RuntimeError("boom")
            inst_id = f"new-{role}-{resources['gpu']}"
            return (
                {"identity": {"instance_id": inst_id, "boot_id": "b-new"}, "role": role},
                ManagedReplicaHandle(instance_id=inst_id, boot_id="b-new", role=role),
            )

    scope = {"deployment_id": "d", "resource_group": "g"}
    journal = _Journal()
    backend = _ParallelBackend(fail_second_launch=False)
    handles = {
        "old-0": ManagedReplicaHandle(instance_id="old-0", boot_id="b0", role="llm_prefill"),
        "old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b1", role="llm_prefill_long"),
    }
    executor = ResourceConversionExecutor(journal=journal, backend=backend, handles=handles)
    op = {
        "operation_id": "op-par-ok",
        "inventory": {
            "scope": scope,
            "instances": {
                "old-0": {"role": "llm_prefill"},
                "old-1": {"role": "llm_prefill_long"},
            },
        },
        "plan": {
            "drain_policy": {"quiet_period_seconds": 0},
            "remove": [
                {"instance": {"instance_id": "old-0", "boot_id": "b0"}, "resources": {"gpu": 0}},
                {"instance": {"instance_id": "old-1", "boot_id": "b1"}, "resources": {"gpu": 1}},
            ],
            "add": [
                {"role": "llm", "resources": {"gpu": 0}},
                {"role": "llm", "resources": {"gpu": 1}},
            ],
        },
    }
    executor.execute_operation(op)
    assert backend.max_teardowns == 2
    assert backend.max_launches == 2
    assert [item["identity"]["instance_id"] for item in journal.completed[1]["launched"]] == [
        "new-llm-0",
        "new-llm-1",
    ]

    # Partial failure in parallel Phase 3 must still roll back the sibling that succeeded.
    journal_fail = _Journal()
    backend_fail = _ParallelBackend(fail_second_launch=True)
    handles_fail = {
        "old-0": ManagedReplicaHandle(instance_id="old-0", boot_id="b0", role="llm_prefill"),
        "old-1": ManagedReplicaHandle(instance_id="old-1", boot_id="b1", role="llm_prefill_long"),
    }
    executor_fail = ResourceConversionExecutor(
        journal=journal_fail, backend=backend_fail, handles=handles_fail
    )
    op_fail = {
        **op,
        "operation_id": "op-par-fail",
        "plan": {
            **op["plan"],
            "add": [
                {"role": "llm_ok", "resources": {"gpu": 0}},
                {"role": "llm_fail", "resources": {"gpu": 1}},
            ],
        },
    }
    with pytest.raises(RuntimeError, match="boom"):
        executor_fail.execute_operation(op_fail)
    assert backend_fail.rolled_back == ["new-llm_ok-0"]
    assert "new-llm_ok-0" not in handles_fail


def test_conversion_executor_supports_force_teardown_and_pre_teardown_abort():
    from omni_flow.deploy.launch.resource_conversion import OperationAbortedError

    class _ControlJournal:
        def __init__(self, control_action: str, ack_drain: bool = True):
            self.control_action = control_action
            self.ack_drain = ack_drain
            self.phases = []
            self.completed = None
            self.failures = []

        def drain_acknowledged(self, _cmd):
            return self.ack_drain

        def set_operation_phase(self, _op_id, phase):
            self.phases.append(phase["phase"])

        def operation_control(self, _op_id):
            return {"action": self.control_action}

        def complete(self, op_id, completion):
            self.completed = (op_id, completion)
            return {"completed": op_id}

        def record_failure(self, op_id, message, keep_reserved=False):
            self.failures.append((op_id, message, keep_reserved))

    class _MinimalBackend:
        def __init__(self, *, allow_normal_quiet: bool = False):
            self.torn_down = []
            self.launched = []
            self.allow_normal_quiet = allow_normal_quiet

        def wait_instance_quiet(self, inst_id, op_id, quiet_s, timeout_s, handle=None, control_check=None):
            act = control_check() if callable(control_check) else None
            if act == "abort":
                raise OperationAbortedError("aborted")
            if act == "force_teardown":
                return
            if self.allow_normal_quiet:
                return
            raise AssertionError("should not wait 300s when control action is set")

        def release_full_weights_and_kv(self, _inst_id, _handle):
            pass

        def terminate_and_reclaim_placement(self, inst_id, _handle):
            self.torn_down.append(inst_id)

        def launch_replacement(self, role, resources, scope):
            inst_id = f"new-{role}-0"
            self.launched.append(inst_id)
            return (
                {"scope": scope, "identity": {"instance_id": inst_id, "boot_id": "nb0"}, "role": role, "resources": resources},
                ManagedReplicaHandle(instance_id=inst_id, boot_id="nb0", role=role),
            )

    op = {
        "operation_id": "op-ctrl-1",
        "plan": {
            "remove": [{"instance": {"instance_id": "old-0", "boot_id": "b0"}}],
            "add": [{"role": "llm_prefill", "resources": {"gpu": 0}}],
            "drain_policy": {"quiet_period_seconds": 300},
        },
        "inventory": {
            "scope": {"deployment_id": "dep", "resource_group": "default"},
            "instances": {"old-0": {"role": "llm"}},
        },
    }

    # 1. force_teardown skips drain ack & 300s quiet wait and completes full teardown + launch.
    j_force = _ControlJournal("force_teardown", ack_drain=False)
    b_force = _MinimalBackend()
    h_force = {"old-0": ManagedReplicaHandle(instance_id="old-0", boot_id="b0", role="llm")}
    ResourceConversionExecutor(journal=j_force, backend=b_force, handles=h_force).execute_operation(op)
    assert b_force.torn_down == ["old-0"]
    assert b_force.launched == ["new-llm_prefill-0"]
    assert j_force.completed is not None
    assert j_force.phases == ["draining_wait", "tearing_down", "launching", "committing"]

    # 2. abort during pre-teardown wait exits cleanly with keep_reserved=False and zero physical teardown.
    j_abort = _ControlJournal("abort", ack_drain=False)
    b_abort = _MinimalBackend()
    h_abort = {"old-0": ManagedReplicaHandle(instance_id="old-0", boot_id="b0", role="llm")}
    with pytest.raises(OperationAbortedError):
        ResourceConversionExecutor(journal=j_abort, backend=b_abort, handles=h_abort).execute_operation(op)
    assert b_abort.torn_down == []
    assert b_abort.launched == []
    assert j_abort.failures and j_abort.failures[0][2] is False

    # 3. Late abort arriving AFTER physical teardown must be ignored so replacements finish cleanly.
    class _LateAbortJournal(_ControlJournal):
        def __init__(self):
            super().__init__(None, ack_drain=True)

        def operation_control(self, op_id):
            if "tearing_down" in self.phases:
                return {"action": "abort"}
            return None

    j_late = _LateAbortJournal()
    b_late = _MinimalBackend(allow_normal_quiet=True)
    h_late = {"old-0": ManagedReplicaHandle(instance_id="old-0", boot_id="b0", role="llm")}
    ResourceConversionExecutor(journal=j_late, backend=b_late, handles=h_late).execute_operation(op)
    assert b_late.torn_down == ["old-0"]
    assert b_late.launched == ["new-llm_prefill-0"]
    assert j_late.completed is not None
    assert not j_late.failures


def test_wait_ready_redis_payload_recovers_across_failover_and_reuses_client(monkeypatch):
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    connect_calls = []
    get_calls = []

    class _FlakyRedis:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False

        def get(self, key):
            get_calls.append((self.idx, key))
            if len(get_calls) == 1:
                return None
            if len(get_calls) == 2:
                raise ConnectionError("master failover disconnect")
            return '{"ready": true, "status_endpoint": ["10.0.0.2", 19001]}'

        def close(self):
            self.closed = True

    def _fake_connect(conn, **_kwargs):
        idx = len(connect_calls)
        connect_calls.append(conn)
        if idx == 1:
            raise ConnectionError("sentinel election in progress")
        return _FlakyRedis(idx)

    import omni_flow.utils.redis_management.deployment as redis_deploy
    monkeypatch.setattr(redis_deploy, "connect_primary_client", _fake_connect)

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="l",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda *_: {},
        redis_connection="redis://127.0.0.1:6379/0",
    )
    payload = backend._wait_ready_redis_payload("ready:test", timeout_s=10.0)
    assert payload["ready"] is True
    assert payload["status_endpoint"] == ["10.0.0.2", 19001]
    # Reused client 0 across poll 1 and 2, hit failover on connect 1, then succeeded on connect 2.
    assert len(connect_calls) == 3
    assert len(get_calls) == 3


def test_wait_instance_quiet_fallback_rechecks_running_requests_after_quiet_sleep():
    from omni_flow.deploy.launch.resource_conversion import NodeAgentConversionBackend

    probes = iter([
        {"status": "draining", "running_requests": 0},
        {"status": "draining", "running_requests": 1},  # late in-flight request entered during sleep
        {"status": "draining", "running_requests": 1},
        {"status": "draining", "running_requests": 0},
        {"status": "draining", "running_requests": 0},
    ])
    seen = []

    def _probe(host, port, timeout):
        st = next(probes)
        seen.append(st["running_requests"])
        return st

    backend = NodeAgentConversionBackend(
        scheduler=None,
        leader_id="l",
        epoch_provider=lambda: 1,
        launch_spec_fn=lambda *_: {},
        status_probe_fn=_probe,
    )
    backend.wait_instance_quiet("10.0.0.2:19000", "op-1", quiet_period_seconds=1, timeout_s=10.0)
    assert seen == [0, 1, 1, 0, 0]


def test_infer_conversion_target_groups_by_node_aligns_shared_companion_roles():
    from omni_flow.deploy.launch.launch import _infer_conversion_target_groups_by_node

    role_groups = {
        "llm_prefill_long": ["prefill_long_group"],
        "llm_prefill": ["prefill_short_group"],
        "llm": ["decode_group"],
        "vision_encoder": ["prefill_long_group", "prefill_short_group", "decode_group"],
        "entry": ["prefill_long_group", "prefill_short_group", "decode_group"],
    }
    plan_to_short = {
        "add": [
            {"role": "llm_prefill", "resources": {"quantities": {'["node3","accelerator","GPU",0]': 1, '["node3","accelerator","GPU",1]': 1}}},
            {"role": "vision_encoder", "resources": {"quantities": {'["node3","cpu_microcores"]': 4000000}}},
            {"role": "entry", "resources": {"quantities": {'["node3","cpu_microcores"]': 2000000}}},
        ]
    }
    assert _infer_conversion_target_groups_by_node(plan_to_short, role_groups) == {
        "node3": "prefill_short_group"
    }
    plan_to_decode = {
        "add": [
            {"role": "llm", "resources": {"quantities": {'["node3","accelerator","GPU",0]': 1}}},
            {"role": "llm", "resources": {"quantities": {'["node3","accelerator","GPU",1]': 1}}},
            {"role": "vision_encoder", "resources": {"quantities": {'["node3","cpu_microcores"]': 4000000}}},
            {"role": "entry", "resources": {"quantities": {'["node3","cpu_microcores"]': 2000000}}},
        ]
    }
    assert _infer_conversion_target_groups_by_node(plan_to_decode, role_groups) == {
        "node3": "decode_group"
    }
