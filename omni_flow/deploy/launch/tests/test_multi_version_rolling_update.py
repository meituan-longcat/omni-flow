"""End-to-end tests for multi-version rolling updates, declarative resource.yaml
versioning, Entry min-instances readiness gating, Data Flow cache reuse vs discard,
Redis meta GC, and multi-version ClusterReconciler / dynamic role conversion."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import redis
import yaml

from omni_flow.compute_flow.entry.cache_route import (
    CacheRoutePolicy,
    resolve_data_flow_namespace,
    resolve_data_flow_parameter_identity,
)
from omni_flow.compute_flow.entry.entry import EntryImpl
from omni_flow.control_flow import native as cf_native
from omni_flow.data_flow import deployment as df_deployment
from omni_flow.deploy.launch.cluster_reconciler import (
    ClusterReconciler,
    build_allocation_policy_from_config,
    extract_allocation_load_states,
)
from omni_flow.deploy.launch.config import parse_resource_config
from omni_flow.deploy.launch.versioning import (
    default_model_path_namespace,
    mm_info_redis_key,
    resolve_versioning_plan,
    role_ready_redis_key,
    scheduling_config_redis_key,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def live_redis(tmp_path: Path):
    port = _free_port()
    binary = (
        os.environ.get("REDIS_SERVER_BIN")
        or os.environ.get("OMNI_FLOW_REDIS_SERVER")
        or "redis-server"
    )
    proc = subprocess.Popen(
        [
            binary,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            str(tmp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"redis://127.0.0.1:{port}/0"
    client = redis.Redis(host="127.0.0.1", port=port, db=0, decode_responses=True)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if client.ping():
                break
        except Exception:
            time.sleep(0.05)
    else:
        proc.kill()
        raise RuntimeError("redis-server did not become ready")
    try:
        yield {"host": "127.0.0.1", "port": port, "url": url, "client": client}
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _write_resource_yaml(path: Path, version_block: dict | None = None) -> Path:
    doc: dict = {
        "resources": {
            "resource_groups": [
                {
                    "name": "prefill_group",
                    "min_group_count": 2,
                    "target_ratio": 1.0,
                    "memory_manager": {
                        "global_params_model_path": "/models/qwen4-35b",
                        "global_params_namespace": "qwen4-epd",
                    },
                    "roles": [
                        {"name": "llm_prefill", "resource": {"replicas": 1, "accelerator": 1}},
                        {"name": "entry", "resource": {"replicas": 1, "cpu": 2}},
                    ],
                },
                {
                    "name": "decode_group",
                    "min_group_count": 1,
                    "target_ratio": 1.0,
                    "memory_manager": {
                        "global_params_model_path": "/models/qwen4-35b",
                        "global_params_namespace": "qwen4-epd",
                    },
                    "roles": [
                        {"name": "llm", "resource": {"replicas": 2, "accelerator": 1}},
                    ],
                },
            ]
        }
    }
    if version_block is not None:
        doc["resources"]["version"] = version_block
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def test_declarative_resource_yaml_version_config_and_plan(tmp_path: Path):
    # 1. Explicit resources.version.model_version + auto-derived min_role_instances.
    cfg_path = _write_resource_yaml(
        tmp_path / "r1.yaml",
        version_block={
            "model_version": "q4-v2",
            "service_version": 5,
            "min_role_instances": {"entry": 1},
            "auto_purge_retired": True,
        },
    )
    parsed = parse_resource_config(str(cfg_path))
    plan = resolve_versioning_plan(parsed, deployment_id="prod-cluster")
    assert plan.enabled is True
    assert plan.cluster_id == "prod-cluster"
    assert plan.cache_fingerprint == "q4-v2"
    assert plan.explicit_model_version is True
    assert plan.explicit_service_version == 5
    assert plan.stale_version_retire_seconds == 600
    assert plan.min_role_instances == {
        "llm_prefill": 2,
        "entry": 1,  # explicit override honored
        "llm": 2,
    }

    # 2. Existing YAML without resources.version keeps full backward compatibility.
    legacy_path = _write_resource_yaml(tmp_path / "legacy.yaml", version_block=None)
    legacy_parsed = parse_resource_config(str(legacy_path))
    legacy_plan = resolve_versioning_plan(legacy_parsed)
    assert legacy_plan.enabled is True
    assert legacy_plan.cache_fingerprint == "qwen4-epd"
    assert legacy_plan.explicit_model_version is False
    assert legacy_plan.explicit_service_version is None
    assert legacy_plan.min_role_instances == {"llm_prefill": 2, "entry": 2, "llm": 2}

    # 3. Compact key helpers stay isolated per version and preserve legacy unversioned keys.
    assert mm_info_redis_key("data_flow_v2_p", None) == "omni:launch:mm_info:data_flow_v2_p"
    assert mm_info_redis_key("data_flow_v2_p", 2) == "omni:v2:launch:mm_info:data_flow_v2_p"
    assert role_ready_redis_key("conv_1", None) == "omni:launch:role_ready:conv_1"
    assert role_ready_redis_key("conv_1", 2) == "omni:v2:launch:role_ready:conv_1"
    assert scheduling_config_redis_key("default", None) == "omni:scheduling:config"
    assert scheduling_config_redis_key("default", 3) == "omni:v3:scheduling:config"
    assert default_model_path_namespace("/models/a/b/c").startswith("dfv2-")

    # 4. Invalid model_version / service_version rejected cleanly at parse time.
    bad_path = _write_resource_yaml(
        tmp_path / "bad.yaml", version_block={"model_version": "../escape"}
    )
    with pytest.raises(ValueError, match="Version config validation failed"):
        parse_resource_config(str(bad_path))


def test_data_flow_and_entry_cache_reuse_vs_weight_discard(tmp_path: Path):
    lib = tmp_path / "libtransfer.so"
    lib.touch()
    ext_root = tmp_path / "3fs"
    ext_root.mkdir()

    def _build(model_version: str, service_version: int):
        mm = {
            "global_params_model_path": "/models/qwen4-35b",
            "global_params_namespace": "qwen4-epd",
            "_cache_fingerprint": model_version,
            "_service_version": service_version,
            "_native_revision": model_version,
            "native_transfer_library": str(lib),
            "native_transfer_protocol": "tcp",
            "native_weight_capacity_gb": 0.01,
            "global_params_external_kv": {
                "root_path": str(ext_root),
                "driver": "posix",
            },
        }
        with patch.object(df_deployment, "_port", return_value=28080 + service_version):
            return df_deployment.build_native_config(
                mm,
                directory=str(tmp_path),
                name=f"mm-v{service_version}",
                host="127.0.0.1",
                peers=[],
                visible_devices=[],
            )

    # Framework-only upgrade: same model_version, new service_version.
    cfg_v1, cli_v1 = _build("q4-v1", 1)
    cfg_v2, cli_v2 = _build("q4-v1", 2)
    assert cfg_v1["namespace"] == cfg_v2["namespace"] == "q4-v1"
    assert cfg_v1["metadata_domain"] == cfg_v2["metadata_domain"] == "q4-v1"
    assert cfg_v1["external_kv"]["sub_path"] == cfg_v2["external_kv"]["sub_path"] == "q4-v1"
    assert cli_v1["revision"] == cli_v2["revision"] == "q4-v1"
    # Dynamic session/registry state IS isolated per service_version!
    assert cfg_v1["session_scope"] == "1"
    assert cfg_v2["session_scope"] == "2"

    # Weight upgrade: changed model_version -> full static & 3FS isolation!
    cfg_v3, cli_v3 = _build("q4-v2", 3)
    assert cfg_v3["namespace"] == "q4-v2"
    assert cfg_v3["external_kv"]["sub_path"] == "q4-v2"
    assert cli_v3["revision"] == "q4-v2"
    assert cfg_v3["session_scope"] == "3"

    # Entry cache_route resolves exact matching namespace & revision from resources.version.
    res_cfg = {"resources": {"version": {"model_version": "q4-v2"}, "resource_groups": []}}
    assert resolve_data_flow_namespace(None, res_cfg) == "q4-v2"
    with patch.dict(os.environ, {"OMNI_FLOW_CACHE_FINGERPRINT": "q4-v2"}, clear=False):
        param, rev, schema, comp = resolve_data_flow_parameter_identity(
            policy=CacheRoutePolicy(revision=""),
            backend_config={"model_path": "/models/qwen4-35b"},
            resource_config=res_cfg,
        )
        assert param == "/models/qwen4-35b:kv_cache"
        assert rev == "q4-v2"


def test_live_redis_multi_version_entry_readiness_and_reconciler_lifecycle(live_redis):
    url = live_redis["url"]
    rclient = live_redis["client"]
    vreg = cf_native().VersionRegistry(url, "cluster-e2e")

    # Register V1 (min prefill=1, decode=1) and V2 (same model_version="m1", min prefill=2, decode=1).
    v1 = vreg.register_version(
        {
            "cache_fingerprint": "m1",
            "min_role_instances": {"llm_prefill": 1, "llm": 1},
        }
    )
    v2 = vreg.register_version(
        {
            "cache_fingerprint": "m1",
            "min_role_instances": {"llm_prefill": 2, "llm": 1},
        }
    )
    assert v1["version"] == 1 and v2["version"] == 2

    def _mk_reg(ver: int, role: str, ip: str, port: int, boot: str):
        return cf_native().NativeServiceRegistry(
            {
                "role_name": role,
                "ip": ip,
                "port": port,
                "dp_size": 1,
                "redis_url": url,
                "boot_id": boot,
                "heartbeat_interval": 0.05,
                "query_interval": -1.0,
                "service_version": ver,
                "cluster_id": "cluster-e2e",
            }
        )

    v1_entry_reg = _mk_reg(1, "entry", "10.0.1.1", 18001, "v1-e")
    v1_p = _mk_reg(1, "llm_prefill", "10.0.1.2", 18002, "v1-p0")
    v1_d = _mk_reg(1, "llm", "10.0.1.3", 18003, "v1-d0")
    for reg in (v1_entry_reg, v1_p, v1_d):
        reg.heartbeat()

    v2_entry_reg = _mk_reg(2, "entry", "10.0.2.1", 18001, "v2-e")
    v2_p0 = _mk_reg(2, "llm_prefill", "10.0.2.2", 18002, "v2-p0")
    v2_d0 = _mk_reg(2, "llm", "10.0.2.3", 18003, "v2-d0")
    for reg in (v2_entry_reg, v2_p0, v2_d0):
        reg.heartbeat()

    # Minimal EntryImpl stub exercising EntryImpl.health_snapshot() + NativeHttpReadinessGate.
    class _StubEntry(EntryImpl):
        @property
        def _status(self):
            return "ready"

        def __init__(self, reg):
            self.name = "entry"
            self.server_register = reg
            self._version_readiness_gate = cf_native().NativeHttpReadinessGate(
                "X-Omni-Version-Probe", "probe-tok"
            )
            self._version_readiness_cache = (0.0, None)

        def _check_backend_health(self):
            return {"healthy": True, "state": "idle", "busy": False, "progress_seq": 1, "stall_seconds": 0.0, "detail": ""}

    with patch("omni_flow.control_flow.sdk.role.runtime_is_alive", return_value=True):
        entry_v1 = _StubEntry(v1_entry_reg)
        entry_v2 = _StubEntry(v2_entry_reg)

        snap_v1 = entry_v1.health_snapshot()
        assert snap_v1["ready"] is True
        assert snap_v1["service_version"] == 1
        assert snap_v1["version_state"] == "ready"
        assert entry_v1._version_readiness_gate.ready is True

        # V2 only has 1/2 llm_prefill -> MUST remain not ready & ReadinessGate closed!
        snap_v2_wait = entry_v2.health_snapshot()
        assert snap_v2_wait["ready"] is False
        assert snap_v2_wait["service_version"] == 2
        assert snap_v2_wait["version_state"] == "starting"
        assert snap_v2_wait["version_missing_roles"] == ["llm_prefill"]
        assert entry_v2._version_readiness_gate.ready is False

        # Start 2nd V2 llm_prefill -> V2 Entry immediately becomes ready & opens ReadinessGate!
        v2_p1 = _mk_reg(2, "llm_prefill", "10.0.2.4", 18004, "v2-p1")
        v2_p1.heartbeat()
        entry_v2._version_readiness_cache = (0.0, None)
        snap_v2_ready = entry_v2.health_snapshot()
        assert snap_v2_ready["ready"] is True
        assert snap_v2_ready["version_state"] == "ready"
        assert entry_v2._version_readiness_gate.ready is True

    # Verify CI probe helper resolves latest ready version (= 2).
    from omni_flow.ci.pd.readiness import _resolve_probe_service_version
    with patch.dict(os.environ, {"OMNI_FLOW_CLUSTER_ID": "cluster-e2e"}, clear=False):
        os.environ.pop("OMNI_FLOW_SERVICE_VERSION", None)
        assert _resolve_probe_service_version("127.0.0.1", live_redis["port"], None) == 2

    # Verify ClusterReconciler multi-version scale-out freeze + deletion costs + retired purge.
    sched = cf_native().ClusterScheduler(url, "cluster-e2e")
    for nid, ip in [("n0", "10.0.1.2"), ("n1", "10.0.2.2"), ("n2", "10.0.2.4")]:
        sched.heartbeat_node(
            {
                "node_id": nid,
                "host_ip": ip,
                "cpu_microcores": 8_000_000,
                "accelerator_kind": "GPU",
                "accelerator_ids": [0, 1],
                "labels": {},
                "heartbeat_ts": int(time.time()),
            },
            60,
        )
    lease = sched.try_acquire_or_renew_leader("leader-1", 30_000)
    assert lease is not None
    policy = {
        "mode": "ratio_auto",
        "node_evict_grace_seconds": 30,
        "reconcile_cooldown_seconds": 0,
        "service_version": 2,
        "groups": [
            {
                "group_name": "prefill_group",
                "nodes_needed": 1,
                "accelerators_per_node": 2,
                "cpu_microcores_per_node": 4_000_000,
                "accelerator_kind": "GPU",
                "min_group_count": 1,
                "max_group_count": None,
                "target_ratio": 1.0,
                "label_selector": {},
                "placement_strategy": "STRICT_PACK",
                "priority": 10,
            }
        ],
    }
    sched.set_allocation_policy(policy)
    sched.commit_gang_allocation(
        "leader-1",
        {
            "allocation_id": "v1-p0",
            "group_name": "prefill_group",
            "epoch": lease["epoch"],
            "service_version": 1,
            "bundles": [
                {
                    "bundle_index": 0,
                    "node_id": "n0",
                    "host_ip": "10.0.1.2",
                    "cpu_microcores": 4_000_000,
                    "accelerator_kind": "GPU",
                    "accelerator_ids": [0, 1],
                }
            ],
            "attached_members": [],
        },
    )
    sched.commit_gang_allocation(
        "leader-1",
        {
            "allocation_id": "v2-p0",
            "group_name": "prefill_group",
            "epoch": lease["epoch"],
            "service_version": 2,
            "bundles": [
                {
                    "bundle_index": 0,
                    "node_id": "n1",
                    "host_ip": "10.0.2.2",
                    "cpu_microcores": 4_000_000,
                    "accelerator_kind": "GPU",
                    "accelerator_ids": [0, 1],
                }
            ],
            "attached_members": [],
        },
    )

    # Co-located IP load attribution MUST NOT cross-contaminate across service_version!
    colocated_allocs = {
        "a-v1": {"service_version": 1, "bundles": [{"host_ip": "10.0.9.9"}], "attached_members": []},
        "a-v2": {"service_version": 2, "bundles": [{"host_ip": "10.0.9.9"}], "attached_members": []},
    }
    colocated_inv = {
        "llm_prefill": {
            "10.0.9.9:1001": {
                "ip": "10.0.9.9",
                "instance_id": "10.0.9.9:1001",
                "service_version": 1,
                "load": {"running_requests": 9, "queued_requests": 3, "dp": {}},
            }
        }
    }
    v2_loads = extract_allocation_load_states(colocated_inv, colocated_allocs, service_version=2)
    assert v2_loads["a-v2"]["running_requests"] == 0
    v1_loads = extract_allocation_load_states(colocated_inv, colocated_allocs, service_version=1)
    assert v1_loads["a-v1"]["running_requests"] == 9

    # Old V1 reconciler MUST freeze scale-out once V2 is registered!
    launched_v1 = []
    rec_v1 = ClusterReconciler(
        sched,
        leader_id="leader-1",
        launch_allocation_fn=launched_v1.append,
        version_registry=vreg,
        service_version=1,
        acquire_leader=False,
    )
    res_v1 = rec_v1.reconcile_once()
    assert res_v1["skipped_reason"] == "superseded_by_newer_version"
    assert launched_v1 == []

    # Mark V1 draining -> deletion costs MUST rank n0 (V1) strictly below n1 (V2).
    vreg.transition_version(1, "draining")
    launched_v2 = []
    rec_v2 = ClusterReconciler(
        sched,
        leader_id="leader-1",
        launch_allocation_fn=launched_v2.append,
        version_registry=vreg,
        service_version=2,
        acquire_leader=False,
    )
    res_v2 = rec_v2.reconcile_once()
    assert res_v2["node_deletion_costs"]["n0"] < res_v2["node_deletion_costs"]["n1"]
    # V2 reconciler IS allowed to scale out onto idle n2 and stamps service_version=2!
    assert len(launched_v2) == 1
    assert launched_v2[0]["service_version"] == 2
    assert launched_v2[0]["bundles"][0]["node_id"] == "n2"

    # Retire V1 -> V2 reconciler auto-purges V1's omni:v1:* keys on its next tick!
    vreg.transition_version(1, "retired")
    assert rclient.exists("omni:v1:role_index:llm") == 1
    res_v2_gc = rec_v2.reconcile_once()
    assert res_v2_gc.get("purged_versions") == [1]
    assert rclient.exists("omni:v1:role_index:llm") == 0
    # V2's keys remain untouched.
    assert rclient.exists("omni:v2:role_index:llm") == 1


def test_shutdown_drains_retires_purges_and_ci_discovers_versioned_roles(live_redis):
    import json as _json
    from omni_flow.ci.pd.actors import discover_native_actors
    from omni_flow.deploy.launch.cluster_reconciler import make_registry_metrics_provider
    from omni_flow.deploy.launch.launch import shutdown_launch_result

    url = live_redis["url"]
    rclient = live_redis["client"]
    vreg = cf_native().VersionRegistry(url, "cluster-extra")
    v1 = vreg.register_version({"cache_fingerprint": "m-old", "min_role_instances": {"llm": 1}})
    v2 = vreg.register_version({"cache_fingerprint": "m-new", "min_role_instances": {"llm": 1}})
    vreg.transition_version(v1["version"], "ready")
    vreg.transition_version(v2["version"], "ready")

    # Seed versioned role_ready keys for V2 and verify CI actor discovery finds them.
    v2_ready_key = role_ready_redis_key("group_prefill_0_role_llm_prefill_ip_127.0.0.1:abc123", v2["version"])
    rclient.set(
        v2_ready_key,
        _json.dumps(
            {
                "ready": True,
                "pid": 12345,
                "node_id": "n1",
                "devices": ["0"],
                "status_endpoint": ["127.0.0.1", 29001],
            }
        ),
    )
    with patch.dict(os.environ, {"OMNI_FLOW_CLUSTER_ID": "cluster-extra"}, clear=False):
        os.environ.pop("OMNI_FLOW_SERVICE_VERSION", None)
        actors = discover_native_actors(
            "127.0.0.1",
            live_redis["port"],
            None,
            groups=["prefill"],
            expected_roles={"llm_prefill": 1},
        )
    assert actors is not None and len(actors) == 1
    assert actors[0]["role"] == "llm_prefill"
    assert actors[0]["placement"]["node_id"] == "n1"

    # Verify multi-version metrics_provider queries BOTH V1 and V2 keyspaces cleanly.
    reg_v1 = cf_native().NativeServiceRegistry(
        {
            "role_name": "llm",
            "ip": "10.1.0.1",
            "port": 21001,
            "dp_size": 1,
            "redis_url": url,
            "boot_id": "mv-v1",
            "heartbeat_interval": 0.05,
            "query_interval": -1.0,
            "service_version": v1["version"],
            "cluster_id": "cluster-extra",
        }
    )
    reg_v2 = cf_native().NativeServiceRegistry(
        {
            "role_name": "llm",
            "ip": "10.2.0.1",
            "port": 21002,
            "dp_size": 1,
            "redis_url": url,
            "boot_id": "mv-v2",
            "heartbeat_interval": 0.05,
            "query_interval": -1.0,
            "service_version": v2["version"],
            "cluster_id": "cluster-extra",
        }
    )
    reg_v1.heartbeat()
    reg_v2.heartbeat()
    rclient.hset(
        "omni:v1:role:llm:10.1.0.1:21001",
        "load",
        _json.dumps({"sequence": 1, "sampled_at": time.time(), "running_requests": 4, "max_running_requests": 32, "queued_requests": 1, "dp": {"0": {"running_requests": 4, "resources": {}}}}),
    )
    rclient.hset(
        "omni:v2:role:llm:10.2.0.1:21002",
        "load",
        _json.dumps({"sequence": 1, "sampled_at": time.time(), "running_requests": 7, "max_running_requests": 32, "queued_requests": 2, "dp": {"0": {"running_requests": 7, "resources": {}}}}),
    )

    provider = make_registry_metrics_provider(
        url, service_version=v2["version"], cluster_id="cluster-extra"
    )
    allocs = {
        "alloc-v1": {"service_version": v1["version"], "bundles": [{"host_ip": "10.1.0.1"}], "attached_members": []},
        "alloc-v2": {"service_version": v2["version"], "bundles": [{"host_ip": "10.2.0.1"}], "attached_members": []},
    }
    load_states = provider(allocs)
    assert load_states["alloc-v1"]["running_requests"] == 4
    assert load_states["alloc-v2"]["running_requests"] == 7

    # Verify shutdown_launch_result transitions V1 -> draining BEFORE teardown, then -> retired + purge!
    observed_states_during_teardown = []

    class _SpyReconciler:
        def stop(self, timeout=15.0):
            rec = vreg.get_version(v1["version"])
            observed_states_during_teardown.append(rec["state"])

    assert rclient.exists("omni:v1:role_index:llm") == 1
    shutdown_launch_result(
        {
            "version_registry": vreg,
            "service_version": v1["version"],
            "auto_purge_retired": True,
            "cluster_reconcilers": [_SpyReconciler()],
            "monitors": [],
            "roles": {},
            "mm_actors": [],
            "placement_groups": [],
        }
    )
    assert observed_states_during_teardown == ["draining"]
    rec_after = vreg.get_version(v1["version"])
    assert rec_after["state"] == "retired"
    assert rec_after.get("purged_ts") is not None
    assert rclient.exists("omni:v1:role_index:llm") == 0
    assert rclient.exists("omni:v2:role_index:llm") == 1

    # Verify superseded V1 reconciler stops renewing leader lease when V2 exists.
    sched = cf_native().ClusterScheduler(url, "cluster-yield")
    rec_old = ClusterReconciler(
        sched,
        leader_id="leader-v1",
        version_registry=vreg,
        service_version=v1["version"],
        acquire_leader=True,
        lease_ttl_ms=2000,
    )
    # Since v2 > v1, rec_old must NOT acquire a new leader lease.
    assert rec_old._resolve_leader() is None
    assert sched.current_leader() is None

    # Verify ClusterReconciler auto-retires & purges a dead superseded version once stale window elapses.
    vreg2 = cf_native().VersionRegistry(url, "cluster-stale-rec")
    s1 = vreg2.register_version({"cache_fingerprint": "m-stale-1", "min_role_instances": {"llm": 1}})
    s2 = vreg2.register_version({"cache_fingerprint": "m-stale-2", "min_role_instances": {"llm": 1}})
    vreg2.transition_version(s1["version"], "ready")
    vreg2.transition_version(s2["version"], "ready")
    sched2 = cf_native().ClusterScheduler(url, "cluster-stale-rec")
    sched2.heartbeat_node(
        {
            "node_id": "n0",
            "host_ip": "10.3.0.1",
            "cpu_microcores": 8_000_000,
            "accelerator_kind": "GPU",
            "accelerator_ids": [0],
            "labels": {},
            "heartbeat_ts": int(time.time()),
        },
        60,
    )
    lease2 = sched2.try_acquire_or_renew_leader("leader-stale", 30_000)
    assert lease2 is not None
    sched2.set_allocation_policy(
        {
            "mode": "manual",
            "node_evict_grace_seconds": 30,
            "reconcile_cooldown_seconds": 0,
            "service_version": 2,
            "groups": [
                {
                    "group_name": "g0",
                    "nodes_needed": 1,
                    "accelerators_per_node": 1,
                    "cpu_microcores_per_node": 2_000_000,
                    "accelerator_kind": "GPU",
                    "min_group_count": 1,
                    "max_group_count": None,
                    "target_ratio": 1.0,
                    "label_selector": {},
                    "placement_strategy": "STRICT_PACK",
                    "priority": 10,
                }
            ],
        }
    )
    rec_stale = ClusterReconciler(
        sched2,
        leader_id="leader-stale",
        version_registry=vreg2,
        service_version=2,
        stale_version_retire_seconds=1,
        acquire_leader=False,
    )
    # First tick marks empty_since_ts and auto-drains superseded v1 (does not retire immediately).
    res_mark = rec_stale.reconcile_once()
    assert not res_mark.get("purged_versions")
    assert vreg2.get_version(1)["state"] == "draining"
    assert vreg2.get_version(1).get("empty_since_ts") is not None
    # After >= 1s elapses, next tick auto-retires & purges v1 while keeping v2 ready.
    time.sleep(1.1)
    res_reap = rec_stale.reconcile_once()
    assert res_reap.get("purged_versions") == [1]
    assert vreg2.get_version(1)["state"] == "retired"
    assert vreg2.get_version(1).get("purged_ts") is not None
    assert vreg2.get_version(2)["state"] == "ready"


def test_old_version_entry_auto_offlines_when_below_min_instances(live_redis):
    url = live_redis["url"]
    vreg = cf_native().VersionRegistry(url, "cluster-entry-offline")
    v1 = vreg.register_version(
        {"cache_fingerprint": "m1", "min_role_instances": {"llm_prefill": 2, "llm": 1}}
    )
    v2 = vreg.register_version(
        {"cache_fingerprint": "m1", "min_role_instances": {"llm_prefill": 1, "llm": 1}}
    )

    def _mk_reg(ver: int, role: str, ip: str, port: int, boot: str):
        reg = cf_native().NativeServiceRegistry(
            {
                "role_name": role,
                "ip": ip,
                "port": port,
                "dp_size": 1,
                "redis_url": url,
                "boot_id": boot,
                "heartbeat_interval": 0.05,
                "query_interval": -1.0,
                "service_version": ver,
                "cluster_id": "cluster-entry-offline",
            }
        )
        reg.heartbeat()
        return reg

    v1_entry_reg = _mk_reg(v1["version"], "entry", "10.9.1.1", 19301, "v1-e")
    _mk_reg(v1["version"], "llm_prefill", "10.9.1.2", 19302, "v1-p0")
    v1_p1 = _mk_reg(v1["version"], "llm_prefill", "10.9.1.3", 19303, "v1-p1")
    _mk_reg(v1["version"], "llm", "10.9.1.4", 19304, "v1-d0")

    v2_entry_reg = _mk_reg(v2["version"], "entry", "10.9.2.1", 19301, "v2-e")
    _mk_reg(v2["version"], "llm_prefill", "10.9.2.2", 19302, "v2-p0")
    _mk_reg(v2["version"], "llm", "10.9.2.3", 19303, "v2-d0")

    class _StubEntry(EntryImpl):
        @property
        def _status(self):
            return "ready"

        def __init__(self, reg):
            self.name = "entry"
            self.server_register = reg
            self._version_readiness_gate = cf_native().NativeHttpReadinessGate(
                "X-Omni-Version-Probe", "probe-tok"
            )
            self._version_readiness_cache = (0.0, None)

        def _check_backend_health(self):
            return {"healthy": True, "state": "idle", "busy": False, "progress_seq": 1, "stall_seconds": 0.0, "detail": ""}

    with patch("omni_flow.control_flow.sdk.role.runtime_is_alive", return_value=True):
        entry_v1 = _StubEntry(v1_entry_reg)
        entry_v2 = _StubEntry(v2_entry_reg)

        # Both V1 and V2 reach Ready (latest_ready = 2).
        assert entry_v1.health_snapshot()["ready"] is True
        assert entry_v1._version_readiness_gate.ready is True
        assert entry_v2.health_snapshot()["ready"] is True
        assert entry_v2._version_readiness_gate.ready is True

        # V1 drops from 2/2 to 1/2 llm_prefill (below min startup threshold).
        v1_p1.set_status("draining")
        v1_p1.heartbeat()
        entry_v1._version_readiness_cache = (0.0, None)

        # V1 Entry MUST automatically go offline: ready=False, gate closed, version=draining,
        # and V1 Entry itself removed from healthy Redis discovery!
        snap_off = entry_v1.health_snapshot()
        assert snap_off["ready"] is False
        assert snap_off["version_state"] == "draining"
        assert entry_v1._version_readiness_gate.ready is False
        assert vreg.get_version(v1["version"])["state"] == "draining"
        v1_entry_metas = v1_entry_reg.get_roles_by_name("entry")
        assert v1_entry_metas["10.9.1.1:19301"].status == "draining"

        # V2 Entry remains completely Ready and serving traffic.
        entry_v2._version_readiness_cache = (0.0, None)
        assert entry_v2.health_snapshot()["ready"] is True
        assert entry_v2._version_readiness_gate.ready is True


def test_rollback_unfreezes_v1_reconciler_and_entry_survives_redis_failover_blip(live_redis):
    url = live_redis["url"]
    vreg = cf_native().VersionRegistry(url, "cluster-ha")
    v1 = vreg.register_version({"cache_fingerprint": "m1", "min_role_instances": {"llm": 1}})
    v2 = vreg.register_version({"cache_fingerprint": "m2", "min_role_instances": {"llm": 1}})
    vreg.transition_version(v1["version"], "ready")

    sched = cf_native().ClusterScheduler(url, "cluster-ha")
    rec_v1 = ClusterReconciler(
        sched,
        leader_id="leader-v1",
        version_registry=vreg,
        service_version=v1["version"],
        acquire_leader=True,
        lease_ttl_ms=2000,
    )
    # While V2 is Starting, V1 freezes scale-out and yields leadership.
    assert rec_v1._is_scale_out_frozen_by_newer_version() is True
    assert rec_v1._resolve_leader() is None

    # V2 fails startup and rolls back -> transitions to Retired.
    vreg.transition_version(v2["version"], "retired")
    # V1 MUST immediately unfreeze and re-acquire leadership cleanly!
    assert rec_v1._is_scale_out_frozen_by_newer_version() is False
    assert rec_v1._resolve_leader() is not None

    # Entry transient Redis failover grace window:
    # - Starting Entry stays strictly fail-closed on Redis error.
    # - Already-Ready Entry tolerates a brief failover blip (<15s) without flapping 503.
    class _FlakyReg:
        service_version = 1

        def __init__(self):
            self.mode = "starting_err"
            self.stopped = False
            self.statuses = []

        def evaluate_version_readiness(self):
            if self.mode in ("starting_err", "ready_err"):
                raise RuntimeError("sentinel failover in progress")
            if self.mode == "ready":
                return {"version": 1, "state": "ready", "ready_for_traffic": True, "role_counts": {}, "missing_roles": []}
            return {"version": 1, "state": "retired", "ready_for_traffic": False, "role_counts": {}, "missing_roles": []}

        def set_status(self, st):
            self.statuses.append(st)

        def heartbeat(self):
            pass

        def stop(self):
            self.stopped = True

    class _StubEntry(EntryImpl):
        @property
        def _status(self):
            return "ready"

        def __init__(self, reg):
            self.name = "entry"
            self.server_register = reg
            self._admission = type("Adm", (), {"active_request_count": 0})()
            self._version_readiness_gate = cf_native().NativeHttpReadinessGate("X-Omni-Version-Probe", "tok")
            self._version_readiness_cache = (0.0, None)

        def _check_backend_health(self):
            return {"healthy": True, "state": "idle", "busy": False, "progress_seq": 1, "stall_seconds": 0.0, "detail": ""}

    flaky = _FlakyReg()
    with patch("omni_flow.control_flow.sdk.role.runtime_is_alive", return_value=True):
        entry = _StubEntry(flaky)
        # 1. Starting + Redis error -> fail-closed.
        assert entry.health_snapshot()["ready"] is False
        assert entry._version_readiness_gate.ready is False
        # 2. Transitions to Ready.
        flaky.mode = "ready"
        entry._version_readiness_cache = (0.0, None)
        assert entry.health_snapshot()["ready"] is True
        assert entry._version_readiness_gate.ready is True
        # 3. Brief Sentinel failover blip (<15s) -> stays Ready, zero 503 flap!
        flaky.mode = "ready_err"
        entry._version_readiness_cache = (0.0, None)
        snap_blip = entry.health_snapshot()
        assert snap_blip["ready"] is True
        assert entry._version_readiness_gate.ready is True
        # 4. Sustained Redis outage (>15s) -> flips fail-closed.
        entry._version_last_good_ready_ts -= 20.0
        entry._version_readiness_cache = (0.0, None)
        assert entry.health_snapshot()["ready"] is False
        assert entry._version_readiness_gate.ready is False
        # 5. Version retired + 0 active requests -> stops heartbeat so purged keys aren't recreated!
        flaky.mode = "retired"
        entry._version_readiness_cache = (0.0, None)
        assert entry.health_snapshot()["ready"] is False
        assert flaky.stopped is True


def test_multi_node_explicit_service_version_joins_existing_without_retiring_on_shutdown():
    from omni_flow.deploy.launch.launch import shutdown_launch_result
    from omni_flow.deploy.launch.versioning import (
        VersioningPlan,
        register_or_join_service_version,
    )

    class _FakeVersionRegistry:
        def __init__(self):
            self.records = {}
            self.transitions = []
            self.purged = []

        def register_version(self, spec):
            ver = int(spec.get("explicit_version") or (len(self.records) + 1))
            if ver in self.records:
                raise RuntimeError(f"Redis: service_version: already registered: {ver}")
            rec = {
                "version": ver,
                "state": "starting",
                "cache_fingerprint": spec["cache_fingerprint"],
            }
            self.records[ver] = rec
            return rec

        def get_version(self, ver):
            return self.records.get(int(ver))

        def transition_version(self, ver, state):
            self.transitions.append((int(ver), state))
            self.records[int(ver)]["state"] = state

        def purge_retired_version(self, ver, purge_cache):
            self.purged.append((int(ver), bool(purge_cache)))
            return {}

    vreg = _FakeVersionRegistry()
    plan = VersioningPlan(
        enabled=True,
        cluster_id="default",
        cache_fingerprint="qwen4-pd-2node",
        explicit_model_version=False,
        explicit_service_version=1,
        min_role_instances={"llm": 1},
    )
    rec1, owns1 = register_or_join_service_version(vreg, plan)
    assert rec1["version"] == 1 and owns1 is True

    rec2, owns2 = register_or_join_service_version(vreg, plan)
    assert rec2["version"] == 1 and owns2 is False

    # Non-owner worker shutdown must not drain/retire/purge the shared version.
    shutdown_launch_result(
        {
            "version_registry": vreg,
            "service_version": rec2["version"],
            "owns_service_version": owns2,
            "auto_purge_retired": True,
            "cluster_reconcilers": [],
            "monitors": [],
            "roles": {},
            "mm_actors": [],
            "placement_groups": [],
        }
    )
    assert vreg.transitions == []
    assert vreg.purged == []

    mismatch_plan = VersioningPlan(
        enabled=True,
        cluster_id="default",
        cache_fingerprint="other-model",
        explicit_model_version=False,
        explicit_service_version=1,
    )
    with pytest.raises(RuntimeError, match="cache_fingerprint mismatch"):
        register_or_join_service_version(vreg, mismatch_plan)
