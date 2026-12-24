"""Thin Leader-side cluster fault reclamation and ratio-based pool reconciler.

All cluster state, degraded-gang grace timers, leader fencing epochs, and
two-phase deterministic placement (`min_group_count` floor + `target_ratio`
D'Hondt fill) live in Rust `ClusterScheduler`. This module only orchestrates
fenced `stop_allocation` drain receipts and launches newly committed groups.
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Sequence

from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_RECONCILER_POLL_INTERVAL_S,
    DEFAULT_RECONCILER_STOP_TIMEOUT_S,
    DEFAULT_RECONCILER_THREAD_JOIN_TIMEOUT_S,
    DEFAULT_SCHEDULER_LEASE_TTL_MS,
)

logger = logging.getLogger("omni_flow.launch.cluster_reconciler")


def extract_allocation_load_states(
    inventory: Dict[str, Any],
    existing_allocations: Dict[str, Dict[str, Any]],
    *,
    service_version: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate live running/queued request counts and KV/cache pool occupancy
    from a `ServiceRegistry.get_all_roles()` snapshot onto each `GangAllocation`."""
    replica_records: List[Dict[str, Any]] = []
    for _rname, replicas in (inventory or {}).items():
        for rep_key, meta in (replicas or {}).items():
            meta_ver = meta.get("service_version") if isinstance(meta, dict) else getattr(meta, "service_version", None)
            if service_version is not None and meta_ver is not None and int(meta_ver) != int(service_version):
                continue
            ip = meta.get("ip") if isinstance(meta, dict) else getattr(meta, "ip", None)
            load = meta.get("load") if isinstance(meta, dict) else getattr(meta, "load", None)
            if not ip or load is None:
                continue
            inst_id = (
                meta.get("instance_id")
                if isinstance(meta, dict)
                else getattr(meta, "instance_id", None)
            ) or str(rep_key)
            deployment = (
                meta.get("deployment")
                if isinstance(meta, dict)
                else getattr(meta, "deployment", None)
            )
            member_id = None
            if isinstance(deployment, dict):
                member_id = deployment.get("member")
            elif deployment is not None:
                member_id = getattr(deployment, "member", None)
            if isinstance(load, dict):
                run = int(load.get("running_requests") or 0)
                queued = int(load.get("queued_requests") or 0)
                dp_map = load.get("dp") or {}
            else:
                run = int(getattr(load, "running_requests", 0) or 0)
                queued = int(getattr(load, "queued_requests", 0) or 0)
                dp_map = getattr(load, "dp", None) or {}
            used_total = 0.0
            cap_total = 0.0
            if isinstance(dp_map, dict):
                for dp_entry in dp_map.values():
                    resources = (
                        dp_entry.get("resources")
                        if isinstance(dp_entry, dict)
                        else getattr(dp_entry, "resources", None)
                    )
                    if not isinstance(resources, dict):
                        continue
                    for pool_info in resources.values():
                        if not isinstance(pool_info, dict):
                            continue
                        kinds = pool_info.get("kinds")
                        if (
                            isinstance(kinds, (list, tuple, set))
                            and len(kinds) > 0
                            and not any(str(k) in ("kv", "history") for k in kinds)
                        ):
                            continue
                        pool_load = pool_info.get("load")
                        if not isinstance(pool_load, dict):
                            continue
                        cap = float(pool_load.get("capacity") or 0.0)
                        avail = float(pool_load.get("available") or 0.0)
                        if cap > 0.0:
                            cap_total += cap
                            used_total += max(0.0, min(cap, cap - avail))
            replica_records.append({
                "ip": str(ip),
                "instance_id": str(inst_id),
                "member": str(member_id) if member_id else "",
                "service_version": int(meta_ver) if meta_ver is not None else service_version,
                "run": float(run),
                "queued": float(queued),
                "used": used_total,
                "cap": cap_total,
            })

    alloc_accum: Dict[str, List[float]] = {
        str(alloc_id): [0.0, 0.0, 0.0, 0.0]
        for alloc_id in (existing_allocations or {})
    }
    member_to_alloc: Dict[str, str] = {}
    ip_to_allocs: Dict[str, List[str]] = {}
    for alloc_id, alloc in (existing_allocations or {}).items():
        aid = str(alloc_id)
        alloc_ver = alloc.get("service_version")
        if service_version is not None and alloc_ver is not None and int(alloc_ver) != int(service_version):
            continue
        for member in (alloc.get("attached_members") or ()):
            if member:
                member_to_alloc[str(member)] = aid
        for ip in {
            str(bundle.get("host_ip") or "")
            for bundle in (alloc.get("bundles") or [])
            if bundle.get("host_ip")
        }:
            ip_to_allocs.setdefault(ip, []).append(aid)

    for rec in replica_records:
        direct_aid = (
            member_to_alloc.get(rec["instance_id"])
            or (member_to_alloc.get(rec["member"]) if rec["member"] else None)
        )
        if direct_aid is not None and direct_aid in alloc_accum:
            bucket = alloc_accum[direct_aid]
            bucket[0] += rec["run"]
            bucket[1] += rec["queued"]
            bucket[2] += rec["used"]
            bucket[3] += rec["cap"]
            continue
        sharing = ip_to_allocs.get(rec["ip"]) or []
        if not sharing:
            continue
        share = 1.0 / float(len(sharing))
        for aid in sharing:
            bucket = alloc_accum[aid]
            bucket[0] += rec["run"] * share
            bucket[1] += rec["queued"] * share
            bucket[2] += rec["used"] * share
            bucket[3] += rec["cap"] * share

    states: Dict[str, Dict[str, Any]] = {}
    for alloc_id in (existing_allocations or {}):
        aid = str(alloc_id)
        run_f, queued_f, used, cap = alloc_accum[aid]
        running = int(round(run_f))
        queued = int(round(queued_f))
        hotness = min(1.0, max(0.0, used / cap)) if cap > 0.0 else 0.0
        states[aid] = {
            "running_requests": running,
            "queued_requests": queued,
            "active_sessions": 0,
            "cache_hotness": hotness,
            "exclusive_cache_ratio": 0.0,
            "protected": False,
        }
    return states


def make_registry_metrics_provider(
    redis_url: str,
    *,
    local_ip: str = "127.0.0.1",
    service_version: Optional[int] = None,
    cluster_id: Optional[str] = None,
) -> Callable[[Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Build a cached `ClusterReconciler` `metrics_provider` backed by Rust `NativeServiceRegistry`."""
    holders: Dict[Optional[int], Any] = {}

    def _get_probe(target_version: Optional[int]) -> Any:
        if target_version not in holders:
            from omni_flow.control_flow import native as cf_native
            cfg: Dict[str, Any] = {
                "role_name": "reconciler_probe",
                "ip": str(local_ip or "127.0.0.1"),
                "port": 0,
                "dp_size": 1,
                "redis_url": str(redis_url),
                "query_interval": 0.0,
            }
            if target_version is not None:
                cfg["service_version"] = int(target_version)
            if cluster_id:
                cfg["cluster_id"] = str(cluster_id)
            holders[target_version] = cf_native().NativeServiceRegistry(cfg)
        return holders[target_version]

    def _provider(existing_allocs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if not existing_allocs:
            return {}
        observed_versions = {
            int(alloc["service_version"]) if alloc.get("service_version") is not None else service_version
            for alloc in existing_allocs.values()
        }
        if not observed_versions:
            observed_versions = {service_version}
        merged: Dict[str, Dict[str, Any]] = {}
        for target_ver in sorted(observed_versions, key=lambda v: -1 if v is None else v):
            version_allocs = {
                aid: alloc
                for aid, alloc in existing_allocs.items()
                if (
                    int(alloc["service_version"])
                    if alloc.get("service_version") is not None
                    else service_version
                )
                == target_ver
            }
            if not version_allocs:
                continue
            try:
                probe = _get_probe(target_ver)
                inventory = probe.get_all_roles() or {}
            except Exception:
                inventory = {}
            states = extract_allocation_load_states(
                inventory, version_allocs, service_version=target_ver
            )
            for alloc_id, state in states.items():
                merged[alloc_id] = state
        return merged

    return _provider


def build_allocation_policy_from_config(
    raw_config: Dict[str, Any],
    groups: Sequence[Dict[str, Any]],
    *,
    ray_strategy_fn: Callable[[Dict[str, Any]], str],
    service_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a Rust `ClusterAllocationPolicy` payload from parsed `resource.yaml`."""
    alloc_cfg = (raw_config.get("resources") or {}).get("cluster_allocation") or {}
    specs: List[Dict[str, Any]] = []
    for group in groups:
        layout = group.get("_layout") or {}
        kind_raw = group.get("accelerator_kind", "GPU")
        kind_str = kind_raw.value if hasattr(kind_raw, "value") else str(kind_raw)
        cpu_per_bundle = layout.get("cpu_per_bundle") or [1.0]
        cpu_microcores = int(max(1.0, max(float(c) for c in cpu_per_bundle)) * 1_000_000)
        specs.append({
            "group_name": str(group["name"]),
            "nodes_needed": int(layout.get("num_nodes", 1)),
            "accelerators_per_node": int(layout.get("acc_per_node", 0)),
            "cpu_microcores_per_node": cpu_microcores,
            "accelerator_kind": kind_str,
            "placement_strategy": ray_strategy_fn(group),
            "label_selector": {
                str(k): str(v) for k, v in (group.get("label_selector") or {}).items()
            },
            "min_group_count": int(group.get("min_group_count", 1)),
            "max_group_count": (
                int(group["max_group_count"])
                if group.get("max_group_count") is not None
                else None
            ),
            "target_ratio": float(group.get("target_ratio", 0.0)),
            "priority": int(group.get("priority", 0)),
        })
    policy: Dict[str, Any] = {
        "mode": str(alloc_cfg.get("mode") or "ratio_auto"),
        "node_evict_grace_seconds": int(alloc_cfg.get("node_evict_grace_seconds", 30)),
        "reconcile_cooldown_seconds": int(round(float(alloc_cfg.get("reconcile_cooldown_seconds", 5.0)))),
        "groups": specs,
    }
    if service_version is not None:
        policy["service_version"] = int(service_version)
    return policy


class ClusterReconciler:
    """Background reconciler for degraded/draining-gang eviction, ratio allocation,
    and stateful load/cache-aware scale-in planning (completely orchestrator-agnostic)."""

    def __init__(
        self,
        scheduler: Any,
        *,
        leader_id: str,
        launch_allocation_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_before_fence_allocation: Optional[Callable[[str, str], None]] = None,
        on_allocation_evicted: Optional[Callable[[str, str], None]] = None,
        metrics_provider: Optional[Callable[[Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]] = None,
        on_deletion_costs_updated: Optional[Callable[[Dict[str, int]], None]] = None,
        coordination_redis_url: Optional[str] = None,
        coordination_namespace: str = "default",
        version_registry: Any = None,
        service_version: Optional[int] = None,
        auto_purge_retired: bool = True,
        stale_version_retire_seconds: int = 600,
        poll_interval_s: float = DEFAULT_RECONCILER_POLL_INTERVAL_S,
        stop_timeout_s: float = DEFAULT_RECONCILER_STOP_TIMEOUT_S,
        lease_ttl_ms: int = DEFAULT_SCHEDULER_LEASE_TTL_MS,
        acquire_leader: bool = True,
    ) -> None:
        self._scheduler = scheduler
        self._leader_id = str(leader_id)
        self._launch_allocation_fn = launch_allocation_fn
        self._on_before_fence_allocation = on_before_fence_allocation
        self._on_allocation_evicted = on_allocation_evicted
        self._metrics_provider = metrics_provider
        self._on_deletion_costs_updated = on_deletion_costs_updated
        self._coordination_redis_url = coordination_redis_url
        self._coordination_key = f"omni:cluster:{coordination_namespace or 'default'}:full_reconciler_owner"
        self._coordination_registry: Any = None
        self._version_registry = version_registry
        self._service_version = int(service_version) if service_version is not None else None
        self._auto_purge_retired = bool(auto_purge_retired)
        self._stale_version_retire_seconds = max(0, int(stale_version_retire_seconds))
        self._poll_interval_s = max(0.1, float(poll_interval_s))
        self._stop_timeout_s = max(5.0, float(stop_timeout_s))
        self._lease_ttl_ms = max(2_000, int(lease_ttl_ms))
        self._acquire_leader = bool(acquire_leader)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_node_set: Optional[frozenset[str]] = None
        self._last_membership_change_ts: float = 0.0
        self._last_published_deletion_costs: Optional[Dict[str, int]] = None

    def _get_coordination_registry(self) -> Any:
        if not self._coordination_redis_url:
            return None
        if self._coordination_registry is None:
            try:
                from omni_flow.control_flow import native as cf_native
                self._coordination_registry = cf_native().NativeServiceRegistry({
                    "role_name": "reconciler_coord",
                    "ip": "127.0.0.1",
                    "port": 0,
                    "dp_size": 1,
                    "redis_url": str(self._coordination_redis_url),
                    "query_interval": 0.0,
                })
            except Exception:
                return None
        return self._coordination_registry

    def _check_or_mark_full_reconciler(self) -> bool:
        """Coordinate between a full launcher reconciler (`launch_allocation_fn != None`)
        and standby drain-only reconcilers (`NodeAgent`). Returns False when a drain-only
        reconciler should yield because a full reconciler is actively running."""
        reg = self._get_coordination_registry()
        if reg is None:
            return True
        if self._launch_allocation_fn is not None:
            ttl_s = max(10, int(round(self._poll_interval_s * 4.0)))
            try:
                reg.set_kv(self._coordination_key, self._leader_id or "launcher", ttl_s)
            except Exception:
                pass
            return True
        try:
            active_owner = reg.get_kv(self._coordination_key)
            if active_owner:
                return False
        except Exception:
            pass
        return True

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"omni-cluster-reconciler-{self._leader_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 15.0) -> bool:
        self._stop.set()
        if (
            self._thread is not None
            and self._thread.is_alive()
            and threading.current_thread() is not self._thread
        ):
            self._thread.join(timeout=timeout)
        return self._thread is None or not self._thread.is_alive()

    def _run_loop(self) -> None:
        while not self._stop.wait(self._poll_interval_s):
            try:
                self.reconcile_once()
            except Exception:
                logger.exception("ClusterReconciler tick failed")

    def _resolve_leader(self) -> Optional[tuple[str, int]]:
        if self._acquire_leader and not self._is_scale_out_frozen_by_newer_version():
            try:
                lease = self._scheduler.try_acquire_or_renew_leader(self._leader_id, self._lease_ttl_ms)
                if isinstance(lease, dict) and lease.get("leader_id") and lease.get("epoch"):
                    return str(lease["leader_id"]), int(lease["epoch"])
            except Exception:
                pass
            try:
                current = self._scheduler.current_leader()
                if isinstance(current, dict) and str(current.get("leader_id") or "") == self._leader_id and current.get("epoch"):
                    return str(current["leader_id"]), int(current["epoch"])
            except Exception:
                pass
            return None
        try:
            current = self._scheduler.current_leader()
            if isinstance(current, dict) and current.get("leader_id") and current.get("epoch"):
                if str(current["leader_id"]) == self._leader_id or not self._leader_id:
                    return str(current["leader_id"]), int(current["epoch"])
        except Exception:
            pass
        return None

    @contextmanager
    def _keep_leader_lease_alive(self, leader_id: str):
        """Renew leader lease periodically while blocking on multi-node fence/launch."""
        if not self._acquire_leader or not callable(getattr(self._scheduler, "try_acquire_or_renew_leader", None)):
            yield
            return
        done = threading.Event()
        interval = max(0.5, (float(self._lease_ttl_ms) / 1000.0) / 3.0)

        def _renew_loop() -> None:
            while not done.wait(interval) and not self._stop.is_set():
                try:
                    self._scheduler.try_acquire_or_renew_leader(leader_id, self._lease_ttl_ms)
                except Exception:
                    logger.debug("ClusterReconciler lease renewal tick failed", exc_info=True)

        thread = threading.Thread(
            target=_renew_loop,
            name=f"omni-reconciler-lease-{leader_id}",
            daemon=True,
        )
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(timeout=2.0)

    def _fence_surviving_nodes(
        self,
        leader_id: str,
        epoch: int,
        allocation_id: str,
        surviving_nodes: Sequence[str],
        *,
        command_kind: str = "stop_allocation",
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Dispatch `drain_allocation` or `stop_allocation` to every live peer and confirm physical exit."""
        if not surviving_nodes:
            return True
        effective_timeout = max(
            2.0,
            float(self._stop_timeout_s if timeout_seconds is None else timeout_seconds),
        )
        pending: Dict[str, str] = {}
        for node_id in surviving_nodes:
            prefix = "drain" if command_kind == "drain_allocation" else "evict"
            cmd_id = f"{prefix}-{allocation_id}-{uuid.uuid4().hex[:10]}"
            try:
                self._scheduler.dispatch_command(
                    leader_id,
                    epoch,
                    str(node_id),
                    {
                        "kind": command_kind,
                        "command_id": cmd_id,
                        "epoch": int(epoch),
                        "allocation_id": allocation_id,
                        "timeout_seconds": int(round(effective_timeout)),
                    },
                )
                pending[str(node_id)] = cmd_id
            except Exception:
                logger.warning(
                    "Failed dispatching %s '%s' to live node '%s'",
                    command_kind,
                    allocation_id,
                    node_id,
                    exc_info=True,
                )
                return False

        deadline = time.monotonic() + effective_timeout + 5.0
        while pending and time.monotonic() < deadline and not self._stop.is_set():
            live_ids = {str(n.get("node_id")) for n in (self._scheduler.live_nodes() or [])}
            for node_id, cmd_id in list(pending.items()):
                if node_id not in live_ids:
                    logger.warning(
                        "Peer node '%s' went offline while finishing '%s' on '%s'",
                        node_id,
                        command_kind,
                        allocation_id,
                    )
                    pending.pop(node_id, None)
                    continue
                receipt = self._scheduler.get_receipt(cmd_id)
                if receipt is not None:
                    if not receipt.get("ok", False):
                        logger.error(
                            "%s '%s' on node '%s' rejected/failed: %s",
                            command_kind,
                            allocation_id,
                            node_id,
                            receipt.get("error"),
                        )
                        return False
                    pending.pop(node_id, None)
            if pending:
                time.sleep(0.1)
        if pending:
            logger.warning(
                "Timed out waiting for nodes %s to finish %s on '%s'",
                sorted(pending.keys()),
                command_kind,
                allocation_id,
            )
            return False
        return True

    def _list_draining_nodes(self) -> Dict[str, Dict[str, Any]]:
        getter = getattr(self._scheduler, "list_draining_nodes", None)
        if not callable(getter):
            return {}
        try:
            raw = getter()
            return dict(raw) if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _collect_load_states(
        self,
        existing: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        if self._metrics_provider is None:
            return {}
        try:
            raw = self._metrics_provider(existing)
            return dict(raw) if isinstance(raw, dict) else {}
        except Exception:
            logger.debug("ClusterReconciler metrics_provider failed", exc_info=True)
            return {}

    def _version_scale_in_context(self) -> Dict[str, Any]:
        """Resolve active/draining service versions from `VersionRegistry` when enabled."""
        if self._version_registry is None:
            return {}
        ctx: Dict[str, Any] = {}
        try:
            versions = self._version_registry.list_versions() or []
            latest_ready = self._version_registry.latest_ready()
            latest_reg = self._version_registry.latest_registered()
            active = latest_ready or latest_reg
            if isinstance(active, dict) and active.get("version") is not None:
                ctx["active_version"] = int(active["version"])
            latest_ready_ver = (
                int(latest_ready["version"])
                if isinstance(latest_ready, dict) and latest_ready.get("version") is not None
                else None
            )
            evaluator = getattr(self._version_registry, "evaluate_readiness", None)
            draining: List[int] = []
            for v in versions:
                if v.get("version") is None:
                    continue
                ver = int(v["version"])
                state = str(v.get("state") or "")
                if (
                    state == "ready"
                    and latest_ready_ver is not None
                    and ver < latest_ready_ver
                    and callable(evaluator)
                ):
                    try:
                        readiness = evaluator(ver, 10.0)
                        if isinstance(readiness, dict) and readiness.get("state"):
                            state = str(readiness["state"])
                    except Exception:
                        pass
                if state == "draining":
                    draining.append(ver)
            if draining:
                ctx["draining_versions"] = draining
        except Exception:
            logger.debug("ClusterReconciler failed querying VersionRegistry", exc_info=True)
        return ctx

    def _is_scale_out_frozen_by_newer_version(self) -> bool:
        if self._version_registry is None or self._service_version is None:
            return False
        try:
            for rec in self._version_registry.list_versions() or []:
                ver = rec.get("version")
                if ver is None or int(ver) <= self._service_version:
                    continue
                if str(rec.get("state") or "") in ("starting", "ready"):
                    return True
        except Exception:
            logger.debug("ClusterReconciler failed checking newer active versions", exc_info=True)
        return False

    def _purge_retired_versions_best_effort(
        self, existing_allocations: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> List[int]:
        if self._version_registry is None or not self._auto_purge_retired:
            return []
        purged: List[int] = []
        if self._stale_version_retire_seconds > 0 and callable(
            getattr(self._version_registry, "reap_stale_versions", None)
        ):
            try:
                allocated_versions = sorted(
                    {
                        int(alloc["service_version"])
                        for alloc in (existing_allocations or {}).values()
                        if alloc.get("service_version") is not None
                    }
                )
                reports = (
                    self._version_registry.reap_stale_versions(
                        self._stale_version_retire_seconds,
                        10.0,
                        allocated_versions,
                        True,
                    )
                    or []
                )
                for report in reports:
                    ver = int(report["version"])
                    purged.append(ver)
                    logger.info(
                        "[Reconciler] Auto-retired & purged stale version %s after %ss empty "
                        "(control=%s session=%s cache=%s orphaned=%s)",
                        ver,
                        self._stale_version_retire_seconds,
                        report.get("deleted_control_keys", 0),
                        report.get("deleted_session_keys", 0),
                        report.get("deleted_cache_keys", 0),
                        report.get("cache_fingerprint_orphaned", False),
                    )
            except Exception:
                logger.debug("ClusterReconciler stale-version reap failed", exc_info=True)
        try:
            for rec in self._version_registry.list_versions() or []:
                if str(rec.get("state") or "") != "retired":
                    continue
                if rec.get("purged_ts") is not None:
                    continue
                ver = int(rec["version"])
                if ver in purged:
                    continue
                report = self._version_registry.purge_retired_version(ver, True)
                purged.append(ver)
                logger.info(
                    "[Reconciler] Purged retired version %s (control=%s session=%s cache=%s orphaned=%s)",
                    ver,
                    report.get("deleted_control_keys", 0),
                    report.get("deleted_session_keys", 0),
                    report.get("deleted_cache_keys", 0),
                    report.get("cache_fingerprint_orphaned", False),
                )
        except Exception:
            logger.debug("ClusterReconciler retired-version purge failed", exc_info=True)
        return purged

    def _publish_deletion_costs(
        self,
        leader_id: str,
        epoch: int,
        policy: Dict[str, Any],
        live_nodes: List[Dict[str, Any]],
        existing: Dict[str, Dict[str, Any]],
        draining_nodes: Dict[str, Dict[str, Any]],
    ) -> Dict[str, int]:
        planner = getattr(self._scheduler, "plan_cluster_scale_in", None)
        if not callable(planner) or not policy or not policy.get("groups"):
            return {}
        load_states = self._collect_load_states(existing)
        req = {"evict_allocation_count": 0, **self._version_scale_in_context()}
        try:
            plan = planner(
                policy,
                live_nodes,
                existing,
                load_states,
                req,
                draining_nodes,
            )
        except Exception:
            logger.debug("ClusterReconciler deletion-cost planning failed", exc_info=True)
            return {}
        costs = {
            str(nid): int(cost)
            for nid, cost in ((plan or {}).get("node_deletion_costs") or {}).items()
        }
        if costs != self._last_published_deletion_costs:
            setter = getattr(self._scheduler, "set_deletion_costs", None)
            if callable(setter):
                try:
                    setter(leader_id, epoch, costs)
                except Exception:
                    logger.debug("Failed publishing node_deletion_costs to Redis", exc_info=True)
            self._last_published_deletion_costs = dict(costs)
            if self._on_deletion_costs_updated is not None:
                try:
                    self._on_deletion_costs_updated(dict(costs))
                except Exception:
                    logger.warning("on_deletion_costs_updated hook failed", exc_info=True)
        return costs

    def reconcile_scale_in(
        self,
        scale_in_request: Dict[str, Any],
        *,
        now_ts: Optional[int] = None,
        drain_timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute stateful gang-level scale-in: select lowest-cost surplus/idle/cold gangs
        respecting `min_group_count` floors, coordinate multi-node `drain_allocation`, and
        atomically evict selected allocations."""
        summary: Dict[str, Any] = {
            "evicted": [],
            "selected_node_ids": [],
            "node_deletion_costs": {},
            "floor_violations": {},
            "skipped_reason": None,
        }
        resolved = self._resolve_leader()
        if resolved is None:
            summary["skipped_reason"] = "not_leader"
            return summary
        leader_id, epoch = resolved
        ts = int(time.time()) if now_ts is None else int(now_ts)
        policy = self._scheduler.get_allocation_policy()
        if not policy or not policy.get("groups"):
            summary["skipped_reason"] = "no_policy"
            return summary
        live_nodes = self._scheduler.live_nodes() or []
        existing = self._scheduler.list_allocations() or {}
        draining_nodes = self._list_draining_nodes()
        load_states = self._collect_load_states(existing)
        enriched_request = dict(scale_in_request)
        ver_ctx = self._version_scale_in_context()
        if "active_version" not in enriched_request and "active_version" in ver_ctx:
            enriched_request["active_version"] = ver_ctx["active_version"]
        if "draining_versions" not in enriched_request and "draining_versions" in ver_ctx:
            enriched_request["draining_versions"] = ver_ctx["draining_versions"]
        plan = self._scheduler.plan_cluster_scale_in(
            policy,
            live_nodes,
            existing,
            load_states,
            enriched_request,
            draining_nodes,
        )
        costs = {
            str(nid): int(cost)
            for nid, cost in ((plan or {}).get("node_deletion_costs") or {}).items()
        }
        summary["node_deletion_costs"] = costs
        summary["selected_node_ids"] = list((plan or {}).get("selected_node_ids") or [])
        summary["floor_violations"] = dict((plan or {}).get("floor_violations") or {})
        setter = getattr(self._scheduler, "set_deletion_costs", None)
        if callable(setter):
            try:
                setter(leader_id, epoch, costs)
                self._last_published_deletion_costs = dict(costs)
            except Exception:
                logger.debug("Failed publishing scale-in deletion costs", exc_info=True)
        if self._on_deletion_costs_updated is not None:
            try:
                self._on_deletion_costs_updated(dict(costs))
            except Exception:
                logger.warning("on_deletion_costs_updated hook failed", exc_info=True)

        effective_timeout = float(self._stop_timeout_s if drain_timeout_s is None else drain_timeout_s)
        selected_nodes_set = set(summary["selected_node_ids"])
        marker = getattr(self._scheduler, "mark_node_draining", None)
        if callable(marker):
            for nid in summary["selected_node_ids"]:
                try:
                    marker({
                        "node_id": nid,
                        "reason": "scale_in",
                        "requested_ts": ts,
                        "deadline_ts": ts + int(max(5.0, effective_timeout)),
                        "force": False,
                    })
                except Exception:
                    logger.debug("Failed marking scale-in node '%s' draining", nid, exc_info=True)

        with self._keep_leader_lease_alive(leader_id):
            for alloc in (plan or {}).get("selected_allocations") or []:
                alloc_id = str(alloc["allocation_id"])
                group_name = str(alloc.get("group_name") or "")
                peer_nodes = sorted({str(b["node_id"]) for b in (alloc.get("bundles") or [])})
                if self._on_before_fence_allocation is not None:
                    try:
                        self._on_before_fence_allocation(alloc_id, group_name)
                    except Exception:
                        logger.warning("on_before_fence_allocation failed for '%s'", alloc_id, exc_info=True)
                if not self._fence_surviving_nodes(
                    leader_id,
                    epoch,
                    alloc_id,
                    peer_nodes,
                    command_kind="drain_allocation",
                    timeout_seconds=effective_timeout,
                ):
                    continue
                self._scheduler.force_evict_degraded_allocation(leader_id, epoch, alloc_id)
                summary["evicted"].append(alloc_id)
                if self._on_allocation_evicted is not None:
                    try:
                        self._on_allocation_evicted(alloc_id, group_name)
                    except Exception:
                        logger.warning("on_allocation_evicted failed for '%s'", alloc_id, exc_info=True)
        return summary

    def reconcile_once(self, now_ts: Optional[int] = None) -> Dict[str, Any]:
        """Execute one deterministic fault-reclamation + ratio-allocation pass."""
        summary: Dict[str, Any] = {"evicted": [], "launched": [], "skipped_reason": None}
        resolved = self._resolve_leader()
        if resolved is None:
            summary["skipped_reason"] = "not_leader"
            return summary
        if not self._check_or_mark_full_reconciler():
            summary["skipped_reason"] = "full_reconciler_active"
            return summary
        leader_id, epoch = resolved
        ts = int(time.time()) if now_ts is None else int(now_ts)

        policy = self._scheduler.get_allocation_policy()
        grace_s = int((policy or {}).get("node_evict_grace_seconds", 30))
        cooldown_s = float((policy or {}).get("reconcile_cooldown_seconds", 5.0))

        # 1. Detect and reclaim dead-node degraded AND gracefully draining GangAllocations.
        degraded = self._scheduler.sync_degraded_allocations(leader_id, epoch, ts, grace_s) or []
        with self._keep_leader_lease_alive(leader_id):
            for item in degraded:
                if not item.get("ready_for_eviction"):
                    continue
                alloc_id = str(item["allocation_id"])
                group_name = str(item.get("group_name") or "")
                surviving = list(item.get("surviving_nodes") or [])
                dead = list(item.get("dead_nodes") or [])
                is_draining = bool(item.get("is_draining"))
                drain_deadline_ts = item.get("drain_deadline_ts")
                cmd_kind = "drain_allocation" if is_draining else "stop_allocation"
                cmd_timeout = self._stop_timeout_s
                if is_draining and drain_deadline_ts is not None:
                    remaining = max(2.0, float(int(drain_deadline_ts) - ts))
                    cmd_timeout = min(self._stop_timeout_s, remaining)
                logger.warning(
                    "[Reconciler] Allocation '%s' (group='%s') %s for %ss (dead=%s, draining=%s, live=%s) -> %s & reclaiming",
                    alloc_id,
                    group_name,
                    "draining" if is_draining else "degraded",
                    item.get("degraded_for_seconds"),
                    dead,
                    list(item.get("draining_nodes") or []),
                    surviving,
                    cmd_kind,
                )
                if self._on_before_fence_allocation is not None:
                    try:
                        self._on_before_fence_allocation(alloc_id, group_name)
                    except Exception:
                        logger.warning("on_before_fence_allocation callback failed for '%s'", alloc_id, exc_info=True)
                if not self._fence_surviving_nodes(
                    leader_id,
                    epoch,
                    alloc_id,
                    surviving,
                    command_kind=cmd_kind,
                    timeout_seconds=cmd_timeout,
                ):
                    continue
                self._scheduler.force_evict_degraded_allocation(leader_id, epoch, alloc_id)
                summary["evicted"].append(alloc_id)
                if self._on_allocation_evicted is not None:
                    try:
                        self._on_allocation_evicted(alloc_id, group_name)
                    except Exception:
                        logger.warning("on_allocation_evicted callback failed for '%s'", alloc_id, exc_info=True)

        # 2. Check membership debounce before launching new group replicas.
        live_nodes = self._scheduler.live_nodes() or []
        draining_nodes = self._list_draining_nodes()
        schedulable_nodes = [
            n for n in live_nodes if str(n.get("node_id")) not in draining_nodes
        ]
        cur_node_set = frozenset(str(n.get("node_id")) for n in schedulable_nodes)
        if self._last_node_set is None:
            self._last_node_set = cur_node_set
            self._last_membership_change_ts = float(ts)
        elif cur_node_set != self._last_node_set:
            self._last_node_set = cur_node_set
            self._last_membership_change_ts = float(ts)

        if not policy or not policy.get("groups"):
            summary["skipped_reason"] = "no_policy"
            return summary

        existing = self._scheduler.list_allocations() or {}
        purged_versions = self._purge_retired_versions_best_effort(existing)
        if purged_versions:
            summary["purged_versions"] = purged_versions
        summary["node_deletion_costs"] = self._publish_deletion_costs(
            leader_id,
            epoch,
            policy,
            live_nodes,
            existing,
            draining_nodes,
        )

        if self._launch_allocation_fn is None:
            return summary
        if self._is_scale_out_frozen_by_newer_version():
            summary["skipped_reason"] = "superseded_by_newer_version"
            return summary
        if cooldown_s > 0 and (float(ts) - self._last_membership_change_ts) < cooldown_s and not summary["evicted"]:
            summary["skipped_reason"] = "cooldown"
            return summary

        # 3. Ask Rust planner for any unmet floors or ratio-auto additions.
        effective_policy = dict(policy)
        if self._service_version is not None:
            effective_policy["service_version"] = self._service_version
        plan = self._scheduler.plan_cluster_allocations(effective_policy, schedulable_nodes, existing, epoch)
        with self._keep_leader_lease_alive(leader_id):
            for alloc in plan.get("planned") or []:
                alloc_id = str(alloc["allocation_id"])
                group_name = str(alloc["group_name"])
                try:
                    self._scheduler.commit_gang_allocation(leader_id, alloc)
                except Exception as exc:
                    logger.warning("[Reconciler] Failed committing planned allocation '%s': %s", alloc_id, exc)
                    continue
                try:
                    self._launch_allocation_fn(alloc)
                    summary["launched"].append(alloc_id)
                    logger.info(
                        "[Reconciler] Launched planned group '%s' allocation '%s' across %d bundle(s)",
                        group_name,
                        alloc_id,
                        len(alloc.get("bundles") or []),
                    )
                except Exception:
                    logger.exception(
                        "[Reconciler] Launch failed for '%s' (group='%s'); releasing GangAllocation",
                        alloc_id,
                        group_name,
                    )
                    try:
                        self._scheduler.release_gang_allocation(leader_id, epoch, alloc_id)
                    except Exception:
                        logger.warning("Failed rolling back GangAllocation '%s'", alloc_id, exc_info=True)
        return summary
