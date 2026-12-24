"""Launcher-side executor for dynamic role conversion.

Watches the Redis-backed native ``ResourceOperations`` journal and drives the
physical lifecycle for each conversion operation:
1. Wait for all targeted instances (entire execution groups) to acknowledge
   draining and complete their logical/quiet drain window.
2. Release all weights and KV resources on the retiring instances:
   - Close/terminate role workers (freeing SGLang/model weights and local KV)
   - Unpublish/evict Data Flow resources and terminate exclusive MM actors
     (or purge retired instance registrations on shared MM actors)
   - Confirm physical process exit and remove released Ray PlacementGroups
3. Launch replacement role replicas on the freed physical devices and wait
   for discovery readiness.
4. Commit the updated inventory via ``ResourceOperations.complete`` (or record
   explicit failure via ``record_failure`` without falsifying release fences).
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol

from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_CONVERSION_DRAIN_ACK_TIMEOUT_S,
    DEFAULT_CONVERSION_POLL_INTERVAL_S,
    DEFAULT_CONVERSION_QUIET_TIMEOUT_S,
    DEFAULT_CONVERSION_READY_TIMEOUT_S,
    DEFAULT_CONVERSION_RECEIPT_TIMEOUT_S,
    DEFAULT_CONVERSION_STOP_TIMEOUT_S,
    DEFAULT_ZMQ_PROBE_TIMEOUT_S,
)

logger = logging.getLogger("omni_flow.launch.resource_conversion")


class OperationAbortedError(RuntimeError):
    """Raised when an operator explicitly aborts an active conversion."""


@dataclass
class DrainReceipt:
    instance_id: str
    boot_id: str
    scope: Dict[str, str]
    admission_closed: bool = True
    serving_unpublished: bool = True
    process_exited: bool = True
    placement_released: bool = True

    def to_released_instance(self) -> Dict[str, Any]:
        return {
            "scope": dict(self.scope),
            "identity": {
                "instance_id": self.instance_id,
                "boot_id": self.boot_id,
            },
            "evidence": {
                "active_requests": 0,
                "active_sessions": 0,
                "compute_operations": 0,
                "business_callbacks": 0,
                "transfers": 0,
                "publications": 0,
                "physical_pins": 0,
                "instance_references": 0,
                "admission_closed": self.admission_closed,
                "serving_unpublished": self.serving_unpublished,
                "process_exited": self.process_exited,
                "placement_released": self.placement_released,
            },
        }


class ConversionJournal(Protocol):
    def active(self) -> Optional[Dict[str, Any]]: ...
    def drain_acknowledged(self, command: Dict[str, Any]) -> bool: ...
    def complete(self, operation_id: str, completion: Dict[str, Any]) -> Dict[str, Any]: ...
    def record_failure(self, operation_id: str, message: str) -> None: ...


@dataclass
class ManagedReplicaHandle:
    """Runtime handles owned by the launcher for one managed instance."""

    instance_id: str
    boot_id: str
    role: str
    role_actors: List[Any] = field(default_factory=list)
    exclusive_mm_actors: List[Any] = field(default_factory=list)
    shared_mm_clients: List[Any] = field(default_factory=list)
    placement_group: Any = None
    status_endpoint: Optional[tuple[str, int]] = None
    raw_actor: Optional[Any] = None


class RuntimeBackend(Protocol):
    """Abstracts Ray/MM/process teardown and launch so the state machine is
    independently testable without GPUs."""

    def wait_instance_quiet(
        self,
        instance_id: str,
        operation_id: str,
        quiet_period_seconds: int,
        timeout_s: float,
    ) -> None: ...

    def release_full_weights_and_kv(
        self,
        instance_id: str,
        handle: ManagedReplicaHandle,
    ) -> None: ...

    def terminate_and_reclaim_placement(
        self,
        instance_id: str,
        handle: ManagedReplicaHandle,
    ) -> None: ...

    def launch_replacement(
        self,
        role: str,
        resources: Dict[str, Any],
        scope: Dict[str, str],
    ) -> tuple[Dict[str, Any], ManagedReplicaHandle]: ...


class NodeAgentConversionBackend:
    """Ray-free conversion backend dispatching fenced commands through
    Redis `ClusterScheduler` to per-host `NodeAgent`s."""

    def __init__(
        self,
        scheduler: Any,
        leader_id: str,
        epoch_provider: Callable[[], int],
        *,
        launch_spec_fn: Callable[[str, Dict[str, Any], Dict[str, str]], Dict[str, Any]],
        wait_quiet_fn: Optional[Callable[[str, str, int, float], None]] = None,
        receipt_timeout_s: float = DEFAULT_CONVERSION_RECEIPT_TIMEOUT_S,
        retain_shared_weights: bool = True,
        status_probe_fn: Optional[Callable[[str, int, float], Dict[str, Any]]] = None,
        redis_connection: Optional[str] = None,
        ready_timeout_s: float = DEFAULT_CONVERSION_READY_TIMEOUT_S,
        on_retire_handle: Optional[Callable[[ManagedReplicaHandle], None]] = None,
        on_launched_handle: Optional[Callable[[str, ManagedReplicaHandle], None]] = None,
        on_prepare_nodes_for_replacement: Optional[
            Callable[[Dict[str, Any], Dict[str, Any]], Optional[Dict[str, Any]]]
        ] = None,
        on_rebind_recycled_companions: Optional[
            Callable[[List[Dict[str, Any]], Dict[str, Any], Dict[str, str], Dict[str, ManagedReplicaHandle], Any], None]
        ] = None,
        strict_leader_fencing: bool = False,
    ) -> None:
        self._scheduler = scheduler
        self._leader_id = leader_id
        self._epoch_provider = epoch_provider
        self._launch_spec_fn = launch_spec_fn
        self._wait_quiet_fn = wait_quiet_fn
        self._receipt_timeout_s = receipt_timeout_s
        self._retain_shared_weights = bool(retain_shared_weights)
        self._status_probe_fn = status_probe_fn
        self._redis_connection = redis_connection
        self._ready_timeout_s = float(ready_timeout_s)
        self._on_retire_handle = on_retire_handle
        self._on_launched_handle = on_launched_handle
        self._on_prepare_nodes_for_replacement = on_prepare_nodes_for_replacement
        self._on_rebind_recycled_companions = on_rebind_recycled_companions
        self._strict_leader_fencing = bool(strict_leader_fencing)

    def prepare_nodes_for_replacement(
        self, plan: Dict[str, Any], inventory: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if self._on_prepare_nodes_for_replacement is not None:
            return self._on_prepare_nodes_for_replacement(plan, inventory)
        return None

    def rebind_recycled_companions(
        self,
        specs: List[Dict[str, Any]],
        retired_map: Dict[str, Any],
        scope: Dict[str, str],
        handle_map: Dict[str, ManagedReplicaHandle],
        op_journal: Any,
    ) -> None:
        if self._on_rebind_recycled_companions is not None:
            self._on_rebind_recycled_companions(specs, retired_map, scope, handle_map, op_journal)

    def _resolve_leader_and_epoch(self) -> tuple[str, int]:
        from .worker import resolve_scheduler_leader
        return resolve_scheduler_leader(
            self._scheduler,
            self._leader_id,
            int(self._epoch_provider()),
            strict=self._strict_leader_fencing,
        )

    def _probe_role_status(self, host: str, port: int, timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> Dict[str, Any]:
        if self._status_probe_fn is not None:
            return self._status_probe_fn(host, port, timeout_s)
        from omni_flow.control_flow.sdk.transport_zmq import query_role_status
        return query_role_status(host, port, timeout=timeout_s)

    @staticmethod
    def _resolve_status_endpoint(instance_id: str, handle: Optional[ManagedReplicaHandle]) -> Optional[tuple[str, int]]:
        if handle is not None and handle.status_endpoint is not None:
            return handle.status_endpoint
        if ":" in instance_id:
            host, port_s = instance_id.rsplit(":", 1)
            if host and port_s.isdigit():
                return host, int(port_s)
        return None

    def wait_instance_quiet(
        self,
        instance_id: str,
        operation_id: str,
        quiet_period_seconds: int,
        timeout_s: float,
        handle: Optional[ManagedReplicaHandle] = None,
        control_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        if self._wait_quiet_fn is not None:
            self._wait_quiet_fn(instance_id, operation_id, quiet_period_seconds, timeout_s)
            return
        endpoint = self._resolve_status_endpoint(instance_id, handle)
        if endpoint is None:
            if quiet_period_seconds > 0:
                end_t = time.monotonic() + min(quiet_period_seconds, timeout_s)
                while time.monotonic() < end_t:
                    action = control_check() if callable(control_check) else None
                    if action == "abort":
                        raise OperationAbortedError(f"Operation '{operation_id}' aborted during quiet wait")
                    if action == "force_teardown":
                        return
                    time.sleep(min(0.15, max(0.0, end_t - time.monotonic())))
            return
        host, port = endpoint
        deadline = time.monotonic() + max(float(timeout_s), float(quiet_period_seconds) + 5.0)
        while True:
            action = control_check() if callable(control_check) else None
            if action == "abort":
                raise OperationAbortedError(f"Operation '{operation_id}' aborted while waiting for '{instance_id}'")
            if action == "force_teardown":
                logger.warning("Force-teardown requested for operation '%s'; skipping quiet wait on '%s'", operation_id, instance_id)
                return
            try:
                status = self._probe_role_status(host, port, 2.0)
            except Exception as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out probing role status for '{instance_id}' during drain ({exc})"
                    ) from exc
                time.sleep(0.15)
                continue
            receiver = status.get("resource_receiver")
            running = int(status.get("running_requests", 0) or 0)
            if isinstance(receiver, dict):
                if receiver.get("operation_id") == operation_id and bool(receiver.get("admission_quiet")) and running == 0:
                    return
                if receiver.get("last_error") and int(receiver.get("consecutive_errors", 0) or 0) >= 20:
                    raise RuntimeError(
                        f"ResourceReceiver on '{instance_id}' failed during drain: {receiver.get('last_error')}"
                    )
            elif status.get("status") == "draining" and running == 0:
                if quiet_period_seconds > 0:
                    end_t = time.monotonic() + min(quiet_period_seconds, max(0.0, deadline - time.monotonic()))
                    while time.monotonic() < end_t:
                        action = control_check() if callable(control_check) else None
                        if action == "abort":
                            raise OperationAbortedError(f"Operation '{operation_id}' aborted during quiet wait")
                        if action == "force_teardown":
                            return
                        time.sleep(min(0.15, max(0.0, end_t - time.monotonic())))
                    try:
                        recheck = self._probe_role_status(host, port, 2.0)
                        if int(recheck.get("running_requests", 0) or 0) > 0:
                            continue
                    except Exception:
                        pass
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Instance '{instance_id}' did not reach admission_quiet for operation '{operation_id}' "
                    f"(running_requests={running}, receiver={receiver})"
                )
            time.sleep(0.15)

    def release_full_weights_and_kv(
        self,
        instance_id: str,
        handle: ManagedReplicaHandle,
    ) -> None:
        # When shared MM retains resident weights across role conversion, only
        # unpublish/clear this retiring instance's KV/serving registrations;
        # replacement roles reconcile weights by strategy prefix on startup.
        method_order = (
            ("unpublish_instance",)
            if self._retain_shared_weights
            else ("unpublish_instance", "clear_all", "shutdown")
        )
        for mm_client in handle.shared_mm_clients:
            for method_name in method_order:
                method = getattr(mm_client, method_name, None)
                if callable(method):
                    method()
                    break

    def terminate_and_reclaim_placement(
        self,
        instance_id: str,
        handle: ManagedReplicaHandle,
    ) -> None:
        import uuid
        if self._on_retire_handle is not None:
            try:
                self._on_retire_handle(handle)
            except Exception:
                logger.warning("on_retire_handle callback failed for %s", instance_id, exc_info=True)
        leader_id, epoch = self._resolve_leader_and_epoch()
        # Stop role processes first, then exclusive MM processes, then release gang allocation.
        for proc in [*handle.role_actors, *handle.exclusive_mm_actors]:
            if isinstance(proc, dict):
                node_id = proc["node_id"]
                cmd_id = f"stop-{uuid.uuid4().hex[:12]}"
                self._scheduler.dispatch_command(
                    leader_id,
                    epoch,
                    node_id,
                    {
                        "kind": "stop_process",
                        "command_id": cmd_id,
                        "epoch": epoch,
                        "process_id": proc["process_id"],
                        "owner_token": proc.get("owner_token", ""),
                        "timeout_seconds": 30,
                    },
                )
                self._wait_receipt(cmd_id)
            else:
                from .process_fence import terminate_actors
                terminate_actors([proc], timeout=30.0)
        handle.role_actors.clear()
        handle.exclusive_mm_actors.clear()
        handle.raw_actor = None
        if handle.placement_group is not None:
            self._scheduler.release_gang_allocation(
                leader_id, epoch, str(handle.placement_group)
            )
            handle.placement_group = None

    def _wait_ready_redis_payload(self, ready_redis_key: str, timeout_s: float) -> Dict[str, Any]:
        import json as _json
        from omni_flow.utils.redis_management.deployment import connect_primary_client

        deadline = time.monotonic() + max(5.0, float(timeout_s))
        client = None
        try:
            while True:
                if client is None:
                    try:
                        client = connect_primary_client(
                            self._redis_connection,
                            socket_timeout=5.0,
                            socket_connect_timeout=5.0,
                        )
                    except Exception as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out connecting to Redis while waiting for '{ready_redis_key}' ({exc})"
                            ) from exc
                        time.sleep(0.25)
                        continue
                try:
                    raw = client.get(ready_redis_key)
                except Exception as exc:
                    try:
                        client.close()
                    except Exception:
                        pass
                    client = None
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out reading readiness key '{ready_redis_key}' during Redis failover ({exc})"
                        ) from exc
                    time.sleep(0.25)
                    continue
                if raw:
                    payload = _json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    if payload.get("ready") is False:
                        raise RuntimeError(
                            f"Replacement role startup failed ({ready_redis_key}): {payload.get('error')}"
                        )
                    if payload.get("ready") is True:
                        return payload
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for replacement role readiness key '{ready_redis_key}'"
                    )
                time.sleep(0.1)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def _wait_live_descriptor(
        self,
        host: str,
        port: int,
        timeout_s: float,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + max(5.0, float(timeout_s))
        last_err: Optional[str] = None
        while True:
            try:
                status = self._probe_role_status(host, port, 3.0)
                desc = status.get("resource_descriptor") if isinstance(status, dict) else None
                if isinstance(desc, dict) and status.get("ready") is True:
                    return desc
                last_err = f"status not ready yet: ready={status.get('ready') if isinstance(status, dict) else None}"
            except Exception as exc:
                last_err = str(exc)
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for replacement descriptor at {host}:{port} ({last_err})"
                )
            time.sleep(0.1)

    def launch_replacement(
        self,
        role: str,
        resources: Dict[str, Any],
        scope: Dict[str, str],
    ) -> tuple[Dict[str, Any], ManagedReplicaHandle]:
        import uuid
        leader_id, epoch = self._resolve_leader_and_epoch()
        spec = self._launch_spec_fn(role, resources, scope)
        node_id = spec["node_id"]
        env = dict(spec.get("env", {}))
        owner_token = str(spec.get("owner_token") or env.get("OMNI_FLOW_DEPLOY_PROCESS_OWNER") or "")
        local_handle = None
        if callable(spec.get("local_launch_fn")):
            local_handle = spec["local_launch_fn"]()
            role_actors: List[Any] = [local_handle]
            pid = None
        else:
            cmd_id = f"start-{uuid.uuid4().hex[:12]}"
            self._scheduler.dispatch_command(
                leader_id,
                epoch,
                node_id,
                {
                    "kind": "start_process",
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "process_id": spec["process_id"],
                    "allocation_id": spec["allocation_id"],
                    "role": role,
                    "layer": int(spec.get("layer", 0)),
                    "executable": spec["executable"],
                    "args": list(spec.get("args", [])),
                    "env": env,
                    "accelerator_ids": list(spec.get("accelerator_ids", [])),
                },
            )
            receipt = self._wait_receipt(cmd_id)
            pid = receipt.get("pid")
            role_actors = [{
                "node_id": node_id,
                "process_id": spec["process_id"],
                "owner_token": owner_token,
            }]

        status_endpoint = spec.get("status_endpoint")
        descriptor = spec.get("descriptor")
        try:
            if descriptor is None:
                ready_key = spec.get("ready_redis_key")
                if local_handle is not None:
                    deadline = time.monotonic() + self._ready_timeout_s
                    while not local_handle.is_ready():
                        if not local_handle.is_alive():
                            raise RuntimeError(f"Local replacement role '{role}' exited before ready")
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for local replacement role '{role}'")
                        time.sleep(0.1)
                    status_endpoint = local_handle.get_status_endpoint()
                elif ready_key:
                    ready_payload = self._wait_ready_redis_payload(ready_key, self._ready_timeout_s)
                    ep = ready_payload.get("status_endpoint")
                    if isinstance(ep, (list, tuple)) and len(ep) == 2 and ep[0] and ep[1]:
                        status_endpoint = (str(ep[0]), int(ep[1]))
                if status_endpoint is None:
                    raise RuntimeError(
                        f"Replacement role '{role}' on node '{node_id}' reported ready without status_endpoint"
                    )
                descriptor = self._wait_live_descriptor(
                    status_endpoint[0], status_endpoint[1], self._ready_timeout_s
                )
                if local_handle is None:
                    from .worker import RemoteProcessRoleHandle
                    local_handle = RemoteProcessRoleHandle(
                        name=spec["process_id"],
                        node_id=node_id,
                        owner_token=owner_token,
                        process_id=spec["process_id"],
                        scheduler=self._scheduler,
                        leader_id=leader_id,
                        epoch=epoch,
                        pid=pid,
                        ready_redis_key=ready_key,
                        redis_connection=self._redis_connection,
                    )
                    local_handle._omni_status_endpoint = status_endpoint
                    local_handle._ready_confirmed = True
        except BaseException:
            # Terminate half-started replacement immediately so GPU/NPU memory does not leak.
            try:
                cleanup_handle = ManagedReplicaHandle(
                    instance_id=str(spec.get("process_id") or role),
                    boot_id="",
                    role=role,
                    role_actors=list(role_actors),
                    raw_actor=local_handle,
                )
                self.terminate_and_reclaim_placement(cleanup_handle.instance_id, cleanup_handle)
            except Exception:
                logger.warning(
                    "Failed terminating half-started replacement role '%s' on node '%s'",
                    role,
                    node_id,
                    exc_info=True,
                )
            raise

        owns_allocation = spec.get("owns_allocation", spec.get("descriptor") is not None)
        handle = ManagedReplicaHandle(
            instance_id=descriptor["identity"]["instance_id"],
            boot_id=descriptor["identity"]["boot_id"],
            role=role,
            role_actors=role_actors,
            shared_mm_clients=list(spec.get("shared_mm_clients") or []),
            placement_group=spec.get("allocation_id") if owns_allocation else None,
            status_endpoint=status_endpoint,
            raw_actor=local_handle,
        )
        if self._on_launched_handle is not None:
            try:
                self._on_launched_handle(role, handle)
            except Exception:
                logger.warning("on_launched_handle callback failed for %s", handle.instance_id, exc_info=True)
        return descriptor, handle

    def _wait_receipt(self, command_id: str) -> Dict[str, Any]:
        deadline = time.monotonic() + self._receipt_timeout_s
        while True:
            receipt = self._scheduler.get_receipt(command_id)
            if receipt is not None:
                if not receipt.get("ok"):
                    raise RuntimeError(f"NodeAgent command {command_id} failed: {receipt.get('error')}")
                return receipt
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for NodeAgent receipt {command_id}")
            time.sleep(0.05)


class ResourceConversionExecutor:
    """Executes one serialized conversion operation at a time per resource group."""

    def __init__(
        self,
        journal: ConversionJournal,
        backend: RuntimeBackend,
        handles: Dict[str, ManagedReplicaHandle],
        *,
        poll_interval_s: float = DEFAULT_CONVERSION_POLL_INTERVAL_S,
        drain_ack_timeout_s: float = DEFAULT_CONVERSION_DRAIN_ACK_TIMEOUT_S,
        quiet_timeout_s: float = DEFAULT_CONVERSION_QUIET_TIMEOUT_S,
        on_post_failure_reconcile: Optional[Callable[[], None]] = None,
        on_operation_settled: Optional[Callable[[], None]] = None,
    ) -> None:
        self._journal = journal
        self._backend = backend
        self._handles = handles
        self._poll_interval_s = poll_interval_s
        self._drain_ack_timeout_s = drain_ack_timeout_s
        self._quiet_timeout_s = quiet_timeout_s
        self._on_post_failure_reconcile = on_post_failure_reconcile
        self._on_operation_settled = on_operation_settled
        self._executing = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_executing(self) -> bool:
        return self._executing.is_set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="omni-resource-conversion-executor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                logger.exception("Resource conversion poll iteration failed")
            self._stop.wait(self._poll_interval_s)

    def poll_once(self) -> Optional[Dict[str, Any]]:
        operation = self._journal.active()
        if operation is None:
            return None
        return self.execute_operation(operation)

    def execute_operation(self, operation: Dict[str, Any]) -> Dict[str, Any]:
        self._executing.set()
        try:
            return self._execute_operation_inner(operation)
        finally:
            self._executing.clear()
            if callable(self._on_operation_settled):
                try:
                    self._on_operation_settled()
                except Exception:
                    logger.debug("on_operation_settled callback failed", exc_info=True)

    def _execute_operation_inner(self, operation: Dict[str, Any]) -> Dict[str, Any]:
        op_id = operation["operation_id"]
        plan = operation["plan"]
        inventory = operation["inventory"]
        scope = inventory["scope"]
        drain_policy = plan.get("drain_policy") or {"quiet_period_seconds": 300}
        quiet_seconds = int(drain_policy.get("quiet_period_seconds", 300))
        physical_mutated = False
        forced_teardown = False
        recycle_companion_specs: List[Dict[str, Any]] = []
        companion_released: Dict[str, Any] = {}
        launched_handles: List[ManagedReplicaHandle] = []
        started_wall = time.time()
        remove_list = plan.get("remove") or []
        add_demands = list(plan.get("add") or [])
        remove_roles = sorted({
            str((inventory.get("instances") or {}).get(c["instance"]["instance_id"], {}).get("role", ""))
            for c in remove_list
        } - {""})
        add_roles = sorted({str(d.get("role", "")) for d in add_demands} - {""})

        def _publish_phase(phase_name: str, **extra: Any) -> None:
            setter = getattr(self._journal, "set_operation_phase", None)
            if not callable(setter):
                return
            body = {
                "phase": phase_name,
                "started_at": started_wall,
                "updated_at": time.time(),
                "quiet_period_seconds": quiet_seconds,
                "remove_total": len(remove_list),
                "add_total": len(add_demands),
                "remove_roles": remove_roles,
                "add_roles": add_roles,
                **extra,
            }
            try:
                setter(op_id, body)
            except Exception:
                logger.debug("Ignoring non-fatal set_operation_phase failure for %s", op_id, exc_info=True)

        def _read_control_action() -> Optional[str]:
            if self._stop.is_set():
                return "abort"
            getter = getattr(self._journal, "operation_control", None)
            if not callable(getter):
                return None
            try:
                ctrl = getter(op_id)
            except Exception:
                return None
            if isinstance(ctrl, dict):
                act = ctrl.get("action")
                if isinstance(act, str) and act:
                    return act
            return None

        try:
            # Phase 1: Wait for every targeted instance to acknowledge draining.
            if remove_list:
                _publish_phase(
                    "draining_wait",
                    quiet_deadline_at=started_wall + max(0, quiet_seconds),
                    drain_ack_count=0,
                )
            for candidate in remove_list:
                target = candidate["instance"]
                inst_id = target["instance_id"]
                member = inventory["instances"][inst_id]
                command = {
                    "scope": scope,
                    "operation_id": op_id,
                    "target": target,
                    "role": member["role"],
                    "policy": drain_policy,
                }
                try:
                    ack_result = self._wait_drain_ack(command, control_check=_read_control_action)
                except TypeError:
                    ack_result = self._wait_drain_ack(command)
                if ack_result == "force_teardown":
                    forced_teardown = True
                    break

            # Phase 2A: Verify handles exist and wait for ALL targeted instances
            # to reach quiet drain BEFORE tearing down any physical process so a
            # drain timeout leaves the cluster completely unmutated.
            resolved_removals: List[tuple[Dict[str, Any], str, ManagedReplicaHandle]] = []
            for candidate in remove_list:
                target = candidate["instance"]
                inst_id = target["instance_id"]
                handle = self._handles.get(inst_id)
                if handle is None:
                    raise RuntimeError(
                        f"no launcher handle registered for retiring instance '{inst_id}'"
                    )
                resolved_removals.append((target, inst_id, handle))

            if resolved_removals and not forced_teardown:
                _publish_phase(
                    "draining_wait",
                    quiet_deadline_at=time.time() + max(0, quiet_seconds),
                    drain_ack_count=len(resolved_removals),
                )

            def _wait_quiet_one(item: tuple[Dict[str, Any], str, ManagedReplicaHandle]) -> None:
                _, inst_id, handle = item
                try:
                    self._backend.wait_instance_quiet(
                        inst_id,
                        op_id,
                        quiet_seconds,
                        self._quiet_timeout_s,
                        handle=handle,
                        control_check=_read_control_action,
                    )
                except TypeError:
                    try:
                        self._backend.wait_instance_quiet(
                            inst_id, op_id, quiet_seconds, self._quiet_timeout_s, handle=handle
                        )
                    except TypeError:
                        self._backend.wait_instance_quiet(
                            inst_id, op_id, quiet_seconds, self._quiet_timeout_s
                        )

            if forced_teardown:
                logger.warning("Operation %s skipping quiet drain via force_teardown", op_id)
            elif len(resolved_removals) == 1:
                _wait_quiet_one(resolved_removals[0])
            elif len(resolved_removals) > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(resolved_removals)
                ) as pool:
                    futs = [pool.submit(_wait_quiet_one, item) for item in resolved_removals]
                    first_err: Optional[BaseException] = None
                    for fut in futs:
                        try:
                            fut.result()
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    if first_err is not None:
                        raise first_err

            # Phase 2B: Perform full weight/KV release and physical process/PG teardown.
            if _read_control_action() == "abort":
                raise OperationAbortedError(f"Operation '{op_id}' aborted before teardown")
            released: Dict[str, Any] = {}
            if resolved_removals:
                physical_mutated = True
                _publish_phase(
                    "tearing_down",
                    released_count=0,
                    forced=forced_teardown or (_read_control_action() == "force_teardown"),
                )

            def _teardown_one(item: tuple[Dict[str, Any], str, ManagedReplicaHandle]) -> tuple[Dict[str, Any], str]:
                target, inst_id, handle = item
                self._backend.release_full_weights_and_kv(inst_id, handle)
                self._backend.terminate_and_reclaim_placement(inst_id, handle)
                return target, inst_id

            teardown_done: List[tuple[Dict[str, Any], str]] = []
            if len(resolved_removals) == 1:
                teardown_done.append(_teardown_one(resolved_removals[0]))
            elif len(resolved_removals) > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(resolved_removals)
                ) as pool:
                    futs = [pool.submit(_teardown_one, item) for item in resolved_removals]
                    first_err = None
                    for fut in futs:
                        try:
                            teardown_done.append(fut.result())
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    if first_err is not None:
                        for _, inst_id in teardown_done:
                            self._handles.pop(inst_id, None)
                        raise first_err
            for target, inst_id in teardown_done:
                self._handles.pop(inst_id, None)
                released[inst_id] = DrainReceipt(
                    instance_id=inst_id,
                    boot_id=target["boot_id"],
                    scope=scope,
                ).to_released_instance()

            prepare_nodes = getattr(self._backend, "prepare_nodes_for_replacement", None)
            if callable(prepare_nodes):
                prepare_info = prepare_nodes(plan, inventory)
                if isinstance(prepare_info, dict):
                    recycle_companion_specs = list(prepare_info.get("relaunch_companions") or [])
                    companion_released = dict(prepare_info.get("retired_companions") or {})

            # Phase 3: Launch replacement replicas on the freed physical devices.
            if _read_control_action() == "abort":
                if not physical_mutated:
                    raise OperationAbortedError(f"Operation '{op_id}' aborted before launch")
                logger.warning(
                    "Ignoring late abort for operation '%s' after physical teardown; completing launch to avoid capacity loss",
                    op_id,
                )
            if add_demands:
                _publish_phase("launching", launched_count=0, released_count=len(released))
            launched: List[Dict[str, Any]] = []
            if len(add_demands) == 1:
                demand = add_demands[0]
                descriptor, new_handle = self._backend.launch_replacement(
                    demand["role"], demand["resources"], scope
                )
                self._handles[new_handle.instance_id] = new_handle
                launched_handles.append(new_handle)
                launched.append(descriptor)
            elif len(add_demands) > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(add_demands)
                ) as pool:
                    futs = [
                        pool.submit(
                            self._backend.launch_replacement,
                            demand["role"],
                            demand["resources"],
                            scope,
                        )
                        for demand in add_demands
                    ]
                    ordered_results: List[Optional[tuple[Dict[str, Any], ManagedReplicaHandle]]] = [
                        None
                    ] * len(add_demands)
                    first_err = None
                    for idx, fut in enumerate(futs):
                        try:
                            ordered_results[idx] = fut.result()
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    for item in ordered_results:
                        if item is None:
                            continue
                        descriptor, new_handle = item
                        self._handles[new_handle.instance_id] = new_handle
                        launched_handles.append(new_handle)
                        launched.append(descriptor)
                    if first_err is not None:
                        raise first_err

            # Phase 4: Atomically commit new inventory in Redis.
            if _read_control_action() == "abort":
                if not physical_mutated:
                    raise OperationAbortedError(f"Operation '{op_id}' aborted before commit")
                logger.warning(
                    "Ignoring late abort for operation '%s' before inventory commit; committing launched replacements",
                    op_id,
                )
            _publish_phase("committing", launched_count=len(launched), released_count=len(released))
            completion = {
                "released": released,
                "launched": launched,
            }
            committed = self._journal.complete(op_id, completion)

            # If an MM daemon was recycled on a node that also hosts co-located
            # CPU-only roles (e.g. entry / vision_encoder), rebind those roles
            # against the fresh MM daemon without failing the committed GPU plan.
            if recycle_companion_specs:
                rebind_cb = getattr(self._backend, "rebind_recycled_companions", None)
                if callable(rebind_cb):
                    rebind_cb(recycle_companion_specs, companion_released, scope, self._handles, self._journal)
            return committed
        except Exception as exc:
            logger.exception("Resource conversion %s failed: %s", op_id, exc)
            # Roll back any uncommitted partial replacements so they do not
            # linger as unmanaged serving replicas outside DeploymentInventory.
            for partial in reversed(launched_handles):
                try:
                    self._backend.terminate_and_reclaim_placement(partial.instance_id, partial)
                except Exception:
                    logger.warning(
                        "Failed cleaning up partial replacement '%s' after conversion failure",
                        partial.instance_id,
                        exc_info=True,
                    )
                self._handles.pop(partial.instance_id, None)
            try:
                try:
                    self._journal.record_failure(op_id, str(exc), keep_reserved=physical_mutated)
                except TypeError:
                    self._journal.record_failure(op_id, str(exc))
            except Exception:
                logger.exception("Failed to record conversion failure for %s", op_id)
            # Restore detached CPU companions after an MM recycle even if GPU
            # replacement failed, so co-located entry/encoder roles do not stay dead.
            if recycle_companion_specs:
                rebind_cb = getattr(self._backend, "rebind_recycled_companions", None)
                if callable(rebind_cb):
                    try:
                        rebind_cb(
                            recycle_companion_specs,
                            companion_released,
                            scope,
                            self._handles,
                            None,
                        )
                    except Exception:
                        logger.warning(
                            "Failed restoring detached CPU companions after failed conversion %s",
                            op_id,
                            exc_info=True,
                        )
            if physical_mutated and callable(self._on_post_failure_reconcile):
                try:
                    self._on_post_failure_reconcile()
                except Exception:
                    logger.warning(
                        "Post-failure inventory reconciliation failed after conversion %s; reservation remains fail-closed",
                        op_id,
                        exc_info=True,
                    )
            raise

    def _wait_drain_ack(
        self,
        command: Dict[str, Any],
        *,
        control_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> Optional[str]:
        deadline = time.monotonic() + self._drain_ack_timeout_s
        while True:
            if self._stop.is_set():
                raise OperationAbortedError(
                    f"Operation '{command['operation_id']}' aborted due to executor shutdown"
                )
            action = control_check() if callable(control_check) else None
            if action == "abort":
                raise OperationAbortedError(
                    f"Operation '{command['operation_id']}' aborted while waiting for drain ack"
                )
            if action == "force_teardown":
                return "force_teardown"
            if self._journal.drain_acknowledged(command):
                return None
            if time.monotonic() >= deadline:
                target = command["target"]["instance_id"]
                raise TimeoutError(
                    f"instance '{target}' did not acknowledge drain for operation {command['operation_id']}"
                )
            time.sleep(min(0.1, self._poll_interval_s))
