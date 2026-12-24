"""Ray-free per-host NodeAgent and leader-elected cluster coordinator.

Replaces Ray Head (GCS) + RayWorkerGroup + PlacementGroup with:
- Local OS subprocess management per host (`CUDA_VISIBLE_DEVICES`, CPU affinity,
  process group isolation, and Rust `NativeProcessFence` physical drain).
- Redis-backed `ClusterScheduler` for node discovery, monotonic fencing-epoch
  leader election, atomic multi-node Gang allocation (EP16/EP32), and layer
  co-location on shared GPUs.
- Automatic crash detection and restart supervision without any single-point
  Ray Head.
"""

from __future__ import annotations

import os
import hmac
import ipaddress
import json
import math
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_NODE_AGENT_ALLOCATION_DRAIN_TIMEOUT_S,
    DEFAULT_NODE_AGENT_GRACEFUL_DRAIN_TIMEOUT_S,
    DEFAULT_NODE_AGENT_HEALTH_HOST,
    DEFAULT_NODE_AGENT_HEALTH_PORT,
    DEFAULT_NODE_AGENT_HEARTBEAT_TTL_S,
    DEFAULT_NODE_AGENT_LEASE_TTL_MS,
    DEFAULT_NODE_AGENT_MAX_RESTARTS,
    DEFAULT_NODE_AGENT_POLL_INTERVAL_S,
    DEFAULT_NODE_AGENT_STOP_TIMEOUT_S,
    DEFAULT_RECONCILER_POLL_INTERVAL_S,
    DEFAULT_ZMQ_PROBE_TIMEOUT_S,
    ENV_DEPLOY_PROCESS_OWNER as OWNER_ENV,
    ENV_HEALTH_ENDPOINT_FILE as HEALTH_ENDPOINT_FILE_ENV,
)

logger = logging.getLogger("omni_flow.launch.node_agent")


class SchedulerClient(Protocol):
    def try_acquire_or_renew_leader(self, candidate_id: str, lease_ttl_ms: int) -> Optional[Dict[str, Any]]: ...
    def current_leader(self) -> Optional[Dict[str, Any]]: ...
    def heartbeat_node(self, node: Dict[str, Any], ttl_seconds: int) -> None: ...
    def live_nodes(self) -> List[Dict[str, Any]]: ...
    def list_allocations(self) -> Dict[str, Dict[str, Any]]: ...
    def plan_gang_allocation(
        self,
        request: Dict[str, Any],
        nodes: List[Dict[str, Any]],
        occupied_devices: Dict[str, List[int]],
        occupied_cpu: Dict[str, int],
        epoch: int,
    ) -> Dict[str, Any]: ...
    def commit_gang_allocation(self, leader_id: str, allocation: Dict[str, Any]) -> None: ...
    def attach_member(self, leader_id: str, epoch: int, allocation_id: str, member_id: str) -> None: ...
    def release_gang_allocation(self, leader_id: str, epoch: int, allocation_id: str) -> None: ...
    def dispatch_command(self, leader_id: str, epoch: int, node_id: str, command: Dict[str, Any]) -> None: ...
    def pop_command(self, node_id: str) -> Optional[Dict[str, Any]]: ...
    def publish_receipt(self, receipt: Dict[str, Any]) -> None: ...
    def get_receipt(self, command_id: str) -> Optional[Dict[str, Any]]: ...
    def report_node_processes(self, node_id: str, records: List[Dict[str, Any]], ttl_seconds: int) -> None: ...
    def get_node_processes(self, node_id: str) -> List[Dict[str, Any]]: ...
    def sync_degraded_allocations(self, leader_id: str, epoch: int, now_ts: int, grace_seconds: int) -> List[Dict[str, Any]]: ...
    def force_evict_degraded_allocation(self, leader_id: str, epoch: int, allocation_id: str) -> None: ...
    def set_allocation_policy(self, policy: Dict[str, Any]) -> None: ...
    def get_allocation_policy(self) -> Optional[Dict[str, Any]]: ...
    def plan_cluster_allocations(
        self,
        policy: Dict[str, Any],
        nodes: List[Dict[str, Any]],
        existing_allocations: Dict[str, Dict[str, Any]],
        epoch: int,
    ) -> Dict[str, Any]: ...
    def cluster_pool_snapshot(self, now_ts: Optional[int] = None) -> Dict[str, Any]: ...
    def mark_node_draining(self, notice: Dict[str, Any]) -> None: ...
    def clear_node_draining(self, node_id: str) -> None: ...
    def list_draining_nodes(self) -> Dict[str, Dict[str, Any]]: ...
    def deregister_node(self, node_id: str) -> None: ...
    def plan_cluster_scale_in(
        self,
        policy: Dict[str, Any],
        nodes: List[Dict[str, Any]],
        existing_allocations: Dict[str, Dict[str, Any]],
        load_states: Dict[str, Dict[str, Any]],
        request: Dict[str, Any],
        draining_nodes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]: ...
    def set_deletion_costs(self, leader_id: str, epoch: int, costs: Dict[str, int]) -> None: ...
    def get_deletion_costs(self) -> Dict[str, int]: ...


@dataclass
class ManagedProcess:
    process_id: str
    allocation_id: str
    role: str
    layer: int
    owner_token: str
    executable: str
    args: List[str]
    env: Dict[str, str]
    accelerator_ids: List[int]
    popen: Optional[subprocess.Popen] = None
    restart_count: int = 0
    last_start_ts: float = field(default_factory=time.monotonic)
    intentional_stop: bool = False
    crash_reported: bool = False
    kind: str = "role"  # "role" or "mm"
    health_endpoint: Optional[str] = None  # ZMQ "ip:port" for role, Unix socket path for mm
    health_endpoint_file: Optional[str] = None
    node_world_size: int = 1
    supervised_by_monitor: bool = False


def _default_host_ip() -> str:
    env_ip = os.environ.get("OMNI_FLOW_HOST_IP", "").strip("[] ")
    if env_ip:
        return env_ip
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _local_nonloopback_ipv4s(primary: str) -> List[str]:
    """Discover all non-loopback IPv4 addresses on this host (multi-NIC peers)."""
    import ipaddress
    addrs = []
    if primary:
        addrs.append(primary.strip("[] "))
    try:
        out = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        if out.returncode == 0:
            for line in out.stdout.splitlines():
                parts = line.split()
                for idx, tok in enumerate(parts):
                    if tok == "inet" and idx + 1 < len(parts):
                        candidate = parts[idx + 1].split("/", 1)[0]
                        try:
                            ip = ipaddress.ip_address(candidate)
                            if not ip.is_loopback and not ip.is_unspecified:
                                addrs.append(str(ip))
                        except ValueError:
                            pass
    except Exception:
        pass
    seen: List[str] = []
    for item in addrs:
        if item and item not in seen:
            seen.append(item)
    return seen


def _parse_visible_device_ids(raw: str) -> List[int]:
    text = (raw or "").strip()
    if not text or text in {"-1", "none", "None", "N/A"}:
        return []
    ids: List[int] = []
    for token in text.split(","):
        token = token.strip()
        if token.isdigit():
            ids.append(int(token))
    return ids


def _probe_local_accelerators() -> tuple[str, List[int]]:
    explicit_kind = os.environ.get("OMNI_FLOW_ACCELERATOR_KIND", "").strip().upper()
    explicit_ids = _parse_visible_device_ids(os.environ.get("OMNI_FLOW_ACCELERATOR_IDS", ""))
    if explicit_kind and explicit_ids:
        return explicit_kind, explicit_ids

    from omni_flow.deploy.launch.worker import ACCELERATOR_VISIBILITY_ENV_ORDER

    for env_key, kind in ACCELERATOR_VISIBILITY_ENV_ORDER:
        ids = _parse_visible_device_ids(os.environ.get(env_key, ""))
        if ids:
            return explicit_kind or kind.value, ids
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode()
        ids = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
        if ids:
            return "GPU", ids
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-l"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode()
        npu_ids: List[int] = []
        for line in out.splitlines():
            if "NPU ID" in line and ":" in line:
                val = line.split(":", 1)[1].strip()
                if val.isdigit():
                    npu_ids.append(int(val))
        if npu_ids:
            return "NPU", sorted(set(npu_ids))
    except Exception:
        pass
    try:
        davinci_ids = sorted(
            int(entry.name[len("davinci"):])
            for entry in os.scandir("/dev")
            if entry.name.startswith("davinci") and entry.name[len("davinci"):].isdigit()
        )
        if davinci_ids:
            return "NPU", davinci_ids
    except OSError:
        pass
    return "", []


def _drain_local_owner(owner_token: str, timeout_seconds: float) -> None:
    try:
        from omni_flow.control_flow._native import native_process_drain_owned
        native_process_drain_owned([owner_token], float(timeout_seconds))
    except ImportError:
        # Fallback for environments without compiled native extension during CPU unit tests.
        pass


def _capture_local_fence(owner_token: str) -> Any:
    if not owner_token:
        return None
    try:
        from omni_flow.control_flow._native import NativeProcessFence
        return NativeProcessFence([owner_token])
    except ImportError:
        return None


def run_mm_socket_probe(
    socket_path: str,
    probe_fn: Callable[[Any], Any],
    *,
    timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S,
    thread_name: str = "omni-mm-health-probe",
) -> tuple[bool, Any]:
    """Run one bounded native MM socket RPC in a daemon thread, closing the client on timeout."""
    try:
        import omni_flow_data_flow_v2_native as df_native
    except ImportError as exc:
        return False, RuntimeError(f"native MM client unavailable: {exc}")

    result_box: List[tuple[bool, Any]] = []
    client_box: List[Any] = []
    done = threading.Event()

    def _probe() -> None:
        client = None
        try:
            client = df_native.Client(socket_path)
            client_box.append(client)
            result_box.append((True, probe_fn(client)))
        except Exception as exc:
            result_box.append((False, exc))
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            done.set()

    worker = threading.Thread(target=_probe, name=thread_name, daemon=True)
    worker.start()
    if not done.wait(timeout=max(0.1, float(timeout_s))):
        if client_box:
            try:
                client_box[0].close()
            except Exception:
                pass
        return False, TimeoutError(f"mm health RPC timed out after {timeout_s:.1f}s")
    return result_box[0] if result_box else (False, RuntimeError("mm health RPC returned no result"))


def probe_mm_socket_health(socket_path: str, timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> tuple[bool, str]:
    """Probe native Rust MM daemon over its local Unix domain socket using
    base health + real lightweight tmp_health and global_health allocations."""
    def _check(client: Any) -> tuple[bool, str]:
        base = json.loads(client.call_json('{"method":"health"}'))
        if not bool(base.get("ready")):
            return False, f"mm not ready: {base}"
        tmp_res = json.loads(client.call_json('{"method":"tmp_health","probe_bytes":64}'))
        if not bool(tmp_res.get("healthy")):
            return False, f"mm tmp_health failed: {tmp_res.get('detail', tmp_res)}"
        global_res = json.loads(client.call_json('{"method":"global_health"}'))
        if not bool(global_res.get("healthy")):
            return False, f"mm global_health failed: {global_res.get('detail', global_res)}"
        busy = bool(tmp_res.get("busy")) or bool(global_res.get("busy"))
        return True, ("busy" if busy else "idle")

    ok, outcome = run_mm_socket_probe(socket_path, _check, timeout_s=timeout_s)
    if ok:
        return outcome
    if isinstance(outcome, TimeoutError):
        return False, str(outcome)
    detail = str(outcome)
    return False, detail if detail.startswith("native MM client") else f"mm health RPC failed: {detail}"


def probe_mm_socket_liveness(socket_path: str, timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> tuple[bool, str]:
    """Zero-allocation control-plane liveness probe for native Rust MM daemon.

    Uses the single lock-free `{"method":"liveness"}` RPC (checking socket/event-loop
    responsiveness, transport health, Redis metadata heartbeat, and lock-free transfer
    stall status) without contending on tmp/KV memory pool locks or running O(N) job
    diagnostics. Falls back to `{"method":"health"}` for legacy daemons/mocks.
    """
    def _check(client: Any) -> tuple[bool, str]:
        try:
            res = json.loads(client.call_json('{"method":"liveness"}'))
        except Exception as exc:
            msg = str(exc).lower()
            if "unknown variant" in msg or "liveness" in msg or isinstance(exc, KeyError):
                base = json.loads(client.call_json('{"method":"health"}'))
                if not bool(base.get("ready")):
                    return False, f"mm not ready: {base}"
                return True, "idle"
            raise
        if not bool(res.get("healthy", res.get("ready", False))):
            return False, str(res.get("detail") or res.get("state") or f"mm unhealthy: {res}")
        state = str(res.get("state") or ("busy" if res.get("busy") else "idle"))
        return True, state

    ok, outcome = run_mm_socket_probe(socket_path, _check, timeout_s=timeout_s)
    if ok:
        return outcome
    if isinstance(outcome, TimeoutError):
        return False, str(outcome)
    detail = str(outcome)
    return False, detail if detail.startswith("native MM client") else f"mm liveness RPC failed: {detail}"


def probe_role_zmq_health(endpoint: str, timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> tuple[bool, str]:
    """Probe local Role non-blocking ZMQ /_role_status_ endpoint."""
    try:
        host, port_s = endpoint.rsplit(":", 1)
        port = int(port_s)
    except ValueError:
        return False, f"invalid role health endpoint: {endpoint!r}"
    try:
        from omni_flow.control_flow.sdk.transport_zmq import query_role_status
        resp = query_role_status(host, port, timeout=timeout_s)
    except Exception as exc:
        return False, f"role status probe failed: {exc}"
    if not isinstance(resp, dict):
        return False, "invalid role status payload"
    if resp.get("healthy") is False or resp.get("alive") is False:
        return False, str(resp.get("health_detail") or resp.get("health_state") or "unhealthy")
    return True, str(resp.get("health_state") or "healthy")


def probe_role_zmq_status_raw(endpoint: str, timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> Optional[Dict[str, Any]]:
    """Fetch raw JSON payload from local Role non-blocking ZMQ /_role_status_ endpoint."""
    try:
        host, port_s = endpoint.rsplit(":", 1)
        port = int(port_s)
    except ValueError:
        return None
    try:
        from omni_flow.control_flow.sdk.transport_zmq import query_role_status
        resp = query_role_status(host, port, timeout=timeout_s)
        return resp if isinstance(resp, dict) else None
    except Exception:
        return None


def request_role_zmq_drain(endpoint: str, reason: str = "drain", timeout_s: float = DEFAULT_ZMQ_PROBE_TIMEOUT_S) -> bool:
    """Trigger non-blocking /_role_drain_ on a local Role so ServiceRegistry stops routing to it."""
    try:
        host, port_s = endpoint.rsplit(":", 1)
        port = int(port_s)
    except ValueError:
        return False
    try:
        from omni_flow.control_flow.sdk.transport_zmq import request_role_drain
        resp = request_role_drain(host, port, reason=reason, timeout=timeout_s)
        return isinstance(resp, dict) and bool(resp.get("ok", True))
    except Exception:
        return False


def matches_label_selector(actual: Optional[str], expected: str) -> bool:
    if expected.startswith("in(") and expected.endswith(")"):
        values = [item.strip() for item in expected[3:-1].split(",") if item.strip()]
        return actual in values
    if expected.startswith("!in(") and expected.endswith(")"):
        values = [item.strip() for item in expected[4:-1].split(",") if item.strip()]
        return actual is not None and actual not in values
    if expected.startswith("!"):
        return actual != expected[1:]
    return actual == expected


def node_matches_labels(node_labels: Optional[Mapping[str, Any]], selector: Mapping[str, Any]) -> bool:
    actual_map = node_labels or {}
    return all(
        matches_label_selector(
            None if actual_map.get(key) is None else str(actual_map.get(key)),
            str(expected),
        )
        for key, expected in selector.items()
    )


class NodeAgent:
    """Runs on every host: heartbeats local resources, executes fenced commands,
    monitors local child processes, and participates in leader election."""

    def __init__(
        self,
        scheduler: SchedulerClient,
        *,
        node_id: Optional[str] = None,
        host_ip: Optional[str] = None,
        cpu_microcores: Optional[int] = None,
        accelerator_kind: Optional[str] = None,
        accelerator_ids: Optional[Sequence[int]] = None,
        labels: Optional[Mapping[str, str]] = None,
        heartbeat_ttl_s: int = DEFAULT_NODE_AGENT_HEARTBEAT_TTL_S,
        lease_ttl_ms: int = DEFAULT_NODE_AGENT_LEASE_TTL_MS,
        poll_interval_s: float = DEFAULT_NODE_AGENT_POLL_INTERVAL_S,
        auto_restart_crashed: bool = True,
        max_restarts: int = DEFAULT_NODE_AGENT_MAX_RESTARTS,
        on_leader_tick: Optional[Callable[["NodeAgent", Dict[str, Any]], None]] = None,
        spawn_fn: Optional[Callable[[List[str], Dict[str, str]], subprocess.Popen]] = None,
        drain_fn: Optional[Callable[[str, float], None]] = None,
        role_probe_fn: Optional[Callable[[str, float], tuple[bool, str]]] = None,
        mm_probe_fn: Optional[Callable[[str, float], tuple[bool, str]]] = None,
        role_drain_fn: Optional[Callable[[str, str, float], bool]] = None,
        role_status_fn: Optional[Callable[[str, float], Optional[Dict[str, Any]]]] = None,
        health_host: Optional[str] = None,
        health_port: Optional[int] = None,
        participate_leader_election: bool = True,
    ) -> None:
        self.scheduler = scheduler
        self.node_id = node_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        self.host_ip = host_ip or _default_host_ip()
        self.cpu_microcores = (
            int(cpu_microcores)
            if cpu_microcores is not None
            else int((os.cpu_count() or 1) * 1_000_000)
        )
        if accelerator_kind is None or accelerator_ids is None:
            detected_kind, detected_ids = _probe_local_accelerators()
            self.accelerator_kind = accelerator_kind if accelerator_kind is not None else detected_kind
            self.accelerator_ids = list(accelerator_ids) if accelerator_ids is not None else detected_ids
        else:
            self.accelerator_kind = accelerator_kind
            self.accelerator_ids = list(accelerator_ids)
        self._labels: Dict[str, str] = {str(k): str(v) for k, v in (labels or {}).items()}
        if "omni_flow.peer_ips" not in self._labels:
            peer_ips = _local_nonloopback_ipv4s(self.host_ip)
            if peer_ips:
                self._labels["omni_flow.peer_ips"] = ",".join(peer_ips)

        self._heartbeat_ttl_s = heartbeat_ttl_s
        self._lease_ttl_ms = lease_ttl_ms
        self._poll_interval_s = poll_interval_s
        self._auto_restart_crashed = auto_restart_crashed
        self._max_restarts = max_restarts
        self._on_leader_tick = on_leader_tick
        self._spawn_fn = spawn_fn or self._default_spawn
        self._drain_fn = drain_fn or _drain_local_owner
        self._role_probe_fn = role_probe_fn or probe_role_zmq_health
        self._mm_probe_fn = mm_probe_fn or probe_mm_socket_liveness
        self._role_drain_fn = role_drain_fn or request_role_zmq_drain
        self._role_status_fn = role_status_fn or probe_role_zmq_status_raw
        self._health_host = health_host
        self._health_port = health_port
        self._participate_leader_election = bool(participate_leader_election)
        self._health_server: Optional[ThreadingHTTPServer] = None
        self._health_thread: Optional[threading.Thread] = None

        self._lock = threading.Lock()
        self._processes: Dict[str, ManagedProcess] = {}
        self._highest_epoch: int = 0
        self._leader_lease: Optional[Dict[str, Any]] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._reconciler_thread: Optional[threading.Thread] = None
        self._last_status_publish_ts: float = 0.0
        self._status_publish_interval_s: float = 2.0
        self._last_orphan_check_ts: float = 0.0
        self._orphan_check_interval_s: float = 5.0
        self._orphan_miss_counts: Dict[str, int] = {}
        self._orphan_confirm_threshold: int = 2
        self._draining: bool = False
        self._deregistered: bool = False
        self._drain_reason: str = ""
        self._drain_lock = threading.Lock()
        self._attached_reconciler: Any = None
        self._last_reconciler_tick_ts: float = 0.0
        self._reconciler_tick_interval_s: float = 2.0

    @staticmethod
    def _default_spawn(cmd: List[str], env: Dict[str, str]) -> subprocess.Popen:
        return subprocess.Popen(cmd, env=env, start_new_session=True)

    @property
    def leader_lease(self) -> Optional[Dict[str, Any]]:
        return self._leader_lease

    @property
    def is_leader(self) -> bool:
        return self._leader_lease is not None

    @property
    def is_draining(self) -> bool:
        return self._draining

    def attach_reconciler(self, reconciler: Any, *, tick_interval_s: float = 2.0) -> None:
        """Attach a Leader-driven ClusterReconciler so whichever NodeAgent wins Redis
        leader election automatically reconciles degraded/draining Gangs and deletion costs."""
        self._attached_reconciler = reconciler
        self._reconciler_tick_interval_s = max(0.2, float(tick_interval_s))

    def node_descriptor(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "host_ip": self.host_ip,
            "cpu_microcores": self.cpu_microcores,
            "accelerator_kind": self.accelerator_kind,
            "accelerator_ids": list(self.accelerator_ids),
            "labels": dict(self._labels),
            "heartbeat_ts": int(time.time()),
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._draining = False
        self._deregistered = False
        clearer = getattr(self.scheduler, "clear_node_draining", None)
        if callable(clearer):
            try:
                clearer(self.node_id)
            except Exception:
                logger.debug("NodeAgent %s clear_node_draining on start failed", self.node_id, exc_info=True)
        if self._health_port is not None:
            self.start_health_server(self._health_host or "0.0.0.0", self._health_port)
        self._heartbeat_thread = threading.Thread(
            target=self._run_heartbeat_loop,
            name=f"omni-node-agent-hb-{self.node_id}",
            daemon=True,
        )
        self._heartbeat_thread.start()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"omni-node-agent-{self.node_id}",
            daemon=True,
        )
        self._thread.start()
        self._reconciler_thread = threading.Thread(
            target=self._run_reconciler_loop,
            name=f"omni-node-agent-reconcile-{self.node_id}",
            daemon=True,
        )
        self._reconciler_thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        self._stop.set()
        self.stop_health_server()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=min(5.0, timeout))
        if self._reconciler_thread is not None:
            self._reconciler_thread.join(timeout=min(5.0, timeout))
        self.stop_all_processes(timeout_seconds=10.0)

    @staticmethod
    def _resolve_health_endpoint(proc: ManagedProcess) -> Optional[str]:
        """Return cached health endpoint or lazily load once from the process endpoint file."""
        if proc.health_endpoint:
            return proc.health_endpoint
        ep_file = proc.health_endpoint_file
        if not ep_file:
            return None
        try:
            raw = Path(ep_file).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if raw:
            proc.health_endpoint = raw
            return raw
        return None

    @staticmethod
    def _cleanup_health_endpoint_file(ep_file: Optional[str]) -> None:
        if not ep_file:
            return
        try:
            os.unlink(ep_file)
        except OSError:
            pass

    def health_summary(self, probe_timeout_s: float = 2.0) -> Dict[str, Any]:
        """Aggregate health across every local Role and MM process.

        Strict fail-fast semantics: any single local Role or MM failing its
        process liveness or health probe immediately marks the whole node
        unhealthy (`healthy=False`).
        """
        with self._lock:
            items = list(self._processes.values())
        components: List[Dict[str, Any]] = []
        all_healthy = True
        for proc in items:
            if proc.intentional_stop:
                continue
            exit_code = proc.popen.poll() if proc.popen is not None else -1
            endpoint = self._resolve_health_endpoint(proc) if exit_code is None else None
            if exit_code is not None:
                ok, detail = False, f"process exited with code {exit_code}"
            elif endpoint:
                if proc.kind == "mm":
                    ok, detail = self._mm_probe_fn(endpoint, probe_timeout_s)
                else:
                    ok, detail = self._role_probe_fn(endpoint, probe_timeout_s)
            else:
                ok, detail = True, "process_alive"
            if not ok:
                all_healthy = False
            components.append({
                "process_id": proc.process_id,
                "role": proc.role,
                "kind": proc.kind,
                "layer": proc.layer,
                "healthy": ok,
                "detail": detail,
                "restart_count": proc.restart_count,
            })
        return {
            "healthy": all_healthy,
            "ready": all_healthy and not self._draining,
            "draining": self._draining,
            "drain_reason": self._drain_reason,
            "status": "draining" if self._draining else ("healthy" if all_healthy else "unhealthy"),
            "node_id": self.node_id,
            "host_ip": self.host_ip,
            "is_leader": self.is_leader,
            "leader": self._leader_lease,
            "components": components,
        }

    def start_health_server(
        self,
        host: str = DEFAULT_NODE_AGENT_HEALTH_HOST,
        port: int = DEFAULT_NODE_AGENT_HEALTH_PORT,
    ) -> int:
        """Expose local node probes and permission-free drain hook:
        - GET /health, /healthz: 200 while healthy (stays 200 during graceful drain so liveness
          does not SIGKILL in-flight requests early), 503 when unhealthy.
        - GET /ready, /readyz: 200 when healthy and not draining, 503 immediately on drain.
        - POST /drain?timeout=25&reason=prestop: triggers graceful drain (works from K8s preStop
          with zero K8s RBAC permissions).
        """
        agent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                route = self.path.split("?", 1)[0]
                if route not in ("/health", "/healthz", "/ready", "/readyz"):
                    self.send_response(404)
                    self.end_headers()
                    return
                summary = agent.health_summary()
                body = json.dumps(summary).encode("utf-8")
                ok = summary["ready"] if route in ("/ready", "/readyz") else summary["healthy"]
                self.send_response(200 if ok else 503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != "/drain":
                    self.send_response(404)
                    self.end_headers()
                    return
                client_ip = str((self.client_address or ("", 0))[0])
                is_loopback = False
                try:
                    addr = ipaddress.ip_address(client_ip)
                    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
                        addr = addr.ipv4_mapped
                    is_loopback = addr.is_loopback
                except ValueError:
                    is_loopback = False
                drain_token = os.environ.get("OMNI_FLOW_NODE_DRAIN_TOKEN", "").strip()
                if not is_loopback:
                    provided = (self.headers.get("X-Omni-Drain-Token") or "").strip()
                    if not provided:
                        auth = (self.headers.get("Authorization") or "").strip()
                        if auth.lower().startswith("bearer "):
                            provided = auth[7:].strip()
                    if not drain_token or not provided or not hmac.compare_digest(provided, drain_token):
                        self.send_response(403)
                        self.end_headers()
                        return
                qs = urllib.parse.parse_qs(parsed.query)
                reason = (qs.get("reason") or ["http_drain"])[0]
                try:
                    raw_timeout = float((qs.get("timeout") or ["25.0"])[0])
                    timeout_s = min(300.0, max(1.0, raw_timeout)) if math.isfinite(raw_timeout) else 25.0
                except ValueError:
                    timeout_s = 25.0
                result = agent.graceful_drain(reason=reason, timeout_seconds=timeout_s)
                body = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        server = ThreadingHTTPServer((host, int(port)), _Handler)
        actual_port = int(server.server_address[1])
        self._health_server = server
        self._health_thread = threading.Thread(
            target=server.serve_forever,
            name=f"omni-node-health-{self.node_id}",
            daemon=True,
        )
        self._health_thread.start()
        return actual_port

    def stop_health_server(self) -> None:
        server = self._health_server
        self._health_server = None
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass

    def _heartbeat_and_elect(self) -> Optional[Dict[str, Any]]:
        if self._deregistered:
            with self._lock:
                self._leader_lease = None
            return None
        self.scheduler.heartbeat_node(self.node_descriptor(), self._heartbeat_ttl_s)
        if not self._participate_leader_election:
            with self._lock:
                self._leader_lease = None
            return None
        with self._lock:
            highest_epoch = self._highest_epoch
            was_leader = self._leader_lease is not None
        if self._draining and not was_leader:
            return None
        try:
            lease = self.scheduler.try_acquire_or_renew_leader(
                self.node_id, self._lease_ttl_ms, highest_epoch
            )
        except TypeError:
            lease = self.scheduler.try_acquire_or_renew_leader(self.node_id, self._lease_ttl_ms)
        with self._lock:
            self._leader_lease = lease
            if lease is not None:
                self._highest_epoch = max(self._highest_epoch, int(lease["epoch"]))
        return lease

    def _run_heartbeat_loop(self) -> None:
        hb_interval = max(0.2, min(float(self._poll_interval_s), float(self._heartbeat_ttl_s) / 4.0, 2.0))
        while not self._stop.is_set():
            try:
                self._heartbeat_and_elect()
            except Exception:
                logger.exception("NodeAgent %s heartbeat loop error", self.node_id)
            self._stop.wait(hb_interval)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._step_workload(run_reconciler=False)
            except Exception:
                logger.exception("NodeAgent %s loop error", self.node_id)
            self._stop.wait(self._poll_interval_s)

    def _run_reconciler_loop(self) -> None:
        while not self._stop.is_set():
            interval = max(0.2, float(self._reconciler_tick_interval_s))
            if self._attached_reconciler is not None and not self._draining:
                with self._lock:
                    lease = self._leader_lease
                if lease is not None:
                    self._last_reconciler_tick_ts = time.monotonic()
                    try:
                        self._attached_reconciler.reconcile_once()
                    except Exception:
                        logger.exception("NodeAgent %s leader reconciler tick failed", self.node_id)
            self._stop.wait(interval)

    def step(self) -> None:
        # 1-2. Heartbeat local physical inventory & contend/renew leader lease.
        lease = self._heartbeat_and_elect()
        if lease is not None and self._on_leader_tick is not None:
            self._on_leader_tick(self, lease)
        self._step_workload(run_leader_tick=False)

    def _step_workload(self, *, run_leader_tick: bool = True, run_reconciler: bool = True) -> None:
        if run_leader_tick and self._on_leader_tick is not None:
            with self._lock:
                lease = self._leader_lease
            if lease is not None:
                self._on_leader_tick(self, lease)
        if run_leader_tick and run_reconciler and self._attached_reconciler is not None and not self._draining:
            with self._lock:
                lease = self._leader_lease
            now_rec = time.monotonic()
            if lease is not None and (now_rec - self._last_reconciler_tick_ts) >= self._reconciler_tick_interval_s:
                self._last_reconciler_tick_ts = now_rec
                try:
                    self._attached_reconciler.reconcile_once()
                except Exception:
                    logger.exception("NodeAgent %s leader reconciler tick failed", self.node_id)
        # 3. Drain queued commands for this host.
        while True:
            cmd = self.scheduler.pop_command(self.node_id)
            if cmd is None:
                break
            receipt = self.handle_command(cmd)
            self.scheduler.publish_receipt(receipt)

        # 4. Supervise local processes (auto-restart unexpected crashes).
        if not self._draining:
            self.supervise_local_processes()

        # 5. Self-fence orphaned local processes whose GangAllocation was evicted
        #    by the cluster leader during a network partition.
        now_mono = time.monotonic()
        if now_mono - self._last_orphan_check_ts >= self._orphan_check_interval_s:
            self._last_orphan_check_ts = now_mono
            self.reconcile_orphaned_allocations(
                min_consecutive_misses=self._orphan_confirm_threshold
            )

        # 6. Publish local process health into Redis for remote liveness checks.
        if now_mono - self._last_status_publish_ts >= self._status_publish_interval_s:
            self._publish_process_statuses()

    def handle_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        cmd_id = cmd["command_id"]
        epoch = int(cmd["epoch"])
        with self._lock:
            if epoch < self._highest_epoch:
                return {
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "node_id": self.node_id,
                    "ok": False,
                    "error": f"stale leader epoch {epoch} < {self._highest_epoch}",
                    "pid": None,
                }
            self._highest_epoch = max(self._highest_epoch, epoch)
        kind = cmd["kind"]
        try:
            if kind == "start_process":
                pid = self._start_process(cmd)
                return {
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "node_id": self.node_id,
                    "ok": True,
                    "error": None,
                    "pid": pid,
                }
            if kind == "stop_process":
                self._stop_process(
                    cmd["process_id"],
                    cmd.get("owner_token") or "",
                    float(cmd.get("timeout_seconds", 30)),
                )
                self._publish_process_statuses()
                return {
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "node_id": self.node_id,
                    "ok": True,
                    "error": None,
                    "pid": None,
                }
            if kind == "stop_allocation":
                self._stop_allocation(
                    str(cmd["allocation_id"]),
                    float(cmd.get("timeout_seconds", 30)),
                )
                self._publish_process_statuses()
                return {
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "node_id": self.node_id,
                    "ok": True,
                    "error": None,
                    "pid": None,
                }
            if kind == "drain_allocation":
                self._drain_allocation(
                    str(cmd["allocation_id"]),
                    float(cmd.get("timeout_seconds", 30)),
                )
                self._publish_process_statuses()
                return {
                    "command_id": cmd_id,
                    "epoch": epoch,
                    "node_id": self.node_id,
                    "ok": True,
                    "error": None,
                    "pid": None,
                }
            return {
                "command_id": cmd_id,
                "epoch": epoch,
                "node_id": self.node_id,
                "ok": False,
                "error": f"unsupported command kind: {kind}",
                "pid": None,
            }
        except Exception as exc:
            logger.exception("NodeAgent %s command %s failed: %s", self.node_id, cmd_id, exc)
            return {
                "command_id": cmd_id,
                "epoch": epoch,
                "node_id": self.node_id,
                "ok": False,
                "error": str(exc),
                "pid": None,
            }

    def _start_process(self, cmd: Dict[str, Any]) -> int:
        proc_id = cmd["process_id"]
        with self._lock:
            existing = self._processes.get(proc_id)
        if existing is not None:
            logger.warning(
                "NodeAgent %s replacing existing ManagedProcess '%s' before starting new incarnation",
                self.node_id,
                proc_id,
            )
            self._stop_process(proc_id, existing.owner_token, 15.0)
        env = dict(os.environ)
        cmd_env = dict(cmd.get("env") or {})
        from omni_flow.deploy.launch.config import AcceleratorKind
        from omni_flow.deploy.launch.worker import (
            build_accelerator_visibility_env,
            clear_accelerator_visibility_env,
        )
        raw_kind = (
            cmd.get("accelerator_kind")
            or cmd_env.get("OMNI_FLOW_ACCELERATOR_KIND")
            or env.get("OMNI_FLOW_ACCELERATOR_KIND")
            or self.accelerator_kind
            or "GPU"
        )
        try:
            accel_kind = AcceleratorKind(str(raw_kind).upper())
        except ValueError:
            accel_kind = AcceleratorKind.GPU
        acc_ids = list(cmd.get("accelerator_ids") or [])
        clear_accelerator_visibility_env(
            env,
            hide_kind=None if acc_ids else accel_kind,
            preserve_keys=cmd_env.keys(),
        )
        env.update(cmd_env)
        owner_token = env.get(OWNER_ENV) or uuid.uuid4().hex
        env[OWNER_ENV] = owner_token
        if acc_ids:
            env.update(
                build_accelerator_visibility_env(
                    accel_kind, ",".join(str(i) for i in acc_ids)
                )
            )
        health_endpoint = env.get("OMNI_FLOW_HEALTH_ENDPOINT")
        health_endpoint_file = env.get(HEALTH_ENDPOINT_FILE_ENV)
        if not health_endpoint and not health_endpoint_file:
            safe_node = self.node_id.replace("/", "_").replace(os.sep, "_")
            safe_proc = proc_id.replace("/", "_").replace(os.sep, "_")
            health_endpoint_file = str(
                Path(tempfile.gettempdir())
                / f"omni-health-ep-{safe_node}-{safe_proc}-{uuid.uuid4().hex[:8]}.ep"
            )
            env[HEALTH_ENDPOINT_FILE_ENV] = health_endpoint_file
        full_cmd = [cmd["executable"], *list(cmd.get("args") or [])]
        popen = self._spawn_fn(full_cmd, env)
        kind = "mm" if cmd.get("role") == "memory_manager" or env.get("OMNI_FLOW_PROCESS_KIND") == "mm" else "role"
        try:
            node_world_size = max(1, int(env.get("OMNI_FLOW_NODE_WORLD_SIZE") or 1))
        except (TypeError, ValueError):
            node_world_size = 1
        supervised_by_monitor = str(env.get("OMNI_FLOW_SUPERVISED_BY_MONITOR") or "").strip().lower() in (
            "1", "true", "yes"
        )
        managed = ManagedProcess(
            process_id=proc_id,
            allocation_id=cmd["allocation_id"],
            role=cmd["role"],
            layer=int(cmd.get("layer", 0)),
            owner_token=owner_token,
            executable=cmd["executable"],
            args=list(cmd.get("args") or []),
            env=env,
            accelerator_ids=acc_ids,
            popen=popen,
            kind=kind,
            health_endpoint=health_endpoint,
            health_endpoint_file=health_endpoint_file,
            node_world_size=node_world_size,
            supervised_by_monitor=supervised_by_monitor,
        )
        with self._lock:
            self._processes[proc_id] = managed
        self._publish_process_statuses()
        return int(popen.pid)

    def _stop_process(self, process_id: str, owner_token: str, timeout_seconds: float) -> None:
        with self._lock:
            managed = self._processes.pop(process_id, None)
        tokens = list(dict.fromkeys(
            tok for tok in ((managed.owner_token if managed else ""), owner_token) if tok
        ))
        captured_fences = [
            fence
            for tok in tokens
            if self._drain_fn is _drain_local_owner
            for fence in (_capture_local_fence(tok),)
            if fence is not None
        ]
        if managed is not None:
            managed.intentional_stop = True
            self._cleanup_health_endpoint_file(managed.health_endpoint_file)
            popen = managed.popen
            if popen is not None and popen.poll() is None:
                # First signal the runner PID so role_runner/mm_runner can run
                # graceful stop()/shutdown() before tearing down the process group.
                try:
                    popen.terminate()
                except Exception:
                    try:
                        os.killpg(os.getpgid(popen.pid), signal.SIGTERM)
                    except Exception:
                        pass
                try:
                    popen.wait(timeout=max(1.0, min(timeout_seconds, 30.0)))
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(popen.pid), signal.SIGTERM)
                    except Exception:
                        pass
                    try:
                        popen.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                if popen.poll() is None:
                    try:
                        os.killpg(os.getpgid(popen.pid), signal.SIGKILL)
                    except Exception:
                        popen.kill()
                    popen.wait(timeout=5.0)
                else:
                    try:
                        os.killpg(os.getpgid(popen.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        pass
        if captured_fences:
            for fence in captured_fences:
                fence.drain(float(timeout_seconds))
        else:
            for tok in tokens:
                self._drain_fn(tok, timeout_seconds)

    def stop_all_processes(self, timeout_seconds: float = 15.0) -> None:
        """Stop all local Roles first, then all local MMs (preserving physical Role -> MM fence)."""
        with self._lock:
            role_ids = [pid for pid, proc in self._processes.items() if proc.kind != "mm"]
            mm_ids = [pid for pid, proc in self._processes.items() if proc.kind == "mm"]
        for proc_id in role_ids:
            try:
                self._stop_process(proc_id, "", timeout_seconds)
            except Exception:
                logger.warning("Failed stopping process %s", proc_id, exc_info=True)
        for proc_id in mm_ids:
            try:
                self._stop_process(proc_id, "", timeout_seconds)
            except Exception:
                logger.warning("Failed stopping process %s", proc_id, exc_info=True)

    def _drain_local_roles_for_allocation(
        self,
        allocation_id: Optional[str],
        *,
        reason: str,
        wait_timeout_s: float,
    ) -> bool:
        """Signal local Roles into `draining` (cutting off ServiceRegistry routing) and wait
        up to `wait_timeout_s` for in-flight requests to finish cleanly."""
        with self._lock:
            roles = [
                proc
                for proc in self._processes.values()
                if proc.kind != "mm"
                and not proc.intentional_stop
                and (allocation_id is None or proc.allocation_id == allocation_id)
            ]
        for proc in roles:
            endpoint = self._resolve_health_endpoint(proc)
            if endpoint:
                try:
                    self._role_drain_fn(endpoint, reason, 2.0)
                except Exception:
                    logger.debug("Drain signal failed for role %s", proc.process_id, exc_info=True)

        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        while True:
            any_busy = False
            for proc in roles:
                if proc.popen is not None and proc.popen.poll() is not None:
                    continue
                endpoint = self._resolve_health_endpoint(proc)
                if not endpoint:
                    continue
                status = self._role_status_fn(endpoint, 1.5)
                if not isinstance(status, dict):
                    continue
                running = int(status.get("running_requests") or 0)
                busy = bool(status.get("busy", False)) or running > 0
                if busy:
                    any_busy = True
                    break
            if not any_busy:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)

    def _drain_allocation(self, allocation_id: str, timeout_seconds: float = 30.0) -> None:
        """Gracefully drain all local Roles of `allocation_id`, then stop Role -> MM."""
        budget = max(1.0, float(timeout_seconds))
        drain_wait = max(0.5, budget * 0.7)
        stop_budget = max(1.0, budget - drain_wait)
        drained_cleanly = self._drain_local_roles_for_allocation(
            allocation_id,
            reason="drain_allocation",
            wait_timeout_s=drain_wait,
        )
        if not drained_cleanly:
            logger.warning(
                "NodeAgent %s allocation '%s' hit drain timeout (%.1fs); proceeding to fenced Role->MM stop",
                self.node_id,
                allocation_id,
                drain_wait,
            )
        self._stop_allocation(allocation_id, timeout_seconds=stop_budget)

    def graceful_drain(self, *, reason: str = "sigterm", timeout_seconds: float = 25.0) -> Dict[str, Any]:
        """Coordinate graceful host departure without requiring any external orchestrator RBAC.

        1. Marks this node `draining` in Redis so Leader immediately stops new placement
           and coordinates synchronized `drain_allocation` across every multi-node Gang peer.
        2. Immediately signals all local Roles to enter `draining` (`/_role_drain_`), cutting
           off new requests in `ServiceRegistry` within milliseconds.
        3. Keeps draining Leader commands while waiting for in-flight requests to settle.
        4. Stops any remaining local processes in strict `Role -> MM` order and atomically
           deregisters the node from Redis (eliminating the 15s+30s dead-node grace blackhole).
        """
        with self._drain_lock:
            if self._deregistered:
                return {
                    "ok": True,
                    "node_id": self.node_id,
                    "reason": self._drain_reason or str(reason or "drain"),
                    "leader_evicted_all": True,
                    "deregistered": True,
                    "already_drained": True,
                }
            self._draining = True
            self._drain_reason = str(reason or "drain")
            now_ts = int(time.time())
            budget = max(1.0, float(timeout_seconds))
            deadline_ts = now_ts + int(budget)
            marker = getattr(self.scheduler, "mark_node_draining", None)
            if callable(marker):
                try:
                    marker({
                        "node_id": self.node_id,
                        "reason": self._drain_reason,
                        "requested_ts": now_ts,
                        "deadline_ts": deadline_ts,
                        "force": False,
                    })
                except Exception:
                    logger.warning("NodeAgent %s failed marking node draining in Redis", self.node_id, exc_info=True)

            # Immediately cut off ingress routing on all local Roles.
            with self._lock:
                local_roles = [
                    proc for proc in self._processes.values()
                    if proc.kind != "mm" and not proc.intentional_stop
                ]
            for proc in local_roles:
                endpoint = self._resolve_health_endpoint(proc)
                if endpoint:
                    try:
                        self._role_drain_fn(endpoint, self._drain_reason, 2.0)
                    except Exception:
                        pass

            # If this draining node currently holds the Leader lease, trigger one
            # asynchronous reconcile pass immediately so multi-node Gang peers receive
            # coordinated `drain_allocation` without waiting for leader lease expiry.
            if self._attached_reconciler is not None and self.is_leader:
                reconciler = self._attached_reconciler
                threading.Thread(
                    target=reconciler.reconcile_once,
                    name=f"omni-leader-drain-{self.node_id}",
                    daemon=True,
                ).start()

            # Reserve ~25% of timeout budget (at least 2s when budget >= 4s) for physical Role->MM stop.
            stop_reserve = min(8.0, max(1.0, budget * 0.25)) if budget >= 3.0 else 0.5
            wait_deadline = time.monotonic() + max(0.0, budget - stop_reserve)
            leader_evicted_all = False
            while time.monotonic() < wait_deadline:
                # Process any coordinated Leader drain_allocation / stop_allocation commands.
                try:
                    while True:
                        cmd = self.scheduler.pop_command(self.node_id)
                        if cmd is None:
                            break
                        receipt = self.handle_command(cmd)
                        self.scheduler.publish_receipt(receipt)
                except Exception:
                    logger.debug("NodeAgent %s drain command poll failed", self.node_id, exc_info=True)

                with self._lock:
                    remaining = [
                        proc for proc in self._processes.values()
                        if not proc.intentional_stop
                    ]
                if not remaining:
                    leader_evicted_all = True
                    break
                any_busy = False
                for proc in remaining:
                    if proc.kind == "mm":
                        continue
                    if proc.popen is not None and proc.popen.poll() is not None:
                        continue
                    endpoint = self._resolve_health_endpoint(proc)
                    if not endpoint:
                        continue
                    status = self._role_status_fn(endpoint, 1.0)
                    if isinstance(status, dict) and (
                        bool(status.get("busy", False)) or int(status.get("running_requests") or 0) > 0
                    ):
                        any_busy = True
                        break
                if not any_busy:
                    has_multinode_alloc = False
                    tracked_ids = {
                        proc.allocation_id
                        for proc in remaining
                        if not self._is_synthetic_allocation(proc.allocation_id)
                    }
                    if tracked_ids:
                        try:
                            all_allocs = self.scheduler.list_allocations() or {}
                        except Exception:
                            all_allocs = {}
                        for aid in tracked_ids:
                            alloc_info = all_allocs.get(aid)
                            if not isinstance(alloc_info, dict):
                                continue
                            peer_nodes = {
                                str(bundle.get("node_id") or "")
                                for bundle in (alloc_info.get("bundles") or [])
                                if bundle.get("node_id")
                            }
                            if len(peer_nodes) > 1:
                                has_multinode_alloc = True
                                break
                    if not has_multinode_alloc:
                        break
                time.sleep(0.1)

            self.stop_all_processes(timeout_seconds=max(2.0, stop_reserve))
            self._publish_process_statuses()
            self._deregistered = True
            with self._lock:
                self._leader_lease = None
            deregister = getattr(self.scheduler, "deregister_node", None)
            deregistered = False
            if callable(deregister):
                try:
                    deregister(self.node_id)
                    deregistered = True
                except Exception:
                    logger.warning("NodeAgent %s failed deregistering node from Redis", self.node_id, exc_info=True)
            return {
                "ok": True,
                "node_id": self.node_id,
                "reason": self._drain_reason,
                "leader_evicted_all": leader_evicted_all,
                "deregistered": deregistered,
            }

    def _stop_allocation(self, allocation_id: str, timeout_seconds: float = 30.0) -> None:
        """Fence and stop every local Role first, then every local MM for an allocation."""
        with self._lock:
            role_ids = [
                pid for pid, proc in self._processes.items()
                if proc.allocation_id == allocation_id and proc.kind != "mm"
            ]
            mm_ids = [
                pid for pid, proc in self._processes.items()
                if proc.allocation_id == allocation_id and proc.kind == "mm"
            ]
        for proc_id in role_ids:
            self._stop_process(proc_id, "", timeout_seconds)
        for proc_id in mm_ids:
            self._stop_process(proc_id, "", timeout_seconds)

    @staticmethod
    def _is_synthetic_allocation(allocation_id: str) -> bool:
        return (
            not allocation_id
            or allocation_id.startswith("conv-alloc-")
            or allocation_id.startswith("local-")
        )

    def reconcile_orphaned_allocations(self, *, min_consecutive_misses: int = 1) -> List[str]:
        """Terminate local processes whose GangAllocation no longer exists in ClusterScheduler."""
        threshold = max(1, int(min_consecutive_misses))
        with self._lock:
            local_allocs = {
                proc.allocation_id
                for proc in self._processes.values()
                if not proc.intentional_stop and not self._is_synthetic_allocation(proc.allocation_id)
            }
        if not local_allocs:
            self._orphan_miss_counts.clear()
            return []
        try:
            live_allocs = self.scheduler.list_allocations()
        except Exception:
            return []
        if not isinstance(live_allocs, dict):
            return []
        # Guard against transient empty Redis after failover/restart when no
        # cluster leader is active yet; never mass-fence live processes blindly.
        if not live_allocs and callable(getattr(self.scheduler, "current_leader", None)):
            try:
                if self.scheduler.current_leader() is None:
                    logger.warning(
                        "NodeAgent %s skipping orphan eviction while allocations and cluster leader are both absent",
                        self.node_id,
                    )
                    return []
            except Exception:
                return []
        evicted: List[str] = []
        for stale_key in list(self._orphan_miss_counts.keys()):
            if stale_key not in local_allocs:
                self._orphan_miss_counts.pop(stale_key, None)
        for alloc_id in sorted(local_allocs):
            if alloc_id in live_allocs:
                self._orphan_miss_counts.pop(alloc_id, None)
                continue
            misses = self._orphan_miss_counts.get(alloc_id, 0) + 1
            self._orphan_miss_counts[alloc_id] = misses
            if misses < threshold:
                continue
            self._orphan_miss_counts.pop(alloc_id, None)
            logger.warning(
                "NodeAgent %s self-fencing orphaned local allocation '%s' (no longer in ClusterScheduler, misses=%d)",
                self.node_id,
                alloc_id,
                misses,
            )
            self._stop_allocation(alloc_id, timeout_seconds=15.0)
            evicted.append(alloc_id)
        if evicted:
            self._publish_process_statuses()
        return evicted

    def _publish_process_statuses(self) -> None:
        reporter = getattr(self.scheduler, "report_node_processes", None)
        if not callable(reporter):
            return
        self._last_status_publish_ts = time.monotonic()
        now_ts = int(time.time())
        with self._lock:
            items = list(self._processes.values())
        records: List[Dict[str, Any]] = []
        for proc in items:
            if proc.intentional_stop:
                continue
            code = proc.popen.poll() if proc.popen is not None else -1
            alive = code is None
            endpoint = self._resolve_health_endpoint(proc) if alive else None
            if not alive:
                healthy, detail = False, f"process exited with code {code}"
            elif endpoint:
                if proc.kind == "mm":
                    healthy, detail = self._mm_probe_fn(endpoint, 1.5)
                else:
                    healthy, detail = self._role_probe_fn(endpoint, 1.5)
            else:
                healthy, detail = True, "process_alive"
            records.append({
                "process_id": proc.process_id,
                "allocation_id": proc.allocation_id,
                "node_id": self.node_id,
                "role": proc.role,
                "kind": proc.kind,
                "layer": int(proc.layer),
                "owner_token": proc.owner_token,
                "pid": int(proc.popen.pid) if proc.popen is not None and proc.popen.pid else None,
                "alive": bool(alive),
                "healthy": bool(healthy),
                "exit_code": int(code) if code is not None else None,
                "health_detail": str(detail),
                "updated_ts": now_ts,
            })
        try:
            reporter(self.node_id, records, self._heartbeat_ttl_s)
        except Exception:
            logger.debug("NodeAgent %s failed publishing process statuses", self.node_id, exc_info=True)

    def supervise_local_processes(self) -> List[str]:
        """Detect crashed child processes and restart them in-place if enabled."""
        restarted: List[str] = []
        status_changed = False
        with self._lock:
            items = list(self._processes.items())
        for proc_id, managed in items:
            if managed.intentional_stop or managed.popen is None:
                continue
            code = managed.popen.poll()
            if code is None:
                continue
            can_local_restart = (
                self._auto_restart_crashed
                and managed.kind == "role"
                and managed.node_world_size <= 1
                and not managed.supervised_by_monitor
                and managed.restart_count < self._max_restarts
            )
            if managed.crash_reported and not can_local_restart:
                continue
            logger.warning(
                "NodeAgent %s detected crashed process %s (role=%s, kind=%s, world_size=%d, exit=%s, restarts=%d)",
                self.node_id,
                proc_id,
                managed.role,
                managed.kind,
                managed.node_world_size,
                code,
                managed.restart_count,
            )
            managed.crash_reported = True
            status_changed = True
            if not can_local_restart:
                continue
            if managed.owner_token:
                self._drain_fn(managed.owner_token, 10.0)
            new_token = uuid.uuid4().hex
            managed.env[OWNER_ENV] = new_token
            managed.owner_token = new_token
            if managed.health_endpoint_file:
                self._cleanup_health_endpoint_file(managed.health_endpoint_file)
                managed.health_endpoint = None
            managed.popen = self._spawn_fn([managed.executable, *managed.args], managed.env)
            managed.restart_count += 1
            managed.crash_reported = False
            managed.last_start_ts = time.monotonic()
            restarted.append(proc_id)
        if status_changed:
            self._publish_process_statuses()
        return restarted


def allocate_gang_with_layers(
    scheduler: SchedulerClient,
    leader_id: str,
    epoch: int,
    *,
    allocation_id: str,
    group_name: str,
    nodes_needed: int,
    accelerators_per_node: int,
    cpu_microcores_per_node: int,
    accelerator_kind: str,
    layer_members: Sequence[str],
    preferred_nodes: Sequence[str] = (),
    label_selector: Optional[Mapping[str, Any]] = None,
    placement_strategy: Optional[str] = None,
    service_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Reserve physical devices for layer 0 atomically across 1..N nodes
    (e.g. EP16/EP32) and attach all co-located layer >= 1 members."""
    nodes = scheduler.live_nodes()
    strategy = str(placement_strategy or "STRICT_SPREAD").upper()
    if label_selector:
        nodes = [
            node for node in nodes
            if node_matches_labels(node.get("labels"), label_selector)
        ]
        min_distinct_nodes = int(nodes_needed) if strategy == "STRICT_SPREAD" else 1
        if len(nodes) < min_distinct_nodes:
            raise RuntimeError(
                f"ClusterScheduler group '{group_name}' requires {min_distinct_nodes} node(s) "
                f"matching label_selector={dict(label_selector)}, found {len(nodes)}"
            )
    existing = scheduler.list_allocations()
    occupied_devices: Dict[str, List[int]] = {}
    occupied_cpu: Dict[str, int] = {}
    for alloc in existing.values():
        for bundle in alloc.get("bundles", []):
            nid = bundle["node_id"]
            occupied_devices.setdefault(nid, []).extend(bundle.get("accelerator_ids", []))
            occupied_cpu[nid] = occupied_cpu.get(nid, 0) + int(bundle.get("cpu_microcores", 0))
    request = {
        "allocation_id": allocation_id,
        "group_name": group_name,
        "nodes_needed": int(nodes_needed),
        "accelerators_per_node": int(accelerators_per_node),
        "cpu_microcores_per_node": int(cpu_microcores_per_node),
        "accelerator_kind": accelerator_kind,
        "preferred_nodes": list(preferred_nodes),
    }
    if service_version is not None:
        request["service_version"] = int(service_version)
    if placement_strategy is not None:
        request["placement_strategy"] = strategy
    plan = scheduler.plan_gang_allocation(
        request, nodes, occupied_devices, occupied_cpu, int(epoch)
    )
    scheduler.commit_gang_allocation(leader_id, plan)
    for member in layer_members:
        scheduler.attach_member(leader_id, int(epoch), allocation_id, member)
    return plan
