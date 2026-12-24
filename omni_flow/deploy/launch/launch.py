"""
Omni-flow 启动入口。

每个资源组启动流程：
  1. 启动前预检集群容量（卡总数/节点数不足直接硬报错，替代 300s PG 超时）
  2. 创建 Ray placement group（策略见下，可由 yaml placement_strategy 覆盖）
  3. 每个节点（PG bundle）各以 Ray Named Actor 启动一个 MemoryManagerActor
     （MM 的 IPC + CUDA IPC 共享内存均为节点本地机制，故每节点一个 MM，
      node-N 的 Role 连 node-N 的 MM）
  4. 启动所有角色 Ray Actor，按 actor 落点 bundle 注入对应节点 MM 的发现信息及分布式参数
  5. 后台线程监控所有节点 MM Actor，任一挂掉时重启整组（策略 A）

placement 策略（yaml placement_strategy 优先；否则按 _layout 自动推断，见 _ray_strategy）：
  - 纯 CPU（acc_per_node==0）          → SPREAD（提高容错）
  - GPU 单 bundle（num_nodes==1）       → PACK（单机）
  - GPU 多 bundle（num_nodes>1）        → SPREAD（软；要硬保证跨机写 STRICT_SPREAD）

注入到每个 Role Actor 进程的环境变量（完整列表见 worker.py ENV_* 常量）：
  分布式通信：OMNI_FLOW_MASTER_ADDR / OMNI_FLOW_MASTER_PORT
              OMNI_FLOW_NODE_RANK / OMNI_FLOW_NODE_WORLD_SIZE
  加速卡可见性：CUDA_VISIBLE_DEVICES / ASCEND_VISIBLE_DEVICES（由 Ray 管理）
  Actor 标识：OMNI_FLOW_ACTOR_NAME
  日志路径：OMNI_FLOW_LOG_FILE
  MM 发现：__OMNI_FLOW_MM_NAME__ / __OMNI_FLOW_MM_ACTOR_NAME__
           __OMNI_FLOW_MM_PORT__ / __OMNI_FLOW_MM_IPC_PATH__
"""

import importlib
import inspect
import math
import os
import sys
import threading
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import json
import socket

from omni_flow.utils.exception_notes import add_exception_note
from omni_flow.deploy.launch.process_fence import prepare_owner, bind_owner, terminate_actors
from omni_flow.deploy.launch.config import (
    AcceleratorKind,
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    parse_resource_config,
    sort_groups_by_label_selector,
)
from omni_flow.deploy.launch.worker import (
    ClassWithInitArgs, RayWorkerGroup, NodeBundle, PlacementGroupInfo,
    build_accelerator_visibility_env, _apply_cpu_thread_env, _inject_auto_cpu_affinity_env,
    _driver_storage_env, _release_master_port,
    build_role_actor_identity, fetch_master_addr_port, finalize_role_actor_env,
    build_resource_placement_binding, resolve_scheduler_leader, _claim_master_addr_port,
)
from omni_flow.deploy.launch.kv_barrier_planner import (
    ENV_KV_BARRIERS, ENV_KV_CAPACITY_GROUPS, ENV_KV_SYNC_EXPECTED_AUTO, RoleBarrierAssignment,
    align_barrier_launch_orders, mm_bundle_groups_from_mm_by_node,
    plan_kv_barriers, plan_kv_capacity_groups, plan_kv_sync_expected_by_role,
    has_sglang_kv_config,
)
from omni_flow.control_flow import native
from omni_flow.data_flow.client import environment as data_flow_environment, memory_manager_actor_class
from omni_flow.data_flow.client.deployment import worker_client_environment, configure_memory_manager
from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_HEALTH_CHECK_INTERVAL_S,
    DEFAULT_HEALTH_FAILURE_THRESHOLD,
    DEFAULT_HEALTH_FAILURE_WINDOW_S,
    DEFAULT_HEALTH_PROBE_TIMEOUT_S,
    DEFAULT_MM_ACTOR_START_TIMEOUT_S,
    DEFAULT_MM_INFO_POLL_TIMEOUT_S,
    DEFAULT_MM_INFO_TIMEOUT_S,
    DEFAULT_PROCESS_STOP_TIMEOUT_S,
    DEFAULT_REDIS_ABORT_SOCKET_TIMEOUT_S,
    DEFAULT_REDIS_DB,
    DEFAULT_REDIS_HOST,
    DEFAULT_REDIS_PORT,
    DEFAULT_REDIS_SENTINEL_PORT,
    DEFAULT_RESTART_TERMINATION_TIMEOUT_S,
    DEFAULT_STATUS_ENDPOINT_PROBE_TIMEOUT_S,
    DEFAULT_WORKER_READY_TIMEOUT_S,
)
from omni_flow.utils.config_utils import (
    replace_yaml_with_envs,
    resolve_role_config_with_extends as _resolve_role_config_with_extends,
)
from omni_flow.utils.cpu_affinity import (
    CpuConsumer, GpuLocalityError, PhysicalCore, discover_accelerator_numa_nodes,
    discover_cpu_topology, discover_gpu_numa_nodes,
    parse_cpu_list, plan_cpu_affinities,
)

logger = logging.getLogger('omni_flow.launch')


def extract_role_flags(*args, **kwargs):
    from omni_flow.control_flow.sdk.graph import extract_role_flags as extract
    return extract(*args, **kwargs)


def extract_role_flags_multi(*args, **kwargs):
    from omni_flow.control_flow.sdk.graph import extract_role_flags_multi as extract
    return extract(*args, **kwargs)


def get_mm_name(group_name: str) -> str:
    from omni_flow.data_flow.client import get_mm_name as make_name
    return make_name(group_name)


# ---------------------------------------------------------------------------
# 统一 Ray 初始化入口
# ---------------------------------------------------------------------------
# cli.py（前台）与 launch()（daemon 子进程）都走此函数，保证两条路径行为一致：
# 都包 ray_env_guard（否则 NFS venv 上 LD_PRELOAD/PYTHONPATH 会卡死 idle worker），
# 都支持 num_cpus / object_store_memory 限制。参数来自 resources.ray
# （RayConfig，全默认值）。

def initialize_ray(
    ray_cfg: Optional[Dict[str, Any]] = None,
    address_override: Optional[str] = None,
) -> None:
    """No-op compatibility stub: Ray has been removed in favor of NodeAgent + ClusterScheduler."""
    logger.info("Ray is disabled; using native ClusterScheduler + NodeAgent runtime.")


# ---------------------------------------------------------------------------
# Placement strategy（内联，无需独立子包）
# ---------------------------------------------------------------------------

def _ray_strategy(group: Dict[str, Any]) -> str:
    """决定资源组 PG 的 Ray 调度策略。

    优先级：
      1. yaml 显式 placement_strategy（已被 config 校验、归一化为大写）→ 直接用。
      2. 否则按 layout 自动推断：
         - 纯 CPU（acc_per_node==0）           → SPREAD（提高容错）
         - GPU 单 bundle（num_nodes==1）        → PACK（单机，无需 spread）
         - GPU 多 bundle（num_nodes>1）         → SPREAD（软：能跨机就跨机，
           机器不足时回退同机不报错，保护单机多-bundle 开发）

    注意：默认多-bundle 用「软」SPREAD 而非 STRICT_SPREAD。Ray 的 SPREAD 尽量把 bundle
    分散到不同节点但不强制；要硬保证「每 bundle 落到不同物理节点」（真跨机），在 yaml 写
    placement_strategy: STRICT_SPREAD。
    """
    explicit = group.get('placement_strategy')
    if explicit:
        return explicit  # config 已校验取值合法
    layout = group['_layout']
    if layout['acc_per_node'] <= 0:
        return "SPREAD"
    return "PACK" if layout['num_nodes'] <= 1 else "SPREAD"


# ---------------------------------------------------------------------------
# Ray cluster info
# ---------------------------------------------------------------------------

def _local_cluster_nodes() -> List[Dict[str, Any]]:
    """Synthesize local host node inventory without Ray."""
    from omni_flow.deploy.launch.node_agent import _default_host_ip, _probe_local_accelerators
    kind, acc_ids = _probe_local_accelerators()
    resources: Dict[str, float] = {"CPU": float(os.cpu_count() or 1)}
    if kind and acc_ids:
        resources[kind] = float(len(acc_ids))
    return [{
        "NodeID": os.environ.get("OMNI_FLOW_NODE_ID") or socket.gethostname(),
        "NodeManagerAddress": _default_host_ip(),
        "Alive": True,
        "Resources": resources,
        "Labels": {},
        "_accelerator_ids": acc_ids,
    }]


def _print_cluster_info() -> None:
    try:
        nodes = _local_cluster_nodes()
        alive = [n for n in nodes if n.get('Alive')]
        logger.info(f"CLUSTER NODES: {len(nodes)} nodes ({len(alive)} alive)")
        for i, n in enumerate(alive):
            res = n.get('Resources', {})
            accel = res.get('GPU', 0) or res.get('NPU', 0) or res.get('TPU', 0)
            logger.info(f"  Node {i+1}: {n.get('NodeManagerAddress')} "
                        f"GPU={accel} CPU={res.get('CPU', 0)}")
    except Exception as e:
        logger.error(f"Failed to get cluster info: {e}")


def _matches_ray_label_selector(actual: Optional[str], expected: str) -> bool:
    from omni_flow.deploy.launch.node_agent import matches_label_selector
    return matches_label_selector(actual, expected)


def _precheck_cluster_capacity(
    group: Dict[str, Any],
    strategy: str,
    ray_nodes: Optional[List[Dict[str, Any]]] = None,
    available_resources: Optional[Dict[str, float]] = None,
) -> None:
    """申请 PG 前预检集群容量，不足直接硬报错（替代 300s PG ready 超时）。

    校验（GPU/NPU/TPU 工作负载）：
      - 集群可见加速卡总数 >= 需求总数（num_nodes * acc_per_node）；
      - 节点总容量满足 bundle 装箱约束；
      - 当前未被已有作业/PG 占用的加速卡与 CPU 足够创建这一份 PG。

    ray_nodes / available_resources 可注入用于测试；默认分别调用
    ray.nodes() / ray.available_resources()。

    Raises:
        RuntimeError: 容量不足，附带「需求 vs 实际」对比。
    """
    layout = group['_layout']
    need_nodes        = layout['num_nodes']
    need_acc_per_node = layout['acc_per_node']
    group_name        = group.get('name', 'unnamed')

    kind_str = group.get('accelerator_kind', 'GPU')
    kind = kind_str.value if isinstance(kind_str, AcceleratorKind) else str(kind_str)

    nodes = ray_nodes if ray_nodes is not None else _local_cluster_nodes()
    alive = [n for n in nodes if n.get('Alive')]
    label_selector = group.get('label_selector') or {}
    accel_type = group.get('accelerator_type')
    required_labels = dict(label_selector)
    if need_acc_per_node > 0 and accel_type:
        required_labels["ray.io/accelerator-type"] = accel_type
    if required_labels:
        labeled_nodes = [n for n in alive if isinstance(n.get('Labels'), dict)]
        if labeled_nodes:
            alive = [
                n for n in alive
                if all(
                    _matches_ray_label_selector((n.get('Labels') or {}).get(k), str(v))
                    for k, v in required_labels.items()
                )
            ]
    per_node_acc = [float(n.get('Resources', {}).get(kind, 0) or 0) for n in alive]
    total_acc = sum(per_node_acc)
    need_total = need_nodes * need_acc_per_node
    qualified = sum(1 for a in per_node_acc if a >= need_acc_per_node)

    if available_resources is None:
        available_resources = {
            "CPU": sum(float(n.get("Resources", {}).get("CPU", 0) or 0) for n in alive),
            kind: total_acc,
        }
    if available_resources is not None:
        available_acc = float(available_resources.get(kind, 0) or 0)
        cpu_per_bundle = layout['cpu_per_bundle']
        need_cpu = sum(float(cpu) for cpu in cpu_per_bundle)
        available_cpu = float(available_resources.get('CPU', 0) or 0)
        if available_acc < need_total or available_cpu < need_cpu:
            raise RuntimeError(
                f"group '{group_name}' 当前可用资源不足：本实例需 "
                f"{need_total} {kind} / {need_cpu:g} CPU，当前仅有 "
                f"{available_acc:g} {kind} / {available_cpu:g} CPU。"
            )

    if need_acc_per_node <= 0:
        return  # 纯 CPU 已完成当前可用 CPU 校验，无需检查加速卡形状
    # 软 PACK/SPREAD 可以把多个 bundle 放在同一节点，但每个 bundle 仍必须
    # 完整落在单节点；按节点可容纳 bundle 数做装箱下界校验。
    bundle_slots = sum(int(a // need_acc_per_node) for a in per_node_acc)

    if total_acc < need_total:
        raise RuntimeError(
            f"group '{group_name}' 容量不足：需 {need_total} {kind} "
            f"({need_nodes} 节点 × {need_acc_per_node} 卡)，"
            f"集群仅 {int(total_acc)} {kind} 可用（{len(alive)} 个 alive 节点）。"
            f"请扩容或下调 yaml 资源。"
        )
    if bundle_slots < need_nodes:
        raise RuntimeError(
            f"group '{group_name}' bundle 形状无法放置：需 {need_nodes} 个 "
            f"{need_acc_per_node}-{kind} bundle，集群最多容纳 {bundle_slots} 个"
            f"（各 alive 节点 {kind} 数={[int(a) for a in per_node_acc]}）。"
        )
    if qualified < need_nodes and strategy == "STRICT_SPREAD":
        # 只有 STRICT_SPREAD 强制每个 bundle 落到独立节点。普通 SPREAD 是软约束，
        # 合格节点不足时允许回退到同机多 bundle。
        raise RuntimeError(
            f"group '{group_name}' 节点粒度不足：需 {need_nodes} 个「单节点 ≥ "
            f"{need_acc_per_node} {kind}」的节点，集群仅 {qualified} 个合格"
            f"（各 alive 节点 {kind} 数={[int(a) for a in per_node_acc]}）。"
        )
    if strategy in ("PACK", "STRICT_PACK") and qualified < 1:
        # PACK 允许多 bundle 同机，只需至少有一个节点能容下单个 bundle。
        raise RuntimeError(
            f"group '{group_name}' 单 bundle 放不下：需单节点 ≥ "
            f"{need_acc_per_node} {kind}，集群无合格节点"
            f"（各 alive 节点 {kind} 数={[int(a) for a in per_node_acc]}）。"
        )
    if strategy == "STRICT_PACK" and not any(a >= need_total for a in per_node_acc):
        raise RuntimeError(
            f"group '{group_name}' STRICT_PACK 需单节点 ≥ {need_total} {kind}"
            f"（{need_nodes} bundle × {need_acc_per_node} 卡），"
            f"集群无合格节点（各 alive 节点 {kind} 数={[int(a) for a in per_node_acc]}）。"
        )
    if strategy == "STRICT_SPREAD" and len(alive) < need_nodes:
        raise RuntimeError(
            f"group '{group_name}' STRICT_SPREAD 需 {need_nodes} 个独立节点，"
            f"集群仅 {len(alive)} 个 alive 节点。"
        )


# ---------------------------------------------------------------------------
# Placement group
# ---------------------------------------------------------------------------

def _probe_cpu_topology(
    gpu_ids: List[int],
    accelerator_kind: str = "GPU",
) -> Tuple[List[Tuple[int, int, int, Tuple[int, ...]]], Dict[int, int]]:
    """Probe effective cpuset/SMT/NUMA topology on the scheduled physical node."""
    cores = discover_cpu_topology()
    serialized = [(c.socket, c.core, c.numa_node, c.logical_cpus) for c in cores]
    if str(accelerator_kind or "GPU").upper() == "GPU":
        return serialized, discover_gpu_numa_nodes(gpu_ids)
    return serialized, discover_accelerator_numa_nodes(gpu_ids, accelerator_kind=accelerator_kind)


def _probe_accelerator_ids(accelerator_key: str) -> Tuple[List[str], str]:
    from omni_flow.deploy.launch.node_agent import _probe_local_accelerators
    _kind, acc_ids = _probe_local_accelerators()
    node_id = os.environ.get("OMNI_FLOW_NODE_ID") or socket.gethostname()
    return [str(i) for i in acc_ids], node_id


def _resolve_cluster_redis_url(
    redis_host: str,
    redis_port: int,
    redis_db: int = DEFAULT_REDIS_DB,
    redis_password: Optional[str] = None,
    redis_connection: Optional[str] = None,
    redis_master_ip: Optional[str] = None,
    redis_service: Optional[str] = None,
    redis_sentinels=(),
    redis_sentinel_port: Optional[int] = None,
) -> str:
    """Resolve Sentinel-aware Redis URL shared by scheduler, version registry, and CLI."""
    from omni_flow.utils.redis_management.deployment import (
        _infer_sentinel_port,
        connection_config,
        discover_cluster_from_peers,
        parse_peer_hosts,
    )

    redis_url = redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION")
    if not redis_url and redis_sentinels and redis_service:
        redis_url = connection_config(
            redis_host,
            int(redis_port),
            int(redis_db),
            redis_password,
            sentinels=redis_sentinels,
            service=redis_service,
        )
    if not redis_url:
        candidates = []
        for candidate in (redis_master_ip, redis_host, *(redis_sentinels or ())):
            for ip in parse_peer_hosts(candidate):
                if ip not in ("127.0.0.1", "localhost", "::1") and ip not in candidates:
                    candidates.append(ip)
        if candidates:
            try:
                discovered = discover_cluster_from_peers(
                    candidates,
                    service=redis_service,
                    redis_port=int(redis_port),
                    sentinel_port=_infer_sentinel_port(redis_sentinels, redis_sentinel_port),
                    password=redis_password,
                    db=int(redis_db),
                )
                redis_url = discovered["connection"]
            except Exception:
                pass
    if not redis_url:
        auth = f":{redis_password}@" if redis_password else ""
        redis_url = f"redis://{auth}{redis_host}:{int(redis_port)}/{int(redis_db)}"
    return str(redis_url)


def _connect_cluster_scheduler(
    redis_host: str,
    redis_port: int,
    redis_db: int = DEFAULT_REDIS_DB,
    redis_password: Optional[str] = None,
    deployment_id: Optional[str] = None,
    redis_connection: Optional[str] = None,
    redis_master_ip: Optional[str] = None,
    redis_service: Optional[str] = None,
    redis_sentinels=(),
    redis_sentinel_port: Optional[int] = None,
) -> Tuple[Any, str, int]:
    """Connect to Redis-backed ClusterScheduler and acquire/read a leader epoch."""
    from omni_flow.control_flow import native as cf_native

    namespace = str(deployment_id or os.environ.get("OMNI_DEPLOYMENT_ID") or "default")
    redis_url = _resolve_cluster_redis_url(
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=redis_db,
        redis_password=redis_password,
        redis_connection=redis_connection,
        redis_master_ip=redis_master_ip,
        redis_service=redis_service,
        redis_sentinels=redis_sentinels,
        redis_sentinel_port=redis_sentinel_port,
    )
    scheduler = cf_native().ClusterScheduler(redis_url, namespace)
    leader_id = os.environ.get("OMNI_FLOW_NODE_ID") or socket.gethostname()
    lease = scheduler.try_acquire_or_renew_leader(leader_id, 30_000)
    if lease is not None:
        return scheduler, str(lease.get("leader_id", leader_id)), int(lease.get("epoch", 1))
    current = scheduler.current_leader()
    if isinstance(current, dict) and current.get("leader_id") and current.get("epoch"):
        return scheduler, str(current["leader_id"]), int(current["epoch"])
    return scheduler, leader_id, 1


class RemoteMemoryManagerHandle:
    """Handle for a MemoryManagerActor running on a remote host via NodeAgent."""

    def __init__(
        self,
        *,
        actor_name: str,
        mm_name: str,
        node_id: str,
        owner_token: str,
        scheduler: Any,
        leader_id: str,
        epoch: int,
        redis_host: str,
        redis_port: int,
        redis_db: int,
        redis_password: Optional[str],
        redis_connection: Optional[str] = None,
        pid: Optional[int] = None,
        service_version: Optional[int] = None,
    ) -> None:
        self.name = actor_name
        self.mm_name = mm_name
        self._node_id = node_id
        self._owner_token = owner_token
        self._omni_deploy_owner = (node_id, owner_token)
        self._scheduler = scheduler
        self._leader_id = leader_id
        self._epoch = int(epoch)
        self._redis_host = redis_host
        self._redis_port = int(redis_port)
        self._redis_db = int(redis_db)
        self._redis_password = redis_password
        self._redis_connection = redis_connection
        self._pid = pid
        self._service_version = int(service_version) if service_version is not None else None
        self._client_config: Optional[Dict[str, Any]] = None
        self._stopped = False

    def ping(self) -> bool:
        if self._stopped:
            return False
        if not self.is_alive():
            return False
        getter = getattr(self._scheduler, "get_node_processes", None)
        if callable(getter):
            try:
                procs = getter(self._node_id) or []
                for rec in procs:
                    if str(rec.get("process_id")) == self.name:
                        return bool(rec.get("alive", True)) and bool(rec.get("healthy", True))
            except Exception:
                pass
        return True

    def get_pid(self) -> int:
        return int(self._pid or 0)

    def is_alive(self) -> bool:
        if self._stopped:
            return False
        try:
            live = self._scheduler.live_nodes()
            return any(str(n.get("node_id")) == self._node_id for n in live)
        except Exception:
            logger.debug(
                "Transient scheduler error checking MM node %s liveness; preserving alive state",
                self._node_id,
                exc_info=True,
            )
            return True

    def get_mm_info(self, timeout: float = DEFAULT_MM_INFO_POLL_TIMEOUT_S) -> Tuple[int, str]:
        import json as _json
        from omni_flow.deploy.launch.versioning import mm_info_redis_key
        from omni_flow.utils.redis_management.deployment import connect_primary_client

        key = mm_info_redis_key(self.mm_name, self._service_version)
        client = connect_primary_client(
            self._redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
            host=self._redis_host,
            port=self._redis_port,
            db=self._redis_db,
            password=self._redis_password,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
        )
        deadline = time.monotonic() + float(timeout)
        try:
            while time.monotonic() < deadline:
                if self._scheduler is not None:
                    if not self.is_alive():
                        raise RuntimeError(
                            f"Remote node '{self._node_id}' went offline while waiting for MM '{self.mm_name}'"
                        )
                    getter = getattr(self._scheduler, "get_node_processes", None)
                    if callable(getter):
                        try:
                            for rec in getter(self._node_id) or []:
                                if str(rec.get("process_id")) == self.name and rec.get("alive") is False:
                                    raise RuntimeError(
                                        f"Remote MM '{self.mm_name}' on node '{self._node_id}' exited during startup: {rec.get('detail') or rec}"
                                    )
                        except RuntimeError:
                            raise
                        except Exception:
                            pass
                raw = client.get(key)
                if raw:
                    info = _json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    published_owner = str(info.get("owner_token") or "")
                    if self._owner_token and published_owner != self._owner_token:
                        time.sleep(0.2)
                        continue
                    if info.get("ready") is False:
                        raise RuntimeError(
                            f"Remote MM '{self.mm_name}' on node '{self._node_id}' failed during startup: {info.get('error')}"
                        )
                    self._pid = info.get("pid") or self._pid
                    self._client_config = info.get("client_config")
                    return int(info["port"]), str(info["ipc_path"])
                time.sleep(0.2)
        finally:
            client.close()
        raise TimeoutError(f"Remote MM '{self.mm_name}' on node '{self._node_id}' did not publish info within {timeout}s")

    def get_client_config(self) -> Optional[Dict[str, Any]]:
        return self._client_config

    def stop(self, timeout: float = DEFAULT_PROCESS_STOP_TIMEOUT_S) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            live = self._scheduler.live_nodes()
            if not any(str(n.get("node_id")) == self._node_id for n in live):
                logger.warning(
                    "Skipping stop_process for MM '%s' on dead node '%s'",
                    self.name,
                    self._node_id,
                )
                return
        except Exception:
            pass
        import uuid as _uuid
        cmd_id = f"stop-mm-{_uuid.uuid4().hex[:12]}"
        leader_id, epoch = resolve_scheduler_leader(
            self._scheduler, self._leader_id, self._epoch
        )
        self._scheduler.dispatch_command(
            leader_id,
            int(epoch),
            self._node_id,
            {
                "kind": "stop_process",
                "command_id": cmd_id,
                "epoch": int(epoch),
                "process_id": self.name,
                "owner_token": self._owner_token,
                "timeout_seconds": int(max(5, timeout)),
            },
        )
        deadline = time.monotonic() + max(5.0, float(timeout))
        while time.monotonic() < deadline:
            if self._scheduler.get_receipt(cmd_id) is not None:
                return
            try:
                live = self._scheduler.live_nodes()
                if not any(str(n.get("node_id")) == self._node_id for n in live):
                    return
            except Exception:
                pass
            time.sleep(0.1)

    def shutdown(self) -> None:
        self.stop()


def _pg_info_from_gang_plan(
    group: Dict[str, Any],
    plan: Dict[str, Any],
    *,
    local_node_id: str,
    scheduler: Any,
    leader_id: str,
    leader_epoch: int,
) -> PlacementGroupInfo:
    layout = group['_layout']
    num_nodes = int(layout['num_nodes'])
    accel_per_node = int(layout['acc_per_node'])
    kind_str = group.get('accelerator_kind', 'GPU')
    kind = AcceleratorKind(kind_str) if isinstance(kind_str, str) else kind_str
    alloc_id = str(plan.get("allocation_id") or f"pg_{group.get('name', 'unnamed')}_0")
    node_hosts: Dict[str, str] = {}
    node_bundles: List[NodeBundle] = []
    for idx, bundle in enumerate(plan.get("bundles", [])):
        b_node_id = str(bundle["node_id"])
        b_host_ip = str(bundle["host_ip"])
        node_hosts[b_node_id] = b_host_ip
        phys_ids = [int(i) for i in bundle.get("accelerator_ids", [])]
        start = idx * accel_per_node
        node_bundles.append(NodeBundle(
            node_idx=idx,
            node_id=b_node_id,
            accelerator_ids=list(range(start, start + len(phys_ids))),
            local_accelerator_ids=phys_ids,
            num_accelerators=len(phys_ids),
            bundle_index=idx,
        ))
    return PlacementGroupInfo(
        pg=alloc_id,
        bundles=node_bundles,
        num_nodes=num_nodes,
        accelerators_per_node=accel_per_node,
        accelerator_kind=kind,
        node_hosts=node_hosts,
        local_node_id=local_node_id,
        scheduler=scheduler,
        leader_id=leader_id,
        leader_epoch=leader_epoch,
        allocation_id=alloc_id,
    )


def create_placement_group(
    group: Dict[str, Any],
    replica_idx: int,
    *,
    scheduler: Any = None,
    leader_id: Optional[str] = None,
    leader_epoch: Optional[int] = None,
    excluded_local_devices: Optional[set[int]] = None,
    service_version: Optional[int] = None,
) -> PlacementGroupInfo:
    """Allocate bundles for a resource group without Ray (local or ClusterScheduler)."""
    layout = group['_layout']
    num_nodes      = layout['num_nodes']
    accel_per_node = layout['acc_per_node']
    cpu_per_bundle = layout['cpu_per_bundle']
    if len(cpu_per_bundle) != num_nodes:
        raise ValueError(
            f"group '{group.get('name', 'unnamed')}': cpu_per_bundle 长度 "
            f"{len(cpu_per_bundle)} != num_nodes {num_nodes}"
        )
    group_name     = group.get('name', 'unnamed')
    kind_str       = group.get('accelerator_kind', 'GPU')
    kind           = AcceleratorKind(kind_str) if isinstance(kind_str, str) else kind_str
    pg_name = f"pg_{group_name}_{replica_idx}"
    local_nodes = _local_cluster_nodes()
    node = local_nodes[0]
    local_node_id = node["NodeID"]
    host_ip = node["NodeManagerAddress"]

    if scheduler is not None:
        try:
            live_nodes = scheduler.live_nodes()
        except Exception:
            live_nodes = []
        label_selector = group.get('label_selector') or None
        strategy = _ray_strategy(group)
        use_cluster_scheduler = bool(live_nodes) and (
            num_nodes > 1
            or bool(label_selector)
            or any(str(n.get("node_id")) != local_node_id for n in live_nodes)
        )
        min_distinct_nodes = num_nodes if strategy == "STRICT_SPREAD" else 1
        if use_cluster_scheduler and len(live_nodes) >= min_distinct_nodes:
            from omni_flow.deploy.launch.node_agent import allocate_gang_with_layers
            resolved_leader, resolved_epoch = resolve_scheduler_leader(
                scheduler, str(leader_id or local_node_id), int(leader_epoch or 1)
            )
            cpu_microcores = int(max(1.0, max(float(c) for c in cpu_per_bundle)) * 1_000_000)
            plan = allocate_gang_with_layers(
                scheduler,
                resolved_leader,
                resolved_epoch,
                allocation_id=pg_name,
                group_name=group_name,
                nodes_needed=num_nodes,
                accelerators_per_node=accel_per_node,
                cpu_microcores_per_node=cpu_microcores,
                accelerator_kind=kind.value,
                layer_members=[],
                label_selector=label_selector,
                placement_strategy=strategy,
                service_version=service_version,
            )
            logger.info(
                "ClusterScheduler Gang allocation '%s' ready (%d bundle(s) across %d host(s))",
                pg_name,
                len(plan.get("bundles", [])),
                len({str(b["node_id"]) for b in plan.get("bundles", [])}),
            )
            return _pg_info_from_gang_plan(
                group,
                plan,
                local_node_id=local_node_id,
                scheduler=scheduler,
                leader_id=resolved_leader,
                leader_epoch=resolved_epoch,
            )

    all_acc = sorted(int(gid) for gid in node.get("_accelerator_ids", []))
    if excluded_local_devices:
        avail_acc = [gid for gid in all_acc if gid not in excluded_local_devices]
    else:
        avail_acc = all_acc
    node_bundles: List[NodeBundle] = []
    for node_idx in range(num_nodes):
        start = node_idx * accel_per_node
        physical_ids = avail_acc[start:start + accel_per_node] if accel_per_node > 0 else []
        if accel_per_node > 0 and len(physical_ids) < accel_per_node:
            raise RuntimeError(
                f"group '{group_name}' requires {accel_per_node} local {kind.value}(s) "
                f"for bundle {node_idx}, but only {len(physical_ids)} unallocated remain "
                f"(all={all_acc}, already_allocated={sorted(excluded_local_devices or ())})"
            )
        node_bundles.append(NodeBundle(
            node_idx=node_idx, node_id=local_node_id,
            accelerator_ids=list(physical_ids),
            local_accelerator_ids=physical_ids,
            num_accelerators=accel_per_node,
            bundle_index=node_idx,
        ))
    if excluded_local_devices is not None:
        for bundle in node_bundles:
            excluded_local_devices.update(bundle.local_accelerator_ids)
    logger.info(f"Allocation '{pg_name}' ready ({num_nodes} bundles, {accel_per_node} accel/bundle)")
    return PlacementGroupInfo(
        pg=pg_name, bundles=node_bundles, num_nodes=num_nodes,
        accelerators_per_node=accel_per_node, accelerator_kind=kind,
        node_hosts={local_node_id: host_ip},
        local_node_id=local_node_id,
        scheduler=scheduler,
        leader_id=leader_id,
        leader_epoch=leader_epoch,
        allocation_id=pg_name,
    )


def _plan_all_cpu_affinities(instances: List[Tuple[Dict[str, Any], PlacementGroupInfo, int]]) -> None:
    """Partition each physical node once across every enabled group instance."""
    by_node = defaultdict(list)
    for group, pg_info, instance_idx in instances:
        policy = group.get('cpu_affinity') or {}
        for bundle in pg_info.bundles:
            if not bundle.node_id:
                if policy.get('enabled', False):
                    raise RuntimeError("automatic CPU affinity requires a physical Ray node_id")
                continue
            by_node[bundle.node_id].append((group, pg_info, instance_idx, bundle))

    for node_id, entries in by_node.items():
        enabled = [bool(g['cpu_affinity']['enabled']) for g, _, _, _ in entries]
        if not any(enabled):
            continue
        if not all(enabled):
            raise ValueError(f"CPU affinity on node {node_id}: all colocated resource groups must enable it")
        representative = entries[0]
        rep_pg = representative[1]
        if rep_pg.local_node_id and node_id != rep_pg.local_node_id:
            logger.info(
                "Skipping driver-side CPU affinity probe for remote node %s (managed by remote NodeAgent)",
                node_id,
            )
            continue
        physical_gpus = sorted({gpu for _, _, _, b in entries for gpu in b.local_accelerator_ids})
        rep_kind = str(getattr(rep_pg.accelerator_kind, 'value', rep_pg.accelerator_kind) or 'GPU').upper()
        serialized, gpu_numa = (
            _probe_cpu_topology(physical_gpus, rep_kind)
            if rep_kind != 'GPU'
            else _probe_cpu_topology(physical_gpus)
        )
        cores = [PhysicalCore(socket, core, numa, tuple(logical))
                 for socket, core, numa, logical in serialized]
        reserve = max(float(g['cpu_affinity']['reserve_percent']) for g, _, _, _ in entries)
        reuse_factor = min(int(g['cpu_affinity']['reuse_factor']) for g, _, _, _ in entries)
        consumers = []
        consumer_owners = {}
        owners = {}
        grouped = defaultdict(list)
        for group, pg_info, instance_idx, bundle in entries:
            grouped[(group['name'], instance_idx)].append(bundle)
        for group, pg_info, instance_idx, _ in entries:
            owner = (group['name'], instance_idx)
            if owner in owners:
                continue
            owners[owner] = (group, pg_info)
            bundles = grouped[owner]
            bundle_map = {b.bundle_index: b for b in bundles}
            percentages = group['cpu_affinity']['percentages']
            kind_upper = str(getattr(pg_info.accelerator_kind, 'value', pg_info.accelerator_kind) or 'GPU').upper()
            gpu_kind = kind_upper == 'GPU' or (kind_upper == 'NPU' and bool(gpu_numa))
            layout = group['_layout']
            role_located: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = {}
            for role in group['roles']:
                name = role['name']
                explicit = str(
                    ((role.get('ray_actor_options') or {}).get('env_vars') or {}).get('OMNI_FLOW_CPU_AFFINITY')
                    or ''
                ).strip()
                if explicit:
                    raise ValueError(f"{group['name']}: role {name} cannot combine explicit affinity with automatic affinity")
                located = []
                for replica_idx, slices in enumerate(layout['role_slices'][name]):
                    for slice_idx, bundle_idx in enumerate(slices):
                        bundle = bundle_map.get(bundle_idx)
                        if bundle is None:
                            continue
                        offsets = layout['role_local_ids'][name][replica_idx][slice_idx]
                        gpu_ids = tuple(bundle.local_accelerator_ids[i] for i in offsets)
                        located.append((f"role:{name}:{replica_idx}:{bundle_idx}", gpu_ids))
                role_located[name] = located
            node_default_weights: Dict[str, float] = {}
            for role in group['roles']:
                name = role['name']
                if not role_located[name]:
                    continue
                node_default_weights[name] = (
                    max(float(role['resource']['cpu']), 1.0)
                    if not role['resource']['accelerator'] else
                    max(float(role['resource']['cpu']),
                        4.0 * max(float(role['resource']['accelerator']), 1.0))
                )
            if group.get('memory_manager'):
                node_default_weights['memory_manager'] = 2.0 * len({
                    gpu for bundle in bundles
                    for gpu in bundle.local_accelerator_ids
                }) or 2.0
            group_scale = sum(node_default_weights.values()) or 1.0
            if not percentages:
                # Defaults are relative weights, not a claim about measured CPU
                # demand. GPU workers get four units per GPU; CPU roles use
                # their Ray declaration; the node MM gets two units per GPU.
                percentages = dict(node_default_weights)
            else:
                active_pct = sum(
                    float(percentages[name]) for name in node_default_weights
                    if name in percentages
                ) or 100.0
                percentages = {
                    name: group_scale * float(percentages[name]) / active_pct
                    for name in node_default_weights
                    if name in percentages
                }
            for role in group['roles']:
                name = role['name']
                located = role_located[name]
                for key, gpu_ids in located:
                    unique_key = f"{id(group)}:{instance_idx}:{key}"
                    consumers.append(CpuConsumer(
                        unique_key, float(percentages[name]) / len(located), gpu_ids,
                        require_local_gpu_cores=gpu_kind and bool(gpu_ids),
                    ))
                    consumer_owners[unique_key] = (owner, key)
            if group.get('memory_manager'):
                if str(group['memory_manager'].get('cpu_affinity') or '').strip():
                    raise ValueError(f"{group['name']}: memory_manager cannot combine explicit affinity with automatic affinity")
                representative_bundle = min(bundles, key=lambda b: b.bundle_index)
                gpu_ids = tuple(sorted({gpu for b in bundles for gpu in b.local_accelerator_ids}))
                key = f"mm:{representative_bundle.bundle_index}"
                unique_key = f"{id(group)}:{instance_idx}:{key}"
                consumers.append(CpuConsumer(
                    unique_key, float(percentages['memory_manager']), gpu_ids,
                    priority=1, require_local_gpu_cores=gpu_kind and bool(gpu_ids),
                ))
                consumer_owners[unique_key] = (owner, key)

        try:
            try:
                masks = plan_cpu_affinities(cores, consumers, gpu_numa,
                                            reserve_ratio=reserve / 100,
                                            reuse_factor=reuse_factor)
            except GpuLocalityError as exc:
                logger.warning(
                    "CPU affinity on node %s cannot satisfy GPU locality: %s; "
                    "using allowed CPUs with best-effort locality", node_id, exc,
                )
                masks = plan_cpu_affinities(
                    cores, consumers, gpu_numa, reserve_ratio=reserve / 100,
                    reuse_factor=reuse_factor, allow_remote_gpu_cores=True,
                )
        except RuntimeError as exc:
            raise RuntimeError(f"CPU affinity on node {node_id}: {exc}") from exc
        for consumer in consumers:
            mask = masks[consumer.key]
            if not mask:
                raise RuntimeError(f"CPU affinity on node {node_id}: no core for {consumer.key}")
            identity, key = consumer_owners[consumer.key]
            group = owners[identity][0]
            mask_set = parse_cpu_list(mask)
            physical_count = sum(bool(set(core.logical_cpus) & mask_set) for core in cores)
            node_plan = {'affinity': mask, 'physical_cores': physical_count}
            for bundle in grouped[identity]:
                group['_cpu_affinity_plan'].setdefault(bundle.bundle_index, {})[key] = node_plan
            logger.info("Auto CPU affinity %s: cpus=%s physical_cores=%d gpus=%s",
                        consumer.key, mask, physical_count, list(consumer.gpu_ids))

    for group, _, _ in instances:
        group['_layout']['_cpu_affinity_plan'] = group.get('_cpu_affinity_plan', {})
        group['_layout']['_cpu_affinity_set_omp'] = bool(
            (group.get('cpu_affinity') or {}).get('set_omp_num_threads', True)
        )


# ---------------------------------------------------------------------------
# MemoryManagerActor
# ---------------------------------------------------------------------------

def _memory_manager_native_preload_env() -> Dict[str, str]:
    """Forward only a compatible ``libstdc++`` preload to MM actors.

    ``ray_env_guard`` intentionally removes DolphinFS/NFS preload entries while
    connecting to Ray.  Mooncake's native extension, however, needs the newer
    GLIBCXX provided by ``create_env.sh`` on older host images.  MemoryManager
    actors do not inherit the driver environment, so without this narrow
    forwarding their subprocess can silently fall back to ``/lib64`` and fail
    before the transfer engine starts.  Do not forward filesystem preload
    libraries here; those are precisely the entries the guard excludes.
    """

    explicit = os.environ.get("OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD", "").strip()
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(
                "OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD does not exist: "
                f"{explicit}"
            )
        return {"LD_PRELOAD": explicit}

    candidates = []
    for entry in os.environ.get("LD_PRELOAD", "").split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        if os.path.basename(entry).startswith("libstdc++.so") and os.path.isfile(entry):
            candidates.append(entry)
    return {"LD_PRELOAD": os.pathsep.join(candidates)} if candidates else {}


def _memory_manager_observability_env() -> Dict[str, str]:
    """Explicitly forward opt-in diagnostics to the isolated MM actor.

    MemoryManager actors intentionally do not inherit the driver environment.
    Keep this allowlist narrow: these values are non-secret observability and
    memory-policy switches needed by both the actor and its MM subprocess.
    """

    # OMNI_FLOW_SHM_PREFIX is a run-scoped storage location, not merely a
    # diagnostic switch.  It must nevertheless be forwarded explicitly:
    # Ray actors intentionally do not inherit the driver's environment.  If
    # omitted, the MM subprocess falls back to the shared
    # /dev/shm/omni_flow directory, which may belong to another user/run.
    names = ("OMNI_FLOW_TRANSFER_DIAGNOSTICS",
        "PYTHONFAULTHANDLER",
        "OMNI_FLOW_SHM_PREFIX",
        "OMNI_FLOW_MM_RPC_DIAGNOSTICS",
        "OMNI_FLOW_VERIFY_REMOTE_BYTES",
        "OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS",
        "OMNI_FLOW_V2_TRACE_RECLAIM",
        "OMNI_FLOW_COW_BATCHED_COPY",
        "OMNI_FLOW_KV_COPY_BATCH_SIZE",
        "OMNI_FLOW_WATERMARK_OFFLOAD_ENABLED",
        "OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS",
        # Standard CPU heap policy must also reach the isolated native MM.
        # It changes tcmalloc's free-object cache, not model/MM pool capacity.
        "TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES",
    )
    return {
        name: value
        for name in names
        if (value := os.environ.get(name, "").strip())
    }


MemoryManagerActor = memory_manager_actor_class()


@dataclass
class MMEndpoint:
    """单个节点（bundle）上的 MemoryManager 端点信息。"""
    actor: Any
    actor_name: str
    mm_name: str
    port: int
    ipc_path: str
    bundle_index: int
    client_config: Optional[Dict[str, Any]] = None


def _launch_one_mm_actor(
    mm_dict: Dict[str, Any],
    group_name: str,
    pg_info: PlacementGroupInfo,
    bundle: NodeBundle,
    replica_idx: int,
    redis_host: str, redis_port: int, redis_db: int,
    redis_password: Optional[str],
    mm_actor_start_timeout: int = DEFAULT_MM_ACTOR_START_TIMEOUT_S,
    mm_info_timeout: int = DEFAULT_MM_INFO_TIMEOUT_S,
) -> MMEndpoint:
    """在指定 bundle（节点）上启动一个 MemoryManagerActor 并等待就绪。

    mm_actor_start_timeout / mm_info_timeout 来自 resources.ray（RayConfig），
    由 launch_mm_actors 透传，不再读环境变量。
    """
    node_idx   = bundle.bundle_index
    mm_dict = dict(mm_dict)
    actor_inventory = mm_dict.pop("_actor_inventory", None)
    redis_connection = mm_dict.pop("_redis_connection", None)
    auto_plan = (mm_dict.pop('_cpu_affinity_plan', {}) or {}).get(node_idx, {})
    auto_mm = auto_plan.get(f"mm:{node_idx}") or next(
        (plan for key, plan in auto_plan.items() if key.startswith("mm:")),
        None,
    )
    set_auto_omp = mm_dict.pop('_cpu_affinity_set_omp', True)
    if auto_mm:
        mm_dict['cpu_affinity'] = auto_mm['affinity']
    mm_name    = get_mm_name(f"{group_name}_{replica_idx}_node{node_idx}")
    actor_name = f"mm_actor_{group_name}_{replica_idx}_node{node_idx}"

    logger.info(f"Launching MemoryManagerActor '{actor_name}' (mm_name='{mm_name}')")

    # MM 需要访问资源组内所有 GPU（HBM allocation、CUDA stream、RDMA 注册等），
    # 通过 runtime_env.env_vars 显式设置 CUDA_VISIBLE_DEVICES 为本节点上 PG
    # 所有 bundle 的物理 GPU ID 并集（排序去重）。这样 MM 能在每张 bundle
    # 持有的物理卡上分别建 HBM pool（hbm_capacity_gb 列表长度=可见卡数），
    # 不同 bundle 的 worker（llm / llm_prefill）通过 OMNI_FLOW_NODE_OWNED_DEVICE_KEYS
    # 各自关联到自己那张卡的 pool，KV cache 落在不同 GPU 上。
    # 前提：同一 group 的 bundles 落在同一物理节点（resource 配置 num_nodes=1）。
    # 同时 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 阻止 Ray 根据 num_gpus 覆盖。
    # num_gpus 必须为 0：Ray 2.55+ 在 worker 启动早期（runtime_env 生效前）会对
    # num_gpus>0 的 actor 执行 accelerator ID 映射，若 PG 分配的逻辑 GPU 索引
    # 超出父进程可见设备列表长度，会触发 IndexError 导致 actor 崩溃。
    # GPU 可见性完全由 runtime_env.env_vars 中的 CUDA_VISIBLE_DEVICES 控制。
    _mm_env: Dict[str, str] = {**_memory_manager_native_preload_env(), **data_flow_environment(metadata=True)}
    if mm_dict.get("omp_num_threads") is not None:
        _mm_env["OMP_NUM_THREADS"] = str(mm_dict["omp_num_threads"])
    _apply_cpu_thread_env(_mm_env, auto_mm["physical_cores"] if auto_mm and set_auto_omp else 0)
    if os.environ.get("PYTHONPATH"):
        _mm_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    _mm_env.update(_memory_manager_observability_env())
    # Propagate only an explicit override. Automatic selection runs inside
    # the target actor, where verbs visibility can differ from the driver.
    if os.environ.get("OMNI_FLOW_IB_DEVICE"):
        _mm_env["OMNI_FLOW_IB_DEVICE"] = os.environ["OMNI_FLOW_IB_DEVICE"]
    for _redis_meta_var in (
        "OMNI_FLOW_REDIS_GPAGE_BUCKETS",
        "OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS",
        "OMNI_FLOW_REDIS_MACRO_PAGE_COUNT",
    ):
        if os.environ.get(_redis_meta_var):
            _mm_env[_redis_meta_var] = os.environ[_redis_meta_var]
    if redis_connection:
        _mm_env["OMNI_FLOW_REDIS_CONNECTION"] = redis_connection
    native_preload = _mm_env.get("LD_PRELOAD")
    if pg_info.accelerators_per_node > 0:
        # 用当前 bundle 所在物理 node_id 聚合该节点上所有 bundle 的物理卡，
        # 作为 MM 子进程 VISIBLE_DEVICES。这样 launch_mm_actors 按 node_id
        # 去重后，每个物理节点的 MM 看到的是本节点全部 bundle 的卡的并集（而不是
        # 永远拿 bundle_index=0 所在节点的卡，那在多节点场景下是错的）。
        mm_local_ids: List[int] = []
        if bundle.node_id:
            for b in pg_info.bundles:
                if b.node_id == bundle.node_id:
                    mm_local_ids.extend(b.local_accelerator_ids)
            mm_local_ids = sorted(set(mm_local_ids))
        if not mm_local_ids:
            # node_id 探测失败时，至少使用本 bundle 的设备集合。
            mm_local_ids = (
                list(bundle.local_accelerator_ids)
                or list(range(pg_info.accelerators_per_node))
            )
        # 可见设备相关 env（主键 + NOSET + NPU 兼容键）统一由 helper 生成，
        # 与 worker.py 共用同一张映射表，避免各处硬编码 NPU 分支导致键名不一致。
        _kind = pg_info.accelerator_kind
        _mm_devices = ','.join(map(str, mm_local_ids))
        _mm_env.update(build_accelerator_visibility_env(_kind, _mm_devices))
        # 把可见加速卡列表 + kind 写进本 actor 专属的 mm_config 副本（见下方 dict(mm_dict)），
        # actor.__init__ 再显式注入到 subprocess env，绕开 Ray runtime_env / num_gpus 对
        # VISIBLE_DEVICES 的二次覆盖（这是导致 MM 子进程只看到 1 张卡的根因）。
        # 注意：绝不能改传入的共享 mm_dict——多物理节点时同一个 mm_dict 对象会被
        # 复用，就地写入会让第 2 个节点看到第 1 个节点残留的字段。
        _mm_extra = {
            'accelerator_visible_devices': _mm_devices,
            # 传递 accelerator_kind 给 MM，用于选择 torch device 前缀 (cuda/npu/tpu)
            'accelerator_kind': _kind.value,
        }
    else:
        _mm_extra = {}
    if native_preload:
        _mm_extra['native_libstdcxx_preload'] = native_preload

    # 本 actor 专属的 mm_config：拷贝共享 mm_dict 后叠加 visible_devices/kind，
    # 避免污染跨 bundle/节点复用的原始 dict。
    mm_config_for_actor = dict(mm_dict)
    mm_config_for_actor.update(_mm_extra)

    process_token = prepare_owner(_mm_env)
    target_bundle = next(b for b in pg_info.bundles if b.bundle_index == node_idx)
    target_node_id = target_bundle.node_id
    target_host_ip = (pg_info.node_hosts or {}).get(target_node_id)
    if target_host_ip and not mm_config_for_actor.get("_host_ip"):
        mm_config_for_actor["_host_ip"] = str(target_host_ip).strip("[] ")
    is_remote_mm = bool(
        pg_info.scheduler is not None
        and pg_info.local_node_id
        and target_node_id != pg_info.local_node_id
    )
    mm_service_version = mm_config_for_actor.get("_service_version")
    if is_remote_mm:
        import base64 as _base64
        import json as _json
        from omni_flow.deploy.launch.mm_runner import MM_SPEC_B64_ENV
        from omni_flow.deploy.launch.worker import _dispatch_remote_start_command

        mm_spec = {
            "mm_config": mm_config_for_actor,
            "mm_name": mm_name,
            "actor_name": actor_name,
            "group_name": group_name,
            "redis_host": redis_host,
            "redis_port": int(redis_port),
            "redis_db": int(redis_db),
            "redis_password": redis_password,
            "redis_connection": redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
            "mm_info_timeout": float(mm_info_timeout - 10),
            **({"service_version": int(mm_service_version)} if mm_service_version is not None else {}),
        }
        remote_mm_env = dict(_mm_env)
        remote_mm_env["OMNI_FLOW_PROCESS_KIND"] = "mm"
        if mm_service_version is not None:
            remote_mm_env["OMNI_FLOW_SERVICE_VERSION"] = str(int(mm_service_version))
        remote_mm_env[MM_SPEC_B64_ENV] = _base64.b64encode(
            _json.dumps(mm_spec, default=str).encode("utf-8")
        ).decode("ascii")
        resolved_leader, epoch = resolve_scheduler_leader(
            pg_info.scheduler,
            str(pg_info.leader_id or pg_info.local_node_id),
            int(pg_info.leader_epoch or 1),
        )
        remote_mm_accel_ids = (
            list(mm_local_ids)
            if pg_info.accelerators_per_node > 0 and mm_local_ids
            else list(target_bundle.local_accelerator_ids)
        )
        receipt = _dispatch_remote_start_command(
            scheduler=pg_info.scheduler,
            leader_id=resolved_leader,
            epoch=epoch,
            node_id=target_node_id,
            process_id=actor_name,
            allocation_id=str(pg_info.allocation_id or pg_info.pg),
            role="memory_manager",
            layer=0,
            executable=sys.executable,
            args=["-m", "omni_flow.deploy.launch.mm_runner", "--spec-env"],
            env=remote_mm_env,
            accelerator_ids=remote_mm_accel_ids,
            timeout=float(mm_actor_start_timeout),
        )
        actor = RemoteMemoryManagerHandle(
            actor_name=actor_name,
            mm_name=mm_name,
            node_id=target_node_id,
            owner_token=process_token,
            scheduler=pg_info.scheduler,
            leader_id=resolved_leader,
            epoch=epoch,
            redis_host=redis_host,
            redis_port=redis_port,
            redis_db=redis_db,
            redis_password=redis_password,
            redis_connection=redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
            pid=receipt.get("pid"),
            service_version=mm_service_version,
        )
    else:
        prev_env = {k: os.environ.get(k) for k in _mm_env}
        try:
            os.environ.update(_mm_env)
            actor = MemoryManagerActor(
                mm_config=mm_config_for_actor, mm_name=mm_name,
                redis_host=redis_host, redis_port=redis_port,
                redis_db=redis_db, redis_password=redis_password,
            )
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    bind_owner(actor, target_node_id, process_token)
    if actor_inventory is not None:
        actor_inventory.append(actor)

    try:
        actor.ping()
        pid = actor.get_pid()
        logger.info(f"MemoryManagerActor '{actor_name}' ready (pid={pid})")

        # 通过 Actor 内部轮询 info_file，等待 MM 完成启动，拿到实际 port 和 ipc_path。
        logger.info(f"Waiting for MM '{mm_name}' to write port/ipc_path...")
        mm_port, mm_ipc_path = actor.get_mm_info(timeout=float(mm_info_timeout - 10))

        logger.info(
            f"MM '{mm_name}' info: port={mm_port}, ipc_path={mm_ipc_path}. "
            f"Checking native MM readiness..."
        )
        client_config = actor.get_client_config()
        if not is_remote_mm:
            try:
                import json as _json
                from omni_flow.deploy.launch.versioning import mm_info_redis_key
                from omni_flow.utils.redis_management.deployment import connect_primary_client
                _mm_info_client = connect_primary_client(
                    redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
                    host=redis_host,
                    port=int(redis_port),
                    db=int(redis_db),
                    password=redis_password,
                    socket_timeout=5.0,
                    socket_connect_timeout=5.0,
                )
                try:
                    _mm_info_client.set(
                        mm_info_redis_key(mm_name, mm_service_version),
                        _json.dumps({
                            "mm_name": mm_name,
                            "actor_name": actor_name,
                            "group_name": group_name,
                            "host": str(target_host_ip).strip("[] ") if target_host_ip else None,
                            "owner_token": process_token,
                            "pid": pid,
                            "port": mm_port,
                            "ipc_path": mm_ipc_path,
                            "client_config": client_config,
                        }),
                        ex=3600,
                    )
                finally:
                    _mm_info_client.close()
            except Exception:
                pass
    except BaseException as e:
        # Preserve original child identities before signalling a partial MM.
        terminate_actors([actor])
        if not isinstance(e, Exception):
            raise
        raise RuntimeError(f"Failed to start MM '{mm_name}': {e}") from e
    return MMEndpoint(
        actor=actor, actor_name=actor_name, mm_name=mm_name,
        port=mm_port, ipc_path=mm_ipc_path, bundle_index=node_idx, client_config=client_config,
    )


def launch_mm_actors(
    group: Dict[str, Any],
    pg_info: PlacementGroupInfo,
    replica_idx: int,
    redis_host: str, redis_port: int, redis_db: int,
    redis_password: Optional[str],
    mm_actor_start_timeout: int = DEFAULT_MM_ACTOR_START_TIMEOUT_S,
    mm_info_timeout: int = DEFAULT_MM_INFO_TIMEOUT_S,
    actor_inventory: Optional[List[Any]] = None,
) -> Dict[int, MMEndpoint]:
    """为资源组的每个**物理节点**启动一个 MemoryManagerActor。

    去重维度是 ray 物理 `node_id`（不是 PG bundle_index）：
    多 bundle 落到同一物理节点时（PACK 单机 PD 场景：llm/llm_prefill 各占一卡，
    bundle 0/1 同节点），只起一个 MM，所有同节点 bundle 共用，
    这样 SglangBackend.sync_global_params_page_count 的
    expected_member_count=N 才能在同一 MM 收齐 N 个 proposed 完成 finalize
    （N 由 kv_barrier_planner.plan_kv_sync_expected 按本组共享成员数自动推算；
    参考 BUG_PD_KV_SYNC_DEADLOCK.md Plan B）。
    多机 STRICT_SPREAD 场景每 bundle 独占 node_id，行为与旧版一致。

    每个节点的 MM 通过 IPC + CUDA IPC 服务本节点上的所有 Role。

    Returns:
        Dict[bundle_index -> MMEndpoint]；同一物理节点上的多个 bundle_index
        会映射到同一个 MMEndpoint 实例。无 memory_manager 配置时返回 {}。
    """
    mm_config = group.get('memory_manager')
    if not mm_config:
        return {}

    group_name = group.get('name', 'unnamed')
    mm_dict = dict(mm_config if isinstance(mm_config, dict) else mm_config.model_dump())
    mm_dict["_actor_inventory"] = actor_inventory
    mm_dict['_cpu_affinity_plan'] = group.get('_cpu_affinity_plan', {})

    mm_dict['_cpu_affinity_set_omp'] = group['_layout'].get('_cpu_affinity_set_omp', True)
    # 按 ray 物理 node_id 去重：同节点的多个 bundle 共用一个 MM。
    # 以每个 node_id 上 bundle_index 最小者作为"代表 bundle"启动 MM；
    # 这样单 bundle/节点（多机 STRICT_SPREAD）的命名与旧版完全一致。
    # 空 node_id（探测失败的退化场景）保留按 bundle 一对一映射的旧行为，
    # 避免误把多个未识别 bundle 强行合并到同一 MM。
    mm_by_node: Dict[int, MMEndpoint] = {}
    ep_by_node_id: Dict[str, MMEndpoint] = {}
    try:
        for bundle in sorted(pg_info.bundles, key=lambda b: b.bundle_index):
            node_id = bundle.node_id or ""
            ep = ep_by_node_id.get(node_id) if node_id else None
            if ep is None:
                ep = _launch_one_mm_actor(
                    mm_dict, group_name, pg_info, bundle, replica_idx,
                    redis_host, redis_port, redis_db, redis_password,
                    mm_actor_start_timeout=mm_actor_start_timeout,
                    mm_info_timeout=mm_info_timeout,
                )
                if node_id:
                    ep_by_node_id[node_id] = ep
            else:
                logger.info(
                    f"Bundle {bundle.bundle_index} shares physical node with "
                    f"bundle {ep.bundle_index}; reusing MM '{ep.mm_name}' "
                    f"(port={ep.port})"
                )
            mm_by_node[bundle.bundle_index] = ep
    except BaseException:
        terminate_actors(_unique_actors([ep.actor for ep in mm_by_node.values()]))
        raise
    unique_mm_count = len({id(ep) for ep in mm_by_node.values()})
    logger.info(
        f"Group '{group_name}' replica {replica_idx}: "
        f"{unique_mm_count} MemoryManagerActor(s) started for "
        f"{len(mm_by_node)} bundle(s) (deduped by physical node_id)"
    )
    return mm_by_node


# ---------------------------------------------------------------------------
# Role launching
# ---------------------------------------------------------------------------

def _resolve_role_class(role_class_str: Optional[str]):
    if not role_class_str:
        from omni_flow.control_flow.sdk.role import RoleImpl
        return RoleImpl
    try:
        mod_path, cls_name = role_class_str.rsplit('.', 1)
        legacy_prefixes = (
            'omni_flow.control_flow.roles',
            'omni_flow.control_flow.graph',
            'omni_flow.control_flow.runtime',
            'omni_flow.control_flow.execution',
            'omni_flow.control_flow.discovery',
            'omni_flow.control_flow.transport',
            'omni_flow.control_flow.protocol',
            'omni_flow.control_flow.timeline',
            'omni_flow.control_flow_api',
            'omni_flow.control_flow_rust',
        )
        if any(mod_path == prefix or mod_path.startswith(prefix + '.') for prefix in legacy_prefixes):
            raise ValueError('the historical Python control-flow backend cannot be used for deployment')
        return getattr(importlib.import_module(mod_path), cls_name)
    except Exception as e:
        raise ImportError(
            f"Failed to load role class '{role_class_str}': {e}\n"
            "请检查 role_class 路径是否正确，以及相关依赖（如 sglang）是否已安装并在 PYTHONPATH 中。"
        ) from e


def _is_script_role_class(role_class_str: Optional[str]) -> bool:
    """判断 role_class 是否指向脚本文件（.sh / .py 结尾）。

    脚本型 role 不走 Python Ray Actor 反射实例化路径，而是由
    ``ShellRoleActor`` 在目标 bundle 上 ``subprocess.Popen`` 启动，
    脚本进程内自行实例化 RoleImpl 接入框架。
    """
    if not role_class_str:
        return False
    lower = role_class_str.strip().lower()
    return lower.endswith(".sh") or lower.endswith(".py")


def _fetch_master_addr_port_sync(pg_info, bundle_idx: int) -> Tuple[str, str]:
    """同步获取指定 bundle 所在节点的 IP 与一个空闲端口（master 通道）。

    复用 worker.py 的 Ray remote 函数 ``_get_master_addr_port``，在目标
    bundle 上调度执行。
    """
    return fetch_master_addr_port(pg_info, bundle_idx)


class _ShellRoleWorkerGroup:
    """脚本型 role 的 WorkerGroup 兼容 shim。

    框架的 ``block_until_all_workers_alive`` / ``get_master_addr`` 等接口
    在脚本型 role 上只需透传给 ``ShellRoleActor.is_alive``。本 shim 把
    ``ShellRoleActor`` 句柄包成与 ``RayWorkerGroup`` 同接口。
    """

    def __init__(self, actors: List[Any]) -> None:
        self._actors = actors
        self._master_addr: Optional[str] = None
        self._master_port: Optional[str] = None

    def block_until_all_workers_alive(
        self,
        timeout: int = DEFAULT_WORKER_READY_TIMEOUT_S,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        if not self._actors:
            return
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return
            for actor in self._actors:
                popen = getattr(actor, "_popen", None) or getattr(actor, "_proc", None)
                if popen is not None and popen.poll() is not None:
                    raise RuntimeError(
                        f"ShellRole actor '{getattr(actor, 'name', actor)}' exited during startup (rc={popen.returncode})"
                    )
            try:
                results = [a.is_alive() for a in self._actors]
                if all(results):
                    return
            except Exception:
                pass
            if stop_event is not None:
                stop_event.wait(1.0)
            else:
                time.sleep(1.0)
        raise TimeoutError(
            f"ShellRole actors not alive within {timeout}s "
            f"(role actors may still be initializing tritonserver)"
        )

    def get_workers(self) -> List[Any]:
        return self._actors

    def get_master_addr(self) -> Optional[str]:
        return self._master_addr

    def get_master_port(self) -> Optional[str]:
        return self._master_port

    def shutdown(self) -> None:
        for a in self._actors:
            try:
                a.stop()
            except Exception:
                pass
        self._actors.clear()
        _release_master_port(self._master_port)


def _mm_env_vars(
    mm_name: Optional[str],
    mm_actor_name: Optional[str],
    mm_port: Optional[int] = None,
    mm_ipc_path: Optional[str] = None,
) -> Dict[str, str]:
    """构造注入到 Role Actor 进程的 MM 相关环境变量。

    包括：
      - __OMNI_FLOW_MM_NAME__:      MM 的 Redis 注册名
      - __OMNI_FLOW_MM_ACTOR_NAME__: MemoryManagerActor 的 Ray actor 名
      - __OMNI_FLOW_MM_PORT__:      MM 实际监听的 TCP 端口
      - __OMNI_FLOW_MM_IPC_PATH__:  MM 的 ZMQ IPC socket 路径（同机高性能通道）
    """
    env: Dict[str, str] = {}
    if mm_name:
        env["__OMNI_FLOW_MM_NAME__"] = mm_name
    if mm_actor_name:
        env["__OMNI_FLOW_MM_ACTOR_NAME__"] = mm_actor_name
    if mm_port is not None:
        env["__OMNI_FLOW_MM_PORT__"] = str(mm_port)
    if mm_ipc_path:
        env["__OMNI_FLOW_MM_IPC_PATH__"] = mm_ipc_path
    return env


def _mm_env_by_bundle(
    mm_by_node: Optional[Dict[int, MMEndpoint]],
) -> Dict[int, Dict[str, str]]:
    """把每节点 MM 端点映射成 {bundle_index: MM 环境变量 dict}。

    供 RayWorkerGroup 按 actor 落点 bundle 注入对应节点 MM 的发现信息，
    确保 node-N 上的 Role actor 连接 node-N 的 MM（IPC 同机通道）。
    无 MM 时返回 {}。
    """
    if not mm_by_node:
        return {}
    return {
        bundle_idx: {
            **_mm_env_vars(ep.mm_name, ep.actor_name, mm_port=ep.port, mm_ipc_path=ep.ipc_path),
            **data_flow_environment(),
            **worker_client_environment(ep.client_config),
        }
        for bundle_idx, ep in mm_by_node.items()
    }


def _plan_kv_sync_expected_by_role_bundle(
    mm_by_node: Optional[Dict[int, "MMEndpoint"]],
    group: Dict[str, Any],
    role_flags: Dict[str, Dict[str, Any]],
) -> Dict[Tuple[int, str], int]:
    """Return per-role page-count membership for every MM bundle.

    Weight-load barriers are device-wide, but page-count synchronization is
    scoped to a physical GlobalParameters resource.  Keep the result out of
    the shared bundle environment so two roles on one bundle may receive
    different counts.
    """
    flag_map = {
        name: bool(flags.get("needs_kv_pool_barrier"))
        for name, flags in role_flags.items()
    }
    if not mm_by_node or not any(flag_map.values()):
        return {}
    try:
        mm_groups = mm_bundle_groups_from_mm_by_node(mm_by_node)
        pool_resources = {
            name: tuple(flags.get("kv_pool_resources", ()))
            for name, flags in role_flags.items()
            if "kv_pool_resources" in flags
        }
        expected = plan_kv_sync_expected_by_role(
            group, flag_map, mm_groups, pool_resources
        )
        if expected:
            logger.info(
                f"KV-sync expected by GP resource for group "
                f"'{group.get('name')}': {dict(sorted(expected.items()))}"
            )
        return expected
    except Exception as _e:
        raise RuntimeError("Failed to plan KV page-count membership") from _e



def _load_app_config(
    config_path: Optional[str],
    role_name: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Dict], Dict]:
    """从应用配置文件（config.yaml）中加载配置，支持环境变量替换和角色配置继承。

    与旧的 start_one_role.sh 方式一致：
      global_config = replace_yaml_with_envs(config_path)
      config = global_config[role_name]

    支持通过 ``__extends__`` 字段继承其他角色的配置：
      role_a:
        __extends__: role_b  # 继承 role_b 的全部配置
        backend_params:
          port: 9000         # 仅覆盖 port，其余字段继承自 role_b

    继承规则：
      - 支持多级递归继承（A __extends__ B __extends__ C ...），自动追溯到源头角色。
      - dict 类型的值递归子模块合并，不会整体替换。
      - 当前角色声明的配置优先级高于被继承角色。
      - 检测到循环继承时抛出 ValueError。

    Args:
        config_path: 应用配置文件路径（config.yaml）。
        role_name:   当前角色名，用于从 global_config 中切割单角色配置。
        extra_env:   额外替换变量（优先级高于 os.environ），通常来自
                     resource.yaml 中该角色的 ray_actor_options.env_vars，
                     使得 config.yaml 中的 ${VAR} 能引用这些运行时变量。

    Returns:
        (role_config, global_config):
          - role_config:  config.yaml[role_name]（单角色配置，已应用继承合并，环境变量已替换）
          - global_config: 整个 config.yaml（全量配置，环境变量已替换，未应用继承）
    """
    if not config_path:
        return None, {}
    # 相对路径基于当前工作目录解析
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.getcwd(), config_path)
    if not os.path.exists(config_path):
        logger.warning(f"config_path '{config_path}' not found, role '{role_name}' will get config=None")
        return None, {}
    global_config = replace_yaml_with_envs(input_path=config_path, extra_env=extra_env)
    # 先尝试通过继承链解析角色配置（支持 __extends__ 字段）
    role_config = _resolve_role_config_with_extends(role_name, global_config)
    if role_config is None:
        logger.warning(f"config_path '{config_path}' has no section for role '{role_name}', config=None")
    return role_config, global_config


def _launch_one_role(
    role_cfg: Dict[str, Any],
    group_name: str,
    group_layout: Dict[str, Any],
    group_config_path: Optional[str],
    pg_info: PlacementGroupInfo,
    grp_replica_idx: int,
    graph_config,  # str | List[str]：单图字符串或多图路径列表
    raw_config: Dict,
    redis_host: str, redis_port: int, redis_db: int, redis_password: Optional[str],
    mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
    barrier_assignments: Optional[Dict[Tuple[str, str, int], "RoleBarrierAssignment"]] = None,
    kv_sync_expected_by_role_bundle: Optional[Dict[Tuple[int, str], int]] = None,
    resource_config_path: Optional[str] = None,
    resolved_role_class: Optional[type] = None,
) -> Tuple[str, Dict[str, Any]]:
    """启动单个角色的所有 replica，返回 (role_name, {'worker_groups', 'actors'})。"""
    role_name  = role_cfg['name']
    resource_spec = role_cfg['resource']
    replicas   = resource_spec['replicas']
    mm_env_by_bundle = mm_env_by_bundle or {}
    kv_sync_expected_by_role_bundle = kv_sync_expected_by_role_bundle or {}
    role_mm_env_by_bundle = {
        bundle_idx: dict(env) for bundle_idx, env in mm_env_by_bundle.items()
    }
    for (bundle_idx, expected_role), expected in (
        kv_sync_expected_by_role_bundle.items()
    ):
        if expected_role != role_name:
            continue
        role_mm_env_by_bundle.setdefault(bundle_idx, {})[
            ENV_KV_SYNC_EXPECTED_AUTO
        ] = str(expected)

    # 注入 layout 信息给 worker.py 使用：
    #   - bundle_slices: 该 role 每个 replica 占的 PG bundle 索引列表（来自 layout 推算）
    #   - layer:         归一化后的 layer 编号（决定是否真实占 GPU 配额）
    role_cfg_with_layout = dict(role_cfg)
    role_cfg_with_layout['_bundle_slices']    = group_layout['role_slices'][role_name]
    role_cfg_with_layout['_bundle_local_ids'] = group_layout['role_local_ids'][role_name]
    role_cfg_with_layout['_layer']            = group_layout['role_layers'].get(role_name, 0)
    role_cfg_with_layout['_cpu_affinity_plan'] = group_layout.get('_cpu_affinity_plan', {})
    role_cfg_with_layout['_cpu_affinity_set_omp'] = group_layout.get('_cpu_affinity_set_omp', True)
    if group_layout.get('_conversion_scope'):
        role_cfg_with_layout['_conversion_scope'] = dict(group_layout['_conversion_scope'])

    # resource.yaml 中该角色的 env_vars（用于 config.yaml 的 ${VAR} 替换）
    role_env_vars: Dict[str, str] = (
        (role_cfg.get('ray_actor_options') or {}).get('env_vars') or {}
    )
    role_app_config, full_app_config = _load_app_config(
        group_config_path, role_name, extra_env=role_env_vars or None
    )

    logger.info(f"Launching role '{role_name}' x{replicas}")
    worker_groups, actors = [], []

    # ── 脚本型 role：ShellRoleActor Popen 启动脚本 ──────────────────────
    role_class_str = role_cfg.get('role_class')
    if _is_script_role_class(role_class_str):
        from omni_flow.deploy.launch.shell_role import ShellRoleActor
        from omni_flow.deploy.launch.worker import build_bundle_env

        script_path = role_class_str
        # 相对路径基于当前工作目录解析
        if not os.path.isabs(script_path) and not os.path.exists(script_path):
            # 尝试相对 cwd 解析（已在 cwd 校验过），保留原值让 Popen 报错
            pass

        # graph_config 可能是单路径或列表；脚本型 role 把全部图路径用 ';' 分号拼接
        # 注入 OMNI_FLOW_GRAPH_PATH，子进程 RoleImpl.from_env() 内 split 还原成 list。
        # 多图场景下脚本进程自行决定加载哪张图。
        if isinstance(graph_config, (list, tuple)):
            graph_path_for_env = ";".join(str(g) for g in graph_config if g)
        else:
            graph_path_for_env = str(graph_config) if graph_config else ""

        for rep_idx in range(replicas):
            bundle_indices = role_cfg_with_layout['_bundle_slices'][rep_idx]
            local_ids_per_bundle = role_cfg_with_layout['_bundle_local_ids'][rep_idx]
            world_size = len(bundle_indices)
            rep_actors = []

            master_addr: Optional[str] = None
            master_port: Optional[str] = None
            for node_idx, bundle_idx in enumerate(bundle_indices):
                # master addr/port 取自 rank-0 bundle，作为整个 replica 共享的
                # master 通道；后续 rank 复用同一 addr/port（与 RayWorkerGroup 一致）。
                if node_idx == 0:
                    master_addr, master_port = _fetch_master_addr_port_sync(
                        pg_info, bundle_idx
                    )

                actor_name, log_file = build_role_actor_identity(
                    group_name=group_name,
                    group_replica_idx=grp_replica_idx,
                    role_name=role_name,
                    master_addr=master_addr,
                    master_port=master_port,
                    replica_idx=rep_idx,
                    node_idx=node_idx,
                )

                offsets = list(local_ids_per_bundle[node_idx])
                env_vars = build_bundle_env(
                    pg_info=pg_info,
                    bundle_idx=bundle_idx,
                    local_offsets=offsets,
                    role_name=role_name,
                    master_addr=master_addr,
                    master_port=master_port,
                    node_rank=node_idx,
                    world_size=world_size,
                    actor_name=actor_name,
                    log_file=log_file,
                    mm_env_by_bundle=role_mm_env_by_bundle,
                )
                conversion_scope = role_cfg_with_layout.get('_conversion_scope')
                if isinstance(conversion_scope, dict) and conversion_scope.get('deployment_id') and conversion_scope.get('resource_group'):
                    bundle = next(b for b in pg_info.bundles if b.bundle_index == bundle_idx)
                    available = sorted(bundle.local_accelerator_ids)
                    phys_ids = [available[i] for i in offsets] if offsets else []
                    cpu_cores = float((role_cfg.get('resource') or {}).get('cpu', 0) or 0)
                    binding = build_resource_placement_binding(
                        conversion_scope,
                        node_id=bundle.node_id,
                        accelerator_kind=pg_info.accelerator_kind,
                        physical_device_ids=phys_ids,
                        cpu_microcores=int(round(cpu_cores * 1_000_000)) if cpu_cores > 0 else (0 if phys_ids else 1_000_000),
                        execution_group_id=f"{role_name}:replica:{group_name}_{grp_replica_idx}_{rep_idx}",
                        execution_members=world_size,
                        node_rank=node_idx,
                    )
                    env_vars["OMNI_FLOW_RESOURCE_PLACEMENT_JSON"] = json.dumps(binding)

                # Keep role subprocesses on the same run-owned SHM namespace
                # as their MemoryManager actor.  Ray runtime_env isolation
                # means this value cannot be expected to arrive by inheritance.
                env_vars.update(_driver_storage_env())

                # 注入脚本型 role 专用环境变量：让子进程内的 RoleImpl 能读图路径、
                # redis、角色名等参数自行实例化。
                env_vars["OMNI_FLOW_ROLE"] = role_name
                env_vars["OMNI_FLOW_GRAPH_PATH"] = graph_path_for_env
                if group_layout.get("_redis_connection"):
                    env_vars["OMNI_FLOW_REDIS_CONNECTION"] = group_layout["_redis_connection"]
                if group_layout.get("_native_revision"):
                    env_vars["OMNI_FLOW_V2_NATIVE_REVISION"] = group_layout["_native_revision"]
                if group_layout.get("_deployment_id"):
                    env_vars["OMNI_DEPLOYMENT_ID"] = str(group_layout["_deployment_id"])
                if group_layout.get("_cluster_id"):
                    env_vars["OMNI_FLOW_CLUSTER_ID"] = str(group_layout["_cluster_id"])
                if group_layout.get("_service_version") is not None:
                    env_vars["OMNI_FLOW_SERVICE_VERSION"] = str(int(group_layout["_service_version"]))
                if group_layout.get("_cache_fingerprint"):
                    env_vars["OMNI_FLOW_CACHE_FINGERPRINT"] = str(group_layout["_cache_fingerprint"])
                for _redis_meta_var in (
                    "OMNI_FLOW_REDIS_GPAGE_BUCKETS",
                    "OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS",
                    "OMNI_FLOW_REDIS_MACRO_PAGE_COUNT",
                ):
                    if os.environ.get(_redis_meta_var):
                        env_vars[_redis_meta_var] = os.environ[_redis_meta_var]
                env_vars["OMNI_FLOW_REDIS_HOST"] = redis_host
                env_vars["OMNI_FLOW_REDIS_PORT"] = str(redis_port)
                env_vars["OMNI_FLOW_REDIS_DB"] = str(redis_db)
                if redis_password:
                    env_vars["OMNI_FLOW_REDIS_PASSWORD"] = redis_password

                # config / resource 走文件路径注入，子进程 RoleImpl.from_env() 重读解析
                # （与 Python actor 路径同源，避免序列化大 dict）。
                if group_config_path:
                    env_vars["OMNI_FLOW_CONFIG_PATH"] = group_config_path
                if resource_config_path:
                    env_vars["OMNI_FLOW_RESOURCE_PATH"] = resource_config_path

                # 合并 resource.yaml 中 ray_actor_options.env_vars（业务自定义）
                env_vars.update(role_env_vars)

                affinity_key = f"role:{role_name}:{rep_idx}:{bundle_idx}"
                auto_plan = dict(group_layout.get('_cpu_affinity_plan', {})
                                 .get(bundle_idx, {}).get(affinity_key) or {})
                auto_plan['set_omp_num_threads'] = group_layout.get('_cpu_affinity_set_omp', True)
                # KV barrier env（与 Python role 路径一致）
                if barrier_assignments:
                    asn = barrier_assignments.get(
                        (group_name, role_name, rep_idx)
                    )
                    if asn is not None and asn.barriers:
                        env_vars[ENV_KV_BARRIERS] = asn.env_value()
                    if asn is not None and asn.capacity_groups:
                        env_vars[ENV_KV_CAPACITY_GROUPS] = asn.capacity_env_value()

                process_token = finalize_role_actor_env(
                    env_vars,
                    component=f"role:{role_name}",
                    auto_affinity_plan=auto_plan,
                    deployment=(
                        (role_cfg.get('_deployment_by_replica') or {}).get(rep_idx)
                        if isinstance(role_cfg.get('_deployment_by_replica'), dict)
                        else role_cfg.get('_deployment')
                    ),
                    member=f'{role_name}/{rep_idx}/{node_idx}',
                )
                actor = ShellRoleActor(
                    role_name=role_name,
                    script_path=script_path,
                    env_vars=env_vars,
                    cwd=os.getcwd(),
                    name=actor_name,
                )
                bind_owner(actor, next(b.node_id for b in pg_info.bundles if b.bundle_index == bundle_idx), process_token)
                if role_cfg.get('_actor_inventory') is not None:
                    role_cfg['_actor_inventory'].append(actor)
                actor._omni_health_rpc = True
                rep_actors.append(actor)
                logger.info(
                    f"  ShellRole '{actor_name}' bundle={bundle_idx} "
                    f"script={script_path} rank={node_idx}/{world_size}"
                )

            actors.extend(rep_actors)
            # 构造一个 shim WorkerGroup 以兼容 block_until_all_workers_alive
            wg = _ShellRoleWorkerGroup(rep_actors)
            wg._master_addr = master_addr
            wg._master_port = master_port
            worker_groups.append(wg)
            logger.info(
                f"  Replica {rep_idx}: {len(rep_actors)} shell actor(s) "
                f"(master={master_addr}:{master_port})"
            )

        return role_name, {'worker_groups': worker_groups, 'actors': actors}

    # ── Python Ray Actor 路径（原有逻辑）─────────────────────────────────
    role_class = resolved_role_class or _resolve_role_class(role_class_str)

    for rep_idx in range(replicas):
        wc = ClassWithInitArgs(
            role_class,
            name=role_name,
            graph_path=graph_config,
            config=role_app_config,
            global_config=full_app_config,
            resource_config=raw_config,
            redis_host=redis_host, redis_port=redis_port,
            redis_db=redis_db, redis_password=redis_password,
        )
        # 为该 replica 计算 barrier env：barrier_assignments 的 key 是
        # (group_name, role_name, replica_idx)，无对应条目即 actor 不参与任何
        # barrier，env 不注入（kv_pool_barrier.wait() 会直接返回 no-op）。
        # 注意：MM 发现 env 不在此处注入——它按 actor 落点 bundle 各不相同，
        # 由 RayWorkerGroup 通过 mm_env_by_bundle 逐 actor 注入。
        replica_extra_env: Dict[str, str] = {}
        if group_layout.get("_redis_connection"):
            replica_extra_env["OMNI_FLOW_REDIS_CONNECTION"] = group_layout["_redis_connection"]
        if group_layout.get("_native_revision"):
            replica_extra_env["OMNI_FLOW_V2_NATIVE_REVISION"] = group_layout["_native_revision"]
        if group_layout.get("_deployment_id"):
            replica_extra_env["OMNI_DEPLOYMENT_ID"] = str(group_layout["_deployment_id"])
        if group_layout.get("_cluster_id"):
            replica_extra_env["OMNI_FLOW_CLUSTER_ID"] = str(group_layout["_cluster_id"])
        if group_layout.get("_service_version") is not None:
            replica_extra_env["OMNI_FLOW_SERVICE_VERSION"] = str(int(group_layout["_service_version"]))
        if group_layout.get("_cache_fingerprint"):
            replica_extra_env["OMNI_FLOW_CACHE_FINGERPRINT"] = str(group_layout["_cache_fingerprint"])
        for _redis_meta_var in (
            "OMNI_FLOW_REDIS_GPAGE_BUCKETS",
            "OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS",
            "OMNI_FLOW_REDIS_MACRO_PAGE_COUNT",
        ):
            if os.environ.get(_redis_meta_var):
                replica_extra_env[_redis_meta_var] = os.environ[_redis_meta_var]
        if barrier_assignments:
            asn = barrier_assignments.get((group_name, role_name, rep_idx))
            if asn is not None and asn.barriers:
                replica_extra_env[ENV_KV_BARRIERS] = asn.env_value()
            if asn is not None and asn.capacity_groups:
                replica_extra_env[ENV_KV_CAPACITY_GROUPS] = asn.capacity_env_value()

        wg = RayWorkerGroup(
            role_name=role_name, role_config=role_cfg_with_layout,
            pg_info=pg_info, worker_class=wc,
            replica_idx=rep_idx,
            group_name=group_name, group_replica_idx=grp_replica_idx,
            extra_env_vars=replica_extra_env,
            mm_env_by_bundle=role_mm_env_by_bundle,
        )
        worker_groups.append(wg)
        wa = wg.get_workers()
        actors.extend(wa)
        logger.info(f"  Replica {rep_idx}: {len(wa)} actor(s) "
                    f"(master={wg.get_master_addr()}:{wg.get_master_port()})")

    return role_name, {'worker_groups': worker_groups, 'actors': actors}


def _resolve_role_batch_classes(
    role_cfgs: List[Dict[str, Any]],
) -> Dict[str, type]:
    """Resolve Python role classes serially before concurrent actor startup."""

    resolved: Dict[str, type] = {}
    for role_cfg in role_cfgs:
        role_class_str = role_cfg.get('role_class')
        if not _is_script_role_class(role_class_str):
            resolved[role_cfg['name']] = _resolve_role_class(role_class_str)
    return resolved


def _collect_planned_barrier_names(
    barrier_assignments: Optional[Dict[Tuple[str, str, int], "RoleBarrierAssignment"]],
) -> List[str]:
    if not barrier_assignments:
        return []
    names: List[str] = []
    for assignment in barrier_assignments.values():
        for name, _ in getattr(assignment, "barriers", ()) or ():
            names.append(name)
        for name, _ in getattr(assignment, "capacity_groups", ()) or ():
            names.append(name)
    return list(dict.fromkeys(names))


def _abort_planned_barriers(
    barrier_names: List[str],
    *,
    reason: str,
    redis_host: str,
    redis_port: int,
    redis_db: int,
    redis_password: Optional[str],
    redis_connection: Optional[str] = None,
) -> None:
    if not barrier_names:
        return
    client = None
    try:
        from omni_flow.compute_flow.utils import kv_pool_barrier
        from omni_flow.utils.redis_management.deployment import connect_primary_client

        client = connect_primary_client(
            redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            socket_timeout=DEFAULT_REDIS_ABORT_SOCKET_TIMEOUT_S,
            socket_connect_timeout=DEFAULT_REDIS_ABORT_SOCKET_TIMEOUT_S,
        )
        kv_pool_barrier.abort(reason, barriers=barrier_names, redis_client=client)
    except Exception:
        logger.debug("Best-effort KV barrier abort failed", exc_info=True)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def _wait_worker_groups_ready(
    worker_groups: List[Any],
    *,
    timeout: int,
    on_failure: Optional[Callable[[BaseException], None]] = None,
) -> None:
    if not worker_groups:
        return
    if len(worker_groups) == 1:
        try:
            worker_groups[0].block_until_all_workers_alive(timeout=timeout)
        except BaseException as exc:
            if on_failure is not None:
                on_failure(exc)
            raise
        return
    stop_event = threading.Event()

    def _wait_one(wg: Any) -> None:
        fn = wg.block_until_all_workers_alive
        try:
            sig = inspect.signature(fn)
            accepts_stop = "stop_event" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except Exception:
            accepts_stop = False
        if accepts_stop:
            fn(timeout=timeout, stop_event=stop_event)
        else:
            fn(timeout=timeout)

    with ThreadPoolExecutor(
        max_workers=len(worker_groups),
        thread_name_prefix="wait-wg-ready",
    ) as pool:
        futures = [pool.submit(_wait_one, wg) for wg in worker_groups]
        first_exc: Optional[BaseException] = None
        for fut in as_completed(futures):
            try:
                fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
                    stop_event.set()
                    if on_failure is not None:
                        on_failure(exc)
        if first_exc is not None:
            raise first_exc


def _launch_roles(
    group: Dict[str, Any], pg_info: PlacementGroupInfo, grp_replica_idx: int,
    graph_config, raw_config: Dict,  # graph_config: str | List[str]
    redis_host: str, redis_port: int, redis_db: int, redis_password: Optional[str],
    mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
    app_config_path: Optional[str] = None,
    barrier_assignments: Optional[Dict[Tuple[str, str, int], "RoleBarrierAssignment"]] = None,
    kv_sync_expected_by_role_bundle: Optional[Dict[Tuple[int, str], int]] = None,
    worker_ready_timeout: int = DEFAULT_WORKER_READY_TIMEOUT_S,
    resource_config_path: Optional[str] = None,
    actor_inventory: Optional[List[Any]] = None,
    role_flags: Optional[Dict[str, Dict[str, Any]]] = None,
    wait_final_batch: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """按 launch_order 分批、批内并行启动同一资源组内的所有角色（MM 就绪后）。

    启动语义：
      - 相同 launch_order 的 role 在同一批并行启动；
      - 高 order 批次必须等低 order 批次的所有 actor 存活（block_until_all_workers_alive）
        后才开始启动，确保低 order role 的 __init__（含 Engine/模型加载）完全完成后
        高 order role 才开始占用 GPU 资源。
      - 没有任何 role 声明 launch_order 时（全部默认 0），退化为单批全量并行，行为
        与旧版完全一致。
    """
    group_name = group.get('name', 'unnamed')
    # config_path 优先使用外部传入（--config-path 命令行参数），
    # 未传入时使用 group 内部字段。
    group_config_path = app_config_path or group.get('config_path')
    role_cfgs = group.get('roles', [])
    roles_data: Dict[str, Dict[str, Any]] = {}

    if not role_cfgs:
        return roles_data

    group_layout = group['_layout']

    # Freeze the complete process roster once per whole-group launch. A retry
    # after complete teardown gets a new generation, never a partial roster.
    # When dynamic role conversion is enabled, scope each roster to its
    # replica execution unit so draining/replacing one replica never gates out
    # healthy sibling replicas while keeping multi-node ranks and interface IPs
    # strictly bound.
    import uuid
    node_ips = dict(pg_info.node_hosts or {node['NodeID']: node['NodeManagerAddress'] for node in _local_cluster_nodes() if node['Alive']})
    bundle_nodes = {bundle.bundle_index: bundle.node_id for bundle in pg_info.bundles}
    conv_scope_layout = group_layout.get('_conversion_scope')
    dynamic_conversion_enabled = (
        (
            isinstance(conv_scope_layout, dict)
            and bool(conv_scope_layout.get('deployment_id'))
            and bool(conv_scope_layout.get('resource_group'))
        )
        or any(
            isinstance(role.get('_conversion_scope'), dict)
            and role['_conversion_scope'].get('deployment_id')
            and role['_conversion_scope'].get('resource_group')
            for role in role_cfgs
        )
    )
    if dynamic_conversion_enabled:
        scoped_role_cfgs = []
        for role in role_cfgs:
            by_replica: Dict[int, Dict[str, Any]] = {}
            for replica, bundles in enumerate(group_layout['role_slices'][role['name']]):
                rep_members = []
                for rank, bundle in enumerate(bundles):
                    node_id = bundle_nodes.get(bundle)
                    ip = node_ips.get(node_id)
                    if not ip:
                        raise RuntimeError(
                            f"Group '{group_name}' bundle {bundle} node '{node_id}' "
                            f"is not present among alive Ray nodes"
                        )
                    rep_members.append(dict(id=f"{role['name']}/{replica}/{rank}", ip=ip))
                rep_members.sort(key=lambda row: row['id'])
                by_replica[replica] = dict(generation=uuid.uuid4().hex, members=rep_members)
            scoped_role_cfgs.append(
                dict(role, _deployment_by_replica=by_replica, _actor_inventory=actor_inventory)
            )
        role_cfgs = scoped_role_cfgs
    else:
        members = []
        for role in role_cfgs:
            for replica, bundles in enumerate(group_layout['role_slices'][role['name']]):
                for rank, bundle in enumerate(bundles):
                    node_id = bundle_nodes.get(bundle)
                    ip = node_ips.get(node_id)
                    if not ip:
                        raise RuntimeError(
                            f"Group '{group_name}' bundle {bundle} node '{node_id}' "
                            f"is not present among alive Ray nodes"
                        )
                    members.append(dict(id=f"{role['name']}/{replica}/{rank}", ip=ip))
        members.sort(key=lambda row: row['id'])
        declaration = dict(generation=uuid.uuid4().hex, members=members)
        role_cfgs = [dict(role, _deployment=declaration, _actor_inventory=actor_inventory) for role in role_cfgs]

    # Startup order is a memory-safety prerequisite; never fall back to parallel loading.
    role_launch_orders: Dict[str, int] = {}
    try:
        resolved_role_flags = (
            role_flags if role_flags is not None else extract_role_flags_multi(graph_config)
        )
        role_launch_orders = {
            rname: int(flags.get('launch_order', 0) or 0)
            for rname, flags in resolved_role_flags.items()
        }
    except Exception as _e:
        raise RuntimeError("Failed to read role memory startup order") from _e

    declared_launch_orders = dict(role_launch_orders)
    role_launch_orders = align_barrier_launch_orders(
        role_launch_orders,
        barrier_assignments or {},
        group_name=group_name,
    )
    if role_launch_orders != declared_launch_orders:
        changed = {
            role: (declared_launch_orders.get(role, 0), order)
            for role, order in role_launch_orders.items()
            if declared_launch_orders.get(role, 0) != order
        }
        logger.info(
            f"[_launch_roles] Group '{group_name}': aligned KV-barrier "
            f"participant launch orders: {changed}"
        )

    # 按 launch_order 分组，保持同 order 内角色的原始顺序
    order_to_cfgs: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for role_cfg in role_cfgs:
        order = role_launch_orders.get(role_cfg['name'], 0)
        order_to_cfgs[order].append(role_cfg)
    sorted_orders = sorted(order_to_cfgs.keys())

    if len(sorted_orders) > 1:
        logger.info(
            f"[_launch_roles] Group '{group_name}': launching roles in "
            f"{len(sorted_orders)} ordered batch(es): "
            + ", ".join(
                f"order={o} [{', '.join(c['name'] for c in order_to_cfgs[o])}]"
                for o in sorted_orders
            )
        )
    else:
        logger.info(
            f"[_launch_roles] Group '{group_name}': launching all roles in parallel "
            f"(single launch_order batch)"
        )

    planned_barrier_names = _collect_planned_barrier_names(barrier_assignments)
    def _abort_group_barriers(reason: str) -> None:
        _abort_planned_barriers(
            planned_barrier_names,
            reason=reason,
            redis_host=redis_host,
            redis_port=redis_port,
            redis_db=redis_db,
            redis_password=redis_password,
            redis_connection=group_layout.get("_redis_connection"),
        )

    for order in sorted_orders:
        batch_cfgs = order_to_cfgs[order]
        batch_names = [c['name'] for c in batch_cfgs]
        logger.info(
            f"[_launch_roles] Group '{group_name}': starting batch order={order}: "
            f"{batch_names}"
        )

        # Role modules can select process-global runtime adapters at import
        # time (notably the LLM and diffusion SGLang RequestCache shims).
        # Importing different role modules concurrently races on sys.path and
        # sys.modules.  Resolve Python classes deterministically on this
        # thread, then retain parallel actor creation/startup for the batch.
        resolved_role_classes = _resolve_role_batch_classes(batch_cfgs)

        # 批内并行启动
        with ThreadPoolExecutor(
            max_workers=len(batch_cfgs),
            thread_name_prefix=f"launch-role-{group_name}-o{order}",
        ) as pool:
            futures = {
                pool.submit(
                    _launch_one_role,
                    role_cfg,
                    group_name, group_layout, group_config_path,
                    pg_info, grp_replica_idx,
                    graph_config, raw_config,
                    redis_host, redis_port, redis_db, redis_password,
                    mm_env_by_bundle,
                    barrier_assignments,
                    kv_sync_expected_by_role_bundle,
                    resource_config_path=resource_config_path,
                    resolved_role_class=resolved_role_classes.get(role_cfg['name']),
                ): role_cfg['name']
                for role_cfg in batch_cfgs
            }
            first_error = None
            for fut in as_completed(futures):
                role_name = futures[fut]
                try:
                    rname, data = fut.result()
                    roles_data[rname] = data
                except Exception as e:
                    if first_error is None:
                        first_error = (role_name, e)
                        _abort_group_barriers(f"role '{role_name}' failed in group '{group_name}': {e}")
                        logger.exception(
                            "Role '%s' failed during startup in group '%s'; "
                            "waiting for sibling startup owners before rollback",
                            role_name, group_name,
                        )
            if first_error is not None:
                # 必须等同批 futures 全部结束并收集成功结果后再回滚，否则晚完成的
                # actor 会在清理之后才创建，从而逃出事务边界。
                if actor_inventory is None:
                    for data in roles_data.values():
                        for wg in data.get('worker_groups', []):
                            try:
                                wg.shutdown()
                            except Exception:
                                pass
                failed_role, error = first_error
                raise RuntimeError(
                    f"Failed to launch role '{failed_role}' in group '{group_name}': {error}"
                ) from error

        # 等本批所有 actor 的 __init__ 全部完成（block_until_all_workers_alive），
        # 再启动下一批，保证高 order role 不会与低 order role 并发执行 __init__
        if order != sorted_orders[-1] or wait_final_batch:
            logger.info(
                f"[_launch_roles] Group '{group_name}': waiting for batch order={order} "
                f"actors to be alive before starting next batch..."
            )
            batch_worker_groups = [
                wg
                for rname in batch_names
                for wg in roles_data[rname]['worker_groups']
            ]
            _wait_worker_groups_ready(
                batch_worker_groups,
                timeout=worker_ready_timeout,
                on_failure=lambda exc: _abort_group_barriers(
                    f"batch order={order} worker startup failed in group '{group_name}': {exc}"
                ),
            )
            logger.info(
                f"[_launch_roles] Group '{group_name}': batch order={order} ready, "
                f"proceeding to next batch"
            )

    return roles_data


# ---------------------------------------------------------------------------
# GroupRestartMonitor
# ---------------------------------------------------------------------------

class GroupRestartMonitor:
    """后台线程：监控 MM Actor 及所有 Role Actor，按故障类型执行差异化重启策略。

    策略
    ----
    - **MM 故障**：MM 持有整组共享内存，一旦挂掉组内所有 Role 状态均不可恢复，
      必须先杀掉所有 Role Actor，再重启 MM，最后重建所有 Role（整组重启）。
    - **Role 故障**（MM 正常）：终止该资源大组全部角色，确认全部退出后统一重建，保留 MM。
    """

    def __init__(
        self,
        group_name: str,
        mm_actors: List[Any],
        role_actors: List[Any],
        restart_group_fn,
        restart_roles_fn,
        termination_timeout: float = float(DEFAULT_RESTART_TERMINATION_TIMEOUT_S),
        check_interval: float = DEFAULT_HEALTH_CHECK_INTERVAL_S,
        probe_timeout: float = DEFAULT_HEALTH_PROBE_TIMEOUT_S,
        failure_threshold: int = DEFAULT_HEALTH_FAILURE_THRESHOLD,
        failure_window: float = DEFAULT_HEALTH_FAILURE_WINDOW_S,
        dead_node_defer_fn: Optional[Callable[[], bool]] = None,
    ):
        """
        Args:
            group_name:       资源组标识（用于日志）。
            mm_actors:        该组所有节点 MemoryManagerActor handle 列表（空列表表示无 MM）。
            role_actors:      该组所有 Role Actor handle 的扁平列表（共享引用）。
            restart_group_fn: 整组重启函数，接收 MM 和 Role 两个启动清单。
            restart_roles_fn: 重建整组角色，返回 role_name -> actor list。
            termination_timeout: 旧 actor 与所有节点进程退出的总等待预算。
            check_interval:   健康检查间隔（秒），默认 10s。
        """
        self._group_name       = group_name
        self._mm_actors        = list(mm_actors or [])
        self._role_actors      = role_actors          # 共享列表引用
        self._restart_group_fn = restart_group_fn
        self._restart_roles_fn = restart_roles_fn
        self._dead_node_defer_fn = dead_node_defer_fn
        self._attempt_actors = []
        self._attempt_mm_actors = []
        for name, value in (("termination_timeout", termination_timeout),
                            ("check_interval", check_interval),
                            ("probe_timeout", probe_timeout),
                            ("failure_window", failure_window)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold < 1:
            raise ValueError("failure_threshold must be a positive integer")
        self._probe_timeout = probe_timeout
        self._failure_threshold = failure_threshold
        self._failure_window = failure_window
        self._failures = {}
        self._termination_timeout = termination_timeout
        # role_name -> current actor list（用于独立跟踪各角色的 actor）
        self._role_actor_map: Dict[str, List[Any]] = {}
        self._interval         = check_interval
        self._stop             = threading.Event()
        self._lock             = threading.Lock()      # 防止并发重启
        self._thread           = threading.Thread(
            target=self._run, name=f"mm-monitor-{group_name}", daemon=True,
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def start(self):
        self._thread.start()

    def stop(self, timeout: Optional[float] = None) -> bool:
        """禁止后续重启并等待监控线程退出；返回线程是否已停止。"""
        self._stop.set()
        if (
            timeout is not None
            and self._thread.is_alive()
            and threading.current_thread() is not self._thread
        ):
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def register_role_actors(self, role_name: str, actors: List[Any]) -> None:
        """注册某个角色的 actor 列表，用于独立故障检测。"""
        with self._lock:
            self._role_actor_map[role_name] = list(actors)

    def detach_actor(self, actor: Any) -> None:
        """Remove an intentionally retired actor (e.g. dynamic role conversion) without triggering restart."""
        if actor is None:
            return
        with self._lock:
            self._failures.pop(("role", id(actor)), None)
            self._role_actors[:] = [a for a in self._role_actors if a is not actor]
            for rname, items in list(self._role_actor_map.items()):
                filtered = [a for a in items if a is not actor]
                if len(filtered) != len(items):
                    self._role_actor_map[rname] = filtered

    def attach_actor(self, role_name: str, actor: Any) -> None:
        """Register a replacement actor launched by dynamic role conversion."""
        if actor is None:
            return
        with self._lock:
            if actor not in self._role_actors:
                self._role_actors.append(actor)
            items = self._role_actor_map.setdefault(role_name, [])
            if actor not in items:
                items.append(actor)

    def detach_mm_actor(self, mm_actor: Any) -> bool:
        """Remove an intentionally recycled MM actor without triggering a group restart."""
        if mm_actor is None:
            return False
        with self._lock:
            self._failures.pop(("mm", id(mm_actor)), None)
            if mm_actor not in self._mm_actors:
                return False
            self._mm_actors = [a for a in self._mm_actors if a is not mm_actor]
            return True

    def attach_mm_actor(self, mm_actor: Any) -> None:
        """Register a replacement MM actor created during a planned recycle."""
        if mm_actor is None:
            return
        with self._lock:
            self._failures.pop(("mm", id(mm_actor)), None)
            if mm_actor not in self._mm_actors:
                self._mm_actors.append(mm_actor)

    # ------------------------------------------------------------------
    # 内部检测逻辑
    # ------------------------------------------------------------------

    def _is_mm_alive(self) -> bool:
        """策略 A：任一节点 MM 挂掉即视为整组 MM 故障，触发整组重启。"""
        with self._lock:
            mm_snapshot = list(self._mm_actors)
        if not mm_snapshot:
            return True
        for mm in mm_snapshot:
            try:
                alive = bool(mm.ping())
            except Exception:
                alive = False
            if self._failure_confirmed(("mm", id(mm)), alive):
                with self._lock:
                    if mm not in self._mm_actors:
                        self._failures.pop(("mm", id(mm)), None)
                        continue
                return False
        return True

    def _is_actor_alive(self, actor) -> bool:
        try:
            if not bool(actor.is_alive()):
                return False
            return self._check_actor_control_plane_health(actor)
        except Exception:
            return False

    def _check_actor_control_plane_health(self, actor) -> bool:
        """Probe non-blocking ZMQ ``/_role_status_`` when an actor exposes its endpoint.

        Unlike ``actor.is_alive.remote()``, ZMQ ``/_role_status_`` runs off the
        worker/request queue (``run_in_worker=False``), so a busy role responds
        immediately with ``healthy=True, busy=True`` while a crashed/stalled
        backend reports ``healthy=False``.
        """
        endpoint = getattr(actor, "_omni_status_endpoint", None)
        if not endpoint:
            return True
        try:
            ip, port = endpoint
            resp = self._query_status_endpoint(str(ip), int(port), timeout=self._probe_timeout)
        except Exception:
            return False
        if not isinstance(resp, dict):
            return False
        if resp.get("healthy") is False or resp.get("alive") is False:
            return False
        return True

    @staticmethod
    def _query_status_endpoint(
        ip: str, port: int, timeout: float = DEFAULT_STATUS_ENDPOINT_PROBE_TIMEOUT_S
    ) -> Optional[Dict[str, Any]]:
        from omni_flow.control_flow.sdk.transport_zmq import query_role_status
        return query_role_status(ip, port, timeout=timeout)

    def _failure_confirmed(self, member, alive: bool) -> bool:
        """Require consecutive failed observations of the same member over a window."""
        if alive:
            self._failures.pop(member, None)
            return False
        now = time.monotonic()
        first, count = self._failures.get(member, (now, 0))
        count += 1
        self._failures[member] = (first, count)
        if self._failure_threshold == 1:
            return True
        return count >= self._failure_threshold and now - first >= self._failure_window

    def _kill_actors(self, actors: List[Any]) -> None:
        terminate_actors(actors, timeout=self._termination_timeout)

    # ------------------------------------------------------------------
    # 重启逻辑
    # ------------------------------------------------------------------

    def _restart_group(self) -> None:
        """MM 故障：整组重启（所有节点 MM + 所有角色）。"""
        if self._stop.is_set():
            return
        logger.warning(f"[Monitor] MM '{self._group_name}' died → restarting entire group...")
        with self._lock:
            if self._stop.is_set():
                return
            try:
                # Fence the compute group before retiring any surviving MM.
                self._kill_actors([*self._role_actors, *self._attempt_actors])
                self._attempt_actors.clear()
                self._restart_group_locked()
            except RuntimeError as e:
                # 主进程已 atexit/shutdown，ThreadPoolExecutor 已关闭：
                # "cannot schedule new futures after interpreter shutdown"。
                # 此时进程即将退出，restart 已无意义，静默放弃即可。
                if "interpreter shutdown" in str(e) or "cannot schedule new futures" in str(e):
                    logger.warning(
                        f"[Monitor] Group restart for '{self._group_name}' skipped: "
                        f"interpreter shutting down"
                    )
                else:
                    logger.error(f"[Monitor] Group restart failed for '{self._group_name}': {e}",
                                 exc_info=True)
            except Exception as e:
                logger.error(f"[Monitor] Group restart failed for '{self._group_name}': {e}",
                             exc_info=True)

    def _restart_roles(self) -> None:
        """Any role failure restarts all compute actors, retaining the MM set."""
        with self._lock:
            if self._stop.is_set():
                return
            try:
                self._kill_actors([*self._role_actors, *self._attempt_actors])
                self._attempt_actors.clear()
                if self._stop.is_set():
                    return
                if self._mm_has_quarantined_state():
                    logger.warning(
                        f"[Monitor] MM for '{self._group_name}' has quarantined "
                        f"allocations after role failure -> escalating to full group restart"
                    )
                    self._restart_group_locked()
                    return
                new_map = self._restart_roles_fn(self._attempt_actors)
                new_actors = [actor for actors in new_map.values() for actor in actors]
                if self._stop.is_set():
                    self._kill_actors(new_actors)
                    return
                self._attempt_actors.clear()
                self._failures.clear()
                self._role_actor_map = {name: list(actors) for name, actors in new_map.items()}
                self._role_actors[:] = new_actors
                logger.info(f"[Monitor] All roles of '{self._group_name}' restarted")
            except RuntimeError as e:
                if "interpreter shutdown" in str(e) or "cannot schedule new futures" in str(e):
                    logger.warning(
                        f"[Monitor] All-role restart for '{self._group_name}' skipped: "
                        f"interpreter shutting down"
                    )
                elif self._is_quarantined_error(e) and self._mm_actors and self._restart_group_fn is not None:
                    logger.warning(
                        f"[Monitor] All-role restart for '{self._group_name}' hit quarantined "
                        f"MM state ({e}) -> escalating to full group restart"
                    )
                    self._kill_actors(list(self._attempt_actors))
                    self._attempt_actors.clear()
                    self._restart_group_locked()
                else:
                    logger.exception(f"[Monitor] All-role restart failed for '{self._group_name}'")
            except Exception as e:
                if self._is_quarantined_error(e) and self._mm_actors and self._restart_group_fn is not None:
                    logger.warning(
                        f"[Monitor] All-role restart for '{self._group_name}' hit quarantined "
                        f"MM state ({e}) -> escalating to full group restart"
                    )
                    self._kill_actors(list(self._attempt_actors))
                    self._attempt_actors.clear()
                    self._restart_group_locked()
                else:
                    logger.exception(f"[Monitor] All-role restart failed for '{self._group_name}'")

    @staticmethod
    def _is_quarantined_error(exc: BaseException) -> bool:
        seen = set()
        cur: Optional[BaseException] = exc
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            name = type(cur).__name__
            msg = str(cur)
            if "Quarantined" in name or "slot arena Quarantined" in msg or "allocation quarantined" in msg:
                return True
            cur = cur.__cause__ or cur.__context__
        return False

    def _mm_has_quarantined_state(self) -> bool:
        """Check if any retained MM holds quarantined physical slots/transfers."""
        if not self._mm_actors or self._restart_group_fn is None:
            return False
        import json as _json
        from omni_flow.deploy.launch.node_agent import run_mm_socket_probe

        for mm in self._mm_actors:
            if isinstance(mm, RemoteMemoryManagerHandle):
                continue
            cfg = mm.get_client_config() if hasattr(mm, "get_client_config") else None
            sock = cfg.get("socket") if isinstance(cfg, dict) else None
            if not sock:
                continue
            ok, outcome = run_mm_socket_probe(
                sock,
                lambda client: _json.loads(client.call_json('{"method":"health"}')),
                timeout_s=self._probe_timeout,
                thread_name=f"omni-mm-quarantine-probe-{self._group_name}",
            )
            if not ok:
                if isinstance(outcome, TimeoutError):
                    logger.warning(
                        "[Monitor] MM quarantine probe timed out for '%s' after %.1fs",
                        self._group_name,
                        self._probe_timeout,
                    )
                continue
            if (
                int(outcome.get("global_private_quarantined_pages") or 0) > 0
                or int(outcome.get("transfer_quarantined_bytes") or 0) > 0
                or int((outcome.get("allocation_scheduler") or {}).get("quarantined_bytes") or 0) > 0
            ):
                return True
        return False

    def _restart_group_locked(self) -> None:
        """Full group restart (MM + roles) while caller already holds self._lock."""
        self._kill_actors([*self._mm_actors, *self._attempt_mm_actors])
        self._attempt_mm_actors.clear()
        if self._stop.is_set():
            return
        try:
            new_mm_actors, new_actors, new_role_actor_map = self._restart_group_fn(
                self._attempt_mm_actors, self._attempt_actors)
        except BaseException:
            if self._attempt_actors:
                self._kill_actors(list(self._attempt_actors))
                self._attempt_actors.clear()
            if self._attempt_mm_actors:
                self._kill_actors(list(self._attempt_mm_actors))
                self._attempt_mm_actors.clear()
            raise
        if self._stop.is_set():
            self._kill_actors(new_actors)
            self._kill_actors(new_mm_actors)
            return
        self._attempt_actors.clear()
        self._attempt_mm_actors.clear()
        self._failures.clear()
        self._mm_actors = list(new_mm_actors)
        self._role_actors[:] = new_actors
        self._role_actor_map = {
            role_name: list(actors)
            for role_name, actors in new_role_actor_map.items()
        }
        logger.info(f"[Monitor] Group '{self._group_name}' restarted successfully")

    # ------------------------------------------------------------------
    # 监控主循环
    # ------------------------------------------------------------------

    def _run(self) -> None:
        logger.info(f"[Monitor] Started for group '{self._group_name}'")
        while not self._stop.wait(self._interval):
            if self._dead_node_defer_fn is not None:
                try:
                    if self._dead_node_defer_fn():
                        logger.debug(
                            "[Monitor] Group '%s' has offline host(s); deferring fault reclamation to ClusterReconciler",
                            self._group_name,
                        )
                        continue
                except Exception:
                    pass
            # 1. 优先检测 MM：MM 挂掉必须整组重启，无需再检测 Role
            if not self._is_mm_alive():
                if not self._stop.is_set():
                    self._restart_group()
                continue

            # A suspected MM loss must settle before a role-only restart can
            # reuse that MM. Healthy observation clears this suspicion.
            if any(kind == "mm" for kind, _ in self._failures):
                continue

            # 2. 任一角色故障：整组角色只执行一次同步重启。
            with self._lock:
                role_map_snapshot = {k: list(v) for k, v in self._role_actor_map.items()}

            for role_name, actors in role_map_snapshot.items():
                if self._stop.is_set():
                    return
                if not actors:
                    continue
                dead = [a for a in actors if self._failure_confirmed(
                    ("role", id(a)), self._is_actor_alive(a))]
                if dead and not self._stop.is_set():
                    logger.warning(
                        f"[Monitor] {len(dead)}/{len(actors)} actor(s) of role '{role_name}' "
                        f"in group '{self._group_name}' are dead"
                    )
                    self._restart_roles()
                    break


# ---------------------------------------------------------------------------
# Main launch function
# ---------------------------------------------------------------------------

def _reconcile_authoritative_macro_page_tokens(
    raw_config: Dict[str, Any],
    redis_yaml: Dict[str, Any],
) -> Optional[int]:
    resources_cfg = raw_config.get("resources")
    sched_yaml = resources_cfg.get("scheduling") if isinstance(resources_cfg, dict) else None
    sched_cache_affinity = sched_yaml.get("cache_affinity") if isinstance(sched_yaml, dict) else None
    sched_macro_tokens = (
        int(sched_cache_affinity["macro_page_tokens"])
        if isinstance(sched_cache_affinity, dict) and sched_cache_affinity.get("macro_page_tokens") is not None
        else None
    )
    redis_macro_tokens = (
        int(redis_yaml["macro_page_tokens"])
        if isinstance(redis_yaml, dict) and redis_yaml.get("macro_page_tokens") is not None
        else None
    )
    if (
        redis_macro_tokens is not None
        and sched_macro_tokens is not None
        and redis_macro_tokens != sched_macro_tokens
    ):
        raise ValueError(
            f"Conflicting macro_page_tokens between resources.redis ({redis_macro_tokens}) "
            f"and resources.scheduling.cache_affinity ({sched_macro_tokens}); configure one authoritative value"
        )
    authoritative = redis_macro_tokens if redis_macro_tokens is not None else sched_macro_tokens
    if authoritative is not None and isinstance(sched_yaml, dict):
        if not isinstance(sched_cache_affinity, dict):
            sched_cache_affinity = {}
            sched_yaml["cache_affinity"] = sched_cache_affinity
        sched_cache_affinity["macro_page_tokens"] = authoritative
    return authoritative


def _infer_conversion_target_groups_by_node(
    plan_dict: Dict[str, Any],
    role_group_names_by_name: Dict[str, List[str]],
) -> Dict[str, str]:
    """Infer each node's target resource group from the roles added on that node.

    When companion roles (e.g. ``entry``, ``vision_encoder``) are declared in
    multiple resource groups, intersect group memberships across the roles
    added on each node (falling back to accelerator-bearing roles) so every
    co-located role receives the same target resource group identity.
    """
    roles_by_node: Dict[str, List[Tuple[str, bool]]] = {}
    for item in (plan_dict.get("add") or []):
        if not isinstance(item, dict):
            continue
        role_name = str(item.get("role") or "")
        quantities = (item.get("resources") or {}).get("quantities") or {}
        node_name: Optional[str] = None
        has_accel = False
        for raw_key in quantities:
            parts = json.loads(raw_key)
            if node_name is None and parts:
                node_name = str(parts[0])
            if len(parts) == 4 and parts[1] == "accelerator":
                has_accel = True
        if node_name and role_name:
            roles_by_node.setdefault(node_name, []).append((role_name, has_accel))

    result: Dict[str, str] = {}
    for nid, role_entries in roles_by_node.items():
        all_candidates: Optional[List[str]] = None
        for rname, _ in role_entries:
            groups = role_group_names_by_name.get(rname) or []
            if not groups:
                continue
            if all_candidates is None:
                all_candidates = list(groups)
            else:
                all_candidates = [g for g in all_candidates if g in groups]
        if all_candidates and len(all_candidates) == 1:
            result[nid] = all_candidates[0]
            continue
        accel_candidates: Optional[List[str]] = None
        for rname, has_accel in role_entries:
            if not has_accel:
                continue
            groups = role_group_names_by_name.get(rname) or []
            if not groups:
                continue
            if accel_candidates is None:
                accel_candidates = list(groups)
            else:
                accel_candidates = [g for g in accel_candidates if g in groups]
        if accel_candidates:
            result[nid] = accel_candidates[0]
        elif all_candidates:
            result[nid] = all_candidates[0]
    return result


def _launch_impl(
    graph_config,  # str | List[str]：单图传字符串，多图传 list[path]
    resource_config: str,
    redis_host: str = DEFAULT_REDIS_HOST,
    redis_port: int = DEFAULT_REDIS_PORT,
    redis_db: int = DEFAULT_REDIS_DB,
    redis_password: Optional[str] = None,
    resource_group_name: Optional[str] = None,
    ray_address: Optional[str] = None,
    app_config_path: Optional[str] = None,
    redis_mode: Optional[str] = None,
    redis_master_ip: Optional[str] = None,
    redis_service: Optional[str] = None,
    redis_sentinels=(),
    redis_sentinel_port: Optional[int] = None,
    redis_state_dir: Optional[str] = None,
    redis_bootstrap: bool = False,
    redis_max_memory: Optional[str] = None,
    enable_resource_conversion: bool = False,
    deployment_id: Optional[str] = None,
    model_version: Optional[str] = None,
    service_version: Optional[int] = None,
    leader_id: Optional[str] = None,
    conversion_launch_spec_fn: Optional[Any] = None,
    _resource_tracker: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    启动 Omni-flow。

    Args:
        graph_config:        graph 配置文件路径
        resource_config:     资源配置文件路径
        redis_*:             Redis 连接参数
        resource_group_name: 若指定则只启动该资源组
        ray_address:         Ray 集群 head 地址（如 '192.168.1.1:6380'）；
                             不指定时先尝试 address='auto'，失败则单机启动

    Returns:
        {'roles': {role_name: {'worker_groups': [...], 'actors': [...]}},
         'monitors': [GroupRestartMonitor, ...]}
    """
    native()
    logger.info("Starting Omni-flow...")

    # 先解析 config，拿到 resources.ray（含 num_cpus / 超时等，全默认值）后再初始化 Ray。
    raw_config = parse_resource_config(resource_config)
    ray_cfg = raw_config.get('resources', {}).get('ray', {})
    redis_yaml = raw_config.get('resources', {}).get('redis') or {}
    if redis_mode is None and redis_yaml.get("mode") is not None:
        redis_mode = redis_yaml["mode"]
    if redis_service is None and redis_yaml.get("service") is not None:
        redis_service = redis_yaml["service"]
    if redis_host == "127.0.0.1" and redis_yaml.get("host"):
        redis_host = redis_yaml["host"]
    if redis_port == 6379 and redis_yaml.get("port") is not None:
        redis_port = int(redis_yaml["port"])
    if redis_db == 0 and redis_yaml.get("db") is not None:
        redis_db = int(redis_yaml["db"])
    if redis_password is None and redis_yaml.get("password") is not None:
        redis_password = redis_yaml["password"]
    if not redis_sentinels and redis_yaml.get("sentinels"):
        redis_sentinels = list(redis_yaml["sentinels"])
    if redis_sentinel_port is None and redis_yaml.get("sentinel_port") is not None:
        redis_sentinel_port = int(redis_yaml["sentinel_port"])
    if redis_state_dir is None and redis_yaml.get("state_dir") is not None:
        redis_state_dir = redis_yaml["state_dir"]
    if not redis_bootstrap and redis_yaml.get("bootstrap") is not None:
        redis_bootstrap = bool(redis_yaml["bootstrap"])
    if redis_max_memory is None and redis_yaml.get("max_memory") is not None:
        redis_max_memory = redis_yaml["max_memory"]
    redis_appendonly = redis_yaml.get("appendonly")
    redis_gpage_buckets = redis_yaml.get("gpage_buckets")
    authoritative_macro_tokens = _reconcile_authoritative_macro_page_tokens(raw_config, redis_yaml)
    if authoritative_macro_tokens is not None:
        os.environ["OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS"] = str(authoritative_macro_tokens)
    if redis_yaml.get("macro_page_count") is not None:
        os.environ["OMNI_FLOW_REDIS_MACRO_PAGE_COUNT"] = str(int(redis_yaml["macro_page_count"]))

    # 各类等待超时统一从 resources.ray 读取（RayConfig 已填默认值），不再走环境变量。
    _mm_actor_start_timeout = ray_cfg.get('mm_actor_start_timeout_seconds', 180)
    _mm_info_timeout = ray_cfg.get('mm_info_timeout_seconds', 130)
    _worker_ready_timeout = ray_cfg.get('worker_ready_timeout_seconds', 300)

    # 统一 Ray 初始化入口（与 cli.py 前台路径共用，含 ray_env_guard + num_cpus）。
    # CLI --ray-address（ray_address 参数）优先级高于 config.ray.address。
    initialize_ray(ray_cfg, address_override=ray_address)

    _print_cluster_info()

    all_groups = raw_config.get('resources', {}).get('resource_groups', [])

    if resource_group_name:
        all_groups = [g for g in all_groups if g.get('name') == resource_group_name]
        if not all_groups:
            raise ValueError(f"Resource group '{resource_group_name}' not found")

    all_groups = sort_groups_by_label_selector(all_groups)

    # graph flag 只需解析一次；barrier 必须在 group 实例循环内分别规划，epoch
    # 带 grp_idx，避免 min_group_count>1 时不同 PG 实例共享 Redis barrier key。
    role_flags: Dict[str, Dict[str, Any]] = {}
    flag_map: Dict[str, bool] = {}
    try:
        role_flags = extract_role_flags_multi(graph_config)
        flag_map = {n: bool(f.get('needs_kv_pool_barrier')) for n, f in role_flags.items()}
    except Exception as _e:
        raise RuntimeError("Failed to read KV-pool barrier flags") from _e

    barrier_epoch_base = f"{time.time_ns()}-{os.getpid()}"

    def _plan_instance_barriers(
        group_config: Dict[str, Any], group_instance_idx: int, epoch_prefix: str,
    ) -> Dict[Tuple[str, str, int], RoleBarrierAssignment]:
        epoch = f"{epoch_prefix}-grp{group_instance_idx}"
        try:
            assignments = plan_kv_barriers(
                groups=[group_config],
                role_needs_kv_pool_barrier=flag_map,
                epoch=epoch,
            )
            kv_roles = {}
            config_path = app_config_path or group_config.get('config_path')
            for role in group_config.get('roles', []):
                role_name = role['name']
                role_env = (role.get('ray_actor_options') or {}).get('env_vars') or {}
                role_config, _ = _load_app_config(config_path, role_name, extra_env=role_env)
                kv_roles[role_name] = has_sglang_kv_config(
                    role_config or {}, str(role.get('role_class') or '')
                )
            capacity = plan_kv_capacity_groups([group_config], kv_roles, epoch)
            for identity, capacity_assignment in capacity.items():
                if not flag_map.get(identity[1]):
                    raise ValueError(
                        f"co-located KV role {identity[1]} must set needs_kv_pool_barrier=True"
                    )
                assignments[identity].capacity_groups.extend(
                    capacity_assignment.capacity_groups
                )
            logger.info(
                f"KV-pool barriers for {group_config.get('name')}_{group_instance_idx} "
                f"(epoch={epoch}): {len(assignments)} participant(s)"
            )
            return assignments
        except Exception as _e:
            raise RuntimeError(
                f"Failed to plan KV-pool barriers for "
                f"{group_config.get('name')}_{group_instance_idx}"
            ) from _e

    all_roles: Dict[str, Dict[str, Any]] = {}
    monitors: List[GroupRestartMonitor] = []
    placement_groups: List[Any] = []
    gang_allocations: List[str] = []
    all_mm_actors: List[Any] = []
    starting_roles: List[Any] = []
    if _resource_tracker is not None:
        _resource_tracker.update({
            'roles': all_roles,
            'starting_roles': starting_roles,
            'monitors': monitors,
            'mm_actors': all_mm_actors,
            'placement_groups': placement_groups,
            'gang_allocations': gang_allocations,
        })

    cluster_scheduler = None
    cluster_leader_id = None
    cluster_leader_epoch = None
    alloc_cfg = raw_config.get('resources', {}).get('cluster_allocation') or {}
    ratio_auto_enabled = str(alloc_cfg.get('mode') or 'ratio_auto') == 'ratio_auto'
    if (
        any(int(g['_layout']['num_nodes']) > 1 for g in all_groups)
        or any(bool(g.get('label_selector')) for g in all_groups)
        or ratio_auto_enabled
        or any(float(g.get('target_ratio', 0.0)) > 0.0 for g in all_groups)
        or os.environ.get("OMNI_FLOW_USE_CLUSTER_SCHEDULER") == "1"
        or enable_resource_conversion
    ):
        try:
            cluster_scheduler, cluster_leader_id, cluster_leader_epoch = _connect_cluster_scheduler(
                redis_host=redis_host,
                redis_port=redis_port,
                redis_db=redis_db,
                redis_password=redis_password,
                deployment_id=deployment_id,
                redis_master_ip=redis_master_ip,
                redis_service=redis_service,
                redis_sentinels=redis_sentinels,
                redis_sentinel_port=redis_sentinel_port,
            )
            if _resource_tracker is not None:
                _resource_tracker['cluster_scheduler'] = cluster_scheduler
                _resource_tracker['cluster_leader_id'] = cluster_leader_id
                _resource_tracker['cluster_leader_epoch'] = cluster_leader_epoch
        except Exception as exc:
            logger.warning("ClusterScheduler unavailable for multi-node allocation (%s); falling back to local host", exc)

    from .versioning import (
        register_or_join_service_version,
        resolve_versioning_plan,
        scheduling_config_redis_key,
    )
    versioning_plan = resolve_versioning_plan(
        raw_config,
        active_groups=None if (service_version is not None and resource_group_name) else all_groups,
        deployment_id=deployment_id,
        model_version_override=model_version,
        service_version_override=service_version,
    )
    version_registry = None
    version_registry_url: Optional[str] = None
    active_service_version: Optional[int] = None
    version_record: Optional[Dict[str, Any]] = None
    owns_service_version: bool = False

    def _register_service_version(conn_url: str) -> None:
        nonlocal version_registry, version_registry_url, active_service_version, version_record, owns_service_version
        if not versioning_plan.enabled or version_registry is not None:
            return
        try:
            from omni_flow.control_flow import native as cf_native
            vreg = cf_native().VersionRegistry(conn_url, versioning_plan.cluster_id)
            record, created = register_or_join_service_version(vreg, versioning_plan)
            version_registry = vreg
            version_registry_url = str(conn_url)
            version_record = record
            active_service_version = int(record["version"])
            owns_service_version = created
            if _resource_tracker is not None:
                _resource_tracker["version_registry"] = version_registry
                _resource_tracker["service_version"] = active_service_version
                _resource_tracker["owns_service_version"] = owns_service_version
                _resource_tracker["cache_fingerprint"] = versioning_plan.cache_fingerprint
                _resource_tracker["auto_purge_retired"] = versioning_plan.auto_purge_retired
            if created:
                logger.info(
                    "Registered service_version=%s cluster_id=%s cache_fingerprint=%s min_role_instances=%s",
                    active_service_version,
                    versioning_plan.cluster_id,
                    versioning_plan.cache_fingerprint,
                    versioning_plan.min_role_instances,
                )
            else:
                logger.info(
                    "Joined existing service_version=%s cluster_id=%s cache_fingerprint=%s state=%s",
                    active_service_version,
                    versioning_plan.cluster_id,
                    versioning_plan.cache_fingerprint,
                    record.get("state"),
                )
        except Exception as exc:
            logger.warning("VersionRegistry registration skipped (%s)", exc)

    if cluster_scheduler is not None and versioning_plan.enabled:
        try:
            pre_conn = _resolve_cluster_redis_url(
                redis_host=redis_host,
                redis_port=int(redis_port),
                redis_db=int(redis_db),
                redis_password=redis_password,
                redis_master_ip=redis_master_ip,
                redis_service=redis_service,
                redis_sentinels=redis_sentinels,
                redis_sentinel_port=redis_sentinel_port,
            )
            _register_service_version(pre_conn)
        except Exception as exc:
            logger.warning("Pre-allocation VersionRegistry connect skipped (%s)", exc)

    from .cluster_reconciler import ClusterReconciler, build_allocation_policy_from_config
    allocation_policy = build_allocation_policy_from_config(
        raw_config,
        all_groups,
        ray_strategy_fn=_ray_strategy,
        service_version=active_service_version,
    )
    if cluster_scheduler is not None:
        try:
            cluster_scheduler.set_allocation_policy(allocation_policy)
        except Exception as exc:
            logger.warning("Failed persisting ClusterAllocationPolicy to Redis: %s", exc)

    # Create all placement groups first. CPU masks depend on the final physical
    # node placement of every group instance, including colocated instances.
    instances = []
    group_configs_by_name = {str(g['name']): g for g in all_groups}
    used_ratio_planner = False
    if ratio_auto_enabled and resource_group_name is None and cluster_scheduler is not None:
        try:
            live_nodes = cluster_scheduler.live_nodes() or []
            if live_nodes:
                existing_allocs = cluster_scheduler.list_allocations() or {}
                cluster_leader_id, cluster_leader_epoch = resolve_scheduler_leader(
                    cluster_scheduler,
                    str(cluster_leader_id or socket.gethostname()),
                    int(cluster_leader_epoch or 1),
                )
                plan_res = cluster_scheduler.plan_cluster_allocations(
                    allocation_policy,
                    live_nodes,
                    existing_allocs,
                    int(cluster_leader_epoch or 1),
                )
                local_node_id = _local_cluster_nodes()[0]["NodeID"]
                idx_counter: Dict[str, int] = {}
                for alloc in plan_res.get("planned") or []:
                    gname = str(alloc["group_name"])
                    gcfg = group_configs_by_name[gname]
                    cluster_scheduler.commit_gang_allocation(str(cluster_leader_id), alloc)
                    grp_idx = idx_counter.get(gname, 0)
                    idx_counter[gname] = grp_idx + 1
                    group = dict(gcfg)
                    group['_layout'] = dict(gcfg['_layout'])
                    group['_cpu_affinity_plan'] = {}
                    pg_info = _pg_info_from_gang_plan(
                        group,
                        alloc,
                        local_node_id=local_node_id,
                        scheduler=cluster_scheduler,
                        leader_id=str(cluster_leader_id),
                        leader_epoch=int(cluster_leader_epoch or 1),
                    )
                    placement_groups.append(pg_info.pg)
                    gang_allocations.append(str(pg_info.allocation_id))
                    instances.append((group, pg_info, grp_idx))
                if plan_res.get("unmet_floors"):
                    logger.warning(
                        "Cluster ratio_auto initial plan has unmet min_group_count floors: %s",
                        plan_res["unmet_floors"],
                    )
                used_ratio_planner = True
        except Exception as exc:
            logger.warning("Cluster ratio_auto initial planning failed (%s); falling back to min_group_count", exc)

    if not used_ratio_planner:
        reserved_local_devices: set[int] = set()
        for group_config in all_groups:
            for grp_idx in range(int(group_config.get('min_group_count', 1))):
                group = dict(group_config)
                group['_layout'] = dict(group_config['_layout'])
                group['_cpu_affinity_plan'] = {}
                pg_info = create_placement_group(
                    group,
                    grp_idx,
                    scheduler=cluster_scheduler,
                    leader_id=cluster_leader_id,
                    leader_epoch=cluster_leader_epoch,
                    excluded_local_devices=reserved_local_devices,
                    service_version=active_service_version,
                )
                placement_groups.append(pg_info.pg)
                if pg_info.allocation_id and pg_info.scheduler is not None:
                    gang_allocations.append(str(pg_info.allocation_id))
                instances.append((group, pg_info, grp_idx))
    _plan_all_cpu_affinities(instances)

    from omni_flow.utils.redis_management.deployment import prepare as prepare_redis
    redis_connection = prepare_redis(
        instances, mode=redis_mode, host=redis_host, port=redis_port, db=redis_db,
        password=redis_password, master_ip=redis_master_ip, service=redis_service,
        sentinels=redis_sentinels, sentinel_port=redis_sentinel_port,
        state_dir=redis_state_dir, bootstrap=redis_bootstrap,
        max_memory=redis_max_memory, appendonly=redis_appendonly,
        gpage_buckets=redis_gpage_buckets)

    if version_registry is None and versioning_plan.enabled:
        _register_service_version(redis_connection)
    elif (
        version_registry is not None
        and redis_connection
        and str(redis_connection) != str(version_registry_url or "")
    ):
        # Upgrade pre-allocation client to authoritative Sentinel-aware connection URL.
        try:
            from omni_flow.control_flow import native as cf_native
            version_registry = cf_native().VersionRegistry(
                str(redis_connection), versioning_plan.cluster_id
            )
            version_registry_url = str(redis_connection)
            if _resource_tracker is not None:
                _resource_tracker["version_registry"] = version_registry
        except Exception as exc:
            logger.debug("Failed upgrading VersionRegistry connection URL: %s", exc)
    if active_service_version is not None and allocation_policy.get("service_version") is None:
        allocation_policy["service_version"] = active_service_version
        if cluster_scheduler is not None:
            try:
                cluster_scheduler.set_allocation_policy(allocation_policy)
            except Exception as exc:
                logger.debug("Failed updating allocation_policy service_version: %s", exc)

    # Share one peer credential and native KV/state revision across all nodes
    # joining the same Redis cluster, without leaking them into CLI arguments.
    import secrets
    native_token = os.environ.get("OMNI_FLOW_V2_PEER_TOKEN") or ""
    native_revision = os.environ.get("OMNI_FLOW_V2_NATIVE_REVISION") or ""
    if not native_revision and versioning_plan.enabled and versioning_plan.cache_fingerprint:
        native_revision = versioning_plan.cache_fingerprint
    if not native_token or not native_revision:
        try:
            from omni_flow.utils.redis_management.tooling import admin_client
            rclient = admin_client(connection=redis_connection, decode_responses=True)
            try:
                if not native_token:
                    candidate_token = secrets.token_hex(32)
                    rclient.setnx("omni_flow:launch:native_peer_token", candidate_token)
                    native_token = rclient.get("omni_flow:launch:native_peer_token") or candidate_token
                if not native_revision:
                    candidate_rev = secrets.token_hex(16)
                    rclient.setnx("omni_flow:launch:native_revision", candidate_rev)
                    native_revision = rclient.get("omni_flow:launch:native_revision") or candidate_rev
            finally:
                rclient.close()
        except Exception as exc:
            logger.warning("Failed to coordinate native credentials via Redis (%s); using local values", exc)
            native_token = native_token or secrets.token_hex(32)
            native_revision = native_revision or secrets.token_hex(16)

    cluster_nodes_for_mm: List[Dict[str, str]] = []
    seen_peer_ips = set()
    if cluster_scheduler is not None:
        try:
            for node_desc in cluster_scheduler.live_nodes():
                candidates = [str(node_desc.get("host_ip") or "").strip("[] ")]
                node_labels = node_desc.get("labels") or {}
                raw_peer_ips = str(node_labels.get("omni_flow.peer_ips") or "")
                if raw_peer_ips:
                    candidates.extend(p.strip("[] ") for p in raw_peer_ips.split(",") if p.strip())
                for peer_ip in candidates:
                    if peer_ip and peer_ip not in seen_peer_ips:
                        seen_peer_ips.add(peer_ip)
                        cluster_nodes_for_mm.append({"host_ip": peer_ip})
        except Exception:
            pass
    for _, pg_info, _ in instances:
        for host_ip in (pg_info.node_hosts or {}).values():
            clean_ip = str(host_ip or "").strip("[] ")
            if clean_ip and clean_ip not in seen_peer_ips:
                seen_peer_ips.add(clean_ip)
                cluster_nodes_for_mm.append({"host_ip": clean_ip})

    resolved_deployment_id = str(deployment_id or os.environ.get("OMNI_DEPLOYMENT_ID") or "default")
    resolved_conversion_group = str(resource_group_name or "default")
    # Clear stale deployment-scoped scheduling overrides from prior runs so the
    # fresh resource.yaml scheduling block is authoritative on startup.
    try:
        from omni_flow.utils.redis_management.tooling import admin_client
        _sched_key = scheduling_config_redis_key(
            resolved_deployment_id,
            active_service_version,
        )
        _rc_sched = admin_client(connection=redis_connection, decode_responses=True)
        try:
            _rc_sched.delete(_sched_key)
        finally:
            _rc_sched.close()
    except Exception:
        pass
    conversion_scope = (
        {"deployment_id": resolved_deployment_id, "resource_group": resolved_conversion_group}
        if enable_resource_conversion
        else None
    )

    def _configure_group_runtime(group: Dict[str, Any], pg_info: Optional[PlacementGroupInfo] = None) -> None:
        if pg_info is not None:
            for host_ip in (pg_info.node_hosts or {}).values():
                clean_ip = str(host_ip or "").strip("[] ")
                if clean_ip and clean_ip not in seen_peer_ips:
                    seen_peer_ips.add(clean_ip)
                    cluster_nodes_for_mm.append({"host_ip": clean_ip})
        group["_layout"]["_redis_connection"] = redis_connection
        group["_layout"]["_native_revision"] = native_revision
        group["_layout"]["_deployment_id"] = resolved_deployment_id
        group["_layout"]["_cluster_id"] = versioning_plan.cluster_id
        if active_service_version is not None:
            group["_layout"]["_service_version"] = active_service_version
        if versioning_plan.enabled and versioning_plan.explicit_model_version:
            group["_layout"]["_cache_fingerprint"] = versioning_plan.cache_fingerprint
        if conversion_scope is not None:
            group["_layout"]["_conversion_scope"] = dict(conversion_scope)
        if group.get("memory_manager") is not None:
            group["memory_manager"] = dict(
                group["memory_manager"],
                _redis_connection=redis_connection,
                _cluster_nodes=list(cluster_nodes_for_mm),
                **({"_service_version": active_service_version} if active_service_version is not None else {}),
                **(
                    {"_cache_fingerprint": versioning_plan.cache_fingerprint}
                    if (versioning_plan.enabled and versioning_plan.explicit_model_version)
                    else {}
                ),
            )
            configure_memory_manager(group["memory_manager"], native_token, native_revision)

    for group, pg_info, _ in instances:
        _configure_group_runtime(group, pg_info)

    mm_info_by_node_id: Dict[str, Dict[str, Any]] = {}
    role_templates_by_name: Dict[str, Dict[str, Any]] = {}
    role_templates_by_group_and_name: Dict[Tuple[str, str], Dict[str, Any]] = {}
    role_group_names_by_name: Dict[str, List[str]] = {}
    extra_placement_templates: Dict[str, Dict[str, Any]] = {}
    # Pre-register role launch templates & placement shapes from ALL declared
    # resource_groups (including 0-replica / min_group_count=0 groups) so dynamic
    # role conversion can scale any declared role from 0 -> N.
    for _declared_group in raw_config.get('resources', {}).get('resource_groups', []):
        _g_cfg_path = app_config_path or _declared_group.get('config_path')
        _g_name = str(_declared_group.get('name') or 'unnamed')
        _g_kind_raw = _declared_group.get('accelerator_kind', AcceleratorKind.GPU)
        _g_kind = _g_kind_raw if isinstance(_g_kind_raw, AcceleratorKind) else AcceleratorKind(str(_g_kind_raw))
        for _rcfg in _declared_group.get('roles', []):
            _rname = str(_rcfg['name'])
            _tpl_entry = {
                "role_cfg": dict(_rcfg),
                "group_config_path": _g_cfg_path,
                "group_name": _g_name,
                "accelerator_kind": _g_kind,
            }
            role_templates_by_group_and_name[(_g_name, _rname)] = _tpl_entry
            _glist = role_group_names_by_name.setdefault(_rname, [])
            if _g_name not in _glist:
                _glist.append(_g_name)
            if _rname not in role_templates_by_name:
                role_templates_by_name[_rname] = _tpl_entry
            _rspec = _rcfg.get('resource') or {}
            _nodes_req = int(_rspec.get('nodes', 1) or 1)
            _acc_req = float(_rspec.get('accelerator', 0) or 0)
            _cpu_req = float(_rspec.get('cpu', 0) or 0)
            if _nodes_req == 1 and _acc_req.is_integer() and _rname not in extra_placement_templates:
                _acc_cnt = int(_acc_req)
                _cpu_micro = int(round(_cpu_req * 1_000_000)) if _cpu_req > 0 else (0 if _acc_cnt > 0 else 1_000_000)
                extra_placement_templates[_rname] = {
                    "placement": "single_node",
                    "cpu_microcores": _cpu_micro,
                    "accelerator_kind": _g_kind.value if _acc_cnt > 0 else None,
                    "accelerator_count": _acc_cnt,
                }
    node_host_ips: Dict[str, str] = {}
    monitors_by_alloc: Dict[str, GroupRestartMonitor] = {}
    actors_by_alloc: Dict[str, Dict[str, Any]] = {}
    conversion_state: Dict[str, Any] = {
        "journal": None,
        "handles": None,
        "executor": None,
        "pending_sync": False,
    }
    state_lock = threading.Lock()
    conversion_sync_lock = threading.Lock()
    reconciler_active = threading.Event()

    def _sync_conversion_inventory() -> None:
        """Synchronize ResourceConversionExecutor handles & Redis inventory after
        GroupRestartMonitor or ClusterReconciler mutates live actors."""
        with conversion_sync_lock:
            journal_obj = conversion_state.get("journal")
            handles_map = conversion_state.get("handles")
            executor_obj = conversion_state.get("executor")
            if journal_obj is None or handles_map is None:
                return
            if executor_obj is not None and getattr(executor_obj, "is_executing", False):
                conversion_state["pending_sync"] = True
                return
            conversion_state["pending_sync"] = False
        from omni_flow.control_flow.sdk.transport_zmq import query_role_status
        with state_lock:
            role_snapshot = [
                (rn, list(d.get("actors", [])))
                for rn, d in all_roles.items()
            ]
        new_handles: Dict[str, Any] = {}
        live_members: List[Dict[str, Any]] = []
        from .resource_conversion import ManagedReplicaHandle
        for rn, r_actors in role_snapshot:
            for idx, actor in enumerate(r_actors):
                status_endpoint = None
                inst_id = f"{rn}-{idx}"
                boot_id = ""
                descriptor = None
                getter = getattr(actor, "get_status_endpoint", None)
                if callable(getter):
                    try:
                        ep = getter()
                        if isinstance(ep, (tuple, list)) and len(ep) == 2 and ep[0] and ep[1]:
                            status_endpoint = (str(ep[0]), int(ep[1]))
                            st = query_role_status(status_endpoint[0], status_endpoint[1], timeout=2.0)
                            if isinstance(st, dict):
                                if st.get("instance_id"):
                                    inst_id = str(st["instance_id"])
                                if st.get("boot_id"):
                                    boot_id = str(st["boot_id"])
                                if isinstance(st.get("resource_descriptor"), dict):
                                    descriptor = st["resource_descriptor"]
                    except Exception:
                        continue
                if descriptor is None:
                    continue
                live_members.append(descriptor)
                owner_info = getattr(actor, "_omni_deploy_owner", None)
                if getattr(actor, "_scheduler", None) is not None and owner_info and len(owner_info) == 2:
                    proc_ref: Any = {
                        "node_id": str(owner_info[0]),
                        "process_id": str(getattr(actor, "name", inst_id)),
                        "owner_token": str(owner_info[1]),
                    }
                else:
                    proc_ref = actor
                new_handles[inst_id] = ManagedReplicaHandle(
                    instance_id=inst_id,
                    boot_id=boot_id,
                    role=rn,
                    role_actors=[proc_ref],
                    status_endpoint=status_endpoint,
                    raw_actor=actor,
                )
        reconcile_fn = getattr(journal_obj, "reconcile_inventory", None)
        if callable(reconcile_fn) and live_members:
            with conversion_sync_lock:
                executor_obj = conversion_state.get("executor")
                if executor_obj is not None and getattr(executor_obj, "is_executing", False):
                    conversion_state["pending_sync"] = True
                    return
                try:
                    reconcile_fn(live_members, extra_placement_templates)
                    handles_map.clear()
                    handles_map.update(new_handles)
                except Exception:
                    logger.warning("Failed reconciling ResourceOperations inventory after lifecycle change", exc_info=True)

    all_planned_barrier_names: List[str] = []

    def _launch_single_group_instance(group, pg_info, grp_idx):
        local_mm_actors: List[Any] = []
        local_starting_roles: List[Any] = []
        with state_lock:
            for nid, nip in (pg_info.node_hosts or {}).items():
                if nid and nip:
                    node_host_ips[str(nid)] = str(nip).strip("[] ")
        group_name = group.get('name', 'unnamed')
        logger.info(f"Processing group '{group_name}' replica {grp_idx}")
        barrier_assignments = _plan_instance_barriers(
            group, grp_idx, barrier_epoch_base,
        )
        planned_names = _collect_planned_barrier_names(barrier_assignments)
        if planned_names:
            with state_lock:
                all_planned_barrier_names.extend(planned_names)
        mm_by_node = launch_mm_actors(
            group, pg_info, grp_idx,
            redis_host, redis_port, redis_db, redis_password,
            mm_actor_start_timeout=_mm_actor_start_timeout,
            mm_info_timeout=_mm_info_timeout,
            actor_inventory=local_mm_actors,
        )
        with state_lock:
            all_mm_actors.extend(local_mm_actors)
        mm_env_by_bundle = _mm_env_by_bundle(mm_by_node)
        mm_cfg_template = (
            dict(group['memory_manager'])
            if isinstance(group.get('memory_manager'), dict)
            else (group['memory_manager'].model_dump() if group.get('memory_manager') is not None else None)
        )
        if mm_cfg_template is not None:
            mm_cfg_template['_cpu_affinity_plan'] = group.get('_cpu_affinity_plan', {})
            mm_cfg_template['_cpu_affinity_set_omp'] = group['_layout'].get('_cpu_affinity_set_omp', True)
        with state_lock:
            for b in pg_info.bundles:
                if b.bundle_index in mm_env_by_bundle:
                    existing_info = mm_info_by_node_id.setdefault(
                        b.node_id,
                        {
                            "mm_env": dict(mm_env_by_bundle[b.bundle_index]),
                            "phys_ids": set(),
                            "allocation_id": str(pg_info.allocation_id or pg_info.pg or ""),
                            "accelerator_kind": pg_info.accelerator_kind,
                            "mm_endpoint": mm_by_node.get(b.bundle_index),
                            "mm_dict": dict(mm_cfg_template) if mm_cfg_template is not None else None,
                            "group_name": group_name,
                            "pg_info": pg_info,
                            "bundle": b,
                            "bundle_indices": set(),
                            "grp_idx": grp_idx,
                            "mm_env_holder": None,
                        },
                    )
                    existing_info["phys_ids"].update(int(d) for d in b.local_accelerator_ids)
                    existing_info.setdefault("bundle_indices", set()).add(b.bundle_index)
            group_cfg_path = app_config_path or group.get('config_path')
            for rcfg in group.get('roles', []):
                rname_tpl = rcfg['name']
                _live_tpl_entry = {
                    "role_cfg": dict(rcfg),
                    "group_config_path": group_cfg_path,
                    "group_name": group_name,
                    "accelerator_kind": pg_info.accelerator_kind,
                }
                role_templates_by_group_and_name.setdefault((group_name, rname_tpl), _live_tpl_entry)
                _live_glist = role_group_names_by_name.setdefault(rname_tpl, [])
                if group_name not in _live_glist:
                    _live_glist.append(group_name)
                if rname_tpl not in role_templates_by_name:
                    role_templates_by_name[rname_tpl] = _live_tpl_entry
        kv_sync_expected_by_role_bundle = (
            _plan_kv_sync_expected_by_role_bundle(
                mm_by_node, group, role_flags
            )
        )
        # 去重：mm_by_node 在物理 node_id 维度去重后，多个 bundle_index 可能映射
        # 到同一个 MMEndpoint，Monitor 不能重复持有同一个 actor handle。
        mm_actors = list({ep.actor_name: ep.actor for ep in mm_by_node.values()}.values())

        try:
            roles_in_group = _launch_roles(
                group, pg_info, grp_idx,
                graph_config, raw_config,
                redis_host, redis_port, redis_db, redis_password,
                mm_env_by_bundle=mm_env_by_bundle,
                app_config_path=app_config_path,
                barrier_assignments=barrier_assignments,
                kv_sync_expected_by_role_bundle=kv_sync_expected_by_role_bundle,
                worker_ready_timeout=_worker_ready_timeout,
                resource_config_path=resource_config,
                actor_inventory=local_starting_roles,
                role_flags=role_flags,
            )
        finally:
            with state_lock:
                starting_roles.extend(local_starting_roles)

        grp_actors: List[Any] = []
        with state_lock:
            for rname, data in roles_in_group.items():
                entry = all_roles.setdefault(rname, {'worker_groups': [], 'actors': []})
                entry['worker_groups'].extend(data['worker_groups'])
                entry['actors'].extend(data['actors'])
                grp_actors.extend(data['actors'])
        # ----------------------------------------------------------------
        # 构建 GroupRestartMonitor：
        #   - restart_group_fn：任一节点 MM 挂掉时整组重启（所有 MM + 所有 Role）
        #   - restart_roles_fn：任一 Role 失败后先终止全部 Role，再统一重建并保留 MM
        # ----------------------------------------------------------------
        def _make_barrier_replanner(g, idx, enabled):
            """绑定当前 group 实例，重启时生成实例私有的新 barrier epoch。"""
            def fn() -> Dict[Tuple[str, str, int], "RoleBarrierAssignment"]:
                if not enabled:
                    return {}
                return _plan_instance_barriers(
                    g, idx, f"restart-{time.time_ns()}-{os.getpid()}",
                )
            return fn

        replan_barriers = _make_barrier_replanner(
            group, grp_idx, bool(barrier_assignments),
        )

        # 单 Role 重启必须读取整组重启后最新的 MM endpoint；holder 保持对象
        # 身份不变，整组重启成功后原地更新即可刷新所有 role restart closure。
        mm_env_holder = dict(mm_env_by_bundle)
        kv_sync_expected_holder = dict(kv_sync_expected_by_role_bundle)
        with state_lock:
            for b in pg_info.bundles:
                node_entry = mm_info_by_node_id.get(b.node_id)
                if node_entry is not None and node_entry.get("bundle") is b:
                    node_entry["mm_env_holder"] = mm_env_holder

        def _make_restart_group(
            g, pg, idx, actors_ref, barrier_replanner, current_mm_env,
            current_kv_sync_expected,
        ):
            """整组重启并返回 MM、扁平 Role actors 及按角色映射。"""
            def fn(mm_inventory, role_inventory):
                if pg.scheduler is not None and pg.allocation_id:
                    try:
                        live_ids = {str(n.get("node_id")) for n in (pg.scheduler.live_nodes() or [])}
                        bundle_nodes = {b.node_id for b in pg.bundles}
                        dead_nodes = sorted(bundle_nodes - live_ids)
                    except Exception:
                        dead_nodes = []
                    if dead_nodes:
                        logger.warning(
                            "[Monitor] Group '%s_%s' lost node(s) %s; evicting allocation '%s' and re-allocating on live nodes",
                            g.get("name"),
                            idx,
                            dead_nodes,
                            pg.allocation_id,
                        )
                        evict_leader, evict_epoch = resolve_scheduler_leader(
                            pg.scheduler,
                            str(pg.leader_id or cluster_leader_id or socket.gethostname()),
                            int(pg.leader_epoch or cluster_leader_epoch or 1),
                        )
                        try:
                            evict_fn = getattr(pg.scheduler, "force_evict_degraded_allocation", None)
                            if callable(evict_fn):
                                evict_fn(evict_leader, evict_epoch, str(pg.allocation_id))
                            else:
                                pg.scheduler.release_gang_allocation(evict_leader, evict_epoch, str(pg.allocation_id))
                        except Exception:
                            logger.warning(
                                "[Monitor] Failed evicting degraded allocation '%s'",
                                pg.allocation_id,
                                exc_info=True,
                            )
                        new_pg = create_placement_group(
                            g,
                            idx,
                            scheduler=pg.scheduler,
                            leader_id=evict_leader,
                            leader_epoch=evict_epoch,
                        )
                        pg.pg = new_pg.pg
                        pg.bundles = new_pg.bundles
                        pg.node_hosts = new_pg.node_hosts
                        pg.leader_id = new_pg.leader_id
                        pg.leader_epoch = new_pg.leader_epoch
                        pg.allocation_id = new_pg.allocation_id
                        with state_lock:
                            if new_pg.allocation_id and str(new_pg.allocation_id) not in gang_allocations:
                                gang_allocations.append(str(new_pg.allocation_id))
                new_mm_by_node = launch_mm_actors(
                    g, pg, idx, redis_host, redis_port, redis_db, redis_password,
                    actor_inventory=mm_inventory,
                    mm_actor_start_timeout=_mm_actor_start_timeout,
                    mm_info_timeout=_mm_info_timeout,
                )
                new_mm_env = _mm_env_by_bundle(new_mm_by_node)
                new_kv_sync_expected = _plan_kv_sync_expected_by_role_bundle(
                    new_mm_by_node, g, role_flags
                )
                new_roles = _launch_roles(
                    g, pg, idx, graph_config, raw_config,
                    redis_host, redis_port, redis_db, redis_password,
                    mm_env_by_bundle=new_mm_env,
                    app_config_path=app_config_path,
                    barrier_assignments=barrier_replanner(),
                    kv_sync_expected_by_role_bundle=new_kv_sync_expected,
                    worker_ready_timeout=_worker_ready_timeout,
                    resource_config_path=resource_config,
                    actor_inventory=role_inventory,
                    role_flags=role_flags,
                    wait_final_batch=True,
                )
                new_role_actor_map = {name: list(data['actors']) for name, data in new_roles.items()}
                new_actors = [a for actors in new_role_actor_map.values() for a in actors]
                current_mm_env.clear()
                current_mm_env.update(new_mm_env)
                current_kv_sync_expected.clear()
                current_kv_sync_expected.update(new_kv_sync_expected)
                old_set = {id(a) for a in actors_ref}
                actors_ref.clear()
                actors_ref.extend(new_actors)
                with state_lock:
                    for rn, r_acts in new_role_actor_map.items():
                        entry = all_roles.setdefault(rn, {'worker_groups': [], 'actors': []})
                        entry['actors'] = [a for a in entry['actors'] if id(a) not in old_set]
                        for a in r_acts:
                            if a not in entry['actors']:
                                entry['actors'].append(a)
                _sync_conversion_inventory()
                return (
                    list({ep.actor_name: ep.actor for ep in new_mm_by_node.values()}.values()),
                    new_actors,
                    new_role_actor_map,
                )
            return fn

        def _make_restart_roles(g, pg, idx, actors_ref, cur_mm_env, cur_kv_sync_expected, barrier_replanner):
            def fn(actor_inventory):
                new_roles = _launch_roles(
                    g, pg, idx, graph_config, raw_config,
                    redis_host, redis_port, redis_db, redis_password,
                    mm_env_by_bundle=cur_mm_env,
                    app_config_path=app_config_path,
                    barrier_assignments=barrier_replanner(),
                    kv_sync_expected_by_role_bundle=cur_kv_sync_expected,
                    worker_ready_timeout=_worker_ready_timeout,
                    resource_config_path=resource_config,
                    actor_inventory=actor_inventory,
                    role_flags=role_flags,
                    wait_final_batch=True,
                )
                rebuilt = {name: list(data['actors']) for name, data in new_roles.items()}
                rebuilt_flat = [a for acts in rebuilt.values() for a in acts]
                old_set = {id(a) for a in actors_ref}
                actors_ref.clear()
                actors_ref.extend(rebuilt_flat)
                with state_lock:
                    for rn, r_acts in rebuilt.items():
                        entry = all_roles.setdefault(rn, {'worker_groups': [], 'actors': []})
                        entry['actors'] = [a for a in entry['actors'] if id(a) not in old_set]
                        for a in r_acts:
                            if a not in entry['actors']:
                                entry['actors'].append(a)
                _sync_conversion_inventory()
                return rebuilt
            return fn

        def _make_dead_node_defer(pg):
            def _has_dead_node() -> bool:
                if not reconciler_active.is_set() or pg.scheduler is None or not pg.allocation_id:
                    return False
                live_ids = {str(n.get("node_id")) for n in (pg.scheduler.live_nodes() or [])}
                bundle_nodes = {b.node_id for b in pg.bundles}
                return bool(bundle_nodes - live_ids)
            return _has_dead_node

        mon = GroupRestartMonitor(
            group_name=f"{group_name}_{grp_idx}",
            mm_actors=mm_actors,         # 空列表表示无 MM，Monitor 跳过 MM 检测
            termination_timeout=ray_cfg.get("restart_termination_timeout_seconds", 60),
            check_interval=ray_cfg.get("health_check_interval_seconds", 10),
            probe_timeout=ray_cfg.get("health_probe_timeout_seconds", 5),
            failure_threshold=ray_cfg.get("health_failure_threshold", 2),
            failure_window=ray_cfg.get("health_failure_window_seconds", 10),
            role_actors=grp_actors,
            restart_group_fn=_make_restart_group(
                group, pg_info, grp_idx, grp_actors, replan_barriers,
                mm_env_holder, kv_sync_expected_holder,
            ),
            restart_roles_fn=_make_restart_roles(
                group, pg_info, grp_idx, grp_actors, mm_env_holder, kv_sync_expected_holder, replan_barriers,
            ),
            dead_node_defer_fn=_make_dead_node_defer(pg_info),
        )
        # 注册各角色 actor，供 Monitor 做细粒度故障检测
        for rname, data in roles_in_group.items():
            mon.register_role_actors(rname, data['actors'])
        with state_lock:
            for b in pg_info.bundles:
                node_entry = mm_info_by_node_id.get(b.node_id)
                if node_entry is not None and node_entry.get("bundle") is b:
                    node_entry["monitor"] = mon
            if pg_info.allocation_id:
                monitors_by_alloc[str(pg_info.allocation_id)] = mon
                actors_by_alloc[str(pg_info.allocation_id)] = {
                    "role_actors": list(grp_actors),
                    "mm_actors": list(mm_actors),
                    "node_ids": {b.node_id for b in pg_info.bundles if b.node_id},
                }
            monitors.append(mon)

    def _abort_all_barriers(reason: str) -> None:
        _abort_planned_barriers(
            list(dict.fromkeys(all_planned_barrier_names)),
            reason=reason,
            redis_host=redis_host,
            redis_port=redis_port,
            redis_db=redis_db,
            redis_password=redis_password,
            redis_connection=redis_connection,
        )

    if len(instances) > 1:
        with ThreadPoolExecutor(max_workers=len(instances)) as group_pool:
            futures = [
                group_pool.submit(_launch_single_group_instance, g, pg, idx)
                for g, pg, idx in instances
            ]
            first_exc: Optional[BaseException] = None
            for fut in as_completed(futures):
                try:
                    fut.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                        _abort_all_barriers(f"group startup failed: {exc}")
            if first_exc is not None:
                raise first_exc
    else:
        for g, pg, idx in instances:
            _launch_single_group_instance(g, pg, idx)

    # 等待所有 actor 就绪后，再启动 Monitor——
    # 避免 Monitor 在 Actor 初始化期间（__init__ 可能耗时数十秒）误判其已死并触发重启循环。
    # worker __init__ 含模型加载等重操作（NPU+NFS 首次加载可能数分钟），
    # 等待超时由 resources.ray.worker_ready_timeout_seconds 控制（秒，默认 300）；
    # 已在函数开头从 ray_cfg 读入 _worker_ready_timeout。
    all_worker_groups = [
        wg
        for data in all_roles.values()
        for wg in data['worker_groups']
    ]
    _wait_worker_groups_ready(
        all_worker_groups,
        timeout=_worker_ready_timeout,
        on_failure=lambda exc: _abort_all_barriers(f"worker readiness failed: {exc}"),
    )
    for rname, data in all_roles.items():
        logger.info(f"Role '{rname}': {len(data['actors'])} actor(s) ready")

    for mon in monitors:
        mon.start()

    cluster_reconcilers: List[ClusterReconciler] = []
    if _resource_tracker is not None:
        _resource_tracker['cluster_reconcilers'] = cluster_reconcilers
    if cluster_scheduler is not None:
        try:
            live_at_start = cluster_scheduler.live_nodes() or []
        except Exception:
            live_at_start = []
        if live_at_start:
            next_group_idx: Dict[str, int] = {}
            for _g, _pg, _idx in instances:
                _gn = str(_g['name'])
                next_group_idx[_gn] = max(next_group_idx.get(_gn, 0), int(_idx) + 1)
            local_node_id_rec = _local_cluster_nodes()[0]["NodeID"]

            def _on_reconciler_before_fence(alloc_id: str, _gname: str) -> None:
                with state_lock:
                    mon = monitors_by_alloc.pop(alloc_id, None)
                    if mon is not None and mon in monitors:
                        monitors.remove(mon)
                if mon is not None:
                    try:
                        mon.stop(timeout=5.0)
                    except Exception:
                        pass

            def _on_reconciler_evicted(alloc_id: str, _gname: str) -> None:
                with state_lock:
                    if alloc_id in gang_allocations:
                        gang_allocations.remove(alloc_id)
                    mon = monitors_by_alloc.pop(alloc_id, None)
                    if mon is not None and mon in monitors:
                        monitors.remove(mon)
                    tracked = actors_by_alloc.pop(alloc_id, None)
                    if tracked:
                        evicted_roles = set(id(a) for a in tracked.get("role_actors") or [])
                        evicted_mms = set(id(a) for a in tracked.get("mm_actors") or [])
                        for entry in all_roles.values():
                            entry["actors"] = [a for a in entry.get("actors", []) if id(a) not in evicted_roles]
                        all_mm_actors[:] = [a for a in all_mm_actors if id(a) not in evicted_mms]
                        for nid in tracked.get("node_ids") or ():
                            info = mm_info_by_node_id.get(nid)
                            if info is not None and info.get("allocation_id") == alloc_id:
                                mm_info_by_node_id.pop(nid, None)
                if mon is not None:
                    try:
                        mon.stop(timeout=5.0)
                    except Exception:
                        pass
                _sync_conversion_inventory()

            def _launch_reconciled_allocation(alloc: Dict[str, Any]) -> None:
                gname = str(alloc["group_name"])
                gcfg = group_configs_by_name.get(gname)
                if gcfg is None:
                    raise RuntimeError(f"Unknown resource group '{gname}' in ClusterAllocationPolicy")
                with state_lock:
                    grp_idx = next_group_idx.get(gname, 0)
                    next_group_idx[gname] = grp_idx + 1
                    before_wg_ids = {r: {id(wg) for wg in d.get('worker_groups', [])} for r, d in all_roles.items()}
                    before_actor_ids = {r: {id(a) for a in d.get('actors', [])} for r, d in all_roles.items()}
                    before_mm_ids = {id(m) for m in all_mm_actors}
                    before_mon_ids = {id(m) for m in monitors}
                group = dict(gcfg)
                group['_layout'] = dict(gcfg['_layout'])
                if isinstance(gcfg.get('memory_manager'), dict):
                    group['memory_manager'] = dict(gcfg['memory_manager'])
                group['_cpu_affinity_plan'] = {}
                rec_leader, rec_epoch = resolve_scheduler_leader(
                    cluster_scheduler,
                    str(cluster_leader_id or local_node_id_rec),
                    int(cluster_leader_epoch or 1),
                )
                pg_info = _pg_info_from_gang_plan(
                    group,
                    alloc,
                    local_node_id=local_node_id_rec,
                    scheduler=cluster_scheduler,
                    leader_id=rec_leader,
                    leader_epoch=rec_epoch,
                )
                with state_lock:
                    _configure_group_runtime(group, pg_info)
                _plan_all_cpu_affinities([(group, pg_info, grp_idx)])
                try:
                    _launch_single_group_instance(group, pg_info, grp_idx)
                    with state_lock:
                        new_mons = [m for m in monitors if id(m) not in before_mon_ids]
                        new_wgs = []
                        for rname, data in all_roles.items():
                            prev_w = before_wg_ids.get(rname, set())
                            new_wgs.extend(wg for wg in data.get('worker_groups', []) if id(wg) not in prev_w)
                    for wg in new_wgs:
                        wg.block_until_all_workers_alive(timeout=_worker_ready_timeout)
                except BaseException:
                    with state_lock:
                        failed_mons = [m for m in monitors if id(m) not in before_mon_ids]
                        monitors[:] = [m for m in monitors if id(m) in before_mon_ids]
                        if pg_info.allocation_id:
                            monitors_by_alloc.pop(str(pg_info.allocation_id), None)
                            actors_by_alloc.pop(str(pg_info.allocation_id), None)
                        failed_roles: List[Any] = []
                        for rname, data in all_roles.items():
                            prev_a = before_actor_ids.get(rname, set())
                            prev_w = before_wg_ids.get(rname, set())
                            failed_roles.extend(a for a in data['actors'] if id(a) not in prev_a)
                            data['actors'][:] = [a for a in data['actors'] if id(a) in prev_a]
                            data['worker_groups'][:] = [w for w in data['worker_groups'] if id(w) in prev_w]
                        failed_mms = [m for m in all_mm_actors if id(m) not in before_mm_ids]
                        all_mm_actors[:] = [m for m in all_mm_actors if id(m) in before_mm_ids]
                    for m in failed_mons:
                        try:
                            m.stop(timeout=5.0)
                        except Exception:
                            pass
                    if failed_roles:
                        try:
                            terminate_actors(_unique_actors(failed_roles))
                        except Exception:
                            pass
                    if failed_mms:
                        try:
                            terminate_actors(_unique_actors(failed_mms))
                        except Exception:
                            pass
                    raise
                with state_lock:
                    placement_groups.append(pg_info.pg)
                    if pg_info.allocation_id and str(pg_info.allocation_id) not in gang_allocations:
                        gang_allocations.append(str(pg_info.allocation_id))
                for m in new_mons:
                    m.start()
                _sync_conversion_inventory()

            from omni_flow.deploy.launch.cluster_reconciler import make_registry_metrics_provider
            from omni_flow.utils.redis_management.deployment import resolve_connection_config
            reconciler_redis_conn = (
                redis_connection
                or os.environ.get("OMNI_FLOW_REDIS_CONNECTION")
                or resolve_connection_config(
                    host=redis_host,
                    port=int(redis_port),
                    db=int(redis_db),
                    password=redis_password,
                )
            )
            reconciler_local_ip = str(os.environ.get("OMNI_FLOW_HOST_IP") or "").strip()
            if not reconciler_local_ip:
                local_nodes = _local_cluster_nodes()
                reconciler_local_ip = str(
                    (local_nodes[0].get("NodeManagerAddress") if local_nodes else "")
                    or "127.0.0.1"
                )
            _collect_allocation_load_states = make_registry_metrics_provider(
                reconciler_redis_conn,
                local_ip=reconciler_local_ip,
                service_version=active_service_version,
                cluster_id=versioning_plan.cluster_id,
            )

            reconciler = ClusterReconciler(
                cluster_scheduler,
                leader_id=str(cluster_leader_id or socket.gethostname()),
                launch_allocation_fn=_launch_reconciled_allocation,
                on_before_fence_allocation=_on_reconciler_before_fence,
                on_allocation_evicted=_on_reconciler_evicted,
                metrics_provider=_collect_allocation_load_states,
                coordination_redis_url=reconciler_redis_conn,
                coordination_namespace=str(deployment_id or os.environ.get("OMNI_DEPLOYMENT_ID") or "default"),
                version_registry=version_registry,
                service_version=active_service_version,
                auto_purge_retired=versioning_plan.auto_purge_retired,
                stale_version_retire_seconds=versioning_plan.stale_version_retire_seconds,
                poll_interval_s=max(1.0, float(ray_cfg.get("health_check_interval_seconds", 10)) / 2.0),
                stop_timeout_s=float(ray_cfg.get("restart_termination_timeout_seconds", 60)),
                acquire_leader=True,
            )
            reconciler_active.set()
            reconciler.start()
            cluster_reconcilers.append(reconciler)
            logger.info(
                "ClusterReconciler started (mode=%s, evict_grace=%ss)",
                allocation_policy.get("mode"),
                allocation_policy.get("node_evict_grace_seconds"),
            )

    conversion_executors = []
    if enable_resource_conversion:
        try:
            from omni_flow.control_flow import native as cf_native
            from omni_flow.control_flow.sdk.transport_zmq import query_role_status
            from omni_flow.utils.redis_management.deployment import resolve_connection_config
            from .resource_conversion import (
                ManagedReplicaHandle,
                NodeAgentConversionBackend,
                ResourceConversionExecutor,
            )

            resolved_deployment_id = str(deployment_id or os.environ.get("OMNI_DEPLOYMENT_ID") or "default")
            resolved_group_name = str(resource_group_name or "default")
            conv_redis_conn = (
                redis_connection
                or resolve_connection_config(
                    host=redis_host,
                    port=int(redis_port),
                    db=int(redis_db),
                    password=redis_password,
                )
            )
            journal = cf_native().ResourceOperations(
                conv_redis_conn,
                resolved_deployment_id,
                resolved_group_name,
                active_service_version,
            )
            if version_registry is not None and active_service_version is not None:
                try:
                    version_registry.set_resource_scope(
                        active_service_version,
                        resolved_deployment_id,
                        resolved_group_name,
                    )
                except Exception as exc:
                    logger.warning("Failed binding resource_scope to VersionRegistry: %s", exc)
            handles: Dict[str, ManagedReplicaHandle] = {}
            initial_members: List[Dict[str, Any]] = []
            for rname, data in all_roles.items():
                for idx, actor in enumerate(data.get("actors", [])):
                    status_endpoint = None
                    inst_id = f"{rname}-{idx}"
                    boot_id = ""
                    descriptor = None
                    getter = getattr(actor, "get_status_endpoint", None)
                    if callable(getter):
                        try:
                            ep = getter()
                            if isinstance(ep, (tuple, list)) and len(ep) == 2 and ep[0] and ep[1]:
                                status_endpoint = (str(ep[0]), int(ep[1]))
                                st = query_role_status(status_endpoint[0], status_endpoint[1], timeout=3.0)
                                if isinstance(st, dict):
                                    if st.get("instance_id"):
                                        inst_id = str(st["instance_id"])
                                    if st.get("boot_id"):
                                        boot_id = str(st["boot_id"])
                                    if isinstance(st.get("resource_descriptor"), dict):
                                        descriptor = st["resource_descriptor"]
                        except Exception:
                            pass
                    if descriptor is not None:
                        initial_members.append(descriptor)
                    owner_info = getattr(actor, "_omni_deploy_owner", None)
                    if getattr(actor, "_scheduler", None) is not None and owner_info and len(owner_info) == 2:
                        proc_ref: Any = {
                            "node_id": str(owner_info[0]),
                            "process_id": str(getattr(actor, "name", inst_id)),
                            "owner_token": str(owner_info[1]),
                        }
                    else:
                        proc_ref = actor
                    handles[inst_id] = ManagedReplicaHandle(
                        instance_id=inst_id,
                        boot_id=boot_id,
                        role=rname,
                        role_actors=[proc_ref],
                        status_endpoint=status_endpoint,
                        raw_actor=actor,
                    )

            if initial_members:
                try:
                    journal.register_members(initial_members, extra_placement_templates)
                except TypeError:
                    journal.register_members(initial_members)
                logger.info(
                    "Registered %d managed member(s) in ResourceOperations inventory (%s/%s)",
                    len(initial_members),
                    resolved_deployment_id,
                    resolved_group_name,
                )
            conversion_state["journal"] = journal
            conversion_state["handles"] = handles

            scheduler = cluster_scheduler or cf_native().ClusterScheduler(conv_redis_conn, resolved_deployment_id)
            resolved_leader_id = str(
                leader_id
                or cluster_leader_id
                or (scheduler.current_leader() or {}).get("leader_id")
                or os.environ.get("HOSTNAME")
                or "launcher"
            )
            conversion_target_group_by_node: Dict[str, str] = {}

            def _default_launch_spec(role: str, resources: Dict[str, Any], scope: Dict[str, str]) -> Dict[str, Any]:
                import base64 as _base64
                import uuid as _uuid
                from omni_flow.deploy.launch.role_runner import (
                    ROLE_READY_REDIS_KEY_ENV,
                    ROLE_READY_REDIS_PREFIX,
                    ROLE_SPEC_B64_ENV,
                )
                from omni_flow.deploy.launch.worker import (
                    ProcessRoleHandle,
                    _get_master_addr_port,
                    _safe_driver_env,
                    apply_worker_interpreter,
                )
                quantities = (resources or {}).get("quantities") or {}
                target_node_id: Optional[str] = None
                phys_ids: List[int] = []
                cpu_microcores = 0
                parsed_accel_kind: Optional[str] = None
                for raw_key, amount in quantities.items():
                    parts = json.loads(raw_key)
                    nid = str(parts[0])
                    if target_node_id is None:
                        target_node_id = nid
                    elif target_node_id != nid:
                        raise RuntimeError(f"Cross-node replacement not supported by default spec: {target_node_id} vs {nid}")
                    if len(parts) == 4 and parts[1] == "accelerator":
                        parsed_accel_kind = str(parts[2])
                        phys_ids.append(int(parts[3]))
                    elif len(parts) == 2 and parts[1] == "cpu_microcores":
                        cpu_microcores = int(amount)
                if not target_node_id:
                    raise RuntimeError(f"Replacement resources missing node identity: {resources}")
                phys_ids = sorted(set(phys_ids))
                node_target_group = conversion_target_group_by_node.get(target_node_id)
                tpl = (
                    role_templates_by_group_and_name.get((node_target_group, role))
                    if node_target_group
                    else None
                ) or role_templates_by_name.get(role)
                if tpl is None:
                    raise RuntimeError(f"No launch template registered for replacement role '{role}'")
                accel_kind = parsed_accel_kind or tpl.get("accelerator_kind") or "GPU"
                role_cfg = tpl["role_cfg"]
                role_class_str = role_cfg.get("role_class")
                if _is_script_role_class(role_class_str):
                    raise RuntimeError(f"Dynamic replacement for script role '{role}' requires conversion_launch_spec_fn")
                role_cls = _resolve_role_class(role_class_str)
                role_env_vars = dict((role_cfg.get("ray_actor_options") or {}).get("env_vars") or {})
                role_app_cfg, full_app_cfg = _load_app_config(
                    tpl["group_config_path"], role, extra_env=role_env_vars or None
                )
                host_ip = node_host_ips.get(target_node_id)
                if not host_ip:
                    try:
                        for node in scheduler.live_nodes():
                            if str(node.get("node_id")) == target_node_id and node.get("host_ip"):
                                host_ip = str(node["host_ip"]).strip("[] ")
                                break
                    except Exception:
                        pass
                is_remote_target = bool(
                    host_ip and target_node_id != (_local_cluster_nodes()[0]["NodeID"])
                )
                def _probe_remote_port(excluded_ports):
                    if is_remote_target and host_ip:
                        excluded = set(int(p) for p in excluded_ports)
                        for candidate in range(29500, 60000):
                            if candidate in excluded:
                                continue
                            try:
                                with socket.create_connection((host_ip, candidate), timeout=0.15):
                                    continue
                            except OSError:
                                return host_ip, str(candidate)
                    return _get_master_addr_port(excluded_ports, host_override=host_ip)
                master_addr, master_port = _claim_master_addr_port(_probe_remote_port)
                proc_id = f"conv_{role}_{target_node_id}_{_uuid.uuid4().hex[:8]}"
                from omni_flow.deploy.launch.versioning import role_ready_redis_key
                ready_redis_key = role_ready_redis_key(proc_id, active_service_version)
                env_vars: Dict[str, str] = {}
                env_vars.update(_driver_storage_env())
                env_vars.update(role_env_vars)
                env_vars["OMNI_FLOW_MASTER_ADDR"] = master_addr
                env_vars["OMNI_FLOW_MASTER_PORT"] = str(master_port)
                env_vars["OMNI_FLOW_NODE_RANK"] = "0"
                env_vars["OMNI_FLOW_NODE_WORLD_SIZE"] = "1"
                env_vars["OMNI_FLOW_NODE_NUM_ACCELERATORS"] = str(len(phys_ids))
                env_vars["OMNI_FLOW_ACTOR_NAME"] = proc_id
                conv_log_dir = os.environ.get("OMNI_FLOW_LOG_DIR", "").strip()
                if conv_log_dir:
                    env_vars["OMNI_FLOW_LOG_FILE"] = f"{conv_log_dir}/{proc_id}.log"
                env_vars["OMNI_FLOW_ROLE_NODE_ID"] = target_node_id
                env_vars["OMNI_FLOW_REDIS_CONNECTION"] = conv_redis_conn
                env_vars["OMNI_DEPLOYMENT_ID"] = resolved_deployment_id
                env_vars["OMNI_FLOW_CLUSTER_ID"] = versioning_plan.cluster_id
                if active_service_version is not None:
                    env_vars["OMNI_FLOW_SERVICE_VERSION"] = str(active_service_version)
                if versioning_plan.enabled and versioning_plan.explicit_model_version:
                    env_vars["OMNI_FLOW_CACHE_FINGERPRINT"] = versioning_plan.cache_fingerprint
                if native_revision:
                    env_vars["OMNI_FLOW_V2_NATIVE_REVISION"] = native_revision
                for _redis_meta_var in (
                    "OMNI_FLOW_REDIS_GPAGE_BUCKETS",
                    "OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS",
                    "OMNI_FLOW_REDIS_MACRO_PAGE_COUNT",
                ):
                    if os.environ.get(_redis_meta_var):
                        env_vars[_redis_meta_var] = os.environ[_redis_meta_var]
                env_vars[ROLE_READY_REDIS_KEY_ENV] = ready_redis_key
                if phys_ids:
                    accel_kind_enum = (
                        accel_kind
                        if isinstance(accel_kind, AcceleratorKind)
                        else AcceleratorKind(str(accel_kind))
                    )
                    env_vars.update(
                        build_accelerator_visibility_env(
                            accel_kind_enum, ",".join(str(d) for d in phys_ids)
                        )
                    )
                    env_vars["OMNI_FLOW_KV_LOCAL_DEVICE_IDS"] = ",".join(
                        str(i) for i in range(len(phys_ids))
                    )
                mm_node = mm_info_by_node_id.get(target_node_id)
                allocation_id = f"conv-alloc-{_uuid.uuid4().hex[:8]}"
                if mm_node is not None:
                    env_vars.update(mm_node["mm_env"])
                    all_mm_phys = sorted(mm_node["phys_ids"])
                    phys_to_ord = {p: idx for idx, p in enumerate(all_mm_phys)}
                    if phys_ids:
                        mm_ords = [phys_to_ord.get(p, p) for p in phys_ids]
                        env_vars["OMNI_FLOW_NODE_OWNED_DEVICE_KEYS"] = ",".join(
                            f"device:{o}" for o in mm_ords
                        )
                    if mm_node.get("allocation_id"):
                        allocation_id = str(mm_node["allocation_id"])
                env_vars.pop(ENV_KV_BARRIERS, None)
                env_vars.pop(ENV_KV_CAPACITY_GROUPS, None)
                env_vars[ENV_KV_SYNC_EXPECTED_AUTO] = "1"
                candidate_groups = role_group_names_by_name.get(role) or []
                if node_target_group and (not candidate_groups or node_target_group in candidate_groups):
                    tpl_group_name = node_target_group
                else:
                    tpl_group_name = str(tpl.get("group_name") or (mm_node.get("group_name") if mm_node else "conv"))
                import hashlib as _hashlib
                node_hash_idx = (
                    int(_hashlib.sha1(f"{tpl_group_name}:{target_node_id}".encode("utf-8")).hexdigest()[:6], 16)
                    if target_node_id
                    else int(mm_node.get("grp_idx", 0)) if isinstance(mm_node, dict) else 0
                )
                conv_rep_num = int(_uuid.uuid4().int % 1_000_000)
                placement_binding = build_resource_placement_binding(
                    scope,
                    node_id=target_node_id,
                    accelerator_kind=accel_kind,
                    physical_device_ids=phys_ids,
                    cpu_microcores=cpu_microcores,
                    execution_group_id=f"{role}:replica:{tpl_group_name}_{node_hash_idx}_{conv_rep_num}",
                    execution_members=1,
                    node_rank=0,
                )
                env_vars["OMNI_FLOW_RESOURCE_PLACEMENT_JSON"] = json.dumps(placement_binding)
                runtime_env: Dict[str, Any] = {"env_vars": env_vars}
                apply_worker_interpreter(role_cls, runtime_env, os.environ)
                replacement_deployment = (
                    dict(
                        generation=_uuid.uuid4().hex,
                        members=[dict(id=f"{role}/0/0", ip=master_addr)],
                    )
                    if master_addr
                    else None
                )
                owner_token = finalize_role_actor_env(
                    env_vars,
                    component=f"role:{role}",
                    deployment=replacement_deployment,
                    member=f"{role}/0/0" if replacement_deployment is not None else None,
                )
                effective_redis_host = redis_host
                effective_redis_port = redis_port
                try:
                    from omni_flow.utils.redis_management.deployment import (
                        _discover,
                        parse_peer_hosts,
                    )
                    if isinstance(conv_redis_conn, str) and conv_redis_conn.lstrip().startswith("{"):
                        parsed_conn = json.loads(conv_redis_conn)
                        if parsed_conn.get("topology") == "sentinel" and parsed_conn.get("endpoints"):
                            live_pair = _discover(
                                parsed_conn["endpoints"],
                                parsed_conn.get("service"),
                                parsed_conn.get("password"),
                            )
                            if live_pair:
                                effective_redis_host, effective_redis_port = live_pair[0], int(live_pair[1])
                    else:
                        peers = parse_peer_hosts(redis_host)
                        if peers:
                            effective_redis_host = peers[0]
                except Exception:
                    pass
                spec_payload = json.dumps(
                    {
                        "class_path": f"{role_cls.__module__}:{role_cls.__qualname__}",
                        "args": [],
                        "kwargs": {
                            "name": role,
                            "graph_path": graph_config,
                            "config": role_app_cfg,
                            "global_config": full_app_cfg,
                            "resource_config": raw_config,
                            "redis_host": effective_redis_host,
                            "redis_port": effective_redis_port,
                            "redis_db": redis_db,
                            "redis_password": redis_password,
                            "master_addr": master_addr,
                            "master_port": int(master_port),
                            "node_rank": 0,
                            "node_world_size": 1,
                            "node_num_accelerators": len(phys_ids),
                        },
                    },
                    default=str,
                )
                env_vars[ROLE_SPEC_B64_ENV] = _base64.b64encode(spec_payload.encode("utf-8")).decode("ascii")
                py_exec = runtime_env.get("py_executable") or sys.executable
                has_live_node_agent = False
                try:
                    has_live_node_agent = any(
                        str(n.get("node_id")) == target_node_id for n in scheduler.live_nodes()
                    )
                except Exception:
                    has_live_node_agent = False
                spec_dict: Dict[str, Any] = {
                    "node_id": target_node_id,
                    "process_id": proc_id,
                    "allocation_id": allocation_id,
                    "owns_allocation": False,
                    "layer": int((role_cfg.get("resource") or {}).get("layer", 0) or 0),
                    "executable": py_exec,
                    "args": ["-m", "omni_flow.deploy.launch.role_runner", "--spec-env"],
                    "env": env_vars,
                    "accelerator_ids": phys_ids,
                    "owner_token": owner_token,
                    "ready_redis_key": ready_redis_key,
                }
                if not has_live_node_agent:
                    import subprocess as _subprocess
                    import tempfile as _tempfile
                    from pathlib import Path as _Path
                    def _launch_local() -> ProcessRoleHandle:
                        fd, raw_path = _tempfile.mkstemp(prefix=f"omni-conv-{role}-", suffix=".json")
                        os.close(fd)
                        spath = _Path(raw_path)
                        spath.write_text(spec_payload, encoding="utf-8")
                        rpath = _Path(f"{raw_path}.ready")
                        rpath.unlink(missing_ok=True)
                        penv = _safe_driver_env()
                        penv.update(env_vars)
                        penv["OMNI_FLOW_ROLE_READY_FILE"] = str(rpath)
                        popen = _subprocess.Popen(
                            [py_exec, "-m", "omni_flow.deploy.launch.role_runner", str(spath)],
                            env=penv,
                            start_new_session=True,
                        )
                        return ProcessRoleHandle(
                            name=proc_id,
                            node_id=target_node_id,
                            owner_token=owner_token,
                            popen=popen,
                            spec_file=spath,
                            ready_file=rpath,
                        )
                    spec_dict["local_launch_fn"] = _launch_local
                return spec_dict

            def _on_retire_handle(retired_handle: ManagedReplicaHandle) -> None:
                raw = retired_handle.raw_actor
                if raw is None:
                    return
                with state_lock:
                    mons = list(monitors)
                    entry = all_roles.get(retired_handle.role)
                    if entry is not None:
                        entry["actors"] = [a for a in entry.get("actors", []) if a is not raw]
                for mon in mons:
                    mon.detach_actor(raw)

            def _on_launched_handle(new_role: str, new_handle: ManagedReplicaHandle) -> None:
                raw = new_handle.raw_actor
                if raw is None:
                    return
                target_mon = None
                with state_lock:
                    entry = all_roles.setdefault(new_role, {"worker_groups": [], "actors": []})
                    if raw not in entry["actors"]:
                        entry["actors"].append(raw)
                    owner_tuple = getattr(raw, "_omni_deploy_owner", None)
                    target_node_id = (
                        getattr(raw, "node_id", None)
                        or getattr(raw, "_node_id", None)
                        or (owner_tuple[0] if isinstance(owner_tuple, tuple) and owner_tuple else None)
                    )
                    if target_node_id:
                        mm_node = mm_info_by_node_id.get(str(target_node_id))
                        target_mon = mm_node.get("monitor") if isinstance(mm_node, dict) else None
                if target_mon is not None:
                    target_mon.attach_actor(new_role, raw)

            def _extract_node_gpu_shape(resources_dict: Dict[str, Any]) -> Tuple[Optional[str], Tuple[int, ...]]:
                node_name: Optional[str] = None
                gpus: List[int] = []
                for raw_key in ((resources_dict or {}).get("quantities") or {}):
                    parts = json.loads(raw_key)
                    if node_name is None:
                        node_name = str(parts[0])
                    if len(parts) == 4 and parts[1] == "accelerator":
                        gpus.append(int(parts[3]))
                return node_name, tuple(sorted(set(gpus)))

            def _on_prepare_nodes_for_replacement(
                plan_dict: Dict[str, Any], inventory_dict: Dict[str, Any]
            ) -> Dict[str, Any]:
                inferred_target_groups = _infer_conversion_target_groups_by_node(
                    plan_dict, role_group_names_by_name
                )
                conversion_target_group_by_node.update(inferred_target_groups)
                for _nid, _gname in inferred_target_groups.items():
                    _mm = mm_info_by_node_id.get(_nid)
                    if isinstance(_mm, dict):
                        _mm["group_name"] = _gname
                removed_ids = {
                    str(item["instance"]["instance_id"])
                    for item in (plan_dict.get("remove") or [])
                    if isinstance(item, dict) and isinstance(item.get("instance"), dict)
                }
                removed_by_node: Dict[str, List[Tuple[int, ...]]] = {}
                for item in (plan_dict.get("remove") or []):
                    nid, gpus = _extract_node_gpu_shape(item.get("resources") or {})
                    if nid and gpus:
                        removed_by_node.setdefault(nid, []).append(gpus)
                added_by_node: Dict[str, List[Tuple[int, ...]]] = {}
                for item in (plan_dict.get("add") or []):
                    nid, gpus = _extract_node_gpu_shape(item.get("resources") or {})
                    if nid and gpus:
                        added_by_node.setdefault(nid, []).append(gpus)
                remaining_gpu_nodes = set()
                remaining_cpu_companions_by_node: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
                for inst_id, member in ((inventory_dict or {}).get("instances") or {}).items():
                    if str(inst_id) in removed_ids:
                        continue
                    nid, gpus = _extract_node_gpu_shape(member.get("resources") or {})
                    if nid and gpus:
                        remaining_gpu_nodes.add(nid)
                    elif nid:
                        remaining_cpu_companions_by_node.setdefault(nid, []).append((str(inst_id), member))
                relaunch_companions: List[Dict[str, Any]] = []
                retired_companions: Dict[str, Any] = {}
                for nid, add_shapes in added_by_node.items():
                    rem_shapes = sorted(removed_by_node.get(nid, []))
                    if sorted(add_shapes) == rem_shapes:
                        continue
                    force_recycle = str(
                        os.environ.get("OMNI_FLOW_RECYCLE_MM_ON_SHAPE_CHANGE", "") or ""
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if not force_recycle:
                        logger.info(
                            "Cross-strategy conversion on node %s (%s -> %s): keeping shared MM daemon alive "
                            "(in-place incompatible KV reconciliation + parameter-granular shared weight reuse)",
                            nid,
                            rem_shapes,
                            sorted(add_shapes),
                        )
                        continue
                    if nid in remaining_gpu_nodes:
                        logger.warning(
                            "Cross-strategy conversion on node %s has other active GPU roles; keeping shared MM daemon alive",
                            nid,
                        )
                        continue
                    mm_node = mm_info_by_node_id.get(nid)
                    if not mm_node or not mm_node.get("mm_dict") or mm_node.get("mm_endpoint") is None:
                        continue
                    logger.info(
                        "Cross-strategy conversion on node %s (%s -> %s): recycling node MM daemon to clear incompatible sealed KV pool",
                        nid,
                        rem_shapes,
                        sorted(add_shapes),
                    )
                    # Detach & stop co-located CPU-only companions (e.g. entry, encoder)
                    # before recycling the node MM so GroupRestartMonitor does not trigger
                    # a group restart and so they re-attach cleanly to the fresh MM daemon.
                    for comp_id, comp_member in remaining_cpu_companions_by_node.get(nid, []):
                        comp_handle = handles.get(comp_id)
                        if comp_handle is None:
                            continue
                        logger.info(
                            "Detaching co-located CPU companion %s (role=%s) on node %s before MM recycle",
                            comp_id,
                            comp_member.get("role"),
                            nid,
                        )
                        if comp_handle.status_endpoint is not None:
                            try:
                                from omni_flow.control_flow.sdk.transport_zmq import (
                                    query_role_status as _q_comp_status,
                                    request_role_drain as _req_comp_drain,
                                )
                                c_host, c_port = comp_handle.status_endpoint
                                _req_comp_drain(c_host, c_port, reason="mm_recycle", timeout=2.0)
                                drain_deadline = time.monotonic() + 15.0
                                while time.monotonic() < drain_deadline:
                                    try:
                                        c_st = _q_comp_status(c_host, c_port, timeout=1.5)
                                        if int((c_st or {}).get("running_requests", 0) or 0) == 0:
                                            break
                                    except Exception:
                                        break
                                    time.sleep(0.15)
                            except Exception:
                                logger.debug("Graceful drain before MM recycle skipped for %s", comp_id, exc_info=True)
                        _on_retire_handle(comp_handle)
                        for proc in list(comp_handle.role_actors):
                            if isinstance(proc, dict):
                                import uuid as _uuid_c
                                cmd_id = f"stop-comp-{_uuid_c.uuid4().hex[:12]}"
                                l_id, l_ep = resolve_scheduler_leader(
                                    scheduler, resolved_leader_id, 1
                                )
                                scheduler.dispatch_command(
                                    l_id,
                                    l_ep,
                                    proc["node_id"],
                                    {
                                        "kind": "stop_process",
                                        "command_id": cmd_id,
                                        "epoch": l_ep,
                                        "process_id": proc["process_id"],
                                        "owner_token": proc.get("owner_token", ""),
                                        "timeout_seconds": 30,
                                    },
                                )
                                rec = None
                                for _ in range(120):
                                    rec = scheduler.get_receipt(cmd_id)
                                    if rec is not None:
                                        break
                                    time.sleep(0.25)
                                if rec is None:
                                    raise TimeoutError(
                                        f"Timed out stopping CPU companion '{comp_id}' on node '{nid}' before MM recycle"
                                    )
                                if not rec.get("ok"):
                                    raise RuntimeError(
                                        f"Failed stopping CPU companion '{comp_id}' on node '{nid}': {rec.get('error')}"
                                    )
                            else:
                                terminate_actors([proc], timeout=30.0)
                        handles.pop(comp_id, None)
                        retired_companions[comp_id] = comp_member
                        relaunch_companions.append(
                            {
                                "old_instance_id": comp_id,
                                "role": str(comp_member["role"]),
                                "resources": comp_member["resources"],
                                "node_id": nid,
                            }
                        )
                    old_ep = mm_node["mm_endpoint"]
                    detached_monitors = [mon for mon in monitors if mon.detach_mm_actor(old_ep.actor)]
                    if old_ep.actor in all_mm_actors:
                        all_mm_actors.remove(old_ep.actor)
                    terminate_actors([old_ep.actor])
                    recycle_mm_dict = dict(mm_node["mm_dict"])
                    recycle_mm_dict["_actor_inventory"] = all_mm_actors
                    new_ep = _launch_one_mm_actor(
                        recycle_mm_dict,
                        mm_node["group_name"],
                        mm_node["pg_info"],
                        mm_node["bundle"],
                        mm_node["grp_idx"],
                        redis_host,
                        redis_port,
                        redis_db,
                        redis_password,
                        mm_actor_start_timeout=_mm_actor_start_timeout,
                        mm_info_timeout=_mm_info_timeout,
                    )
                    new_env_map = _mm_env_by_bundle({mm_node["bundle"].bundle_index: new_ep})
                    mm_node["mm_endpoint"] = new_ep
                    mm_node["mm_env"] = dict(new_env_map[mm_node["bundle"].bundle_index])
                    if mm_node.get("mm_env_holder") is not None:
                        target_b_indices = set(mm_node.get("bundle_indices") or set())
                        target_b_indices.add(mm_node["bundle"].bundle_index)
                        for b_idx in target_b_indices:
                            mm_node["mm_env_holder"][b_idx] = dict(mm_node["mm_env"])
                    for mon in detached_monitors:
                        mon.attach_mm_actor(new_ep.actor)
                return {
                    "relaunch_companions": relaunch_companions,
                    "retired_companions": retired_companions,
                }

            def _rebind_recycled_companions(
                specs: List[Dict[str, Any]],
                retired_map: Dict[str, Any],
                scope: Dict[str, str],
                handle_map: Dict[str, ManagedReplicaHandle],
                op_journal: Any,
            ) -> None:
                if not specs:
                    return
                import uuid as _uuid_rebind
                comp_op_id = f"mm_recycle_rebind_{_uuid_rebind.uuid4().hex[:10]}"
                cur_inv = op_journal.inventory() if (op_journal is not None and hasattr(op_journal, "inventory")) else None
                if isinstance(cur_inv, dict):
                    remove_items = []
                    add_items = []
                    matched_specs = []
                    for item in specs:
                        old_id = str(item.get("old_instance_id") or "")
                        old_member = (cur_inv.get("instances") or {}).get(old_id)
                        if not isinstance(old_member, dict):
                            continue
                        remove_items.append(
                            {"instance": old_member["identity"], "resources": old_member["resources"]}
                        )
                        add_items.append(
                            {"role": str(item["role"]), "resources": old_member["resources"]}
                        )
                        matched_specs.append((item, old_member["resources"]))
                    if remove_items and add_items:
                        rebind_plan = {
                            "inventory_version": int(cur_inv["version"]),
                            "drain_policy": {"quiet_period_seconds": 0},
                            "remove": remove_items,
                            "add": add_items,
                        }
                        op_journal.submit(comp_op_id, rebind_plan)
                        released_comp: Dict[str, Any] = {}
                        launched_comp: List[Dict[str, Any]] = []
                        for r_item in remove_items:
                            ident = r_item["instance"]
                            released_comp[str(ident["instance_id"])] = {
                                "scope": dict(scope),
                                "identity": dict(ident),
                                "evidence": {
                                    "active_requests": 0,
                                    "active_sessions": 0,
                                    "compute_operations": 0,
                                    "business_callbacks": 0,
                                    "transfers": 0,
                                    "publications": 0,
                                    "physical_pins": 0,
                                    "instance_references": 0,
                                    "admission_closed": True,
                                    "serving_unpublished": True,
                                    "process_exited": True,
                                    "placement_released": True,
                                },
                            }
                        for item, matched_resources in matched_specs:
                            role = str(item["role"])
                            desc, new_handle = backend_obj.launch_replacement(role, matched_resources, scope)
                            handle_map[new_handle.instance_id] = new_handle
                            launched_comp.append(desc)
                            logger.info(
                                "Relaunched CPU companion role=%s on node=%s after MM recycle (%s -> %s)",
                                role,
                                item.get("node_id"),
                                item.get("old_instance_id"),
                                new_handle.instance_id,
                            )
                        op_journal.complete(
                            comp_op_id,
                            {"released": released_comp, "launched": launched_comp},
                        )
                        return
                for item in specs:
                    role = str(item["role"])
                    resources = item["resources"]
                    desc, new_handle = backend_obj.launch_replacement(role, resources, scope)
                    handle_map[new_handle.instance_id] = new_handle
                    logger.info(
                        "Relaunched CPU companion role=%s on node=%s after MM recycle (%s -> %s)",
                        role,
                        item.get("node_id"),
                        item.get("old_instance_id"),
                        new_handle.instance_id,
                    )

            backend_obj = NodeAgentConversionBackend(
                    scheduler=scheduler,
                    leader_id=resolved_leader_id,
                    epoch_provider=lambda: (scheduler.current_leader() or {}).get("epoch", 1),
                    launch_spec_fn=conversion_launch_spec_fn or _default_launch_spec,
                    redis_connection=conv_redis_conn,
                    ready_timeout_s=float(_worker_ready_timeout),
                    on_retire_handle=_on_retire_handle,
                    on_launched_handle=_on_launched_handle,
                    on_prepare_nodes_for_replacement=_on_prepare_nodes_for_replacement,
                    on_rebind_recycled_companions=_rebind_recycled_companions,
            )
            def _on_conversion_settled() -> None:
                if conversion_state.get("pending_sync"):
                    _sync_conversion_inventory()

            executor = ResourceConversionExecutor(
                journal=journal,
                backend=backend_obj,
                handles=handles,
                on_post_failure_reconcile=_sync_conversion_inventory,
                on_operation_settled=_on_conversion_settled,
            )
            conversion_state["executor"] = executor
            executor.start()
            conversion_executors.append(executor)
            logger.info(
                "ResourceConversionExecutor started for deployment=%s group=%s (%d handle(s))",
                resolved_deployment_id,
                resolved_group_name,
                len(handles),
            )
        except Exception:
            logger.exception("Failed to initialize ResourceConversionExecutor")

    logger.info(f"Launch complete: {len(all_roles)} roles, {len(monitors)} monitors")
    return {
        'roles': all_roles,
        'monitors': monitors,
        'cluster_reconcilers': cluster_reconcilers,
        'conversion_executors': conversion_executors,
        'mm_actors': all_mm_actors,
        'placement_groups': placement_groups,
        'gang_allocations': gang_allocations,
        'cluster_scheduler': cluster_scheduler,
        'cluster_leader_id': cluster_leader_id,
        'cluster_leader_epoch': cluster_leader_epoch,
        'service_version': active_service_version,
        'owns_service_version': owns_service_version,
        'cache_fingerprint': versioning_plan.cache_fingerprint,
        'version_registry': version_registry,
        'auto_purge_retired': versioning_plan.auto_purge_retired,
    }


def _unique_actors(actors: List[Any]) -> List[Any]:
    """按 Ray actor id 去重，同时兼容测试 double。"""
    unique: List[Any] = []
    seen = set()
    for actor in actors:
        actor_id = getattr(actor, '_actor_id', None)
        key = actor_id.hex() if actor_id is not None else id(actor)
        if key not in seen:
            seen.add(key)
            unique.append(actor)
    return unique


def shutdown_launch_result(result: Optional[Dict[str, Any]]) -> None:
    """停止重启后，按 Role → MM → PG 的物理完成顺序清理资源。"""
    if not result:
        return
    # Mark the shutting-down version Draining first so Entry /ready immediately
    # turns 503 and latest_ready shifts away before physical role teardown begins.
    _shutdown_vreg = result.get('version_registry')
    _shutdown_sv = result.get('service_version')
    _owns_sv = bool(result.get('owns_service_version', True))
    if _owns_sv and _shutdown_vreg is not None and _shutdown_sv is not None:
        try:
            _shutdown_vreg.transition_version(int(_shutdown_sv), "draining")
        except Exception:
            logger.debug("Failed marking service_version=%s draining on shutdown", _shutdown_sv, exc_info=True)
    for reconciler in result.get('cluster_reconcilers', []):
        try:
            reconciler.stop(timeout=15.0)
        except Exception:
            logger.warning("Failed to stop ClusterReconciler during shutdown", exc_info=True)
    for executor in result.get('conversion_executors', []):
        try:
            executor.stop(timeout=15.0)
        except Exception:
            logger.warning("Failed to stop ResourceConversionExecutor during shutdown", exc_info=True)
    monitor_errors = []
    for mon in result.get('monitors', []):
        try:
            if not mon.stop(timeout=35.0):
                raise TimeoutError("launch monitor did not stop before cleanup timeout")
        except Exception as error:
            monitor_errors.append(error)
    if monitor_errors:
        # A live monitor can still create replacements. Keep the MM and PG
        # while ownership is unsettled instead of freeing an active pool.
        raise RuntimeError("launch monitor shutdown was not confirmed") from monitor_errors[0]

    role_actors = list(result.get('starting_roles', []))
    worker_groups = []
    for data in result.get('roles', {}).values():
        role_actors.extend(data.get('actors', []))
        worker_groups.extend(data.get('worker_groups', []))
    mm_actors = list(result.get('mm_actors', []))
    # Monitor 在重启后持有最新 actor handles，而 launch 初始结果仍指向旧 handles。
    # 清理时合并两者，避免已重启的 Role/MM 泄漏。
    for mon in result.get('monitors', []):
        role_actors.extend(getattr(mon, '_role_actors', []))
        role_actors.extend(getattr(mon, '_attempt_actors', []))
        mm_actors.extend(getattr(mon, '_mm_actors', []))
        mm_actors.extend(getattr(mon, '_attempt_mm_actors', []))
    role_actors = _unique_actors(role_actors)
    mm_actors = _unique_actors(mm_actors)

    # Require physical Role exit before releasing rendezvous ports, MM, or PG.
    terminate_actors(role_actors)
    logger.info("Launch Role process drain confirmed: actors=%d", len(role_actors))

    for wg in worker_groups:
        try:
            port = getattr(wg, "_master_port", None)
            if port is not None:
                _release_master_port(port)
        except Exception:
            pass

    # Require physical MM exit before releasing gang allocations / placement groups.
    terminate_actors(mm_actors)
    logger.info("Launch MM process drain confirmed: actors=%d", len(mm_actors))

    scheduler = result.get('cluster_scheduler')
    allocations = list(result.get('gang_allocations') or [])
    if scheduler is not None and allocations:
        released_allocs: List[str] = []
        release_error: Optional[Exception] = None
        try:
            leader_id, epoch = resolve_scheduler_leader(
                scheduler,
                str(result.get('cluster_leader_id') or socket.gethostname()),
                int(result.get('cluster_leader_epoch') or 1),
            )
            for alloc_id in allocations:
                try:
                    scheduler.release_gang_allocation(leader_id, epoch, str(alloc_id))
                    released_allocs.append(alloc_id)
                except Exception as exc:
                    if release_error is None:
                        release_error = exc
                    logger.warning("Failed to release ClusterScheduler gang allocation '%s'", alloc_id, exc_info=True)
        except Exception as error:
            release_error = error
            logger.warning("Failed resolving leader to release gang allocations: %s", error, exc_info=True)
        if released_allocs:
            released_set = set(released_allocs)
            result['gang_allocations'][:] = [
                a for a in result.get('gang_allocations', []) if a not in released_set
            ]
        if release_error is not None:
            raise release_error

    result.get('placement_groups', []).clear()

    vreg = result.get('version_registry')
    sv = result.get('service_version')
    if _owns_sv and vreg is not None and sv is not None:
        try:
            vreg.transition_version(int(sv), "retired")
            if result.get('auto_purge_retired', True):
                report = vreg.purge_retired_version(int(sv), True)
                logger.info(
                    "Retired and purged service_version=%s (control=%s session=%s cache=%s orphaned=%s)",
                    sv,
                    report.get("deleted_control_keys", 0),
                    report.get("deleted_session_keys", 0),
                    report.get("deleted_cache_keys", 0),
                    report.get("cache_fingerprint_orphaned", False),
                )
        except Exception:
            logger.warning("Failed retiring/purging service_version=%s on shutdown", sv, exc_info=True)

def launch(*args, **kwargs) -> Dict[str, Any]:
    """事务式启动包装：失败时回收已创建的 MM 和 placement groups。"""
    tracker: Dict[str, Any] = {}
    try:
        return _launch_impl(*args, _resource_tracker=tracker, **kwargs)
    except BaseException as error:
        try:
            shutdown_launch_result(tracker)
        except Exception as cleanup_error:
            add_exception_note(error, f"Launch rollback unconfirmed: {cleanup_error}")
            logger.exception("Failed to confirm launch rollback")
        raise
