"""
Ray Worker 管理：ClassWithInitArgs、WorkerGroup 基类、RayWorkerGroup。

RayWorkerGroup 按 launch.py 注入的 `_bundle_slices`（bundle 索引列表）将
角色 Actor 部署到对应 PG bundle，并注入分布式推理所需的环境变量
（OMNI_FLOW_MASTER_ADDR/PORT、OMNI_FLOW_NODE_RANK、OMNI_FLOW_NODE_WORLD_SIZE、
CUDA_VISIBLE_DEVICES 等）。

v2 schema：
  - 不再读 role['placement'].accelerator_cards / .nodes（这些字段已删）
  - 由 launch._launch_one_role 在 role_config 上注入：
        '_bundle_slices'   : List[List[int]]
            # 每个 replica 占的 bundle 索引列表（决定 actor 数量与落点）
        '_bundle_local_ids': List[List[List[int]]]
            # 每 replica 在每个 bundle 内拿到的 local cuda id 子集
            # 同 layer 多 role 共占同一 bundle 时各自只看自己被分到的那几张卡
        '_layer'           : int
            # 归一化后的 layer 编号
  - layer co-locate 不需要在这里特殊处理：actor 始终用 num_cpus=0/num_gpus=0
    + 显式 CUDA_VISIBLE_DEVICES 落 bundle，PG 的 GPU 配额只在 create 时申请一次。
"""

import os
import base64
import json
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Any, Mapping, Optional, Tuple
from dataclasses import dataclass

from omni_flow.deploy.launch.process_fence import prepare_owner, bind_owner
from omni_flow.deploy.launch.config import AcceleratorKind
from omni_flow.control_flow import native
from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_NODE_AGENT_STOP_TIMEOUT_S,
    DEFAULT_PROCESS_STOP_TIMEOUT_S,
    DEFAULT_REMOTE_START_COMMAND_TIMEOUT_S,
    DEFAULT_SCHEDULER_LEASE_TTL_MS,
    DEFAULT_WORKER_READY_TIMEOUT_S,
)

logger = logging.getLogger('omni_flow.launch.worker')


def apply_worker_interpreter(worker_class, runtime_env, environ):
    """Apply declared process dependencies and an optional interpreter before Ray startup.

    Components explicitly allowlist their environment dependencies independently
    of whether they select another Python launcher. Role values take priority.
    Undeclared components retain the driver's interpreter. No role names or model
    identities participate in this selection.
    """
    for name in getattr(worker_class, 'worker_environment', ()):
        if name in environ:
            runtime_env.setdefault('env_vars', {}).setdefault(name, environ[name])
    selector = getattr(worker_class, 'worker_python_env', None)
    if not selector:
        return
    env_vars = runtime_env.setdefault('env_vars', {})
    executable = env_vars.get(selector, environ.get(selector, '')).strip()
    if not executable:
        return
    configured = runtime_env.get('py_executable')
    if configured and configured != executable:
        raise ValueError(f'Conflicting worker interpreter: {configured!r} and {selector}={executable!r}')
    runtime_env['py_executable'] = executable
    pypath_selector = getattr(worker_class, 'worker_pythonpath_env', None)
    if pypath_selector:
        isolated_pypath = env_vars.get(pypath_selector, environ.get(pypath_selector, '')).strip()
        if isolated_pypath and not env_vars.get('PYTHONPATH'):
            env_vars['PYTHONPATH'] = isolated_pypath


def _driver_storage_env() -> Dict[str, str]:
    """Return run-scoped storage variables that Ray must not inherit implicitly."""
    from omni_flow.data_flow.client import environment
    names = ("OMNI_FLOW_SHM_PREFIX", "OMNI_FLOW_MEDIA_ROOT")
    return {**environment(), **{
        name: value
        for name in names
        if (value := os.environ.get(name, "").strip())
    }}


_CPU_AFFINITY_ENV = 'OMNI_FLOW_CPU_AFFINITY'
_CPU_THREAD_ENVS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)


def _apply_cpu_thread_env(env_vars: Dict[str, str], physical_cores: int = 0) -> None:
    # Forward explicit driver values before Ray workers load native libraries.
    for name in (*_CPU_THREAD_ENVS, 'OMP_WAIT_POLICY'):
        value = os.environ.get(name, '').strip()
        if value:
            env_vars[name] = value
        elif name in env_vars and not str(env_vars[name] or '').strip():
            env_vars.pop(name)
    if physical_cores and not str(env_vars.get('OMP_NUM_THREADS') or '').strip():
        env_vars['OMP_NUM_THREADS'] = str(physical_cores)
    if not str(env_vars.get('OMP_WAIT_POLICY') or '').strip():
        env_vars['OMP_WAIT_POLICY'] = 'PASSIVE'


def _inject_auto_cpu_affinity_env(
    env_vars: Dict[str, str],
    auto_plan: Optional[Dict[str, Any]],
    *,
    component: str,
) -> None:
    """Fill empty role affinity/OpenMP env values from a node-local auto plan.

    ``resource.yaml`` commonly declares the environment keys as ``${VAR}``.
    When the corresponding shell variable is unset, config expansion leaves an
    empty string in ``ray_actor_options.env_vars``.  That empty explicit value
    must behave as *no override*, otherwise it shadows the automatically
    calculated CPU partition and RoleImpl skips ``sched_setaffinity``.
    """
    plan = auto_plan or {}
    affinity = str(plan.get('affinity') or '').strip()
    physical_cores = int(plan['physical_cores']) if affinity and plan.get('set_omp_num_threads', True) else 0
    _apply_cpu_thread_env(env_vars, physical_cores)

    if not affinity:
        return
    explicit = str(env_vars.get(_CPU_AFFINITY_ENV) or '').strip()
    if explicit and explicit != affinity:
        raise ValueError(f"{component}: explicit CPU affinity conflicts with automatic CPU partition")
    env_vars[_CPU_AFFINITY_ENV] = affinity

    if not physical_cores:
        return
    logger.debug(
        "Auto CPU affinity env prepared for %s: affinity=%s physical_cores=%d",
        component, affinity, physical_cores,
    )


# ---------------------------------------------------------------------------
# Accelerator env-var mappings
# ---------------------------------------------------------------------------

_ACCEL_ENV = {
    AcceleratorKind.GPU: 'CUDA_VISIBLE_DEVICES',
    # Ray NPU accelerator manager 使用 ASCEND_RT_VISIBLE_DEVICES
    AcceleratorKind.NPU: 'ASCEND_RT_VISIBLE_DEVICES',
    AcceleratorKind.TPU: 'TPU_VISIBLE_CHIPS',
}
_ACCEL_NOSET = {
    AcceleratorKind.GPU: 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES',
    AcceleratorKind.NPU: 'RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES',
    AcceleratorKind.TPU: 'RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS',
}
# 除 Ray 主键（_ACCEL_ENV）外，还需额外设置的兼容键。NPU 上 torch_npu 读
# ASCEND_VISIBLE_DEVICES，与 Ray 的 ASCEND_RT_VISIBLE_DEVICES 不一致，故两者都设。
# 值用占位符 None，由 build_accelerator_visibility_env 填成实际设备列表。
_ACCEL_EXTRA_ENV = {
    AcceleratorKind.GPU: (),
    AcceleratorKind.NPU: ('ASCEND_VISIBLE_DEVICES',),
    AcceleratorKind.TPU: (),
}
_ACCEL_EXTRA_NOSET = {
    AcceleratorKind.GPU: (),
    AcceleratorKind.NPU: ('RAY_EXPERIMENTAL_NOSET_ASCEND_VISIBLE_DEVICES',),
    AcceleratorKind.TPU: (),
}

ACCELERATOR_VISIBILITY_ENV_ORDER = (
    ('ASCEND_RT_VISIBLE_DEVICES', AcceleratorKind.NPU),
    ('ASCEND_VISIBLE_DEVICES', AcceleratorKind.NPU),
    ('CUDA_VISIBLE_DEVICES', AcceleratorKind.GPU),
    ('TPU_VISIBLE_CHIPS', AcceleratorKind.TPU),
)

_ALL_ACCEL_VISIBILITY_ENV_KEYS = frozenset(
    list(_ACCEL_ENV.values())
    + list(_ACCEL_NOSET.values())
    + [key for keys in _ACCEL_EXTRA_ENV.values() for key in keys]
    + [key for keys in _ACCEL_EXTRA_NOSET.values() for key in keys]
)

# inherit_driver_env 会复制 driver 环境；复制时排除常见凭证键，避免把
# 密码/token 分发到集群所有节点。业务确需的变量应通过 env_vars 显式传递。
_SENSITIVE_ENV_MARKERS = (
    'PASSWORD', 'PASSWD', 'TOKEN', 'SECRET', 'CREDENTIAL', 'API_KEY',
    'PRIVATE_KEY', 'ACCESS_KEY', 'AUTH', 'BEARER', 'COOKIE',
)
_SENSITIVE_ENV_EXACT = {
    'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN',
    'GOOGLE_APPLICATION_CREDENTIALS', 'OMNI_FLOW_LAUNCH_KWARGS_FILE',
}


def _safe_driver_env() -> Dict[str, str]:
    safe: Dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if key in ('SSH_CLIENT', 'SSH2_CLIENT'):
            continue  # Keep the worker shell non-interactive (see ray_env_guard).
        if key in _SENSITIVE_ENV_EXACT or any(marker in upper for marker in _SENSITIVE_ENV_MARKERS):
            continue
        safe[key] = value
    return safe


def build_accelerator_visibility_env(
    kind: AcceleratorKind, devices: str,
) -> Dict[str, str]:
    """构造某加速卡类型下「可见设备」相关的全部子进程环境变量。

    单一事实源：worker.py 与 launch.py（MM 子进程）都调用此函数，避免各自
    硬编码 NPU 分支导致键名不一致。

    Args:
        kind:    加速卡类型。
        devices: 逗号分隔的设备号字符串（如 "0,1,2"）。

    Returns:
        env dict：Ray 主可见键 + NOSET 键 + 兼容键（NPU 的 ASCEND_VISIBLE_DEVICES 等）
        全部设为同一 devices 值 / "1"。devices 为空串时返回空 dict。
    """
    if not devices:
        return {}
    env: Dict[str, str] = {}
    env[_ACCEL_ENV.get(kind, _ACCEL_ENV[AcceleratorKind.GPU])] = devices
    env[_ACCEL_NOSET.get(kind, _ACCEL_NOSET[AcceleratorKind.GPU])] = '1'
    for extra_key in _ACCEL_EXTRA_ENV.get(kind, ()):
        env[extra_key] = devices
    for extra_noset in _ACCEL_EXTRA_NOSET.get(kind, ()):
        env[extra_noset] = '1'
    return env


def detect_visible_accelerator_env(
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[AcceleratorKind], str]:
    """Detect the first non-empty accelerator visibility env var in priority order."""
    source = os.environ if environ is None else environ
    for env_key, kind in ACCELERATOR_VISIBILITY_ENV_ORDER:
        raw = str(source.get(env_key, "")).strip()
        if raw:
            return kind, raw
    return None, ""


def clear_accelerator_visibility_env(
    env: Dict[str, str],
    *,
    hide_kind: Optional[AcceleratorKind] = None,
    preserve_keys: Iterable[str] = (),
) -> None:
    """Remove inherited accelerator visibility keys, optionally hiding `hide_kind` with empty values."""
    preserved = set(preserve_keys)
    for key in _ALL_ACCEL_VISIBILITY_ENV_KEYS:
        if key not in preserved:
            env.pop(key, None)
    if hide_kind is not None:
        primary = _ACCEL_ENV.get(hide_kind)
        if primary and primary not in preserved:
            env[primary] = ""
        for extra_key in _ACCEL_EXTRA_ENV.get(hide_kind, ()):
            if extra_key not in preserved:
                env[extra_key] = ""



# ---------------------------------------------------------------------------
# Omni-flow 注入到 Actor 进程的标准环境变量名
# ---------------------------------------------------------------------------

# 分布式通信
ENV_MASTER_ADDR       = 'OMNI_FLOW_MASTER_ADDR'        # RANK=0 节点的 IP 地址
ENV_MASTER_PORT       = 'OMNI_FLOW_MASTER_PORT'        # RANK=0 节点动态绑定的端口
ENV_NODE_RANK         = 'OMNI_FLOW_NODE_RANK'          # 当前节点在本 replica 内的序号（0-based）
ENV_NODE_WORLD_SIZE   = 'OMNI_FLOW_NODE_WORLD_SIZE'    # 本 replica 跨节点的总节点数
# 加速卡数量
ENV_NODE_NUM_ACCELERATORS = 'OMNI_FLOW_NODE_NUM_ACCELERATORS'  # 当前节点分配的加速卡数量
# 当前 actor 拥有的 device key 列表（MM 视角下的物理 ordinal，逗号分隔）
# 用于 MemoryManagerClient 从共享 buffer pool 中只取本 actor 持有的那几张卡上的 buffer
ENV_NODE_OWNED_DEVICE_KEYS = 'OMNI_FLOW_NODE_OWNED_DEVICE_KEYS'
# Actor 标识
ENV_ACTOR_NAME        = 'OMNI_FLOW_ACTOR_NAME'         # Ray Named Actor 名称
# 日志
ENV_LOG_FILE          = 'OMNI_FLOW_LOG_FILE'           # Actor 独立日志文件路径


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class NodeBundle:
    """Placement group 中单个节点 bundle 的信息。"""
    node_idx: int
    # ray node_id（hex 字符串），由 _probe_gpu_ids 探测填充。
    # PACK 策略下，同物理节点上的多个 bundle 会拿到相同 node_id；
    # 因此用 ray node_id 比对来识别 "同物理节点的 bundles"，不能用 bundle 编号。
    node_id: str
    accelerator_ids: List[int]          # 全局加速卡 ID
    local_accelerator_ids: List[int]    # 物理节点本地 ID
    num_accelerators: int
    bundle_index: int


@dataclass
class PlacementGroupInfo:
    """已分配的资源组信息（由 ClusterScheduler / 本地分配产生，无 Ray 依赖）。"""
    pg: Any
    bundles: List[NodeBundle]
    num_nodes: int          # PG bundle 数；是否=物理节点数取决于调度策略（STRICT_SPREAD 才保证）
    accelerators_per_node: int
    accelerator_kind: AcceleratorKind = AcceleratorKind.GPU
    node_hosts: Optional[Dict[str, str]] = None
    local_node_id: Optional[str] = None
    scheduler: Any = None
    leader_id: Optional[str] = None
    leader_epoch: Optional[int] = None
    allocation_id: Optional[str] = None


# ---------------------------------------------------------------------------
# ClassWithInitArgs
# ---------------------------------------------------------------------------

class ClassWithInitArgs:
    """延迟实例化包装器：保存类及其构造参数，供 Ray remote 创建时使用。"""

    def __init__(self, cls, *args, **kwargs) -> None:
        self.cls = cls
        self.args = args
        self.kwargs = kwargs

    def __call__(self) -> Any:
        native()
        return self.cls(*self.args, **self.kwargs)


# ---------------------------------------------------------------------------
# WorkerGroup base
# ---------------------------------------------------------------------------

class WorkerGroup:
    """Worker 组基类，提供存活检查和阻塞等待方法。"""

    def __init__(self) -> None:
        self._workers: List[Any] = []
        self._master_addr: Optional[str] = None
        self._master_port: Optional[str] = None

    def _is_worker_alive(self, worker) -> bool:
        raise NotImplementedError

    def _is_worker_ready(self, worker) -> bool:
        checker = getattr(worker, "is_ready", None)
        if callable(checker):
            try:
                return bool(checker())
            except WorkerStartupError:
                raise
            except Exception:
                return False
        return self._is_worker_alive(worker)

    def block_until_all_workers_alive(
        self,
        timeout: int = DEFAULT_WORKER_READY_TIMEOUT_S,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        if not self._workers:
            return  # 0 个 worker（如 CPU 角色未配置 placement）跳过检查
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return
            for w in self._workers:
                popen = getattr(w, "_popen", None)
                if popen is not None and popen.poll() is not None:
                    raise RuntimeError(
                        f"Worker '{getattr(w, 'name', w)}' exited during startup (rc={popen.returncode})"
                    )
            if all(self._is_worker_ready(w) for w in self._workers):
                return
            if stop_event is not None:
                stop_event.wait(1.0)
            else:
                time.sleep(1)
        ready = sum(self._is_worker_ready(w) for w in self._workers)
        raise TimeoutError(
            f"Workers not ready within {timeout}s. Ready: {ready}/{len(self._workers)}"
        )


# ---------------------------------------------------------------------------
# Ray helpers
# ---------------------------------------------------------------------------

_MASTER_PORT_CLAIM_LOCK = threading.Lock()
_MASTER_PORT_CLAIMS: set[int] = set()


def _claim_master_addr_port(fetch) -> Tuple[str, str]:
    """Return a process-wide unique rendezvous port from ``fetch``.

    PyTorch ``TCPStore`` may bind every local interface even when its init URL
    contains one particular node address. Consequently, treating
    ``addr_a:port`` and ``addr_b:port`` as independent endpoints is unsafe on
    multi-NIC hosts. Role launches can also race between releasing the probe
    socket and starting TCPStore. Keep a conservative driver-local claim by
    port number and retry collisions before any role actor is created.
    """

    for _ in range(128):
        with _MASTER_PORT_CLAIM_LOCK:
            excluded = tuple(sorted(_MASTER_PORT_CLAIMS))
        addr, raw_port = fetch(excluded)
        port = int(raw_port)
        with _MASTER_PORT_CLAIM_LOCK:
            if port in _MASTER_PORT_CLAIMS:
                continue
            _MASTER_PORT_CLAIMS.add(port)
            return str(addr), str(port)
    raise RuntimeError("failed to claim a unique role rendezvous port")


def _release_master_port(port: Optional[str]) -> None:
    if port is None:
        return
    try:
        port_num = int(port)
    except (TypeError, ValueError):
        return
    with _MASTER_PORT_CLAIM_LOCK:
        _MASTER_PORT_CLAIMS.discard(port_num)


def fetch_master_addr_port(pg_info: PlacementGroupInfo, bundle_index: int) -> Tuple[str, str]:
    """Claim a unique rendezvous addr/port on the physical node hosting ``bundle_index``."""
    bundle = _bundle_by_index(pg_info, bundle_index)
    host = (pg_info.node_hosts or {}).get(bundle.node_id)
    is_remote = bool(pg_info.local_node_id and bundle.node_id != pg_info.local_node_id)

    def _port_open_on(addr: str, port: int) -> bool:
        try:
            with socket.create_connection((addr, port), timeout=0.15):
                return True
        except OSError:
            return False

    def fetch(excluded_ports):
        if is_remote and host:
            # Probe remote host so we don't pick a port already bound there.
            excluded = set(int(p) for p in excluded_ports)
            base_port = 29500
            for candidate in range(base_port, 60000):
                if candidate in excluded:
                    continue
                if not _port_open_on(host, candidate):
                    return host, str(candidate)
        return _get_master_addr_port(excluded_ports, host_override=host)

    return _claim_master_addr_port(fetch)


def build_role_actor_identity(
    *,
    group_name: Optional[str],
    group_replica_idx: int,
    role_name: str,
    master_addr: Optional[str],
    master_port: Optional[str],
    replica_idx: int,
    node_idx: int,
) -> Tuple[str, str]:
    """Build canonical (actor_name, log_file) for both Python and Shell role actors."""
    parts = []
    if group_name:
        parts += [f"group_{group_name}", f"grp_replica_{group_replica_idx}"]
    parts += [
        f"role_{role_name}",
        f"ip_{master_addr}",
        f"port_{master_port}",
        f"replica_{replica_idx}",
        f"node_{node_idx}",
    ]
    actor_name = "_".join(parts)
    log_dir = os.environ.get("OMNI_FLOW_LOG_DIR") or (
        f"/tmp/omni-flow/user-{os.getuid()}/roles"
    )
    log_file = f"{log_dir}/{actor_name}.log"
    return actor_name, log_file


def finalize_role_actor_env(
    env_vars: Dict[str, str],
    *,
    component: str,
    auto_affinity_plan: Optional[Dict[str, Any]] = None,
    deployment: Optional[Dict[str, Any]] = None,
    member: Optional[str] = None,
) -> str:
    """Finalize common role actor env vars (affinity, PYTHONPATH, roster, process owner)."""
    _inject_auto_cpu_affinity_env(
        env_vars, auto_affinity_plan, component=component,
    )
    driver_pythonpath = os.environ.get('PYTHONPATH', '')
    if driver_pythonpath:
        existing = env_vars.get('PYTHONPATH', '')
        env_vars['PYTHONPATH'] = (
            f"{driver_pythonpath}{os.pathsep}{existing}"
            if existing else driver_pythonpath
        )
    if deployment is not None and member is not None:
        import json
        env_vars['OMNI_FLOW_DEPLOYMENT_MEMBERSHIP'] = json.dumps(dict(
            declaration=deployment, member=member,
        ))
    return prepare_owner(env_vars)

def _get_master_addr_port(
    excluded_ports: Tuple[int, ...] = (),
    host_override: Optional[str] = None,
) -> Tuple[str, str]:
    addr = (host_override or "").strip("[]")
    if not addr:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                addr = s.getsockname()[0]
        except OSError:
            addr = "127.0.0.1"
    excluded = set(excluded_ports)
    held_sockets = []
    try:
        # Hold rejected probe sockets until a different port is selected;
        # otherwise the kernel can immediately hand the same ephemeral port
        # back to this loop.
        for _ in range(128):
            probe = socket.socket()
            probe.bind(("", 0))
            port = int(probe.getsockname()[1])
            if port not in excluded:
                probe.close()
                return addr, str(port)
            held_sockets.append(probe)
    finally:
        for probe in held_sockets:
            probe.close()
    raise RuntimeError("failed to find an unclaimed role rendezvous port")


def _bundle_by_index(pg_info: PlacementGroupInfo, bundle_idx: int) -> NodeBundle:
    """从 PG 信息中按 bundle_index 取 NodeBundle。"""
    for b in pg_info.bundles:
        if b.bundle_index == bundle_idx:
            return b
    raise ValueError(f"bundle_index {bundle_idx} not found in PG (have "
                     f"{[b.bundle_index for b in pg_info.bundles]})")


def build_bundle_env(
    pg_info: PlacementGroupInfo,
    bundle_idx: int,
    local_offsets: List[int],
    role_name: str,
    master_addr: str,
    master_port: str,
    node_rank: int,
    world_size: int,
    actor_name: str,
    log_file: str,
    mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
) -> Dict[str, str]:
    """为落点 bundle 的 worker 构造标准环境变量。

    Python Ray Actor（``RayWorkerGroup``）与脚本启动型 role
    （``ShellRoleActor``）共用本函数，保证分布式参数 / 加速卡可见性 /
    MM 发现信息注入语义完全一致。

    Args:
        pg_info:        PlacementGroupInfo
        bundle_idx:     该 worker 落点的 bundle index
        local_offsets:  config.py 计算的 bundle 内 0-based 卡 offset
        role_name:      角色名
        master_addr:    本 replica rank=0 节点 IP
        master_port:    本 replica rank=0 节点动态端口
        node_rank:      本 worker 在 replica 内的 rank
        world_size:     本 replica 跨节点数
        actor_name:     Ray actor 名 / 脚本进程标识
        log_file:       日志文件路径
        mm_env_by_bundle: {bundle_index: MM 发现 env}（可选）

    Returns:
        env_vars dict，可直接传给 ``runtime_env.env_vars`` 或 ``subprocess.Popen(env=)``
    """
    accel_env = _ACCEL_ENV.get(pg_info.accelerator_kind, 'CUDA_VISIBLE_DEVICES')
    noset_flag = _ACCEL_NOSET.get(
        pg_info.accelerator_kind, 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES',
    )

    bundle = _bundle_by_index(pg_info, bundle_idx)
    available = sorted(bundle.local_accelerator_ids)
    if local_offsets and max(local_offsets) >= len(available):
        raise ValueError(
            f"role '{role_name}' bundle={bundle_idx}: "
            f"local_ids offset {local_offsets} 超出 bundle 可用卡数 {len(available)} "
            f"(physical={available})"
        )
    local_ids = [available[i] for i in local_offsets] if local_offsets else []

    # MM 视角下本节点所有物理卡（排序去重），用于把物理卡号映射到 MM 内部 ordinal
    mm_node_physical_ids: List[int] = []
    for b in pg_info.bundles:
        if b.node_id == bundle.node_id:
            mm_node_physical_ids.extend(b.local_accelerator_ids)
    mm_node_physical_ids = sorted(set(mm_node_physical_ids))
    mm_phys_to_ord = {phys: i for i, phys in enumerate(mm_node_physical_ids)}

    env_vars: Dict[str, str] = {
        ENV_MASTER_ADDR:           master_addr,
        ENV_MASTER_PORT:           str(master_port),
        ENV_NODE_RANK:             str(node_rank),
        ENV_NODE_WORLD_SIZE:       str(world_size),
        ENV_NODE_NUM_ACCELERATORS: str(len(local_ids)),
        ENV_ACTOR_NAME:            actor_name,
        noset_flag:                "1",
        ENV_LOG_FILE:              log_file,
    }
    # Ray actors are deliberately isolated from the driver environment.  Keep
    # role actors in the same run-owned SHM namespace as the MemoryManager;
    # otherwise role-side helpers silently fall back to /dev/shm/omni_flow.
    env_vars.update(_driver_storage_env())
    if local_ids:
        # SGLang sees actor-local CUDA ordinals; KV device quorums use bundle
        # offsets. This map translates rank-local gpu_id to the planned device.
        env_vars["OMNI_FLOW_KV_LOCAL_DEVICE_IDS"] = ','.join(map(str, local_offsets))
        env_vars.update(build_accelerator_visibility_env(
            pg_info.accelerator_kind, ','.join(map(str, local_ids)),
        ))
        env_vars[ENV_NODE_OWNED_DEVICE_KEYS] = ','.join(
            f"device:{mm_phys_to_ord[p]}" for p in local_ids
        )

    if mm_env_by_bundle:
        mm_env = mm_env_by_bundle.get(bundle_idx)
        if mm_env:
            env_vars.update(mm_env)

    return env_vars


def build_resource_placement_binding(
    scope: Dict[str, str],
    node_id: str,
    accelerator_kind: Optional[str],
    physical_device_ids: List[int],
    *,
    cpu_microcores: int = 0,
    execution_group_id: Optional[str] = None,
    execution_members: int = 1,
    node_rank: int = 0,
) -> Dict[str, Any]:
    """Build canonical `RolePlacement` payload for `NativeResourceReceiver.start`."""
    raw_kind = getattr(accelerator_kind, "value", accelerator_kind)
    kind = str(raw_kind or "GPU")
    accel_ids = sorted(set(int(dev_id) for dev_id in physical_device_ids))
    cpu_per_node = round(max(0, int(cpu_microcores)) / 1_000_000.0, 6)
    if not accel_ids and cpu_per_node <= 0.0:
        cpu_per_node = 1.0
    node_count = max(1, int(execution_members))
    exec_id = str(execution_group_id or f"{node_id}:{kind}:{','.join(str(x) for x in accel_ids) or 'cpu'}:{uuid.uuid4().hex[:8]}")
    return {
        "scope": {
            "deployment_id": str(scope["deployment_id"]),
            "resource_group": str(scope["resource_group"]),
        },
        "execution_id": exec_id,
        "node_id": str(node_id),
        "node_rank": int(node_rank),
        "node_count": node_count,
        "cpu_per_node": cpu_per_node,
        "accelerator_kind": kind,
        "accelerator_ids": accel_ids,
    }


# ---------------------------------------------------------------------------
# RayWorkerGroup
# ---------------------------------------------------------------------------

class WorkerStartupError(RuntimeError):
    """Fatal worker startup failure that must abort readiness polling immediately."""


def resolve_scheduler_leader(
    scheduler: Any,
    leader_id: str,
    fallback_epoch: int,
    *,
    strict: bool = False,
    lease_ttl_ms: int = DEFAULT_SCHEDULER_LEASE_TTL_MS,
) -> Tuple[str, int]:
    """Renew local leader lease when owned; optionally delegate to active cluster leader.

    When ``strict=True``, refuses to impersonate a foreign leader lease holder.
    """
    resolved_leader = str(leader_id)
    resolved_epoch = int(fallback_epoch or 1)
    if scheduler is None:
        return resolved_leader, resolved_epoch
    acquire = getattr(scheduler, "try_acquire_or_renew_leader", None)
    if callable(acquire):
        try:
            lease = acquire(resolved_leader, int(lease_ttl_ms))
            if isinstance(lease, dict) and lease.get("leader_id") and lease.get("epoch"):
                return str(lease["leader_id"]), max(resolved_epoch, int(lease["epoch"]))
        except Exception:
            pass
    current_fn = getattr(scheduler, "current_leader", None)
    if callable(current_fn):
        try:
            current = current_fn()
            if isinstance(current, dict) and current.get("leader_id") and current.get("epoch"):
                cur_id = str(current["leader_id"])
                cur_epoch = int(current["epoch"])
                if cur_id == resolved_leader:
                    return cur_id, max(resolved_epoch, cur_epoch)
                if strict:
                    raise RuntimeError(
                        f"Leader fencing rejected: expected '{resolved_leader}', active leader is '{cur_id}' (epoch={cur_epoch})"
                    )
                return cur_id, max(resolved_epoch, cur_epoch)
        except RuntimeError:
            if strict:
                raise
        except Exception:
            pass
    if strict:
        raise RuntimeError(f"Leader fencing rejected: '{resolved_leader}' does not hold active leader lease")
    return resolved_leader, resolved_epoch


class ProcessRoleHandle:
    """Ray-free handle for a managed Role subprocess."""

    def __init__(
        self,
        *,
        name: str,
        node_id: str,
        owner_token: str,
        popen: Optional[subprocess.Popen] = None,
        spec_file: Optional[Path] = None,
        ready_file: Optional[Path] = None,
    ) -> None:
        self.name = name
        self.node_id = node_id
        self._omni_deploy_owner = (node_id, owner_token)
        self._popen = popen
        self._spec_file = spec_file
        self._ready_file = ready_file
        self._omni_status_endpoint = None

    def is_alive(self) -> bool:
        if self._popen is None:
            return False
        return self._popen.poll() is None

    def is_ready(self) -> bool:
        if not self.is_alive():
            return False
        if self._ready_file is None:
            return True
        if not self._ready_file.exists():
            return False
        if self._omni_status_endpoint is None:
            self.get_status_endpoint()
        return True

    def get_status_endpoint(self) -> Optional[Tuple[str, int]]:
        if self._omni_status_endpoint is not None:
            return self._omni_status_endpoint
        if self._ready_file is None or not self._ready_file.exists():
            return None
        try:
            raw = self._ready_file.read_text(encoding="utf-8").strip()
            if raw.startswith("{"):
                data = json.loads(raw)
                ep = data.get("status_endpoint")
                if isinstance(ep, (list, tuple)) and len(ep) == 2 and ep[0] and ep[1]:
                    self._omni_status_endpoint = (str(ep[0]), int(ep[1]))
                    return self._omni_status_endpoint
        except Exception:
            pass
        return None

    def stop(self, timeout: float = DEFAULT_PROCESS_STOP_TIMEOUT_S) -> None:
        if self._popen is not None and self._popen.poll() is None:
            # First signal only the role_runner PID so it can execute
            # instance.stop()/shutdown() cleanly (deregister, drain in-flight
            # requests, stop SGLang/compute workers) before tearing down any
            # remaining children in the process group.
            try:
                self._popen.terminate()
            except Exception:
                try:
                    os.killpg(os.getpgid(self._popen.pid), signal.SIGTERM)
                except Exception:
                    pass
            try:
                self._popen.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._popen.pid), signal.SIGTERM)
                except Exception:
                    pass
                try:
                    self._popen.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            if self._popen.poll() is None:
                try:
                    os.killpg(os.getpgid(self._popen.pid), signal.SIGKILL)
                except Exception:
                    self._popen.kill()
                self._popen.wait(timeout=5.0)
            else:
                # Reap any lingering grandchildren in the process group after
                # role_runner has exited.
                try:
                    os.killpg(os.getpgid(self._popen.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except Exception:
                    pass
        if self._spec_file is not None:
            try:
                self._spec_file.unlink(missing_ok=True)
            except OSError:
                pass
        if self._ready_file is not None:
            try:
                self._ready_file.unlink(missing_ok=True)
            except OSError:
                pass

    def shutdown(self) -> None:
        self.stop()


class RemoteProcessRoleHandle:
    """Handle for a Role subprocess managed by a remote host's NodeAgent via ClusterScheduler."""

    def __init__(
        self,
        *,
        name: str,
        node_id: str,
        owner_token: str,
        process_id: str,
        scheduler: Any,
        leader_id: str,
        epoch: int,
        pid: Optional[int] = None,
        ready_redis_key: Optional[str] = None,
        redis_connection: Optional[str] = None,
        redis_host: Optional[str] = None,
        redis_port: Optional[int] = None,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
    ) -> None:
        self.name = name
        self.node_id = node_id
        self._omni_deploy_owner = (node_id, owner_token)
        self._node_id = node_id
        self._owner_token = owner_token
        self._process_id = process_id
        self._scheduler = scheduler
        self._leader_id = leader_id
        self._epoch = int(epoch)
        self._pid = pid
        self._stopped = False
        self._omni_status_endpoint = None
        self._ready_redis_key = ready_redis_key
        self._redis_connection = redis_connection
        self._redis_host = redis_host
        self._redis_port = int(redis_port) if redis_port is not None else None
        self._redis_db = int(redis_db)
        self._redis_password = redis_password
        self._ready_confirmed = False

    def is_alive(self) -> bool:
        if self._stopped:
            return False
        try:
            live = self._scheduler.live_nodes()
            if not any(str(n.get("node_id")) == self._node_id for n in live):
                return False
        except Exception:
            logger.debug(
                "Transient scheduler error checking role node %s liveness; deferring to direct health probes",
                self._node_id,
                exc_info=True,
            )
        getter = getattr(self._scheduler, "get_node_processes", None)
        if callable(getter):
            try:
                procs = getter(self._node_id) or []
                for rec in procs:
                    if str(rec.get("process_id")) == self._process_id:
                        return bool(rec.get("alive", True)) and bool(rec.get("healthy", True))
            except Exception:
                pass
        return True

    def is_ready(self) -> bool:
        if self._stopped:
            return False
        if self._ready_confirmed:
            return self.is_alive()
        if not self._ready_redis_key or (not self._redis_connection and not (self._redis_host and self._redis_port)):
            return self.is_alive()
        if not self.is_alive():
            raise WorkerStartupError(f"Remote node '{self._node_id}' is no longer live while waiting for role '{self.name}'")
        from omni_flow.utils.redis_management.deployment import connect_primary_client
        client = connect_primary_client(
            self._redis_connection,
            host=self._redis_host or "127.0.0.1",
            port=int(self._redis_port or 6379),
            db=self._redis_db,
            password=self._redis_password,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
        )
        try:
            raw = client.get(self._ready_redis_key)
        finally:
            client.close()
        if not raw:
            return False
        payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if payload.get("ready") is False:
            raise WorkerStartupError(
                f"Remote role '{self.name}' on node '{self._node_id}' failed during startup: {payload.get('error')}"
            )
        if payload.get("ready") is True:
            if payload.get("pid"):
                self._pid = int(payload["pid"])
            ep = payload.get("status_endpoint")
            if isinstance(ep, (list, tuple)) and len(ep) == 2 and ep[0] and ep[1]:
                self._omni_status_endpoint = (str(ep[0]), int(ep[1]))
            self._ready_confirmed = True
            return True
        return False

    def get_status_endpoint(self) -> Optional[Tuple[str, int]]:
        return self._omni_status_endpoint

    def stop(self, timeout: float = DEFAULT_PROCESS_STOP_TIMEOUT_S) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            live = self._scheduler.live_nodes()
            if not any(str(n.get("node_id")) == self._node_id for n in live):
                logger.warning(
                    "Skipping stop_process for role '%s' on dead node '%s'",
                    self._process_id,
                    self._node_id,
                )
                return
        except Exception:
            pass
        cmd_id = f"stop-role-{uuid.uuid4().hex[:12]}"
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
                "process_id": self._process_id,
                "owner_token": self._owner_token,
                "timeout_seconds": int(max(5, timeout)),
            },
        )
        deadline = time.monotonic() + max(5.0, float(timeout))
        while time.monotonic() < deadline:
            receipt = self._scheduler.get_receipt(cmd_id)
            if receipt is not None:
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


def _dispatch_remote_start_command(
    *,
    scheduler: Any,
    leader_id: str,
    epoch: int,
    node_id: str,
    process_id: str,
    allocation_id: str,
    role: str,
    layer: int,
    executable: str,
    args: List[str],
    env: Dict[str, str],
    accelerator_ids: List[int],
    timeout: float = 30.0,
) -> Dict[str, Any]:
    resolved_leader, resolved_epoch = resolve_scheduler_leader(
        scheduler, leader_id, int(epoch)
    )
    cmd_id = f"start-{role}-{uuid.uuid4().hex[:12]}"
    start_env = {str(k): str(v) for k, v in env.items()}
    start_env.setdefault("OMNI_FLOW_SUPERVISED_BY_MONITOR", "1")
    scheduler.dispatch_command(
        resolved_leader,
        resolved_epoch,
        node_id,
        {
            "kind": "start_process",
            "command_id": cmd_id,
            "epoch": resolved_epoch,
            "process_id": process_id,
            "allocation_id": allocation_id,
            "role": role,
            "layer": int(layer),
            "executable": executable,
            "args": list(args),
            "env": start_env,
            "accelerator_ids": [int(i) for i in accelerator_ids],
        },
    )
    deadline = time.monotonic() + max(5.0, float(timeout))
    while time.monotonic() < deadline:
        receipt = scheduler.get_receipt(cmd_id)
        if receipt is not None:
            if not receipt.get("ok"):
                raise RuntimeError(
                    f"Remote NodeAgent '{node_id}' failed to start '{process_id}': {receipt.get('error')}"
                )
            return receipt
        try:
            live = scheduler.live_nodes()
            if live is not None and not any(str(n.get("node_id")) == str(node_id) for n in live):
                raise RuntimeError(
                    f"Remote node '{node_id}' went offline while starting '{process_id}'"
                )
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.1)
    # Compensating stop in case NodeAgent processed start_process right at the
    # timeout boundary, preventing an untracked remote orphan holding GPUs.
    try:
        stop_cmd_id = f"stop-timeout-{role}-{uuid.uuid4().hex[:10]}"
        scheduler.dispatch_command(
            resolved_leader,
            resolved_epoch,
            node_id,
            {
                "kind": "stop_process",
                "command_id": stop_cmd_id,
                "epoch": resolved_epoch,
                "process_id": process_id,
                "owner_token": str(start_env.get("OMNI_FLOW_DEPLOY_PROCESS_OWNER", "")),
                "timeout_seconds": int(DEFAULT_NODE_AGENT_STOP_TIMEOUT_S),
            },
        )
    except Exception:
        pass
    raise TimeoutError(
        f"Timed out waiting for NodeAgent '{node_id}' receipt for '{process_id}' ({timeout}s)"
    )


class RayWorkerGroup(WorkerGroup):
    """
    管理一组 Ray Actor（一个 role 的一个 replica）。

    v2: bundle 切片由 launch.py 通过 role_config['_bundle_slices'] 注入。
    每个 replica 占用 _bundle_slices[replica_idx] 列出的 bundle 索引；
    actor 落到这些 bundle 上，CUDA_VISIBLE_DEVICES 取自对应 NodeBundle.local_accelerator_ids。

    - 注入 OMNI_FLOW_MASTER_ADDR/PORT、OMNI_FLOW_NODE_RANK、OMNI_FLOW_NODE_WORLD_SIZE
      及加速卡可见性环境变量（CUDA_VISIBLE_DEVICES / ASCEND_VISIBLE_DEVICES 等）
    - 支持通过 extra_env_vars 传入 MM 发现所需环境变量
    """

    def __init__(
        self,
        role_name: str,
        role_config: Dict[str, Any],
        pg_info: PlacementGroupInfo,
        worker_class: ClassWithInitArgs,
        replica_idx: int = 0,
        group_name: Optional[str] = None,
        group_replica_idx: int = 0,
        extra_env_vars: Optional[Dict[str, str]] = None,
        mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
    ):
        super().__init__()
        self.role_name = role_name
        self.role_config = role_config
        self.pg_info = pg_info
        self.worker_class = worker_class
        self.replica_idx = replica_idx
        self.group_name = group_name
        self.group_replica_idx = group_replica_idx
        self.extra_env_vars = extra_env_vars or {}
        # bundle_index -> 该节点 MM 的发现 env（__OMNI_FLOW_MM_NAME__/PORT/IPC_PATH__/ACTOR_NAME__）。
        # 每节点一个 MM，actor 按落点 bundle 取对应节点的 MM，保证 IPC 同机可达。
        self.mm_env_by_bundle = mm_env_by_bundle or {}

        # v2: launch._launch_one_role 注入 _bundle_slices / _bundle_local_ids / _layer
        slices = role_config.get('_bundle_slices')
        local_ids_per_bundle = role_config.get('_bundle_local_ids')
        if slices is None or local_ids_per_bundle is None:
            raise ValueError(
                f"role '{role_name}' missing '_bundle_slices'/'_bundle_local_ids' in role_config; "
                "RayWorkerGroup 必须由 launch._launch_one_role 调用，由其注入 bundle 切片。"
            )
        if replica_idx >= len(slices):
            raise ValueError(
                f"role '{role_name}' replica_idx={replica_idx} 超出 _bundle_slices "
                f"长度 {len(slices)}"
            )
        self.bundle_indices: List[int] = list(slices[replica_idx])
        self.bundle_local_ids: List[List[int]] = [
            list(ids) for ids in local_ids_per_bundle[replica_idx]
        ]
        if len(self.bundle_local_ids) != len(self.bundle_indices):
            raise ValueError(
                f"role '{role_name}' replica={replica_idx}: _bundle_local_ids 长度 "
                f"{len(self.bundle_local_ids)} 与 _bundle_slices 长度 "
                f"{len(self.bundle_indices)} 不一致"
            )
        self.layer: int = role_config.get('_layer', 0)

        logger.info(
            f"Init RayWorkerGroup role='{role_name}' replica={replica_idx} "
            f"layer={self.layer} bundles={self.bundle_indices}"
        )
        try:
            self._init_workers()
        except Exception:
            # 构造函数抛出后调用方拿不到 RayWorkerGroup 对象，必须在本层清理
            # 已创建的部分 actor，避免半启动资源逃出事务回滚。
            self.shutdown()
            raise
        logger.info(f"Created {len(self._workers)} actor(s) for role='{role_name}' replica={replica_idx}")

    # ------------------------------------------------------------------
    def _fetch_master_addr_port(self, bundle_index: int) -> None:
        if self._master_addr is None:
            self._master_addr, self._master_port = fetch_master_addr_port(
                self.pg_info, bundle_index
            )

    def _init_workers(self) -> None:
        world_size = len(self.bundle_indices)

        for node_idx, bundle_idx in enumerate(self.bundle_indices):
            if node_idx == 0:
                self._fetch_master_addr_port(bundle_idx)

            actor_name, log_file = build_role_actor_identity(
                group_name=self.group_name,
                group_replica_idx=self.group_replica_idx,
                role_name=self.role_name,
                master_addr=self._master_addr,
                master_port=self._master_port,
                replica_idx=self.replica_idx,
                node_idx=node_idx,
            )

            offsets = list(self.bundle_local_ids[node_idx])
            env_vars = build_bundle_env(
                pg_info=self.pg_info,
                bundle_idx=bundle_idx,
                local_offsets=offsets,
                role_name=self.role_name,
                master_addr=self._master_addr,
                master_port=self._master_port,
                node_rank=node_idx,
                world_size=world_size,
                actor_name=actor_name,
                log_file=log_file,
                mm_env_by_bundle=self.mm_env_by_bundle,
            )
            conversion_scope = self.role_config.get('_conversion_scope')
            if isinstance(conversion_scope, dict) and conversion_scope.get('deployment_id') and conversion_scope.get('resource_group'):
                bundle = _bundle_by_index(self.pg_info, bundle_idx)
                available = sorted(bundle.local_accelerator_ids)
                phys_ids = [available[i] for i in offsets] if offsets else []
                res_spec = self.role_config.get('resource') or {}
                cpu_cores = float(res_spec.get('cpu', 0) or 0)
                binding = build_resource_placement_binding(
                    conversion_scope,
                    node_id=bundle.node_id,
                    accelerator_kind=self.pg_info.accelerator_kind,
                    physical_device_ids=phys_ids,
                    cpu_microcores=int(round(cpu_cores * 1_000_000)) if cpu_cores > 0 else (0 if phys_ids else 1_000_000),
                    execution_group_id=f"{self.role_name}:replica:{self.group_name}_{self.group_replica_idx}_{self.replica_idx}",
                    execution_members=world_size,
                    node_rank=node_idx,
                )
                env_vars["OMNI_FLOW_RESOURCE_PLACEMENT_JSON"] = json.dumps(binding)

            # 每个节点的分布式参数各不相同，在创建 actor 时动态传入构造函数
            accel_env = _ACCEL_ENV.get(self.pg_info.accelerator_kind, 'CUDA_VISIBLE_DEVICES')
            node_init_kwargs: Dict[str, Any] = {
                'master_addr':         self._master_addr,
                'master_port':         int(self._master_port),
                'node_rank':           node_idx,
                'node_world_size':     world_size,
                'node_num_accelerators': int(env_vars.get(ENV_NODE_NUM_ACCELERATORS, '0')),
            }

            affinity_key = (
                f"role:{self.role_name}:{self.replica_idx}:{bundle_idx}"
            )
            bundle_affinity_plan = (
                self.role_config.get('_cpu_affinity_plan', {}).get(bundle_idx, {})
            )
            auto_affinity_plan = dict(bundle_affinity_plan.get(affinity_key) or {})
            auto_affinity_plan['set_omp_num_threads'] = bool(
                self.role_config.get('_cpu_affinity_set_omp', True)
            )

            actor = self._create_actor(
                actor_name, bundle_idx, env_vars, node_init_kwargs,
                auto_affinity_plan=auto_affinity_plan,
            )
            self._workers.append(actor)
            logger.info(f"  Actor '{actor_name}' bundle={bundle_idx} layer={self.layer} "
                        f"{ENV_NODE_RANK}={node_idx} {ENV_NODE_WORLD_SIZE}={world_size} "
                        f"{ENV_NODE_NUM_ACCELERATORS}={node_init_kwargs['node_num_accelerators']} "
                        f"{accel_env}={env_vars.get(accel_env, 'N/A')}")

    def _create_actor(self, actor_name: str, bundle_index: int, env_vars: Dict[str, str],
                       node_init_kwargs: Optional[Dict[str, Any]] = None,
                       auto_affinity_plan: Optional[Dict[str, Any]] = None) -> Any:
        native()
        opts: Dict[str, Any] = {
            'name': actor_name,
            'runtime_env': {'env_vars': {}},
        }

        # 继承 role 级 ray_actor_options
        extra = self.role_config.get('ray_actor_options') or {}
        if extra.get('inherit_driver_env'):
            logger.warning(
                "role '%s' uses inherit_driver_env; sensitive credential-like keys are filtered",
                self.role_name,
            )
            opts['runtime_env']['env_vars'].update(_safe_driver_env())
        if 'env_vars' in extra:
            opts['runtime_env']['env_vars'].update(extra['env_vars'])
        if 'runtime_env' in extra:
            for k, v in extra['runtime_env'].items():
                if k != 'env_vars':
                    opts['runtime_env'][k] = v

        opts['runtime_env']['env_vars'].update(env_vars)
        if self.extra_env_vars:
            opts['runtime_env']['env_vars'].update(self.extra_env_vars)

        # 合并节点级构造参数（如 master_addr/port、node_rank 等），
        # 每个节点值不同，在此处动态追加，覆盖 worker_class.kwargs 中的同名占位值
        apply_worker_interpreter(self.worker_class.cls, opts['runtime_env'], os.environ)
        deployment_by_replica = self.role_config.get('_deployment_by_replica')
        if isinstance(deployment_by_replica, dict) and self.replica_idx in deployment_by_replica:
            deployment = deployment_by_replica[self.replica_idx]
        else:
            deployment = self.role_config.get('_deployment')
        member = (
            f'{self.role_name}/{self.replica_idx}/{env_vars[ENV_NODE_RANK]}'
            if deployment is not None else None
        )
        # 必须在合并 role/runtime/extra env 后注入自动值：显式的非空值优先，
        # 但 ${VAR} 展开形成的空字符串不应屏蔽自动规划。
        token = finalize_role_actor_env(
            opts['runtime_env']['env_vars'],
            component=f"role:{self.role_name}",
            auto_affinity_plan=auto_affinity_plan,
            deployment=deployment,
            member=member,
        )
        merged_kwargs = dict(self.worker_class.kwargs)
        if node_init_kwargs:
            merged_kwargs.update(node_init_kwargs)
        cls = self.worker_class.cls
        class_path = f"{cls.__module__}:{cls.__qualname__}"
        spec_payload = json.dumps(
            {
                "class_path": class_path,
                "args": list(self.worker_class.args),
                "kwargs": merged_kwargs,
            },
            default=str,
        )
        py_exec = opts['runtime_env'].get('py_executable') or sys.executable
        bundle = _bundle_by_index(self.pg_info, bundle_index)
        node_id = bundle.node_id
        is_remote = bool(
            self.pg_info.scheduler is not None
            and self.pg_info.local_node_id
            and node_id != self.pg_info.local_node_id
        )
        raw_sv = str(opts['runtime_env']['env_vars'].get("OMNI_FLOW_SERVICE_VERSION") or "").strip()
        role_service_version = int(raw_sv) if raw_sv.isdigit() and int(raw_sv) >= 1 else None
        from omni_flow.deploy.launch.versioning import role_ready_redis_key
        if is_remote:
            from omni_flow.deploy.launch.role_runner import (
                ROLE_READY_REDIS_KEY_ENV,
                ROLE_SPEC_B64_ENV,
            )
            remote_env = dict(opts['runtime_env']['env_vars'])
            remote_env[ROLE_SPEC_B64_ENV] = base64.b64encode(spec_payload.encode("utf-8")).decode("ascii")
            ready_redis_key = role_ready_redis_key(f"{actor_name}:{token[:12]}", role_service_version)
            remote_env[ROLE_READY_REDIS_KEY_ENV] = ready_redis_key
            remote_env["OMNI_FLOW_ROLE_NODE_ID"] = str(node_id)
            offsets = list(self.bundle_local_ids[self.bundle_indices.index(bundle_index)])
            phys_ids = [
                bundle.local_accelerator_ids[idx]
                for idx in offsets
                if 0 <= idx < len(bundle.local_accelerator_ids)
            ]
            epoch = int(self.pg_info.leader_epoch or 1)
            leader_id = str(self.pg_info.leader_id or self.pg_info.local_node_id)
            receipt = _dispatch_remote_start_command(
                scheduler=self.pg_info.scheduler,
                leader_id=leader_id,
                epoch=epoch,
                node_id=node_id,
                process_id=actor_name,
                allocation_id=str(self.pg_info.allocation_id or self.pg_info.pg),
                role=self.role_name,
                layer=int(self.layer),
                executable=py_exec,
                args=["-m", "omni_flow.deploy.launch.role_runner", "--spec-env"],
                env=remote_env,
                accelerator_ids=phys_ids,
            )
            actor = RemoteProcessRoleHandle(
                name=actor_name,
                node_id=node_id,
                owner_token=token,
                process_id=actor_name,
                scheduler=self.pg_info.scheduler,
                leader_id=leader_id,
                epoch=epoch,
                pid=receipt.get("pid"),
                ready_redis_key=ready_redis_key,
                redis_connection=remote_env.get("OMNI_FLOW_REDIS_CONNECTION"),
                redis_host=merged_kwargs.get("redis_host"),
                redis_port=merged_kwargs.get("redis_port"),
                redis_db=int(merged_kwargs.get("redis_db", 0) or 0),
                redis_password=merged_kwargs.get("redis_password"),
            )
        else:
            from omni_flow.deploy.launch.role_runner import (
                ROLE_READY_REDIS_KEY_ENV,
            )
            spec_fd, spec_raw = tempfile.mkstemp(prefix=f"omni-role-{self.role_name}-", suffix=".json")
            os.close(spec_fd)
            spec_path = Path(spec_raw)
            spec_path.write_text(spec_payload, encoding="utf-8")
            ready_path = Path(f"{spec_raw}.ready")
            try:
                ready_path.unlink(missing_ok=True)
            except OSError:
                pass
            proc_env = _safe_driver_env()
            proc_env.update(opts['runtime_env']['env_vars'])
            proc_env["OMNI_FLOW_ROLE_READY_FILE"] = str(ready_path)
            proc_env[ROLE_READY_REDIS_KEY_ENV] = role_ready_redis_key(
                f"{actor_name}:{token[:12]}", role_service_version
            )
            proc_env["OMNI_FLOW_ROLE_NODE_ID"] = str(node_id)
            popen = subprocess.Popen(
                [py_exec, "-m", "omni_flow.deploy.launch.role_runner", str(spec_path)],
                env=proc_env,
                start_new_session=True,
            )
            actor = ProcessRoleHandle(
                name=actor_name,
                node_id=node_id,
                owner_token=token,
                popen=popen,
                spec_file=spec_path,
                ready_file=ready_path,
            )
        bind_owner(actor, node_id, token)
        inventory = self.role_config.get('_actor_inventory')
        if inventory is not None:
            inventory.append(actor)
        return actor

    # ------------------------------------------------------------------
    @staticmethod
    def extract_ray_actor_state(state: Any) -> Optional[str]:
        """Normalize Ray GCS ``actors(actor_id=...)`` responses across Ray versions."""
        if not isinstance(state, dict) or not state:
            return None
        direct = state.get("State")
        if isinstance(direct, str):
            return direct
        for entry in state.values():
            if isinstance(entry, dict) and isinstance(entry.get("State"), str):
                return entry["State"]
        return None

    def _is_worker_alive(self, worker) -> bool:
        """检查托管进程是否存活（无 Ray 依赖）。"""
        checker = getattr(worker, "is_alive", None)
        if callable(checker):
            try:
                alive = bool(checker())
            except Exception:
                return False
            if alive:
                self._capture_status_endpoint(worker)
            return alive
        return False

    @staticmethod
    def _capture_status_endpoint(worker) -> None:
        """Cache the role's non-blocking ZMQ ``/_role_status_`` endpoint on its actor handle."""
        if getattr(worker, "_omni_status_endpoint", None) is not None:
            return
        getter = getattr(worker, "get_status_endpoint", None)
        if not callable(getter):
            return
        try:
            endpoint = getter()
        except Exception:
            return
        if isinstance(endpoint, (tuple, list)) and len(endpoint) == 2 and endpoint[0] and endpoint[1]:
            try:
                worker._omni_status_endpoint = (str(endpoint[0]), int(endpoint[1]))
            except Exception:
                pass

    def get_workers(self) -> List[Any]:
        return self._workers

    def get_master_addr(self) -> Optional[str]:
        return self._master_addr

    def get_master_port(self) -> Optional[str]:
        return self._master_port

    def shutdown(self) -> None:
        for w in self._workers:
            try:
                stop = getattr(w, "stop", None) or getattr(w, "shutdown", None)
                if callable(stop):
                    stop()
            except Exception:
                pass
        self._workers.clear()
        _release_master_port(self._master_port)
