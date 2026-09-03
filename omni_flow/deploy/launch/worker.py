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
import socket
import threading
import time
import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

from omni_flow.deploy.launch.config import AcceleratorKind
from omni_flow.utils import logging

logger = logging.getLogger('omni_flow.launch.worker')


def _driver_storage_env() -> Dict[str, str]:
    """Return run-scoped storage variables that Ray must not inherit implicitly."""
    names = ("OMNI_FLOW_SHM_PREFIX",)
    return {
        name: value
        for name in names
        if (value := os.environ.get(name, "").strip())
    }


_CPU_AFFINITY_ENV = 'OMNI_FLOW_CPU_AFFINITY'
_OMP_THREAD_ENVS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)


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
    if not auto_plan:
        return

    affinity = str(auto_plan.get('affinity') or '').strip()
    if not affinity:
        return
    if not str(env_vars.get(_CPU_AFFINITY_ENV) or '').strip():
        env_vars[_CPU_AFFINITY_ENV] = affinity

    if not auto_plan.get('set_omp_num_threads', True):
        return
    physical_cores = int(auto_plan.get('physical_cores') or 0)
    if physical_cores <= 0:
        return
    for env_name in _OMP_THREAD_ENVS:
        if not str(env_vars.get(env_name) or '').strip():
            env_vars[env_name] = str(physical_cores)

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
    """已创建的 Placement group 信息。"""
    pg: PlacementGroup
    bundles: List[NodeBundle]
    num_nodes: int          # PG bundle 数；是否=物理节点数取决于调度策略（STRICT_SPREAD 才保证）
    accelerators_per_node: int
    accelerator_kind: AcceleratorKind = AcceleratorKind.GPU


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

    def block_until_all_workers_alive(self, timeout: int = 300) -> None:
        if not self._workers:
            return  # 0 个 worker（如 CPU 角色未配置 placement）跳过检查
        start = time.time()
        while time.time() - start < timeout:
            if all(self._is_worker_alive(w) for w in self._workers):
                return
            time.sleep(1)
        alive = sum(self._is_worker_alive(w) for w in self._workers)
        raise TimeoutError(
            f"Workers not alive within {timeout}s. Alive: {alive}/{len(self._workers)}"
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

@ray.remote
def _get_master_addr_port(excluded_ports: Tuple[int, ...] = ()) -> Tuple[str, str]:
    addr = ray.util.get_node_ip_address().strip("[]")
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


# ---------------------------------------------------------------------------
# RayWorkerGroup
# ---------------------------------------------------------------------------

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
            def fetch(excluded_ports):
                return ray.get(
                    _get_master_addr_port.options(
                        num_cpus=0,
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=self.pg_info.pg,
                            placement_group_bundle_index=bundle_index,
                        ),
                    ).remote(excluded_ports)
                )

            self._master_addr, self._master_port = _claim_master_addr_port(
                fetch
            )

    def _init_workers(self) -> None:
        world_size = len(self.bundle_indices)

        for node_idx, bundle_idx in enumerate(self.bundle_indices):
            if node_idx == 0:
                self._fetch_master_addr_port(bundle_idx)

            # 构造 actor name
            parts = []
            if self.group_name:
                parts += [f"group_{self.group_name}", f"grp_replica_{self.group_replica_idx}"]
            parts += [
                f"role_{self.role_name}",
                f"ip_{self._master_addr}",
                f"port_{self._master_port}",
                f"replica_{self.replica_idx}",
                f"node_{node_idx}",
            ]
            actor_name = "_".join(parts)

            # 每个 actor 独立的日志文件路径
            log_dir = os.environ.get("OMNI_FLOW_LOG_DIR") or (
                f"/tmp/omni-flow/user-{os.getuid()}/roles"
            )
            log_file = f"{log_dir}/{self.role_name}_replica{self.replica_idx}_rank{node_idx}.log"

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
                f"role:{self.role_name}:{self.replica_idx}:{node_idx}"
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
        opts: Dict[str, Any] = {
            'num_cpus': 0,
            'scheduling_strategy': PlacementGroupSchedulingStrategy(
                placement_group=self.pg_info.pg,
                placement_group_bundle_index=bundle_index,
            ),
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

        # 必须在合并 role/runtime/extra env 后注入自动值：显式的非空值优先，
        # 但 ${VAR} 展开形成的空字符串不应屏蔽自动规划。
        _inject_auto_cpu_affinity_env(
            opts['runtime_env']['env_vars'], auto_affinity_plan,
            component=f"role:{self.role_name}",
        )

        # 将 driver 的 PYTHONPATH 透传到 actor，使 actor 进程能找到
        # fluentllm/python、sglang/python 等项目内子包路径。
        # （不使用 inherit_driver_env，避免污染 Ray 隔离的运行时环境）
        driver_pythonpath = os.environ.get('PYTHONPATH', '')
        if driver_pythonpath:
            actor_pythonpath = opts['runtime_env']['env_vars'].get('PYTHONPATH', '')
            if actor_pythonpath:
                merged = f"{driver_pythonpath}{os.pathsep}{actor_pythonpath}"
            else:
                merged = driver_pythonpath
            opts['runtime_env']['env_vars']['PYTHONPATH'] = merged

        # 合并节点级构造参数（如 master_addr/port、node_rank 等），
        # 每个节点值不同，在此处动态追加，覆盖 worker_class.kwargs 中的同名占位值
        merged_kwargs = dict(self.worker_class.kwargs)
        if node_init_kwargs:
            merged_kwargs.update(node_init_kwargs)
        return ray.remote(self.worker_class.cls).options(**opts).remote(
            *self.worker_class.args, **merged_kwargs
        )

    # ------------------------------------------------------------------
    def _is_worker_alive(self, worker) -> bool:
        """检查 Actor 是否存活，不依赖 Ray Dashboard。

        优先调用 actor.is_alive()；若方法不存在则 fallback 到
        ray.get_actor(name) 查询 GCS（需 actor 有 name）；
        最终 fallback：尝试任意 remote 调用，能排队即视为存活。
        """
        try:
            ray.get(worker.is_alive.remote(), timeout=5)
            return True
        except ray.exceptions.RayActorError:
            # Actor 已死亡
            return False
        except AttributeError:
            # Actor 没有 is_alive 方法，尝试通过 GCS 查 named actor
            pass
        except Exception:
            return False

        # fallback: 检查 actor handle 是否仍可引用（无 Dashboard 依赖）
        try:
            state = ray._private.state.actors(actor_id=worker._actor_id.hex())
            if state:
                return list(state.values())[0].get("State") == "ALIVE"
        except Exception:
            pass
        return False

    def get_workers(self) -> List[Any]:
        return self._workers

    def get_master_addr(self) -> Optional[str]:
        return self._master_addr

    def get_master_port(self) -> Optional[str]:
        return self._master_port

    def shutdown(self) -> None:
        for w in self._workers:
            try:
                ray.kill(w)
            except Exception:
                pass
        self._workers.clear()
