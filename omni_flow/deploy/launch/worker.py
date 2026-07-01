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
import time
import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

from omni_flow.deploy.launch.config import AcceleratorKind
from omni_flow.utils import logging

logger = logging.getLogger('omni_flow.launch.worker')


# ---------------------------------------------------------------------------
# Accelerator env-var mappings
# ---------------------------------------------------------------------------

_ACCEL_ENV = {
    AcceleratorKind.GPU: 'CUDA_VISIBLE_DEVICES',
    AcceleratorKind.NPU: 'ASCEND_VISIBLE_DEVICES',
    AcceleratorKind.TPU: 'TPU_VISIBLE_CHIPS',
}
_ACCEL_NOSET = {
    AcceleratorKind.GPU: 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES',
    AcceleratorKind.NPU: 'RAY_EXPERIMENTAL_NOSET_ASCEND_VISIBLE_DEVICES',
    AcceleratorKind.TPU: 'RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS',
}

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

@ray.remote
def _get_master_addr_port() -> Tuple[str, str]:
    addr = ray.util.get_node_ip_address().strip("[]")
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    return addr, str(port)


def _bundle_by_index(pg_info: PlacementGroupInfo, bundle_idx: int) -> NodeBundle:
    """从 PG 信息中按 bundle_index 取 NodeBundle。"""
    for b in pg_info.bundles:
        if b.bundle_index == bundle_idx:
            return b
    raise ValueError(f"bundle_index {bundle_idx} not found in PG (have "
                     f"{[b.bundle_index for b in pg_info.bundles]})")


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
        self._init_workers()
        logger.info(f"Created {len(self._workers)} actor(s) for role='{role_name}' replica={replica_idx}")

    # ------------------------------------------------------------------
    def _fetch_master_addr_port(self, bundle_index: int) -> None:
        if self._master_addr is None:
            self._master_addr, self._master_port = ray.get(
                _get_master_addr_port.options(
                    num_cpus=0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=self.pg_info.pg,
                        placement_group_bundle_index=bundle_index,
                    ),
                ).remote()
            )

    def _init_workers(self) -> None:
        accel_env = _ACCEL_ENV.get(self.pg_info.accelerator_kind, 'CUDA_VISIBLE_DEVICES')
        noset_flag = _ACCEL_NOSET.get(self.pg_info.accelerator_kind, 'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES')

        world_size = len(self.bundle_indices)

        for node_idx, bundle_idx in enumerate(self.bundle_indices):
            bundle = _bundle_by_index(self.pg_info, bundle_idx)
            # local_ids 是 config.py 计算的 bundle 内 0-based offset（如 [0]、[1]、[0,1]）。
            # bundle.local_accelerator_ids 是 Ray 探测到的物理卡号（如 [1]、[2,3]）。
            # 两者语义不同：用 offset 索引物理卡列表，得到本 role 实际使用的物理卡号。
            offsets = list(self.bundle_local_ids[node_idx])
            available = sorted(bundle.local_accelerator_ids)
            if offsets and max(offsets) >= len(available):
                raise ValueError(
                    f"role '{self.role_name}' replica={self.replica_idx} bundle={bundle_idx}: "
                    f"local_ids offset {offsets} 超出 bundle 可用卡数 {len(available)} "
                    f"(physical={available})"
                )
            # 将 offset 映射为实际物理卡号，用于设置 CUDA_VISIBLE_DEVICES
            local_ids = [available[i] for i in offsets] if offsets else []

            # MM 进程的 CUDA_VISIBLE_DEVICES 是本节点 PG 所有 bundle 物理卡的并集
            # 排序去重（见 launch.launch_mm_actor）；MM 内部 gpu_id 0..N-1 对应这个
            # 排序列表的索引（memory_manager.py 按 enumerate(hbm_capacities) 分配）。
            # 本 actor 的 OWNED_DEVICE_KEYS 需用 MM 视角的 ordinal——即 local_ids
            # 中每张物理卡在 mm_node_physical_ids 排序列表里的 index。这样不同 bundle
            # 的 worker（GPU0、GPU1）各自映射到 "device:0" / "device:1"，KV cache pool
            # 落到不同物理 GPU 上而非共享同一张卡。
            mm_node_physical_ids: List[int] = []
            for b in self.pg_info.bundles:
                if b.node_id == bundle.node_id:
                    mm_node_physical_ids.extend(b.local_accelerator_ids)
            mm_node_physical_ids = sorted(set(mm_node_physical_ids))
            mm_phys_to_ord = {phys: i for i, phys in enumerate(mm_node_physical_ids)}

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
            log_dir = f"/tmp/omni-flow/user-{os.getuid()}/roles"
            log_file = f"{log_dir}/{self.role_name}_replica{self.replica_idx}_rank{node_idx}.log"

            env_vars: Dict[str, str] = {
                ENV_MASTER_ADDR:          self._master_addr,
                ENV_MASTER_PORT:          str(self._master_port),
                ENV_NODE_RANK:            str(node_idx),
                ENV_NODE_WORLD_SIZE:      str(world_size),
                ENV_NODE_NUM_ACCELERATORS: str(len(local_ids)),
                ENV_ACTOR_NAME:           actor_name,
                noset_flag:               "1",
                ENV_LOG_FILE:             log_file,
            }
            if local_ids:
                env_vars[accel_env] = ','.join(map(str, local_ids))
                # MM 视角下本 actor 拥有的 device_key（与 memory_manager.get_device_key 对齐）。
                # MM 进程的 CUDA_VISIBLE_DEVICES 是本节点 PG 所有 bundle 物理卡的并集
                # （排序去重），其内部 gpu_id 0..N-1 对应 mm_node_physical_ids 的索引。
                # 用 local_ids 中每张物理卡在该列表里的 index 作为 OWNED_DEVICE_KEYS，
                # 使不同 bundle 的 worker（如 llm/llm_prefill）各自映射到不同的
                # "device:N"，KV cache pool 落在不同 GPU 上。
                env_vars[ENV_NODE_OWNED_DEVICE_KEYS] = ','.join(
                    f"device:{mm_phys_to_ord[p]}" for p in local_ids
                )

            # 注入本 actor 落点节点（bundle）对应的 MM 发现 env：
            # 每节点一个 MM，node-N 的 actor 必须连 node-N 的 MM（IPC 同机通道）。
            mm_env = self.mm_env_by_bundle.get(bundle_idx)
            if mm_env:
                env_vars.update(mm_env)

            # 每个节点的分布式参数各不相同，在创建 actor 时动态传入构造函数
            node_init_kwargs: Dict[str, Any] = {
                'master_addr':         self._master_addr,
                'master_port':         int(self._master_port),
                'node_rank':           node_idx,
                'node_world_size':     world_size,
                'node_num_accelerators': len(local_ids),
            }

            actor = self._create_actor(actor_name, bundle_idx, env_vars, node_init_kwargs)
            self._workers.append(actor)
            logger.info(f"  Actor '{actor_name}' bundle={bundle_idx} layer={self.layer} "
                        f"{ENV_NODE_RANK}={node_idx} {ENV_NODE_WORLD_SIZE}={world_size} "
                        f"{ENV_NODE_NUM_ACCELERATORS}={len(local_ids)} "
                        f"{accel_env}={env_vars.get(accel_env, 'N/A')}")

    def _create_actor(self, actor_name: str, bundle_index: int, env_vars: Dict[str, str],
                       node_init_kwargs: Optional[Dict[str, Any]] = None) -> Any:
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
            opts['runtime_env']['env_vars'].update(os.environ.copy())
        if 'env_vars' in extra:
            opts['runtime_env']['env_vars'].update(extra['env_vars'])
        if 'runtime_env' in extra:
            for k, v in extra['runtime_env'].items():
                if k != 'env_vars':
                    opts['runtime_env'][k] = v

        opts['runtime_env']['env_vars'].update(env_vars)
        if self.extra_env_vars:
            opts['runtime_env']['env_vars'].update(self.extra_env_vars)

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
