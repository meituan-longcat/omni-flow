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
import os
import sys
import threading
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import ray
import json
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from omni_flow.deploy.launch.config import (
    AcceleratorKind, parse_resource_config, sort_groups_by_label_selector,
)
from omni_flow.deploy.launch.worker import (
    ClassWithInitArgs, RayWorkerGroup, NodeBundle, PlacementGroupInfo,
)
from omni_flow.deploy.launch.kv_barrier_planner import (
    ENV_KV_BARRIERS, ENV_KV_SYNC_EXPECTED_AUTO, RoleBarrierAssignment,
    mm_bundle_groups_from_mm_by_node, plan_kv_barriers, plan_kv_sync_expected,
)
from omni_flow.control_flow.graph.graph_parser import extract_role_flags, extract_role_flags_multi
from omni_flow.control_flow.roles.role import RoleImpl as Role
from omni_flow.data_flow.memory_manager_client import get_mm_name
from omni_flow.utils import logging
from omni_flow.utils.config_utils import replace_yaml_with_envs, deep_merge_dicts

logger = logging.getLogger('omni_flow.launch')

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

def _print_cluster_info() -> None:
    try:
        nodes = ray.nodes()
        alive = [n for n in nodes if n.get('Alive')]
        logger.info(f"RAY CLUSTER: {len(nodes)} nodes ({len(alive)} alive)")
        for i, n in enumerate(alive):
            res = n.get('Resources', {})
            accel = res.get('GPU', 0) or res.get('NPU', 0) or res.get('TPU', 0)
            logger.info(f"  Node {i+1}: {n.get('NodeManagerAddress')} "
                        f"GPU={accel} CPU={res.get('CPU', 0)}")
    except Exception as e:
        logger.error(f"Failed to get cluster info: {e}")


def _precheck_cluster_capacity(
    group: Dict[str, Any],
    strategy: str,
    ray_nodes: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """申请 PG 前预检集群容量，不足直接硬报错（替代 300s PG ready 超时）。

    校验（GPU/NPU/TPU 工作负载）：
      - 集群可见加速卡总数 >= 需求总数（num_nodes * acc_per_node）；
      - 单节点 >= acc_per_node 的「合格节点」数 >= num_nodes（保证按 bundle 粒度放得下）。
        对 PACK/STRICT_PACK 这一项偏保守（实际可能多 bundle 同机），但「放得下」是必要条件，
        合格节点数足够即可通过；不足才报���。

    纯 CPU group（acc_per_node==0）跳过加速卡校验。
    ray_nodes 可注入用于测试；默认调用 ray.nodes()。

    Raises:
        RuntimeError: 容量不足，附带「需求 vs 实际」对比。
    """
    layout = group['_layout']
    need_nodes        = layout['num_nodes']
    need_acc_per_node = layout['acc_per_node']
    group_name        = group.get('name', 'unnamed')

    if need_acc_per_node <= 0:
        return  # 纯 CPU：不校验加速卡

    kind_str = group.get('accelerator_kind', 'GPU')
    kind = kind_str.value if isinstance(kind_str, AcceleratorKind) else str(kind_str)

    nodes = ray_nodes if ray_nodes is not None else ray.nodes()
    alive = [n for n in nodes if n.get('Alive')]
    per_node_acc = [float(n.get('Resources', {}).get(kind, 0) or 0) for n in alive]
    total_acc = sum(per_node_acc)
    need_total = need_nodes * need_acc_per_node
    qualified = sum(1 for a in per_node_acc if a >= need_acc_per_node)

    if total_acc < need_total:
        raise RuntimeError(
            f"group '{group_name}' 容量不足：需 {need_total} {kind} "
            f"({need_nodes} 节点 × {need_acc_per_node} 卡)，"
            f"集群仅 {int(total_acc)} {kind} 可用（{len(alive)} 个 alive 节点）。"
            f"请扩容或下调 yaml 资源。"
        )
    if qualified < need_nodes and strategy in ("STRICT_SPREAD", "SPREAD"):
        # SPREAD（含软）/ STRICT_SPREAD 期望 bundle 分散到不同节点，
        # 若合格节点数不足 num_nodes，SPREAD 会回退同机（不报错），
        # 但 STRICT_SPREAD 一定失败，这里都拦下提示。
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
    if strategy == "STRICT_SPREAD" and len(alive) < need_nodes:
        raise RuntimeError(
            f"group '{group_name}' STRICT_SPREAD 需 {need_nodes} 个独立节点，"
            f"集群仅 {len(alive)} 个 alive 节点。"
        )


# ---------------------------------------------------------------------------
# Placement group
# ---------------------------------------------------------------------------

@ray.remote
def _probe_gpu_ids() -> Tuple[List[str], str]:
    """在 PG bundle 内运行的探测函数。

    Returns:
        (gpu_ids, ray_node_id) — Ray 分配的物理 GPU ID 列表，以及该 bundle
        实际落在的 ray node_id（hex 字符串）。用 ray node_id 而不是 bundle 编号
        来标识物理节点：PACK 策略下多个 bundle 可能落在同一物理节点上，
        如果用 bundle 编号当 node_id，会把同一物理节点上的 bundle 误判为
        分布在不同节点，导致 MM 计算的 CUDA_VISIBLE_DEVICES 并集只剩单卡。
    """
    ctx = ray.get_runtime_context()
    gpu_ids = ctx.get_accelerator_ids().get("GPU", [])
    node_id = ctx.get_node_id()
    return gpu_ids, node_id


def create_placement_group(group: Dict[str, Any], replica_idx: int) -> PlacementGroupInfo:
    """为资源组创建 Ray placement group 并等待就绪（超时 300s）。

    v2: 直接读取 group['_layout']（由 config.parse_resource_config 推算）。
    PG 就绪后，通过探测 task 获取 Ray 实际分配给每个 bundle 的物理 GPU ID，
    用于后续设置 CUDA_VISIBLE_DEVICES（因为框架使用 num_gpus=0 + 显式设置）。
    """
    layout = group['_layout']
    num_nodes      = layout['num_nodes']
    accel_per_node = layout['acc_per_node']
    cpus_per_node  = layout['cpu_per_node']
    group_name     = group.get('name', 'unnamed')
    kind_str       = group.get('accelerator_kind', 'GPU')
    kind           = AcceleratorKind(kind_str) if isinstance(kind_str, str) else kind_str
    accel_type     = group.get('accelerator_type')
    label_selector = group.get('label_selector') or {}

    bundles, bundle_labels = [], []
    for node_idx in range(num_nodes):
        if accel_per_node > 0:
            bundle = {kind.value: accel_per_node, "CPU": cpus_per_node}
        else:
            bundle = {"CPU": cpus_per_node}
        blabel = {}
        if accel_per_node > 0 and accel_type:
            blabel["ray.io/accelerator-type"] = accel_type
        if label_selector:
            blabel.update(label_selector)
        bundles.append(bundle)
        bundle_labels.append(blabel)

    # 申请 PG 前预检集群容量：不足直接硬报错，避免 pg.ready() 干等 300s 才抛笼统超时
    strategy = _ray_strategy(group)
    _precheck_cluster_capacity(group, strategy)

    # 清理同名残留 PG（上次未正常退出时可能留下，会占用资源导致新 PG 永远无法就绪）
    pg_name = f"pg_{group_name}_{replica_idx}"
    try:
        old_pgs = ray.util.placement_group_table()
        for _pg_id, _pg_info in old_pgs.items():
            if _pg_info.get("name") == pg_name and _pg_info.get("state") != "REMOVED":
                try:
                    _old_pg = ray.util.get_placement_group(_pg_id)
                    ray.util.remove_placement_group(_old_pg)
                    logger.info(f"Removed stale placement group '{pg_name}' (id={_pg_id})")
                    time.sleep(1)
                except Exception as _e:
                    logger.warning(f"Failed to remove stale PG '{pg_name}': {_e}")
    except Exception as _e:
        logger.warning(f"Failed to check stale PGs: {_e}")

    pg = placement_group(
        bundles,
        strategy=strategy,
        name=pg_name,
        bundle_label_selector=bundle_labels,
    )
    logger.info(
        f"Waiting for placement group '{group_name}' replica {replica_idx} "
        f"(strategy={strategy}, {num_nodes} bundle × {accel_per_node} acc)..."
    )
    try:
        ray.get(pg.ready(), timeout=300)
    except ray.exceptions.GetTimeoutError:
        raise TimeoutError(f"Placement group '{group_name}' not ready in 300s")

    # 探测每个 bundle 实际分配的物理 GPU ID 和 ray node_id
    node_bundles: List[NodeBundle] = []
    for node_idx in range(num_nodes):
        if accel_per_node > 0:
            gpu_ids, ray_node_id = ray.get(
                _probe_gpu_ids.options(
                    num_cpus=0,
                    num_gpus=accel_per_node,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg,
                        placement_group_bundle_index=node_idx,
                    ),
                ).remote()
            )
            # ray get_accelerator_ids() 的返回顺序不保证升序。统一在源头升序，
            # 让 NodeBundle.local_accelerator_ids 全局只有一种顺序：MM 启动时
            # CUDA_VISIBLE_DEVICES 的 device:N 与 actor 端 sorted() 后的 offset N
            # 才能指向同一张物理卡（否则 MM pool key 与 OWNED_DEVICE_KEYS 错位）。
            physical_ids = sorted(int(gid) for gid in gpu_ids)
        else:
            physical_ids = []
            ray_node_id = ""

        start = node_idx * accel_per_node
        node_bundles.append(NodeBundle(
            node_idx=node_idx, node_id=ray_node_id,
            accelerator_ids=list(range(start, start + accel_per_node)),
            local_accelerator_ids=physical_ids,
            num_accelerators=accel_per_node,
            bundle_index=node_idx,
        ))

    logger.info(f"PG '{group_name}' ready ({num_nodes} nodes, {accel_per_node} accel/node)")
    for nb in node_bundles:
        if nb.local_accelerator_ids:
            logger.info(f"  bundle {nb.bundle_index}: physical GPU IDs = {nb.local_accelerator_ids}")
    return PlacementGroupInfo(
        pg=pg, bundles=node_bundles, num_nodes=num_nodes,
        accelerators_per_node=accel_per_node, accelerator_kind=kind,
    )


# ---------------------------------------------------------------------------
# MemoryManagerActor
# ---------------------------------------------------------------------------

@ray.remote
class MemoryManagerActor:
    """
    以 Ray Named Actor 形式运行的 MemoryManager 封装。

    - 在 bundle-0 节点启动 memory_manager subprocess（动态端口 + IPC）
    - 提供 ping() 健康检查
    - 提供 get_mm_info() 轮询 info_file 获取 (port, ipc_path)，不依赖 Redis
    - Actor 销毁时自动终止 subprocess，并清理 info_file
    """

    def __init__(
        self,
        mm_config: Dict[str, Any],
        mm_name: str,
        redis_host: str, redis_port: int, redis_db: int,
        redis_password: Optional[str],
    ):
        self._mm_name = mm_name
        self._redis_host = redis_host
        self._redis_port = redis_port
        self._redis_db = redis_db
        self._redis_password = redis_password
        self._proc = None
        # MM 启动后将 port/ipc_path 写入该临时文件；
        # Actor 与子进程在同一节点，文件路径在同一文件系统上可见。
        self._info_file = os.path.join(
            tempfile.gettempdir(),
            f"omni_flow_mm_{mm_name}_{os.getpid()}.json",
        )
        # 确保不残留上次的旧文件
        try:
            os.unlink(self._info_file)
        except FileNotFoundError:
            pass
        import subprocess
        # 'cuda_visible_devices' 不是 MemoryManager 的构造参数，
        # 只用来给子进程设置 CUDA_VISIBLE_DEVICES env；在传给 _build_cmd 之前 pop 掉。
        mm_config_for_cmd = dict(mm_config)
        cvd = mm_config_for_cmd.pop('cuda_visible_devices', None)
        cmd = self._build_cmd(
            mm_config_for_cmd, mm_name, redis_host, redis_port, redis_db,
            redis_password, info_file=self._info_file,
        )
        # Ray actor 调度时可能（基于 num_gpus 或 PG bundle）把
        # CUDA_VISIBLE_DEVICES 限制到单卡，导致 MM 子进程看不到 PG 内的其它 GPU。
        # 这里显式构造子进程 env：拷贝当前 actor 环境，强制覆盖
        # CUDA_VISIBLE_DEVICES 为 launch_mm_actor 计算出的「PG 同节点全部物理 GPU
        # 并集」，并设置 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 防止下游
        # Ray API 再次改写。这样 MM 能在每张可见卡上分别 allocate HBM pool。
        _env = os.environ.copy()
        if cvd:
            _env['CUDA_VISIBLE_DEVICES'] = str(cvd)
            _env['RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'] = '1'
            logger.info(
                f"MM '{mm_name}' subprocess CUDA_VISIBLE_DEVICES={cvd}"
            )
        # 继承父进程 stdout/stderr，让 Ray 捕获子进程日志；
        # 不使用 PIPE，避免缓冲区满时子进程阻塞。
        self._proc = subprocess.Popen(cmd, stdout=None, stderr=None, env=_env)
        time.sleep(2)
        if self._proc.poll() is not None:
            raise RuntimeError(
                f"memory_manager '{mm_name}' exited immediately "
                f"(rc={self._proc.returncode}). "
                "Check Ray logs for subprocess stderr output."
            )
        logger.info(f"MemoryManagerActor '{mm_name}' started (pid={self._proc.pid})")

    @staticmethod
    def _build_cmd(
        mm_config, mm_name, redis_host, redis_port, redis_db,
        redis_password, info_file: Optional[str] = None,
    ) -> List[str]:
        cmd = [sys.executable, "-m", "omni_flow.data_flow.memory_manager"]
        # 核心参数单独传递
        cmd += ["--mm-name", mm_name,
                "--redis-host", redis_host,
                "--redis-port", str(redis_port),
                "--redis-db", str(redis_db)]
        # 其余所有配置：直接将整个 mm_config dict 序列化为 JSON 传入，
        # 补充 redis_password（由调用方单独传递，不在 mm_config 中）。
        cfg: Dict[str, Any] = dict(mm_config)
        if redis_password:
            cfg['redis_password'] = redis_password
        cmd += ["--config-json", json.dumps(cfg)]
        # 启动完成后回写 port/ipc_path 的文件路径
        if info_file:
            cmd += ["--info-file", info_file]
        return cmd

    def ping(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(
                f"memory_manager '{self._mm_name}' subprocess died "
                f"(rc={self._proc.returncode if self._proc else 'N/A'})"
            )
        return True

    def get_pid(self) -> int:
        return self._proc.pid if self._proc else -1

    def get_mm_info(self, timeout: float = 120.0) -> Tuple[int, str]:
        """轮询 info_file，等待 MM 完成启动，返回 (port, ipc_path)。

        MM 启动后会将 port/ipc_path 原子写入 --info-file 指定的 JSON 文件。
        本方法轮询该文件，解析后返回，完全不依赖 Redis。

        Returns:
            (port, ipc_path) — MM 实际监听的 TCP 端口和 IPC socket 路径。

        Raises:
            TimeoutError: 超过 timeout 秒仍未写入完成。
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if os.path.exists(self._info_file):
                    with open(self._info_file, "r") as _f:
                        data = json.load(_f)
                    port = int(data["port"])
                    ipc_path = data["ipc_path"]
                    logger.info(
                        f"MM '{self._mm_name}' ready: "
                        f"port={port}, ipc_path={ipc_path}"
                    )
                    return port, ipc_path
            except Exception as e:
                logger.debug(f"[get_mm_info] info_file check error: {e}")
            time.sleep(0.5)

        raise TimeoutError(
            f"MM '{self._mm_name}' did not write info_file '{self._info_file}' "
            f"within {timeout}s. Check memory_manager logs for details."
        )

    def __del__(self):
        proc = getattr(self, '_proc', None)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        # 清理 info_file
        info_file = getattr(self, '_info_file', None)
        if info_file:
            try:
                os.unlink(info_file)
            except OSError:
                pass


def _wait_mm_port_ready(
    mm_name: str,
    mm_port: int,
    mm_host: str = "127.0.0.1",
    timeout: float = 60,
) -> None:
    """通过 TCP 连接测试等待 MM 端口就绪。

    MM 的 ZmqServer 绑定 TCP 端口后即可接受连接。
    用 socket.connect() 替代 Redis 轮询，不依赖 Redis 状态，更直接可靠。
    """
    import socket

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((mm_host, mm_port), timeout=1.0):
                logger.info(
                    f"MM '{mm_name}' TCP port {mm_port} is ready."
                )
                return
        except OSError:
            pass
        logger.debug(
            f"Waiting for MM '{mm_name}' TCP port {mm_port} to be ready..."
        )
        time.sleep(0.5)

    raise TimeoutError(
        f"MM '{mm_name}' TCP port {mm_port} not ready within {timeout}s. "
        "Check memory_manager logs for details."
    )


@dataclass
class MMEndpoint:
    """单个节点（bundle）上的 MemoryManager 端点信息。"""
    actor: Any
    actor_name: str
    mm_name: str
    port: int
    ipc_path: str
    bundle_index: int


def _launch_one_mm_actor(
    mm_dict: Dict[str, Any],
    group_name: str,
    pg_info: PlacementGroupInfo,
    bundle: NodeBundle,
    replica_idx: int,
    redis_host: str, redis_port: int, redis_db: int,
    redis_password: Optional[str],
) -> MMEndpoint:
    """在指定 bundle（节点）上启动一个 MemoryManagerActor 并等待就绪。"""
    node_idx   = bundle.bundle_index
    mm_name    = get_mm_name(f"{group_name}_{replica_idx}_node{node_idx}")
    actor_name = f"mm_actor_{group_name}_{replica_idx}_node{node_idx}"

    logger.info(f"Launching MemoryManagerActor '{actor_name}' (mm_name='{mm_name}')")

    # 清理残留同名 Actor
    try:
        ray.kill(ray.get_actor(actor_name), no_restart=True)
        time.sleep(1)
    except Exception:
        pass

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
    _mm_env: Dict[str, str] = {}
    if pg_info.accelerators_per_node > 0:
        # 用当前 bundle 所在物理 node_id 聚合该节点上所有 bundle 的物理卡，
        # 作为 MM 子进程 CUDA_VISIBLE_DEVICES。这样 launch_mm_actors 按 node_id
        # 去重后，每个物理节点的 MM 看到的是本节点全部 bundle 的卡的并集（而不是
        # 永远拿 bundle_index=0 所在节点的卡，那在多节点场景下是错的）。
        mm_local_ids: List[int] = []
        if bundle.node_id:
            for b in pg_info.bundles:
                if b.node_id == bundle.node_id:
                    mm_local_ids.extend(b.local_accelerator_ids)
            mm_local_ids = sorted(set(mm_local_ids))
        if not mm_local_ids:
            # 退化：node_id 探测失败时，至少给本 bundle 自己的卡（旧行为兜底）。
            mm_local_ids = (
                list(bundle.local_accelerator_ids)
                or list(range(pg_info.accelerators_per_node))
            )
        _mm_env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, mm_local_ids))
        _mm_env['RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'] = '1'
        # 同步把可见 GPU 列表写进 mm_dict，actor.__init__ 再显式注入到
        # subprocess env，绕开 Ray runtime_env / num_gpus 对 CUDA_VISIBLE_DEVICES
        # 的二次覆盖（这是导致 MM 子进程只看到 1 张卡的根因）。
        mm_dict['cuda_visible_devices'] = ','.join(map(str, mm_local_ids))

    _mm_opts: Dict[str, Any] = dict(
        name=actor_name,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg_info.pg, placement_group_bundle_index=node_idx,
        ),
        num_cpus=0,
        num_gpus=0,
        max_restarts=0,
    )
    if _mm_env:
        _mm_opts['runtime_env'] = {'env_vars': _mm_env}
    actor = MemoryManagerActor.options(**_mm_opts).remote(
        mm_config=mm_dict, mm_name=mm_name,
        redis_host=redis_host, redis_port=redis_port,
        redis_db=redis_db, redis_password=redis_password,
    )

    try:
        ray.get(actor.ping.remote(), timeout=60)
        pid = ray.get(actor.get_pid.remote())
        logger.info(f"MemoryManagerActor '{actor_name}' ready (pid={pid})")
    except Exception as e:
        raise RuntimeError(f"Failed to start MemoryManagerActor '{actor_name}': {e}") from e

    # 通过 Actor 内部轮询 info_file，等待 MM 完成启动，拿到实际 port 和 ipc_path
    # （在 Actor 进程内查询，与 MM 同节点，避免跨节点访问延迟）
    logger.info(f"Waiting for MM '{mm_name}' to write port/ipc_path...")
    try:
        mm_port, mm_ipc_path = ray.get(
            actor.get_mm_info.remote(timeout=120.0), timeout=130
        )
    except Exception as e:
        raise RuntimeError(
            f"MM '{mm_name}' failed to register port/ipc_path: {e}"
        ) from e

    # 用 TCP 连接测试确认 MM 端口真正可接受连接
    # MM 的 ZMQ TCP 端口绑定后即可建立连接
    logger.info(
        f"MM '{mm_name}' info: port={mm_port}, ipc_path={mm_ipc_path}. "
        f"Checking TCP readiness..."
    )
    # MM actor 实际跑在 bundle.node_id 对应的物理节点。跨机部署时该节点 IP
    # 不是 driver 本机，必须按 ray.nodes() 反查出 NodeManagerAddress；
    # 同机部署 fallback 到 127.0.0.1 保持原有行为。
    mm_host = "127.0.0.1"
    if bundle.node_id:
        for _n in ray.nodes():
            if _n.get("NodeID") == bundle.node_id and _n.get("Alive"):
                _addr = _n.get("NodeManagerAddress")
                if _addr:
                    mm_host = _addr
                break
    _wait_mm_port_ready(mm_name, mm_port, mm_host=mm_host, timeout=30)
    return MMEndpoint(
        actor=actor, actor_name=actor_name, mm_name=mm_name,
        port=mm_port, ipc_path=mm_ipc_path, bundle_index=node_idx,
    )


def launch_mm_actors(
    group: Dict[str, Any],
    pg_info: PlacementGroupInfo,
    replica_idx: int,
    redis_host: str, redis_port: int, redis_db: int,
    redis_password: Optional[str],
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
    mm_dict = mm_config if isinstance(mm_config, dict) else mm_config.model_dump()

    # 按 ray 物理 node_id 去重：同节点的多个 bundle 共用一个 MM。
    # 以每个 node_id 上 bundle_index 最小者作为"代表 bundle"启动 MM；
    # 这样单 bundle/节点（多机 STRICT_SPREAD）的命名与旧版完全一致。
    # 空 node_id（探测失败的退化场景）保留按 bundle 一对一映射的旧行为，
    # 避免误把多个未识别 bundle 强行合并到同一 MM。
    mm_by_node: Dict[int, MMEndpoint] = {}
    ep_by_node_id: Dict[str, MMEndpoint] = {}
    for bundle in sorted(pg_info.bundles, key=lambda b: b.bundle_index):
        node_id = bundle.node_id or ""
        ep = ep_by_node_id.get(node_id) if node_id else None
        if ep is None:
            ep = _launch_one_mm_actor(
                mm_dict, group_name, pg_info, bundle, replica_idx,
                redis_host, redis_port, redis_db, redis_password,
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
        return Role
    try:
        mod_path, cls_name = role_class_str.rsplit('.', 1)
        return getattr(importlib.import_module(mod_path), cls_name)
    except Exception as e:
        raise ImportError(
            f"Failed to load role class '{role_class_str}': {e}\n"
            "请检查 role_class 路径是否正确，以及相关依赖（如 sglang）是否已安装并在 PYTHONPATH 中。"
        ) from e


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
        bundle_idx: _mm_env_vars(
            ep.mm_name, ep.actor_name, mm_port=ep.port, mm_ipc_path=ep.ipc_path,
        )
        for bundle_idx, ep in mm_by_node.items()
    }


def _inject_kv_sync_expected(
    mm_env_by_bundle: Dict[int, Dict[str, str]],
    mm_by_node: Optional[Dict[int, "MMEndpoint"]],
    group: Dict[str, Any],
    flag_map: Dict[str, bool],
) -> None:
    """把"共享同一 MM 的 KV pool 预期成员数"注入 mm_env_by_bundle（原地修改）。

    共用一个 MM（同物理 node_id）的多个 bundle 上的 role 子进程共享同一个
    ``LevelStorage(name="kv_cache")``，其 ``sync_global_params_page_count`` 的
    ``expected_member_count`` = 该 MM 组内所有带 needs_kv_pool_barrier 标记的
    role 子进程总数。用户不再需要在 yaml 手写 OMNI_FLOW_KV_SYNC_EXPECTED。
    出错只 warn，不阻塞启动（同步是优化机制，缺失回退到 barrier/缺省推断）。
    """
    if not mm_by_node or not any(flag_map.values()):
        return
    try:
        mm_groups = mm_bundle_groups_from_mm_by_node(mm_by_node)
        expected_by_bundle = plan_kv_sync_expected(group, flag_map, mm_groups)
        for bundle_idx, expected in expected_by_bundle.items():
            env = mm_env_by_bundle.get(bundle_idx)
            if env is not None:
                env[ENV_KV_SYNC_EXPECTED_AUTO] = str(expected)
        if expected_by_bundle:
            logger.info(
                f"KV-sync expected (auto) for group '{group.get('name')}': "
                f"{dict(sorted(expected_by_bundle.items()))}"
            )
    except Exception as _e:
        logger.warning(
            f"Failed to plan KV-sync expected (continuing without it): {_e}",
            exc_info=True,
        )


def _resolve_role_config_with_extends(
    role_name: str,
    global_config: Dict,
    _visited: Optional[List[str]] = None,
) -> Optional[Dict]:
    """解析角色配置中的 ``__extends__`` 继承链，返回完整合并后的配置。

    支持递归继承（A extends B，B extends C，...），最终找到源头角色，
    然后从源头向下逐层合并覆盖，当前角色的配置拥有最高优先级。

    继承规则：
      - 在角色配置的顶层使用 ``__extends__: <parent_role_name>`` 声明继承关系。
      - dict 类型的值递归子模块合并（不会整体替换）。
      - 标量、list 等非 dict 值直接以子角色（override 侧）为准。
      - ``__extends__`` 字段本身不会出现在最终合并结果中。

    Args:
        role_name:     当前角色名。
        global_config: 整个 config.yaml 解析后的完整配置。
        _visited:      内部递归追踪已访问角色，用于检测循环继承（不需要外部传入）。

    Returns:
        合并后的角色配置 dict；若该角色在 global_config 中不存在则返回 None。

    Raises:
        ValueError: 检测到循环继承（A __extends__ B __extends__ A）。
    """
    if _visited is None:
        _visited = []

    if role_name in _visited:
        cycle = " -> ".join(_visited + [role_name])
        raise ValueError(
            f"循环继承检测：config.yaml 中角色继承出现环路 [{cycle}]。"
            "请检查各角色的 '__extends__' 字段。"
        )

    role_cfg = global_config.get(role_name)
    if role_cfg is None:
        return None

    # 若没有 __extends__ 字段，直接返回当前配置（递归基底）
    parent_name = role_cfg.get('__extends__') if isinstance(role_cfg, dict) else None
    if not parent_name:
        return dict(role_cfg) if isinstance(role_cfg, dict) else role_cfg

    logger.info(
        f"角色 '{role_name}' 继承自 '{parent_name}'，解析继承链..."
    )

    # 递归解析父角色配置
    parent_cfg = _resolve_role_config_with_extends(
        parent_name, global_config, _visited=_visited + [role_name]
    )
    if parent_cfg is None:
        logger.warning(
            f"角色 '{role_name}' 声明 __extends__='{parent_name}'，"
            f"但 '{parent_name}' 在 config.yaml 中不存在，忽略继承。"
        )
        # 父角色不存在时，直接返回自身配置（去掉 __extends__ 字段）
        result = {k: v for k, v in role_cfg.items() if k != '__extends__'}
        return result

    # 当前角色配置（去掉 __extends__ 字段）作为 override，合并到父配置之上
    override_cfg = {k: v for k, v in role_cfg.items() if k != '__extends__'}
    merged = deep_merge_dicts(parent_cfg, override_cfg)
    logger.info(
        f"角色 '{role_name}' 已从 '{parent_name}' 继承并合并配置。"
    )
    return merged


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
) -> Tuple[str, Dict[str, Any]]:
    """启动单个角色的所有 replica，返回 (role_name, {'worker_groups', 'actors'})。"""
    role_name  = role_cfg['name']
    role_class = _resolve_role_class(role_cfg.get('role_class'))
    resource_spec = role_cfg['resource']
    replicas   = resource_spec['replicas']
    mm_env_by_bundle = mm_env_by_bundle or {}

    # 注入 layout 信息给 worker.py 使用：
    #   - bundle_slices: 该 role 每个 replica 占的 PG bundle 索引列表（来自 layout 推算）
    #   - layer:         归一化后的 layer 编号（决定是否真实占 GPU 配额）
    role_cfg_with_layout = dict(role_cfg)
    role_cfg_with_layout['_bundle_slices']    = group_layout['role_slices'][role_name]
    role_cfg_with_layout['_bundle_local_ids'] = group_layout['role_local_ids'][role_name]
    role_cfg_with_layout['_layer']            = group_layout['role_layers'].get(role_name, 0)

    # resource.yaml 中该角色的 env_vars（用于 config.yaml 的 ${VAR} 替换）
    role_env_vars: Dict[str, str] = (
        (role_cfg.get('ray_actor_options') or {}).get('env_vars') or {}
    )
    role_app_config, full_app_config = _load_app_config(
        group_config_path, role_name, extra_env=role_env_vars or None
    )

    logger.info(f"Launching role '{role_name}' x{replicas}")
    worker_groups, actors = [], []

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
        if barrier_assignments:
            asn = barrier_assignments.get((group_name, role_name, rep_idx))
            if asn is not None and asn.barriers:
                replica_extra_env[ENV_KV_BARRIERS] = asn.env_value()

        wg = RayWorkerGroup(
            role_name=role_name, role_config=role_cfg_with_layout,
            pg_info=pg_info, worker_class=wc,
            replica_idx=rep_idx,
            group_name=group_name, group_replica_idx=grp_replica_idx,
            extra_env_vars=replica_extra_env,
            mm_env_by_bundle=mm_env_by_bundle,
        )
        worker_groups.append(wg)
        wa = wg.get_workers()
        actors.extend(wa)
        logger.info(f"  Replica {rep_idx}: {len(wa)} actor(s) "
                    f"(master={wg.get_master_addr()}:{wg.get_master_port()})")

    return role_name, {'worker_groups': worker_groups, 'actors': actors}


def _launch_roles(
    group: Dict[str, Any], pg_info: PlacementGroupInfo, grp_replica_idx: int,
    graph_config, raw_config: Dict,  # graph_config: str | List[str]
    redis_host: str, redis_port: int, redis_db: int, redis_password: Optional[str],
    mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
    app_config_path: Optional[str] = None,
    barrier_assignments: Optional[Dict[Tuple[str, str, int], "RoleBarrierAssignment"]] = None,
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
    # 其次取 group 内部字段（向后兼容）
    group_config_path = app_config_path or group.get('config_path')
    role_cfgs = group.get('roles', [])
    roles_data: Dict[str, Dict[str, Any]] = {}

    if not role_cfgs:
        return roles_data

    group_layout = group['_layout']

    # 从 graph 中读取每个 role 的 launch_order；读取失败时退化为全部 order=0（保持旧行为）
    role_launch_orders: Dict[str, int] = {}
    try:
        role_flags = extract_role_flags_multi(graph_config)
        role_launch_orders = {
            rname: int(flags.get('launch_order', 0) or 0)
            for rname, flags in role_flags.items()
        }
    except Exception as _e:
        logger.warning(
            f"[_launch_roles] Failed to read launch_order from graph "
            f"(falling back to parallel launch): {_e}"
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

    for order in sorted_orders:
        batch_cfgs = order_to_cfgs[order]
        batch_names = [c['name'] for c in batch_cfgs]
        logger.info(
            f"[_launch_roles] Group '{group_name}': starting batch order={order}: "
            f"{batch_names}"
        )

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
                ): role_cfg['name']
                for role_cfg in batch_cfgs
            }
            for fut in as_completed(futures):
                role_name = futures[fut]
                try:
                    rname, data = fut.result()
                    roles_data[rname] = data
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to launch role '{role_name}' in group '{group_name}': {e}"
                    ) from e

        # 等本批所有 actor 的 __init__ 全部完成（block_until_all_workers_alive），
        # 再启动下一批，保证高 order role 不会与低 order role 并发执行 __init__
        if order != sorted_orders[-1]:
            logger.info(
                f"[_launch_roles] Group '{group_name}': waiting for batch order={order} "
                f"actors to be alive before starting next batch..."
            )
            for rname in batch_names:
                data = roles_data[rname]
                for wg in data['worker_groups']:
                    wg.block_until_all_workers_alive(timeout=600)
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
    - **Role 故障**（MM 正常）：单个 Role 的内存状态由 MM 维护，Role 进程崩溃后
      可独立重建——杀掉该 Role 的全部副本 Actor 并重新拉起，不影响 MM 和其他 Role。
    """

    def __init__(
        self,
        group_name: str,
        mm_actors: List[Any],
        role_actors: List[Any],
        restart_group_fn,
        restart_role_fns: Optional[Dict[str, Any]] = None,
        check_interval: float = 10.0,
    ):
        """
        Args:
            group_name:       资源组标识（用于日志）。
            mm_actors:        该组所有节点 MemoryManagerActor handle 列表（空列表表示无 MM）。
            role_actors:      该组所有 Role Actor handle 的扁平列表（共享引用）。
            restart_group_fn: 任一 MM 挂掉时调用的整组重启函数，
                              签名 () -> (new_mm_actors, new_actors)。
            restart_role_fns: Role 挂掉时按角色名调用的单角色重启函数字典，
                              格式 {role_name: fn}，fn 签名 () -> List[actor]。
            check_interval:   健康检查间隔（秒），默认 10s。
        """
        self._group_name       = group_name
        self._mm_actors        = list(mm_actors or [])
        self._role_actors      = role_actors          # 共享列表引用
        self._restart_group_fn = restart_group_fn
        self._restart_role_fns: Dict[str, Any] = restart_role_fns or {}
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

    def stop(self):
        self._stop.set()

    def register_role_actors(self, role_name: str, actors: List[Any]) -> None:
        """注册某个角色的 actor 列表，用于独立故障检测。"""
        with self._lock:
            self._role_actor_map[role_name] = list(actors)

    # ------------------------------------------------------------------
    # 内部检测逻辑
    # ------------------------------------------------------------------

    def _is_mm_alive(self) -> bool:
        """策略 A：任一节点 MM 挂掉即视为整组 MM 故障，触发整组重启。"""
        if not self._mm_actors:
            return True
        for mm in self._mm_actors:
            try:
                ray.get(mm.ping.remote(), timeout=5)
            except Exception:
                return False
        return True

    def _is_actor_alive(self, actor) -> bool:
        try:
            ray.get(actor.is_alive.remote(), timeout=30)
            return True
        except Exception:
            return False

    def _kill_actors(self, actors: List[Any]) -> None:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 重启逻辑
    # ------------------------------------------------------------------

    def _restart_group(self) -> None:
        """MM 故障：整组重启（所有节点 MM + 所有角色）。"""
        logger.warning(f"[Monitor] MM '{self._group_name}' died → restarting entire group...")
        with self._lock:
            # 先杀掉所有 Role Actor，再杀掉残留的存活 MM（按名重建时也会清理同名残留）
            self._kill_actors(self._role_actors)
            self._kill_actors(self._mm_actors)
            try:
                new_mm_actors, new_actors = self._restart_group_fn()
                self._mm_actors = list(new_mm_actors)
                self._role_actors[:] = new_actors
                # 同步更新 role_actor_map：让各 role 的独立追踪也刷新
                # restart_group_fn 返回的 new_actors 是扁平列表，无法精细分角色；
                # 直接清空 map，等下一次检测时若某角色仍无对应 map 条目则跳过单角色检测
                self._role_actor_map.clear()
                logger.info(f"[Monitor] Group '{self._group_name}' restarted successfully")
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

    def _restart_role(self, role_name: str) -> None:
        """Role 故障（MM 正常）：仅重启该角色。"""
        restart_fn = self._restart_role_fns.get(role_name)
        if restart_fn is None:
            logger.warning(f"[Monitor] No restart_fn for role '{role_name}', skipping")
            return

        logger.warning(
            f"[Monitor] Role '{role_name}' in group '{self._group_name}' died → restarting role only..."
        )
        with self._lock:
            old_actors = self._role_actor_map.get(role_name, [])
            self._kill_actors(old_actors)
            try:
                new_actors = restart_fn()
                self._role_actor_map[role_name] = list(new_actors)
                # 同步更新扁平列表（移除旧 actor，追加新 actor）
                old_set = set(id(a) for a in old_actors)
                remaining = [a for a in self._role_actors if id(a) not in old_set]
                self._role_actors[:] = remaining + list(new_actors)
                logger.info(
                    f"[Monitor] Role '{role_name}' in group '{self._group_name}' restarted "
                    f"({len(new_actors)} actor(s))"
                )
            except Exception as e:
                logger.error(
                    f"[Monitor] Role restart failed for '{role_name}' in '{self._group_name}': {e}",
                    exc_info=True,
                )

    # ------------------------------------------------------------------
    # 监控主循环
    # ------------------------------------------------------------------

    def _run(self) -> None:
        logger.info(f"[Monitor] Started for group '{self._group_name}'")
        while not self._stop.wait(self._interval):
            # 1. 优先检测 MM：MM 挂掉必须整组重启，无需再检测 Role
            if not self._is_mm_alive():
                self._restart_group()
                continue

            # 2. MM 正常：逐角色检测，发现故障角色则独立重启
            with self._lock:
                role_map_snapshot = {k: list(v) for k, v in self._role_actor_map.items()}

            for role_name, actors in role_map_snapshot.items():
                if not actors:
                    continue
                dead = [a for a in actors if not self._is_actor_alive(a)]
                if dead:
                    logger.warning(
                        f"[Monitor] {len(dead)}/{len(actors)} actor(s) of role '{role_name}' "
                        f"in group '{self._group_name}' are dead"
                    )
                    self._restart_role(role_name)


# ---------------------------------------------------------------------------
# Main launch function
# ---------------------------------------------------------------------------

def launch(
    graph_config,  # str | List[str]：单图传字符串，多图传 list[path]
    resource_config: str,
    redis_host: str = "127.0.0.1",
    redis_port: int = 6379,
    redis_db: int = 0,
    redis_password: Optional[str] = None,
    resource_group_name: Optional[str] = None,
    ray_address: Optional[str] = None,
    app_config_path: Optional[str] = None,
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
    logger.info("Starting Omni-flow...")

    if not ray.is_initialized():
        if ray_address:
            logger.info(f"Connecting to Ray cluster: {ray_address}")
            ray.init(address=ray_address, ignore_reinit_error=True)
        else:
            try:
                ray.init(address="auto", ignore_reinit_error=True)
                logger.info("Connected to existing local Ray cluster.")
            except Exception:
                logger.info("No existing Ray cluster, starting local single-node Ray.")
                ray.init(ignore_reinit_error=True)

    _print_cluster_info()

    raw_config = parse_resource_config(resource_config)
    all_groups = raw_config.get('resources', {}).get('resource_groups', [])

    if resource_group_name:
        all_groups = [g for g in all_groups if g.get('name') == resource_group_name]
        if not all_groups:
            raise ValueError(f"Resource group '{resource_group_name}' not found")

    all_groups = sort_groups_by_label_selector(all_groups)

    # 推算 KV-pool 同步屏障：扫描 graph 里 needs_kv_pool_barrier=True 的 role +
    # resource.yaml 推算出的 layout，找出"同 (group, bundle, device)"上有 ≥2
    # 个标记成员的同步组，把 barrier 名 + expected 数注入对应 actor 的环境变量。
    # 出错（例如 graph 加载失败）只 warn，不阻塞启动——barrier 是优化机制，
    # 缺失只会回退到原先"先到先评估"的行为。
    barrier_assignments: Dict[Tuple[str, str, int], RoleBarrierAssignment] = {}
    flag_map: Dict[str, bool] = {}
    try:
        role_flags = extract_role_flags_multi(graph_config)
        flag_map = {n: bool(f.get('needs_kv_pool_barrier')) for n, f in role_flags.items()}
        if any(flag_map.values()):
            epoch = f"{int(time.time())}-{os.getpid()}"
            barrier_assignments = plan_kv_barriers(
                groups=all_groups,
                role_needs_kv_pool_barrier=flag_map,
                epoch=epoch,
            )
            if barrier_assignments:
                logger.info(
                    f"KV-pool barriers planned (epoch={epoch}): "
                    f"{len(barrier_assignments)} (group, role, replica) participants"
                )
                for (g, r, rep), asn in sorted(barrier_assignments.items()):
                    logger.info(
                        f"  {g}/{r}#{rep} -> "
                        + ", ".join(f"{n}(expected={e})" for n, e in asn.barriers)
                    )
            else:
                logger.info("KV-pool barriers: no co-located members, skipping.")
        else:
            logger.info("KV-pool barriers: no role marked needs_kv_pool_barrier, skipping.")
    except Exception as _e:
        logger.warning(
            f"Failed to plan KV-pool barriers (continuing without them): {_e}",
            exc_info=True,
        )

    all_roles: Dict[str, Dict[str, Any]] = {}
    monitors: List[GroupRestartMonitor] = []

    for group in all_groups:
        group_name = group.get('name', 'unnamed')
        # v2: group_replicas 字段已删，每个 group 始终启动 1 份；
        # 副本扩展通过 role.resource.replicas 实现。
        for grp_idx in range(1):
            logger.info(f"Processing group '{group_name}' replica {grp_idx}")
            pg_info = create_placement_group(group, grp_idx)

            mm_by_node = launch_mm_actors(
                group, pg_info, grp_idx,
                redis_host, redis_port, redis_db, redis_password,
            )
            mm_env_by_bundle = _mm_env_by_bundle(mm_by_node)
            _inject_kv_sync_expected(mm_env_by_bundle, mm_by_node, group, flag_map)
            # 去重：mm_by_node 在物理 node_id 维度去重后，多个 bundle_index 可能映射
            # 到同一个 MMEndpoint，Monitor 不能重复持有同一个 actor handle。
            mm_actors = list({ep.actor_name: ep.actor for ep in mm_by_node.values()}.values())

            roles_in_group = _launch_roles(
                group, pg_info, grp_idx,
                graph_config, raw_config,
                redis_host, redis_port, redis_db, redis_password,
                mm_env_by_bundle=mm_env_by_bundle,
                app_config_path=app_config_path,
                barrier_assignments=barrier_assignments,
            )

            grp_actors: List[Any] = []
            for rname, data in roles_in_group.items():
                entry = all_roles.setdefault(rname, {'worker_groups': [], 'actors': []})
                entry['worker_groups'].extend(data['worker_groups'])
                entry['actors'].extend(data['actors'])
                grp_actors.extend(data['actors'])

            # ----------------------------------------------------------------
            # 构建 GroupRestartMonitor：
            #   - restart_group_fn：任一节点 MM 挂掉时整组重启（所有 MM + 所有 Role）
            #   - restart_role_fns：每个 Role 各自的独立重启函数（仅 Role 进程崩溃时用）
            # ----------------------------------------------------------------
            def _replan_barriers_for_restart() -> Dict[Tuple[str, str, int], "RoleBarrierAssignment"]:
                """重启时重新规划 barriers：用新 epoch 避免旧 Redis 计数干扰。"""
                if not barrier_assignments:
                    return {}
                try:
                    new_epoch = f"restart-{int(time.time())}-{os.getpid()}"
                    return plan_kv_barriers(
                        groups=all_groups,
                        role_needs_kv_pool_barrier=flag_map,
                        epoch=new_epoch,
                    )
                except Exception as _e:
                    logger.warning(f"Failed to replan KV barriers on restart: {_e}")
                    return {}

            def _make_restart_group(g, pg, idx, actors_ref):
                """整组重启：重建所有节点 MM 及所有角色，返回 (new_mm_actors, new_actors)。"""
                def fn():
                    new_mm_by_node = launch_mm_actors(
                        g, pg, idx, redis_host, redis_port, redis_db, redis_password,
                    )
                    new_mm_env = _mm_env_by_bundle(new_mm_by_node)
                    _inject_kv_sync_expected(new_mm_env, new_mm_by_node, g, flag_map)
                    new_roles = _launch_roles(
                        g, pg, idx, graph_config, raw_config,
                        redis_host, redis_port, redis_db, redis_password,
                        mm_env_by_bundle=new_mm_env,
                        app_config_path=app_config_path,
                        barrier_assignments=_replan_barriers_for_restart(),
                    )
                    new_actors = [a for d in new_roles.values() for a in d['actors']]
                    actors_ref.clear()
                    actors_ref.extend(new_actors)
                    return (
                        list({ep.actor_name: ep.actor for ep in new_mm_by_node.values()}.values()),
                        new_actors,
                    )
                return fn

            def _make_restart_role(g, pg, idx, role_cfg_item, cur_mm_env):
                """单角色重启：仅重启该角色的所有 replica，返回 new actor list。"""
                def fn():
                    group_config_path = app_config_path or g.get('config_path')
                    _, data = _launch_one_role(
                        role_cfg_item,
                        g.get('name', 'unnamed'),
                        g['_layout'],
                        group_config_path,
                        pg, idx,
                        graph_config, raw_config,
                        redis_host, redis_port, redis_db, redis_password,
                        cur_mm_env,
                        barrier_assignments=_replan_barriers_for_restart(),
                    )
                    return data['actors']
                return fn

            mon = GroupRestartMonitor(
                group_name=f"{group_name}_{grp_idx}",
                mm_actors=mm_actors,         # 空列表表示无 MM，Monitor 跳过 MM 检测
                role_actors=grp_actors,
                restart_group_fn=_make_restart_group(group, pg_info, grp_idx, grp_actors),
                restart_role_fns={
                    role_cfg_item['name']: _make_restart_role(
                        group, pg_info, grp_idx,
                        role_cfg_item,
                        mm_env_by_bundle,
                    )
                    for role_cfg_item in group.get('roles', [])
                },
            )
            # 注册各角色 actor，供 Monitor 做细粒度故障检测
            for rname, data in roles_in_group.items():
                mon.register_role_actors(rname, data['actors'])
            monitors.append(mon)

    # 等待所有 actor 就绪后，再启动 Monitor——
    # 避免 Monitor 在 Actor 初始化期间（__init__ 可能耗时数十秒）误判其已死并触发重启循环。
    for rname, data in all_roles.items():
        for wg in data['worker_groups']:
            wg.block_until_all_workers_alive(timeout=300)
        logger.info(f"Role '{rname}': {len(data['actors'])} actor(s) ready")

    for mon in monitors:
        mon.start()

    logger.info(f"Launch complete: {len(all_roles)} roles, {len(monitors)} monitors")
    return {'roles': all_roles, 'monitors': monitors}
