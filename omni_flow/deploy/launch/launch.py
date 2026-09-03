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
    AcceleratorKind,
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    parse_resource_config,
    sort_groups_by_label_selector,
)
from omni_flow.deploy.launch.worker import (
    ClassWithInitArgs, RayWorkerGroup, NodeBundle, PlacementGroupInfo,
    build_accelerator_visibility_env,
)
from omni_flow.deploy.launch.kv_barrier_planner import (
    ENV_KV_BARRIERS, ENV_KV_SYNC_EXPECTED_AUTO, RoleBarrierAssignment,
    align_barrier_launch_orders, mm_bundle_groups_from_mm_by_node,
    plan_kv_barriers, plan_kv_sync_expected_by_role,
)
from omni_flow.deploy.launch.ray_env_guard import ray_env_guard
from omni_flow.control_flow.graph.graph_parser import extract_role_flags, extract_role_flags_multi
from omni_flow.control_flow.roles.role import RoleImpl as Role
from omni_flow.data_flow.memory_manager_client import get_mm_name
from omni_flow.utils import logging
from omni_flow.utils.config_utils import replace_yaml_with_envs, deep_merge_dicts
from omni_flow.utils.cpu_affinity import (
    CpuConsumer, PhysicalCore, discover_cpu_topology, discover_gpu_numa_nodes,
    parse_cpu_list, plan_cpu_affinities,
)

logger = logging.getLogger('omni_flow.launch')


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
    """初始化 Ray，统一 cli/daemon 两条路径。

    Args:
        ray_cfg:          resources.ray 归一化后的 dict（含 address / local_num_cpus /
                          object_store_memory_bytes / connect_existing）。None 时使用
                          包括 2 GiB 本地 plasma 上限在内的平台默认值。
        address_override: CLI --ray-address；显式给定时优先级最高，覆盖 ray_cfg.address。

    策略：
      1. 已初始化 → 直接返回。
      2. 有 address（override 优先）→ 直连远程集群。
      3. 否则 connect_existing=True → 先试 address='auto'。
      4. 失败或 connect_existing=False → 单机启动，可带 num_cpus。
    全程包裹 ray_env_guard。
    """
    if ray.is_initialized():
        logger.info("Ray already initialized, skipping.")
        return

    cfg = ray_cfg or {}
    address = address_override or cfg.get('address')
    connect_existing = cfg.get('connect_existing', True)
    local_num_cpus = cfg.get('local_num_cpus')
    object_store_memory_bytes = cfg.get(
        'object_store_memory_bytes',
        DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    )

    def _local_init_kwargs() -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"ignore_reinit_error": True}
        if local_num_cpus is not None:
            # 限制 num_cpus 会同步降低 raylet 的启动并发（--maximum_startup_concurrency
            # / --num_prestart_python_workers），避免在 NFS venv 上一口气 fork 几百个
            # worker 冷启 import 把节点打挂。注意 RAY_maximum_startup_concurrency 这个
            # env 在 ray 2.x 上不生效，必须走 ray.init(num_cpus=...)。
            kwargs["num_cpus"] = int(local_num_cpus)
        if object_store_memory_bytes is not None:
            kwargs["object_store_memory"] = int(object_store_memory_bytes)
        return kwargs

    def _start_local() -> None:
        kwargs = _local_init_kwargs()
        logger.info(f"Starting local single-node Ray (kwargs={kwargs})...")
        ray.init(**kwargs)
        logger.info("Local Ray cluster started.")

    with ray_env_guard():
        if address:
            logger.info(f"Connecting to Ray cluster at '{address}'...")
            try:
                # Ray 将 address='local' 定义为创建新的本地实例。它需要与无
                # address 的 fallback 路径使用同一套本地资源上限；真正的既有/
                # 远端地址则禁止传 object_store_memory。
                if address == "local":
                    ray.init(address=address, **_local_init_kwargs())
                else:
                    ray.init(address=address, ignore_reinit_error=True)
                logger.info(f"Connected to Ray cluster: {address}")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to connect to Ray cluster at '{address}': {e}\n"
                    "请确认 head 节点已通过 'ray start --head' 启动"
                ) from e
        elif connect_existing:
            try:
                ray.init(address="auto", ignore_reinit_error=True)
                logger.info("Connected to existing local Ray cluster.")
            except Exception:
                logger.info("No existing Ray cluster found.")
                _start_local()
        else:
            _start_local()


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

    nodes = ray_nodes if ray_nodes is not None else ray.nodes()
    alive = [n for n in nodes if n.get('Alive')]
    per_node_acc = [float(n.get('Resources', {}).get(kind, 0) or 0) for n in alive]
    total_acc = sum(per_node_acc)
    need_total = need_nodes * need_acc_per_node
    qualified = sum(1 for a in per_node_acc if a >= need_acc_per_node)

    if available_resources is None:
        available_resources = ray.available_resources()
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
    if strategy == "STRICT_SPREAD" and len(alive) < need_nodes:
        raise RuntimeError(
            f"group '{group_name}' STRICT_SPREAD 需 {need_nodes} 个独立节点，"
            f"集群仅 {len(alive)} 个 alive 节点。"
        )


# ---------------------------------------------------------------------------
# Placement group
# ---------------------------------------------------------------------------

@ray.remote
def _probe_cpu_topology(gpu_ids: List[int]) -> Tuple[List[Tuple[int, int, int, Tuple[int, ...]]], Dict[int, int]]:
    """Probe effective cpuset/SMT/NUMA topology on the scheduled physical node."""
    cores = discover_cpu_topology()
    serialized = [(c.socket, c.core, c.numa_node, c.logical_cpus) for c in cores]
    return serialized, discover_gpu_numa_nodes(gpu_ids)


@ray.remote
def _probe_accelerator_ids(accelerator_key: str) -> Tuple[List[str], str]:
    """在 PG bundle 内运行的探测函数。

    Args:
        kind: accelerator 资源名(GPU / NPU / ...)。Ray 的
            ``get_accelerator_ids()`` 字典 key 与申请资源时用的资源名一致,
            所以 NPU 集群上要用 "NPU"。

    Returns:
        (acc_ids, ray_node_id) — Ray 分配的物理加速卡 ID 列表，以及该 bundle
        实际落在的 ray node_id（hex 字符串）。用 ray node_id 而不是 bundle 编号
        来标识物理节点：PACK 策略下多个 bundle 可能落在同一物理节点上，
        如果用 bundle 编号当 node_id，会把同一物理节点上的 bundle 误判为
        分布在不同节点，导致 MM 计算的 CUDA_VISIBLE_DEVICES 并集只剩单卡。
    """
    ctx = ray.get_runtime_context()
    acc_ids = ctx.get_accelerator_ids().get(accelerator_key, [])
    node_id = ctx.get_node_id()
    return acc_ids, node_id


def create_placement_group(group: Dict[str, Any], replica_idx: int) -> PlacementGroupInfo:
    """为资源组创建 Ray placement group 并等待就绪（超时 300s）。

    v2: 直接读取 group['_layout']（由 config.parse_resource_config 推算）。
    PG 就绪后，通过探测 task 获取 Ray 实际分配给每个 bundle 的物理加速卡 ID，
    用于后续设置 CUDA_VISIBLE_DEVICES（因为框架使用 num_gpus=0 + 显式设置）。
    """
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
    accel_type     = group.get('accelerator_type')
    label_selector = group.get('label_selector') or {}

    bundles, bundle_labels = [], []
    for node_idx in range(num_nodes):
        bundle_cpus = cpu_per_bundle[node_idx]
        if accel_per_node > 0:
            bundle = {kind.value: accel_per_node, "CPU": bundle_cpus}
        else:
            bundle = {"CPU": bundle_cpus}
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
                    # get_placement_group 接收全局名称，不接受 placement_group_table 的 id。
                    _old_pg = ray.util.get_placement_group(pg_name)
                    if _old_pg is not None:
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
    except Exception:
        # pg handle 尚未进入外层 tracker，失败时必须在本层释放 pending PG。
        try:
            ray.util.remove_placement_group(pg)
        except Exception:
            pass
        raise

    # 探测每个 bundle 实际分配的物理 GPU ID 和 ray node_id
    node_bundles: List[NodeBundle] = []
    for node_idx in range(num_nodes):
        if accel_per_node > 0:
            probe_opts = dict(
                num_cpus=0,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=node_idx,
                ),
            )
            # 关键修复：
            # - GPU 走 num_gpus
            # - NPU/TPU 走通用 resources，避免在 NPU PG 上申请 {'GPU': x} 导致调度失败
            if kind == AcceleratorKind.GPU:
                probe_opts["num_gpus"] = accel_per_node
            else:
                probe_opts["resources"] = {kind.value: float(accel_per_node)}

            acc_ids, ray_node_id = ray.get(
                _probe_accelerator_ids.options(**probe_opts).remote(kind.value)
            )

            # ray get_accelerator_ids() 的返回顺序不保证升序。统一在源头升序，
            # 让 NodeBundle.local_accelerator_ids 全局只有一种顺序：MM 启动时
            # CUDA_VISIBLE_DEVICES 的 device:N 与 actor 端 sorted() 后的 offset N
            # 才能指向同一张物理卡（否则 MM pool key 与 OWNED_DEVICE_KEYS 错位）。
            physical_ids = sorted(int(gid) for gid in acc_ids)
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
            logger.info(f"  bundle {nb.bundle_index}: physical {kind.value} IDs = {nb.local_accelerator_ids}")
    return PlacementGroupInfo(
        pg=pg, bundles=node_bundles, num_nodes=num_nodes,
        accelerators_per_node=accel_per_node, accelerator_kind=kind,
    )


def _plan_group_cpu_affinity(group: Dict[str, Any], pg_info: PlacementGroupInfo) -> None:
    """Create disjoint node-local affinity masks and attach them to ``group``."""
    policy = group.get('cpu_affinity') or {}
    if not policy.get('enabled', False):
        return

    bundles_by_node: Dict[str, List[NodeBundle]] = defaultdict(list)
    for bundle in pg_info.bundles:
        bundles_by_node[bundle.node_id or f"bundle:{bundle.bundle_index}"].append(bundle)

    plan_by_bundle: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for node_bundles in bundles_by_node.values():
        representative = min(node_bundles, key=lambda item: item.bundle_index)
        physical_gpus = sorted({gpu for b in node_bundles for gpu in b.local_accelerator_ids})
        serialized, gpu_numa = ray.get(
            _probe_cpu_topology.options(
                num_cpus=0,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg_info.pg,
                    placement_group_bundle_index=representative.bundle_index,
                ),
            ).remote(physical_gpus)
        )
        cores = [PhysicalCore(socket, core, numa, tuple(logical))
                 for socket, core, numa, logical in serialized]
        consumers: List[CpuConsumer] = []
        node_bundle_ids = {b.bundle_index for b in node_bundles}
        layout = group['_layout']
        percentages = policy['percentages']
        # A module percentage is node-local and is shared equally by all of
        # that module's actors placed on this physical node.
        role_instances: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = defaultdict(list)
        for role in group.get('roles', []):
            name = role['name']
            for replica_idx, slices in enumerate(layout['role_slices'][name]):
                local_ids_by_slice = layout['role_local_ids'][name][replica_idx]
                for slice_idx, bundle_idx in enumerate(slices):
                    if bundle_idx not in node_bundle_ids:
                        continue
                    bundle = next(b for b in node_bundles if b.bundle_index == bundle_idx)
                    offsets = local_ids_by_slice[slice_idx]
                    gpu_ids = tuple(bundle.local_accelerator_ids[i] for i in offsets)
                    key = f"role:{name}:{replica_idx}:{bundle_idx}"
                    role_instances[name].append((key, gpu_ids))
        for name, instances in role_instances.items():
            per_actor_percent = float(percentages[name]) / len(instances)
            consumers.extend(
                CpuConsumer(key, per_actor_percent, gpu_ids)
                for key, gpu_ids in instances
            )
        if group.get('memory_manager'):
            consumers.append(CpuConsumer(
                f"mm:{representative.bundle_index}",
                float(percentages['memory_manager']),
                tuple(physical_gpus),
            ))

        masks = plan_cpu_affinities(
            cores, consumers, gpu_numa,
            reserve_ratio=float(policy.get('reserve_percent', 100.0 / 6.0)) / 100.0,
        )
        node_plan: Dict[str, Dict[str, Any]] = {}
        for consumer in consumers:
            mask = masks.get(consumer.key, '')
            if not mask:
                logger.warning("Auto CPU affinity has no core for %s; leaving it unbound", consumer.key)
                continue
            mask_set = parse_cpu_list(mask)
            physical_count = sum(1 for core in cores if set(core.logical_cpus) & mask_set)
            node_plan[consumer.key] = {'affinity': mask, 'physical_cores': physical_count}
            logger.info("Auto CPU affinity %s: cpus=%s physical_cores=%d gpus=%s",
                        consumer.key, mask, physical_count, list(consumer.gpu_ids))
        for bundle in node_bundles:
            plan_by_bundle[bundle.bundle_index] = node_plan
    group['_cpu_affinity_plan'] = plan_by_bundle
    # Make the plan available through the existing layout argument passed to
    # _launch_one_role, including role-only restarts.
    group['_layout']['_cpu_affinity_plan'] = plan_by_bundle
    group['_layout']['_cpu_affinity_set_omp'] = bool(policy.get('set_omp_num_threads', True))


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
    Keep this allowlist narrow: these values are non-secret observability
    switches needed by both the actor and its MM subprocess.
    """

    # OMNI_FLOW_SHM_PREFIX is a run-scoped storage location, not merely a
    # diagnostic switch.  It must nevertheless be forwarded explicitly:
    # Ray actors intentionally do not inherit the driver's environment.  If
    # omitted, the MM subprocess falls back to the shared
    # /dev/shm/omni_flow directory, which may belong to another user/run.
    names = ("OMNI_FLOW_TRANSFER_DIAGNOSTICS", "OMNI_FLOW_SHM_PREFIX", "OMNI_FLOW_MM_RPC_DIAGNOSTICS",)
    return {
        name: value
        for name in names
        if (value := os.environ.get(name, "").strip())
    }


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
        # 拷贝一份 config 再改，绝不改传入的共享对象。
        # accelerator_visible_devices 只用于设置子进程环境，不传给 MemoryManager。
        # accelerator_kind 则是正式构造参数，用于选择 torch device 前缀。
        mm_config_for_cmd = dict(mm_config)
        visible_devices = mm_config_for_cmd.pop('accelerator_visible_devices', None)
        native_libstdcxx_preload = mm_config_for_cmd.pop(
            'native_libstdcxx_preload', None)
        cpu_affinity = mm_config_for_cmd.pop('cpu_affinity', None)
        omp_num_threads = mm_config_for_cmd.pop('omp_num_threads', None)
        cmd = self._build_cmd(
            mm_config_for_cmd, mm_name, redis_host, redis_port, redis_db,
            redis_password, info_file=self._info_file,
        )
        # Ray actor 调度时可能（基于 num_gpus 或 PG bundle）把
        # VISIBLE_DEVICES 限制到单卡，导致 MM 子进程看不到 PG 内的其它加速卡。
        # 这里显式构造子进程 env：拷贝当前 actor 环境，强制覆盖 VISIBLE_DEVICES 为
        # launch_mm_actor 计算出的「PG 同节点全部物理加速卡并集」，并设 NOSET=1
        # 防止下游 Ray API 再次改写。这样 MM 能在每张可见卡上分别 allocate HBM pool。
        _env = os.environ.copy()
        if native_libstdcxx_preload:
            # Pass through the serialized MM config as well as runtime_env.
            # Some Ray deployments sanitize LD_PRELOAD while constructing an
            # actor; the subprocess boundary is the final authoritative point
            # at which Mooncake's native extension needs this dependency.
            _env['LD_PRELOAD'] = str(native_libstdcxx_preload)
        _acc_kind_str = mm_config.get('accelerator_kind', 'GPU')
        _acc_kind = AcceleratorKind(_acc_kind_str) if isinstance(_acc_kind_str, str) else _acc_kind_str
        if visible_devices:
            # 可见设备相关 env（主键 + NOSET + NPU 运行时别名）统一由 helper 生成。
            _env.update(build_accelerator_visibility_env(_acc_kind, str(visible_devices)))
            logger.info(
                f"MM '{mm_name}' subprocess visible devices={visible_devices} "
                f"(kind={_acc_kind.value})"
            )
        if redis_password:
            _env['OMNI_FLOW_MM_REDIS_PASSWORD'] = redis_password
        if cpu_affinity:
            _env['OMNI_FLOW_CPU_AFFINITY'] = str(cpu_affinity)
        if omp_num_threads is not None:
            thread_count = str(omp_num_threads)
            for env_name in (
                'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS',
            ):
                _env[env_name] = thread_count
        logger.info(
            f"MM '{mm_name}' subprocess CPU affinity="
            f"{_env.get('OMNI_FLOW_CPU_AFFINITY', 'inherited')} "
            f"OMP_NUM_THREADS={_env.get('OMP_NUM_THREADS', 'inherited')} "
            f"native_libstdcxx_preload={'configured' if native_libstdcxx_preload else 'inherited'}"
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
        # 密码不进入命令行，避免通过 ps 或 /proc/<pid>/cmdline 泄露；由调用方
        # 通过仅对子进程可见的环境变量传递。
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

    def shutdown(self, timeout: float = 5.0) -> None:
        """显式停止 MM 子进程并清理端点文件。"""
        proc = getattr(self, '_proc', None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except Exception:
                proc.kill()
                proc.wait(timeout=timeout)
        info_file = getattr(self, '_info_file', None)
        if info_file:
            try:
                os.unlink(info_file)
            except OSError:
                pass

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
    mm_actor_start_timeout: int = 180,
    mm_info_timeout: int = 130,
) -> MMEndpoint:
    """在指定 bundle（节点）上启动一个 MemoryManagerActor 并等待就绪。

    mm_actor_start_timeout / mm_info_timeout 来自 resources.ray（RayConfig），
    由 launch_mm_actors 透传，不再读环境变量。
    """
    node_idx   = bundle.bundle_index
    mm_dict = dict(mm_dict)
    auto_plan = (mm_dict.pop('_cpu_affinity_plan', {}) or {}).get(node_idx, {})
    auto_mm = auto_plan.get(f"mm:{node_idx}")
    if auto_mm and not mm_dict.get('cpu_affinity'):
        mm_dict['cpu_affinity'] = auto_mm['affinity']
        if mm_dict.get('omp_num_threads') is None:
            mm_dict['omp_num_threads'] = auto_mm['physical_cores']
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
    _mm_env: Dict[str, str] = _memory_manager_native_preload_env()
    _mm_env.update(_memory_manager_observability_env())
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
        mm_config=mm_config_for_actor, mm_name=mm_name,
        redis_host=redis_host, redis_port=redis_port,
        redis_db=redis_db, redis_password=redis_password,
    )

    try:
        ray.get(actor.ping.remote(), timeout=mm_actor_start_timeout)
        pid = ray.get(actor.get_pid.remote())
        logger.info(f"MemoryManagerActor '{actor_name}' ready (pid={pid})")

        # 通过 Actor 内部轮询 info_file，等待 MM 完成启动，拿到实际 port 和 ipc_path。
        logger.info(f"Waiting for MM '{mm_name}' to write port/ipc_path...")
        mm_port, mm_ipc_path = ray.get(
            actor.get_mm_info.remote(timeout=float(mm_info_timeout - 10)),
            timeout=mm_info_timeout,
        )

        logger.info(
            f"MM '{mm_name}' info: port={mm_port}, ipc_path={mm_ipc_path}. "
            f"Checking TCP readiness..."
        )
        mm_host = "127.0.0.1"
        if bundle.node_id:
            for _n in ray.nodes():
                if _n.get("NodeID") == bundle.node_id and _n.get("Alive"):
                    _addr = _n.get("NodeManagerAddress")
                    if _addr:
                        mm_host = _addr
                    break
        _wait_mm_port_ready(mm_name, mm_port, mm_host=mm_host, timeout=30)
    except Exception as e:
        # actor handle 尚未进入外层 tracker；必须在本层回收 MM 子进程和 actor。
        try:
            ray.get(actor.shutdown.remote(), timeout=10)
        except Exception:
            pass
        try:
            ray.kill(actor, no_restart=True)
        except Exception:
            pass
        raise RuntimeError(f"Failed to start MM '{mm_name}': {e}") from e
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
    mm_actor_start_timeout: int = 180,
    mm_info_timeout: int = 130,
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
    mm_dict['_cpu_affinity_plan'] = group.get('_cpu_affinity_plan', {})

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
    except Exception:
        for actor in _unique_actors([ep.actor for ep in mm_by_node.values()]):
            try:
                ray.get(actor.shutdown.remote(), timeout=10)
            except Exception:
                pass
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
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
        return Role
    try:
        mod_path, cls_name = role_class_str.rsplit('.', 1)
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
    from omni_flow.deploy.launch.worker import (
        _claim_master_addr_port,
        _get_master_addr_port,
    )

    def fetch(excluded_ports):
        return ray.get(
            _get_master_addr_port.options(
                num_cpus=0,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg_info.pg,
                    placement_group_bundle_index=bundle_idx,
                ),
            ).remote(excluded_ports)
        )

    return _claim_master_addr_port(fetch)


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

    def block_until_all_workers_alive(self, timeout: int = 300) -> None:
        if not self._actors:
            return
        import time as _time
        start = _time.time()
        while _time.time() - start < timeout:
            try:
                results = ray.get(
                    [a.is_alive.remote() for a in self._actors], timeout=30
                )
                if all(results):
                    return
            except Exception:
                pass
            _time.sleep(2)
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
                ray.get(a.stop.remote(), timeout=10)
            except Exception:
                pass
            try:
                ray.kill(a)
            except Exception:
                pass
        self._actors.clear()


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
        logger.warning(
            f"Failed to plan KV-sync expected (continuing without it): {_e}",
            exc_info=True,
        )
        return {}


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

                parts = []
                if group_name:
                    parts += [f"group_{group_name}", f"grp_replica_{grp_replica_idx}"]
                parts += [
                    f"role_{role_name}",
                    f"ip_{master_addr}",
                    f"port_{master_port}",
                    f"replica_{rep_idx}",
                    f"node_{node_idx}",
                ]
                actor_name = "_".join(parts)

                log_dir = os.environ.get("OMNI_FLOW_LOG_DIR") or (
                    f"/tmp/omni-flow/user-{os.getuid()}/roles"
                )
                log_file = (
                    f"{log_dir}/{role_name}_replica{rep_idx}_rank{node_idx}.log"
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

                # Keep role subprocesses on the same run-owned SHM namespace
                # as their MemoryManager actor.  Ray runtime_env isolation
                # means this value cannot be expected to arrive by inheritance.
                shm_prefix = os.environ.get("OMNI_FLOW_SHM_PREFIX", "").strip()
                if shm_prefix:
                    env_vars["OMNI_FLOW_SHM_PREFIX"] = shm_prefix

                # 注入脚本型 role 专用环境变量：让子进程内的 RoleImpl 能读图路径、
                # redis、角色名等参数自行实例化。
                env_vars["OMNI_FLOW_ROLE"] = role_name
                env_vars["OMNI_FLOW_GRAPH_PATH"] = graph_path_for_env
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

                # KV barrier env（与 Python role 路径一致）
                if barrier_assignments:
                    asn = barrier_assignments.get(
                        (group_name, role_name, rep_idx)
                    )
                    if asn is not None and asn.barriers:
                        env_vars[ENV_KV_BARRIERS] = asn.env_value()

                # 透传 driver PYTHONPATH，使子进程能 import omni_flow 等项目子包。
                # 与 Python role 路径一致：driver PYTHONPATH 前置合并到已有值，
                # 而非 setdefault——避免 role_env_vars 里自带 PYTHONPATH 时把
                # driver 路径整个丢弃，导致子进程 import omni_flow 失败。
                driver_pythonpath = os.environ.get('PYTHONPATH', '')
                if driver_pythonpath:
                    existing = env_vars.get('PYTHONPATH', '')
                    env_vars['PYTHONPATH'] = (
                        f"{driver_pythonpath}{os.pathsep}{existing}"
                        if existing else driver_pythonpath
                    )

                actor = ShellRoleActor.options(
                    num_cpus=0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg_info.pg,
                        placement_group_bundle_index=bundle_idx,
                    ),
                    name=actor_name,
                    runtime_env={'env_vars': env_vars},
                ).remote(
                    role_name=role_name,
                    script_path=script_path,
                    env_vars=env_vars,
                    cwd=os.getcwd(),
                    name=actor_name,
                )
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


def _launch_roles(
    group: Dict[str, Any], pg_info: PlacementGroupInfo, grp_replica_idx: int,
    graph_config, raw_config: Dict,  # graph_config: str | List[str]
    redis_host: str, redis_port: int, redis_db: int, redis_password: Optional[str],
    mm_env_by_bundle: Optional[Dict[int, Dict[str, str]]] = None,
    app_config_path: Optional[str] = None,
    barrier_assignments: Optional[Dict[Tuple[str, str, int], "RoleBarrierAssignment"]] = None,
    kv_sync_expected_by_role_bundle: Optional[Dict[Tuple[int, str], int]] = None,
    worker_ready_timeout: int = 300,
    resource_config_path: Optional[str] = None,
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
            if first_error is not None:
                # 必须等同批 futures 全部结束并收集成功结果后再回滚，否则晚完成的
                # actor 会在清理之后才创建，从而逃出事务边界。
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
        if order != sorted_orders[-1]:
            logger.info(
                f"[_launch_roles] Group '{group_name}': waiting for batch order={order} "
                f"actors to be alive before starting next batch..."
            )
            for rname in batch_names:
                data = roles_data[rname]
                for wg in data['worker_groups']:
                    wg.block_until_all_workers_alive(timeout=worker_ready_timeout)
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
        # Query GCS first.  A role actor can legitimately spend tens of seconds
        # serving a streaming request with a single-concurrency method queue.
        # Calling ``is_alive.remote()`` in that case merely queues behind the
        # request and its timeout must not be interpreted as actor death.
        try:
            actor_id = getattr(actor, "_actor_id", None)
            if actor_id is not None:
                state = ray._private.state.actors(actor_id=actor_id.hex())
                if state:
                    record = next(iter(state.values()))
                    return record.get("State") == "ALIVE"
        except Exception:
            # Older Ray builds may not expose this private GCS query.  Retain
            # the previous RPC probe as a compatibility fallback.
            pass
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
        if self._stop.is_set():
            return
        logger.warning(f"[Monitor] MM '{self._group_name}' died → restarting entire group...")
        with self._lock:
            if self._stop.is_set():
                return
            # 先杀掉所有 Role Actor，再杀掉残留的存活 MM（按名重建时也会清理同名残留）
            self._kill_actors(self._role_actors)
            self._kill_actors(self._mm_actors)
            try:
                new_mm_actors, new_actors, new_role_actor_map = self._restart_group_fn()
                if self._stop.is_set():
                    self._kill_actors(list(new_actors))
                    self._kill_actors(list(new_mm_actors))
                    return
                self._mm_actors = list(new_mm_actors)
                self._role_actors[:] = new_actors
                # 整组重启后必须恢复按角色的 actor 映射，否则后续只会检查 MM，
                # Role 再次单独故障将永远无法被发现。
                self._role_actor_map = {
                    role_name: list(actors)
                    for role_name, actors in new_role_actor_map.items()
                }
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

        if self._stop.is_set():
            return
        logger.warning(
            f"[Monitor] Role '{role_name}' in group '{self._group_name}' died → restarting role only..."
        )
        with self._lock:
            if self._stop.is_set():
                return
            old_actors = self._role_actor_map.get(role_name, [])
            self._kill_actors(old_actors)
            try:
                new_actors = restart_fn()
                if self._stop.is_set():
                    self._kill_actors(list(new_actors))
                    return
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
                if not self._stop.is_set():
                    self._restart_group()
                continue

            # 2. MM 正常：逐角色检测，发现故障角色则独立重启
            with self._lock:
                role_map_snapshot = {k: list(v) for k, v in self._role_actor_map.items()}

            for role_name, actors in role_map_snapshot.items():
                if self._stop.is_set():
                    return
                if not actors:
                    continue
                dead = [a for a in actors if not self._is_actor_alive(a)]
                if dead and not self._stop.is_set():
                    logger.warning(
                        f"[Monitor] {len(dead)}/{len(actors)} actor(s) of role '{role_name}' "
                        f"in group '{self._group_name}' are dead"
                    )
                    self._restart_role(role_name)


# ---------------------------------------------------------------------------
# Main launch function
# ---------------------------------------------------------------------------

def _launch_impl(
    graph_config,  # str | List[str]：单图传字符串，多图传 list[path]
    resource_config: str,
    redis_host: str = "127.0.0.1",
    redis_port: int = 6379,
    redis_db: int = 0,
    redis_password: Optional[str] = None,
    resource_group_name: Optional[str] = None,
    ray_address: Optional[str] = None,
    app_config_path: Optional[str] = None,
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
    logger.info("Starting Omni-flow...")

    # 先解析 config，拿到 resources.ray（含 num_cpus / 超时等，全默认值）后再初始化 Ray。
    raw_config = parse_resource_config(resource_config)
    ray_cfg = raw_config.get('resources', {}).get('ray', {})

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
        logger.warning(
            f"Failed to read KV-pool barrier flags (continuing without them): {_e}",
            exc_info=True,
        )

    barrier_epoch_base = f"{time.time_ns()}-{os.getpid()}"

    def _plan_instance_barriers(
        group_config: Dict[str, Any], group_instance_idx: int, epoch_prefix: str,
    ) -> Dict[Tuple[str, str, int], RoleBarrierAssignment]:
        if not any(flag_map.values()):
            return {}
        epoch = f"{epoch_prefix}-grp{group_instance_idx}"
        try:
            assignments = plan_kv_barriers(
                groups=[group_config],
                role_needs_kv_pool_barrier=flag_map,
                epoch=epoch,
            )
            logger.info(
                f"KV-pool barriers for {group_config.get('name')}_{group_instance_idx} "
                f"(epoch={epoch}): {len(assignments)} participant(s)"
            )
            return assignments
        except Exception as _e:
            logger.warning(
                f"Failed to plan KV-pool barriers for "
                f"{group_config.get('name')}_{group_instance_idx}: {_e}",
                exc_info=True,
            )
            return {}

    all_roles: Dict[str, Dict[str, Any]] = {}
    monitors: List[GroupRestartMonitor] = []
    placement_groups: List[Any] = []
    all_mm_actors: List[Any] = []
    if _resource_tracker is not None:
        _resource_tracker.update({
            'roles': all_roles,
            'monitors': monitors,
            'mm_actors': all_mm_actors,
            'placement_groups': placement_groups,
        })

    for group in all_groups:
        group_name = group.get('name', 'unnamed')
        # min_group_count 表示该资源组需要启动的独立实例数；每份实例拥有独立 PG、
        # MM 和角色 actors。配置校验保证该值至少为 1。
        group_instance_count = int(group.get('min_group_count', 1))
        for grp_idx in range(group_instance_count):
            logger.info(f"Processing group '{group_name}' replica {grp_idx}")
            barrier_assignments = _plan_instance_barriers(
                group, grp_idx, barrier_epoch_base,
            )
            pg_info = create_placement_group(group, grp_idx)
            placement_groups.append(pg_info.pg)
            _plan_group_cpu_affinity(group, pg_info)

            mm_by_node = launch_mm_actors(
                group, pg_info, grp_idx,
                redis_host, redis_port, redis_db, redis_password,
                mm_actor_start_timeout=_mm_actor_start_timeout,
                mm_info_timeout=_mm_info_timeout,
            )
            mm_env_by_bundle = _mm_env_by_bundle(mm_by_node)
            kv_sync_expected_by_role_bundle = (
                _plan_kv_sync_expected_by_role_bundle(
                    mm_by_node, group, role_flags
                )
            )
            # 去重：mm_by_node 在物理 node_id 维度去重后，多个 bundle_index 可能映射
            # 到同一个 MMEndpoint，Monitor 不能重复持有同一个 actor handle。
            mm_actors = list({ep.actor_name: ep.actor for ep in mm_by_node.values()}.values())
            all_mm_actors.extend(mm_actors)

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

            def _make_restart_group(
                g, pg, idx, actors_ref, barrier_replanner, current_mm_env,
                current_kv_sync_expected,
            ):
                """整组重启并返回 MM、扁平 Role actors 及按角色映射。"""
                def fn():
                    new_mm_by_node = launch_mm_actors(
                        g, pg, idx, redis_host, redis_port, redis_db, redis_password,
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
                    )
                    new_role_actor_map = {name: list(data['actors']) for name, data in new_roles.items()}
                    new_actors = [a for actors in new_role_actor_map.values() for a in actors]
                    current_mm_env.clear()
                    current_mm_env.update(new_mm_env)
                    current_kv_sync_expected.clear()
                    current_kv_sync_expected.update(new_kv_sync_expected)
                    actors_ref.clear()
                    actors_ref.extend(new_actors)
                    return (
                        list({ep.actor_name: ep.actor for ep in new_mm_by_node.values()}.values()),
                        new_actors,
                        new_role_actor_map,
                    )
                return fn

            def _make_restart_role(
                g, pg, idx, role_cfg_item, cur_mm_env, cur_kv_sync_expected
            ):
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
                        barrier_assignments={},
                        kv_sync_expected_by_role_bundle=cur_kv_sync_expected,
                        resource_config_path=resource_config,
                    )
                    return data['actors']
                return fn

            mon = GroupRestartMonitor(
                group_name=f"{group_name}_{grp_idx}",
                mm_actors=mm_actors,         # 空列表表示无 MM，Monitor 跳过 MM 检测
                role_actors=grp_actors,
                restart_group_fn=_make_restart_group(
                    group, pg_info, grp_idx, grp_actors, replan_barriers,
                    mm_env_holder, kv_sync_expected_holder,
                ),
                restart_role_fns={
                    role_cfg_item['name']: _make_restart_role(
                        group, pg_info, grp_idx,
                        role_cfg_item,
                        mm_env_holder, kv_sync_expected_holder,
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
    # worker __init__ 含模型加载等重操作（NPU+NFS 首次加载可能数分钟），
    # 等待超时由 resources.ray.worker_ready_timeout_seconds 控制（秒，默认 300）；
    # 已在函数开头从 ray_cfg 读入 _worker_ready_timeout。
    for rname, data in all_roles.items():
        for wg in data['worker_groups']:
            wg.block_until_all_workers_alive(timeout=_worker_ready_timeout)
        logger.info(f"Role '{rname}': {len(data['actors'])} actor(s) ready")

    for mon in monitors:
        mon.start()

    logger.info(f"Launch complete: {len(all_roles)} roles, {len(monitors)} monitors")
    return {
        'roles': all_roles,
        'monitors': monitors,
        'mm_actors': all_mm_actors,
        'placement_groups': placement_groups,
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
    """按 Monitor → Role → MM → PG 的顺序尽力幂等清理启动资源。"""
    if not result:
        return
    for mon in result.get('monitors', []):
        try:
            if not mon.stop(timeout=35.0):
                logger.warning("Launch monitor did not stop before cleanup timeout")
        except Exception:
            logger.warning("Failed to stop launch monitor", exc_info=True)

    role_actors: List[Any] = []
    for data in result.get('roles', {}).values():
        role_actors.extend(data.get('actors', []))
    mm_actors = list(result.get('mm_actors', []))
    # Monitor 在重启后持有最新 actor handles，而 launch 初始结果仍指向旧 handles。
    # 清理时合并两者，避免已重启的 Role/MM 泄漏。
    for mon in result.get('monitors', []):
        role_actors.extend(getattr(mon, '_role_actors', []))
        mm_actors.extend(getattr(mon, '_mm_actors', []))

    # 先停止 Role，避免其在 MM 清理期间继续访问共享内存。
    for actor in _unique_actors(role_actors):
        try:
            ray.kill(actor, no_restart=True)
        except Exception:
            logger.warning("Failed to stop Role actor during launch cleanup", exc_info=True)

    # 只对明确记录为 MM 的 actor 调用 shutdown；不能根据方法名对自定义 Role
    # 做鸭子类型判断，否则可能触发业务自定义 shutdown 的非预期语义。
    for mm_actor in _unique_actors(mm_actors):
        try:
            ray.get(mm_actor.shutdown.remote(), timeout=10)
        except Exception:
            pass
        try:
            ray.kill(mm_actor, no_restart=True)
        except Exception:
            logger.warning("Failed to stop MM actor during launch cleanup", exc_info=True)

    for pg in result.get('placement_groups', []):
        try:
            ray.util.remove_placement_group(pg)
        except Exception:
            logger.warning("Failed to remove placement group during launch cleanup", exc_info=True)


def launch(*args, **kwargs) -> Dict[str, Any]:
    """事务式启动包装：失败时回收已创建的 MM 和 placement groups。"""
    tracker: Dict[str, Any] = {}
    try:
        return _launch_impl(*args, _resource_tracker=tracker, **kwargs)
    except Exception:
        shutdown_launch_result(tracker)
        raise
