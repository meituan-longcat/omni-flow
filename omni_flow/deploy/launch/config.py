"""
资源配置（v2 schema）：YAML 解析、Pydantic 校验、PG 形状推算与 layer 切片。

字段定义、校验规则、推算逻辑详见同目录 SCHEMA_V2.md。

Public API:
    parse_resource_config(path)                   加载并归一化 YAML（推荐入口）
    sort_groups_by_label_selector(groups)         按 label_selector 特异性排序
    ResourceConfig / ResourceGroupConfig / ...    Pydantic 模型
    AcceleratorKind                               枚举（保留，给 worker.py 用）
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES   本地 Ray plasma 平台默认值

启动流程使用约定：
    cfg = parse_resource_config('resource.yaml')
    for group in cfg['resources']['resource_groups']:
        # group 内已注入 _layout（PG 形状 + 每 role 的 bundle 切片表）
        group['_layout']['acc_per_node']
        group['_layout']['num_nodes']
        group['_layout']['role_slices'][role_name]   # [[bundle_idx,...], ...] per replica
"""

import yaml
from enum import Enum
from functools import cmp_to_key
from typing import Dict, List, Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator, ValidationError

from omni_flow.utils import logging
logger = logging.getLogger('omni_flow.launch.config')


# Ray derives its plasma store from host RAM. On shared machines that can be
# much larger than /dev/shm and compete with OmniFlow's MemoryManager pools.
# This is a local-cluster platform default, not a per-model tuning parameter.
DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES = 2 * 1024**3


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AcceleratorKind(str, Enum):
    GPU = "GPU"
    NPU = "NPU"
    TPU = "TPU"


# ---------------------------------------------------------------------------
# v1 → v2 迁移检测
# ---------------------------------------------------------------------------

_V1_GROUP_FIELDS = {
    'num_nodes':             "已删除：由 roles[].resource 反推。详见 SCHEMA_V2.md §3",
    'accelerators_per_node': "已删除：由 roles[].resource 反推。详见 SCHEMA_V2.md §3",
    'cpus_per_node':         "已删除：bundle CPU 由 role.resource.cpu 累加。详见 SCHEMA_V2.md §3",
    'group_replicas':        "已删除：直接使用 role.resource.replicas。详见 SCHEMA_V2.md §3",
}

_V1_ROLE_FIELDS = {
    'replicas':  "已迁移：写入 roles[].resource.replicas",
    'resources': "已改名（复数→单数）：写为 roles[].resource",
    'placement': "已删除：物理卡分配自动；同卡共享请使用 roles[].resource.layer",
}


def _check_v1_group_fields(group: Dict[str, Any], group_idx: int) -> None:
    for k, hint in _V1_GROUP_FIELDS.items():
        if k in group:
            raise ValueError(
                f"[Config] resource_groups[{group_idx}] ({group.get('name', '?')}): "
                f"字段 `{k}` {hint}"
            )


def _check_v1_role_fields(role: Dict[str, Any], group_idx: int, role_idx: int) -> None:
    for k, hint in _V1_ROLE_FIELDS.items():
        if k in role:
            raise ValueError(
                f"[Config] resource_groups[{group_idx}].roles[{role_idx}] "
                f"({role.get('name', '?')}): 字段 `{k}` {hint}"
            )


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class StrictConfigModel(BaseModel):
    """配置模型基类：拒绝未知字段，避免拼写错误静默退回默认值。"""

    model_config = ConfigDict(extra='forbid')


class MemoryManagerConfig(StrictConfigModel):
    """MemoryManager 正式支持的可配置参数。"""

    hbm_capacity_gb: List[float] = Field(default_factory=list)
    cpu_capacity_gb: float = Field(default=4.0, ge=0)
    global_params_cpu_radio: float = Field(
        default=0.0,
        ge=0,
        description="CPU L2 capacity divided by GPU L1 capacity; 0 disables L2",
    )
    global_params_ssd_radio: float = Field(
        default=0.0,
        ge=0,
        description="SSD L3 capacity divided by GPU L1 capacity; 0 disables L3",
    )
    global_params_ssd_path: Optional[str] = None
    # Redis metadata isolation. ``global_params_namespace`` is useful when
    # identical model weights are mounted at different paths across nodes;
    # otherwise the canonicalized model path derives a stable namespace.
    global_params_namespace: Optional[str] = None
    global_params_model_path: Optional[str] = None
    disaggregation_ib_device: str = Field(default="")
    # RoCE GID tables are host-local.  The matching NIC can use a different
    # GID index on each physical node, so this must be scoped to the memory
    # manager resource group rather than supplied as one driver-wide env var.
    disaggregation_gid_index: Optional[int] = Field(default=None, ge=0)
    # Fractional GiB values let deployments accommodate RDMA providers with a
    # sub-GiB per-registration limit while keeping the setting human-readable.
    transfer_engine_chunk_size_limit_gb: float = Field(default=8, gt=0)
    # Global-parameter transfer scheduling.  All durations are explicitly
    # configurable here because this is a strict model: constructor-only
    # kwargs would otherwise be rejected before the MemoryManager subprocess
    # is launched.
    # None preserves the SlotsManager environment fallback and keeps runtime
    # defaults in one place. Effective defaults are offload=100ms and
    # upload=500ms.
    offload_timeout_s: Optional[float] = Field(default=None, ge=0)
    upload_timeout_s: Optional[float] = Field(default=None, ge=0)
    # Effective defaults are strict=true and a dedicated 5s reconciliation
    # wait budget.
    offload_metadata_strict: Optional[bool] = None
    offload_metadata_reconcile_timeout_s: Optional[float] = Field(
        default=None, ge=0)
    transfer_batch_window_ms: float = Field(default=2.0, ge=0)
    offload_batch_window_ms: Optional[float] = Field(default=None, ge=0)
    upload_batch_window_ms: Optional[float] = Field(default=None, ge=0)
    remote_copy_batch_window_ms: Optional[float] = Field(default=None, ge=0)
    # Preload notifications are first coalesced per session, then a bounded
    # number of compatible session mailboxes are combined before the native
    # Transfer Engine call.  Keep these controls in the strict deployment
    # schema so examples can tune receiver pressure without environment-only
    # overrides.
    preload_max_concurrency: int = Field(default=8, ge=1)
    preload_dispatch_batch_max: int = Field(default=32, ge=1)
    preload_mailbox_max_pages: int = Field(default=4096, ge=1)
    notify_batch_window_ms: float = Field(default=10.0, gt=0)

    # Fixed-address remote TP-reshard staging arenas.  ``buffer_mb`` is per
    # visible GPU; setting it to zero disables the staged mismatch path while
    # preserving exact-layout direct copies.
    remote_staging_buffer_mb: float = Field(default=64.0, ge=0)
    remote_staging_chunk_mb: float = Field(default=4.0, gt=0)
    remote_staging_timeout_s: float = Field(default=0.0, ge=0)
    remote_copy_timeout_s: float = Field(default=30.0, ge=0)

    # Periodic hysteretic demotion shares the OFFLOAD lane with request-driven
    # capacity work.  Global default remains disabled. Runtime always requires
    # strict metadata ACK and both withdraw/republish callbacks; requiring an
    # alternate complete provider is derived per GlobalParameters definition.
    watermark_offload_enabled: bool = False
    watermark_trigger_free_ratio: float = Field(default=0.10, ge=0, le=1)
    watermark_target_free_ratio: float = Field(default=0.20, ge=0, le=1)
    watermark_interval_s: float = Field(default=0.10, gt=0)
    watermark_max_slots_per_task: int = Field(default=32, ge=1)
    log_level: str = Field(default="INFO")
    cpu_affinity: Optional[str] = None
    omp_num_threads: Optional[int] = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_global_params_namespace(self):
        if not self.global_params_namespace and not self.global_params_model_path:
            raise ValueError(
                "memory_manager must set global_params_namespace or "
                "global_params_model_path to isolate Redis metadata"
            )
        return self

    @model_validator(mode="after")
    def validate_watermark_hysteresis(self):
        if self.watermark_target_free_ratio < self.watermark_trigger_free_ratio:
            raise ValueError(
                "watermark_target_free_ratio must be >= "
                "watermark_trigger_free_ratio"
            )
        if (self.watermark_offload_enabled
                and self.offload_metadata_strict is False):
            raise ValueError(
                "watermark_offload_enabled requires "
                "offload_metadata_strict=true"
            )
        return self

    @field_validator('log_level')
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"log_level={value!r} 非法，取值必须 ∈ {sorted(allowed)}")
        return normalized


class CpuAffinityConfig(BaseModel):
    """Node-local automatic CPU partition policy, expressed as percentages."""
    enabled: bool = False
    # Percentage reserved for Ray/Redis/system. Remaining physical cores are
    # divided according to ``percentages`` (which must total 100%).
    reserve_percent: float = Field(default=100.0 / 6.0, ge=0, lt=100)
    percentages: Dict[str, float] = Field(default_factory=dict)
    set_omp_num_threads: bool = True

    @model_validator(mode='after')
    def validate_percentages(self):
        if not self.enabled:
            return self
        if not self.percentages:
            raise ValueError("cpu_affinity.percentages 不能为空")
        invalid = {name: value for name, value in self.percentages.items() if value <= 0 or value > 100}
        if invalid:
            raise ValueError(f"cpu_affinity.percentages 必须在 (0, 100]：{invalid}")
        total = sum(self.percentages.values())
        if abs(total - 100.0) > 1e-6:
            raise ValueError(f"cpu_affinity.percentages 总和必须为 100，当前为 {total}")
        return self


class RayConfig(StrictConfigModel):
    """Ray 集群与启动相关配置（顶层 resources.ray）。

    所有字段都有框架默认值，用户不配置即可直接运行；需要覆盖时在
    resource.yaml 的 resources.ray 段显式给定即可，无需环境变量。

        resources:
          ray:
            local_num_cpus: 16
            worker_ready_timeout_seconds: 1800
          resource_groups:
            ...
    """
    # 显式 Ray head 地址；None 则先尝试连本地已有集群，失败再单机启动。
    # CLI --ray-address 优先级高于此字段。
    address: Optional[str] = None
    # 单机启动时给 ray.init 的 num_cpus。限制它会同步降低 raylet 的
    # --maximum_startup_concurrency 和 --num_prestart_python_workers，避免在
    # NFS venv 上一口气 fork 几百个 worker 冷启 import 把节点打挂。None=Ray 自动探测。
    local_num_cpus: Optional[int] = Field(default=None, ge=1)
    # 单机启动时给 ray.init 的 object_store_memory（字节）。框架默认限制为
    # 2 GiB，避免 Ray 按机器总内存推导出过大的 plasma store，把共享机有限的
    # /dev/shm 吃满。这里只保留给部署运维的高级覆盖；模型 example 通常不应
    # 重复配置。仅对本地新建集群（包括 --ray-address local）生效；连接既有或
    # 远端集群时不能修改对方 object store。
    object_store_memory_bytes: Optional[int] = Field(
        default=DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
        ge=75 * 1024 * 1024,
    )
    # 未指定 address 时是否先尝试连接已有本地集群（address='auto'）。
    connect_existing: bool = True
    # MemoryManagerActor ping 就绪等待超时（秒）。NPU+NFS 首次 import
    # torch_npu/sglang 可能很慢，默认放宽。
    mm_actor_start_timeout_seconds: int = Field(default=180, ge=1)
    # MM 子进程写回 port/ipc_path 的等待超时（秒）。外层 ray.get 比 MM 内部
    # 轮询多 10s 余量，故下限 11。
    mm_info_timeout_seconds: int = Field(default=130, ge=11)
    # worker __init__（含模型加载）就绪等待超时（秒）。NPU+NFS 首次加载可能数分钟。
    worker_ready_timeout_seconds: int = Field(default=300, ge=1)


class ResourceSpec(StrictConfigModel):
    """role 的资源声明（v2 聚合字段）。"""
    replicas: int = Field(default=1, ge=1)
    accelerator: float = Field(default=0.0, ge=0)
    nodes: int = Field(default=1, ge=1)
    cpu: float = Field(default=0.0, ge=0)
    layer: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def validate_resource(self):
        if self.cpu == 0 and self.accelerator == 0:
            raise ValueError("Role.resource 必须声明 cpu 或 accelerator 至少一项 > 0")

        # CPU-only：忽略 layer/nodes 的语义警告，但允许字段存在（默认值即可）
        if self.accelerator == 0:
            return self

        is_int = float(self.accelerator).is_integer()

        # 整除规则
        if is_int:
            if int(self.accelerator) % self.nodes != 0:
                raise ValueError(
                    f"accelerator={self.accelerator} 不能被 nodes={self.nodes} 整除"
                )

        # 跨节点禁用小数
        if not is_int and self.nodes > 1:
            raise ValueError(
                f"accelerator={self.accelerator} 是小数，不允许 nodes>1（跨节点共享语义复杂，先禁用）"
            )

        # 小数仅允许在 layer >= 1
        if not is_int and self.layer == 0:
            raise ValueError(
                f"accelerator={self.accelerator} 是小数，仅允许 layer>=1 使用（layer 0 必须整数）"
            )

        return self


class RoleConfig(StrictConfigModel):
    name: str = Field(..., min_length=1)
    # role_class 既可指向 Python 类（"module.path.ClassName"），也可指向脚本
    # 文件路径（以 .sh / .py 结尾）。框架在 launch 时按后缀分流：
    #   - .sh → bash 执行该脚本（如启动 tritonserver）
    #   - .py → python 执行该脚本
    #   - 其他 → 视为 Python module.Class，走 Ray Actor 实例化路径
    # 脚本启动的 role 内部需自行 import 并实例化 RoleImpl（通过环境变量接收
    # graph_path / redis 等参数），注册服务发现后即可直接调用 graph_call。
    role_class: Optional[str] = None
    resource: ResourceSpec
    ray_actor_options: Optional[Dict[str, Any]] = None


class ResourceGroupConfig(StrictConfigModel):
    name: str = Field(..., min_length=1)
    accelerator_kind: AcceleratorKind = Field(default=AcceleratorKind.GPU)
    accelerator_type: Optional[str] = None
    min_group_count: int = Field(default=1, ge=1)
    label_selector: Optional[Dict[str, str]] = None
    # Ray placement group 调度策略覆盖（默认按 layout 自动推断，见 launch._ray_strategy）。
    # 取值 ∈ {PACK, SPREAD, STRICT_PACK, STRICT_SPREAD}；显式给定时优先级最高。
    # 想硬保证每个 bundle 落到不同物理节点（真跨机），写 STRICT_SPREAD。
    placement_strategy: Optional[str] = None
    cpu_affinity: CpuAffinityConfig = Field(default_factory=CpuAffinityConfig)
    memory_manager: Optional[MemoryManagerConfig] = None
    # group 级应用配置路径；CLI --config-path 优先级更高。
    config_path: Optional[str] = None
    roles: List[RoleConfig] = Field(..., min_length=1)

    @field_validator('placement_strategy')
    @classmethod
    def validate_placement_strategy(cls, v):
        if v is None:
            return v
        allowed = {"PACK", "SPREAD", "STRICT_PACK", "STRICT_SPREAD"}
        norm = str(v).strip().upper()
        if norm not in allowed:
            raise ValueError(
                f"placement_strategy={v!r} 非法，取值必须 ∈ {sorted(allowed)}"
            )
        return norm

    @model_validator(mode='after')
    def validate_cpu_affinity_modules(self):
        if not self.cpu_affinity.enabled:
            return self
        expected = {role.name for role in self.roles}
        if self.memory_manager is not None:
            expected.add('memory_manager')
        configured = set(self.cpu_affinity.percentages)
        if configured != expected:
            raise ValueError(
                "cpu_affinity.percentages 必须逐一配置本组所有模块；"
                f"缺少={sorted(expected - configured)}，多余={sorted(configured - expected)}"
            )
        return self

    @field_validator('roles')
    @classmethod
    def validate_unique_role_names(cls, roles):
        names = [r.name for r in roles]
        if len(names) != len(set(names)):
            dups = {n for n in names if names.count(n) > 1}
            raise ValueError(f"Duplicate role names: {dups}")
        return roles


class ResourceConfig(StrictConfigModel):
    resource_groups: List[ResourceGroupConfig] = Field(..., min_length=1)

    @field_validator('resource_groups')
    @classmethod
    def validate_unique_group_names(cls, groups):
        names = [g.name for g in groups]
        if len(names) != len(set(names)):
            dups = {n for n in names if names.count(n) > 1}
            raise ValueError(f"Duplicate resource group names: {dups}")
        return groups


# ---------------------------------------------------------------------------
# Layout 推算：PG 形状 + role 切片
# ---------------------------------------------------------------------------

def _next_bundle_with_room(
    used: List[int], start: int, needed: int, cap: int, total: int,
) -> Optional[int]:
    """从 start 起轮询，找到第一个剩余空位 >= needed 的 bundle 索引（round-robin）。

    用于「单 bundle 子集模式」的多 replica 跨节点均匀分布：同一 role 的副本、
    乃至同 layer 内多个子集 role 的副本，按节点顺序轮流落点，尽量摊到不同节点。
    找不到返回 None。
    """
    for off in range(total):
        b = (start + off) % total
        if used[b] + needed <= cap:
            return b
    return None


def _find_empty_bundle_run(used: List[int], needed: int, total: int) -> Optional[int]:
    """找连续 needed 个完全空闲（used==0）bundle 的起始索引，找不到返回 None。

    用于「整 bundle 模式」（acc >= acc_per_node，如 TP 跨卡）的严格 bundle 对齐：
    与子集模式共用同一份 used 占用表，整 bundle 要求整节点空闲。
    """
    run = 0
    for b in range(total):
        if used[b] == 0:
            run += 1
            if run == needed:
                return b - needed + 1
        else:
            run = 0
    return None


def _compute_group_layout(group: Dict[str, Any]) -> Dict[str, Any]:
    """根据 group 的 roles 推算 PG 形状与各 role 的 bundle 切片。

    返回结构：
        {
          'acc_per_node': int,       # PG 单 bundle 的卡数
          'num_nodes':    int,       # PG bundle 数（=物理节点数仅当 STRICT_SPREAD；见 launch._ray_strategy）
          'acc_total':    int,       # acc_per_node * num_nodes
          'role_slices':  {role_name: [[bundle_idx, ...], ...]},
              # 每 replica 占的 bundle 索引（决定 actor 数量与落点）
          'role_local_ids': {role_name: [[[local_id, ...], ...], ...]},
              # 每 replica 在每个 bundle 内拿到的 local cuda id 子集
              # outer = replicas, mid = 与 role_slices[role][rep] 同序的 bundle, inner = 该 bundle 内的 local id
              # 同 layer 多 role 共占同一 bundle 时按 yaml 顺序顺次切分这些 local id
        'role_layers':  {role_name: int},  # 归一化后的 layer 编号
        'cpu_per_bundle': [float], # 各 bundle 的 CPU 资源，用于 PG 申请

        }
    """
    roles = group['roles']

    # 1. 收集 GPU role 的原始 layer 集合（CPU-only 不参与 layer）
    gpu_roles = [r for r in roles if r['resource']['accelerator'] > 0]
    if not gpu_roles:
        # 纯 CPU group：返回最小化 layout，仍需要 1 个 bundle 给 CPU role 落脚
        cpu_total = sum(
            r['resource'].get('cpu', 0) * r['resource']['replicas'] for r in roles
        )
        return {
            'acc_per_node':    0,
            'num_nodes':       1,
            'acc_total':       0,
            'role_slices':     {r['name']: [[0]] * r['resource']['replicas'] for r in roles},
            'role_local_ids':  {r['name']: [[[]]] * r['resource']['replicas'] for r in roles},
            'role_layers':     {r['name']: 0 for r in roles},
            'cpu_per_bundle':  [max(cpu_total, 1.0)],
        }

    raw_layers = sorted({r['resource']['layer'] for r in gpu_roles})
    layer_map: Dict[int, int] = {raw: norm for norm, raw in enumerate(raw_layers)}

    # 2. 校验 layer 0 存在 GPU role
    if 0 not in layer_map.values():  # 归一化后 0 必存在；这里是冗余保险
        raise ValueError(f"group '{group['name']}': 归一化后未发现 layer 0，请检查 yaml")

    # 3. layer 0 的 role 切片（决定 PG 形状）
    layer0_roles = [r for r in gpu_roles if layer_map[r['resource']['layer']] == 0]
    per_node_set = {
        int(r['resource']['accelerator']) // r['resource']['nodes']
        for r in layer0_roles
    }
    if len(per_node_set) > 1:
        raise ValueError(
            f"group '{group['name']}': layer 0 内不同 role 的"
            f" accelerator/nodes 不一致 ({sorted(per_node_set)})；"
            f"PG 单 bundle 卡数必须唯一，请调整使所有 layer-0 role 的 (accelerator/nodes) 相等"
        )
    layer0_per_node = per_node_set.pop()
    if layer0_per_node <= 0:
        raise ValueError(
            f"group '{group['name']}': layer 0 推算出 acc_per_node={layer0_per_node}，请检查 yaml"
        )

    pg_num_nodes = sum(
        int(r['resource']['accelerator']) // layer0_per_node * r['resource']['replicas']
        for r in layer0_roles
    )
    layer0_acc_total = layer0_per_node * pg_num_nodes

    # 4. 切 layer 0：按 yaml role 出现顺序 + replica 顺序，逐段分 bundle
    #    layer 0 每 role 整数个 bundle，每 bundle 独占 → local_ids 取 bundle 内全部本地卡
    role_slices: Dict[str, List[List[int]]] = {}
    role_local_ids: Dict[str, List[List[List[int]]]] = {}
    full_local = list(range(layer0_per_node))
    cursor = 0
    for r in layer0_roles:
        spec = r['resource']
        replica_bundles, replica_local_ids = [], []
        for _ in range(spec['replicas']):
            slc = list(range(cursor, cursor + spec['nodes']))
            replica_bundles.append(slc)
            replica_local_ids.append([list(full_local) for _ in slc])
            cursor += spec['nodes']
        role_slices[r['name']] = replica_bundles
        role_local_ids[r['name']] = replica_local_ids

    if cursor != pg_num_nodes:
        raise ValueError(
            f"group '{group['name']}': 切片游标 {cursor} != PG bundle 数 {pg_num_nodes}，"
            f"layer 0 内部 role 形状不一致"
        )

    # 5. 非 0 layer：同 layer 内多 role 按 yaml 顺序在 PG 全部卡上顺次瓜分
    #    - 单 replica 跨多 bundle 时严格 bundle 对齐：acc 必须是 acc_per_node 整数倍
    #    - 单 replica 占 < 1 bundle 时只在当前 bundle 内切 local cuda id
    #    - 不校验 Σ(acc) 与 layer-0 总卡的关系（允许浪费），只校验不超出
    for layer_norm in range(1, len(raw_layers)):
        layer_roles = [r for r in gpu_roles if layer_map[r['resource']['layer']] == layer_norm]

        # per_node 上限：每副本每节点卡数 ≤ layer 0
        for r in layer_roles:
            spec = r['resource']
            per_node = spec['accelerator'] / spec['nodes']
            if per_node > layer0_per_node + 1e-9:
                raise ValueError(
                    f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                    f"单节点卡数 {per_node} > layer 0 ({layer0_per_node})"
                )

        # 每 bundle 已切出的 local id 数（子集模式与整 bundle 模式共用同一份占用表）。
        # 子集模式的多 replica 按 round-robin 跨 bundle 均匀分布（rr 在同 layer 内跨 role
        # 持续推进，使同一 role 的副本、以及多个子集 role 的副本尽量摊到不同节点）。
        used = [0] * pg_num_nodes
        rr = 0
        for r in layer_roles:
            spec = r['resource']
            acc = spec['accelerator']
            is_int_acc = float(acc).is_integer()
            replica_bundles, replica_local_ids = [], []

            for _ in range(spec['replicas']):
                if is_int_acc and int(acc) >= layer0_per_node:
                    # 整 bundle 模式：严格 bundle 对齐，需连续 bundles_needed 个整节点空闲
                    if int(acc) % layer0_per_node != 0:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"accelerator={acc} 跨 bundle 必须是 acc_per_node={layer0_per_node} 的整数倍"
                        )
                    bundles_needed = int(acc) // layer0_per_node
                    # layer≥1 honor nodes：跨节点 replica 必须每节点占满 1 bundle，
                    # 即 accelerator/nodes == acc_per_node ⇒ bundles_needed == nodes。
                    # 否则 nodes 会被静默忽略，导致用户预期的跨节点数与实际占用不符。
                    if spec['nodes'] > 1 and bundles_needed != spec['nodes']:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"跨节点需每节点占满 1 bundle（accelerator/nodes 必须 == "
                            f"acc_per_node={layer0_per_node}）：当前 nodes={spec['nodes']} 但 "
                            f"accelerator={acc} 实际只占 {bundles_needed} 个 bundle"
                        )
                    start = _find_empty_bundle_run(used, bundles_needed, pg_num_nodes)
                    if start is None:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"需要连续 {bundles_needed} 个整 bundle，但 PG 共 {pg_num_nodes} 个 bundle "
                            f"已无足够连续空闲（used={used}）"
                        )
                    slc = list(range(start, start + bundles_needed))
                    for b in slc:
                        used[b] = layer0_per_node  # 整节点占满
                    replica_bundles.append(slc)
                    replica_local_ids.append([list(full_local) for _ in slc])
                    rr = (start + bundles_needed) % pg_num_nodes
                else:
                    # 单 bundle 内子集模式（acc < acc_per_node 或小数）：round-robin 选 bundle
                    # 子集模式占不满 1 个 bundle，天然无法跨节点，nodes>1 是语义错配。
                    if spec['nodes'] > 1:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"子集模式（accelerator={acc} < acc_per_node={layer0_per_node}）"
                            f"不支持 nodes={spec['nodes']}>1（单 replica 占不满 1 bundle，无法跨节点）"
                        )
                    if is_int_acc:
                        ids_needed = int(acc)
                    else:
                        # 小数 acc：1 张卡共享，占用 1 个 local id 槽
                        ids_needed = 1
                    if ids_needed > layer0_per_node:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"单 replica 需 {ids_needed} 卡 > 单 bundle {layer0_per_node} 卡，"
                            f"应改用 acc>=acc_per_node 的整 bundle 模式"
                        )
                    b = _next_bundle_with_room(used, rr, ids_needed, layer0_per_node, pg_num_nodes)
                    if b is None:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"超出 PG 容量（{pg_num_nodes} 个 bundle 均无 {ids_needed} 卡空位，used={used}）"
                        )
                    local_ids = list(range(used[b], used[b] + ids_needed))
                    used[b] += ids_needed
                    rr = (b + 1) % pg_num_nodes  # 下个 replica 优先换下一个 node
                    replica_bundles.append([b])
                    replica_local_ids.append([local_ids])

            role_slices[r['name']] = replica_bundles
            role_local_ids[r['name']] = replica_local_ids

    # 6. CPU-only role 默认落 bundle-0；随后按每个实际 actor 的落点逐 bundle
    # 累加 CPU。这样既不会漏掉 accelerator role 声明的 CPU，也不会把只落在
    # bundle-0 的 CPU-only role 重复申请到所有 bundle。
    role_layers = {r['name']: layer_map[r['resource']['layer']] for r in gpu_roles}
    for r in roles:
        if r['resource']['accelerator'] == 0:
            role_slices[r['name']]    = [[0]] * r['resource']['replicas']
            role_local_ids[r['name']] = [[[]]] * r['resource']['replicas']
            role_layers[r['name']] = 0

    cpu_per_bundle = [0.0] * pg_num_nodes
    for r in roles:
        cpu = float(r['resource'].get('cpu', 0) or 0)
        if cpu <= 0:
            continue
        for replica_bundles in role_slices[r['name']]:
            for bundle_idx in replica_bundles:
                cpu_per_bundle[bundle_idx] += cpu
    # Ray actor 本身以 num_cpus=0 调度，但每个 PG bundle 至少保留 1 CPU，保证
    # 探测 task、MM actor 等控制面任务可被调度。
    cpu_per_bundle = [max(cpu, 1.0) for cpu in cpu_per_bundle]

    return {
        'acc_per_node':    layer0_per_node,
        'num_nodes':       pg_num_nodes,
        'acc_total':       layer0_acc_total,
        'role_slices':     role_slices,
        'role_local_ids':  role_local_ids,
        'role_layers':     role_layers,
        'cpu_per_bundle':  cpu_per_bundle,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_resource_config(resource_config_path: str) -> Dict[str, Any]:
    """加载、校验并推算资源配置 YAML（v2 schema）。

    YAML 里的 ``${VAR}`` 在加载时用 ``os.environ`` 展开。

    返回 dict：原始 yaml 结构 + 每个 group 注入 ``_layout`` 字段（PG 形状 + role 切片）。
    """
    logger.info(f"Loading resource config: {resource_config_path}")

    with open(resource_config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    from omni_flow.utils.config_utils import replace_yaml_with_envs
    config = replace_yaml_with_envs(data=config)

    if not config or 'resources' not in config:
        raise ValueError("Configuration must contain 'resources' section")

    resource_groups = config['resources'].get('resource_groups')
    if not resource_groups:
        raise ValueError("'resource_groups' cannot be empty")

    # Phase 1: v1 字段检测（早失败 + 友好提示）
    for g_idx, group in enumerate(resource_groups):
        _check_v1_group_fields(group, g_idx)
        for r_idx, role in enumerate(group.get('roles', [])):
            _check_v1_role_fields(role, g_idx, r_idx)

    # Phase 2: Pydantic 校验 + 默认值填充（用 dump 替换原 dict）
    normalized_groups = []
    for g_idx, group in enumerate(resource_groups):
        try:
            model = ResourceGroupConfig(**group)
        except ValidationError as e:
            msgs = [
                f"  Group {g_idx} -> {' -> '.join(str(l) for l in err['loc'])}: {err['msg']}"
                for err in e.errors()
            ]
            raise ValueError("Config validation failed:\n" + "\n".join(msgs)) from e
        normalized_groups.append(model.model_dump(mode='python'))

    # Phase 3: 推算 layout 并注入
    for group in normalized_groups:
        group['_layout'] = _compute_group_layout(group)

    config['resources']['resource_groups'] = normalized_groups
    resource_groups = normalized_groups

    # Phase 4: 归一化顶层 ray 段（缺省即全默认），校验 + 填充默认值后回写。
    try:
        ray_model = RayConfig(**(config['resources'].get('ray') or {}))
    except ValidationError as e:
        msgs = [
            f"  ray -> {' -> '.join(str(l) for l in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        raise ValueError("Ray config validation failed:\n" + "\n".join(msgs)) from e
    config['resources']['ray'] = ray_model.model_dump(mode='python')

    logger.info(f"Config loaded: {len(resource_groups)} resource group(s)")
    for g in resource_groups:
        layout = g['_layout']
        logger.info(
            f"  group='{g['name']}': PG acc_total={layout['acc_total']} "
            f"({layout['num_nodes']} bundle × {layout['acc_per_node']} acc/bundle), "
            f"layers={sorted(set(layout['role_layers'].values()))}"
        )

    return config


# ---------------------------------------------------------------------------
# Scheduler: sort resource groups by label_selector specificity
# ---------------------------------------------------------------------------

def _compare_label_priority(ls1: Dict, ls2: Dict) -> int:
    ls1, ls2 = ls1 or {}, ls2 or {}
    if not ls1 and not ls2:
        return 0
    if not ls1:
        return 1
    if not ls2:
        return -1
    ls1_in_ls2 = all(ls2.get(k) == v for k, v in ls1.items())
    ls2_in_ls1 = all(ls1.get(k) == v for k, v in ls2.items())
    if ls1_in_ls2 and ls2_in_ls1:
        return 0
    if ls2_in_ls1:
        return -1
    if ls1_in_ls2:
        return 1
    return 0


def sort_groups_by_label_selector(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 label_selector 特异性降序排列资源组（越细粒度越优先分配）。"""
    def cmp(g1, g2):
        return _compare_label_priority(g1.get('label_selector') or {}, g2.get('label_selector') or {})
    return sorted(groups, key=cmp_to_key(cmp))
