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

import math
import os
import yaml
from enum import Enum
from functools import cmp_to_key
from typing import Dict, List, Any, Optional, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator, ValidationError

from omni_flow.utils import logging
from omni_flow.deploy.launch.defaults import (
    DEFAULT_CLUSTER_NODE_EVICT_GRACE_S,
    DEFAULT_CLUSTER_RECONCILE_COOLDOWN_S,
    DEFAULT_HEALTH_CHECK_INTERVAL_S,
    DEFAULT_HEALTH_FAILURE_THRESHOLD,
    DEFAULT_HEALTH_FAILURE_WINDOW_S,
    DEFAULT_HEALTH_PROBE_TIMEOUT_S,
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    DEFAULT_MM_ACTOR_START_TIMEOUT_S,
    DEFAULT_MM_INFO_TIMEOUT_S,
    DEFAULT_RESTART_TERMINATION_TIMEOUT_S,
    DEFAULT_WORKER_READY_TIMEOUT_S,
)
logger = logging.getLogger('omni_flow.launch.config')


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

_V1_MM_REMOVED_FIELDS = {
    'hbm_capacity_gb': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费（设备 tmp 请用 native_device_tmp_gb，KV pool 由引擎自注册）",
    'disaggregation_ib_device': "已删除：v1 字段在原生 MM 中无消费，网卡覆盖请用环境变量 OMNI_FLOW_IB_DEVICE",
    'transfer_engine_chunk_size_limit_gb': "已删除：v1 Mooncake 封装字段，原生 Rust TransferEngine 中无消费",
    'offload_timeout_s': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'upload_timeout_s': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'offload_metadata_strict': "已删除：原生 Rust Data Flow v2 始终执行严格元数据 ACK，该开关已无消费",
    'offload_metadata_reconcile_timeout_s': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'transfer_batch_window_ms': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'offload_batch_window_ms': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'upload_batch_window_ms': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'remote_copy_batch_window_ms': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'preload_max_concurrency': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'preload_dispatch_batch_max': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'preload_mailbox_max_pages': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'notify_batch_window_ms': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'remote_staging_buffer_mb': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'remote_staging_chunk_mb': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'remote_staging_timeout_s': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'remote_copy_timeout_s': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 中无消费",
    'log_level': "已删除：v1 Python MM 字段，原生 Rust Data Flow v2 daemon 未消费该字段",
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


class NativeTierTransferCostConfig(StrictConfigModel):
    enabled: Optional[bool] = None
    fixed_overhead_us: Optional[float] = Field(default=None, ge=0)
    per_mb_us: Optional[float] = Field(default=None, ge=0)
    min_gain_pages: Optional[int] = Field(default=None, ge=0, le=65536)

    @model_serializer(mode="wrap")
    def serialize_present_fields(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}


class NativeRecomputeCostModelConfig(StrictConfigModel):
    fixed_overhead_us: Optional[float] = Field(default=None, ge=0)
    us_per_token: Optional[float] = Field(default=None, ge=0)
    us_per_ktoken_sq: Optional[float] = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def serialize_present_fields(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}


class NativePrefixCostConfig(StrictConfigModel):
    profile: Optional[Literal["disabled", "auto", "static_rdma", "conservative"]] = None
    enabled: Optional[bool] = None
    default_page_tokens: Optional[int] = Field(default=None, ge=1, le=65536)
    cut_alignment_pages: Optional[int] = Field(default=None, ge=1, le=65536)
    auto_calibrate: Optional[bool] = None
    congestion_weight: Optional[float] = Field(default=None, ge=0, le=16)
    parallel_overlap_factor: Optional[float] = Field(default=None, ge=0, le=1)
    local_device: Optional[NativeTierTransferCostConfig] = None
    local_host: Optional[NativeTierTransferCostConfig] = None
    local_file: Optional[NativeTierTransferCostConfig] = None
    remote_device: Optional[NativeTierTransferCostConfig] = None
    remote_host: Optional[NativeTierTransferCostConfig] = None
    remote_file: Optional[NativeTierTransferCostConfig] = None
    recompute: Optional[NativeRecomputeCostModelConfig] = None

    @model_serializer(mode="wrap")
    def serialize_present_fields(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None}


class NativeParameterMatchingConfig(StrictConfigModel):
    require_complete: bool = False
    remote_min_blocks: int = Field(default=0, ge=0, le=65536)
    prefix_cost: Optional[NativePrefixCostConfig] = None

    @model_serializer(mode="wrap")
    def serialize_optional_prefix_cost(self, handler):
        data = handler(self)
        if data.get("prefix_cost") is None:
            data.pop("prefix_cost", None)
        return data


class NativeMatchingConfig(StrictConfigModel):
    sync_interval_ms: int = Field(default=250, ge=10, le=60000)
    max_cached_pages: int = Field(default=65536, ge=1, le=1048576)
    max_pending_announcements: Optional[int] = Field(default=None, ge=1, le=1048576,
        description="Bounded directory writeback records; None inherits max_cached_pages")
    parameters: Dict[str, NativeParameterMatchingConfig] = Field(default_factory=dict, max_length=256)

    @field_validator("parameters")
    @classmethod
    def validate_parameter_identities(cls, value):
        if any(not name or len(name) > 256 for name in value):
            raise ValueError("matching parameter identity must have 1..256 characters")
        return value


class ExternalKvStorageConfig(StrictConfigModel):
    """Shared stateless last-level KV cache (3FS USRBIO / 3FS vnext KVCache / POSIX)."""

    root_path: str = Field(description="Absolute mount root directory (e.g. 3FS mount path)")
    sub_path: Optional[str] = Field(
        default=None,
        description="Optional relative model/cluster subdirectory under root_path; defaults to namespace when omitted",
    )
    driver: Literal["three_fs", "three_fs_kvcache", "posix"] = "three_fs"
    usrbio_library: Optional[str] = Field(
        default=None,
        description="Optional absolute path to libhf3fs_api_shared.so for 3FS USRBIO",
    )
    usrbio_entries: int = Field(default=64, ge=1, le=1024)
    usrbio_buffer_mb: int = Field(default=64, ge=1, le=2048)
    usrbio_timeout_ms: int = Field(default=10_000, ge=100, le=300_000)
    write_policy: Literal["on_publish", "on_evict", "on_request_finish", "on_decode_finish"] = "on_publish"
    write_workers: int = Field(default=4, ge=1, le=64)
    write_queue_capacity: int = Field(default=4096, ge=1, le=1_048_576)
    ttl_secs: Optional[int] = Field(default=None, gt=0)
    max_capacity_gb: Optional[float] = Field(default=None, gt=0)
    high_percent: int = Field(default=85, ge=1, le=100)
    low_percent: int = Field(default=75, ge=0, lt=100)
    gc_interval_s: float = Field(default=60.0, ge=0)
    tmp_grace_secs: int = Field(default=300, ge=1)
    touch_interval_secs: int = Field(default=300, ge=0)
    sync_data: bool = False
    storage_mode: Literal["object", "segment"] = "object"
    segment_mb: int = Field(default=256, ge=1, le=16384)
    direct_device_passthrough: bool = False
    passthrough_slab_mb: int = Field(default=64, ge=1, le=2048)
    passthrough_slab_count: int = Field(default=2, ge=1, le=16)
    kvcache_library: Optional[str] = Field(
        default=None,
        description="Absolute path to libomni_hf3fs_kvcache_c.so when driver is three_fs_kvcache",
    )
    kvcache_launcher_config: Optional[str] = Field(
        default=None,
        description="Optional absolute path to 3FS kvcache launcher config TOML",
    )
    kvcache_table: str = Field(default="kvcache", min_length=1, max_length=256)
    touch_on_read: bool = True
    dedup_cache_entries: int = Field(default=262_144, ge=0, le=16_777_216)

    @model_validator(mode="after")
    def validate_watermarks(self):
        if self.low_percent >= self.high_percent:
            raise ValueError("external_kv low_percent must be strictly less than high_percent")
        if self.driver == "three_fs_kvcache" and not self.kvcache_library:
            raise ValueError("external_kv kvcache_library is required when driver is three_fs_kvcache")
        return self


class MemoryManagerConfig(StrictConfigModel):
    """MemoryManager 正式支持的可配置参数。"""

    enable_device_pools: Optional[bool] = Field(
        default=None,
        description="Hardware-agnostic override to enable accelerator device memory pools",
    )
    enable_npu_device_pools: bool = False
    native_binary: Optional[str] = None
    native_transfer_library: Optional[str] = None
    native_transfer_protocol: str = "rdma"
    metadata_mode: Literal["auto", "local", "redis"] = "auto"
    native_remote_peer_ips: List[str] = Field(default_factory=list,
        description="Additional exact trusted peer egress IPs on multihomed hosts; no CIDRs or wildcards")
    native_revision: Optional[str] = None
    native_weight_capacity_gb: Optional[float] = Field(default=None, gt=0)
    native_cpu_weight_gb: float = Field(default=1, gt=0)
    native_device_tmp_gb: float = Field(default=1, gt=0)
    native_max_host_gb: float = Field(default=1024, gt=0)
    native_tmp_cache_entries: int = Field(default=4096, ge=0, le=262144)
    native_tmp_ssd_gb: float = Field(default=0.0, ge=0,
        description="Optional SSD/File tmp cache pool capacity in GiB (0 disables SSD tmp tier)")
    native_tmp_ssd_path: Optional[str] = Field(default=None,
        description="Absolute directory for optional SSD/File tmp cache pool; falls back to global_params_ssd_path when omitted")
    native_tmp_ssd_durability: Literal["buffered", "sync_data"] = Field(default="buffered",
        description="Durability mode for optional SSD/File tmp cache pool")
    native_tmp_tiering_enabled: bool = Field(default=True,
        description="Enable asynchronous non-blocking background demotion across configured tmp tiers (GPU -> CPU [-> SSD])")
    native_max_outputs_per_owner: int = Field(default=4096, ge=1, le=65536, strict=True,
        description="Live named Tmp references per native owner across requests; independent of physical byte capacity")
    native_session_retained_mb: Optional[int] = Field(default=None, ge=8, le=4096,
        description="Lazy native snapshot/metadata byte budget in MiB; omitted uses 1024, independently of page limits")
    native_session_retained_pages: Optional[int] = Field(default=None, ge=65536, le=16777216)
    native_session_max_pages: Optional[int] = Field(default=None, ge=1, le=1048576,
        description="Maximum stream page references in one native session; explicit configuration uses the retained-page limit for aggregate publication sources")
    native_preload_metadata_mb: int = Field(default=32, ge=0, le=64)
    native_remote_max_connections: int = Field(default=512, ge=1, le=1024, strict=True,
        description="Maximum concurrent remote/preload source connections on native MM")
    preload_feedback_tier: Literal["l2", "l3"] = Field(default="l2",
        description="Receiving MM tier for upstream global parameter feedback; downstream still prefers L1")
    native_matching: NativeMatchingConfig = Field(default_factory=NativeMatchingConfig)

    @field_validator("native_transfer_protocol")
    @classmethod
    def validate_native_protocol(cls, value):
        if value not in {"rdma", "tcp"}:
            raise ValueError("native_transfer_protocol must be rdma or tcp")
        return value
    cpu_capacity_gb: float = Field(default=4.0, ge=0)
    global_params_cpu_ratio: Optional[float] = Field(
        default=None,
        ge=0,
        description="Canonical alias for global_params_cpu_radio: CPU L2 capacity divided by GPU L1 capacity; 0 disables L2",
    )
    global_params_ssd_ratio: Optional[float] = Field(
        default=None,
        ge=0,
        description="Canonical alias for global_params_ssd_radio: SSD L3 capacity divided by GPU L1 capacity; 0 disables L3",
    )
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
    global_params_cpu_capacity_gb: Optional[float] = Field(
        default=None,
        ge=0,
        description="CPU L2 capacity in GiB (mutually exclusive with global_params_cpu_radio > 0); 0 or None disables L2 unless ratio is set",
    )
    global_params_ssd_capacity_gb: Optional[float] = Field(
        default=None,
        ge=0,
        description="SSD L3 capacity in GiB (mutually exclusive with global_params_ssd_radio > 0); 0 or None disables L3 unless ratio is set",
    )
    global_params_ssd_path: Optional[str] = None
    global_params_ssd_durability: Literal["buffered", "sync_data"] = Field(
        default="buffered",
        description="Local SSD cache durability: buffered (OS page cache, default for ephemeral cache) or sync_data (fdatasync per write)",
    )
    global_params_external_kv: Optional[ExternalKvStorageConfig] = Field(
        default=None,
        description="Optional stateless shared external KV tier (e.g. 3FS) integrated after CPU/SSD cold tiers",
    )
    global_param_tiers: Dict[str, List[Dict[str, Any]]] = Field(
        default_factory=dict,
        description="Per-parameter cold tiers; each entry sets either ratio (relative to primary pool) or capacity_gb/capacity_bytes; empty list disables offload",
    )
    # Redis metadata isolation. ``global_params_namespace`` is useful when
    # identical model weights are mounted at different paths across nodes;
    # otherwise the canonicalized model path derives a stable namespace.
    global_params_namespace: Optional[str] = None
    global_params_model_path: Optional[str] = None
    # RoCE GID tables are host-local.  The matching NIC can use a different
    # GID index on each physical node, so this must be scoped to the memory
    # manager resource group rather than supplied as one driver-wide env var.
    disaggregation_gid_index: Optional[int] = Field(default=None, ge=0)

    # Periodic hysteretic demotion shares the OFFLOAD lane with request-driven
    # capacity work. None enables maintenance when the runtime has a safe
    # metadata bridge; explicit False opts out. Runtime always requires
    # strict metadata ACK and both withdraw/republish callbacks; requiring an
    # alternate complete provider is derived per GlobalParameters definition.
    watermark_offload_enabled: Optional[bool] = None
    watermark_trigger_free_ratio: float = Field(default=0.10, ge=0, le=1)
    watermark_target_free_ratio: float = Field(default=0.20, ge=0, le=1)
    watermark_interval_s: float = Field(default=0.10, gt=0)
    watermark_max_slots_per_task: int = Field(default=32, ge=1)
    offload_timeout_ms: Optional[int] = Field(
        default=None,
        ge=0,
        le=600_000,
        strict=True,
        description="Demand-offload eviction timeout in milliseconds (0 disables fallback; None inherits env/default)",
    )
    cpu_affinity: Optional[str] = None
    omp_num_threads: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_v1_mm_fields(cls, value: Any) -> Any:
        if isinstance(value, dict):
            for key, hint in _V1_MM_REMOVED_FIELDS.items():
                if key in value:
                    raise ValueError(f"[Config] memory_manager: 字段 `{key}` {hint}")
            for kind in ("cpu", "ssd"):
                ratio_key = f"global_params_{kind}_ratio"
                radio_key = f"global_params_{kind}_radio"
                ratio_val = value.get(ratio_key)
                radio_val = value.get(radio_key)
                if ratio_val is not None and radio_val is not None:
                    if (
                        not isinstance(ratio_val, bool)
                        and not isinstance(radio_val, bool)
                        and isinstance(ratio_val, (int, float))
                        and isinstance(radio_val, (int, float))
                        and math.isfinite(float(ratio_val))
                        and math.isfinite(float(radio_val))
                        and float(ratio_val) != float(radio_val)
                    ):
                        raise ValueError(
                            f"cannot set conflicting {ratio_key} and {radio_key}"
                        )
        return value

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
        if self.enable_device_pools is not None:
            self.enable_npu_device_pools = bool(self.enable_device_pools)
        for field_name in (
            "global_params_cpu_ratio",
            "global_params_ssd_ratio",
            "global_params_cpu_radio",
            "global_params_ssd_radio",
            "global_params_cpu_capacity_gb",
            "global_params_ssd_capacity_gb",
        ):
            field_value = getattr(self, field_name)
            if field_value is not None and not math.isfinite(field_value):
                raise ValueError(f"{field_name} must be finite")
        if self.global_params_cpu_ratio is not None:
            self.global_params_cpu_radio = float(self.global_params_cpu_ratio)
        if self.global_params_ssd_ratio is not None:
            self.global_params_ssd_radio = float(self.global_params_ssd_ratio)
        if self.global_params_cpu_radio > 0 and (self.global_params_cpu_capacity_gb or 0) > 0:
            raise ValueError(
                "cannot set both global_params_cpu_ratio/global_params_cpu_radio and global_params_cpu_capacity_gb"
            )
        if self.global_params_ssd_radio > 0 and (self.global_params_ssd_capacity_gb or 0) > 0:
            raise ValueError(
                "cannot set both global_params_ssd_ratio/global_params_ssd_radio and global_params_ssd_capacity_gb"
            )
        if self.watermark_target_free_ratio < self.watermark_trigger_free_ratio:
            raise ValueError(
                "watermark_target_free_ratio must be >= "
                "watermark_trigger_free_ratio"
            )
        return self


class CpuAffinityConfig(StrictConfigModel):
    """Node-local automatic CPU partition policy, expressed as percentages."""
    enabled: bool = True
    # Percentage reserved for Ray/Redis/system. Remaining physical cores are
    # divided according to ``percentages`` (which must total 100%).
    reserve_percent: float = Field(default=100.0 / 6.0, ge=0, lt=100)
    reuse_factor: int = Field(default=2, ge=1)
    percentages: Dict[str, float] = Field(default_factory=dict)
    set_omp_num_threads: bool = True

    @model_validator(mode='after')
    def validate_percentages(self):
        if not self.enabled:
            return self
        if not self.percentages:
            return self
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
    mm_actor_start_timeout_seconds: int = Field(default=DEFAULT_MM_ACTOR_START_TIMEOUT_S, ge=1)
    # MM 子进程写回 port/ipc_path 的等待超时（秒）。外层 ray.get 比 MM 内部
    # 轮询多 10s 余量，故下限 11。
    mm_info_timeout_seconds: int = Field(default=DEFAULT_MM_INFO_TIMEOUT_S, ge=11)
    # worker __init__（含模型加载）就绪等待超时（秒）。NPU+NFS 首次加载可能数分钟。
    worker_ready_timeout_seconds: int = Field(default=DEFAULT_WORKER_READY_TIMEOUT_S, ge=1)
    # 全节点 actor/子进程退出屏障；超时禁止启动下一轮。
    restart_termination_timeout_seconds: int = Field(default=DEFAULT_RESTART_TERMINATION_TIMEOUT_S, ge=1)
    # 同一成员连续失败且观察窗口达到后才重启；恢复一次即清除失败累计。
    health_check_interval_seconds: float = Field(default=DEFAULT_HEALTH_CHECK_INTERVAL_S, gt=0, allow_inf_nan=False)
    health_probe_timeout_seconds: float = Field(default=DEFAULT_HEALTH_PROBE_TIMEOUT_S, gt=0, allow_inf_nan=False)
    health_failure_threshold: int = Field(default=DEFAULT_HEALTH_FAILURE_THRESHOLD, ge=1)
    health_failure_window_seconds: float = Field(default=DEFAULT_HEALTH_FAILURE_WINDOW_S, gt=0, allow_inf_nan=False)


class RedisDeployConfig(StrictConfigModel):
    """Optional cluster-level Redis deployment & metadata tuning (`resources.redis`).

    CLI arguments (`--redis-*`) take precedence over YAML values when explicitly passed.
    """
    mode: Optional[Literal["remote", "resource", "local"]] = None
    service: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    db: Optional[int] = Field(default=None, ge=0, le=15)
    password: Optional[str] = None
    sentinels: List[str] = Field(default_factory=list)
    sentinel_port: Optional[int] = Field(default=None, ge=1, le=65535)
    state_dir: Optional[str] = None
    bootstrap: Optional[bool] = None
    max_memory: Optional[str] = None
    appendonly: Optional[bool] = None
    gpage_buckets: Optional[int] = Field(default=None, ge=0, le=(1 << 24))
    macro_page_tokens: Optional[int] = Field(default=None, ge=0, le=1_048_576)
    macro_page_count: Optional[int] = Field(default=None, ge=0, le=65536)

    @field_validator("gpage_buckets")
    @classmethod
    def validate_gpage_buckets(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value != 0 and (value & (value - 1)) != 0:
            raise ValueError("resources.redis.gpage_buckets must be 0 or a power of two <= 16777216")
        return value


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

        if not is_int and self.accelerator >= 1:
            raise ValueError("fractional accelerator must be less than 1")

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
    min_group_count: int = Field(default=1, ge=0)
    max_group_count: Optional[int] = Field(default=None, ge=0)
    target_ratio: float = Field(default=0.0, ge=0.0)
    priority: int = Field(default=0)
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

    @field_validator('target_ratio')
    @classmethod
    def validate_target_ratio(cls, v):
        if not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"target_ratio={v!r} 必须为非负有限实数")
        return float(v)

    @model_validator(mode='after')
    def validate_group_count_bounds(self):
        if self.max_group_count is not None and self.max_group_count < self.min_group_count:
            raise ValueError(
                f"group '{self.name}': max_group_count ({self.max_group_count}) "
                f"不能小于 min_group_count ({self.min_group_count})"
            )
        return self

    @model_validator(mode='after')
    def validate_cpu_affinity_modules(self):
        if not self.cpu_affinity.enabled:
            return self
        expected = {role.name for role in self.roles}
        if self.memory_manager is not None:
            expected.add('memory_manager')
        configured = set(self.cpu_affinity.percentages)
        if configured and configured != expected:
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


class ClusterAllocationConfig(StrictConfigModel):
    """裸机集群资源池分配与故障回收策略（由 Rust ClusterScheduler 持久化与执行）。"""
    mode: Literal["manual", "ratio_auto"] = "ratio_auto"
    node_evict_grace_seconds: int = Field(default=DEFAULT_CLUSTER_NODE_EVICT_GRACE_S, ge=0)
    reconcile_cooldown_seconds: float = Field(default=DEFAULT_CLUSTER_RECONCILE_COOLDOWN_S, ge=0.0)


class VersioningConfig(StrictConfigModel):
    """滚动更新与多版本控制配置（顶层 `resources.version`）。

    - `model_version`: 数据面/多级缓存版本标签（简短 ASCII，直接决定 Data Flow
      meta 与 3FS namespace/revision）。同模型仅更新框架时保持不变即可复用缓存；
      更新权重或不兼容 KV 布局时修改此标签，新旧缓存自动隔离并在旧版退役后回收。
    - `service_version`: 控制面部署版本（正整数）。省略时由 Redis `VersionRegistry`
      原子单调自增分配（1, 2, 3...），保证全角色版本粘性与最大版本调度。
    - `min_role_instances`: 各角色对外提供服务前必须达标的最小健康副本数；省略时
      自动由 `min_group_count * role.replicas` 推导。
    """
    enabled: bool = True
    model_version: Optional[str] = Field(default=None, min_length=1, max_length=64)
    service_version: Optional[int] = Field(default=None, ge=1)
    min_role_instances: Dict[str, int] = Field(default_factory=dict)
    auto_purge_retired: bool = True
    stale_version_retire_seconds: int = Field(default=600, ge=0)

    @field_validator("model_version")
    @classmethod
    def validate_model_version(cls, value):
        if value is None:
            return None
        from .versioning import sanitize_compact_tag
        return sanitize_compact_tag(value)

    @field_validator("min_role_instances")
    @classmethod
    def validate_min_role_instances(cls, mapping):
        cleaned: Dict[str, int] = {}
        for role, count in (mapping or {}).items():
            rname = str(role or "").strip()
            if not rname:
                raise ValueError("min_role_instances role name must not be empty")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"min_role_instances[{rname!r}] must be a non-negative integer")
            cleaned[rname] = int(count)
        return cleaned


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

    @model_validator(mode='after')
    def validate_nonzero_startup_demand(self):
        if not any(g.min_group_count >= 1 or g.target_ratio > 0.0 for g in self.resource_groups):
            raise ValueError(
                "至少需要一个 resource_group 配置 min_group_count >= 1 或 target_ratio > 0"
            )
        return self


# ---------------------------------------------------------------------------
# Layout 推算：PG 形状 + role 切片
# ---------------------------------------------------------------------------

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
        # 纯 CPU group：按声明的最大 nodes 数创建 bundle，副本按轮询优先跨机分散、再机内分配
        pg_num_nodes = max(
            1,
            max(int(r['resource'].get('nodes', 1) or 1) for r in roles),
        )
        role_slices: Dict[str, List[List[int]]] = {}
        role_local_ids: Dict[str, List[List[List[int]]]] = {}
        cpu_per_bundle = [0.0] * pg_num_nodes
        cpu_rr = 0
        for r in roles:
            replicas = r['resource']['replicas']
            slices = [[(cpu_rr + idx) % pg_num_nodes] for idx in range(replicas)]
            cpu_rr = (cpu_rr + replicas) % pg_num_nodes
            role_slices[r['name']] = slices
            role_local_ids[r['name']] = [[[]]] * replicas
            cpu = float(r['resource'].get('cpu', 0) or 0)
            if cpu > 0:
                for replica_bundles in slices:
                    for bundle_idx in replica_bundles:
                        cpu_per_bundle[bundle_idx] += cpu
        cpu_per_bundle = [max(cpu, 1.0) for cpu in cpu_per_bundle]
        return {
            'acc_per_node':    0,
            'num_nodes':       pg_num_nodes,
            'acc_total':       0,
            'role_slices':     role_slices,
            'role_local_ids':  role_local_ids,
            'role_layers':     {r['name']: 0 for r in roles},
            'cpu_per_bundle':  cpu_per_bundle,
        }

    raw_layers = sorted({r['resource']['layer'] for r in gpu_roles})
    # A fractional-only lowest layer cannot define physical PG dimensions.
    # Without an explicit layer 0, use the first whole-accelerator layer.
    base_layer = next((layer for layer in raw_layers if all(
        float(r['resource']['accelerator']).is_integer()
        for r in gpu_roles if r['resource']['layer'] == layer)), None)
    if base_layer is None:
        raise ValueError("resource group requires a whole-accelerator layer to define PG capacity")
    ordered_layers = [base_layer] + [layer for layer in raw_layers if layer != base_layer]
    layer_map: Dict[int, int] = {raw: norm for norm, raw in enumerate(ordered_layers)}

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

        # 每卡配额决定可用性；used 仅统计非空卡位供整 bundle 分配使用。
        # 子集模式的多 replica 按 round-robin 跨 bundle 均匀分布（rr 在同 layer 内跨 role
        # 持续推进，使同一 role 的副本、以及多个子集 role 的副本尽量摊到不同节点）。
        from fractions import Fraction
        occupancy = [[Fraction(0) for _ in range(layer0_per_node)] for _ in range(pg_num_nodes)]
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
                        occupancy[b] = [Fraction(1)] * layer0_per_node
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
                    # Fractions consume a share of a physical device, not a
                    # whole local-id slot. Integral placements require free IDs.
                    share = Fraction(str(acc)) if not is_int_acc else Fraction(1)
                    ids_needed = int(acc) if is_int_acc else 1
                    selected = None
                    for offset in range(pg_num_nodes):
                        candidate = (rr + offset) % pg_num_nodes
                        for first in range(layer0_per_node - ids_needed + 1):
                            ids = list(range(first, first + ids_needed))
                            if all(occupancy[candidate][i] + share <= 1 for i in ids):
                                selected = (candidate, ids)
                                break
                        if selected is not None:
                            break
                    if selected is None:
                        raise ValueError(
                            f"group '{group['name']}': layer {layer_norm} role '{r['name']}' "
                            f"超出 PG 容量（accelerator={acc}, occupancy={occupancy}）"
                        )
                    b, local_ids = selected
                    for local_id in local_ids:
                        occupancy[b][local_id] += share
                    used[b] = sum(value > 0 for value in occupancy[b])
                    rr = (b + 1) % pg_num_nodes  # 下个 replica 优先换下一个 node
                    replica_bundles.append([b])
                    replica_local_ids.append([local_ids])

            role_slices[r['name']] = replica_bundles
            role_local_ids[r['name']] = replica_local_ids

    # 6. CPU-only role（如 entry）优先按 round-robin 跨 bundle（多机）均匀分布，
    # 超过节点数后再在机内复用 bundle；随后按每个实际 actor 落点逐 bundle 累加 CPU。
    role_layers = {r['name']: layer_map[r['resource']['layer']] for r in gpu_roles}
    cpu_rr = 0
    for r in roles:
        if r['resource']['accelerator'] == 0:
            replicas = r['resource']['replicas']
            role_slices[r['name']] = [
                [(cpu_rr + idx) % pg_num_nodes] for idx in range(replicas)
            ]
            role_local_ids[r['name']] = [[[]]] * replicas
            role_layers[r['name']] = 0
            cpu_rr = (cpu_rr + replicas) % pg_num_nodes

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

def _parse_optional_bool_env(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={raw!r} 非法，取值必须为布尔值 (1/0/true/false)")


def _apply_runtime_accelerator_overrides(resource_groups: List[Dict[str, Any]]) -> None:
    raw_kind = os.environ.get("OMNI_FLOW_ACCELERATOR_KIND")
    override_kind: Optional[AcceleratorKind] = None
    if raw_kind is not None and raw_kind.strip():
        norm_kind = raw_kind.strip().upper()
        try:
            override_kind = AcceleratorKind(norm_kind)
        except ValueError as exc:
            allowed = [item.value for item in AcceleratorKind]
            raise ValueError(
                f"OMNI_FLOW_ACCELERATOR_KIND={raw_kind!r} 非法，取值必须 ∈ {allowed}"
            ) from exc

    override_device_pools = _parse_optional_bool_env("OMNI_FLOW_ENABLE_DEVICE_POOLS")
    override_npu_pools = _parse_optional_bool_env("OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS")
    resolved_device_pools = (
        override_device_pools if override_device_pools is not None else override_npu_pools
    )

    for group in resource_groups:
        roles = group.get("roles") or []
        has_accelerator = any(
            float((role.get("resource") or {}).get("accelerator") or 0) > 0
            for role in roles
            if isinstance(role, dict)
        )
        current_kind = str(group.get("accelerator_kind") or AcceleratorKind.GPU.value).strip().upper()
        if override_kind is not None and has_accelerator:
            group["accelerator_kind"] = override_kind.value
            current_kind = override_kind.value
        if (
            resolved_device_pools is not None
            and (
                override_device_pools is not None
                or current_kind == AcceleratorKind.NPU.value
            )
            and isinstance(group.get("memory_manager"), dict)
        ):
            group["memory_manager"]["enable_device_pools"] = resolved_device_pools
            if current_kind == AcceleratorKind.NPU.value:
                group["memory_manager"]["enable_npu_device_pools"] = resolved_device_pools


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

    _apply_runtime_accelerator_overrides(resource_groups)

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

    if not any(
        int(g.get('min_group_count', 0)) >= 1 or float(g.get('target_ratio', 0.0)) > 0.0
        for g in normalized_groups
    ):
        raise ValueError(
            "Config validation failed:\n  resource_groups: 至少需要一个 resource_group 配置 "
            "min_group_count >= 1 或 target_ratio > 0"
        )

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

    # Phase 4.5: 归一化顶层 redis 段（缺省全 None，CLI 显式参数优先）。
    try:
        redis_model = RedisDeployConfig(**(config['resources'].get('redis') or {}))
    except ValidationError as e:
        msgs = [
            f"  redis -> {' -> '.join(str(l) for l in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        raise ValueError("Redis config validation failed:\n" + "\n".join(msgs)) from e
    config['resources']['redis'] = redis_model.model_dump(mode='python')

    try:
        alloc_model = ClusterAllocationConfig(**(config['resources'].get('cluster_allocation') or {}))
    except ValidationError as e:
        msgs = [
            f"  cluster_allocation -> {' -> '.join(str(l) for l in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        raise ValueError("Cluster allocation config validation failed:\n" + "\n".join(msgs)) from e
    config['resources']['cluster_allocation'] = alloc_model.model_dump(mode='python')

    try:
        version_model = VersioningConfig(**(config['resources'].get('version') or {}))
    except ValidationError as e:
        msgs = [
            f"  version -> {' -> '.join(str(l) for l in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        raise ValueError("Version config validation failed:\n" + "\n".join(msgs)) from e
    config['resources']['version'] = version_model.model_dump(mode='python')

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
