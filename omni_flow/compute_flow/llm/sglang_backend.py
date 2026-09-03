# =============================================================================
# sglang_backend.py — SglangBackend 核心推理后端
# =============================================================================
# 见 SGLANG_BACKEND_DESIGN.md
# =============================================================================

import os

from omni_flow.compute_flow.utils.sglang_runtime import (
    bootstrap_bundled_sglang,
    validate_sglang_runtime_contract,
)


# This must precede every ``sglang`` import.  The helper updates both this
# process and spawned scheduler workers, then rejects already-loaded modules
# from a system SGLang installation.
_SGLANG_BOOTSTRAP = bootstrap_bundled_sglang(
    "omni_flow.compute_flow.llm.request_cache",
)

# ``SGLANG_EXTERNAL_MODEL_PACKAGE`` 不在此硬编码：本基座被多个 example 共用
# (deepseek 直接用、hunyuan 子类化)，模型实现已拆到各 example 的
# ``role_impl/modeling`` 包下。各 example 通过 resource.yaml 的
# ``ray_actor_options.env_vars`` 注入自己的包路径，sglang ``ModelRegistry``
# 在 import ``sglang.srt.models.registry`` 时读取该 env 完成注册。
# ``bootstrap_bundled_sglang`` selected the LLM RequestCache before SGLang's
# import-time request-cache shim could freeze the wrong adapter.

# transformers 5.x 在 ray actor 子进程下 _LazyModule 偶发半初始化，会让后续
# `from transformers import X` 抛 "cannot import name X"。先 import 包并访问
# 一个属性强制走完 lazy-load，避免后续按名称导入时命中半初始化模块。
try:
    import transformers as _t  # noqa: F401
    _ = _t.PretrainedConfig  # type: ignore[attr-defined]
except Exception as _e:
    print(f"[DIAG][sglang_backend] transformers preload failed: {_e}", flush=True)

from datetime import datetime
import torch
import asyncio
import contextvars
import json
import copy
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, asdict, fields
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from sglang.srt.entrypoints.engine import Engine
from omni_flow.utils import logging
from sglang.srt.server_args import ServerArgs

from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl, RequestMeta
from omni_flow.data_flow.memory_manager_client import (
    MemoryManagerClient,
    MemoryManagerProtocolError,
    MemoryManagerRemoteError,
    MemoryManagerRPCError,
    MemoryManagerTransportError,
)
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistoryPlanError,
    HistorySessionPlan,
    HistorySessionMissingError,
    HistorySnapshotError,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    PersistedHistorySchema,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    PageAllocationMissError,
    PageAllocationPlanError,
    plan_contiguous_pages,
)
from omni_flow.data_flow.global_params_memory_pool.capacity_admission import (
    KeyedPageAdmission as _WeightedPageAdmission,
    PageAdmissionDemand as _KVPageAdmissionDemand,
    PageAdmissionLease,
    PageAdmissionPoisonedError as KVPageAdmissionPoisonedError,
)
from omni_flow.compute_flow.llm.request_cache import parse_cache_name_dtype_dim
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_IDS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_EMBS_KEY,
)
from omni_flow.utils.utils import hash_to_int
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_id, gen_page_ids
from omni_flow.compute_flow.preprocess import PreprocessMixin

logger = logging.getLogger(__name__)

# 单机 PD 启动时，prefill/decode 会并发初始化并共享一个 MemoryManager。另一
# role 分配大块 history_info CPU pool 时，MM IPC 可能暂时超过客户端默认 5 秒。
# page_count 是后续 history pool 容量计算的必要值，不能把超时后的 None 继续传播。
_KV_PAGE_COUNT_TIMEOUT_SECONDS = 30.0
_KV_PAGE_COUNT_MAX_ATTEMPTS = 3
_KV_PAGE_COUNT_RETRY_INTERVAL_SECONDS = 1.0
# The control RPC covers only the short race between the local worker marking
# an allocation active and MemoryManager publishing its request event. It is
# not a second allocation timeout: after this bounded exponential budget, the
# allocator's own timeout/rollback remains the source of truth. Bounding the
# lane prevents an older or unreachable MemoryManager from retaining one
# control thread per cancelled request indefinitely.
_KV_ALLOCATION_CANCEL_MAX_ATTEMPTS = 8
_KV_ALLOCATION_CANCEL_INITIAL_RETRY_SECONDS = 0.05
_KV_ALLOCATION_CANCEL_MAX_RETRY_SECONDS = 0.5


class _KVExecutorPools:
    """Own the worker pool for blocking KV allocation/publish RPCs."""

    MUTATION = "mutation"
    CONTROL = "control"
    _CONFIG_KEYS = {"mutation_workers"}
    _MAX_WORKERS_PER_LANE = 128

    def __init__(
        self, role_name: str, *, mutation_workers: int,
    ) -> None:
        # Cancellation must not queue behind the allocation it is intended to
        # interrupt. A blocked mutation worker can need one matching control
        # worker; both pools create their threads lazily. Do not cap this lane
        # below mutation concurrency or saturated allocations would again be
        # cancelled serially behind unrelated control RPC timeouts.
        self.worker_counts = {
            self.MUTATION: mutation_workers,
            self.CONTROL: mutation_workers,
        }
        self._shutdown_lock = threading.Lock()
        self._executors: Dict[str, ThreadPoolExecutor] = {
            self.MUTATION: ThreadPoolExecutor(
                max_workers=mutation_workers,
                thread_name_prefix=f"omni-kv-alloc-{role_name}",
            ),
            self.CONTROL: ThreadPoolExecutor(
                max_workers=mutation_workers,
                thread_name_prefix=f"omni-kv-control-{role_name}",
            ),
        }

    @classmethod
    def from_config(
        cls,
        role_name: str,
        config: Optional[Mapping[str, Any]],
        *,
        max_concurrency: int,
    ) -> "_KVExecutorPools":
        """Build pools from validated per-role config with legacy env fallback."""
        raw_config = dict(config or {})
        unknown = set(raw_config) - cls._CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"unknown kv_executor option(s): {sorted(unknown)}; "
                f"supported={sorted(cls._CONFIG_KEYS)}"
            )

        # Mutations put more pressure on the single MemoryManager service; a
        # smaller lane provides useful backpressure without serializing it.
        default_mutation = min(4, max(1, int(max_concurrency)))

        def resolve(key: str, env_name: str, default: int) -> int:
            value = raw_config.get(key)
            source = f"backend_params.kv_executor.{key}"
            if value is None:
                value = os.environ.get(env_name, default)
                source = env_name if env_name in os.environ else "derived default"
            if isinstance(value, bool):
                raise ValueError(f"{source} must be a positive integer, got {value!r}")
            try:
                count = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{source} must be a positive integer, got {value!r}"
                ) from exc
            if count <= 0:
                raise ValueError(
                    f"{source} must be a positive integer, got {value!r}"
                )
            if count > cls._MAX_WORKERS_PER_LANE:
                raise ValueError(
                    f"{source} must be <= {cls._MAX_WORKERS_PER_LANE}, "
                    f"got {value!r}"
                )
            return count

        mutation_workers = resolve(
            "mutation_workers", "OMNI_FLOW_KV_ALLOC_WORKERS", default_mutation,
        )
        return cls(role_name, mutation_workers=mutation_workers)

    def executor(self, lane: str) -> ThreadPoolExecutor:
        try:
            return self._executors[lane]
        except KeyError as exc:
            if lane not in (self.MUTATION, self.CONTROL):
                raise ValueError(f"unknown KV executor lane: {lane!r}") from exc
            raise RuntimeError("KV executor pools are already shut down") from exc

    def shutdown(self) -> None:
        with self._shutdown_lock:
            executors = list(self._executors.values())
            self._executors.clear()
        for executor in executors:
            executor.shutdown(wait=True, cancel_futures=True)


def _runtime_model_metadata(server_args, raw_model_config: Dict[str, Any]):
    """Return SGLang-normalized text-model metadata and enrich the raw config.

    Hugging Face multimodal checkpoints commonly store decoder fields under a
    nested text config. SGLang's ``ModelConfig`` already resolves that layout as
    ``hf_text_config``; reading the raw top-level JSON here loses hidden size and
    dtype for models such as Qwen3-ASR.
    """

    runtime_model_config = server_args.get_model_config()
    hidden_size = int(runtime_model_config.hidden_size)
    dtype = str(runtime_model_config.dtype)
    if dtype.startswith("torch."):
        dtype = dtype[len("torch.") :]

    raw_model_config["hidden_size"] = hidden_size
    raw_model_config["dtype"] = dtype
    context_len = getattr(runtime_model_config, "context_len", None)
    if context_len is not None:
        raw_model_config.setdefault("max_position_embeddings", int(context_len))
    return runtime_model_config, hidden_size, dtype


def register_request_cache_param(
    request_cache_config: Dict[str, Any], name: str, dtype: str, dim: int
) -> None:
    """Insert or replace one RequestCache layout entry by parameter name."""

    entries = request_cache_config.setdefault("request_cache_name_dtype_dim", [])
    replacement = f"{name},{dtype},{int(dim)}"

    def entry_name(entry: Any) -> str:
        if isinstance(entry, (list, tuple)) and entry:
            return str(entry[0]).strip()
        return str(entry).split(",", 1)[0].strip()

    request_cache_config["request_cache_name_dtype_dim"] = [
        entry for entry in entries if entry_name(entry) != name
    ]
    request_cache_config["request_cache_name_dtype_dim"].append(replacement)


def parse_request_cache_layout_declarations(entries: Any) -> Dict[str, Tuple[str, int]]:
    """Parse the authored RequestCache layout without filling missing fields."""

    if not isinstance(entries, (list, tuple)):
        raise ValueError("request_cache_name_dtype_dim must be a list or tuple")
    parsed: Dict[str, Tuple[str, int]] = {}
    for entry in entries:
        parts = (
            list(entry)
            if isinstance(entry, (list, tuple))
            else str(entry).split(",")
        )
        if len(parts) != 3:
            raise ValueError(
                "request_cache_name_dtype_dim entries must be name,dtype,dim"
            )
        name, dtype, raw_dim = (str(part).strip() for part in parts)
        if not name or not dtype:
            raise ValueError("request-cache field name and dtype must not be empty")
        try:
            dim = int(raw_dim)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"request-cache field {name!r} has invalid dim {raw_dim!r}"
            ) from exc
        if dim <= 0:
            raise ValueError(
                f"request-cache field {name!r} has non-positive dim {dim}"
            )
        if name in parsed:
            raise ValueError(f"duplicate request-cache layout field {name!r}")
        parsed[name] = (dtype.lower().removeprefix("torch."), dim)
    return parsed


def validate_request_cache_feedback_authoring(
    request_cache_config: Mapping[str, Any],
) -> None:
    """Reject dangling feedback references in the user-authored config."""

    if "request_cache_feedback_names" not in request_cache_config:
        return
    required_sections = (
        "request_cache_name_dtype_dim",
        "request_cache_input_names",
        "request_cache_output_names",
        "request_cache_server_output_names",
    )
    missing = [name for name in required_sections if name not in request_cache_config]
    if missing:
        raise ValueError(
            "request_cache_feedback_names requires a self-contained schema; "
            f"missing sections: {missing}"
        )
    entries = request_cache_config["request_cache_name_dtype_dim"]
    if not isinstance(entries, (list, tuple)):
        raise ValueError("request_cache_name_dtype_dim must be a list or tuple")
    layout_names = []
    for entry in entries:
        parts = (
            list(entry)
            if isinstance(entry, (list, tuple))
            else str(entry).split(",")
        )
        if len(parts) != 3 or not str(parts[0]).strip():
            raise ValueError(
                "request_cache_name_dtype_dim entries must be name,dtype,dim"
            )
        layout_names.append(str(parts[0]).strip())
    if len(layout_names) != len(set(layout_names)):
        raise ValueError("request_cache_name_dtype_dim contains duplicate fields")
    layout = set(layout_names)
    feedback = request_cache_config["request_cache_feedback_names"]
    inputs = request_cache_config["request_cache_input_names"]
    outputs = request_cache_config["request_cache_output_names"]
    for section_name, values in (
        ("request_cache_feedback_names", feedback),
        ("request_cache_input_names", inputs),
        ("request_cache_output_names", outputs),
        (
            "request_cache_server_output_names",
            request_cache_config["request_cache_server_output_names"],
        ),
    ):
        if not isinstance(values, (list, tuple)) or any(
            not isinstance(name, str) or not name for name in values
        ):
            raise ValueError(
                f"{section_name} must be a list or tuple of non-empty field names"
            )
    undeclared = {
        section_name: sorted(set(values) - set(layout))
        for section_name, values in (
            ("request_cache_input_names", inputs),
            ("request_cache_output_names", outputs),
            (
                "request_cache_server_output_names",
                request_cache_config["request_cache_server_output_names"],
            ),
        )
        if set(values) - set(layout)
    }
    if undeclared:
        raise ValueError(
            "request-cache input/output fields require dtype/dim declarations: "
            f"{undeclared}"
        )
    server_only = set(request_cache_config["request_cache_server_output_names"]) - set(
        outputs
    )
    if server_only:
        raise ValueError(
            "request_cache_server_output_names must be a subset of "
            f"request_cache_output_names: {sorted(server_only)}"
        )
    dangling = [
        name
        for name in feedback
        if name not in layout or name not in inputs or name not in outputs
    ]
    if dangling:
        raise ValueError(
            "every feedback field must be declared in layout, input, and output; "
            f"dangling fields: {dangling}"
        )


def validate_explicit_request_cache_feedback_names(
    request_cache_config: Dict[str, Any],
) -> None:
    """Validate and normalize the final typed RequestCache feedback list."""

    has_typed_buffers = bool(
        request_cache_config.get("request_cache_input_names")
        or request_cache_config.get("request_cache_output_names")
    )
    configured = request_cache_config.get("request_cache_feedback_names")
    if has_typed_buffers and configured is None:
        raise ValueError(
            "request_cache_feedback_names must be explicitly declared when "
            "request_cache_input_names or request_cache_output_names are used; "
            "use [] when no sampled tensor is fed into the next batch"
        )
    if configured is None:
        return
    if not isinstance(configured, (list, tuple)) or any(
        not isinstance(name, str) or not name for name in configured
    ):
        raise ValueError(
            "request_cache_feedback_names must be a list or tuple of "
            "non-empty field names"
        )
    normalized = list(configured)
    if len(normalized) != len(set(normalized)):
        raise ValueError("request_cache_feedback_names must not contain duplicates")
    request_cache_config["request_cache_feedback_names"] = normalized


class _PrefillOnlyHistoryUnavailable(Exception):
    """Prefill-only 读取的 history 快照已有缺页，允许延迟到后续 invocation。"""

    def __init__(self, *, prefill_len: int, actual_len: Optional[int], cause: Exception = None):
        self.prefill_len = prefill_len
        self.actual_len = actual_len
        self.cause = cause
        super().__init__(
            f"prefill-only history unavailable: prefill_len={prefill_len}, "
            f"actual_len={actual_len}, cause={cause}"
        )


@dataclass
class _HashPlan:
    """generate 的统一输入：把 history/KV 能力组合归约成一组字段。

    见 SGLANG_BACKEND_DESIGN.md。三级的唯一区别在 hash 源 / prefix 划分 / 帧类型；
    ``_resolve_hash_plan`` 负责产出本结构，之后 ``generate`` 主干与
    ``_KVBookkeeper`` 对三级一视同仁。
    """
    # 请求的真实 token IDs。无论使用哪一种 KV cache，engine 都只能接收该字段。
    engine_input_ids: List[int]
    # 算 page_id 的 hash 源（history=history_hash_ids，否则=input_ids）。
    hash_ids: List[int]
    prefix_len: int
    extend_len: int
    prefill_len: int
    max_new_tokens: int
    # sglang 视角（engine 边界）的 prefix/extend：force_copy_last_page 时
    # = (prefix_len-1, extend_len+1)（seam token 退回 extend），否则恒等于
    # prefix_len/extend_len。统一由 _resolve_hash_plan 物化；喂给 sglang
    # 的地方（omni_flow_info）只读不算。allocation 视图（prefix_len /
    # extend_len）保留给 _alloc_kv_slots 的残页/COW 与 publish 簿记。
    engine_prefix_len: int
    engine_extend_len: int
    # 帧类型（history 路径可能为 True；无 history 时恒 False）
    is_prefill_role: bool = False
    is_intermediate_frame: bool = False
    suppress_fake_token: bool = False
    # 独立能力位
    enable_kv_publish: bool = False      # 绑定 kv_cache：申请 slot + publish KV
    enable_history_append: bool = False  # 绑定 history_info：append history
    # decode 衔接补丁（decode 帧 + 跨请求全命中前缀复用）：把 prefix 最后 1 个
    # token 退回 extend 段重算（prefix_len-1/extend_len+1），并强制对最后一页 COW，
    # 使 decode 起点（位置 prefill_len-1 的输出）被真实 forward 出来。见 _resolve_hash_plan。
    force_copy_last_page: bool = False
    # Atomic hooks may roll a matched prefix into an already-published page.
    # Reuse that containing page for the logical partial tail; its synthetic
    # shorter page id was never published.
    prefix_tail_source_end: int = 0
    # Content-addressed pages considered by the global prefix lookup before
    # model-specific boundary adjustment.  Capacity admission uses these raw
    # identities to distinguish shared canonical sources from request-private
    # writable/COW pages.  ``matched_content_pages`` is deliberately the raw
    # global match count: an attention hook may roll ``prefix_len`` backwards
    # even though those immutable pages are already present.
    content_page_ids: Tuple[int, ...] = ()
    matched_content_pages: int = 0

class _KVBookkeeper:
    """封装 generate 的 KV slot 簿记 + 按页 publish + 残页 flush。

    第一性原理（见 SGLANG_BACKEND_DESIGN.md）：引擎按 ``slots[pos//page_size]`` 写 KV，
    故 ``slots`` 是严格位置序数组。``_alloc_kv_slots`` 按此位置模型解析 slot；本类只做
    publish：decode 循环（``drain_full_pages``）把当前已就绪的整页合并发布；
    scheduler drain 后的 ``flush_residual`` 则把仍连续的页合成一次 strict batch，
    因为其结果在 finalizer 完成前不会向下游可见。

中断：RoleImpl 先安装 RequestKey fence，``cancel_generate`` 再标记当前 activation
lease、协作取消阻塞的 MM allocation 并尽快发 abort；独立 stream pump 等请求真正
dispatch 后补发 abort，并持有该请求的 SGLang iterator 直到 terminal callback 后
自然耗尽。这个 per-request ACK 完成后，shielded finalizer 才 flush decode 残留
（或丢弃 prefill 半成品）。同 session 后继还会继续等待 framework 的
``release_tmp_cache`` 完成，期间不会进入 hash/KV 申请阶段。


    生命周期：
      bk = _KVBookkeeper(backend, plan, session_id, rid)
      bk.alloc()                      # 无外部 KV 时 no-op；否则解析 slot
      info = bk.omni_flow_info(...)   # 构造 input_extra_infos["omni_flow"]
      ... decode 循环:
          bk.extend_decode(hash_ids)  # 累积 last_hash_ids
          bk.drain_full_pages()       # 合并 publish 当前已凑满的 KV 页
      ... finally:
          await sglang_stream_drained # per-request iterator terminal ACK
          bk.flush_residual()         # decode 残页或 prefill 全量 strict batch
          await framework_tmp_release # 之后才开放同 session admission

    ``enable_kv_publish`` / ``enable_history_append`` 关时对应 publish/append no-op，
    使无外部 KV 的路径也走同一主干。
    """

    def __init__(self, backend: "SglangBackend", plan: "_HashPlan",
                 session_id: str, rid: str):
        self.be = backend
        self.plan = plan
        self.session_id = session_id
        self.rid = rid
        self.page_size = backend.server_args.page_size
        self.mm = backend.memory_manager
        self.enable_kv_publish = plan.enable_kv_publish
        self.enable_history_append = plan.enable_history_append

        # alloc 产出（alloc() 后填充）
        self.slots: List[int] = []
        self.all_full_paged_hash_ids: List[int] = []
        self.match_full_pages: int = 0        # 已命中的全局 KV content 整页数
        # 按页 publish 的活动游标（decode 循环 + 残页 flush 共用）
        self.last_hash_ids: List[int] = []    # 待凑页的残余 hash（含历史前缀尾）
        self.last_page_id: Any = None
        self.unmatch_slots: List[int] = []    # 待写入 slot（不含已命中整页）
        self.next_unmatch_idx: int = 0
        self.prefill_hash_prefix_len: int = 0  # last_hash_ids 中历史前缀长度
        # session 绝对偏移：last_hash_ids[0] 对应 session 位置
        self.kv_session_offset: int = 0        # BUG-41
        self.history_write_cursor: int = 0     # BUG-48/49：下一次 append 的绝对位置
        # decode tensor 累积（仅对应已经物化 KV 的 sampled token）。自回归最后一个
        # sampled token 尚未作为输入 forward，只有 history、没有 KV，单独保留为 tail。
        self.acc_tensor: Dict[str, Any] = {}
        self.pending_history_hash: Optional[int] = None
        self.pending_history_tensor: Dict[str, Any] = {}
        self._io_lock = threading.RLock()
        # 最后 sampled token 由 pending_history_* 隔离，天然不会进入 KV page ID；
        # 因而不再需要 prefill 专属 publish-end 截断分支。
    # ── 分配 ────────────────────────────────────────────────────────────
    def alloc(self) -> None:
        """两段式 slot 匹配/分配。不 publish 外部 KV 时留空——engine 自管。"""
        p = self.plan
        if not self.enable_kv_publish:
            # sglang 自管 KV，无需 MM slot。
            self.last_hash_ids = []
            self.kv_session_offset = p.prefill_len
            self.history_write_cursor = p.prefill_len
            return
        try:
            allocation = self.be._alloc_kv_slots(
                session_id=self.session_id, rid=self.rid,
                hash_ids=p.hash_ids, prefix_len=p.prefix_len,
                prefill_len=p.prefill_len,
                max_new_tokens=p.max_new_tokens,
                is_prefill_role=p.is_prefill_role,
                force_copy_last_page=p.force_copy_last_page,
                prefix_tail_source_end=p.prefix_tail_source_end,
            )
        except PageAllocationMissError as error:
            # A global prefix lookup and the blocking allocation are separate
            # observations. In fan-in deployments a provider can disappear
            # between them. The allocator reports a contiguous matched
            # prefix, so retain that prefix and recompute the missing suffix.
            # Never substitute scratch for an immutable miss or read a
            # missing COW source.
            safe_prefix_len = min(
                p.prefill_len, error.matched_count * self.page_size
            )
            if p.is_prefill_role or safe_prefix_len >= p.prefix_len:
                raise
            logger.warning(
                "[KV-PREFIX-ROLLBACK] session=%s rid=%s matched=%s/%s "
                "old_prefix_len=%s safe_prefix_len=%s missing_page_id=%s",
                self.session_id, self.rid, error.matched_count,
                error.expected_count, p.prefix_len, safe_prefix_len,
                error.first_missing_page_id,
            )
            p.prefix_len = safe_prefix_len
            p.extend_len = p.prefill_len - safe_prefix_len
            p.engine_prefix_len = safe_prefix_len
            p.engine_extend_len = p.extend_len
            p.force_copy_last_page = False
            p.prefix_tail_source_end = 0
            p.matched_content_pages = min(
                p.matched_content_pages, error.matched_count
            )
            allocation = self.be._alloc_kv_slots(
                session_id=self.session_id, rid=self.rid,
                hash_ids=p.hash_ids, prefix_len=p.prefix_len,
                prefill_len=p.prefill_len,
                max_new_tokens=p.max_new_tokens,
                is_prefill_role=p.is_prefill_role,
                force_copy_last_page=False,
                prefix_tail_source_end=0,
            )
        (self.slots, self.all_full_paged_hash_ids, self.match_full_pages,
         self.last_hash_ids, self.last_page_id, self.unmatch_slots) = allocation
        self.next_unmatch_idx = 0
        self.prefill_hash_prefix_len = len(self.last_hash_ids)
        self.kv_session_offset = p.prefill_len - self.prefill_hash_prefix_len
        self.history_write_cursor = p.prefill_len

    # ── input_extra_infos / 命中前缀登记 ─────────────────────────────────
    def omni_flow_info(self, max_new_tokens: int, req_time: float) -> Dict[str, Any]:
        p = self.plan
        # 喂给 sglang 的 prefix/extend 直接读 plan 的 engine 字段——seam 平移
        # （force_copy_last_page 时 prefix-1/extend+1）已在 _resolve_hash_plan
        # 统一物化，此处只读不算。seam token 由此落入 sglang 的 extend 段，被
        # **真实 forward**（重算 decode 起点），其 input 从 history_info 读回
        # （read_from_request_cache 的 input_extend_len 分支）；其 KV 写进
        # _alloc_kv_slots 已备好的 COW 副本，**原始只读前缀 slot 绝不被覆写**：
        #   - prefix **非页对齐**（有残页）：seam token 落在 prefix 残页（session 页
        #     `prefix_full_pages`），残页本就是 straddle 写页、slot = COW 副本，seam 天然写进它；
        #   - prefix **页对齐**（无残页，aligned_force）：seam token 落在最后一个 prefix 整页
        #     （session 页 `prefix_full_pages-1`），该页被降级成写页 + COW 副本，seam 写进它。
        # 两种情况 seam 页恒是 slots 里的写 slot（非 reuse），故复用前缀 KV 不被污染。
        return {
            "session_id": self.session_id,
            "prefix_len": p.engine_prefix_len,
            "extend_len": p.engine_extend_len,
            "prefill_len": p.prefill_len,
            "max_new_tokens": max_new_tokens,
            "slots": list(self.slots),
            "page_ids": list(self.all_full_paged_hash_ids),
            "req_time": req_time,
        }

    # ── 在线 decode 按页 publish 原语 ───────────────────────────────────
    def _emit_ready_pages(self, page_hash_ids: List[int], page_decode_count: int,
                          page_decode_tensor: Dict[str, Any]) -> None:
        """Batch-publish one or more ready pages and advance all cursors.

        ``page_hash_ids`` 是本轮要发布的连续 hash，可包含多个页。
        ``page_decode_count`` 是其中属于 decode（需写 history）的行数；
        ``page_decode_tensor`` 是对应 tensor 切片。统一 BUG-2（先 KV 后 history）/
        BUG-41（kv_session_offset）/ BUG-48/49（history_write_cursor）/
        BUG-29（残页 publish 用真实 chunk_len 而非 page_size）/
        KV-NOT-TRANSFERRED（prefill 截断）。
        """
        chunk_len = len(page_hash_ids)

        # ───── (A) 先 publish KV ─────
        if self.enable_kv_publish:
            page_count = math.ceil(chunk_len / self.page_size)
            slot_end = self.next_unmatch_idx + page_count
            if slot_end > len(self.unmatch_slots):
                # 正常流程下**不应到达**：_alloc_kv_slots 已按 total_pages（含
                # sampling_max_new）备足 write_slots，drain+flush 的页数恒 <= write_slots。
                # 到达此处说明 engine 超产或 actor/scheduler 的 slot 视图已经分叉。
                # 此时不能临时分配一个 actor 侧 slot 再 publish：engine 并未向该 slot
                # 写入 KV，这会把未初始化数据错误标记为可复用。必须 fail-fast，且由
                # generate finally 抑制 prefill handoff。
                raise RuntimeError(
                    f"KV slot overrun: session={self.session_id} rid={self.rid} "
                    f"next_unmatch_idx={self.next_unmatch_idx} "
                    f"page_count={page_count} "
                    f"> len(unmatch_slots)={len(self.unmatch_slots)}; "
                    f"kv_session_offset={self.kv_session_offset}"
                )
            chunk_start = self.kv_session_offset
            page_ids: List[int] = []
            final_page_id = self.last_page_id
            for page_start in range(0, chunk_len, self.page_size):
                page_hash = page_hash_ids[page_start:page_start + self.page_size]
                final_page_id = gen_page_id(final_page_id, page_hash)
                page_ids.append(final_page_id)
            slots = self.unmatch_slots[self.next_unmatch_idx:slot_end]
            self.mm.publish_global_params(
                "kv_cache", self.session_id, self.rid,
                page_ids, slots,
                prefix_len=chunk_start,
                end_len=chunk_start + chunk_len,
                retain_session_mapping=False,
            )
            self.last_page_id = final_page_id
            self.kv_session_offset += chunk_len
            self.next_unmatch_idx = slot_end

        # ───── (B) 再 append history（仅本 chunk 含 decode 数据）─────
        if self.enable_history_append and page_decode_count > 0 and page_decode_tensor:
            page_decode_tensor = self.be._complete_history_tensors(
                page_decode_tensor, page_decode_count,
            )
            self.mm.append_to_global_parameters(
                "history_info", self.session_id, self.rid,
                page_decode_tensor, start_idx=self.history_write_cursor,
            )
            self.history_write_cursor += page_decode_count


    @staticmethod
    def _concat_rows(left: Any, right: Any) -> Any:
        if left is None:
            return right.clone() if isinstance(right, torch.Tensor) else list(right)
        if isinstance(left, torch.Tensor):
            return torch.cat([left, right], dim=0)
        return list(left) + list(right)

    # ── decode 累积 + 按页 drain ─────────────────────────────────────────
    def _extend_decode_unlocked(self, hash_ids: List[int], tensor_delta: Dict[str, Any]) -> None:
        """推进自回归一-token tail，只把已经作为输入 forward 的 token 纳入 KV。

        一批 sampled token 中，除最后一个外均已有 KV；上一批保留的 tail 在本批
        到来时也已被 forward。最后一个 sampled token仅进入 history tail。
        """
        if not hash_ids:
            return
        promotable_hashes: List[int] = []
        if self.pending_history_hash is not None:
            promotable_hashes.append(self.pending_history_hash)
        promotable_hashes.extend(hash_ids[:-1])
        self.last_hash_ids.extend(promotable_hashes)

        for k, v in tensor_delta.items():
            promoted = self.pending_history_tensor.get(k)
            if len(hash_ids) > 1:
                promoted = self._concat_rows(promoted, v[:-1])
            if promoted is not None:
                self.acc_tensor[k] = self._concat_rows(
                    self.acc_tensor.get(k), promoted)
            self.pending_history_tensor[k] = (
                v[-1:].clone() if isinstance(v, torch.Tensor) else list(v[-1:])
            )
        self.pending_history_hash = int(hash_ids[-1])

    def _drain_full_pages_unlocked(self) -> None:
        """将当前已就绪的所有整页合并为一次 MM 发布。"""
        page_size = self.page_size
        drain_len = len(self.last_hash_ids) // page_size * page_size
        if drain_len == 0:
            return

        page_hashes = self.last_hash_ids[:drain_len]
        prefix_rows = min(drain_len, max(0, self.prefill_hash_prefix_len))
        page_decode_count = drain_len - prefix_rows
        page_tensor = (
            {k: v[:page_decode_count] for k, v in self.acc_tensor.items()}
            if page_decode_count > 0 else {}
        )
        self._emit_ready_pages(page_hashes, page_decode_count, page_tensor)

        self.last_hash_ids = self.last_hash_ids[drain_len:]
        if page_decode_count > 0:
            self.acc_tensor = {
                k: v[page_decode_count:] for k, v in self.acc_tensor.items()
            }
        self.prefill_hash_prefix_len = max(
            0, self.prefill_hash_prefix_len - drain_len)

    def _flush_residual_unlocked(self) -> None:
        """Strict-batch every remaining KV page, then append history once.

        Online decode also batches all pages ready in one drain call.  The
        finalizer additionally includes the final partial page and sampled
        history tail.

        All page IDs, slots, offsets, and history rows are prepared before the
        first external mutation.  Bookkeeping cursors are committed together
        only after both KV publication and the (optional) history append return.
        A failed call therefore poisons the request through the caller without
        leaving an apparently advanced local cursor that could be retried from
        the wrong boundary.
        """
        if not self.last_hash_ids and self.pending_history_hash is None:
            return

        page_size = self.page_size

        residual_hashes = list(self.last_hash_ids)
        residual_len = len(residual_hashes)
        prefix_rows = min(
            residual_len, max(0, int(self.prefill_hash_prefix_len)),
        )
        materialized_history_rows = residual_len - prefix_rows

        # Build the complete content-addressed chain without mutating the live
        # cursor.  The final chunk may be shorter than page_size; its real byte
        # boundary is represented by batch_end below.
        batch_page_ids: List[int] = []
        batch_slots: List[int] = []
        final_page_id = self.last_page_id
        if self.enable_kv_publish and residual_hashes:
            page_count = math.ceil(residual_len / page_size)
            slot_end = self.next_unmatch_idx + page_count
            if slot_end > len(self.unmatch_slots):
                raise RuntimeError(
                    f"KV slot overrun: session={self.session_id} rid={self.rid} "
                    f"next_unmatch_idx={self.next_unmatch_idx} "
                    f"page_count={page_count} "
                    f"> len(unmatch_slots)={len(self.unmatch_slots)}; "
                    f"kv_session_offset={self.kv_session_offset}"
                )
            batch_slots = list(
                self.unmatch_slots[self.next_unmatch_idx:slot_end]
            )
            for chunk_start in range(0, residual_len, page_size):
                chunk = residual_hashes[chunk_start:chunk_start + page_size]
                final_page_id = gen_page_id(final_page_id, chunk)
                batch_page_ids.append(final_page_id)

        # Merge every contiguous history row that remains in this finalizer.
        # H = K + 1: the last sampled token belongs to history but not to the KV
        # chain above because it has not yet been used as a forward input.
        history_tensor: Dict[str, Any] = {}
        history_row_count = 0
        if (self.enable_history_append and materialized_history_rows > 0
                and self.acc_tensor):
            history_tensor = {
                name: value[:materialized_history_rows]
                for name, value in self.acc_tensor.items()
            }
            history_row_count = materialized_history_rows
        if (self.enable_history_append
                and self.pending_history_hash is not None
                and self.pending_history_tensor):
            if history_tensor:
                if set(history_tensor) != set(self.pending_history_tensor):
                    raise RuntimeError(
                        "history tensor schema changed inside residual flush: "
                        f"materialized={sorted(history_tensor)} "
                        f"pending={sorted(self.pending_history_tensor)}"
                    )
                history_tensor = {
                    name: self._concat_rows(
                        history_tensor[name], self.pending_history_tensor[name],
                    )
                    for name in history_tensor
                }
            else:
                history_tensor = {
                    name: (value.clone() if isinstance(value, torch.Tensor)
                           else list(value))
                    for name, value in self.pending_history_tensor.items()
                }
            history_row_count += 1
        if history_tensor:
            history_tensor = self.be._complete_history_tensors(
                history_tensor, history_row_count,
            )

        batch_start = self.kv_session_offset
        batch_end = batch_start + residual_len
        if batch_page_ids:
            # The client returns only after the initial metadata commit ACK; a
            # False/timeout is raised and leaves every local cursor unchanged.
            self.mm.publish_global_params(
                "kv_cache", self.session_id, self.rid,
                batch_page_ids, batch_slots,
                prefix_len=batch_start, end_len=batch_end,
                retain_session_mapping=False,
            )

        # Preserve the KV-before-history handoff invariant.  A decoder must not
        # observe history length H until every KV page through H-1 is visible.
        if history_tensor:
            self.mm.append_to_global_parameters(
                "history_info", self.session_id, self.rid,
                history_tensor, start_idx=self.history_write_cursor,
            )

        # Commit the in-process state only after every required ACK above.  The
        # caller treats any earlier exception as non-transactional and poisons
        # the request instead of retrying from this object.
        if batch_page_ids:
            self.last_page_id = final_page_id
            self.kv_session_offset = batch_end
            self.next_unmatch_idx += len(batch_page_ids)
        self.last_hash_ids = []
        if materialized_history_rows > 0:
            self.acc_tensor = {
                name: value[materialized_history_rows:]
                for name, value in self.acc_tensor.items()
            }
        self.prefill_hash_prefix_len = max(
            0, self.prefill_hash_prefix_len - residual_len,
        )
        if history_tensor:
            self.history_write_cursor += history_row_count
        self.pending_history_hash = None
        self.pending_history_tensor = {}

    def extend_decode(self, hash_ids: List[int], tensor_delta: Dict[str, Any]) -> None:
        with self._io_lock:
            self._extend_decode_unlocked(hash_ids, tensor_delta)

    def drain_full_pages(self) -> None:
        with self._io_lock:
            self._drain_full_pages_unlocked()

    def flush_residual(self) -> None:
        with self._io_lock:
            self._flush_residual_unlocked()

    def has_full_page(self) -> bool:
        with self._io_lock:
            return len(self.last_hash_ids) >= self.page_size

    def has_pending(self) -> bool:
        """是否还有未 publish 的 KV 或未 append 的 history tail。"""
        with self._io_lock:
            return bool(self.last_hash_ids or self.pending_history_hash is not None)

    @property
    def is_prefill_role(self) -> bool:
        """本 bk 是否属于 prefill 角色；plan 为 None 时按 False。"""
        return bool(self.plan is not None and self.plan.is_prefill_role)

@dataclass
class SglangSessionJobData:
    # Compatibility/diagnostic mirror only.  Admission correctness lives in
    # ``_GenerateLease`` below because SessionLockManager may evict idle data
    # while a request is waiting for a remote scheduler acknowledgement.
    pending_flush: Optional["_KVBookkeeper"] = None
    active_generate_rid: Optional[str] = None
    cancelled_generate_rid: Optional[str] = None
    active_generate_done: Optional[Future] = None


@dataclass
class _GenerateLease:
    """Non-evictable ownership fence for one session's engine/MM lifecycle."""

    session_id: str
    rid: str
    done: Future = field(default_factory=Future)
    backend_done_signal: Future = field(default_factory=Future)
    cancelled: bool = False
    poisoned_error: Optional[BaseException] = None
    backend_done: bool = False
    framework_release_started: bool = False
    framework_resources_released: bool = False
    # ``bk.alloc`` is one activation-scoped blocking MM transaction.  The
    # worker and cancel hook linearize on the lease registry lock so a cancel
    # cannot arrive just before MM registers its request and get lost.
    allocation_started: bool = False
    allocation_done: threading.Event = field(
        default_factory=threading.Event, repr=False,
    )
    allocation_cancel_future: Optional[Future] = field(
        default=None, repr=False,
    )
    # Logical L1 capacity ownership follows the same non-evictable lifecycle
    # as MM refs.  The data-flow lease owns all keyed/private reservations,
    # same-rid transfer, exclusive growth, release and poison semantics.
    capacity_lease: Optional[PageAdmissionLease] = None
    # Model-family extensions may stage request-local plans here between the
    # common capacity preflight and the first MM allocation.  Ownership stays
    # with this non-evictable lease instead of a backend-global side table.
    adapter_state: Dict[str, Any] = field(default_factory=dict)


class _SglangTerminalUnconfirmed(RuntimeError):
    """The backend cannot prove that SGLang stopped touching request memory."""

class SglangBackendException(Exception):
    def __init__(self, message, data=None):
        super().__init__(message)
        self.status = message
        self.data = data

    def __str__(self) -> str:
        """Expose the actionable backend detail to transports and UIs."""

        detail = self.data.get("__backend_msg") if isinstance(self.data, dict) else None
        if detail and str(detail) != str(self.status):
            return f"{self.status}: {detail}"
        return str(self.status)


class KVSlotUnderallocationError(RuntimeError):
    """MemoryManager returned fewer positional KV slots than the engine requires."""


class KVPhysicalCapacityError(RuntimeError):
    """One request's physical KV footprint cannot fit in the backing pool."""


def _public_generate_error(exc: Exception) -> SglangBackendException:
    """Normalize an internal failure at the public ``generate`` boundary.

    Typed data-flow exceptions remain available through stable envelope fields
    instead of leaking as a second public exception protocol.  In particular,
    an authoritative missing history session must never be grouped with an RPC
    transport/protocol failure: callers may retry infrastructure failures, but
    only the former is eligible for the prefill-defer path handled before this
    boundary.
    """
    if isinstance(exc, SglangBackendException):
        return exc

    if isinstance(exc, HistorySessionMissingError):
        error_kind = "history_session_missing"
    elif isinstance(exc, MemoryManagerTransportError):
        error_kind = "memory_manager_transport"
    elif isinstance(exc, MemoryManagerProtocolError):
        error_kind = "memory_manager_protocol"
    elif isinstance(exc, MemoryManagerRemoteError):
        error_kind = "memory_manager_remote"
    elif isinstance(exc, MemoryManagerRPCError):
        error_kind = "memory_manager_rpc"
    elif isinstance(exc, HistoryPlanError):
        error_kind = "history_plan_invalid"
    elif isinstance(exc, HistorySnapshotError):
        error_kind = "history_snapshot_invalid"
    elif isinstance(exc, PageAllocationPlanError):
        error_kind = "kv_page_allocation"
    elif isinstance(exc, KVPhysicalCapacityError):
        error_kind = "kv_physical_capacity"
    elif isinstance(exc, KVPageAdmissionPoisonedError):
        error_kind = "kv_capacity_admission_poisoned"
    else:
        error_kind = "backend_internal"

    data: Dict[str, Any] = {
        "task_abort": True,
        "__backend_msg": f"generate failed [{error_kind}]: {exc}",
        "__backend_error_kind": error_kind,
        "__backend_error_type": type(exc).__name__,
    }
    if isinstance(exc, MemoryManagerRPCError):
        data["__backend_operation"] = exc.method
    return SglangBackendException("error", data)


def _apply_replica_dist_init_addr(
    backend_params: Dict[str, Any],
    *,
    master_addr: Optional[str],
    master_port: Optional[int],
) -> None:
    """Bind a single-node embedded engine to its launch-owned replica port."""

    if int(backend_params.get("nnodes", 1)) != 1:
        return
    if not master_addr or master_port is None:
        return
    port = int(master_port)
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid replica master_port: {port}")
    backend_params["dist_init_addr"] = f"{master_addr}:{port}"


class SglangBackend(PreprocessMixin, RoleImpl):
    async def _run_kv_operation(
        self, lane: str, operation: Callable, *args: Any,
    ) -> Any:
        """Run blocking memory-manager work without blocking the event loop.

        Lightweight test backends use asyncio's shared executor. Production
        instances install isolated lanes through :class:`_KVExecutorPools`.
        Copy the submitting request context so timeline and function-trace
        metadata remain attached to MemoryManager RPCs in the worker thread.

        Cancelling an asyncio wrapper does not stop the worker thread.  Defer
        cancellation until that worker has returned; otherwise graph cleanup
        can release an AllocationInfo while the old worker is still allocating
        or publishing it.
        """
        pools = getattr(self, "_kv_executors", None)
        executor = pools.executor(lane) if pools is not None else None
        request_context = contextvars.copy_context()
        future = asyncio.get_running_loop().run_in_executor(
            executor, request_context.run, operation, *args)
        deferred_cancel: Optional[asyncio.CancelledError] = None
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError as exc:
                deferred_cancel = deferred_cancel or exc

        try:
            result = future.result()
        except BaseException as operation_error:
            if deferred_cancel is not None:
                raise deferred_cancel from operation_error
            raise
        if deferred_cancel is not None:
            raise deferred_cancel
        return result

    async def _run_kv_allocation(
        self,
        lease: _GenerateLease,
        operation: Callable[[], Any],
    ) -> Any:
        """Linearize one MM allocation with the activation's cancel hook.

        The registry lock closes both lost-cancel interleavings: cancellation
        before this worker owns the lock sets ``lease.cancelled`` and the MM RPC
        is never entered; cancellation after it owns the lock observes
        ``allocation_started`` and submits the out-of-band control RPC. The
        completion event fences the exact lease object, rather than reusable
        session/RID strings, so a late control worker cannot target a successor.

        ``operation`` stays outside the registry lock because it may block on
        capacity. Its ``finally`` publishes completion even on MM failure,
        allowing the control worker and generate finalizer to join the same
        allocation epoch without polling shared request state.
        """

        def guarded_operation() -> Any:
            lock, leases = self._generate_lease_registry()
            with lock:
                if (
                    leases.get(lease.session_id) is not lease
                    or lease.cancelled
                ):
                    lease.allocation_done.set()
                    raise asyncio.CancelledError(
                        "KV allocation cancelled before MM registration"
                    )
                lease.allocation_started = True
                lease.allocation_done.clear()
            try:
                return operation()
            finally:
                with lock:
                    lease.allocation_started = False
                    lease.allocation_done.set()

        return await self._run_kv_operation(
            _KVExecutorPools.MUTATION, guarded_operation,
        )

    def _submit_request_allocation_cancel(
        self, lease: _GenerateLease,
    ) -> Optional[Future]:
        """Wake a blocked MM KV allocation and fence an acknowledged signal.

        The active allocation can occupy every mutation worker, so this must
        use the dedicated control lane.  Retry briefly to cover request
        registration races; once MM acknowledges its durable event, stop
        issuing RPCs and only wait for the local allocation epoch to finish.
        Engine abort and normal request cleanup remain authoritative when an
        older MemoryManager does not implement the control method.
        """
        if not getattr(self, "_has_kv_cache", False):
            return None
        pools = getattr(self, "_kv_executors", None)
        cancel_allocation = getattr(
            getattr(self, "memory_manager", None),
            "cancel_request_allocation",
            None,
        )
        if pools is None or not callable(cancel_allocation):
            return None

        request_context = contextvars.copy_context()

        def invoke() -> None:
            attempts = 0
            result: Any = None
            retry_delay = _KV_ALLOCATION_CANCEL_INITIAL_RETRY_SECONDS
            signalled = False
            while (
                not lease.allocation_done.is_set()
                and attempts < _KV_ALLOCATION_CANCEL_MAX_ATTEMPTS
            ):
                attempts += 1
                try:
                    result = cancel_allocation(
                        "kv_cache",
                        req_id=lease.rid,
                        session_id=lease.session_id,
                    )
                except Exception:
                    if attempts == 1:
                        logger.warning(
                            "[cancel_generate.mm_allocation] session=%s "
                            "rid=%s request failed; retrying with a bounded "
                            "control budget",
                            lease.session_id,
                            lease.rid,
                            exc_info=True,
                        )
                else:
                    if (
                        isinstance(result, Mapping)
                        and result.get("signalled") is True
                    ):
                        # The MM event is durable for this active lifecycle.
                        # Further RPCs add load but cannot strengthen it.
                        signalled = True
                        break
                lease.allocation_done.wait(retry_delay)
                retry_delay = min(
                    retry_delay * 2.0,
                    _KV_ALLOCATION_CANCEL_MAX_RETRY_SECONDS,
                )

            if signalled:
                # Preserve the local epoch fence without repeatedly hitting MM.
                lease.allocation_done.wait()
            elif not lease.allocation_done.is_set():
                logger.warning(
                    "[cancel_generate.mm_allocation] session=%s rid=%s "
                    "gave up signalling after %d attempts; allocation owns "
                    "normal timeout/cleanup",
                    lease.session_id,
                    lease.rid,
                    attempts,
                )
            logger.info(
                "[cancel_generate.mm_allocation] session=%s rid=%s "
                "attempts=%d result=%s",
                lease.session_id,
                lease.rid,
                attempts,
                result,
            )

        try:
            return pools.executor(_KVExecutorPools.CONTROL).submit(
                request_context.run, invoke,
            )
        except RuntimeError:
            logger.warning(
                "[cancel_generate.mm_allocation] session=%s rid=%s "
                "control executor unavailable",
                lease.session_id,
                lease.rid,
                exc_info=True,
            )
            return None

    async def _join_allocation_cancel_cancellation_resilient(
        self,
        lease: _GenerateLease,
    ) -> Optional[asyncio.CancelledError]:
        """Join a control retry before the same RID can start a new epoch."""

        lock, _leases = self._generate_lease_registry()
        with lock:
            control_future = lease.allocation_cancel_future
        if control_future is None:
            return None

        async def join_control() -> None:
            await asyncio.wrap_future(control_future)

        task = asyncio.create_task(
            join_control(), name=f"kv-allocation-cancel:{lease.rid}",
        )
        deferred_cancel = await self._join_task_cancellation_resilient(task)
        task.result()
        return deferred_cancel

    @staticmethod
    async def _join_task_cancellation_resilient(
        task: asyncio.Task,
    ) -> Optional[asyncio.CancelledError]:
        """Wait for ``task`` while remembering, rather than forwarding, cancels."""
        deferred_cancel: Optional[asyncio.CancelledError] = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                # A child that cancels itself is handled by ``task.result()``;
                # otherwise the cancellation belongs to the owner even if the
                # child happened to finish in the same event-loop turn.
                if not task.cancelled():
                    deferred_cancel = deferred_cancel or exc
            except BaseException:
                # The task owns its exception.  Joining is complete and the
                # caller retrieves it exactly once through ``task.result()``.
                break
        return deferred_cancel

    def _shutdown_kv_executors(self) -> None:
        """Stop the dedicated KV pools while MemoryManager is still alive."""
        pools = getattr(self, "_kv_executors", None)
        if pools is not None:
            pools.shutdown()

    def _configure_server_args_before_model_metadata(self) -> None:
        """Allow a model backend to adjust ``ServerArgs`` before inspection.

        The shared builder deliberately starts in language-only mode because
        split-tower models normally inject embeddings through RequestCache.
        Encoder-decoder models that use SGLang's native multimodal scheduling
        metadata (for example Whisper cross-attention) can opt back in here.
        The hook runs before ``get_model_config()`` and before Engine creation.
        """
        return None

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Apply model-owned RequestCache schema substitutions, if any."""

    def _build_request_cache_request_metadata(
        self,
        *,
        input_params: Dict[str, Any],
        direct_inputs: Dict[str, Any],
        prefill_len: int,
    ) -> Dict[str, Any]:
        """Return small model-owned metadata that must survive prefill.

        SGLang may release the large ``request_cache_input_tensors`` mapping
        after prefill. Model families can preserve compact decode invariants
        here without leaking model-specific fields into the shared backend.
        """

        del input_params, direct_inputs, prefill_len
        return {}

    def __init__(self, name: str, graph_path: str, config: Dict,
            **kwargs) -> None:
        backend_params = config["backend_params"]

        # The launcher reserves a distinct master port for every role replica.
        # A static config-level dist_init_addr is shared by all replicas and
        # therefore collides as soon as two independent TP=1 engines land on
        # the same host (for example a 1P2D deployment). Single-node SGLang
        # engines must use the replica-owned rendezvous address instead.
        _apply_replica_dist_init_addr(
            backend_params,
            master_addr=kwargs.get("master_addr"),
            master_port=kwargs.get("master_port"),
        )

        # Batch streamed decode callbacks by default to reduce per-token IPC
        # and Entry scheduling overhead. Model configs can still request a
        # different interval explicitly (for example, ASR uses 1).
        backend_params.setdefault("stream_interval", 4)

        # ── pop LLM-specific keys before delegating to the shared builder.
        # The shared builder (sglang_init.build_server_args_from_backend_params)
        # only handles the generic CLI / multinode / model_config flow that
        # the diffusion backbone also needs. RequestCache + history-info
        # plumbing + trigger-token map + emit_recompute_frame stay here.
        dp_size = backend_params.get("dp_size", 1)  # 在 pop 修改前先读取
        request_cache_config = backend_params.pop("request_cache_config", {})
        if not isinstance(request_cache_config, Mapping):
            raise ValueError("request_cache_config must be a mapping")
        validate_request_cache_feedback_authoring(request_cache_config)
        history_info_page_count = backend_params.pop(
            "history_info_page_count", None,
        )
        if history_info_page_count is not None:
            if (isinstance(history_info_page_count, bool)
                    or not isinstance(history_info_page_count, int)
                    or history_info_page_count <= 0):
                raise ValueError(
                    "history_info_page_count must be a positive integer"
                )
        self._configured_history_info_page_count = history_info_page_count
        # KV matching/recompute planning is owned by generate. Keep accepting the
        # legacy option so existing configs still parse, but history embeddings
        # are always registered for L3 because an execution-time miss may need
        # to rebuild any part of the logical history.
        backend_params.pop("emit_recompute_frame", None)
        allocation_timeout = backend_params.pop("kv_allocation_timeout", None)
        legacy_ready_timeout = backend_params.pop(
            "kv_pages_ready_timeout", None,
        )
        if allocation_timeout is not None and legacy_ready_timeout is not None:
            raise ValueError(
                "kv_allocation_timeout and deprecated "
                "kv_pages_ready_timeout cannot both be set"
            )
        if allocation_timeout is None:
            allocation_timeout = (
                legacy_ready_timeout
                if legacy_ready_timeout is not None else 10.0
            )
        if isinstance(allocation_timeout, bool):
            raise ValueError(
                "kv_allocation_timeout must be a finite non-negative number"
            )
        try:
            self.kv_allocation_timeout = float(allocation_timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "kv_allocation_timeout must be a finite non-negative number"
            ) from exc
        if (
            not math.isfinite(self.kv_allocation_timeout)
            or self.kv_allocation_timeout < 0
        ):
            raise ValueError(
                "kv_allocation_timeout must be a finite non-negative number"
            )
        if legacy_ready_timeout is not None:
            logger.warning(
                "backend_params.kv_pages_ready_timeout is deprecated; "
                "use kv_allocation_timeout. The timeout now covers the "
                "combined blocking residency/allocation operation."
            )
        kv_executor_config = backend_params.pop("kv_executor", None)
        if kv_executor_config is not None and not isinstance(
            kv_executor_config, Mapping
        ):
            raise ValueError("kv_executor must be a mapping")

        # ``trigger_token_map`` (optional, default empty): generic dispatch
        # mechanism — when a sampled token id matches a key, the per-step
        # output frame gets the mapped field name attached. Graph DSL wires
        # ``inputs_or`` against that named edge to route the request to a
        # downstream role.
        #
        # YAML accepts two shapes (mix freely):
        #   trigger_token_map:
        #     128000: to_some_edge          # single id → field name
        #     ranges:                       # ranges (inclusive) → field name
        #       - { start: 128044, end: 128076, field: to_diffusion }
        #       - { start: 130103, end: 130106, field: to_diffusion }
        #
        # For HunyuanImage-3 the actual cot stop tokens are the image-ratio
        # tokens emitted right before image generation (see HF
        # ``modeling_hunyuan_image_3.py:3301`` —
        # ``final_stop_tokens = list(range(start_ratio_token_id, end_ratio_token_id + 1))``
        # plus ``ratio_token_other_slices`` — i.e. <img_ratio_0..32> = 128044..128076
        # and <img_ratio_33..36> = 130103..130106). We expand any provided ranges
        # into a flat int → field-name dict at init time.
        raw_trigger_map = backend_params.pop("trigger_token_map", {}) or {}
        flat_trigger_map: Dict[int, str] = {}
        for k, v in raw_trigger_map.items():
            if k == "ranges":
                for spec in (v or []):
                    start = int(spec["start"])
                    end = int(spec["end"])
                    field = str(spec["field"])
                    for tid in range(start, end + 1):
                        flat_trigger_map[tid] = field
            else:
                flat_trigger_map[int(k)] = str(v)
        self._trigger_token_map: Dict[int, str] = flat_trigger_map
        # When a trigger fires we abort the engine request and surface a
        # synthetic finish_reason_type so the rest of generate's finally /
        # publish path runs unchanged. Cached here for the per-token loop.
        self._trigger_finish_reason_prefix = "trigger_to_"

        # ── delegate generic ServerArgs construction.
        from omni_flow.compute_flow.utils.sglang_init import (
            build_server_args_from_backend_params,
        )
        server_args, model_config, host_ip = (
            build_server_args_from_backend_params(backend_params)
        )
        self.server_args = server_args
        self.model_config = model_config
        if host_ip is not None:
            self.host_ip = host_ip
        nnodes = int(server_args.nnodes)

        self._configure_server_args_before_model_metadata()

        (
            self._sglang_model_config,
            MODEL_HIDDEN_SIZE,
            dtype,
        ) = _runtime_model_metadata(server_args, self.model_config)

        # ── super().__init__ 先跑：它内部解析图（self.graph_parsers），之后才能按
        # 本 Role 在图里声明的 ``global_parameters`` 派生开关。RoleImpl.__init__
        # 不读取 server_args.request_cache_config / enable_request_cache，且 Engine
        # 在本方法末尾（line ~302）才构造，所以把 RC-config 装配挪到 super 之后、
        # Engine 之前是安全的。
        assert dp_size % nnodes == 0, f"dp_size {dp_size} not divisible by nnodes {nnodes}"
        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, only_master_serve=False, **kwargs)

        # This registry deliberately does not use SessionLockManager storage:
        # its idle cleaner cannot distinguish a remotely-draining request from
        # an unused session and could otherwise admit a successor after 600s.
        self._generate_leases_lock = threading.RLock()
        self._generate_leases: Dict[str, _GenerateLease] = {}
        self._defer_generate_admission_until_tmp_release = True
        self._kv_executors = _KVExecutorPools.from_config(
            name,
            kv_executor_config,
            max_concurrency=int(
                getattr(server_args, "max_running_requests", 0) or 16
            ),
        )
        logger.info(
            "[SglangBackend %s] KV executor workers: mutation=%d control=%d",
            name,
            self._kv_executors.worker_counts[_KVExecutorPools.MUTATION],
            self._kv_executors.worker_counts[_KVExecutorPools.CONTROL],
        )

        # 两个独立开关（见 _bound_global_param_names）：
        #   _has_history_info: 图里本 Role 是否绑定 ``history_info`` GlobalParameter。
        #       决定是否注入 history_info RC 参数 + 走 history 读写 / patch_req_info。
        #   _has_kv_cache:     图里本 Role 是否绑定 ``kv_cache`` GlobalParameter。
        #       决定是否开 sglang MM-backed KV（enable_request_cache=2，驱动 sglang
        #       各 ``if RequestCache:`` 门）+ 后端是否申请 KV slot。关掉后 sglang
        #       用自带 RadixCache/allocator 维持内部 KV 管理。
        _bound_gp = self._bound_global_param_names()
        _history_binding = self._bound_global_param_name("history_info")
        _kv_binding = self._bound_global_param_name("kv_cache")
        self._has_history_info = _history_binding is not None
        self._has_kv_cache = _kv_binding is not None

        # Omni Flow owns request KV/history lifetime itself.  Native SGLang PD,
        # asynchronous decode-KV offload, and HiCache introduce additional
        # per-request transfers for which this embedded API exposes no join.
        # Refuse those combinations rather than opening the local fence on an
        # acknowledgement that does not cover all memory users.
        native_disagg_mode = str(
            getattr(server_args, "disaggregation_mode", "null") or "null"
        ).lower()
        if native_disagg_mode not in ("null", "none", ""):
            raise ValueError(
                "SglangBackend does not support native SGLang disaggregation; "
                "use Omni Flow's graph-level prefill/decode roles"
            )
        if bool(getattr(
            server_args, "disaggregation_decode_enable_offload_kvcache", False,
        )):
            raise ValueError(
                "SglangBackend cannot safely join asynchronous decode KV offload"
            )
        if self._has_kv_cache and bool(
            getattr(server_args, "enable_hierarchical_cache", False)
        ):
            raise ValueError(
                "external Omni KV cache cannot be combined with SGLang HiCache"
            )
        logger.info(
            f"[SglangBackend {name}] bound global_parameters={sorted(_bound_gp)} "
            f"has_history_info={self._has_history_info} has_kv_cache={self._has_kv_cache}"
        )
        # history_info 与 kv_cache 是两个完全正交的能力位：history-only
        # 每轮完整 prefill，SGLang 使用自己的 KV allocator；kv-only 仍可做外部
        # 前缀匹配/publish，但不持久化多轮输入。
        logger.info(
            f"[SglangBackend {name}] cache capabilities: "
            f"history_info={self._has_history_info} kv_cache={self._has_kv_cache}"
        )

        request_cache_config.setdefault("request_cache_name_dtype_dim", [])
        request_cache_config.setdefault("request_cache_input_names", [])
        request_cache_config.setdefault("request_cache_output_names", [])
        request_cache_config.setdefault("request_cache_server_output_names", [])
        request_cache_config.setdefault("request_cache_input_defaults", {})

        def request_cache_add_default_params(name, dtype, dim):
            register_request_cache_param(request_cache_config, name, dtype, dim)
            if name not in request_cache_config["request_cache_input_names"]:
                request_cache_config["request_cache_input_names"].append(name)
            if name not in request_cache_config["request_cache_output_names"]:
                request_cache_config["request_cache_output_names"].append(name)

        # ``*_key`` 属性无条件设置：PreprocessMixin 在请求期读它们（即便本 Role
        # 不绑 history_info，属性也需存在）。仅 history_info 缺失时跳过参数注入。
        self.history_input_ids_key = HISTORY_INPUT_IDS_KEY
        self.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
        self.history_input_embs_key = HISTORY_INPUT_EMBS_KEY
        if self._has_history_info:
            request_cache_add_default_params(self.history_input_ids_key, "int32", 1)
            request_cache_add_default_params(self.history_input_hash_ids_key, "int32", 1)
            request_cache_add_default_params(
                self.history_input_embs_key, dtype, MODEL_HIDDEN_SIZE,
            )
            # Model-specific compact layout belongs in generic history session
            # metadata, not in a per-token RequestCache axis.
            self._register_extra_request_cache_params(
                request_cache_config, request_cache_add_default_params,
                dtype=dtype, hidden_size=MODEL_HIDDEN_SIZE,
                emit_recompute_frame=True,
            )

        self._configure_request_cache_config(
            request_cache_config,
            model_hidden_size=MODEL_HIDDEN_SIZE,
            model_dtype=dtype,
        )
        # Hash IDs identify persisted history/KV rows; no current model reads
        # them as a forward tensor. Older configs put every history field in
        # both lists, which unnecessarily captured hash storage into graphs.
        request_cache_config["request_cache_input_names"] = [
            field_name
            for field_name in request_cache_config["request_cache_input_names"]
            if field_name != self.history_input_hash_ids_key
        ]

        validate_explicit_request_cache_feedback_names(request_cache_config)
        _has_param_buffers = bool(
            request_cache_config.get("request_cache_input_names")
            or request_cache_config.get("request_cache_output_names")
        )

        # RequestCache staging follows the engine's own prefill budget; it no
        # longer carries an independent chunk-size setting.
        request_cache_config_str = json.dumps(request_cache_config)
        # 两个由图绑定独立派生的开关：
        #   enable_request_cache (0/1): request_cache 的输入/输出 param buffer 机制
        #     （read/write/patch_req_info）。history_info 多轮 history 也走这条通路，
        #     所以有 history 或声明了非空 input/output names 时置 1。
        #   enable_omni_kv_cache (bool): 外部 MM-backed 全局 KV pool（跨 role 共享前缀
        #     KV，走 OmniFlowRadixCache + OmniPagedTokenToKVPoolAllocator）。
        #     有 kv_cache 时开启；否则 sglang 用自带 RadixCache/allocator。
        self.server_args.enable_request_cache = (
            1 if (self._has_history_info or _has_param_buffers) else 0
        )
        self.server_args.enable_omni_kv_cache = bool(self._has_kv_cache)
        self.server_args.request_cache_config = request_cache_config_str
        self.request_cache_config = json.loads(request_cache_config_str)
        _request_cache_enabled = bool(self.server_args.enable_request_cache)
        _external_kv_enabled = bool(self.server_args.enable_omni_kv_cache)
        _runtime_origins = validate_sglang_runtime_contract(
            _SGLANG_BOOTSTRAP,
            server_args=self.server_args,
            engine_cls=Engine,
            require_request_cache=_request_cache_enabled,
            require_external_kv=_external_kv_enabled,
            required_request_cache_methods=(
                (
                    "init_buffer",
                    "patch_req_info",
                    "read_from_request_cache_wrapper",
                    "finish_forward",
                    "read_from_request_cache",
                    "write_to_request_cache",
                )
                if _request_cache_enabled
                else ()
            ),
        )
        logger.info(
            "[SglangBackend %s] verified Omni SGLang runtime: origins=%s "
            "enable_request_cache=%r enable_omni_kv_cache=%r "
            "request_cache_module=%s",
            name,
            _runtime_origins,
            self.server_args.enable_request_cache,
            self.server_args.enable_omni_kv_cache,
            os.environ.get("REQUEST_CACHE_MODULE_PATH", ""),
        )

        # Engine.__init__ 内部会调用 signal.signal(SIGQUIT, ...)，但该调用只能在
        # 进程主线程中执行。当 SglangBackend 作为 Ray async actor 运行时，__init__
        # 在 asyncio event loop 线程（非主线程）中执行，会导致 ValueError。
        # 解决方案：临时 monkeypatch signal.signal，在非主线程时静默忽略注册，
        # 还原后不影响任何其他代码逻辑。
        import signal as _signal_mod
        _orig_signal = _signal_mod.signal

        def _signal_safe(signum, handler):
            if threading.current_thread() is threading.main_thread():
                return _orig_signal(signum, handler)
            # 非主线程：静默忽略，不抛出 ValueError
            logger.warning(
                f"[SglangBackend] Skipping signal.signal({signum}) registration: "
                "not in main thread (Ray async actor). "
                "SIGQUIT-based child-process cleanup is disabled."
            )

        _signal_mod.signal = _signal_safe
        self._validate_server_args()
        try:
            # The launcher port was probed before this actor imported and
            # validated the model.  Refresh it immediately before the local
            # TP subprocesses bind, otherwise long model startups can lose the
            # port to an unrelated process and fail with EADDRINUSE.
            from omni_flow.compute_flow.utils.sglang_init import (
                refresh_single_node_dist_init_addr,
            )
            refresh_single_node_dist_init_addr(self.server_args)
            self.engine = Engine(server_args=self.server_args)
        finally:
            _signal_mod.signal = _orig_signal  # 必须还原，避免影响其他代码
        self.session_request_count_limit = self.server_args.max_running_requests * 2
        self.session_job_clear_period_sec = 1200

        request_cache_config = json.loads(server_args.request_cache_config)
        self.all_cache_info = parse_cache_name_dtype_dim(request_cache_config["request_cache_name_dtype_dim"])
        self.input_keys = request_cache_config["request_cache_input_names"]
        self.output_keys = request_cache_config["request_cache_output_names"]
        self.server_output_keys = request_cache_config["request_cache_server_output_names"]
        self.request_cache_input_defaults = dict(
            request_cache_config.get("request_cache_input_defaults", {})
        )
        self._history_schema: Optional[PersistedHistorySchema] = None
        if self._has_history_info:
            # Freeze one ordered declaration before any MM allocation.  Every
            # history writer (decode, CFG sibling, and storage registration)
            # consumes this object instead of reconstructing field unions.
            self._history_schema = PersistedHistorySchema.from_cache_info(
                self.all_cache_info,
                input_names=self.input_keys,
                output_names=self.output_keys,
                server_output_names=self.server_output_keys,
            )
        # assert "input_embs" in self.input_keys and "input_embs" in self.output_keys, f"input_embs must in input_keys and output_keys: {self.input_keys} {self.output_keys}"

        self.__init_storage()
        self.stream=True

        # KV cache 总 token 容量（常量，请求期做容量校验用）：
        #   page_count（本 rank slot 数）× page_size × cp_size。
        # CP 下各 rank 只存 1/cp_size 的 KV，整体容量按 cp_size 放大。
        _cp_size = int(getattr(self.server_args, "attn_cp_size", 1) or 1)
        self.kv_capacity_tokens = int(self.page_count) * int(self.server_args.page_size) * _cp_size
        # Admission accounts active private/COW slots, not immutable shared
        # hits.  An optional headroom keeps pages available for control-plane
        # work or model-specific allocations without changing the hard pool
        # capacity check below.
        configured_page_budget = int(os.environ.get(
            "OMNI_FLOW_KV_ACTIVE_PAGE_BUDGET", str(self.page_count),
        ))
        admission_headroom = int(os.environ.get(
            "OMNI_FLOW_KV_ADMISSION_HEADROOM_PAGES", "0",
        ))
        if configured_page_budget <= 0 or admission_headroom < 0:
            raise ValueError(
                "OMNI_FLOW_KV_ACTIVE_PAGE_BUDGET must be positive and "
                "OMNI_FLOW_KV_ADMISSION_HEADROOM_PAGES must be non-negative"
            )
        active_page_budget = min(
            int(self.page_count), configured_page_budget,
        ) - admission_headroom
        if active_page_budget <= 0:
            raise ValueError(
                "KV active page budget is empty after admission headroom"
            )
        self._kv_page_admission = _WeightedPageAdmission(active_page_budget)
        logger.info(
            "[SglangBackend %s] capacity-aware KV admission: "
            "active_page_budget=%d physical_pages=%d headroom=%d",
            self.name, active_page_budget, self.page_count, admission_headroom,
        )

        # Hook for model-specific post-Engine setup (lazy tokenizer
        # caches, architecture detection, etc.). Default is a no-op.
        self._post_engine_init()

        self.start()

    def _register_extra_request_cache_params(
        self, request_cache_config, request_cache_add_default_params,
        *, dtype, hidden_size: int, emit_recompute_frame: bool,
    ) -> None:
        """Hook: register additional RequestCache params during __init__
        (before the Engine is built). Default: no-op.

        ``request_cache_add_default_params(name, dtype, dim)`` appends the
        param to the in-flight config. Subclasses (e.g. HunyuanImage-3
        3D mRoPE positions) use this to add their own ``history_info``
        axes and set the corresponding ``*_key`` attribute.
        """
        return None

    def _validate_server_args(self) -> None:
        """Hook: validate model-specific launch constraints before Engine start."""
        return None

    def _build_prefill_atomic_ranges(
        self, history_metadata: Dict[str, Any]
    ) -> List[List[int]]:
        """Hook: return sorted indivisible prefill ranges from session metadata."""
        return []

    def _validated_prefill_atomic_ranges(
        self, history_metadata: Dict[str, Any], total_len: Optional[int] = None,
    ) -> List[List[int]]:
        ranges = self._build_prefill_atomic_ranges(history_metadata) or []
        total_len = (1 << 62) if total_len is None else int(total_len)
        normalized = []
        previous_end = 0
        for index, item in enumerate(ranges):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"invalid prefill atomic range {index}: {item!r}")
            start, end = int(item[0]), int(item[1])
            if not (previous_end <= start < end <= total_len):
                raise ValueError(
                    f"invalid or overlapping prefill atomic range {index}: "
                    f"[{start},{end}) previous_end={previous_end} "
                    f"total_len={total_len}"
                )
            normalized.append([start, end])
            previous_end = end
        return normalized

    def _post_engine_init(self) -> None:
        """Hook: model-specific setup after the Engine is constructed.
        Default: no-op."""
        return None

    def _adjust_matched_prefix_len(
        self, *, meta: "RequestMeta", input_params: Dict[str, Any],
        history_hash_ids: List[int], prefix_len: int, prefill_len: int,
    ) -> int:
        """Hook for attention semantics that constrain reusable boundaries.

        The generic causal model accepts the longest content-addressed prefix.
        Model subclasses may only move the boundary backwards.
        """
        return prefix_len

    def _stop_backend_before_infrastructure(self) -> None:
        """Stop SGLang and KV lanes at Role's post-request drain boundary.

        Active control-flow engines must cancel/join generate first: that path
        signals a blocked MM allocation through the dedicated CONTROL lane.
        Only then is it safe to call `ThreadPoolExecutor.shutdown(wait=True)`.
        Conversely, MemoryManager/HTTP infrastructure must remain alive until
        both lanes have joined.  Role invokes this hook at exactly that middle
        boundary for synchronous and asynchronous shutdown alike.
        """

        if hasattr(self, 'engine') and self.engine is not None:
            try:
                self.engine.shutdown()
            except Exception as e:
                logger.warning(f"[SglangBackend.stop] engine.shutdown() raised: {e}")
        self._shutdown_kv_executors()

    def stop(self):
        """Drain graph calls, then stop SGLang/KV workers and infrastructure."""

        if not getattr(self, "_started", False):
            # Construction can create SGLang/KV resources before Role.start().
            # Preserve the historical ability to clean up that partial state.
            self._stop_backend_before_infrastructure()
            return
        super().stop()

    async def stop_async(self) -> None:
        """Async counterpart of :meth:`stop`, including partial construction.

        Role.stop_async() intentionally returns immediately when Role.start()
        never completed.  SglangBackend is different: model-engine and KV
        executor construction precedes that lifecycle flag, so startup failure
        can leave real processes/threads behind even though ``_started`` is
        false.  Mirror the synchronous partial-state fallback here; once the
        role is started, delegate to Role so active graph calls are drained
        before this backend's shutdown hook runs.
        """

        if not getattr(self, "_started", False):
            self._stop_backend_before_infrastructure()
            return
        await super().stop_async()

    def _get_kv_page_count_for_storage(self) -> int:
        """读取已注册的 KV pool 页数，并容忍启动期 MemoryManager 短暂繁忙。

        ``MemoryManagerClient`` 为保持 RPC 调用方兼容性，会把 IPC 超时转换为
        ``None``。这里若不拦截，后续 ``None * 2`` 只会产生无上下文的 TypeError。
        """
        attempts = int(getattr(
            self, "kv_page_count_max_attempts", _KV_PAGE_COUNT_MAX_ATTEMPTS
        ))
        timeout = float(getattr(
            self, "kv_page_count_timeout_seconds", _KV_PAGE_COUNT_TIMEOUT_SECONDS
        ))
        retry_interval = float(getattr(
            self, "kv_page_count_retry_interval_seconds",
            _KV_PAGE_COUNT_RETRY_INTERVAL_SECONDS,
        ))
        attempts = max(1, attempts)

        last_result = None
        for attempt in range(1, attempts + 1):
            try:
                result = self.memory_manager.get_page_count(
                    "kv_cache", http_timeout=timeout
                )
            except Exception as exc:
                logger.warning(
                    "[SglangBackend %s] get_page_count(kv_cache) attempt %d/%d "
                    "raised %r",
                    self.name, attempt, attempts, exc,
                )
                result = None
            last_result = result
            if isinstance(result, int) and not isinstance(result, bool) and result > 0:
                return result

            if attempt < attempts:
                logger.warning(
                    "[SglangBackend %s] get_page_count(kv_cache) returned %r "
                    "on attempt %d/%d; retrying in %.1fs",
                    self.name, result, attempt, attempts, retry_interval,
                )
                time.sleep(retry_interval)

        raise RuntimeError(
            f"[SglangBackend {self.name}] unable to obtain a positive kv_cache "
            f"page_count after {attempts} attempt(s) (last_result={last_result!r}, "
            f"rpc_timeout={timeout}s). MemoryManager may still be allocating "
            "startup pools; inspect MemoryManager logs and retry the deployment."
        )

    def __init_storage(self):
        """Continuation of __init__: allocate MemoryManager storage pools."""
        if self._has_kv_cache:
            self.page_count = self._get_kv_page_count_for_storage()
        else:
            total_tokens = int(
                getattr(self.server_args, "max_total_tokens", 0) or 0
            )
            if total_tokens <= 0:
                total_tokens = int(self.model_config.get(
                    "max_position_embeddings", 128 * 1024
                ))
            self.page_count = max(
                1, math.ceil(total_tokens / self.server_args.page_size)
            )
        # History is CPU-backed and has a different pressure model from GPU
        # KV.  In particular, realtime sessions replace a dirty tail page on
        # every frame; the old immutable versions remain cache candidates
        # until the external session owner ends the session.  Tying this pool
        # permanently to ``2 * kv_page_count`` makes a C32 paced replay exhaust
        # history long before KV, while enlarging max_total_tokens would also
        # enlarge the much more expensive GPU KV pool.  Keep the historical
        # 2x default, but allow deployments to size physical history pages
        # independently.
        configured_history_pages = getattr(
            self, "_configured_history_info_page_count", None,
        )
        self.history_info_page_count = (
            int(configured_history_pages)
            if configured_history_pages is not None
            else self.page_count * 2
        )

        # history_info 池的总 token 容量（create_output 写 output_tensors 用它）。
        self.history_capacity_tokens = int(self.history_info_page_count) * int(self.server_args.page_size)
        if self._has_history_info:
            schema = getattr(self, "_history_schema", None)
            if not isinstance(schema, PersistedHistorySchema):
                raise RuntimeError(
                    "history storage requires an initialized persisted schema"
                )
            for field in schema.fields:
                self.memory_manager.alloc_global_params(
                    name="history_info",
                    # sub_names_list 是 List[List[str]]，必须双层嵌套。
                    sub_names_list=[[field.name]],
                    page_count=self.history_info_page_count,
                    page_size=self.server_args.page_size,
                    mid_shape=(1,),
                    slice_names_list=[],
                    post_shape=field.post_shape,
                    dtype=field.dtype,
                    device="cpu",
                )

    def _add_http_route_path(self, http_server):
        # Profiler setup/flush can block for seconds and interacts with the
        # tokenizer manager's role loop.  Keep it off the ZMQ IO loop so
        # heartbeat, status, and unrelated control requests remain responsive.
        http_server.register_route(
            '/start_profile', self.start_profile, run_in_worker=True,
        )
        http_server.register_route(
            '/stop_profile', self.stop_profile, run_in_worker=True,
        )

    async def start_profile(self, request) -> dict:
        """Start profiling."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        body = body if isinstance(body, dict) else {}
        await self.engine.tokenizer_manager.start_profile(
            output_dir=body.get("output_dir"),
            start_step=body.get("start_step"),
            num_steps=body.get("num_steps"),
            activities=body.get("activities"),
            with_stack=body.get("with_stack"),
            record_shapes=body.get("record_shapes"),
            profile_by_stage=bool(body.get("profile_by_stage", False)),
            merge_profiles=bool(body.get("merge_profiles", False)),
            profile_prefix=body.get("profile_prefix"),
            profile_stages=body.get("profile_stages"),
        )
        return {
                'success': True,
                'status': 'start_profile',
                'timestamp': datetime.now().isoformat(),
            }
    async def stop_profile(self, request) -> dict:
        """Stop profiling."""
        await self.engine.tokenizer_manager.stop_profile()
        return {
                'success': True,
                'status': 'stop_profile',
                'timestamp': datetime.now().isoformat(),
            }

    def _on_trigger_token(
        self,
        tok_id: int,
        output_dict: Dict[str, Any],
        input_params: Dict[str, Any],
        full_output_tokens: List[int],
    ) -> Optional[str]:
        """Hook: fired in the decode loop when a just-sampled token id is in
        ``self._trigger_token_map``.

        Default behavior: look up the mapped graph-edge field name, attach the
        literal token id under that field (downstream graph edges only need
        presence, but a non-None value keeps ``wrap_output_for_return`` happy),
        and return the field name — or ``None`` when ``tok_id`` is not a
        trigger. The generate loop uses the return value to drive the hard-stop
        / synthetic-finish handoff.

        Subclasses may override to additionally run inline cross-stage work at
        the trigger frame (e.g. HunyuanImage-3 resolves the ratio token →
        gen-image size and rebuilds the DiT prompt), writing extra fields into
        ``output_dict`` so they ride the SAME single-producer frame.
        ``full_output_tokens`` is the fully-accumulated generated chain up to
        and including ``tok_id``.
        """
        field = self._trigger_token_map.get(tok_id)
        if field is not None:
            output_dict[field] = tok_id
        return field

    def _alloc_kv_slots(
        self, *, session_id: str, rid: str, hash_ids: List[int],
        prefix_len: int, prefill_len: int,
        max_new_tokens: int, is_prefill_role: bool,
        force_copy_last_page: bool = False,
        prefix_tail_source_end: int = 0,
    ) -> Tuple[List[int], List[int], int, List[int], Any, List[int]]:
        """按**页位置**解析 KV slot：``slots[k]`` = 第 k 页的物理 slot。

        第一性原理（引擎契约 allocator.py: ``page_id = slots[pos // page_size]``）：
        一个请求占 session 位置 ``[0, prefill_len + max_new_tokens)``，按 page_size
        切页。前 ``prefix_full_pages`` 页已驻留(HIT)可复用；从该页起全是写页
        （未命中/残页/decode），必须按位置顺序拿到写 slot。因此 ``slots`` 从构造起
        就是严格位置序，**无需事后 capping / prepend / 重排**。

        **MM 查询只传必须命中的页**（prefix 整页 + prefix 残页），extend 整页**不进
        匹配**：extend 页的 KV 是本请求新算的，即便 MM 因上一轮 session 残留命中，那些
        KV 也在**不同 prefix 上下文**下算的、语义不可复用（BUG-46 根因），命中了也一律
        当写页重算覆写。故匹配 extend 纯属无用功。extend 的写 slot 由 ``alloc_num``
        直接申请空 slot（extend 不进查询 → 写页数确定，可直接算），其 page_id 仍在
        ``all_full_paged_hash_ids`` 里（本地算好）供引擎 publish KV。

        返回 ``(slots, all_full_paged_hash_ids, prefix_hit_pages, last_hash_ids,
        last_page_id, write_slots)``（write_slots = slots[prefix_hit_pages:]，
        decode 循环从 [0] 起消耗）。
        """
        ps = self.server_args.page_size
        sampling_max_new = 1 if (is_prefill_role or max_new_tokens <= 0) else max_new_tokens
        total_pages = math.ceil((prefill_len + sampling_max_new) / ps)  # 需要 slot 的总页数
        prefix_full_pages = prefix_len // ps
        prefill_full_pages = prefill_len // ps

        # 全整页的 page_id（前 prefix_full_pages 是可复用前缀，其余是写页）。
        prefix_paged = gen_page_ids(hash_ids[: prefix_full_pages * ps], ps)
        extend_paged = gen_page_ids(
            hash_ids[prefix_full_pages * ps: prefill_full_pages * ps], ps,
            pre_page_id=prefix_paged[-1] if prefix_paged else None,
        )
        all_full_paged_hash_ids = prefix_paged + extend_paged

        # ── prefix 残页（prefix 尾部不满整页）：需一个已含前缀 KV 的 COW slot ──
        prefix_remainder = hash_ids[prefix_full_pages * ps: prefix_len]
        prefix_tail_hashes = prefix_remainder
        if prefix_remainder and int(prefix_tail_source_end or 0) > prefix_len:
            source_end = min(int(prefix_tail_source_end), len(hash_ids))
            page_start = prefix_full_pages * ps
            prefix_tail_hashes = hash_ids[page_start:source_end]
            if len(prefix_tail_hashes) <= len(prefix_remainder):
                raise ValueError(
                    "prefix_tail_source_end must identify a containing "
                    "published page: "
                    f"prefix_len={prefix_len} source_end={source_end}"
                )
        prefix_unpad_page_id = (
            gen_page_id(
                prefix_paged[-1] if prefix_paged else None,
                prefix_tail_hashes,
            )
            if prefix_tail_hashes else None
        )

        # ── COW（copy-on-write 只发生在**查询列表最后一页**，故 last_page_need_copy bool
        #    即可，无需按位置表达）：────────────────────────────────────────────
        # decode 衔接补丁（force_copy_last_page）：decode 帧要把 prefill 起点
        # （位置 prefill_len-1）真实 forward 重算，且**原始只读前缀 KV 绝不能被覆写**。
        # 该 seam token 位于页 (prefill_len-1)//ps：
        #   - prefix **非页对齐**（有残页）：seam token 落在 prefix 残页里，而残页本就是
        #     straddle 写页、已 COW（承载前缀 KV 的可写副本），seam 天然写进它——force
        #     **无需额外降级整页**（原 ③ 无条件降级 prefix_full_pages-1 是 bug：非对齐时
        #     那是一个正确复用的整页，降级它既覆写错页、又白算一页，hunyuan e2e 暴露）。
        #   - prefix **页对齐**（无残页）：seam token 落在最后一个 prefix 整页，需把它降级
        #     成写页并 COW 一份可写副本（aligned_force）。
        # 故 last_page_need_copy = 有残页(②) 或 页对齐+force(③)——两者互斥，COW 目标恒是
        # 查询最后一页。
        aligned_force = (force_copy_last_page and prefix_full_pages > 0
                         and prefix_unpad_page_id is None)
        # 数据层 intent 只表达物理访问语义：必须完整命中的只读前缀、
        # 可选的末页 COW，以及固定数量的私有写页。token/hash/seam 决策到此
        # 已在 LLM 侧完成；intent 不知道模型策略。extend 内容页仍然不进
        # 查询，而是全部作为 private_pages 重算。
        allocation_intent: PageAllocationIntent = plan_contiguous_pages(
            prefix_paged,
            total_pages,
            partial_prefix_page_id=prefix_unpad_page_id,
            rewrite_last_prefix_page=aligned_force,
        )
        # Do not issue a separate readiness RPC here.  The blocking allocation
        # below is the atomic join point for provider selection, preload and
        # immutable-slot binding.  Splitting readiness from allocation creates
        # a TOCTOU window in fan-in topologies (notably 2P1D): the independent
        # wait can observe one page while its selected provider is changing and
        # reject a request that the allocator could bind safely.
        assignment = self.memory_manager.allocate_page_intent(
            "kv_cache", allocation_intent,
            req_id=rid, session_id=session_id, blocking=True,
            timeout=(
                getattr(self, "kv_allocation_timeout", 10.0)
                if not is_prefill_role and prefix_len > 0 else None
            ),
        )

        # bind() has now proved all queried immutable pages matched and the
        # private-page count is exact.  Its sections already are in engine
        # position order; no backend-specific slot capping/reordering remains.
        reuse_slots = list(assignment.read_slots)
        write_slots = list(assignment.writable_slots)
        slots = list(assignment.position_slots)
        force_cow_slot = assignment.cow_slot if aligned_force else None
        _force_demote_pos = prefix_full_pages - 1
        write_pages_needed = len(write_slots)

        # ── last_hash_ids = 最后一个已 HIT 整页之后到 prefill_len 的残余 hash ──
        # （前缀可复用整页无需重写；从 reuse_slots 之后开始逐页 publish。）
        last_hash_ids = list(hash_ids[len(reuse_slots) * ps: prefill_len])
        last_page_id = (
            all_full_paged_hash_ids[len(reuse_slots) - 1] if reuse_slots else None
        )

        if force_cow_slot is not None:
            logger.debug(
                f"[DECODE-SEAM-FIX][alloc] session={session_id} rid={rid} "
                f"aligned force COW last prefix page pos={_force_demote_pos} "
                f"page_id={all_full_paged_hash_ids[_force_demote_pos]} "
                f"cow_slot={force_cow_slot} match_full_pages={_force_demote_pos} "
                f"last_hash_len={len(last_hash_ids)}"
            )
        elif aligned_force:
            # ``PageAllocationIntent.bind`` makes this unreachable; keep the
            # guard explicit because overwriting the original prefix slot
            # would violate the immutable-content contract.
            raise RuntimeError(
                f"aligned decode seam COW missing after validated allocation: "
                f"session={session_id} rid={rid}"
            )

        # ── 不变量：slots 必须覆盖引擎将寻址的全部页位置 ──
        # 引擎 alloc_extend 按 slots[pos // ps] 寻址 pos ∈ [0, prefill_len)（prefill）
        # 或到 prefill_len + sampling_max_new（含采样 token）。intent.bind()
        # 已验证数量，这里再对最终位置视图做一道就地防御，防止后续重构
        # 无意间丢页或加页。
        if len(slots) != total_pages:
            message = (
                f"[SLOT-UNDERALLOC] session={session_id} rid={rid} "
                f"is_prefill_role={is_prefill_role} "
                f"prefill_len={prefill_len} prefix_len={prefix_len} "
                f"max_new_tokens={max_new_tokens} sampling_max_new={sampling_max_new} "
                f"total_pages={total_pages} len(slots)={len(slots)} "
                f"prefix_full_pages={prefix_full_pages} reuse_slots={len(reuse_slots)} "
                f"write_slots={len(write_slots)} write_pages_needed={write_pages_needed} "
                f"query_pages={len(allocation_intent.query_page_ids)} "
                f"private_pages={allocation_intent.private_pages} "
                f"new_slots={len(assignment.private_slots)} "
                f"prefix_remainder_len={len(prefix_remainder)}"
            )
            logger.error(message)
            try:
                self.memory_manager.release_tmp_cache(
                    req_id=rid, session_id=session_id,
                )
            except Exception as cleanup_error:
                logger.error(
                    f"{message}; release_tmp_cache failed: {cleanup_error}"
                )
            raise KVSlotUnderallocationError(message)
        return (slots, all_full_paged_hash_ids, len(reuse_slots),
                last_hash_ids, last_page_id, write_slots)

    def _request_engine_abort(self, rid: str) -> None:
        """Send SGLang's fire-and-forget abort request."""
        self.engine.tokenizer_manager.abort_request(rid)

    @staticmethod
    async def _pump_engine_stream(
        async_gen, output_queue: asyncio.Queue, request_started: asyncio.Event,
        consumer_advance: asyncio.Event, drain_mode: asyncio.Event,
    ) -> None:
        """Own the SGLang iterator until its terminal response is consumed.

        The caller-facing generator must be cancellable without closing the
        TokenizerManager iterator early.  Successful exhaustion of that
        iterator is SGLang's per-request terminal acknowledgement: its request
        state becomes ``finished`` only after the scheduler has completed the
        request/abort path.

        ``request_started`` means TokenizerManager had an event-loop turn to
        register its ReqState.  It deliberately does *not* mean scheduler
        dispatch; the drain path observes the ReqState dispatch timestamp
        before relying on an abort.
        """
        iterator = async_gen.__aiter__()

        async def _deliver(output: Any) -> None:
            # Clear before checking drain_mode.  The opposite order has a lost
            # wakeup race if the finalizer sets consumer_advance between the
            # check and clear.
            consumer_advance.clear()
            if drain_mode.is_set():
                return
            output_queue.put_nowait(("output", output))
            if not drain_mode.is_set():
                await consumer_advance.wait()

        try:
            first_pull = asyncio.create_task(iterator.__anext__())
            await asyncio.sleep(0)
            request_started.set()
            try:
                output = await first_pull
            except StopAsyncIteration:
                return
            await _deliver(output)

            while True:
                try:
                    output = await iterator.__anext__()
                except StopAsyncIteration:
                    return
                await _deliver(output)
        except BaseException as exc:
            # Surface the original error to the consumer, but keep the task
            # failed.  A successful task completion is reserved exclusively for
            # StopAsyncIteration and therefore remains a meaningful terminal
            # observation.
            output_queue.put_nowait(("error", exc))
            raise
        finally:
            request_started.set()
            output_queue.put_nowait(("done", None))

    def _get_tokenizer_request_state(self, rid: str) -> Any:
        manager = self.engine.tokenizer_manager
        states = getattr(manager, "rid_to_state", None)
        return states.get(rid) if isinstance(states, Mapping) else None

    @staticmethod
    def _request_dispatch_started(state: Any) -> bool:
        time_stats = getattr(state, "time_stats", None)
        return bool(
            getattr(time_stats, "api_server_dispatch_time", 0.0) > 0.0
        )

    @staticmethod
    def _request_was_dispatched(state: Any) -> bool:
        time_stats = getattr(state, "time_stats", None)
        return bool(
            getattr(time_stats, "api_server_dispatch_finish_time", 0.0) > 0.0
        )

    async def _drain_engine_request_cancellation_resilient(
        self, rid: str, pump_task: asyncio.Task,
        request_started: asyncio.Event, *, send_abort: bool,
        request_state: Any = None,
    ) -> Optional[asyncio.CancelledError]:
        """Join the stream pump even if the owning activation is cancelled.

        The returned cancellation is re-raised only after MM publication and
        local session-state cleanup.  A cancellation that originally entered
        ``generate``'s ``finally`` is already propagating naturally and does not
        pass through this helper as a second exception.
        """
        async def _drain() -> None:
            abort_error: Optional[BaseException] = None
            cancelled_predispatch = False
            await request_started.wait()

            # ReqState registration precedes pause/model-lock/tokenization and
            # actual scheduler dispatch.  An abort sent in that gap is silently
            # lost by the scheduler.  Because both the pump and TokenizerManager
            # generator run on this event loop, cancelling the pump while
            # dispatch_time is still zero cannot race across _send_one_request
            # (that send has no await).  Stop the local owner instead of waiting
            # forever behind a paused model/tokenizer.
            if (
                send_abort
                and request_state is not None
                and not getattr(request_state, "finished", False)
                and not self._request_dispatch_started(request_state)
            ):
                cancelled_predispatch = pump_task.cancel()

            # Once dispatch starts, keep the pump alive and retry the idempotent
            # abort until a terminal response arrives.
            if send_abort:
                while not pump_task.done():
                    state_finished = bool(
                        request_state is not None
                        and getattr(request_state, "finished", False)
                    )
                    can_abort = (
                        request_state is None
                        or self._request_was_dispatched(request_state)
                    )
                    if not state_finished and can_abort:
                        try:
                            self._request_engine_abort(rid)
                        except BaseException as exc:
                            abort_error = abort_error or exc
                    await asyncio.wait({pump_task}, timeout=0.05)

            try:
                await pump_task
            except BaseException as stream_error:
                # Only natural StopAsyncIteration is the per-request terminal
                # ACK.  A transport/handler exception cannot be repaired by a
                # global control-plane probe: it says nothing about whether
                # this rid still owns scheduler work.  Prove pre-dispatch local
                # ownership below; otherwise fail closed and retain resources.
                state = request_state
                states = getattr(
                    self.engine.tokenizer_manager, "rid_to_state", None,
                )
                if state is None and isinstance(states, Mapping):
                    state = states.get(rid)
                    if state is None:
                        raise _SglangTerminalUnconfirmed(
                            f"stream failed without a captured terminal ACK "
                            f"for rid={rid}: {stream_error}"
                        ) from stream_error
                if state is None:
                    raise _SglangTerminalUnconfirmed(
                        f"stream failed before a terminal ACK for rid={rid}: "
                        f"{stream_error}"
                    ) from stream_error

                if (
                    not getattr(state, "finished", False)
                    and not self._request_dispatch_started(state)
                ):
                    # Tokenization/validation failed before _send_one_request.
                    # The scheduler never received this request and therefore
                    # cannot own any of its slots/output buffers.  Remove only
                    # the captured ReqState so the failed rid does not leak.
                    if (
                        isinstance(states, Mapping)
                        and states.get(rid) is state
                        and hasattr(states, "pop")
                    ):
                        states.pop(rid, None)
                    if (
                        cancelled_predispatch
                        and isinstance(stream_error, asyncio.CancelledError)
                    ):
                        return
                    raise stream_error

                if (
                    not getattr(state, "finished", False)
                    and not self._request_was_dispatched(state)
                ):
                    # dispatch_time was recorded but dispatch_finish was not:
                    # send_pyobj may have delivered the request before raising.
                    # There is no safe local proof of scheduler ownership.
                    raise _SglangTerminalUnconfirmed(
                        f"stream failed in the scheduler dispatch window for "
                        f"rid={rid}: {stream_error}"
                    ) from stream_error

                if self._request_was_dispatched(state):
                    try:
                        self._request_engine_abort(rid)
                    except BaseException as exc:
                        abort_error = abort_error or exc
                raise _SglangTerminalUnconfirmed(
                    f"dispatched stream failed before natural iterator "
                    f"exhaustion for rid={rid}: {stream_error}"
                ) from stream_error

            # SGLang owns this per-request iterator and exhausts it after its
            # terminal callback, so successful pump completion is the ownership
            # hand-off for normal and abort/trigger requests alike.
            self._forget_finished_tokenizer_request_state(rid, request_state)
            if abort_error is not None:
                raise abort_error

        task = asyncio.create_task(_drain(), name=f"sglang-stream-drain:{rid}")
        deferred_cancel = await self._join_task_cancellation_resilient(task)
        # No timeout is intentional.  A timeout followed by local release would
        # recreate the use-after-release window this drain is preventing.
        task.result()
        return deferred_cancel

    def _forget_finished_tokenizer_request_state(
        self, rid: str, request_state: Any,
    ) -> None:
        """Drop only the terminal ReqState captured for this request.

        SGLang removes ordinary terminal states itself, but its queued-abort
        path leaves the finished state in ``rid_to_state``.  Do this only after
        natural iterator exhaustion, and use identity comparison so stale
        cleanup cannot delete a newer request that reused the same rid.
        """
        if request_state is None or not getattr(request_state, "finished", False):
            return
        states = getattr(self.engine.tokenizer_manager, "rid_to_state", None)
        if (
            isinstance(states, Mapping)
            and states.get(rid) is request_state
            and hasattr(states, "pop")
        ):
            states.pop(rid, None)

    def _generate_lease_registry(
        self,
    ) -> Tuple[threading.RLock, Dict[str, _GenerateLease]]:
        """Return the non-evictable lease registry, lazily for unit fixtures."""
        lock = getattr(self, "_generate_leases_lock", None)
        leases = getattr(self, "_generate_leases", None)
        if lock is not None and leases is not None:
            return lock, leases
        with self.session_job_lock_meta_lock:
            if not hasattr(self, "_generate_leases_lock"):
                self._generate_leases_lock = threading.RLock()
                self._generate_leases = {}
            return self._generate_leases_lock, self._generate_leases

    def _get_kv_page_admission(self) -> _WeightedPageAdmission:
        admission = getattr(self, "_kv_page_admission", None)
        if admission is not None:
            return admission
        # Lightweight unit backends do not run __init_storage.  Derive a
        # conservative physical-page equivalent from their token capacity.
        page_size = max(1, int(self.server_args.page_size))
        physical_pages = int(getattr(self, "page_count", 0) or 0)
        if physical_pages <= 0:
            physical_pages = max(
                1, int(getattr(self, "kv_capacity_tokens", page_size))
                // page_size,
            )
        lock, _ = self._generate_lease_registry()
        with lock:
            admission = getattr(self, "_kv_page_admission", None)
            if admission is None:
                admission = self._kv_page_admission = _WeightedPageAdmission(
                    physical_pages
                )
            return admission

    @staticmethod
    def _page_admission_demand(
        plan: _HashPlan, page_size: int,
    ) -> _KVPageAdmissionDemand:
        """Split a plan into shared canonical pages and private/COW pages.

        Global provider metadata is sufficient to identify an immutable page,
        but deliberately does *not* assert local L1 residency.  The first
        active reference to every canonical content key is charged one page;
        if it is a local miss that permit funds REMOTE_COPY_TO's destination.
        Concurrent references to the same key share the resulting L1 slot.

        The returned private count mirrors ``_alloc_kv_slots``:

        * pages after the reusable prefix are positional writable slots;
        * a non-aligned prefix tail keeps its canonical source and writes a
          private COW slot;
        * aligned ``force_copy_last_page`` similarly keeps the final canonical
          source and demotes its logical position to a private COW slot.

        If a legacy/custom plan lacks enough canonical identities, those
        physical source pages are converted to private permits.  That fallback
        preserves safety without accidentally sharing by position/session.
        """

        if not plan.enable_kv_publish:
            return _KVPageAdmissionDemand((), 0)
        page_size = max(1, int(page_size))
        sampling_max_new = (
            1
            if plan.is_prefill_role or int(plan.max_new_tokens or 0) <= 0
            else int(plan.max_new_tokens)
        )
        total_pages = math.ceil(
            (int(plan.prefill_len) + sampling_max_new) / page_size
        )
        prefix_len = max(0, min(
            int(plan.prefix_len), int(plan.prefill_len), len(plan.hash_ids),
        ))
        prefix_full_pages = prefix_len // page_size
        has_prefix_tail = bool(prefix_len % page_size)

        # Every queried prefix page remains an immutable canonical source.  A
        # tail source is not one of the engine's output slots after COW, but it
        # still occupies L1 and therefore must stay in the shared-key charge.
        canonical_source_pages = prefix_full_pages + int(has_prefix_tail)
        known_source_pages = min(
            canonical_source_pages,
            max(0, int(plan.matched_content_pages)),
            len(plan.content_page_ids),
        )
        shared_keys = tuple(dict.fromkeys(
            int(page_id)
            for page_id in plan.content_page_ids[:known_source_pages]
        ))
        unknown_source_pages = max(
            0, canonical_source_pages - known_source_pages,
        )

        reusable_output_pages = prefix_full_pages
        aligned_force_cow = bool(
            plan.force_copy_last_page
            and prefix_full_pages > 0
            and not has_prefix_tail
        )
        if aligned_force_cow:
            reusable_output_pages -= 1
        private_pages = max(0, total_pages - reusable_output_pages)
        private_pages += unknown_source_pages
        return _KVPageAdmissionDemand(shared_keys, private_pages)

    def _kv_physical_page_capacity(self) -> int:
        """Return the backing-pool page count, independent of admission budget.

        Production initialization always installs ``page_count``.  Lightweight
        unit fixtures created without ``__init_storage`` retain the historical
        token-capacity fallback, but an explicitly configured invalid page
        count is never silently replaced.
        """

        raw_page_count = getattr(self, "page_count", None)
        if raw_page_count is not None:
            if (
                isinstance(raw_page_count, bool)
                or not isinstance(raw_page_count, int)
                or raw_page_count <= 0
            ):
                raise RuntimeError(
                    "KV backing pool page_count must be a positive integer, "
                    f"got {raw_page_count!r}"
                )
            return int(raw_page_count)

        page_size = max(1, int(self.server_args.page_size))
        token_capacity = int(
            getattr(self, "kv_capacity_tokens", page_size) or page_size
        )
        return max(1, token_capacity // page_size)

    @staticmethod
    def _combine_page_admission_demands(
        primary: _KVPageAdmissionDemand,
        additional: Optional[_KVPageAdmissionDemand] = None,
    ) -> _KVPageAdmissionDemand:
        if not isinstance(primary, _KVPageAdmissionDemand):
            raise TypeError("primary capacity demand must be PageAdmissionDemand")
        if additional is None:
            return primary
        if not isinstance(additional, _KVPageAdmissionDemand):
            raise TypeError(
                "additional capacity demand must be PageAdmissionDemand"
            )
        return _KVPageAdmissionDemand(
            tuple((*primary.shared_keys, *additional.shared_keys)),
            primary.private_pages + additional.private_pages,
        )

    async def _additional_kv_page_admission_demand(
        self,
        *,
        meta: "RequestMeta",
        input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
        input_extra_infos: Dict[str, Any],
        plan: _HashPlan,
        lease: _GenerateLease,
    ) -> _KVPageAdmissionDemand:
        """Model-family hook for allocations sharing this generate lease."""

        del meta, input_params, sampling_params, input_extra_infos, plan, lease
        return _KVPageAdmissionDemand((), 0)

    async def _after_kv_capacity_reserved(
        self,
        *,
        meta: "RequestMeta",
        input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
        input_extra_infos: Dict[str, Any],
        plan: _HashPlan,
        lease: _GenerateLease,
    ) -> None:
        """Model-family hook run after aggregate reserve, before MM allocation."""

        del meta, input_params, sampling_params, input_extra_infos, plan, lease

    async def _reserve_kv_capacity(
        self, lease: _GenerateLease, plan: _HashPlan,
        additional_demand: Optional[_KVPageAdmissionDemand] = None,
    ) -> None:
        demand = self._combine_page_admission_demands(
            self._page_admission_demand(
                plan, int(self.server_args.page_size),
            ),
            additional_demand,
        )
        physical_pages = self._kv_physical_page_capacity()
        if demand.total_pages > physical_pages:
            # KeyedPageAdmission deliberately permits an oversized request to
            # run exclusively relative to its *active* budget.  That liveness
            # rule cannot make a footprint larger than the real MM pool fit;
            # reject before creating a lease or entering any MM allocation.
            raise KVPhysicalCapacityError(
                "KV physical page demand exceeds backing pool: "
                f"demand={demand.total_pages} pages "
                f"(shared={len(demand.shared_keys)}, "
                f"private={demand.private_pages}) > "
                f"page_count={physical_pages}"
            )
        if lease.capacity_lease is None:
            lease.capacity_lease = PageAdmissionLease(
                self._get_kv_page_admission()
            )

        wait_started = time.perf_counter()
        await lease.capacity_lease.reserve_to(demand)
        self._timeline.value(
            "kv_admission_wait_ms",
            (time.perf_counter() - wait_started) * 1000.0,
        )
        self._timeline.value(
            "kv_admission_private_pages", demand.private_pages,
        )
        self._timeline.value(
            "kv_admission_shared_pages", len(demand.shared_keys),
        )
        self._timeline.value(
            "kv_admission_physical_page_limit", physical_pages,
        )

    async def _acquire_generate_slot(
        self, session_id: str, rid: str,
    ) -> _GenerateLease:
        """Serialize generations and fence cancelled RequestKey activations."""
        request = RequestKey(session_id, rid)
        completed_same_gc: Optional[Future] = None
        while True:
            if self._activation_cancel_probe(request):
                raise asyncio.CancelledError(
                    "generate RequestKey was already cancelled"
                )
            lock, leases = self._generate_lease_registry()
            with lock:
                predecessor = leases.get(session_id)
                if predecessor is None:
                    lease = _GenerateLease(session_id=session_id, rid=rid)
                    leases[session_id] = lease
                    break
                if predecessor.rid == rid and predecessor.cancelled:
                    raise asyncio.CancelledError(
                        "generate RequestKey was cancelled while queued"
                    )
                if (
                    predecessor.rid == rid
                    and predecessor.backend_done
                    and predecessor.poisoned_error is None
                    and not predecessor.framework_release_started
                ):
                    # A streaming graph may activate the same generate node
                    # more than once under one RequestKey.  Its framework MM
                    # owner is intentionally still alive, so rolling the lease
                    # to the next activation is safe and avoids waiting for a
                    # graph-global idle release that this waiter itself blocks.
                    lease = _GenerateLease(session_id=session_id, rid=rid)
                    if predecessor.capacity_lease is not None:
                        lease.capacity_lease = predecessor.capacity_lease.move()
                    leases[session_id] = lease
                    completed_same_gc = predecessor.done
                    break
                predecessor_rid = predecessor.rid
                # A same-GraphCall activation may roll over as soon as backend
                # cleanup completes, while a different rid must additionally
                # wait for framework-owned temporary resources to be released.
                # These need separate signals: a same-rid waiter can arrive
                # before ``backend_done`` and would otherwise sleep forever on
                # the admission Future that its own activity prevents the graph
                # idle releaser from completing.
                predecessor_done = (
                    predecessor.backend_done_signal
                    if (
                        predecessor.rid == rid
                        and predecessor.poisoned_error is None
                        and not predecessor.framework_release_started
                    )
                    else predecessor.done
                )
            logger.info(
                "[generate.admission_wait] session=%s rid=%s predecessor=%s",
                session_id, rid, predecessor_rid,
            )
            await asyncio.shield(asyncio.wrap_future(predecessor_done))

        if completed_same_gc is not None and not completed_same_gc.done():
            completed_same_gc.set_result(None)

        # Close the race between the pre-admission probe and lease publication.
        # A later cancellation reaches this lease through cancel_generate.
        try:
            cancelled_after_admission = self._activation_cancel_probe(request)
        except BaseException:
            self._mark_generate_backend_done(lease)
            raise
        if cancelled_after_admission:
            with lock:
                if leases.get(session_id) is lease:
                    lease.cancelled = True
            self._mark_generate_backend_done(lease)
            raise asyncio.CancelledError(
                "generate RequestKey was cancelled during admission"
            )

        # Keep the old SessionJobData fields as observability only.  Correctness
        # never reads them, so cleaner eviction cannot split the fence.
        with self.get_session_lock(
            session_id, job_name="generate", cls=SglangSessionJobData,
        ) as state:
            state.active_generate_rid = rid
            state.active_generate_done = lease.done
            state.cancelled_generate_rid = rid if lease.cancelled else None
        return lease

    def _release_generate_slot(
        self, session_id: str, lease_or_rid: Any,
    ) -> None:
        """Open the same-session admission fence after local drain/cleanup."""
        lock, leases = self._generate_lease_registry()
        with lock:
            lease = leases.get(session_id)
            if lease is None:
                return
            if isinstance(lease_or_rid, _GenerateLease):
                if lease is not lease_or_rid:
                    return
                if lease.poisoned_error is not None:
                    logger.critical(
                        "[generate.admission_poisoned] session=%s rid=%s error=%s",
                        session_id, lease.rid, lease.poisoned_error,
                    )
                    return
            elif lease.rid != str(lease_or_rid):
                return
            try:
                if lease.capacity_lease is not None:
                    lease.capacity_lease.release()
            except BaseException as error:
                # Keep the same-session fence installed.  A partial or unknown
                # capacity release must quarantine this backend until restart.
                lease.poisoned_error = error
                logger.critical(
                    "[generate.capacity_release_failed] session=%s rid=%s",
                    session_id, lease.rid, exc_info=True,
                )
                raise
            leases.pop(session_id)

        with self.get_session_lock(
            session_id, job_name="generate", cls=SglangSessionJobData,
        ) as state:
            if state.active_generate_rid == lease.rid:
                state.active_generate_done = None
                state.active_generate_rid = None
                state.cancelled_generate_rid = None
                state.pending_flush = None
        if not lease.done.done():
            lease.done.set_result(None)
        if not lease.backend_done_signal.done():
            lease.backend_done_signal.set_result(None)

    def _poison_generate_lease(
        self, lease: _GenerateLease, error: BaseException,
    ) -> None:
        lock, leases = self._generate_lease_registry()
        capacity_lease: Optional[PageAdmissionLease] = None
        with lock:
            if leases.get(lease.session_id) is lease:
                capacity_lease = lease.capacity_lease
                lease.poisoned_error = error
        if capacity_lease is not None:
            # The poisoned lease intentionally retains its MM refs/slots.  Wake
            # every FIFO waiter instead of letting it wait for capacity that can
            # only return after an actor restart.
            capacity_lease.poison(error)

    def _generate_was_cancelled(self, lease: _GenerateLease) -> bool:
        lock, leases = self._generate_lease_registry()
        with lock:
            return leases.get(lease.session_id) is lease and lease.cancelled

    def _mark_generate_backend_done(self, lease: _GenerateLease) -> None:
        """Record backend drain; open only after framework MM release as well."""
        lock, leases = self._generate_lease_registry()
        with lock:
            if leases.get(lease.session_id) is not lease:
                return
            lease.backend_done = True
            defer_release = bool(getattr(
                self, "_defer_generate_admission_until_tmp_release", False,
            ))
            ready = not defer_release or lease.framework_resources_released
        if not lease.backend_done_signal.done():
            lease.backend_done_signal.set_result(None)
        if ready:
            self._release_generate_slot(lease.session_id, lease)

    def _mark_generate_framework_resources_released(
        self, session_id: str, rid: str,
    ) -> None:
        """Complete the second half of the backend/framework release barrier."""
        lock, leases = self._generate_lease_registry()
        with lock:
            lease = leases.get(session_id)
            if lease is None or lease.rid != rid:
                return
            lease.framework_resources_released = True
            ready = lease.backend_done
        if ready:
            self._release_generate_slot(session_id, lease)

    def _perform_request_resource_release(self, request: Any) -> None:
        """Join backend drain, release request resources, then open admission.

        The Role single-flight runner calls this hook in a worker thread.
        Waiting here is a final ownership backstop: even if a future forwarding
        wrapper forgets to propagate ``aclose()``, framework cleanup still
        cannot return slots/output buffers while the backend may be using them.
        """
        quarantine = False
        while True:
            lock, leases = self._generate_lease_registry()
            with lock:
                lease = leases.get(request.session_id)
                matching_lease = (
                    lease is not None and lease.rid == request.gc_id
                )
                backend_done = not matching_lease or lease.backend_done
                backend_done_signal = (
                    None if backend_done else lease.backend_done_signal
                )
                if matching_lease and backend_done:
                    # Prevent same-rid rollover while the blocking MM release is
                    # in flight.  Holding the registry lock across MM IPC would
                    # delay cancel_generate's fire-and-forget abort.
                    lease.framework_release_started = True
                    quarantine = lease.poisoned_error is not None
            if backend_done_signal is None:
                break
            backend_done_signal.result()
        if quarantine:
            # Unknown scheduler ownership is fail-closed: retain the MM
            # allocations as a quarantined leak until the actor is restarted,
            # instead of returning their slots to a pool that SGLang may still
            # be writing.  The poisoned lease also blocks same-session reuse.
            logger.critical(
                "[generate.resource_quarantine] skip release_tmp_cache for "
                "session=%s rid=%s error=%s",
                request.session_id, request.gc_id, lease.poisoned_error,
            )
            return
        super()._perform_request_resource_release(request)
        self._mark_generate_framework_resources_released(
            request.session_id, request.gc_id,
        )

    def cancel_generate(self, session_id: str, gc_id: str) -> None:
        """``generate`` 被 cancel 时的善后钩子（框架自动调用）。

        触发时机：显式 STOP 或 ``cancel_pre_call=True`` 取消前序 GC 时，框架通过
        请求级 cancel endpoint 调用本钩子。``gc_id`` 是被取消 graph call 的稳定 ID。

        RoleImpl 已先安装 request cancel fence；本钩子异步唤醒可能阻塞的 MM KV
        分配并尽快发送 abort，不宣称 scheduler 已经退出。真正的 drain 屏障、
        decode residual flush 和状态清理由活动 ``generate`` 的 ``finally`` 统一完成；因此
        framework 在 generator 退出后调用 ``release_tmp_cache`` 时，SGLang 已不再
        访问该 rid 的 slots/output tensors。

        步骤：
          ① 短锁快照唯一 in-flight rid；
          ② 通过独立 CONTROL worker 协作取消该 rid 正在等待的 MM allocation；
          ③ **锁外**立即调 engine.abort_request（长 prefill / 慢 IPC 时也能第一时间
             中止 engine，不等 session_lock）；
          ④ 立即返回，由 generate finalizer 异步等待 scheduler drain。
        """
        # ── ① 从不可过期 lease registry 短锁快照 ───────────────────────────
        lock, leases = self._generate_lease_registry()
        with lock:
            lease = leases.get(session_id)
            target_rid = lease.rid if lease is not None else None
            if target_rid is not None and target_rid != gc_id:
                # cancel endpoint 与 graph GC ID 一一绑定。旧请求的延迟控制包不能
                # abort 同 session 已经开始执行的后继请求。
                logger.info(
                    "[cancel_generate.stale] session=%s requested_gc_id=%s "
                    "active_rid=%s; abort skipped",
                    session_id, gc_id, target_rid,
                )
                return
            if lease is not None:
                lease.cancelled = True
                if (
                    lease.allocation_started
                    and lease.allocation_cancel_future is None
                ):
                    lease.allocation_cancel_future = (
                        self._submit_request_allocation_cancel(lease)
                    )

        logger.info(
            "[cancel_generate.enter] session=%s rid=%s active_rid=%s",
            session_id, gc_id, target_rid,
        )

        # ── ② control retry 已在线性化的 lease 临界区内提交。若 allocation
        # 尚未开始，其 worker 会直接观察 cancelled fence，不进入 MM。

        # ── ③ 锁外立即 abort 唯一 in-flight rid（不被 session_lock 阻塞）────────
        abort_error = None
        if target_rid is not None:
            try:
                self._request_engine_abort(target_rid)
                logger.info(
                    f"[cancel_generate] session={session_id} aborted rid={target_rid}"
                )
            except Exception as _e:
                abort_error = _e
                logger.warning(
                    f"[cancel_generate] abort_request({target_rid}) raised: {_e}"
                )
        else:
            logger.info(
                f"[cancel_generate] session={session_id} gc_id={gc_id} "
                "no active engine request; abort skipped"
            )

        logger.info(
            f"[cancel_generate.done] session={session_id} gc_id={gc_id} "
            f"active_rid={target_rid} drain_pending={target_rid is not None}"
        )
        if abort_error is not None:
            raise RuntimeError(
                f"abort_request({target_rid}) failed for session={session_id}"
            ) from abort_error
        # 不在这里 flush/clear。cancel hook 与 generate callback 并发，只有 scheduler
        # drain ACK 才能证明共享 slots/output tensors 已停止写入。

    def _prefill_deferred_output(self, prefill_len: int, *, reason: str) -> Dict[str, Any]:
        """构造 prefill-only 未执行 engine 时的统一虚拟完成帧。

        ``step``/``prefill_down`` 只确认逻辑 history 已处理到 ``prefill_len``；
        不携带 token、finish、prefill_len/kv_prefix_len 或 max_new_tokens，因而不会
        被误认为 PD 最终接力帧，也不会触发真实 decode。
        """
        return self.memory_manager.wrap_output_for_return({
            "step": int(prefill_len),
            "prefill_down": True,
            "prefill_defer_reason": reason,
        })

    @staticmethod
    def _coerce_token_ids(raw) -> List[int]:
        """把 input_params 里的 token id 字段规整成 List[int]。

        字段可能是 List[int]、torch.Tensor（get_real_tensor 已内联）、或
        JSON 字符串（图 DSL 有时 JSON 编码列表）。空/缺失返回 []。
        """
        if raw is None:
            return []
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                return []
        if isinstance(raw, torch.Tensor):
            return raw.view(-1).tolist()
        try:
            return [int(x) for x in raw]
        except Exception:
            return []

    # ══════════════════════════════════════════════════════════════════════
    # generate：history 与外部 KV 两个能力位的统一实现
    # ══════════════════════════════════════════════════════════════════════
    def _get_history_kv_page_plan(
        self, *, session_id: str, rid: str, prefill_len: int,
        only_prefill: bool, input_params: Dict[str, Any],
    ) -> Tuple[List[int], List[int], List[int], List[int]]:
        """从 history session 快照恢复真实 IDs/hash 并派生 KV 内容页。

        history 的 session→storage-page 映射只负责定位逻辑输入；返回的
        ``kv_page_ids`` 则由 hash 链内容寻址，与 session 无关。物理 history
        page_id 不向 generate 暴露，避免与 KV content page_id 混淆。
        """
        # Redis 只访问一次取得 history physical page chain；随后把物理页直接
        # 交给数据面读取，避免 get_global_params 再按 session 回查 Redis。
        # Strict lookup keeps transport/protocol failures distinct from an
        # authoritative "session missing" result.
        try:
            history_plan: HistorySessionPlan = (
                self.memory_manager.get_history_plan_strict(
                    session_id, start_len=0, end_len=prefill_len,
                )
            )
        except HistorySessionMissingError as exc:
            if only_prefill:
                raise _PrefillOnlyHistoryUnavailable(
                    prefill_len=prefill_len, actual_len=None, cause=exc
                ) from exc
            raise

        stored_metadata = dict(history_plan.extra_metadata)
        explicit_metadata = input_params.get("history_extra_metadata")
        if isinstance(explicit_metadata, str):
            explicit_metadata = json.loads(explicit_metadata)
        if explicit_metadata is not None:
            # A graph-provided metadata snapshot and prefill_len are one
            # commit token. Legacy callers without the snapshot may still
            # intentionally request a shorter history prefix.
            if history_plan.total_len != int(prefill_len):
                logger.warning(
                    "merge/generate history length mismatch: "
                    "prefill_len=%s stored_total_len=%s; continuing with "
                    "the requested history prefix",
                    prefill_len,
                    history_plan.total_len,
                )
            if not isinstance(explicit_metadata, dict):
                raise TypeError("history_extra_metadata must be a JSON object")
            if explicit_metadata != stored_metadata:
                logger.warning(
                    "merge/generate history metadata mismatch: "
                    "explicit=%s stored=%s; continuing with stored metadata",
                    explicit_metadata,
                    stored_metadata,
                )
        input_metadata = dict(stored_metadata)
        fields = (
            self.history_input_ids_key,
            self.history_input_hash_ids_key,
        )
        # The adapter owns storage-relative offsets and exact row validation.
        # The backend selects only the model-specific fields it needs.
        history_snapshot = self.memory_manager.read_history_snapshot(
            history_plan, fields,
            req_id=rid,
            tolist=True,
        )
        history_input_ids = list(
            history_snapshot.field(self.history_input_ids_key) or []
        )
        history_hash_ids = list(
            history_snapshot.field(self.history_input_hash_ids_key) or []
        )
        if len(history_input_ids) < prefill_len or len(history_hash_ids) < prefill_len:
            if only_prefill:
                raise _PrefillOnlyHistoryUnavailable(
                    prefill_len=prefill_len,
                    actual_len=min(len(history_input_ids), len(history_hash_ids)),
                )
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": (
                    "history_info inconsistency: "
                    f"input_ids={len(history_input_ids)} "
                    f"hash_ids={len(history_hash_ids)} "
                    f"< prefill_len={prefill_len}"),
            })
        history_input_ids = list(history_input_ids[:prefill_len])
        history_hash_ids = list(history_hash_ids[:prefill_len])
        # Canonical metadata used by prefix policy, scheduler and model hooks.
        input_params["history_extra_metadata"] = input_metadata
        page_size = self.server_args.page_size
        kv_page_ids = gen_page_ids(history_hash_ids, page_size)
        remainder_start = (prefill_len // page_size) * page_size
        return (
            history_input_ids,
            history_hash_ids,
            kv_page_ids,
            history_hash_ids[remainder_start:],
        )

    def _resolve_hash_plan(
        self, meta: "RequestMeta", input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
    ) -> "_HashPlan":
        """把 history/KV 的四种能力组合归约成统一的 _HashPlan。

        无 history：全量 input_ids/text 直传；是否匹配前缀由 kv_cache 决定，
               无帧类型，hash 源 = input_ids。
        有 history：读 history_info hash 链（+短读 fail-fast/长读 truncate），
            外部 KV 启用时匹配 prefix，否则完整 prefill，并识别 prefill/recompute/
            intermediate 帧。
        """
        session_id = meta.session_id
        rid = meta.gc_id
        has_history = bool(self._has_history_info)
        has_kv = bool(self._has_kv_cache)

        if not has_history:
            # 无 history：join_input 图携带 joined_*；普通文本图仍可直接携带
            # input_ids/text_ids。engine token ids 与内容寻址 hash 必须分开：
            # 多模态 placeholder ids 可能相同，而 joined_hash_ids 包含模态内容 hash。
            raw_input_ids = input_params.get("joined_input_ids")
            if raw_input_ids is None:
                raw_input_ids = input_params.get("input_ids")
            if raw_input_ids is None:
                raw_input_ids = input_params.get("text_ids")
            base_input_ids = self._coerce_token_ids(raw_input_ids)
            if not base_input_ids:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "generate without history_info: no real "
                        "joined_input_ids/input_ids/text_ids "
                        f"(keys={list(input_params.keys())})"),
                })
            # History-free PD handoff: the prefill role returns its sampled
            # token separately.  Decode passes the complete prompt plus that
            # token; concatenate them here so the engine and KV hasher both
            # consume one canonical P+1 sequence.
            append_input_ids = self._coerce_token_ids(
                input_params.get("append_input_ids")
            )
            input_ids = base_input_ids + append_input_ids
            raw_hash_ids = input_params.get("joined_hash_ids")
            if raw_hash_ids is None:
                hash_ids = list(input_ids)
            else:
                hash_ids = self._coerce_token_ids(raw_hash_ids)
                # joined_hash_ids normally describes the base joined sequence.
                # Appended sampled text tokens use their token IDs as hashes.
                if append_input_ids and len(hash_ids) == len(base_input_ids):
                    hash_ids.extend(append_input_ids)
            if len(hash_ids) != len(input_ids):
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "generate without history_info: joined hash/input length "
                        f"mismatch hash_len={len(hash_ids)} "
                        f"input_len={len(input_ids)}"
                    ),
                })
            if hash_ids != input_ids and not has_kv:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "content hash IDs differ from model input IDs, but this "
                        "generate interface does not bind a global kv_cache; "
                        "multimodal/content-addressed requests must use the "
                        "external KV cache"
                    ),
                })
            declared_prefill_len = input_params.get("prefill_len")
            if (
                declared_prefill_len is not None
                and int(declared_prefill_len) != len(input_ids)
            ):
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "generate without history_info: prefill/input length "
                        f"mismatch prefill_len={int(declared_prefill_len)} "
                        f"input_len={len(input_ids)}"
                    ),
                })
            is_prefill_role = (
                self.name == "llm_prefill"
                or meta.config_from_graph.get("as_llm_prefill", False)
            )
            max_new_tokens = int(input_params.get("max_new_tokens", 0) or 0)
            sampling_params["max_new_tokens"] = (
                1 if is_prefill_role
                else (max_new_tokens if max_new_tokens > 0 else 1)
            )
            prefill_len = len(input_ids)
            raw_kv_prefix_len = input_params.get("kv_prefix_len")
            kv_prefix_len = (
                prefill_len if raw_kv_prefix_len is None
                else int(raw_kv_prefix_len)
            )
            if not 0 <= kv_prefix_len <= prefill_len:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "generate without history_info: invalid kv_prefix_len="
                        f"{kv_prefix_len} for prefill_len={prefill_len}"
                    ),
                })
            prefix_len = 0
            kv_page_ids: List[int] = []
            matched_pages = 0
            if has_kv:
                # PD decode receives the complete logical P+1 input, while the
                # prefill role has published KV only through P.  Page identities
                # must therefore be derived through the explicit published
                # boundary.  Hashing P+1 would change the final short-page id and
                # turn a valid residual-page hit into an unnecessary recompute.
                kv_page_ids = gen_page_ids(
                    hash_ids[:kv_prefix_len], self.server_args.page_size,
                )
                match = (
                    self.memory_manager.match_global_page_prefix(
                        "kv_cache", kv_page_ids,
                    )
                    if kv_page_ids else {"matched_count": 0}
                )
                matched_pages = int(match.get("matched_count", 0))
                prefix_len = min(
                    kv_prefix_len, matched_pages * self.server_args.page_size,
                )
                # 若包含最后一个短页且全部内容页可用，该短页也可完整复用。
                if matched_pages == len(kv_page_ids):
                    prefix_len = kv_prefix_len
                # 与 history 路径保持同一 seam 语义：完整命中的 decode 要先把
                # engine 边界退回一个 token，再让模型 hook 审判最终复用边界。
                # allocation 仍保留原始整页命中，并用 force-COW 给 seam token
                # 一份可写副本；若 hook 进一步回滚/提升边界，则该普通 seam COW
                # 已不再适用，allocation 与 engine 都采用 hook 返回的边界。
                matched_prefix_len = prefix_len
                force_copy_last_page = (
                    max_new_tokens > 0 and not is_prefill_role
                    and prefix_len >= 1 and prefill_len - prefix_len == 0
                )
                hook_prefix_len = prefix_len - (
                    1 if force_copy_last_page else 0
                )
                adjusted_hook_prefix_len = self._adjust_matched_prefix_len(
                    meta=meta,
                    input_params=input_params,
                    history_hash_ids=hash_ids,
                    prefix_len=hook_prefix_len,
                    prefill_len=prefill_len,
                )
                if not 0 <= adjusted_hook_prefix_len <= matched_prefix_len:
                    raise ValueError(
                        "_adjust_matched_prefix_len must select a boundary "
                        "within the matched KV prefix: "
                        f"matched={matched_prefix_len}, "
                        f"adjusted={adjusted_hook_prefix_len}, "
                        f"prefill_len={prefill_len}"
                    )
                prefix_tail_source_end = 0
                if adjusted_hook_prefix_len != hook_prefix_len:
                    if adjusted_hook_prefix_len % self.server_args.page_size:
                        next_page_end = (
                            adjusted_hook_prefix_len // self.server_args.page_size + 1
                        ) * self.server_args.page_size
                        prefix_tail_source_end = min(
                            next_page_end, matched_prefix_len, len(hash_ids),
                        )
                    prefix_len = adjusted_hook_prefix_len
                    force_copy_last_page = False
            else:
                prefix_tail_source_end = 0
                force_copy_last_page = False
            extend_len = prefill_len - prefix_len
            # sglang 视角（engine 边界）在此统一物化：seam 退回 extend 时
            # prefix-1/extend+1，否则与 allocation 视图一致。
            engine_prefix_len = prefix_len - (1 if force_copy_last_page else 0)
            engine_extend_len = prefill_len - engine_prefix_len
            return _HashPlan(
                engine_input_ids=list(input_ids),
                hash_ids=hash_ids,
                prefix_len=prefix_len, extend_len=extend_len,
                prefill_len=prefill_len,
                max_new_tokens=max_new_tokens,
                engine_prefix_len=engine_prefix_len,
                engine_extend_len=engine_extend_len,
                is_prefill_role=is_prefill_role,
                enable_kv_publish=has_kv,
                enable_history_append=False,
                prefix_tail_source_end=prefix_tail_source_end,
                force_copy_last_page=force_copy_last_page,
                content_page_ids=tuple(kv_page_ids),
                matched_content_pages=matched_pages,
            )

        # ── history_info path ──
        # merge_input only publishes the logical history length. Resolve the
        # reusable KV prefix now, against the latest provider/session state.
        prefill_len = int(input_params.get("prefill_len", 0) or 0)
        if prefill_len < 0:
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": f"generate history: invalid prefill_len={prefill_len}",
            })
        raw_kv_prefix_len = input_params.get("kv_prefix_len")
        kv_prefix_len = (
            prefill_len if raw_kv_prefix_len is None
            else int(raw_kv_prefix_len)
        )
        if not 0 <= kv_prefix_len <= prefill_len:
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": (
                    "generate history: invalid kv_prefix_len="
                    f"{kv_prefix_len} for prefill_len={prefill_len}"
                ),
            })
        only_prefill = bool(input_params.get("only_prefill", False))
        # history 仍通过 session 映射定位；KV 只使用由 history hash 派生的内容
        # page_id 直接查询全局 provider，不读取、也不依赖 kv_cache session chain。
        history_input_ids, history_hash_ids, page_ids, _prefix_remainder_hash_ids = (
            self._get_history_kv_page_plan(
                session_id=session_id, rid=rid, prefill_len=prefill_len,
                only_prefill=only_prefill, input_params=input_params,
            )
        )
        # Preserve the complete P+1 history for the engine, but derive KV page
        # ids only through the P boundary actually published by Prefill.
        if kv_prefix_len != prefill_len:
            page_ids = gen_page_ids(
                history_hash_ids[:kv_prefix_len], self.server_args.page_size,
            )
        if has_kv:
            match = self.memory_manager.match_global_page_prefix(
                "kv_cache", page_ids,
            )
            matched_pages = int(match.get("matched_count", 0))
            prefix_len = min(
                kv_prefix_len, matched_pages * self.server_args.page_size,
            )
            # The final content page may be short.
            if matched_pages == len(page_ids):
                prefix_len = kv_prefix_len
        else:
            # history-only deliberately recomputes the full logical input. The
            # history store and external KV provider have independent lifetimes.
            match = {"matched_count": 0}
            prefix_len = 0
        is_prefill_role = (
            self.name == "llm_prefill"
            or meta.config_from_graph.get("as_llm_prefill", False)
        )
        if is_prefill_role:
            max_new_tokens = input_params.get("max_new_tokens", 0)
            sampling_params["max_new_tokens"] = 1
        else:
            max_new_tokens = 0 if only_prefill else int(input_params["max_new_tokens"])
            sampling_params["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 1

        # A zero decode budget is an intermediate/prefill frame even when
        # the whole logical input already hits KV.  It must never surface the
        # engine's placeholder sample or append it to history.
        is_intermediate_frame = (
            only_prefill or (max_new_tokens <= 0 and not is_prefill_role)
        )
        if only_prefill:
            # Explicit stream-prefill packets request no sampling at all.
            sampling_params["max_new_tokens"] = 0

        # ── decode 衔接补丁第 1 步：打标记 + 预平移 engine 边界 ─────────────
        # 场景：**纯前缀复用**（prefix_len==prefill_len，即 extend_len==0）——history_info
        # 里有 [0, prefill_len) 的全部**输入**且 KV 全命中，但 decode 的第一个 token 需要
        # 位置 prefill_len-1 重新 forward 一次拿到其**输出**（KV 虽命中，要开始 decode 必须
        # 把它当输入再算一次）。此时 extend 段为空、sglang 不 forward 任何位置 → decode
        # 起点 output 不产生 → 必须 force_copy 把 prefill_len-1 退回 extend 段重算。
        #
        # **为什么要求 extend_len==0**：当 extend_len>0 时，extend 段 [prefix_len, prefill_len)
        # 已包含 prefill_len-1，sglang 天然 forward 它 → decode 起点 output 已产生，force_copy
        # **冗余**（且会多算 1 token；页对齐场景更会 aligned_force 降级整页浪费 64 token）。
        # 故只在纯前缀复用（extend_len==0）时触发。
        #
        # 设计（三处分工）：
        #   1. 此处（_resolve_hash_plan）：decode 帧、有复用前缀（prefix_len>0）、且
        #      **extend_len==0**（纯前缀）时置 force_copy_last_page=True，并立刻把
        #      **engine 边界**平移 1（engine_prefix_len = prefix_len-1）再交给
        #      _adjust_matched_prefix_len —— hook 审判的必须是 seam 退回 extend 后的
        #      **最终**复用边界（否则块恰好结束于 prefix_len-1 时，hook 探到的是
        #      文本 token、放行的边界随后被 -1 悄悄挪到块末，从未被审判）。
        #      allocation 视图（plan.prefix_len）保持原匹配值，_alloc_kv_slots 的
        #      残页/COW 逻辑不受影响。
        #   2. _alloc_kv_slots：读到 force_copy_last_page，页对齐时把最后一整页降级
        #      为「残页」，复用既有残页 COW 路径 COW 一份可写副本（非对齐时残页本就
        #      COW，无需额外处理）——不新增 MM 调用。
        #   3. omni_flow_info（喂给 sglang 的 patch_req_info）：force_copy_last_page
        #      时才把 prefix_len-1 / extend_len+1，使 sglang 对位置 prefill_len-1
        #      真实 forward，其 input 从 history_info 读回（read_from_request_cache
        #      的 input_extend_len）。
        # 这样 slot 分配用原始长度、sglang 计算用 -1 长度，两者各取所需，互不干扰。
        force_copy_last_page = (
            has_kv and max_new_tokens > 0 and not is_prefill_role
            and prefix_len >= 1 and prefill_len - prefix_len == 0
        )
        # hook 审判的是 seam 退回 extend 后的**最终**复用边界，先平移再交给它。
        matched_prefix_len = prefix_len
        hook_prefix_len = prefix_len - (1 if force_copy_last_page else 0)
        adjusted_hook_prefix_len = self._adjust_matched_prefix_len(
            meta=meta,
            input_params=input_params,
            history_hash_ids=history_hash_ids,
            prefix_len=hook_prefix_len,
            prefill_len=prefill_len,
        )
        if not 0 <= adjusted_hook_prefix_len <= kv_prefix_len:
            raise ValueError(
                "_adjust_matched_prefix_len must select a boundary within "
                "the current prefill and published KV prefix: "
                f"matched={hook_prefix_len}, adjusted={adjusted_hook_prefix_len}, "
                f"kv_prefix_len={kv_prefix_len}, prefill_len={prefill_len}"
            )
        prefix_tail_source_end = 0
        if adjusted_hook_prefix_len != hook_prefix_len:
            if adjusted_hook_prefix_len % self.server_args.page_size:
                next_page_end = (
                    adjusted_hook_prefix_len // self.server_args.page_size + 1
                ) * self.server_args.page_size
                prefix_tail_source_end = min(
                    next_page_end, matched_prefix_len, len(history_hash_ids),
                )
            # A model hook may either roll back to an atomic block start, or
            # promote to an already-cached exact block end. In both cases the
            # returned value is the final allocation and engine boundary.
            prefix_len = adjusted_hook_prefix_len
            force_copy_last_page = False
        extend_len = prefill_len - prefix_len
        # sglang 视角（engine 边界）在此统一物化：seam 退回 extend 时
        # prefix-1/extend+1，否则与 allocation 视图一致。此后 omni_flow_info
        # 只读 plan 字段，不再另行折算。
        engine_prefix_len = prefix_len - (1 if force_copy_last_page else 0)
        engine_extend_len = prefill_len - engine_prefix_len
        if force_copy_last_page:
            logger.debug(
                f"[DECODE-SEAM-FIX] session={session_id} rid={rid} "
                f"prefix_len={prefix_len} extend_len={extend_len} prefill_len={prefill_len} "
                f"force_copy_last_page=True "
                f"(mark only; slot-match uses original len, sglang uses prefix_len-1)"
            )

        logger.debug(
            f"[generate.kv_match] session={session_id} rid={rid} prefill_len={prefill_len} "
            f"prefix_len={prefix_len} extend_len={extend_len} source=global_page_id "
            f"matched_pages={match.get('matched_count', 0)}/{len(page_ids)}"
        )

        direct_input_ids = self._coerce_token_ids(
            input_params.get("joined_input_ids")
            if input_params.get("joined_input_ids") is not None
            else input_params.get("input_ids")
        )
        if direct_input_ids and len(direct_input_ids) != prefill_len:
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": (
                    "generate history direct input length mismatch: "
                    f"len={len(direct_input_ids)} prefill_len={prefill_len}"
                ),
            })
        if direct_input_ids and direct_input_ids != history_input_ids:
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": (
                    "generate history direct/model input mismatch: "
                    "history_info is authoritative, but the optional direct "
                    "RequestCache fast path contains different token IDs"
                ),
            })
        if direct_input_ids and history_hash_ids != direct_input_ids and not has_kv:
            raise SglangBackendException("error", {
                "task_abort": True,
                "__backend_msg": (
                    "history hash IDs differ from model input IDs, but this "
                    "generate interface does not bind a global kv_cache; "
                    "multimodal/content-addressed history must use the external "
                    "KV cache"
                ),
            })

        return _HashPlan(
            # The history store is authoritative for model IDs and content
            # hashes. Optional direct tensors are only a RequestCache fast path.
            engine_input_ids=list(history_input_ids),
            hash_ids=list(history_hash_ids),
            prefix_len=prefix_len, extend_len=extend_len, prefill_len=prefill_len,
            max_new_tokens=max_new_tokens,
            engine_prefix_len=engine_prefix_len,
            engine_extend_len=engine_extend_len,
            is_prefill_role=is_prefill_role,
            is_intermediate_frame=is_intermediate_frame,
            # intermediate 帧 max_new_tokens==0，引擎仍强制采样 1 个假
            # token。suppress_fake_token=True 时 output_len 归零：不 extend_decode（假
            # token 的 hash/tensor 不进 last_hash_ids/acc_tensor）、不产 output 帧。
            # 于是 KV 与 history 都只写到 prefill_len（真实内容边界），两端天然一致，
            # 避免假 token 污染 page_id / history hash 链。整段 prefill KV 由 finally 的
            # flush_residual 统一发布。
            suppress_fake_token=(
                is_intermediate_frame or (is_prefill_role and max_new_tokens <= 0)
            ),
            enable_kv_publish=has_kv,
            enable_history_append=True,
            prefix_tail_source_end=prefix_tail_source_end,
            force_copy_last_page=force_copy_last_page,
            content_page_ids=tuple(page_ids),
            matched_content_pages=int(match.get("matched_count", 0)),
        )

    def _create_output_tensors(
        self, rid: str, session_id: str, max_new_tokens: int,
    ) -> Dict[str, torch.Tensor]:
        """在 backend 进程内为本请求创建 per-request output 缓冲区。

        取代旧的 scheduler 侧 ``patch_req_info`` 创建路径（见
        SGLANG_BACKEND_DESIGN / plan）。scheduler 是本进程的子进程、共享同一 MM
        role/instance 与共享内存池，故这里 ``create_output`` 出的块，scheduler 侧
        ``patch_req_info`` 用 ``get_real_tensor`` 即可解回同一物理内存的视图。

        shape 严格照旧 scheduler（``(max_new_tokens, dim)``，不加 ``max(1,...)``）
        以保证行数语义逐字节一致；max_new_tokens=0（prefill/intermediate 帧）时
        分配 0 行空块，与旧行为对齐。
        """
        out: Dict[str, torch.Tensor] = {}
        for (name, dtype, dim) in self.all_cache_info:
            if name not in self.output_keys:
                continue
            out[name] = self.memory_manager.create_output(
                name, req_id=rid, session_id=session_id,
                shape=(max_new_tokens, dim), dtype=dtype, device="cpu",
            )
        return out

    def _parse_engine_output(
        self, output: Dict[str, Any], output_start: int, output_len: int,
        output_tensors: Dict[str, Any],
    ) -> Tuple[List[int], List[int], Dict[str, Any], Dict[str, Any]]:
        """从一个 engine 回调里解出本 batch 的 output_ids / hash_ids / tensor。

        有 history 时从 backend 本地持有的 ``output_tensors``（本请求 generate 起点创建、
        下发给 scheduler 回写的同一块共享内存）切片取（含 history_input_ids /
        history_input_hash_ids + server 输出）。无输出 buffer 时兼容 SGLang 的两种
        ``output["output_ids"]`` 契约：增量列表直接使用，累计列表按
        ``output_start:output_start + output_len`` 切片。

        buffer 为**空切片**（0 行）时也回退到 ``output["output_ids"]``：
        max_new_tokens=0 的 fake-token 帧（intermediate / recompute）buffer 按严格
        shape 分配为 ``(0, dim)``，但引擎仍会采样 1 个（假）token 并经
        ``output["output_ids"]`` 返回——统一回退到它，保证
        ``full_output_tokens_acc`` 等下游拿到真实采样值（该帧本就不 stream/drop）。

        通用不变量：decode 循环按 ``output_len`` 迭代，故 ``output_ids`` /
        ``hash_ids`` 必须恰为 ``output_len`` 长。buffer 读回只在其切片长度 ==
        output_len 时可信；否则（严格 shape 下 buffer 行数 < 引擎实际产出，如
        BUG-1 引擎超产 max_new_tokens；或 fake-token 帧 (0,dim)）回退到引擎返回的
        ``output["output_ids"]``。后者可能是长度 == output_len 的增量列表，也可能
        是至少覆盖 ``output_start + output_len`` 的累计列表；其他长度 fail-fast。
        hash 由最终切出的增量 token ids 派生。
        返回 ``(output_ids, hash_ids, server_tensor, decode_tensor)``。
        """
        output_tensor_dict = {
            k: v[output_start: output_start + output_len]
            for k, v in output_tensors.items()
        }
        server_tensor = {k: v for k, v in output_tensor_dict.items()
                         if k in self.server_output_keys}
        # History persistence and next-forward inputs are separate schemas.
        # Select decode rows from the same frozen declaration used to register
        # storage and complete atomic appends; output-only hashes therefore
        # cannot drift from the MemoryManager group.
        history_schema = getattr(self, "_history_schema", None)
        if self._has_history_info and not isinstance(
            history_schema, PersistedHistorySchema,
        ):
            raise RuntimeError(
                "history output parsing requires an initialized persisted schema"
            )
        history_tensor_keys = (
            set(history_schema.names)
            if isinstance(history_schema, PersistedHistorySchema)
            else set()
        )
        decode_tensor = {
            k: v for k, v in output_tensor_dict.items()
            if k in history_tensor_keys
        }

        _raw_ids = output_tensor_dict.pop(self.history_input_ids_key, None)
        engine_output_ids = self._coerce_token_ids(output.get("output_ids"))
        output_end = output_start + output_len
        engine_delta_ids: Optional[List[int]] = None
        if len(engine_output_ids) == output_len:
            engine_delta_ids = engine_output_ids
        elif len(engine_output_ids) >= output_end:
            engine_delta_ids = engine_output_ids[output_start:output_end]
        if isinstance(_raw_ids, torch.Tensor) and _raw_ids.numel() == output_len:
            output_ids = _raw_ids.view(-1).tolist()
        elif (
            not isinstance(_raw_ids, torch.Tensor)
            and _raw_ids
            and len(_raw_ids) == output_len
        ):
            output_ids = list(_raw_ids)
        else:
            # buffer 缺失 / 空 / 行数不足 → 兼容 engine 的增量/累计两种返回。
            # SGLang incremental_streaming_output=False（默认）时返回累计列表；
            # True 时返回当前回调增量。不能把累计列表整体交给 bookkeeper，否则
            # 旧 token hash 会被重复 publish，最终表现为 KV slot overrun。
            if engine_delta_ids is not None:
                output_ids = engine_delta_ids
            else:
                raise RuntimeError(
                    "engine output_ids cannot cover callback delta: "
                    f"raw_len={len(engine_output_ids)} "
                    f"output_start={output_start} output_len={output_len} "
                    f"output_end={output_end}"
                )

        if engine_delta_ids is not None and output_ids != engine_delta_ids:
            tensor_layout = {
                name: {
                    "shape": tuple(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                    "ptr": hex(value.data_ptr()),
                }
                for name, value in output_tensors.items()
                if isinstance(value, torch.Tensor)
            }
            logger.error(
                "[generate.output_token_mismatch] output_start=%s output_len=%s "
                "buffer_ids=%s engine_ids=%s buffer=%s output_tensors=%s",
                output_start,
                output_len,
                output_ids,
                engine_delta_ids,
                {
                    "shape": tuple(_raw_ids.shape),
                    "dtype": str(_raw_ids.dtype),
                    "device": str(_raw_ids.device),
                    "ptr": hex(_raw_ids.data_ptr()),
                }
                if isinstance(_raw_ids, torch.Tensor)
                else type(_raw_ids).__name__,
                tensor_layout,
            )

        _raw_hash = output_tensor_dict.get(self.history_input_hash_ids_key)
        if isinstance(_raw_hash, torch.Tensor) and _raw_hash.numel() == output_len:
            hash_ids = _raw_hash.view(-1).tolist()
        elif (
            not isinstance(_raw_hash, torch.Tensor)
            and _raw_hash
            and len(_raw_hash) == output_len
        ):
            hash_ids = list(_raw_hash)
        else:
            # Pure text may not allocate a duplicate hash buffer. Complex
            # modalities always publish their complete state hash above.
            hash_ids = [int(x) & 0x7FFFFFFF for x in output_ids]
        return output_ids, hash_ids, server_tensor, decode_tensor

    def _engine_generate_extra_kwargs(
        self, *, input_params: Dict[str, Any], plan: _HashPlan
    ) -> Dict[str, Any]:
        """Model-family hook for optional ``Engine.async_generate`` arguments.

        The common backend intentionally supplies no extras.  Multistage
        models can request features such as hidden-state return without
        changing the behavior or memory cost of ordinary LLM examples.
        """

        del input_params, plan
        return {}

    def _prepare_generate_input_params(
        self, *, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Model-family hook run before hash matching and KV allocation.

        Ordinary decoder-only models use the parsed parameters unchanged.
        Specialized backends may return a copy with their scheduler-visible
        input/hash layout expanded before the common allocation path runs.
        """

        return input_params

    def _augment_generation_frame(
        self,
        frame: Dict[str, Any],
        *,
        engine_output: Dict[str, Any],
        input_params: Dict[str, Any],
        plan: _HashPlan,
        rid: str,
        session_id: str,
    ) -> Dict[str, Any]:
        """Model-family hook for data attached to a generated frame."""

        del engine_output, input_params, plan, rid, session_id
        return frame

    def _intermediate_prefill_completion_frame(
        self,
        *,
        input_params: Dict[str, Any],
        plan: _HashPlan,
        rid: str,
        session_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Optional completion ACK for a zero-token prefill forward.

        The default remains silent for compatibility. Model families whose
        scheduler forward intentionally has no language-model logits may use
        this hook to expose a data-plane fence after residual KV publication.
        """

        del input_params, plan, rid, session_id
        return None

    async def generate(self, meta: "RequestMeta", input_params: Dict[str, Any]):
        """Serialize a session through the complete SGLang/MM lifecycle.

        Admission happens before hash lookup, allocation, or output-buffer
        creation.  The fence opens only after ``_generate_admitted`` has joined
        SGLang, finalized its local KV/history bookkeeper, and the control-flow
        runtime has confirmed request-scoped temporary buffers were released.
        """
        session_id = meta.session_id
        rid = meta.gc_id
        lease: Optional[_GenerateLease] = None
        admitted_iterator = None
        deferred_close_cancel: Optional[asyncio.CancelledError] = None
        close_error: Optional[BaseException] = None
        try:
            lease = await self._acquire_generate_slot(session_id, rid)
            admitted_iterator = self._generate_admitted(
                meta, input_params, lease,
            )
            async for output in admitted_iterator:
                yield output
        except asyncio.CancelledError:
            raise
        except SglangBackendException:
            # Already in the one public backend-error envelope.
            raise
        except Exception as exc:
            if (
                lease is not None
                and self._generate_was_cancelled(lease)
                and isinstance(exc, MemoryManagerRemoteError)
                and isinstance(exc.response, Mapping)
                and exc.response.get("error_code") == "request_allocation_cancelled"
            ):
                raise asyncio.CancelledError(
                    "KV allocation cancelled by request"
                ) from exc
            logger.info(
                "[generate] normalize public failure: session=%s rid=%s type=%s",
                session_id, rid, type(exc).__name__, exc_info=True,
            )
            raise _public_generate_error(exc) from exc
        finally:
            # ``async for`` does not synchronously close a suspended child when
            # this forwarding generator itself is closed while the caller is
            # routing a yielded frame.  Join the real request finalizer before
            # opening admission; repeated cancellation is deferred as well.
            if admitted_iterator is not None:
                async def _close_admitted_iterator() -> None:
                    await admitted_iterator.aclose()

                close_task = asyncio.create_task(
                    _close_admitted_iterator(),
                    name=f"sglang-admitted-close:{rid}",
                )
                deferred_close_cancel = (
                    await self._join_task_cancellation_resilient(close_task)
                )
                try:
                    close_task.result()
                except BaseException as exc:
                    close_error = exc
                    if lease is not None:
                        self._poison_generate_lease(lease, exc)
            if lease is not None:
                control_cancel = (
                    await self._join_allocation_cancel_cancellation_resilient(
                        lease
                    )
                )
                deferred_close_cancel = (
                    deferred_close_cancel or control_cancel
                )
                self._mark_generate_backend_done(lease)
            if close_error is not None:
                if isinstance(close_error, SglangBackendException):
                    raise close_error
                if isinstance(close_error, Exception):
                    raise _public_generate_error(close_error) from close_error
                raise close_error
            if deferred_close_cancel is not None:
                raise deferred_close_cancel

    async def _generate_admitted(
        self, meta: "RequestMeta", input_params: Dict[str, Any],
        lease: _GenerateLease,
    ):
        """Generate after this rid owns the per-session admission slot."""
        input_params = self.memory_manager.get_real_tensor(input_params)
        input_params = self._prepare_generate_input_params(
            input_params=input_params,
        )
        if not isinstance(input_params, dict):
            raise TypeError("_prepare_generate_input_params must return a dict")

        session_id = meta.session_id
        rid = meta.gc_id
        dp_room = (
            meta.dp_room if int(getattr(self.server_args, "dp_size", 1) or 1) > 1
            else None
        )
        cur_time = time.time()

        sampling_params = (
            json.loads(input_params["sampling_params"])
            if "sampling_params" in input_params else {}
        )
        input_extra_infos = (
            json.loads(input_params["input_extra_infos"])
            if "input_extra_infos" in input_params else {}
        )
        if "max_new_tokens" not in input_params:
            input_params["max_new_tokens"] = sampling_params.get("max_new_tokens", 0)

        self._timeline.mark("kv_prefix_match_plan_begin")
        try:
            plan = self._resolve_hash_plan(
                meta, input_params, sampling_params,
            )
        except _PrefillOnlyHistoryUnavailable as exc:
            self._timeline.mark("kv_prefix_match_plan_end")
            logger.info(
                f"[generate.defer_prefill_history_missing] session={session_id} "
                f"rid={rid} prefill_len={exc.prefill_len} "
                f"actual_len={exc.actual_len} cause={exc.cause}; "
                "skip engine and report logical prefill completion"
            )
            yield self._prefill_deferred_output(
                exc.prefill_len, reason="history_missing"
            )
            return
        self._timeline.mark("kv_prefix_match_plan_end")

        # Only a fully cached intermediate frame can skip the engine. An
        # unmatched suffix, however small, must be materialized now: the next
        # frame may begin inside the same page, and treating a logical history
        # append as real KV changes the prefill boundary between cold and warm
        # requests.
        if plan.is_intermediate_frame and plan.extend_len == 0:
            logger.info(
                f"[generate.defer_cached_prefill] session={session_id} rid={rid} "
                "extend_len=0; skip engine and report cached completion"
            )
            yield self._prefill_deferred_output(
                plan.prefill_len, reason="already_cached"
            )
            return

        # ── 容量校验：prefill_len + max_new_tokens 是否能被 KV / history 池容纳 ──
        # kv_capacity_tokens / history_capacity_tokens 均在 __init_storage 里算好
        # （前者 = page_count × page_size × cp_size，后者 = history_info_page_count
        # × page_size）。超过容量直接 raise，避免在后续 alloc / forward 里 hang
        # 或产生难以定位的越界。
        need_tokens = plan.prefill_len + int(plan.max_new_tokens or 0)
        # logger.debug(
        #     f"[capacity-check] session={session_id} rid={rid} "
        #     f"prefill_len={plan.prefill_len} max_new_tokens={plan.max_new_tokens} "
        #     f"need_tokens={need_tokens} "
        #     f"kv_capacity_tokens={self.kv_capacity_tokens} "
        #     f"history_capacity_tokens={self.history_capacity_tokens}"
        # )
        if need_tokens > self.kv_capacity_tokens:
            raise SglangBackendException(
                "error",
                {
                    "step": plan.prefill_len,
                    "__backend_msg": (
                        f"input too long for KV cache: need {need_tokens} tokens "
                        f"(prefill_len={plan.prefill_len} + "
                        f"max_new_tokens={plan.max_new_tokens}) "
                        f"> capacity {self.kv_capacity_tokens}"
                    ),
                },
            )
        if plan.enable_history_append and need_tokens > self.history_capacity_tokens:
            raise SglangBackendException(
                "error",
                {
                    "step": plan.prefill_len,
                    "__backend_msg": (
                        f"input too long for history_info pool: need {need_tokens} "
                        f"tokens (prefill_len={plan.prefill_len} + "
                        f"max_new_tokens={plan.max_new_tokens}) "
                        f"> capacity {self.history_capacity_tokens}"
                    ),
                },
            )

        # Model-family fanout (for example LongCat CFG) must declare every MM
        # allocation that lives alongside the primary request.  Combine that
        # footprint with the primary before creating/admitting one lease, then
        # allow the adapter to materialize its staged plan.  No KV/history
        # allocation may occur in the demand hook.
        additional_capacity_demand = (
            await self._additional_kv_page_admission_demand(
                meta=meta,
                input_params=input_params,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                plan=plan,
                lease=lease,
            )
        )

        # Reserve one keyed permit for each first active canonical page plus
        # per-request private/COW permits.  Later requests referencing the same
        # immutable page add only a ref, while a global-provider/local-L1 miss
        # is still charged for its first REMOTE_COPY_TO destination.  All
        # ownership remains attached to the generate lease until framework MM
        # refs are actually released.
        await self._reserve_kv_capacity(
            lease, plan, additional_capacity_demand,
        )
        await self._after_kv_capacity_reserved(
            meta=meta,
            input_params=input_params,
            sampling_params=sampling_params,
            input_extra_infos=input_extra_infos,
            plan=plan,
            lease=lease,
        )

        bk = _KVBookkeeper(self, plan, session_id, rid)
        # timeline：kv slot 分配用插入点（begin/end），系统自动与相邻框架点串成链路
        # （link:...→kv_alloc_begin→kv_alloc_end→...）；长度是数量统计走 value。
        self._timeline.mark("kv_alloc_begin")
        await self._run_kv_allocation(lease, bk.alloc)
        self._timeline.mark("kv_alloc_end")
        self._timeline.value("prefix_len", plan.prefix_len)
        self._timeline.value("extend_len", plan.extend_len)
        self._timeline.value("max_new_tokens", plan.max_new_tokens or 0)

        _kv_mutation_error: Optional[BaseException] = None

        async def _run_kv_io(operation) -> None:
            """Run a non-transactional KV/history publication fail-closed."""
            nonlocal _kv_mutation_error
            try:
                await self._run_kv_operation(
                    _KVExecutorPools.MUTATION, operation,
                )
            except asyncio.CancelledError as exc:
                # _run_kv_operation defers cancellation until the worker exits.
                # A cause means the worker itself also failed; successful work
                # followed only by caller cancellation remains recoverable.
                mutation_error = exc.__cause__
                if mutation_error is not None:
                    _kv_mutation_error = (
                        _kv_mutation_error or mutation_error
                    )
                    self._poison_generate_lease(lease, mutation_error)
                raise
            except BaseException as exc:
                _kv_mutation_error = _kv_mutation_error or exc
                self._poison_generate_lease(lease, exc)
                raise
        input_extra_infos["omni_flow"] = bk.omni_flow_info(plan.max_new_tokens, cur_time)
        # Optional create_output-backed RequestCache inputs.  They travel with
        # the engine request as AllocationInfo and are resolved by
        # RequestCache.patch_req_info.  Per-field history fallback remains
        # available when a requested absolute slice is outside this tensor.
        direct_inputs = {}
        for source_name, cache_name in (
            ("joined_input_ids", HISTORY_INPUT_IDS_KEY),
            ("joined_hash_ids", HISTORY_INPUT_HASH_IDS_KEY),
            ("joined_emb", HISTORY_INPUT_EMBS_KEY),
        ):
            value = input_params.get(source_name)
            if value is not None:
                direct_inputs[cache_name] = value
        for cache_name in self.input_keys:
            if cache_name in direct_inputs:
                continue
            value = input_params.get(cache_name)
            if value is not None:
                direct_inputs[cache_name] = value
        if direct_inputs:
            input_extra_infos["omni_flow"]["request_cache_input_tensors"] = (
                self.memory_manager.wrap_output_for_return(direct_inputs)
            )
        request_cache_metadata = self._build_request_cache_request_metadata(
            input_params=input_params,
            direct_inputs=direct_inputs,
            prefill_len=plan.prefill_len,
        )
        if request_cache_metadata:
            input_extra_infos["omni_flow"].update(request_cache_metadata)
        history_metadata = input_params.get("history_extra_metadata") or {}
        atomic_ranges = []
        if history_metadata:
            input_extra_infos["omni_flow"]["history_extra_metadata"] = history_metadata
            atomic_ranges = self._validated_prefill_atomic_ranges(
                history_metadata, total_len=plan.prefill_len,
            )
        if atomic_ranges:
            input_extra_infos["prefill_atomic_ranges"] = atomic_ranges
        # ── output_tensors 在 backend 进程内创建一次并随请求下发（取代旧的
        #    scheduler 侧 patch_req_info 每请求创建 + 每 token 回传）。
        #    * 有 history / 显式声明 output_keys：创建实 tensor（本进程持有，供
        #      _parse_engine_output 直接切片），并 wrap 成 AllocationInfo 塞进
        #      omni_flow_info——input_extra_infos 经 async_generate 的 ZMQ pyobj
        #      下发，必须是可 pickle 的 AllocationInfo（实 tensor 的 storage 是数
        #      GB 共享池，直接 pickle 会序列化整个 storage）。scheduler 侧
        #      patch_req_info 用 get_real_tensor 解回同一物理内存视图。
        #    * output_keys 为空：跳过，output token 直接用 sglang 返回的
        #      output["output_ids"]。
        local_output_tensors: Dict[str, torch.Tensor] = {}
        if self.output_keys:
            # buffer 行数 = 引擎实际采样量（非 plan.max_new_tokens 声明量）：
            #   prefill role → sampling 1 token；intermediate/recompute → 0 行（fake）；
            #   decode role → plan.max_new_tokens。与旧行为对齐：旧 patch_req_info
            #   用的 omni_flow_info.max_new_tokens 对 prefill 也是声明量，scheduler
            #   只写 1 行；此处显式用 sampling 量，避免分配过大的脏数据缓冲。
            _sampling_max_new = (
                1 if plan.is_prefill_role
                else (0 if plan.is_intermediate_frame else plan.max_new_tokens)
            )
            _sampling_max_new = max(_sampling_max_new, 0)
            local_output_tensors = self._create_output_tensors(
                rid, session_id, _sampling_max_new)
            input_extra_infos["omni_flow"]["output_tensors"] = (
                self.memory_manager.wrap_output_for_return(local_output_tensors)
            )
        p = plan
        decode_start_step = p.prefill_len
        finish_normally = False
        _early_flushed = False
        _pending_yield_buffer: List[Dict[str, Any]] = []
        full_output_tokens_acc: List[int] = []
        _trigger_fired_field: Optional[str] = None
        # timeline：首/每 token 耗时 —— 在 token 产出循环里按相邻取差。
        _tl_on = self._timeline.enabled()
        _tl_gen_start = self._timeline.now() if _tl_on else 0.0
        _tl_first_token_done = False
        _tl_last_token_ts = _tl_gen_start
        _tl_callback_count = 0
        _tl_engine_ttft_ms = 0.0
        _tl_tpot_total_ms = 0.0
        _tl_tpot_samples = 0
        _tl_output_tokens = 0
        _stream_pump_task: Optional[asyncio.Task] = None
        _stream_request_started: Optional[asyncio.Event] = None
        _stream_request_state: Any = None
        _stream_consumer_advance: Optional[asyncio.Event] = None
        _stream_drain_mode: Optional[asyncio.Event] = None
        # Compatibility-only bookkeeper mirror used by existing diagnostics.
        # Admission/cancellation are owned by the non-evictable lease instead.
        generate_session_lock = self.get_session_lock(
            session_id, job_name="generate", cls=SglangSessionJobData
        )
        try:
            self._timeline.mark("sglang_async_generate_call_begin")
            engine_generate_kwargs = self._engine_generate_extra_kwargs(
                input_params=input_params,
                plan=p,
            )
            async_gen = await self.engine.async_generate(
                # Model input IDs are never replaced by content hashes. Native
                # RadixCache is valid only when both sequences are identical;
                # differing multimodal hashes are matched by the global KV pool.
                input_ids=p.engine_input_ids,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                stream=self.stream, rid=rid, data_parallel_rank=dp_room,
                **engine_generate_kwargs,
            )
            self._timeline.mark("sglang_async_generate_call_end")
            _stream_queue: asyncio.Queue = asyncio.Queue()
            _stream_request_started = asyncio.Event()
            _stream_consumer_advance = asyncio.Event()
            _stream_drain_mode = asyncio.Event()
            _stream_pump_task = asyncio.create_task(
                self._pump_engine_stream(
                    async_gen, _stream_queue, _stream_request_started,
                    _stream_consumer_advance, _stream_drain_mode,
                ),
                name=f"sglang-stream-pump:{rid}",
            )
            # Capture ReqState after registration.  Its dispatch timestamp is
            # the backend-only acknowledgement used to close the pre-dispatch
            # lost-abort window in the finalizer.
            await _stream_request_started.wait()
            _stream_request_state = self._get_tokenizer_request_state(rid)
            _cancelled_after_start = self._generate_was_cancelled(lease)
            if (
                _cancelled_after_start
                and not _stream_pump_task.done()
                and (
                    _stream_request_state is None
                    or self._request_was_dispatched(_stream_request_state)
                )
            ):
                self._request_engine_abort(rid)

            pre_text = ""
            while True:
                _stream_kind, _stream_payload = await _stream_queue.get()
                if _stream_kind == "done":
                    break
                if _stream_kind == "error":
                    raise _stream_payload
                output = _stream_payload
                _tl_callback_count += 1
                if _tl_callback_count == 1:
                    self._timeline.mark("sglang_first_stream_callback")
                output_list: List[Dict[str, Any]] = []
                _needs_kv_page_drain = False
                _needs_early_residual_flush = False
                if self._generate_was_cancelled(lease):
                    logger.info(
                        "[generate.cancelled_callback_drop] session=%s rid=%s",
                        session_id, rid,
                    )
                    return
                with generate_session_lock as sc:
                    finish_type = ""
                    finish_msg = ""
                    if output["meta_info"]["finish_reason"] is not None:
                        finish_type = output["meta_info"]["finish_reason"]["type"]
                        finish_msg = output["meta_info"]["finish_reason"].get("message", "")
                    if finish_type == "abort" and finish_msg.startswith("[REQUEST_CACHE_ERROR]"):
                        raise SglangBackendException("error", {
                            "step": decode_start_step, "task_abort": True,
                            "__backend_msg": "task round changed or abort"})

                    # With ``skip_tokenizer_init=True``, native SGLang emits a
                    # BatchTokenIDOutput containing output_ids/meta_info only.
                    # Keep the text cursor unchanged for that valid token-only
                    # response so model-specific server tensors (for example
                    # TTS audio_codes) can still flow through the common path.
                    current_text = output.get("text")
                    if not isinstance(current_text, str):
                        current_text = pre_text

                    completion_tokens = output["meta_info"]["completion_tokens"]
                    output_start = decode_start_step - p.prefill_len
                    output_len = completion_tokens - output_start
                    output_ids, hash_ids, server_tensor, decode_tensor = (
                        self._parse_engine_output(
                            output, output_start, output_len, local_output_tensors)
                    )

                    if p.suppress_fake_token:
                        output_len = 0  # intermediate 帧：剔除假 token
                    else:
                        bk.extend_decode(hash_ids, decode_tensor)

                    _finish_merged = False
                    # ── 批合并（无逐 token 循环）：一次 forward 的 output_len 个 token
                    # 直接批量化处理，合成**一帧**。output_tokens/step 整批切片/生成，
                    # server_tensor 各字段整批切片（本就是 [output_len, ...] 形态），
                    # 整批一致字段（max_new_tokens / PD handoff 边界）按批末算。
                    # per-token 副作用批量化：full_output_tokens_acc.extend、trigger 一次
                    # 扫描、drain_full_pages 一次（其内部 while 已处理所有凑满页）。
                    _merged: Optional[Dict[str, Any]] = None
                    if output_len > 0:
                        _batch_ids = [int(x) for x in output_ids[:output_len]]
                        _tl_output_tokens += output_len
                        _end_step = decode_start_step + output_len   # 批末 step
                        _steps = list(range(decode_start_step + 1, _end_step + 1))
                        decode_start_step = _end_step
                        full_output_tokens_acc.extend(_batch_ids)

                        # timeline：ttft（首 token）一次；tpot 用批级近似（本批 now 相对
                        # 上一批末的间隔均摊到 output_len 个 token）。逐 token 时间戳在
                        # 批量化后不再逐个采集。
                        if _tl_on:
                            _tnow = self._timeline.now()
                            if not _tl_first_token_done:
                                self._timeline.value("sglang_generation_ttft_ms", (_tnow - _tl_gen_start) * 1000.0)
                                _tl_engine_ttft_ms = (_tnow - _tl_gen_start) * 1000.0
                                _tl_first_token_done = True
                                # No per-token timestamps exist inside the first streamed chunk.
                                # Folding TTFT into it would systematically inflate TPOT.
                                _rest = 0
                            else:
                                _rest = output_len
                            if _rest > 0:
                                _avg = (_tnow - _tl_last_token_ts) * 1000.0 / _rest
                                self._timeline.value_repeated("sglang_decode_tpot_ms", _avg, _rest)
                                _tl_tpot_total_ms += (_tnow - _tl_last_token_ts) * 1000.0
                                _tl_tpot_samples += _rest
                            _tl_last_token_ts = _tnow

                        _merged = {
                            "output_text": current_text[len(pre_text):],  # 整批增分文本
                            "output_tokens": _batch_ids,
                            "step": _steps,
                        }
                        if p.is_prefill_role:
                            if p.max_new_tokens > 1:
                                _merged["max_new_tokens"] = p.max_new_tokens - 1
                            # 两个边界语义必须分开：prefill_len 是接力 token 已写入
                            # history 后的 decode 输入边界 P+1；kv_prefix_len 是本次
                            # prefill 真正发布完成的 KV 边界 P，供 diffusion 直接复用。
                            # 不再对外暴露内部记账字段 prefix_len / extend_len。
                            _merged["prefill_len"] = decode_start_step
                            _merged["kv_prefix_len"] = p.prefill_len
                        else:
                            _merged["max_new_tokens"] = max(
                                0, p.max_new_tokens - (decode_start_step - p.prefill_len))
                        for k, v in server_tensor.items():
                            _merged[k] = v[:output_len]

                        # trigger token 派发：一次扫描本批找第一个命中（命中即把 field
                        # 挂到合并帧，语义等价原逐 token 首次命中）。
                        _triggered = None
                        if self._trigger_token_map:
                            for _tok in _batch_ids:
                                _hit = self._on_trigger_token(
                                    _tok, _merged, input_params, full_output_tokens_acc)
                                if _hit is not None:
                                    _triggered = _hit
                                    _trigger_fired_field = _hit
                                    if not finish_type:
                                        finish_type = f"{self._trigger_finish_reason_prefix}{_hit}"
                                    break

                        _is_last = (_triggered is not None or finish_type != "")
                        if _is_last:
                            _merged["full_output_tokens"] = list(full_output_tokens_acc)
                            _merged["full_output_text"] = output.get("text", "")
                            # PD prefill 的采样固定为 1 token。把完成信号合并到这唯一
                            # 一帧中，使 decode 可以显式等待 prefill 的 KV residual flush，
                            # 同时避免额外 finish-only 帧导致 prefill 对外输出两次。
                            if p.is_prefill_role and finish_type != "":
                                _merged["finish"] = True
                        _emit_finish = (
                            not p.is_prefill_role and finish_type != ""
                            and not p.is_intermediate_frame
                            and _trigger_fired_field is None
                        )
                        if _emit_finish:
                            _merged["finish"] = True
                            _finish_merged = True

                        # A normal generation role publishes every full page
                        # ready in this callback as one batch; it never waits for
                        # future pages merely to enlarge that batch.  A dedicated
                        # PD-prefill role buffers its output until final cleanup
                        # and leaves all pages to flush_residual, so the handoff
                        # becomes visible only after one complete KV publication.
                        if bk.has_full_page() and not p.is_prefill_role:
                            _needs_kv_page_drain = True

                        _merged = self._augment_generation_frame(
                            _merged,
                            engine_output=output,
                            input_params=input_params,
                            plan=p,
                            rid=rid,
                            session_id=session_id,
                        )
                        # 构造完成 → wrap 合并帧（本 forward 一帧）
                        _merged = self.memory_manager.wrap_output_for_return(_merged)
                        if not p.is_intermediate_frame:
                            output_list.append(_merged)

                    # finish 可能与最后 token 同 callback，也可能是 output_len=0 的
                    # 独立 callback。统一在 yield 前 flush，保证下游看到 finish 时，
                    # history 已到 H、KV 已真实物化到 H-1。
                    if (finish_type != "" and not p.is_prefill_role
                            and not _early_flushed):
                        _needs_early_residual_flush = True

                    pre_text = current_text
                    # 锁内保存**活动 bk 本体**：同进程、且 bk 的一切
                    # 变更（extend_decode/drain）与本快照都在 session_lock 内串行，
                    # 无需克隆。acc_tensor 在 extend_decode 时已 clone/cat 脱离引擎
                    # 缓冲（BUG-14 已在写入点解决）。cancel_generate 不消费该快照；
                    # finalizer 等 stream pump drain 后再统一 flush/丢弃并清空。
                    if not _early_flushed:
                        sc.pending_flush = bk if bk.has_pending() else None

                if _needs_kv_page_drain:
                    await _run_kv_io(bk.drain_full_pages)
                if _needs_early_residual_flush:
                    await _run_kv_io(bk.flush_residual)
                    with generate_session_lock as sc:
                        sc.pending_flush = None
                    _early_flushed = True

                if p.is_intermediate_frame and finish_type != "" and not output_list:
                    completion = self._intermediate_prefill_completion_frame(
                        input_params=input_params,
                        plan=p,
                        rid=rid,
                        session_id=session_id,
                    )
                    if completion is not None:
                        output_list.append(
                            self.memory_manager.wrap_output_for_return(completion)
                        )

                # 锁外 stream（prefill 角色缓冲，等 finally flush 后 drain）。
                if p.is_prefill_role:
                    _pending_yield_buffer.extend(output_list)
                else:
                    for f in output_list:
                        yield f

                if _trigger_fired_field is not None:
                    try:
                        self._request_engine_abort(rid)
                    except Exception:
                        pass

                if finish_type != "":
                    finish_normally = True
                    if p.is_prefill_role:
                        # 正常路径的 finish 已合并进上面的唯一 token 帧，并缓冲到
                        # finally 完成 residual flush 后再 yield。极端情况下引擎以
                        # finish 结束但没有 token，则补一帧纯同步信号，避免 PD decode
                        # 永久等待；两条路径互斥，单次 prefill 最多输出一帧。
                        if not p.is_intermediate_frame:
                            if _pending_yield_buffer:
                                # sglang 允许最后一个 token 与 finish 分成两个
                                # callback；把终态补到已缓冲的唯一 token 帧，避免
                                # PD decode 因缺少 prefill_finish 永久等待。
                                _pending_yield_buffer[-1].update(
                                    self.memory_manager.wrap_output_for_return({
                                        "finish": True,
                                    })
                                )
                            else:
                                _pending_yield_buffer.append(
                                    self.memory_manager.wrap_output_for_return({
                                        "finish": True,
                                        "step": decode_start_step,
                                        "prefill_len": decode_start_step,
                                        "kv_prefix_len": p.prefill_len,
                                    })
                                )
                        return
                    if (not p.is_intermediate_frame
                            and _trigger_fired_field is None and not _finish_merged):
                        finish_frame = self._augment_generation_frame(
                            {"finish": True, "step": decode_start_step},
                            engine_output=output,
                            input_params=input_params,
                            plan=p,
                            rid=rid,
                            session_id=session_id,
                        )
                        yield self.memory_manager.wrap_output_for_return(finish_frame)
                if _trigger_fired_field is not None:
                    _stream_consumer_advance.set()
                    break
                _stream_consumer_advance.set()

        except SglangBackendException as e:
            if e.status == "error":
                raise
            yield self.memory_manager.wrap_output_for_return(e.data)
            return
        finally:
            self._timeline.mark("sglang_stream_finished")
            self._timeline.value("sglang_stream_callback_count", _tl_callback_count)
            if _tl_on:
                _engine_tpot_ms = (
                    _tl_tpot_total_ms / _tl_tpot_samples if _tl_tpot_samples else 0.0
                )
                logger.info(
                    "[perf.sglang] session=%s TTFT=%.1fms TPOT=%.2fms/tok "
                    "tokens=%d callbacks=%d tpot_samples=%d",
                    session_id, _tl_engine_ttft_ms, _engine_tpot_ms,
                    _tl_output_tokens, _tl_callback_count, _tl_tpot_samples,
                )

            # One shielded cleanup transaction owns every operation between
            # scheduler drain and admission release.  In particular, a second
            # cancellation cannot interrupt residual publication and leave its
            # executor thread writing after the graph activation has exited.
            _deferred_cancel: Optional[asyncio.CancelledError] = None
            _drain_error: Optional[BaseException] = None
            _cleanup_error: Optional[BaseException] = None
            _scheduler_safe = True

            async def _finalize_request_lifecycle() -> None:
                nonlocal _early_flushed, _kv_mutation_error
                nonlocal _drain_error, _scheduler_safe

                # Stop applying consumer backpressure while draining.  The
                # pump consumes and discards intermediate callbacks until the
                # terminal response; the public queue remains bounded.
                if _stream_drain_mode is not None:
                    _stream_drain_mode.set()
                if _stream_consumer_advance is not None:
                    _stream_consumer_advance.set()
                if (_stream_pump_task is not None
                        and _stream_request_started is not None):
                    try:
                        await self._drain_engine_request_cancellation_resilient(
                            rid, _stream_pump_task, _stream_request_started,
                            send_abort=(
                                not finish_normally
                                or _trigger_fired_field is not None
                            ),
                            request_state=_stream_request_state,
                        )
                        self._timeline.mark("sglang_scheduler_drained")
                    except _SglangTerminalUnconfirmed as exc:
                        # Do not touch MM state or open the lease when the
                        # scheduler ownership boundary cannot be proved.
                        _scheduler_safe = False
                        _drain_error = exc
                        _pending_yield_buffer.clear()
                        self._poison_generate_lease(lease, exc)
                        logger.critical(
                            "[generate] scheduler terminal unconfirmed; "
                            "session admission remains closed: session=%s rid=%s",
                            session_id, rid, exc_info=True,
                        )
                        return
                    except BaseException as exc:
                        # Errors reach here only after a confirmed per-request
                        # terminal or proven pre-dispatch local ownership.
                        _drain_error = exc
                        logger.exception(
                            "[generate] scheduler drained with an error: "
                            "session=%s rid=%s", session_id, rid,
                        )

                # Only after the per-request iterator terminal ACK may Omni
                # publish/discard residual request state.
                if _kv_mutation_error is not None:
                    # Publication is non-transactional: retrying after a partial
                    # page/history commit cannot restore a known cursor state.
                    _pending_yield_buffer.clear()
                _normal_flush = (
                    finish_normally
                    and (bool(bk.acc_tensor) or p.is_intermediate_frame
                         or plan.enable_kv_publish)
                )
                _cancel_flush = (
                    not finish_normally and not p.is_prefill_role
                )
                _need_flush = (
                    _kv_mutation_error is None
                    and (not _early_flushed) and bk.has_pending()
                    and (_normal_flush or _cancel_flush)
                )
                if _need_flush:
                    try:
                        await _run_kv_io(bk.flush_residual)
                        _early_flushed = True
                    except Exception as exc:
                        _kv_mutation_error = _kv_mutation_error or exc
                        self._poison_generate_lease(lease, exc)
                        _pending_yield_buffer.clear()
                        logger.exception(
                            "[generate] residual flush failed; suppressing "
                            "prefill handoff so downstream cannot observe "
                            "KV-ready"
                        )
                elif not finish_normally and p.is_prefill_role:
                    _pending_yield_buffer.clear()
                    logger.info(
                        "[generate.cancelled_prefill_discard] "
                        "session=%s rid=%s pending=%s",
                        session_id, rid, bk.has_pending(),
                    )

                try:
                    with generate_session_lock as state:
                        if state.pending_flush is bk:
                            state.pending_flush = None
                        if state.cancelled_generate_rid == rid:
                            state.cancelled_generate_rid = None
                except Exception as exc:
                    logger.warning(
                        "[generate] clear diagnostic session state failed: %s",
                        exc,
                    )

            cleanup_task = asyncio.create_task(
                _finalize_request_lifecycle(),
                name=f"sglang-request-cleanup:{rid}",
            )
            _deferred_cancel = await self._join_task_cancellation_resilient(
                cleanup_task,
            )
            try:
                cleanup_task.result()
            except BaseException as exc:
                _cleanup_error = exc
                _pending_yield_buffer.clear()
                self._poison_generate_lease(lease, exc)
                logger.exception(
                    "[generate] request cleanup transaction failed; "
                    "session admission remains closed: session=%s rid=%s",
                    session_id, rid,
                )

            if (p.is_prefill_role and _kv_mutation_error is None
                    and _cleanup_error is None and _scheduler_safe
                    and _deferred_cancel is None and _pending_yield_buffer):
                _to = list(_pending_yield_buffer)
                _pending_yield_buffer.clear()
                for f in _to:
                    yield f
            if _cleanup_error is not None:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "request cleanup transaction failed: "
                        f"{_cleanup_error}"
                    ),
                })
            if _kv_mutation_error is not None:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "KV/history publication failed; session quarantined: "
                        f"{_kv_mutation_error}"
                    ),
                })
            if _drain_error is not None:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        "sglang scheduler drain failed: "
                        f"{_drain_error}"
                    ),
                })
            if _deferred_cancel is not None:
                raise _deferred_cancel

    async def embedding_lookup(self, batch: Dict[str, Tuple[RequestMeta, Dict[str, List[AllocationInfo]]]], batch_rid: str):
        """DynamicBatching 批签名 forward —— 真合批 embedding lookup。

        框架（DynamicBatchingManager）把并发到来的多条请求攒成一批，以
        ``{rid: (meta, input_params)}`` 传入，期望返回 ``{rid: result_dict}``，
        框架按 rid 回填各请求 Future。

        ``batch_rid`` 由框架（``RoleImpl._wrap_batched_forward_with_resource_mgmt``）
        统一构建并传入，本方法用它向引擎申请聚合输出块——引擎据此在 MemoryManager
        的 ``rid_record[batch_rid]`` 下登记聚合块。**本方法不负责释放该聚合块**：框架
        在整批结束后统一调 ``reassign_tmp_cache_refs`` 把它的引用从 batch_rid 转移到
        各成员 gc_id，保证零拷贝切片输出能存活到下游 copy_output_to_input。

        引擎合批契约（``tokenizer_manager.embedding_lookup``，权威实现）：
          - 入参 ``(rid, text_list, input_ids_list, aux_info)``。若 ``text_list`` 非空，
            引擎逐条 ``tokenizer.encode`` 后 **append 到 input_ids_list 末尾**——即最终
            统一成一个 ``input_ids_list``，顺序为「**先既有 input_ids，后 text 编码结果**」。
          - 该统一列表打成**一个** ``EmbeddingLookupReqInput`` 做一次 lookup，返回
            concat 后的 ``embs (ΣL, H)`` / ``input_ids (ΣL,)`` + ``input_ids_offset
            (M+1,)``，``input_ids_offset[i]:input_ids_offset[i+1]`` 是第 i 条序列区间。

        因此合批/拆分必须严格对齐引擎的「ids 在前、text 在后」拼接顺序：
          1. 把 batch 拆成 ids 子序列与 text 子序列两组，**各自保持 rid 顺序**；
          2. 一次调用传 ``input_ids_list=[ids...]`` + ``text_list=[text...]``；
          3. 引擎输出顺序 == ``ids_rids + text_rids``；用返回的 ``input_ids_offset``
             逐段切回（text 段的 token 数由引擎 tokenize 决定，只能靠 offset）。

        实际线上 get_embedding 全走 input_ids 一路（text 路径未使用），text 组为空、
        顺序退化为纯 ids 顺序。
        """
        _ts_enter = time.monotonic()
        rids = list(batch.keys())
        logger.debug(f"[embedding_lookup.batch] size={len(batch)} rids={rids}")

        # ── 1. 逐 rid 解包，按 modality 分两组（各自保持 rid 顺序）──────────
        #     对齐引擎拼接顺序：input_ids 段在前、text 段在后。
        ids_rids: List[str] = []
        input_ids_list: List[List[int]] = []
        text_rids: List[str] = []
        text_list: List[Any] = []
        for rid in rids:
            _meta, input_params = batch[rid]
            ip = self.memory_manager.get_real_tensor(input_params)
            input_ids = ip.get("input_ids") if "input_ids" in ip else ip.get("text_ids")
            text = ip.get("text")
            if input_ids is not None:
                if isinstance(input_ids, torch.Tensor):
                    # CRITICAL: input_ids 的 storage 是多 GB 的 OmniFlow shm pool，直接
                    # pickle 到 scheduler 子进程会序列化整个 storage。转 plain int list，
                    # 消息只剩几百字节。
                    ids = input_ids.detach().cpu().tolist()
                else:
                    ids = list(input_ids)
                ids_rids.append(rid)
                input_ids_list.append(ids)
            elif text is not None:
                text_rids.append(rid)
                text_list.append(text)
            else:
                # 既无 input_ids 又无 text：空请求，下文不产出（下游按缺失处理）。
                logger.warning(f"[embedding_lookup.batch] rid={rid} has neither input_ids nor text")

        results: Dict[str, Dict[str, Any]] = {}
        # 引擎输出顺序：input_ids 段在前、text 段在后（tokenizer_manager append 语义）。
        ordered_rids = ids_rids + text_rids
        if not ordered_rids:
            logger.warning("[embedding_lookup.batch] empty batch after unpack")
            return results
        
        self._timeline.mark("embedding_engine_call_begin")
        # ── 2. 一次引擎合批调用 ───────────────────────────────────────────
        _t0 = time.monotonic()
        ret_dict = await self.engine.embedding_lookup(
            batch_rid,
            text_list=text_list if text_list else None,
            input_ids_list=input_ids_list if input_ids_list else None,
            aux_info={},
        )
        self._timeline.mark("embedding_engine_call_end")
        _t1 = time.monotonic()

        # ── 3. 按引擎返回的 input_ids_offset 逐段切回（顺序 == ordered_rids）──
        real = self.memory_manager.get_real_tensor(ret_dict)
        embs_all = real["embs"]              # (ΣL, H)
        ids_all = real.get("input_ids")      # (ΣL,) 或 None
        offset = real.get("input_ids_offset")
        if offset is not None:
            bounds = [int(x) for x in (offset.tolist() if isinstance(offset, torch.Tensor) else offset)]
        elif not text_rids:
            # 无 text 段时本地 input_ids 长度即权威边界，可兜底。
            bounds = [0]
            for ids in input_ids_list:
                bounds.append(bounds[-1] + len(ids))
        else:
            raise RuntimeError(
                "[embedding_lookup.batch] engine returned no input_ids_offset but "
                "batch contains text sequences; cannot split safely"
            )
        assert len(bounds) == len(ordered_rids) + 1, (
            f"input_ids_offset len {len(bounds)} != ordered_rids+1 {len(ordered_rids) + 1}"
        )

        for i, rid in enumerate(ordered_rids):
            lo, hi = bounds[i], bounds[i + 1]
            out: Dict[str, Any] = {"text_emb": embs_all[lo:hi]}
            if ids_all is not None:
                out["input_ids"] = ids_all[lo:hi]
            # 逐 rid 重新包成各自拥有的输出（与单请求路径同一套 wrap，保证下游
            # 零拷贝/释放语义）。
            results[rid] = self.memory_manager.wrap_output_for_return(out)


        logger.info(
            f"[embedding_lookup.batch] size={len(batch)} total_len={embs_all.shape[0]}"
            f"ids={len(ids_rids)} text={len(text_rids)} "
            f"engine={(_t1 - _t0) * 1000:.2f}ms "
            f"total={(time.monotonic() - _ts_enter) * 1000:.2f}ms"
        )
        return results
