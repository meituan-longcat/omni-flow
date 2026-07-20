# =============================================================================
# sglang_backend.py — SglangBackend 核心推理后端
# =============================================================================
# 见 SGLANG_BACKEND_DESIGN.md
# =============================================================================

import os
import sys
# ``SGLANG_EXTERNAL_MODEL_PACKAGE`` 不在此硬编码：本基座被多个 example 共用
# (deepseek 直接用、hunyuan 子类化)，模型实现已拆到各 example 的
# ``role_impl/modeling`` 包下。各 example 通过 resource.yaml 的
# ``ray_actor_options.env_vars`` 注入自己的包路径，sglang ``ModelRegistry``
# 在 import ``sglang.srt.models.registry`` 时读取该 env 完成注册。
os.environ["REQUEST_CACHE_MODULE_PATH"] = "omni_flow.compute_flow.llm.request_cache"

# transformers 5.x 在 ray actor 子进程下 _LazyModule 偶发半初始化，会让后续
# `from transformers import X` 抛 "cannot import name X"。先 import 包并访问
# 一个属性强制走完 lazy-load，与 vision_role.py 顶部保持一致。
try:
    import transformers as _t  # noqa: F401
    _ = _t.PretrainedConfig  # type: ignore[attr-defined]
except Exception as _e:
    print(f"[DIAG][sglang_backend] transformers preload failed: {_e}", flush=True)

from datetime import datetime
import torch
import asyncio
import json
import copy
import math
import threading
import time
from dataclasses import dataclass, asdict, fields, field
from typing import Callable, Dict, Tuple, Type, Any, List, Optional, Set
from sglang.srt.entrypoints.engine import Engine
from omni_flow.utils import logging
from sglang.srt.server_args import ServerArgs, prepare_server_args
from omni_flow.utils.config_utils import dict_to_cli_args

from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.control_flow.roles.role import RoleImpl, RequestMeta
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.compute_flow.llm.request_cache import parse_cache_name_dtype_dim
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_IDS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_EMBS_KEY,
)
from omni_flow.utils.utils import hash_to_int
from omni_flow.utils.zmq_server import _get_local_ip
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_id, gen_page_ids
from omni_flow.compute_flow.preprocess import PreprocessMixin

logger = logging.getLogger(__name__)


@dataclass
class _HashPlan:
    """generate 的统一输入：把 L1/L2/L3 的差异归约成一组字段。

    见 SGLANG_BACKEND_DESIGN.md。三级的唯一区别在 hash 源 / prefix 划分 / 帧类型；
    ``_resolve_hash_plan`` 负责产出本结构，之后 ``generate`` 主干与
    ``_KVBookkeeper`` 对三级一视同仁。
    """
    # 喂给 engine.async_generate 的 input_ids：
    #   L3 用 [0,0] dummy（真实 ids 由 sglang patch_req_info 从 history_info 回填）；
    #   L1/L2 用请求自身真实 ids。
    engine_input_ids: List[int]
    # 算 page_id 的 hash 源（L3=history_hash_ids，L1/L2=input_ids）。L1 为空。
    hash_ids: List[int]
    prefix_len: int
    extend_len: int
    prefill_len: int
    max_new_tokens: int
    # 帧类型（仅 L3 可能为 True；L1/L2 恒 False）
    is_prefill_role: bool = False
    is_recompute_frame: bool = False
    is_intermediate_frame: bool = False
    suppress_fake_token: bool = False
    # 能力位（由 cache_level 派生）
    enable_kv_publish: bool = False      # L2/L3：申请 slot + publish KV
    enable_history_append: bool = False  # L3：append_to_global_parameters(history_info)
    # decode 衔接补丁（need_decode 帧 + 跨请求全命中前缀复用）：把 prefix 最后 1 个
    # token 退回 extend 段重算（prefix_len-1/extend_len+1），并强制对最后一页 COW，
    # 使 decode 起点（位置 prefill_len-1 的输出）被真实 forward 出来。见 _resolve_hash_plan。
    force_copy_last_page: bool = False

class _KVBookkeeper:
    """封装 generate 的 KV slot 簿记 + 按页 publish + 残页 flush。

    第一性原理（见 SGLANG_BACKEND_DESIGN.md）：引擎按 ``slots[pos//page_size]`` 写 KV，
    故 ``slots`` 是严格位置序数组。``_alloc_kv_slots`` 按此位置模型解析 slot；本类只做
    "按页 publish"——decode 循环（``drain_full_pages``）、残页 flush（``flush_residual``）、
    中断恢复（cancel_generate 拿锁后直接 ``flush_residual``）**共用同一份原语**
    ``_emit_page``，消除了旧代码里 decode-loop 与残页 flush 两份重复的按页 publish 实现。

    中断：generate 每回调锁内把**活动 bk 本体**挂到 ``sc.pending_flush``（同进程 +
    session_lock 串行，无需克隆）。被抢占时 cancel_generate 拿锁直接 flush 它。

    生命周期：
      bk = _KVBookkeeper(backend, plan, session_id, rid)
      bk.alloc()                      # L1 no-op；L2/L3 位置解析 slot
      info = bk.omni_flow_info(...)   # 构造 input_extra_infos["omni_flow"]
      bk.publish_matched_prefix()     # 命中前缀登记进 session
      ... decode 循环:
          bk.extend_decode(hash_ids)  # 累积 last_hash_ids
          bk.drain_full_pages()       # 每凑满一页 publish KV(+append history)
      sc.pending_flush = bk if bk.has_pending() else None  # 锁内暴露给中断路径
      ... finally:
          bk.flush_residual()         # 残页在 abort 前 publish

    ``enable_kv_publish`` / ``enable_history_append`` 关时对应 publish/append no-op，
    使 L1 走同一主干。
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
        self.match_full_pages: int = 0        # 命中的整页数（BUG-44 登记用）
        # 按页 publish 的活动游标（decode 循环 + 残页 flush 共用）
        self.last_hash_ids: List[int] = []    # 待凑页的残余 hash（含历史前缀尾）
        self.last_page_id: Any = None
        self.unmatch_slots: List[int] = []    # 待写入 slot（不含已命中整页）
        self.next_unmatch_idx: int = 0
        self.prefill_hash_prefix_len: int = 0  # last_hash_ids 中历史前缀长度
        # session 绝对偏移：last_hash_ids[0] 对应 session 位置
        self.kv_session_offset: int = 0        # BUG-41
        self.history_write_cursor: int = 0     # BUG-48/49：下一次 append 的绝对位置
        # decode tensor 累积（与 last_hash_ids 的 decode 部分对齐）
        self.acc_tensor: Dict[str, Any] = {}
        # prefill 角色 KV publish 截断上界（KV-NOT-TRANSFERRED）：prefill 角色
        # sampling_params.max_new_tokens=1 会强制采样 1 个假 token，若混入残页 hash 会
        # 让 page_id 偏离纯前缀，下一帧按纯前缀查询必 MISS。截断到 prefill_len 把假
        # token 挡在 page_id 之外。intermediate 帧不在此列——它走 suppress_fake_token
        # （见 _resolve_hash_plan），从源头就不把假 token 累积进 last_hash_ids/acc_tensor，
        # KV 与 history 天然都到 prefill_len，无需再在发布端截断。
        self.kv_cache_publish_end: Optional[int] = (
            plan.prefill_len if plan.is_prefill_role else None
        )
    # ── 分配 ────────────────────────────────────────────────────────────
    def alloc(self) -> None:
        """两段式 slot 匹配/分配。L1（不 publish KV）直接留空——engine 用 arange。"""
        p = self.plan
        if not self.enable_kv_publish:
            # L1：sglang 自管 KV，无需 MM slot。
            self.last_hash_ids = []
            self.kv_session_offset = p.prefill_len
            self.history_write_cursor = p.prefill_len
            return
        (self.slots, self.all_full_paged_hash_ids, self.match_full_pages,
         self.last_hash_ids, self.last_page_id, self.unmatch_slots) = (
            self.be._alloc_kv_slots(
                session_id=self.session_id, rid=self.rid,
                hash_ids=p.hash_ids, prefix_len=p.prefix_len,
                prefill_len=p.prefill_len,
                max_new_tokens=p.max_new_tokens,
                is_prefill_role=p.is_prefill_role,
                is_recompute_frame=p.is_recompute_frame,
                force_copy_last_page=p.force_copy_last_page,
            )
        )
        self.next_unmatch_idx = 0
        self.prefill_hash_prefix_len = len(self.last_hash_ids)
        self.kv_session_offset = p.prefill_len - self.prefill_hash_prefix_len
        self.history_write_cursor = p.prefill_len

    # ── input_extra_infos / 命中前缀登记 ─────────────────────────────────
    def omni_flow_info(self, max_new_tokens: int, req_time: float) -> Dict[str, Any]:
        p = self.plan
        # decode 衔接补丁第 3 步：force_copy_last_page 时，喂给 sglang（patch_req_info /
        # read_from_request_cache）的 prefix_len 减 1、extend_len 加 1。这样 sglang 认为
        # 位置 [prefix_len-1]（seam token）属于 extend 段，会对它**真实 forward**（重算
        # decode 起点），且其 input 从 history_info 读回（read_from_request_cache 的
        # input_extend_len 分支）。
        #
        # seam token（session 位置 prefix_len-1）的 KV 写进 _alloc_kv_slots 已备好的 COW
        # 副本，**原始只读前缀 slot 绝不被覆写**（_alloc_kv_slots 的 last_page_need_copy）：
        #   - prefix **非页对齐**（有残页）：seam token 落在 prefix 残页（session 页
        #     `prefix_full_pages`），残页本就是 straddle 写页、slot = COW 副本，seam 天然写进它；
        #   - prefix **页对齐**（无残页，aligned_force）：seam token 落在最后一个 prefix 整页
        #     （session 页 `prefix_full_pages-1`），该页被降级成写页 + COW 副本，seam 写进它。
        # 两种情况 seam 页恒是 slots 里的写 slot（非 reuse），故复用前缀 KV 不被污染。
        # prefill_len 不变，slots 配列（按 prefill_len 整页分配）不变；仅 prefix/extend 的
        # "逻辑分界"平移 1，供 sglang 计算 extend 范围。
        _prefix_len = p.prefix_len
        _extend_len = p.extend_len
        if p.force_copy_last_page and _prefix_len >= 1:
            _prefix_len -= 1
            _extend_len += 1
        return {
            "session_id": self.session_id,
            "prefix_len": _prefix_len,
            "extend_len": _extend_len,
            "prefill_len": p.prefill_len,
            "max_new_tokens": max_new_tokens,
            "slots": list(self.slots),
            "page_ids": list(self.all_full_paged_hash_ids),
            "req_time": req_time,
        }

    def publish_matched_prefix(self) -> None:
        """BUG-44：把命中的 prefix 整页登记进 session redis 记录，
        使后续残页 publish 的 start_len>0 校验通过。L1 no-op。"""
        if not self.enable_kv_publish:
            return
        n = self.match_full_pages
        if n > 0 and self.all_full_paged_hash_ids:
            self.mm.publish_global_params(
                "kv_cache", self.session_id, self.rid,
                self.all_full_paged_hash_ids[:n],
                self.slots[:n],
                prefix_len=0,
                end_len=n * self.page_size,
            )

    # ── 按页 publish 原语（decode 循环 + 残页 flush 共用）──────────────────
    def _emit_page(self, page_hash_ids: List[int], page_decode_count: int,
                   page_decode_tensor: Dict[str, Any]) -> None:
        """publish 一个页 chunk 的 KV（+ 可选 append history），并推进所有游标。

        ``page_hash_ids`` 是本 chunk 的 hash（整页时 len==page_size，残页时更短）。
        ``page_decode_count`` 是本 chunk 中属于 decode（需写 history）的行数；
        ``page_decode_tensor`` 是对应 tensor 切片。统一 BUG-2（先 KV 后 history）/
        BUG-41（kv_session_offset）/ BUG-48/49（history_write_cursor）/
        BUG-29（残页 publish 用真实 chunk_len 而非 page_size）/
        KV-NOT-TRANSFERRED（prefill 截断）。
        """
        chunk_len = len(page_hash_ids)
        page_id = gen_page_id(self.last_page_id, page_hash_ids)

        # ───── (A) 先 publish KV ─────
        if self.enable_kv_publish:
            if self.next_unmatch_idx >= len(self.unmatch_slots):
                # 正常流程下**不应到达**：_alloc_kv_slots 已按 total_pages（含
                # sampling_max_new）备足 write_slots，drain+flush 的页数恒 <= write_slots。
                # 到达此处只可能是 engine 超产（实际生成 > max_new_tokens，BUG-1）导致
                # emit 页数超预算。此时不 assert（超产是引擎侧异常、不该整请求崩溃），
                # 而是补 1 页 slot 兜底救济，并打警告便于定位。
                logger.warning(
                    f"[KV-SLOT-OVERRUN] session={self.session_id} rid={self.rid} "
                    f"_emit_page 追加分配 slot：next_unmatch_idx={self.next_unmatch_idx} "
                    f">= len(unmatch_slots)={len(self.unmatch_slots)}。正常流程不应发生，"
                    f"疑似 engine 超产 max_new_tokens；kv_session_offset={self.kv_session_offset}"
                )
                raise ValueError(f"next_unmatch_idx={self.next_unmatch_idx} >= len(unmatch_slots)={len(self.unmatch_slots)}")
            if self.next_unmatch_idx < len(self.unmatch_slots):
                chunk_start = self.kv_session_offset
                kv_pub_len = chunk_len
                if self.kv_cache_publish_end is not None:
                    kv_pub_len = max(0, min(
                        chunk_len, self.kv_cache_publish_end - chunk_start))
                if kv_pub_len > 0:
                    kv_hash = page_hash_ids[:kv_pub_len]
                    kv_page_id = (page_id if kv_pub_len == chunk_len
                                  else gen_page_id(self.last_page_id, kv_hash))
                    self.mm.publish_global_params(
                        "kv_cache", self.session_id, self.rid,
                        [kv_page_id], [self.unmatch_slots[self.next_unmatch_idx]],
                        prefix_len=chunk_start,
                        end_len=chunk_start + kv_pub_len,
                    )
                self.next_unmatch_idx += 1

        # ───── (B) 再 append history（仅本 chunk 含 decode 数据）─────
        if self.enable_history_append and page_decode_count > 0 and page_decode_tensor:
            self.mm.append_to_global_parameters(
                "history_info", self.session_id, self.rid,
                page_decode_tensor, start_idx=self.history_write_cursor,
            )
            self.history_write_cursor += page_decode_count

        self.kv_session_offset += chunk_len
        self.last_page_id = page_id

    # ── decode 累积 + 按页 drain ─────────────────────────────────────────
    def extend_decode(self, hash_ids: List[int], tensor_delta: Dict[str, Any]) -> None:
        """把本回调 decode 产出的 hash_ids + tensor 追加进待凑页缓冲。"""
        self.last_hash_ids.extend(hash_ids)
        for k, v in tensor_delta.items():
            if k in self.acc_tensor:
                prev = self.acc_tensor[k]
                if isinstance(prev, torch.Tensor):
                    self.acc_tensor[k] = torch.cat([prev, v], dim=0)
                else:
                    self.acc_tensor[k] = list(prev) + list(v)
            else:
                self.acc_tensor[k] = (
                    v.clone() if isinstance(v, torch.Tensor) else list(v)
                )

    def drain_full_pages(self) -> None:
        """每凑满一个完整页就 _emit_page 一次（decode 循环内调用）。"""
        page_size = self.page_size
        while len(self.last_hash_ids) >= page_size:
            page_hash = self.last_hash_ids[:page_size]
            # 本页中 decode 部分行数（去掉历史前缀）。BUG-40：前缀跨多页时可为负。
            page_decode_count = page_size - self.prefill_hash_prefix_len
            if page_decode_count > 0:
                page_tensor = {
                    k: v[:page_decode_count] for k, v in self.acc_tensor.items()
                }
            else:
                page_decode_count = 0
                page_tensor = {}
            self._emit_page(page_hash, page_decode_count, page_tensor)
            # 消费本页
            self.last_hash_ids = self.last_hash_ids[page_size:]
            if page_decode_count > 0:
                self.acc_tensor = {
                    k: v[page_decode_count:] for k, v in self.acc_tensor.items()
                }
            self.prefill_hash_prefix_len = max(
                0, self.prefill_hash_prefix_len - page_size)

    def flush_residual(self) -> None:
        """把最后一个不满整页的残页 publish（+append history）。
        finally / cancel 都走这里；last_hash_ids 清空后即幂等。"""
        if not self.last_hash_ids:
            return
        page_size = self.page_size
        while self.last_hash_ids:
            chunk_len = min(len(self.last_hash_ids), page_size)
            chunk = self.last_hash_ids[:chunk_len]
            decode_count = max(0, chunk_len - self.prefill_hash_prefix_len)
            if decode_count > 0 and self.acc_tensor:
                chunk_tensor = {
                    k: v[:decode_count] for k, v in self.acc_tensor.items()
                }
            else:
                decode_count = 0
                chunk_tensor = {}
            self._emit_page(chunk, decode_count, chunk_tensor)
            self.last_hash_ids = self.last_hash_ids[chunk_len:]
            if decode_count > 0:
                self.acc_tensor = {
                    k: v[decode_count:] for k, v in self.acc_tensor.items()
                }
            self.prefill_hash_prefix_len = max(
                0, self.prefill_hash_prefix_len - chunk_len)

    def has_pending(self) -> bool:
        """是否还有未 publish 的残余（中断路径判据）。"""
        return self.enable_kv_publish and len(self.last_hash_ids) > 0

    @property
    def is_prefill_role(self) -> bool:
        """本 bk 是否属于 prefill 角色（供 cancel_generate 判断中断跳过 publish）。
        plan 为 None（历史遗留的脱离态 bk）时按 False。"""
        return bool(self.plan is not None and self.plan.is_prefill_role)

@dataclass
class SglangSessionJobData:
    # generate 写入、cancel_generate 消费：活动 _KVBookkeeper 本体（供 flush_residual）。
    pending_flush: Optional["_KVBookkeeper"] = None
    # 当前 in-flight 的所有 generate engine rid（用于 cancel_generate 批量 abort）。
    # 用集合而非单值：连续多个请求被打入时，同 session 可能同时有多个 generate
    # in-flight（或前一个 finally 尚未清、后一个已入场），必须全部 abort。
    active_generate_rids: Set[str] = field(default_factory=set)

class SglangBackendException(Exception):
    def __init__(self, message, data=None):
        super().__init__(message)
        self.status = message
        self.data = data

class SglangBackend(PreprocessMixin, RoleImpl):
    def __init__(self, name: str, graph_path: str, config: Dict,
            **kwargs) -> None:
        backend_params = config["backend_params"]

        # ── pop LLM-specific keys before delegating to the shared builder.
        # The shared builder (sglang_init.build_server_args_from_backend_params)
        # only handles the generic CLI / multinode / model_config flow that
        # the diffusion backbone also needs. RequestCache + history-info
        # plumbing + trigger-token map + emit_recompute_frame stay here.
        dp_size = backend_params.get("dp_size", 1)  # 在 pop 修改前先读取
        request_cache_config = backend_params.pop("request_cache_config", {})
        # ``emit_recompute_frame`` (default True): 控制 PreprocessMixin 是否在
        # ``recompute_len > 0`` 时 yield 单独的 recompute frame，并联动决定是否
        # 在 history_info 里申请/读写 ``history_input_embs``。子类（diffusion）
        # 已经把类属性写死为 False；这里允许 LLM 通过 backend_params 显式关闭，
        # 用于不需要 emb 重算的场景（例如纯 KV-only 多轮 LLM）。
        emit_recompute_frame = bool(
            backend_params.pop("emit_recompute_frame", True)
        )
        self._emit_recompute_frame = emit_recompute_frame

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

        MODEL_HIDDEN_SIZE = self.model_config["hidden_size"]
        dtype = self.model_config.get("dtype", None)
        if dtype is None:
            dtype = self.model_config.get("torch_dtype", None)
        assert dtype is not None, f"dtype is None: {self.model_config}"

        # ── super().__init__ 先跑：它内部解析图（self.graph_parsers），之后才能按
        # 本 Role 在图里声明的 ``global_parameters`` 派生开关。RoleImpl.__init__
        # 不读取 server_args.request_cache_config / enable_request_cache，且 Engine
        # 在本方法末尾（line ~302）才构造，所以把 RC-config 装配挪到 super 之后、
        # Engine 之前是安全的。
        assert dp_size % nnodes == 0, f"dp_size {dp_size} not divisible by nnodes {nnodes}"
        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, only_master_serve=False, **kwargs)

        # 两个独立开关（见 _bound_global_param_names）：
        #   _has_history_info: 图里本 Role 是否绑定 ``history_info`` GlobalParameter。
        #       决定是否注入 history_info RC 参数 + 走 history 读写 / patch_req_info。
        #   _has_kv_cache:     图里本 Role 是否绑定 ``kv_cache`` GlobalParameter。
        #       决定是否开 sglang MM-backed KV（enable_request_cache=2，驱动 sglang
        #       各 ``if RequestCache:`` 门）+ 后端是否申请 KV slot。关掉后 sglang
        #       用自带 RadixCache/allocator 维持内部 KV 管理。
        _bound_gp = self._bound_global_param_names()
        self._has_history_info = "history_info" in _bound_gp
        self._has_kv_cache = "kv_cache" in _bound_gp
        logger.info(
            f"[SglangBackend {name}] bound global_parameters={sorted(_bound_gp)} "
            f"has_history_info={self._has_history_info} has_kv_cache={self._has_kv_cache}"
        )
        # 三级能力阶梯（cache_level）：
        #   L1 (无 kv_cache、无 history_info): 传入 input_ids，sglang 自管 KV，
        #       不做前缀匹配 / 不 publish。
        #   L2 (有 kv_cache、无 history_info): global params KV pool，input_ids/text
        #       传入，做前缀匹配 + publish kv（但不落 history_info）。
        #   L3 (有 kv_cache、有 history_info): L2 + history_info，publish kv + history。
        # history_info 依赖 kv_cache（前缀 page_id 由 history hash 链算出），故
        # "有 history 无 kv" 非法。
        if self._has_history_info and not self._has_kv_cache:
            raise ValueError(
                f"[SglangBackend {name}] 绑定 history_info 必须同时绑定 kv_cache："
                f"has_history_info=True has_kv_cache=False。history 的前缀 page_id "
                f"依赖 kv_cache 前缀匹配链。请检查图里该 Role 的 interface "
                f"``global_parameters=[...]`` 声明。"
            )
        if not self._has_kv_cache:
            self._cache_level = 1
        elif not self._has_history_info:
            self._cache_level = 2
        else:
            self._cache_level = 3
        logger.info(f"[SglangBackend {name}] cache_level=L{self._cache_level}")

        if len(request_cache_config) == 0 or\
            "request_cache_name_dtype_dim" not in request_cache_config or\
                len(request_cache_config["request_cache_name_dtype_dim"]) == 0:
            request_cache_config = {
                "request_cache_name_dtype_dim" : [],
                "request_cache_input_names" : [],
                "request_cache_output_names" : [],
                "request_cache_server_output_names" : [],
            }
        def request_cache_add_default_params(name, dtype, dim):
            if (name, dtype, dim) not in request_cache_config["request_cache_name_dtype_dim"]:
                request_cache_config["request_cache_name_dtype_dim"].append(f"{name},{dtype},{dim}")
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
            # ``history_input_embs`` 只在需要 recompute 时才占用 RC 槽位 + history_info
            # 子池。当 emit_recompute_frame=False 时跳过注册：__init__ 不为它申请
            # 显存，merge_input 不向它写入，preprocess 也不会 yield recompute frame。
            if emit_recompute_frame:
                request_cache_add_default_params(
                    self.history_input_embs_key, dtype, MODEL_HIDDEN_SIZE,
                )
            # ``history_input_positions`` (model-specific): a subclass that
            # carries per-token positions through ``history_info`` (e.g.
            # HunyuanImage-3 3D mRoPE) registers the RC slot + sets
            # ``history_input_positions_key`` itself via the
            # ``_register_extra_request_cache_params`` hook below. The base
            # backend writes no position side channel.
            self._register_extra_request_cache_params(
                request_cache_config, request_cache_add_default_params,
                dtype=dtype, hidden_size=MODEL_HIDDEN_SIZE,
                emit_recompute_frame=emit_recompute_frame,
            )

        # logger.info(f"{request_cache_config=}")
        request_cache_config_str = json.dumps(request_cache_config)
        request_cache_config_str = request_cache_config_str.replace('${OMNI_FLOW_MODEL_HIDDEN_SIZE}', f"{MODEL_HIDDEN_SIZE}")
        # 两个正交开关（由 cache_level 派生）：
        #   enable_request_cache (0/1): request_cache 的输入/输出 param buffer 机制
        #     （read/write/patch_req_info）。history_info 多轮 history 也走这条通路，
        #     所以 L3（有 history）或声明了非空 input/output names 时置 1。
        #   enable_omni_kv_cache (bool): 外部 MM-backed 全局 KV pool（跨 role 共享前缀
        #     KV，走 OmniFlowRadixCache + OmniPagedTokenToKVPoolAllocator）。L2+
        #     （有 kv_cache）开启；L1 关闭时 sglang 用自带 RadixCache/allocator。
        _has_param_buffers = bool(
            request_cache_config.get("request_cache_input_names")
            or request_cache_config.get("request_cache_output_names")
        )
        self.server_args.enable_request_cache = (
            1 if (self._cache_level == 3 or _has_param_buffers) else 0
        )
        self.server_args.enable_omni_kv_cache = bool(self._cache_level >= 2)
        self.server_args.request_cache_config = request_cache_config_str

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
        try:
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
        # assert "input_embs" in self.input_keys and "input_embs" in self.output_keys, f"input_embs must in input_keys and output_keys: {self.input_keys} {self.output_keys}"

        self.__init_storage()
        self.stream=True
        self.prefill_min_chunk_size=128
        self.prefill_max_chunk_size=2048
        self.prefill_max_chunk_size=self.prefill_max_chunk_size//self.server_args.page_size * self.server_args.page_size

        # KV cache 总 token 容量（常量，请求期做容量校验用）：
        #   page_count（本 rank slot 数）× page_size × cp_size。
        # CP 下各 rank 只存 1/cp_size 的 KV，整体容量按 cp_size 放大。
        _cp_size = int(getattr(self.server_args, "attn_cp_size", 1) or 1)
        self.kv_capacity_tokens = int(self.page_count) * int(self.server_args.page_size) * _cp_size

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

    def _post_engine_init(self) -> None:
        """Hook: model-specific setup after the Engine is constructed.
        Default: no-op."""
        return None

    def stop(self):
        """Shut down the sglang Engine (kills rank sub-processes), then clean
        up the base-class resources (thread pool, service registry, HTTP server).

        Engine.shutdown() calls kill_process_tree() which sends SIGKILL to
        every child process spawned by the Engine.  This must happen *before*
        super().stop() so the child processes are gone before we try to join
        worker threads that may be waiting on ZMQ/IPC to those children.
        """
        if hasattr(self, 'engine') and self.engine is not None:
            try:
                self.engine.shutdown()
            except Exception as e:
                logger.warning(f"[SglangBackend.stop] engine.shutdown() raised: {e}")
        super().stop()

    def __init_storage(self):
        """Continuation of __init__: allocate MemoryManager storage pools."""
        if self.server_args.enable_omni_kv_cache:
            self.page_count = self.memory_manager.get_page_count("kv_cache")
            self.history_info_page_count = self.page_count * 2
        else:
            self.page_count = self.server_args.max_running_requests * self.model_config.get("max_position_embeddings", 128*1024) // self.server_args.page_size
            self.history_info_page_count = self.page_count * 2

        # history_info 池的总 token 容量（create_output 写 output_tensors 用它）。
        self.history_capacity_tokens = int(self.history_info_page_count) * int(self.server_args.page_size)
        for (name, dtype, dim) in self.all_cache_info:
            if name in self.input_keys:
                self.memory_manager.alloc_global_params(
                    name="history_info",
                    sub_names_list=[[name]],  # sub_names_list 是 List[List[str]]，必须双层嵌套
                    page_count=self.history_info_page_count, 
                    page_size=self.server_args.page_size,
                    mid_shape=(1),
                    slice_names_list=[],
                    post_shape=(dim),
                    dtype=dtype,
                    device="cpu",
                )
        
    def _add_http_route_path(self, http_server):
        http_server.register_route('/start_profile', self.start_profile)
        http_server.register_route('/stop_profile', self.stop_profile)

    async def start_profile(self, request) -> dict:
        """Start profiling."""
        
        await self.engine.tokenizer_manager.start_profile(
            # output_dir=obj.output_dir,
            # start_step=obj.start_step,
            # num_steps=obj.num_steps,
            # activities=obj.activities,
            # with_stack=obj.with_stack,
            # record_shapes=obj.record_shapes,
            # profile_by_stage=obj.profile_by_stage,
        )
        return {
                'status': 'start_profile',
                'timestamp': datetime.now().isoformat(),
            }
    async def stop_profile(self, request) -> dict:
        """Stop profiling."""
        await self.engine.tokenizer_manager.stop_profile()
        return {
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

    def _alloc_gp_pages_or_raise(
        self,
        name: str,
        paged_hash_ids,
        alloc_num: int,
        req_id: str,
        session_id=None,
        last_page_need_copy: bool = False,
    ):
        # BUG-FIX: MemoryManagerClient.alloc_global_params_by_page_ids 在 IPC 超时 /
        # 服务端异常时会返回 None（并已内部触发 release_tmp_cache）。调用方若直接
        # 解包 (match, unmatch) = ... 会得到误导性的
        # "TypeError: cannot unpack non-iterable NoneType object"，
        # 既掩盖真实原因（MM 超时），也让 graph_call 上游收到的错误难以追查。
        # 这里统一拦截 None，抛出带上下文的 RuntimeError，让上层 _parse_and_send_one_request
        # 走正常错误回调路径。
        result = self.memory_manager.alloc_global_params_by_page_ids(
            name,
            paged_hash_ids,
            alloc_num=alloc_num,
            last_page_need_copy=last_page_need_copy,
            req_id=req_id,
            session_id=session_id,
        )
        if result is None:
            raise RuntimeError(
                f"alloc_global_params_by_page_ids returned None "
                f"(MemoryManager timeout or error); "
                f"name={name} req_id={req_id} session_id={session_id} "
                f"page_ids_len={len(paged_hash_ids)} alloc_num={alloc_num}"
            )
        return result

    def _alloc_kv_slots(
        self, *, session_id: str, rid: str, hash_ids: List[int],
        prefix_len: int, prefill_len: int,
        max_new_tokens: int, is_prefill_role: bool, is_recompute_frame: bool,
        force_copy_last_page: bool = False,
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
        prefix_unpad_page_id = (
            gen_page_id(prefix_paged[-1] if prefix_paged else None, prefix_remainder)
            if prefix_remainder else None
        )

        # ── 分配：MM 查询**只传必须命中的页**（prefix 整页 + prefix 残页），extend
        # 整页**不进匹配**。第一性原理：extend 页的 KV 是本请求新算的（或上一轮 session
        # 残留、在不同 prefix 上下文下算的，语义不可复用——BUG-46），命中了也一律当写页
        # 重算覆写，故匹配 extend 纯属无用功，还会引入连续命中断链/capping/残页排序等
        # 复杂度。这里只查 reuse 源，写 slot（extend + decode）由 alloc_num 直接申请
        # 空 slot（extend 不进查询 → 写页数确定）。extend 的 page_id 仍在
        # all_full_paged_hash_ids 里（本地算好），供引擎 publish KV —— 只是不拿去 MM 匹配。
        #
        # 查询页顺序 = prefix 整页 + [prefix 残页@prefix_full_pages]。残页紧接 prefix 整页，
        # 都是必命中项，无断链风险。
        query_pages = list(prefix_paged)
        if prefix_unpad_page_id is not None:
            rem_pos = len(query_pages)            # == prefix_full_pages
            query_pages.append(prefix_unpad_page_id)
        else:
            rem_pos = None

        # ── COW（copy-on-write 只发生在**查询列表最后一页**，故 last_page_need_copy bool
        #    即可，无需按位置表达）：────────────────────────────────────────────
        # decode 衔接补丁（force_copy_last_page）：need_decode 帧要把 prefill 起点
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
        last_page_need_copy = (prefix_unpad_page_id is not None) or aligned_force

        # 待写页数（用于下方 budget 截断）：总页数 - 可复用前缀整页数。
        write_pages_needed = total_pages - prefix_full_pages

        # extend/decode 写页数 = 总页数 - prefix 整页 - prefix 残页（若有，残页是 straddle
        # 写页，由 last_page_need_copy 的 COW 副本承载，不占 alloc_num）。extend 不进查询
        # 使写页数**确定**（不依赖 match 结果），故直接算 alloc_num，无需 target_slot_count。
        # aligned_force 的 COW 副本由 MM 内部 last_page_need_copy 额外分配，同样不占 alloc_num。
        extend_decode_pages = max(
            0, total_pages - prefix_full_pages - (1 if rem_pos is not None else 0))

        match_slots, new_slots = self._alloc_gp_pages_or_raise(
            "kv_cache", query_pages, alloc_num=extend_decode_pages,
            last_page_need_copy=last_page_need_copy,
            req_id=rid, session_id=session_id,
        )
        n_matched = len(match_slots)

        # ── 按查询位置重建 reuse / 残页 / 写页 ──
        # query 顺序 = prefix 整页[0:prefix_full_pages] + [残页@rem_pos]。
        # match_slots[pos] 对应 query_pages[pos]（含 COW 就地替换副本）。
        #   - 前 prefix_full_pages 个 = 可复用前缀；
        #   - rem_pos 位置 = prefix 残页 slot（straddle 写页的 COW 源）；
        #   - extend/decode 写页全在 new_slots 里（MM 按 target 补的空 slot）。
        reuse_slots = list(match_slots[:prefix_full_pages])
        rem_match = [match_slots[rem_pos]] if (rem_pos is not None and rem_pos < n_matched) else []

        assert len(reuse_slots) >= prefix_full_pages, (
            f"match_slots({n_matched}) < prefix_full_pages({prefix_full_pages})"
        )
        if (not is_prefill_role and not is_recompute_frame and prefix_full_pages > 0):
            assert len(reuse_slots) == prefix_full_pages, (
                f"[KV-NOT-TRANSFERRED] decode role={self.name} session={session_id} "
                f"rid={rid}: only {len(reuse_slots)}/{prefix_full_pages} prefix full "
                f"pages matched. page_ids={prefix_paged}."
            )
        if (not is_prefill_role and not is_recompute_frame
                and prefix_unpad_page_id is not None):
            assert len(rem_match) == 1, (
                f"[KV-NOT-TRANSFERRED] decode role={self.name} session={session_id} "
                f"rid={rid}: prefix_unpad_page_id not found (matched={len(rem_match)})."
            )

        # ── force_copy 页对齐分支（aligned_force）：seam token 落在最后一个 prefix 整页，
        # 它是查询最后一页、已被 MM COW 就地替换成副本（match_slots[-1]）。取出该副本，
        # 稍后（budget 之后）把该页从复用降级为写页。非对齐分支无需在此处理——seam 由
        # 残页 ② 承载，残页本就是写页。──
        force_cow_slot = None
        _force_demote_pos = prefix_full_pages - 1
        if aligned_force and _force_demote_pos < n_matched:
            force_cow_slot = match_slots[_force_demote_pos]   # 已是副本（COW 就地替换）

        # ── 写页拼装（位置 prefix_full_pages 起）──
        #   - prefix 残页 slot rem_match（straddle 首个写页，含前缀 KV 的 COW 副本）在最前；
        #   - new_slots（extend 整页 + decode 补页，MM 按 target 补的空 slot）随后。
        # rem_match 命中时落在 match_slots 内（不在 new_slots）；force_cow_slot 此刻不拼入。
        write_slots: List[int] = list(rem_match) + list(new_slots)
        # 注：decode 补页已由主调用的 alloc_num 一次给够（new_slots 已含申请的空
        # slot），无需第二次 _alloc_gp_pages_or_raise。写页恒 >= write_pages_needed。

        # ── slot 预算截断：物理写 slot 不超过 write_pages_needed(+1 COW copy) ──
        # 用**降级前**的 reuse（== prefix_full_pages）判 copy_slot，与旧实现对齐。
        copy_slot = 1 if (len(reuse_slots) == prefix_full_pages and prefix_remainder) else 0
        budget = write_pages_needed + copy_slot
        if len(write_slots) > budget:
            write_slots = write_slots[:budget]

        # slots 先按完整 reuse（aligned_force 的降级页此刻仍在 reuse，其 slot 已是 COW 副本）
        # + 写页拼装。降级只是逻辑归属变化，slots 元素本身不变（reuse 尾 = write 头）。
        slots = reuse_slots + write_slots

        # ── aligned_force 降级后处理（budget 之后）：把最后一个 prefix 整页移出复用前缀，
        # force COW 副本作为额外写页 prepend；last_hash_ids 回退到该页头部让 decode 循环
        # 重写（写进 COW 副本、覆盖 seam token）。force COW 副本是额外写 slot，不占 budget。──
        if force_cow_slot is not None:
            reuse_slots = reuse_slots[:_force_demote_pos]
            write_slots = [force_cow_slot] + list(write_slots)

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
        elif aligned_force and force_cow_slot is None:
            logger.error(
                f"[DECODE-SEAM-FIX][alloc] session={session_id} rid={rid} "
                f"COW failed: aligned force page {_force_demote_pos} not matched "
                f"(n_matched={n_matched}); decode seam NOT protected"
            )

        # ── 不变量：slots 必须覆盖引擎将寻址的全部页位置 ──
        # 引擎 alloc_extend 按 slots[pos // ps] 寻址 pos ∈ [0, prefill_len)（prefill）
        # 或到 prefill_len + sampling_max_new（含采样 token）。故 len(slots) 必须 >=
        # total_pages，否则引擎触发 _ensure_slots 补页（本设计不允许 decode 期补页）。
        # 昨晚 PD 第二轮崩溃根因即此：reuse_slots < prefix_full_pages（KV 前缀部分
        # 未命中）时，write_pages_needed = total_pages - prefix_full_pages 偏小，
        # 导致 len(slots) < total_pages。此处断言把"引擎补页崩溃"前移成可定位的
        # 显式失败，并打全上下文。
        if len(slots) < total_pages:
            logger.error(
                f"[SLOT-UNDERALLOC] session={session_id} rid={rid} "
                f"is_prefill_role={is_prefill_role} is_recompute_frame={is_recompute_frame} "
                f"prefill_len={prefill_len} prefix_len={prefix_len} "
                f"max_new_tokens={max_new_tokens} sampling_max_new={sampling_max_new} "
                f"total_pages={total_pages} len(slots)={len(slots)} "
                f"prefix_full_pages={prefix_full_pages} reuse_slots={len(reuse_slots)} "
                f"write_slots={len(write_slots)} write_pages_needed={write_pages_needed} "
                f"budget={budget} rem_match={len(rem_match)} "
                f"new_slots={len(new_slots)} "
                f"prefix_remainder_len={len(prefix_remainder)}"
            )
        return (slots, all_full_paged_hash_ids, len(reuse_slots),
                last_hash_ids, last_page_id, write_slots)

    def cancel_generate(self, session_id: str, rid: str) -> None:
        """``generate`` 被 cancel 时的善后钩子（框架自动调用）。

        触发时机：新 GC 启动若 ``cancel_pre_call=True``，框架 cancel 同 session 前序
        GC；前序 GC 名下还在跑的 generate 经 GC cleaner → ``_interrupt_event`` 退出
        迭代后调用本钩子。

        步骤（关键：abort 抢先、锁外，不被 decode publish 回调持锁阻塞；
        abort + flush 完成即返回，不等旧 generate 退出）：
          ① 短锁快照所有 in-flight rid + 取 pending_flush 引用；
          ② **锁外**立即对每个 rid 调 engine.abort_request（长 prefill / 慢 IPC 时
             也能第一时间中止 engine，不等 session_lock）；
          ③ 再拿锁 flush 残页——decode 角色 flush 残页；prefill 角色被中断时其 KV
             是半成品，**跳过 flush**（下游 decode 会 recompute）。
        """
        # ── ① 短锁快照 ────────────────────────────────────────────────────
        with self.get_session_lock(
            session_id=session_id, job_name="generate", cls=SglangSessionJobData
        ) as sc:
            target_rids = set(sc.active_generate_rids)
            pf = sc.pending_flush
            logger.debug(
                f"[cancel_generate.enter] session={session_id} rid={rid} "
                f"active_rids={target_rids} "
                f"pending_has={pf.has_pending() if pf is not None else None}"
            )

        # ── ② 锁外立即 abort 每个 in-flight rid（不被 session_lock 阻塞）──────
        for r in target_rids:
            try:
                self.engine.tokenizer_manager.abort_request(r)
                logger.info(f"[cancel_generate] session={session_id} aborted rid={r}")
            except Exception as _e:
                logger.warning(f"[cancel_generate] abort_request({r}) raised: {_e}")

        # ── ③ 拿锁 flush 残页 ─────────────────────────────────────────────
        # decode 角色：flush 残页（把已 decode 的残余 KV publish 完整）。
        # prefill 角色被中断：其 KV 是半成品，跳过 flush（下游 decode 会 recompute）。
        with self.get_session_lock(
            session_id=session_id, job_name="generate", cls=SglangSessionJobData
        ) as sc:
            pf = sc.pending_flush
            if pf is not None and pf.has_pending():
                if pf.is_prefill_role:
                    logger.info(
                        f"[cancel_generate] session={session_id} skip flush for "
                        f"interrupted prefill role (partial KV discarded)"
                    )
                else:
                    pf.flush_residual()
            sc.pending_flush = None
        # abort + flush 完成即返回，不等待旧 generate finally 退出（generate finally
        # 自行清 active_generate_rids；残页已在上方 flush，无需再等它跑完）。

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
    # generate：融合 L1/L2/L3 的统一实现（见 SGLANG_BACKEND_DESIGN.md）
    # ══════════════════════════════════════════════════════════════════════
    def _resolve_hash_plan(
        self, meta: "RequestMeta", input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
    ) -> "_HashPlan":
        """把 L1/L2/L3 的差异归约成统一的 _HashPlan。

        L1/L2：全量 input_ids/text 直传，prefix_len=0、extend_len=prefill_len，
               无帧类型。hash 源 = input_ids。
        L3：读 history_info hash 链（+短读 fail-fast/长读 truncate），
            prefix_len/extend_len 来自 prefix_matching，识别 prefill/recompute/
            intermediate 帧。
        """
        session_id = meta.session_id
        rid = meta.rid
        level = self._cache_level

        if level < 3:
            # L1/L2：input_ids 即 hash 源。
            input_ids = self._coerce_token_ids(
                input_params.get("input_ids")
                if input_params.get("input_ids") is not None
                else input_params.get("text_ids")
            )
            if not input_ids:
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        f"generate L{level}: no real input_ids/text_ids "
                        f"(keys={list(input_params.keys())})"),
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
            return _HashPlan(
                engine_input_ids=input_ids,
                hash_ids=list(input_ids),
                prefix_len=0, extend_len=prefill_len, prefill_len=prefill_len,
                max_new_tokens=max_new_tokens,
                is_prefill_role=is_prefill_role,
                enable_kv_publish=(level >= 2),
                enable_history_append=False,
            )

        # ── L3 ──
        if "extend_len" not in input_params:
            input_params["extend_len"] = input_params.get("recompute_len", 0)
        prefix_len = input_params["prefix_len"]
        extend_len = input_params["extend_len"]
        is_prefill_role = (
            self.name == "llm_prefill"
            or meta.config_from_graph.get("as_llm_prefill", False)
        )
        if is_prefill_role:
            max_new_tokens = input_params.get("max_new_tokens", 0)
            sampling_params["max_new_tokens"] = 1
        else:
            max_new_tokens = input_params["max_new_tokens"]
            sampling_params["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 1
        is_recompute_frame = "recompute_len" in input_params
        is_intermediate_frame = (
            max_new_tokens == 0 and extend_len > 0
            and not is_recompute_frame and not is_prefill_role
        )
        prefill_len = prefix_len + extend_len

        # ── decode 衔接补丁：只打标记，不改 prefix_len/extend_len ──────────────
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
        # 设计（三处分工，此处只做第 1 步打标记）：
        #   1. 此处（_resolve_hash_plan）：need_decode 帧、有复用前缀（prefix_len>0）、且
        #      **extend_len==0**（纯前缀）时置 force_copy_last_page=True。prefix_len /
        #      extend_len / prefill_len 全部保持原值——slot 匹配仍按原始 prefix_len 走既有逻辑。
        #   2. _alloc_kv_slots：读到 force_copy_last_page，页对齐时把 prefix_full_pages
        #      减 1，令最后一整页降级为「残页」，复用既有残页 COW 路径 COW 一份可写副本
        #      （非对齐时残页本就 COW，无需额外处理）——不新增 MM 调用。
        #   3. omni_flow_info（喂给 sglang 的 patch_req_info）：force_copy_last_page 时才
        #      把 prefix_len-1 / extend_len+1，使 sglang 对位置 prefill_len-1 真实 forward，
        #      其 input 从 history_info 读回（走 read_from_request_cache 的 input_extend_len）。
        # 这样 slot 分配用原始长度、sglang 计算用 -1 长度，两者各取所需，互不干扰。
        force_copy_last_page = (
            "need_decode" in input_params and prefix_len >= 1 and extend_len == 0
        )
        if force_copy_last_page:
            logger.debug(
                f"[DECODE-SEAM-FIX] session={session_id} rid={rid} "
                f"prefix_len={prefix_len} extend_len={extend_len} prefill_len={prefill_len} "
                f"force_copy_last_page=True "
                f"(mark only; slot-match uses original len, sglang uses prefix_len-1)"
            )

        history_hash_ids = self.memory_manager.get_global_params(
            "history_info",
            sub_names_list=[[self.history_input_hash_ids_key]],
            session_id=session_id, req_id=rid, end_len=prefill_len, tolist=True,
        )
        if len(history_hash_ids) != prefill_len:
            if len(history_hash_ids) < prefill_len:
                # BUG-15：短读 fail-fast（喂脏请求会拖死引擎）。
                raise SglangBackendException("error", {
                    "task_abort": True,
                    "__backend_msg": (
                        f"history_info inconsistency: actual_len="
                        f"{len(history_hash_ids)} < prefill_len={prefill_len}"),
                })
            history_hash_ids = history_hash_ids[:prefill_len]  # 长读 truncate

        return _HashPlan(
            engine_input_ids=[0, 0],   # L3：真实 ids 由 patch_req_info 回填
            hash_ids=list(history_hash_ids),
            prefix_len=prefix_len, extend_len=extend_len, prefill_len=prefill_len,
            max_new_tokens=max_new_tokens,
            is_prefill_role=is_prefill_role,
            is_recompute_frame=is_recompute_frame,
            is_intermediate_frame=is_intermediate_frame,
            # recompute 帧与 intermediate 帧 max_new_tokens==0，引擎仍强制采样 1 个假
            # token。suppress_fake_token=True 时 output_len 归零：不 extend_decode（假
            # token 的 hash/tensor 不进 last_hash_ids/acc_tensor）、不产 output 帧。
            # 于是 KV 与 history 都只写到 prefill_len（真实内容边界），两端天然一致，
            # 避免假 token 污染 page_id / history hash 链。整段 prefill KV 由 finally 的
            # flush_residual 统一发布（_need_flush 已含 is_recompute/is_intermediate）。
            suppress_fake_token=(is_recompute_frame or is_intermediate_frame),
            enable_kv_publish=True,
            enable_history_append=True,
            force_copy_last_page=force_copy_last_page,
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

        L3 从 backend 本地持有的 ``output_tensors``（本请求 generate 起点创建、
        下发给 scheduler 回写的同一块共享内存）切片取（含 history_input_ids /
        history_input_hash_ids + server 输出）；L1/L2 ``output_tensors`` 为空，
        ``output_ids`` 用 ``output["output_ids"]``、``hash_ids`` 用 token id 自身。

        buffer 为**空切片**（0 行）时也回退到 ``output["output_ids"]``：
        max_new_tokens=0 的 fake-token 帧（intermediate / recompute）buffer 按严格
        shape 分配为 ``(0, dim)``，但引擎仍会采样 1 个（假）token 并经
        ``output["output_ids"]`` 返回——回退到它，与 L1/L2 同路，保证
        ``full_output_tokens_acc`` 等下游拿到真实采样值（该帧本就不 stream/drop）。

        通用不变量：decode 循环按 ``output_len`` 迭代，故 ``output_ids`` /
        ``hash_ids`` 必须恰为 ``output_len`` 长。buffer 读回只在其切片长度 ==
        output_len 时可信；否则（严格 shape 下 buffer 行数 < 引擎实际产出，如
        BUG-1 引擎超产 max_new_tokens；或 fake-token 帧 (0,dim)）回退到引擎返回的
        ``output["output_ids"]``（长度恒 == output_len），hash 由其派生。
        返回 ``(output_ids, hash_ids, server_tensor, decode_tensor)``。
        """
        output_tensor_dict = {
            k: v[output_start: output_start + output_len]
            for k, v in output_tensors.items()
        }
        server_tensor = {k: v for k, v in output_tensor_dict.items()
                         if k in self.server_output_keys}
        decode_tensor = {k: v for k, v in output_tensor_dict.items()
                         if k in self.input_keys}

        _raw_ids = output_tensor_dict.pop(self.history_input_ids_key, None)
        if isinstance(_raw_ids, torch.Tensor) and _raw_ids.numel() == output_len:
            output_ids = _raw_ids.view(-1).tolist()
        elif not isinstance(_raw_ids, torch.Tensor) and _raw_ids and len(_raw_ids) == output_len:
            output_ids = list(_raw_ids)
        else:
            # buffer 缺失 / 空 / 行数不足 → 用引擎返回的采样 token（长度 == output_len）。
            output_ids = output["output_ids"]

        _raw_hash = output_tensor_dict.get(self.history_input_hash_ids_key)
        if isinstance(_raw_hash, torch.Tensor) and _raw_hash.numel() == output_len:
            hash_ids = _raw_hash.view(-1).tolist()
        elif not isinstance(_raw_hash, torch.Tensor) and _raw_hash and len(_raw_hash) == output_len:
            hash_ids = list(_raw_hash)
        else:
            # 无 hash tensor / 行数不足：hash 与 output_ids 等长，由采样 token id 派生。
            hash_ids = [int(x) & 0x7FFFFFFF for x in output_ids]
        return output_ids, hash_ids, server_tensor, decode_tensor

    async def generate(self, meta: "RequestMeta", input_params: Dict[str, Any]):
        """统一 generate：按 _cache_level 融合 L1/L2/L3。见 SGLANG_BACKEND_DESIGN.md。"""
        input_params = self.memory_manager.get_real_tensor(input_params)
        session_id = meta.session_id
        rid = meta.rid
        dp_room = meta.dp_room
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

        self._timeline.mark("_resolve_hash_plan_begin")
        plan = self._resolve_hash_plan(meta, input_params, sampling_params)
        self._timeline.mark("_resolve_hash_plan_end")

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
        if need_tokens > self.history_capacity_tokens:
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

        bk = _KVBookkeeper(self, plan, session_id, rid)
        # timeline：kv slot 分配用插入点（begin/end），系统自动与相邻框架点串成链路
        # （link:...→kv_alloc_begin→kv_alloc_end→...）；长度是数量统计走 value。
        self._timeline.mark("kv_alloc_begin")
        bk.alloc()
        self._timeline.mark("kv_alloc_end")
        self._timeline.value("prefix_len", plan.prefix_len)
        self._timeline.value("extend_len", plan.extend_len)
        self._timeline.value("max_new_tokens", plan.max_new_tokens or 0)
        if plan.is_recompute_frame:
            self._timeline.value("recompute_len", plan.extend_len)
        input_extra_infos["omni_flow"] = bk.omni_flow_info(plan.max_new_tokens, cur_time)
        # ── output_tensors 在 backend 进程内创建一次并随请求下发（取代旧的
        #    scheduler 侧 patch_req_info 每请求创建 + 每 token 回传）。
        #    * L3 / 显式声明 output_keys：创建实 tensor（本进程持有，供
        #      _parse_engine_output 直接切片），并 wrap 成 AllocationInfo 塞进
        #      omni_flow_info——input_extra_infos 经 async_generate 的 ZMQ pyobj
        #      下发，必须是可 pickle 的 AllocationInfo（实 tensor 的 storage 是数
        #      GB 共享池，直接 pickle 会序列化整个 storage）。scheduler 侧
        #      patch_req_info 用 get_real_tensor 解回同一物理内存视图。
        #    * L1/L2（output_keys 为空）：跳过，output token 直接用 sglang 返回的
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
                else (0 if (plan.is_intermediate_frame or plan.is_recompute_frame)
                      else plan.max_new_tokens)
            )
            _sampling_max_new = max(_sampling_max_new, 0)
            local_output_tensors = self._create_output_tensors(
                rid, session_id, _sampling_max_new)
            input_extra_infos["omni_flow"]["output_tensors"] = (
                self.memory_manager.wrap_output_for_return(local_output_tensors)
            )
        # timeline：matched-prefix KV publish 用插入点（begin/end），串入链路。
        self._timeline.mark("kv_publish_prefix_begin")
        bk.publish_matched_prefix()
        self._timeline.mark("kv_publish_prefix_end")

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
        try:
            with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as sc:
                sc.active_generate_rids.add(rid)

            async_gen = await self.engine.async_generate(
                input_ids=p.engine_input_ids,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                stream=self.stream, rid=rid, data_parallel_rank=dp_room,
            )
            pre_text = ""
            async for output in async_gen:
                output_list: List[Dict[str, Any]] = []
                with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as sc:
                    finish_type = ""
                    finish_msg = ""
                    if output["meta_info"]["finish_reason"] is not None:
                        finish_type = output["meta_info"]["finish_reason"]["type"]
                        finish_msg = output["meta_info"]["finish_reason"].get("message", "")
                    if finish_type == "abort" and finish_msg.startswith("[REQUEST_CACHE_ERROR]"):
                        raise SglangBackendException("error", {
                            "step": decode_start_step, "task_abort": True,
                            "__backend_msg": "task round changed or abort"})

                    completion_tokens = output["meta_info"]["completion_tokens"]
                    output_start = decode_start_step - p.prefill_len
                    output_len = completion_tokens - output_start

                    self._timeline.mark("_parse_engine_output_kv_alloc_begin")
                    output_ids, hash_ids, server_tensor, decode_tensor = (
                        self._parse_engine_output(
                            output, output_start, output_len, local_output_tensors)
                    )
                    self._timeline.mark("_parse_engine_output_kv_alloc_end")

                    if p.suppress_fake_token:
                        output_len = 0  # recompute 帧：剔除假 token
                    else:
                        bk.extend_decode(hash_ids, decode_tensor)
                    self._timeline.mark("_extend_decode_end")

                    _finish_merged = False
                    # ── 批合并（无逐 token 循环）：一次 forward 的 output_len 个 token
                    # 直接批量化处理，合成**一帧**。output_tokens/step 整批切片/生成，
                    # server_tensor 各字段整批切片（本就是 [output_len, ...] 形态），
                    # 整批一致字段（max_new_tokens/prefix_len/extend_len）按批末算。
                    # per-token 副作用批量化：full_output_tokens_acc.extend、trigger 一次
                    # 扫描、drain_full_pages 一次（其内部 while 已处理所有凑满页）。
                    _merged: Optional[Dict[str, Any]] = None
                    if output_len > 0:
                        _batch_ids = [int(x) for x in output_ids[:output_len]]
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
                                self._timeline.value("ttft_ms", (_tnow - _tl_gen_start) * 1000.0)
                                _tl_first_token_done = True
                                _rest = output_len - 1
                            else:
                                _rest = output_len
                            if _rest > 0:
                                _avg = (_tnow - _tl_last_token_ts) * 1000.0 / _rest
                                for _ in range(_rest):
                                    self._timeline.value("tpot_ms", _avg)
                            _tl_last_token_ts = _tnow

                        _merged = {
                            "output_text": output["text"][len(pre_text):],  # 整批增分文本
                            "output_tokens": _batch_ids,
                            "step": _steps,
                        }
                        if p.is_prefill_role:
                            if p.max_new_tokens > 1:
                                _merged["max_new_tokens"] = p.max_new_tokens - 1
                            _acct = 1 if p.max_new_tokens >= 1 else 0
                            _merged["extend_len"] = _acct
                            _merged["prefix_len"] = decode_start_step - _acct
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
                        _emit_finish = (
                            not p.is_prefill_role and finish_type != ""
                            and not p.is_recompute_frame and not p.is_intermediate_frame
                            and _trigger_fired_field is None
                        )
                        if _emit_finish:
                            _acct = 1 if p.max_new_tokens >= 1 else 0
                            _merged["finish"] = True
                            _merged["extend_len"] = _acct
                            _merged["prefix_len"] = decode_start_step - _acct
                            _finish_merged = True

                        # KV 按页 publish：drain 一次即可（内部 while 处理所有凑满页；
                        # extend_decode 已在循环前把整批 hash_ids 追加进 bk）。
                        self._timeline.mark("kv_publish_page_begin")
                        bk.drain_full_pages()
                        self._timeline.mark("kv_publish_page_end")

                        # 构造完成 → wrap 合并帧（本 forward 一帧）
                        self._timeline.mark("wrap_output_for_return_begin")
                        _merged = self.memory_manager.wrap_output_for_return(_merged)
                        self._timeline.mark("wrap_output_for_return_end")
                        if not p.is_intermediate_frame:
                            output_list.append(_merged)

                    pre_text = output.get("text", pre_text)
                    # 锁内把**活动 bk 本体**暴露给中断路径：同进程、且 bk 的一切
                    # 变更（extend_decode/drain）与本快照都在 session_lock 内串行，
                    # 无需克隆。acc_tensor 在 extend_decode 时已 clone/cat 脱离引擎
                    # 缓冲（BUG-14 已在写入点解决），故共享 bk 引用即可。若本 generate
                    # 被抢占、finally 未跑完，cancel_generate 拿锁后直接 flush 它；
                    # flush_residual 幂等（清空 last_hash_ids），finally 再 flush 为 no-op。
                    if not _early_flushed:
                        sc.pending_flush = bk if bk.has_pending() else None

                # 锁外 stream（prefill 角色缓冲，等 finally flush 后 drain）。
                if p.is_prefill_role:
                    _pending_yield_buffer.extend(output_list)
                else:
                    for f in output_list:
                        yield f

                if _trigger_fired_field is not None:
                    try:
                        self.engine.tokenizer_manager.abort_request(rid)
                    except Exception:
                        pass

                if finish_type != "":
                    finish_normally = True
                    if p.is_prefill_role:
                        return
                    if (not p.is_recompute_frame and not p.is_intermediate_frame
                            and _trigger_fired_field is None and not _finish_merged):
                        yield self.memory_manager.wrap_output_for_return({
                            "finish": True, "step": decode_start_step,
                            "extend_len": 0, "prefix_len": decode_start_step})
                if _trigger_fired_field is not None:
                    break

        except SglangBackendException as e:
            if e.status == "error":
                raise RuntimeError(e.data)
            yield self.memory_manager.wrap_output_for_return(e.data)
            return
        except Exception as e:
            logger.info(f"[generate] Exception {e}", exc_info=True)
            raise SglangBackendException(
                "error", {"__backend_msg": "task stoped for exception: " + str(e)})
        finally:
            # ── 残页 early-flush（abort 前，把未 publish 的残页固定到 MM）──
            _need_flush = (
                (not _early_flushed) and finish_normally
                and len(bk.last_hash_ids) > 0
                and (bool(bk.acc_tensor) or p.is_recompute_frame
                     or p.is_intermediate_frame or plan.enable_kv_publish)
            )
            if _need_flush:
                try:
                    with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as sc:
                        bk.flush_residual()
                        sc.pending_flush = None
                        _early_flushed = True
                        if p.is_prefill_role and _pending_yield_buffer:
                            _to = list(_pending_yield_buffer)
                            _pending_yield_buffer.clear()
                            for f in _to:
                                yield f
                except Exception as _e:
                    logger.warning(f"[generate] residual flush failed: {_e}")

            try:
                self.engine.tokenizer_manager.abort_request(rid)
            except Exception:
                pass
            try:
                with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as sc:
                    sc.active_generate_rids.discard(rid)
                    # 注意：**不**在此清 pending_flush。若 generate 未 finish_normally
                    # 就退出（stream 中断/异常），残页仍未 publish，必须把 bk 留在
                    # pending_flush 供 cancel_generate / 下一轮 preprocess flush。
                    # 正常 finish 时上方 early-flush 已把它清成 None。
            except Exception as _e:
                logger.warning(f"[generate] clear active_generate_rids failed: {_e}")

            if p.is_prefill_role and _pending_yield_buffer:
                _to = list(_pending_yield_buffer)
                _pending_yield_buffer.clear()
                for f in _to:
                    yield f

    async def embedding_lookup(self, batch: Dict[str, Tuple[RequestMeta, Dict[str, List[AllocationInfo]]]], batch_rid: str):
        """DynamicBatching 批签名 forward —— 真合批 embedding lookup。

        框架（DynamicBatchingManager）把并发到来的多条请求攒成一批，以
        ``{rid: (meta, input_params)}`` 传入，期望返回 ``{rid: result_dict}``，
        框架按 rid 回填各请求 Future。

        ``batch_rid`` 由框架（``RoleImpl._wrap_batched_forward_with_resource_mgmt``）
        统一构建并传入，本方法用它向引擎申请聚合输出块——引擎据此在 MemoryManager
        的 ``rid_record[batch_rid]`` 下登记聚合块。**本方法不负责释放该聚合块**：框架
        在整批结束后统一调 ``reassign_tmp_cache_refs`` 把它的引用从 batch_rid 转移到
        各成员 gc_rid，保证零拷贝切片输出能存活到下游 copy_output_to_input。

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
        logger.info(f"[embedding_lookup.batch] size={len(batch)} rids={rids}")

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
        
        self._timeline.mark("_embedding_lookup_begin")
        # ── 2. 一次引擎合批调用 ───────────────────────────────────────────
        _t0 = time.monotonic()
        ret_dict = await self.engine.embedding_lookup(
            batch_rid,
            text_list=text_list if text_list else None,
            input_ids_list=input_ids_list if input_ids_list else None,
            aux_info={},
        )
        self._timeline.mark("_embedding_lookup_end")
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
            f"[embedding_lookup.batch] size={len(batch)} "
            f"ids={len(ids_rids)} text={len(text_rids)} "
            f"engine={(_t1 - _t0) * 1000:.2f}ms "
            f"total={(time.monotonic() - _ts_enter) * 1000:.2f}ms"
        )
        return results
