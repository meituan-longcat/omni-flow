# =============================================================================
# sglang_backend.py — SglangBackend 核心推理后端
# =============================================================================
#
# SglangBackend 基于 SGLang 引擎，通过 OmniFlow 图执行框架对外暴露：
#   parse_request → prefix_matching → generate
#
# 请求协议：标准 OpenAI Chat Completions ``messages``。parse_request（见
# omni_flow/compute_flow/preprocess/preprocess.py）按 ``messages[*].content``
# 顺序拆出 (modality, payload) 列表，每项发一帧（不读 history_info / 不做
# 前缀匹配）。``request_step`` 字段表示对历史 context 的截断点：-1/None
# 为 append（默认续写），整数 N 为回滚至 N；显式给出非 -1 时 parse_request
# 会先 yield 一帧 ``{request_step}`` 让 prefix_matching 在做匹配前拿到值。
#
# 不再维护 RoundInfo / Redis 持久化；prefix_matching 读 ``history_info`` 中
# 的 ``history_input_hash_ids`` 长度做 step 匹配，必要时 yield 一帧
# ``{prefix_len, recompute_len, max_new_tokens=0}`` 让 generate 走 recompute
# 重 prefill，否则按帧把数据写进 history_info。``hash_id`` 通过帧字段从
# parse_request 直传 prefix_matching，仅用作非文本模态生成 mock_hash_ids
# 的 base。
#
# 旧请求的取消由 cancel_pre_call 机制驱动：新 GC 进入 register 时框架自动
# cancel 同 session 前序 GC，前序 GC 名下的 generate / prefix_matching 经
# _interrupt_event 退出迭代后，分别调用 cancel_generate / cancel_prefix_matching
# 钩子做善后（abort_request + flush pending_flush）。
#
# 状态分布：
#   - 内存 global_params：
#       history_info/history_input_ids、history_input_hash_ids、history_input_embs
#       kv_cache：按 page 存储，page_id 由 hash_ids 链式计算
#   - 进程内 SglangSessionJobData（session_lock 保护）：
#       pending_flush：上一轮 generate 残余未提交数据
#       active_generate_rid：当前正在 engine 中执行的 rid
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
from dataclasses import dataclass, asdict, fields
from typing import Callable, Dict, Tuple, Type, Any, List, Optional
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
class PendingFlushData:
    """generate decode 阶段已输出但尚未 append_to_global_parameters 的残余数据。
    
    preprocess 在 session lock 内发现此字段非空时，主动将残余数据提交，然后清空。
    这保证了无论 generate 在哪个时刻被中断，preprocess 读到的 global_params 始终
    包含所有已 decode 的 token，从而避免数据丢失。
    """
    # 残余 hash_ids（用于 page_id 链式计算）
    # 注意：前 prefill_hash_prefix_len 个是历史 prefill 的 hash（只用于 page_id 计算，
    # 无需重复写入 history_info，因为 merge_input 已写入）；后面的才是 decode 产生的。
    last_hash_ids: List[int] = None
    # last_hash_ids 中历史 prefill 前缀的长度（decode 产生的 hash 从此偏移开始）
    prefill_hash_prefix_len: int = 0
    # 残余对应的 global_params tensor slice，key -> tensor（只包含 decode 产生的部分）
    global_params_tensor_dict: Optional[Dict[str, Any]] = None
    # 当前最后一个已提交页的 page_id（用于 gen_page_id 链式计算）
    last_page_id: Any = None
    # decode 开始的绝对全局 step（即 prefill_len），tensor 数据从此处写入 history_info
    committed_step: int = 0
    # unmatch_slots 及下一个待使用的 slot 索引
    unmatch_slots: List[Any] = None
    next_unmatch_idx: int = 0
    # generate 分配的 prefix_len（publish_global_params 需要）
    prefix_len: int = 0
    # 本次 generate 所属的 session_id（用于 append/publish 接口调用）
    session_id: str = ""
    # 本次 generate 的 rid（用于 append/publish 接口调用）
    rid: str = ""
    # BUG-KV-NOT-TRANSFERRED FIX (5b 恢复): kv_cache publish 的"有效前缀上界"。
    # PD prefill 角色采样 1 个 token 后，残页 KV slot 含 prefix_residual + sampled_token。
    # 但同 process 的 decode 角色只用 prefix-only hashes 查 prefix_unpad_page_id，
    # 若 prefill 把残页 publish 成 60 hash 的 page_id，decode 用 59 hash 算 page_id 必然 MISS。
    # 该字段为 None 表示无截断；非 None 表示残页 chunk 在该绝对位置截断 page_id 与 end_len。
    # history_info append 不受影响（含 sampled）。R1 跨轮 prefix match 在 query 端用
    # kv_committed_len cap query page_ids（_match_by_step），共同保证 KV/历史对齐。
    kv_cache_publish_end: Optional[int] = None

    def __post_init__(self):
        if self.last_hash_ids is None:
            self.last_hash_ids = []
        if self.unmatch_slots is None:
            self.unmatch_slots = []

    def decode_hash_ids(self) -> List[int]:
        """last_hash_ids 中属于 decode 产生的 hash_ids（去掉历史 prefill 前缀）。"""
        return self.last_hash_ids[self.prefill_hash_prefix_len:]

    def has_pending(self) -> bool:
        return len(self.last_hash_ids) > 0 and self.global_params_tensor_dict is not None


@dataclass
class SglangSessionJobData:
    # generate 写入、preprocess 消费：decode 残余未提交数据
    pending_flush: Optional["PendingFlushData"] = None
    # 当前正在 generate 的 engine request rid（用于 cancel_generate abort）
    active_generate_rid: str = ""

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
        # 首帧输出超时（秒）：async_generate 提交后，若引擎在该时限内一个输出都没
        # 吐出，视为 wedge（如 chunked prefill 反复从 chunk 1 重来、永不 commit、
        # 不进 decode），abort 该 rid 并 fail-fast，避免请求无限挂起（watchdog 关闭
        # 时尤甚）。仅约束「第一个」输出的到达，不限制后续 streaming 的解码节奏，
        # 因此不会误伤正常的慢/长解码。<=0 表示禁用。可经
        # OMNI_FIRST_OUTPUT_TIMEOUT_SEC 调整，默认 300s（覆盖最坏情况的长 prefill）。
        self._first_output_timeout: float = float(
            os.environ.get("OMNI_FIRST_OUTPUT_TIMEOUT_SEC", "300")
        )
        # Redis TTL 常量（秒）
        self._ROUND_INFO_TTL: int = 86400        # history round info：24 小时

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

    def _alloc_gp_pages_or_raise(
        self,
        name: str,
        paged_hash_ids,
        alloc_num: int,
        last_page_need_copy: bool,
        req_id: str,
        session_id=None,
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

    def _flush_pending_decode(self, session_cache_info: "SglangSessionJobData", caller: str = "") -> None:
        """将 session_cache_info.pending_flush 中的残余数据提交，然后清空。

        必须在 get_session_lock 持锁期间调用，保证与 generate 写入互斥。

        Args:
            session_cache_info: 当前 session 的持久化状态，从 get_session_lock 获得。
            caller: 调用方标识，仅用于日志。
        """
        pf = session_cache_info.pending_flush
        if pf is None or not pf.has_pending():
            return

        page_size = self.server_args.page_size
        last_hash_ids = list(pf.last_hash_ids)
        last_page_id = pf.last_page_id
        next_unmatch_idx = pf.next_unmatch_idx
        # BUG-19 FIX: last_hash_ids 前 prefill_hash_prefix_len 个是历史 prefill 的 hash
        # （只用于 page_id 链式计算，对应 tensor 已由 merge_input 写入 history_info，
        # 无需重复写）。decode 产生的 tensor 从 committed_step 开始写入 history_info。
        # hash_pos 追踪当前在 last_hash_ids 中的绝对位置（含 prefix）；
        # tensor_flushed 追踪已写入 global_params_tensor_dict 的行数（仅 decode 部分）。
        hash_pos = 0
        tensor_flushed = 0
        prefill_prefix = pf.prefill_hash_prefix_len  # 历史 prefill 前缀长度
        total = len(last_hash_ids)

        logger.info(
            f"[{caller}] _flush_pending_decode: flushing {total} hash_ids "
            f"(prefill_prefix={prefill_prefix}, decode_count={total - prefill_prefix}) "
            f"from pending_flush (rid={pf.rid}, committed_step={pf.committed_step})"
        )

        # BUG-28 FIX: 循环条件去掉对 global_params_tensor_dict 的依赖。
        # recompute-only 路径（max_new_tokens=0）不累积 decode tensor，
        # global_params_tensor_dict 为空，但仍然需要把"纯历史前缀 hash"对应的
        # page_id publish 到 kv_cache（否则后续 extend 帧做 prefix match 必然 MISS）。
        # tensor 写入由内层 if decode_count_in_chunk > 0 and pf.global_params_tensor_dict
        # 保护——recompute-only 下 decode_count_in_chunk=0（全属 prefill prefix），
        # 原本就不写 history_info；空 tensor_dict 也不写。
        while len(last_hash_ids) > 0:
            chunk_len = min(len(last_hash_ids), page_size)
            chunk_hash_ids = last_hash_ids[:chunk_len]
            page_id = gen_page_id(last_page_id, chunk_hash_ids)

            # 计算本 chunk 中属于 decode 的部分（需要写 tensor）
            # hash_pos 是当前 chunk 在 last_hash_ids 中的起始位置（绝对，含 prefix）
            # decode 部分从 max(hash_pos, prefill_prefix) 到 hash_pos + chunk_len
            decode_start_in_chunk = max(0, prefill_prefix - hash_pos)
            decode_end_in_chunk = chunk_len  # chunk 内 decode 部分的结束位置（相对）
            decode_count_in_chunk = max(0, decode_end_in_chunk - decode_start_in_chunk)

            # BUG-2 FIX: 颠倒 (history_info append) 与 (kv_cache publish) 顺序。
            # 不变量：decode 端把 `len(history_hash_ids) == prefill_len` 当作进入快路径
            # 的条件（sglang_backend.py:783）。一旦 history_info.end_len 抬升到 N，decode
            # 会立刻按 prefill_len=N 去 match kv_cache 的相应 page。如果 history_info 先
            # 抬升而 kv_cache 该页还没 publish，decode 会拿到空槽 / 上轮残留 → 模型读到
            # 错位 KV 输出乱码（doc Bug #2 "KV 实际只到 379、token 185 被重新采样"）。
            #
            # 颠倒后：decode 看到 history_info.end_len = N 时，kv_cache 必然已 publish
            # 到 ≥ N，安全。

            # ───── (A) 先 publish kv_cache ─────
            # BUG-1 FIX: unmatch_slots 耗尽时补充分配新 slot，确保 publish 不被跳过
            if next_unmatch_idx >= len(pf.unmatch_slots):
                _, extra_slots = self._alloc_gp_pages_or_raise(
                    "kv_cache",
                    [],
                    alloc_num=1,
                    last_page_need_copy=False,
                    req_id=pf.rid,
                    session_id=pf.session_id,
                )
                if extra_slots:
                    pf.unmatch_slots.extend(extra_slots)
                else:
                    logger.warning(
                        f"[{caller}] _flush_pending_decode: alloc extra slot failed, "
                        f"skipping publish for page_id={page_id} (kv_cache may miss page)"
                    )
            if next_unmatch_idx < len(pf.unmatch_slots):
                # BUG-29 FIX: publish 的 start_len / end_len 必须反映**本 chunk**
                # 在 session 中的绝对位置——kv_cache 的 session_info 按 page 切分，
                # update_session_pages 校验 `end_len <= start_len + len(page_ids)*page_size`。
                #
                # 本 chunk 在 session 的绝对起点 = session_offset_base + hash_pos
                #   其中 session_offset_base = pf.committed_step - pf.prefill_hash_prefix_len
                #   （last_hash_ids[0] 对应 session[session_offset_base]）
                session_offset_base = pf.committed_step - pf.prefill_hash_prefix_len
                chunk_session_start = session_offset_base + hash_pos
                chunk_session_end = chunk_session_start + chunk_len
                # BUG-KV-NOT-TRANSFERRED FIX (5b 恢复): prefill 角色采样 token 与
                # prefix 残页同 chunk 时，KV publish 截断到 prefill_len 以排除 sampled，
                # 让同 process 的 decode 角色用 prefix-only hashes 算出的
                # prefix_unpad_page_id 命中此 slot。R1 跨轮 prefix match 由 _match_by_step
                # 在 query 端 cap page_ids 对齐到 kv_committed_len。
                kv_pub_len = chunk_len
                if pf.kv_cache_publish_end is not None:
                    kv_pub_len = max(0, min(chunk_len, pf.kv_cache_publish_end - chunk_session_start))
                if kv_pub_len > 0:
                    kv_chunk_hash_ids = chunk_hash_ids[:kv_pub_len]
                    kv_page_id = (
                        page_id if kv_pub_len == chunk_len
                        else gen_page_id(last_page_id, kv_chunk_hash_ids)
                    )
                    self.memory_manager.publish_global_params(
                        "kv_cache", pf.session_id, pf.rid,
                        [kv_page_id],
                        [pf.unmatch_slots[next_unmatch_idx]],
                        prefix_len=chunk_session_start,
                        end_len=chunk_session_start + kv_pub_len,
                    )
                next_unmatch_idx += 1

            # ───── (B) 再 append history_info ─────
            if decode_count_in_chunk > 0 and pf.global_params_tensor_dict:
                chunk_global_dict = {
                    k: v[tensor_flushed: tensor_flushed + decode_count_in_chunk]
                    for k, v in pf.global_params_tensor_dict.items()
                }
                # decode tensor 写入到 committed_step + tensor_flushed 的绝对位置
                chunk_start_idx = pf.committed_step + tensor_flushed
                self.memory_manager.append_to_global_parameters(
                    "history_info", pf.session_id, pf.rid,
                    chunk_global_dict,
                    start_idx=chunk_start_idx,
                )
                tensor_flushed += decode_count_in_chunk
            # else: 本 chunk 全部是 prefill 前缀 hash（无需写 tensor），或 recompute-only
            # 路径无 tensor 数据（history_info 已有完整历史，无需重复写）。

            hash_pos += chunk_len
            last_hash_ids = last_hash_ids[chunk_len:]
            last_page_id = page_id

        # flush 完成后清空，防止重复提交
        session_cache_info.pending_flush = None

    def cancel_generate(self, session_id: str, rid: str) -> None:
        """``generate`` 被 cancel 时的善后钩子（框架自动调用）。

        触发时机
        --------
        新 GC 启动时若 ``cancel_pre_call=True``，框架会对所有前序同 session GC
        发出 cancel sentinel；前序 GC 名下还在跑的接口请求会经 GC cleaner →
        ``_interrupt_event`` set → ``_next_or_interrupt`` 退出迭代后调用本钩子
        一次。本钩子在 ``session_lock`` 内：

        1. abort 当前 engine request（通过 ``active_generate_rid``）；
        2. flush ``pending_flush`` 中的残余数据，确保历史 token 完整提交。

        随后锁外轮询 ``active_generate_rid``，等待旧 generate 的 finally 彻底
        跑完（清 active_generate_rid + 写完末尾 pending_flush），避免新一轮
        preprocess 读到中间态的 history_info。
        """
        with self.get_session_lock(
            session_id=session_id, job_name="generate", cls=SglangSessionJobData
        ) as session_cache_info:
            _pf = session_cache_info.pending_flush
            logger.debug(
                f"[DEBUG-REQ3][cancel_generate.enter] session={session_id} rid={rid} "
                f"active_generate_rid={session_cache_info.active_generate_rid} "
                f"pending_flush_has_pending={_pf.has_pending() if _pf is not None else None}"
            )
            # ── 1. Abort 当前正在 generate 的 engine request ──────────────
            old_rid = session_cache_info.active_generate_rid
            if old_rid:
                logger.info(
                    f"[cancel_generate] session={session_id} rid={rid} "
                    f"aborting old generate rid={old_rid}"
                )
                try:
                    self.engine.tokenizer_manager.abort_request(old_rid)
                except Exception as _e:
                    logger.warning(
                        f"[cancel_generate] abort_request({old_rid}) raised: {_e}; "
                        f"waiting briefly to reduce concurrent write risk to history_info"
                    )
                    # abort 失败时稍作等待，减少旧 generate 与新请求并发写
                    # history_info 的概率（无法彻底消除，但可大幅降低）
                    time.sleep(0.05)

            # ── 2. Flush 残余未提交数据 ────────────────────────────────────
            self._flush_pending_decode(session_cache_info, caller="cancel_generate")

        # ── 3. 等待旧 generate 的 finally 彻底完成 ──────────────────────────
        # abort_request 只是通知 engine 中止，旧 generate 的 finally 会跑
        # early-flush + 清 active_generate_rid。这些在本钩子释放锁之后才执行。
        # 锁外轮询 active_generate_rid，直到它被 generate finally 清空，
        # 避免新一轮 preprocess 在 history_info 处于中间态时读到不完整的数据。
        # 轮询上限 2s，避免 generate finally 永久卡住时本钩子跟着卡死。
        if old_rid:
            _wait_deadline = time.monotonic() + 2.0
            while time.monotonic() < _wait_deadline:
                with self.get_session_lock(
                    session_id=session_id, job_name="generate",
                    cls=SglangSessionJobData,
                ) as _sc:
                    _active = _sc.active_generate_rid
                if _active == "" or _active != old_rid:
                    # generate finally 已清空 active_generate_rid
                    # （或被另一个 rid 覆盖——说明旧 generate 已退出）
                    break
                time.sleep(0.005)
            else:
                logger.warning(
                    f"[cancel_generate] session={session_id} rid={rid} "
                    f"timed out waiting for old generate rid={old_rid} finally to complete"
                )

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

    async def _generate_no_cache(
        self, meta: "RequestMeta", input_params: Dict[str, Any],
        sampling_params: Dict[str, Any], input_extra_infos: Dict[str, Any],
    ):
        """无 kv_cache / 无 history_info 的极简 generate 路径。

        不读 history_info、不申请 MM kv_cache slot、不做 pending_flush /
        page publish —— sglang 自管 KV。真实 prompt token ids 从
        ``input_params["input_ids"]`` 或 ``["text_ids"]`` 直接喂 engine，
        流式 yield ``{output_text, output_tokens, step, [finish]}`` 帧。

        ``dp_room`` / ``is_prefill_role`` / ``max_new_tokens`` 在本方法内自行
        从 ``meta`` / ``input_params`` 派生（调用方只需把已解析好的
        ``sampling_params`` / ``input_extra_infos`` 传进来）。
        """
        session_id = meta.session_id
        rid = meta.rid
        dp_room = meta.dp_room
        is_prefill_role = (
            self.name == "llm_prefill"
            or meta.config_from_graph.get("as_llm_prefill", False)
        )
        max_new_tokens = int(input_params.get("max_new_tokens", 0) or 0)
        # prefill 角色只采样 1 个首 token；否则按业务 max_new_tokens（0 也至少 1，
        # 让 engine 走完一帧）。
        if is_prefill_role:
            sampling_params["max_new_tokens"] = 1
        else:
            sampling_params["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 1

        input_ids = self._coerce_token_ids(
            input_params.get("input_ids")
            if input_params.get("input_ids") is not None
            else input_params.get("text_ids")
        )
        if not input_ids:
            raise SglangBackendException(
                "error",
                {
                    "task_abort": True,
                    "__backend_msg": (
                        "_generate_no_cache: no real input_ids/text_ids in "
                        f"input_params (keys={list(input_params.keys())})"
                    ),
                },
            )

        prefill_len = len(input_ids)
        step = prefill_len
        finish_normally = False
        try:
            with self.get_session_lock(
                session_id, job_name="generate", cls=SglangSessionJobData
            ) as session_cache_info:
                session_cache_info.active_generate_rid = rid

            async_gen = await self.engine.async_generate(
                input_ids=input_ids,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                stream=self.stream,
                rid=rid,
                data_parallel_rank=dp_room,
            )

            pre_text = ""
            async for output in async_gen:
                finish_reason_type = ""
                finish_reason_msg = ""
                if output["meta_info"]["finish_reason"] is not None:
                    finish_reason_type = output["meta_info"]["finish_reason"]["type"]
                    finish_reason_msg = output["meta_info"]["finish_reason"].get("message", "")
                if finish_reason_type == "abort" and finish_reason_msg.startswith(
                    "[REQUEST_CACHE_ERROR]"
                ):
                    raise SglangBackendException(
                        "error",
                        {"step": step, "task_abort": True,
                         "__backend_msg": "task round changed or abort"},
                    )

                completion_tokens = output["meta_info"]["completion_tokens"]
                output_ids = output.get("output_ids", [])
                output_start = step - prefill_len
                output_len = completion_tokens - output_start
                for output_idx in range(output_len):
                    step += 1
                    output_dict = {
                        "output_text": output["text"][len(pre_text):] if output_idx == 0 else "",
                        "output_tokens": output_ids[output_idx: output_idx + 1],
                        "step": step,
                    }
                    _is_last = (
                        finish_reason_type != "" and output_idx == output_len - 1
                    )
                    if _is_last and not is_prefill_role:
                        output_dict["finish"] = True
                        output_dict["extend_len"] = 1 if max_new_tokens >= 1 else 0
                        output_dict["prefix_len"] = step - output_dict["extend_len"]
                    yield self.memory_manager.wrap_output_for_return(output_dict)
                pre_text = output.get("text", pre_text)

                if finish_reason_type != "":
                    finish_normally = True
                    if is_prefill_role:
                        return
                    # 若终止 callback 不带 token（output_len==0），单独补一帧 finish。
                    if output_len == 0:
                        yield self.memory_manager.wrap_output_for_return({
                            "finish": True,
                            "step": step,
                            "extend_len": 0,
                            "prefix_len": step,
                        })
        except SglangBackendException as e:
            if e.status == "error":
                logger.info(f"[_generate_no_cache] SglangBackendException: {session_id} {e.data}")
                raise RuntimeError(e.data)
            yield self.memory_manager.wrap_output_for_return(e.data)
            return
        except Exception as e:
            logger.info(f"[_generate_no_cache] Exception {e}", exc_info=True)
            raise SglangBackendException(
                "error",
                {"__backend_msg": "task stoped for exception: " + str(e)},
            )
        finally:
            try:
                self.engine.tokenizer_manager.abort_request(rid)
            except Exception:
                pass
            try:
                with self.get_session_lock(
                    session_id, job_name="generate", cls=SglangSessionJobData
                ) as _sc:
                    if _sc.active_generate_rid == rid:
                        _sc.active_generate_rid = ""
            except Exception as _e:
                logger.warning(f"[_generate_no_cache] clear active_generate_rid failed: {_e}")
            logger.debug(
                f"[_generate_no_cache] session={session_id} rid={rid} "
                f"finish_normally={finish_normally} final_step={step}"
            )

    @staticmethod
    def _alloc_kv_slots_from_ids(
        memory_manager, *, session_id: str, rid: str, page_size: int,
        hash_ids: List[int], max_new_tokens: int = 0,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
        """L2 专用：以请求自身 ``hash_ids``（= 全量 input_ids）为 page_id 源，做
        全局 KV pool 的前缀 match + alloc。``prefix_len=0``（无历史前缀，整段都是
        本请求 extend），复用与 diffusion ``_alloc_kv_slots`` 相同的两段式 dance。

        返回 ``(slots, all_full_paged_hash_ids, new_pairs)``：
          slots               —— 传给 sglang OmniPagedTokenToKVPoolAllocator。
          all_full_paged_hash_ids —— 整页 page_id（前 len(match) 个已命中复用）。
          new_pairs           —— 本次新分配的 (page_id, slot)，compute 完需 publish。
        """
        prefill_len = len(hash_ids)
        prefill_full_page_count = prefill_len // page_size
        full_hash_ids = hash_ids[: prefill_full_page_count * page_size]
        all_full_paged_hash_ids = gen_page_ids(full_hash_ids, page_size)
        total_slots_len = math.ceil((prefill_len + max_new_tokens) / page_size)
        has_prefill_remainder = (prefill_len % page_size) != 0
        new_pairs: List[Tuple[int, int]] = []

        # Phase 1: 纯匹配整页（命中即跨请求/跨 role 复用）。
        if all_full_paged_hash_ids:
            match_slots, unmatch_slots = memory_manager.alloc_global_params_by_page_ids(
                "kv_cache", all_full_paged_hash_ids, alloc_num=0,
                last_page_need_copy=has_prefill_remainder,
                req_id=rid, session_id=session_id,
            )
        else:
            match_slots, unmatch_slots = [], []
        phase1_new_page_ids = all_full_paged_hash_ids[
            len(match_slots): len(match_slots) + len(unmatch_slots)
        ]
        new_pairs.extend(zip(phase1_new_page_ids, unmatch_slots))

        # Phase 2: 残页 copy slot + 为 decode 补分配。prefix_len=0 → 无 prefix 残页，
        # 残页仅可能来自 prefill 尾部不满整页，交给 decode 循环凑页时 publish。
        extra_alloc_num = max(
            0, total_slots_len - len(match_slots) - len(unmatch_slots)
        )
        if extra_alloc_num > 0:
            match_slots2, unmatch_slots2 = memory_manager.alloc_global_params_by_page_ids(
                "kv_cache", [], alloc_num=extra_alloc_num,
                last_page_need_copy=False, req_id=rid, session_id=session_id,
            )
            unmatch_slots = unmatch_slots + unmatch_slots2
        slots = match_slots + unmatch_slots
        return slots, all_full_paged_hash_ids, new_pairs

    async def _generate_kv_only(
        self, meta: "RequestMeta", input_params: Dict[str, Any],
        sampling_params: Dict[str, Any], input_extra_infos: Dict[str, Any],
    ):
        """L2 (有 kv_cache、无 history_info) 的 generate 路径。

        与 L3 的区别：hash 源是**请求自身全量 input_ids**（非 history hash 链），
        prefix_len=0 / extend_len=prefill_len；只 publish KV（跨请求/跨 role 复用 +
        PD 传输），**不** append_to_global_parameters("history_info")。

        复用 ``_alloc_kv_slots_from_ids`` 做 match+alloc、``_flush_pending_decode``
        做按页 publish（global_params_tensor_dict 置空 → history append 天然跳过）。
        """
        session_id = meta.session_id
        rid = meta.rid
        dp_room = meta.dp_room
        page_size = self.server_args.page_size
        cur_time = time.time()
        is_prefill_role = (
            self.name == "llm_prefill"
            or meta.config_from_graph.get("as_llm_prefill", False)
        )
        max_new_tokens = int(input_params.get("max_new_tokens", 0) or 0)
        if is_prefill_role:
            sampling_params["max_new_tokens"] = 1
        else:
            sampling_params["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 1

        input_ids = self._coerce_token_ids(
            input_params.get("input_ids")
            if input_params.get("input_ids") is not None
            else input_params.get("text_ids")
        )
        if not input_ids:
            raise SglangBackendException(
                "error",
                {"task_abort": True,
                 "__backend_msg": (
                     "_generate_kv_only: no real input_ids/text_ids in "
                     f"input_params (keys={list(input_params.keys())})")},
            )
        prefill_len = len(input_ids)
        prefix_len = 0
        extend_len = prefill_len

        # ── KV slot 前缀 match + alloc（hash 源 = input_ids）───────────────
        slots, all_full_paged_hash_ids, _new_pairs = self._alloc_kv_slots_from_ids(
            self.memory_manager,
            session_id=session_id, rid=rid, page_size=page_size,
            hash_ids=input_ids, max_new_tokens=max_new_tokens,
        )
        # 已命中的整页数 = 全整页数 - phase1 新分配页数（_alloc_kv_slots_from_ids
        # 返回的 slots = match_slots(前缀命中) + unmatch_slots，_new_pairs 仅含 phase1
        # 未命中整页）。命中整页登记进 session，供 _flush_pending_decode 残页 publish
        # 的 start_len>0 校验（与 L3 line ~1509 同理）。
        _n_new = len(_new_pairs)
        _n_matched_full = max(0, len(all_full_paged_hash_ids) - _n_new)
        if _n_matched_full > 0:
            self.memory_manager.publish_global_params(
                "kv_cache", session_id, rid,
                all_full_paged_hash_ids[:_n_matched_full],
                slots[:_n_matched_full],
                prefix_len=0,
                end_len=_n_matched_full * page_size,
            )

        input_extra_infos["omni_flow"] = {
            "session_id": session_id,
            "prefix_len": prefix_len,
            "extend_len": extend_len,
            "prefill_len": prefill_len,
            "max_new_tokens": max_new_tokens,
            "slots": slots,
            "page_ids": all_full_paged_hash_ids,
            "req_time": cur_time,
        }

        # decode 残页/整页 publish 用的 pending 状态（无 history tensor）。
        # last_hash_ids 从"最后一个已命中整页之后"开始，decode 产生的 hash 追加其后。
        last_hash_ids = list(input_ids[_n_matched_full * page_size:])
        last_page_id = (
            all_full_paged_hash_ids[_n_matched_full - 1]
            if _n_matched_full > 0 else None
        )
        # unmatch_slots = slots 中命中整页之后的部分（含残页 copy slot + decode slot）
        unmatch_slots = list(slots[_n_matched_full:])

        step = prefill_len
        finish_normally = False
        try:
            with self.get_session_lock(
                session_id, job_name="generate", cls=SglangSessionJobData
            ) as session_cache_info:
                session_cache_info.active_generate_rid = rid

            async_gen = await self.engine.async_generate(
                input_ids=input_ids,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                stream=self.stream,
                rid=rid,
                data_parallel_rank=dp_room,
            )

            pre_text = ""
            async for output in async_gen:
                finish_reason_type = ""
                finish_reason_msg = ""
                if output["meta_info"]["finish_reason"] is not None:
                    finish_reason_type = output["meta_info"]["finish_reason"]["type"]
                    finish_reason_msg = output["meta_info"]["finish_reason"].get("message", "")
                if finish_reason_type == "abort" and finish_reason_msg.startswith(
                    "[REQUEST_CACHE_ERROR]"
                ):
                    raise SglangBackendException(
                        "error",
                        {"step": step, "task_abort": True,
                         "__backend_msg": "task round changed or abort"},
                    )
                completion_tokens = output["meta_info"]["completion_tokens"]
                output_ids = output.get("output_ids", [])
                output_start = step - prefill_len
                output_len = completion_tokens - output_start
                # 累积 decode 产生的 token id 作为 KV page_id 链的后续 hash。
                for output_idx in range(output_len):
                    step += 1
                    tok = int(output_ids[output_idx])
                    last_hash_ids.append(tok & 0x7FFFFFFF)
                    output_dict = {
                        "output_text": output["text"][len(pre_text):] if output_idx == 0 else "",
                        "output_tokens": output_ids[output_idx: output_idx + 1],
                        "step": step,
                    }
                    _is_last = (
                        finish_reason_type != "" and output_idx == output_len - 1
                    )
                    if _is_last and not is_prefill_role:
                        output_dict["finish"] = True
                        output_dict["extend_len"] = 1 if max_new_tokens >= 1 else 0
                        output_dict["prefix_len"] = step - output_dict["extend_len"]
                    yield self.memory_manager.wrap_output_for_return(output_dict)
                pre_text = output.get("text", pre_text)

                if finish_reason_type != "":
                    finish_normally = True
                    if is_prefill_role:
                        return
                    if output_len == 0:
                        yield self.memory_manager.wrap_output_for_return({
                            "finish": True, "step": step,
                            "extend_len": 0, "prefix_len": step,
                        })
        except SglangBackendException as e:
            if e.status == "error":
                logger.info(f"[_generate_kv_only] SglangBackendException: {session_id} {e.data}")
                raise RuntimeError(e.data)
            yield self.memory_manager.wrap_output_for_return(e.data)
            return
        except Exception as e:
            logger.info(f"[_generate_kv_only] Exception {e}", exc_info=True)
            raise SglangBackendException(
                "error",
                {"__backend_msg": "task stoped for exception: " + str(e)},
            )
        finally:
            # ── 按页 publish KV（无 history append）───────────────────────
            # 复用 _flush_pending_decode：global_params_tensor_dict 置空 →
            # 内部 (B) history append 分支天然跳过，只跑 (A) kv publish。
            # committed_step / prefill_hash_prefix_len 设为 0：last_hash_ids[0]
            # 对应 session 绝对位置 _n_matched_full*page_size（= session_offset_base）。
            try:
                if finish_normally and len(last_hash_ids) > 0:
                    with self.get_session_lock(
                        session_id, job_name="generate", cls=SglangSessionJobData
                    ) as _sc:
                        _sc.pending_flush = PendingFlushData(
                            last_hash_ids=list(last_hash_ids),
                            prefill_hash_prefix_len=len(last_hash_ids),
                            global_params_tensor_dict={},  # 无 history tensor
                            last_page_id=last_page_id,
                            committed_step=(
                                _n_matched_full * page_size + len(last_hash_ids)
                            ),
                            unmatch_slots=list(unmatch_slots),
                            next_unmatch_idx=0,
                            prefix_len=prefix_len,
                            session_id=session_id,
                            rid=rid,
                            kv_cache_publish_end=(prefill_len if is_prefill_role else None),
                        )
                        self._flush_pending_decode(_sc, caller=f"kv_only-{rid}")
            except Exception as _fe:
                logger.warning(f"[_generate_kv_only] KV flush failed: {_fe}", exc_info=True)
            try:
                self.engine.tokenizer_manager.abort_request(rid)
            except Exception:
                pass
            try:
                with self.get_session_lock(
                    session_id, job_name="generate", cls=SglangSessionJobData
                ) as _sc:
                    if _sc.active_generate_rid == rid:
                        _sc.active_generate_rid = ""
            except Exception as _e:
                logger.warning(f"[_generate_kv_only] clear active_generate_rid failed: {_e}")
            logger.debug(
                f"[_generate_kv_only] session={session_id} rid={rid} "
                f"finish_normally={finish_normally} final_step={step}"
            )

    async def generate(self, meta:RequestMeta, input_params :Dict[str, List[AllocationInfo]]):
        input_params = self.memory_manager.get_real_tensor(input_params)
        session_id = meta.session_id
        rid = meta.rid
        dp_room = meta.dp_room
        sampling_params = None
        input_extra_infos = None
        cur_time = time.time()
        logger.debug(
            f"[DEBUG-REQ3][generate.enter] session={session_id} rid={rid} "
            f"input_params_keys={list(input_params.keys())} "
            f"prefix_len={input_params.get('prefix_len')} "
            f"extend_len={input_params.get('extend_len')} "
            f"recompute_len={input_params.get('recompute_len')} "
            f"hash_id={input_params.get('hash_id')} "
            f"max_new_tokens_in_params={input_params.get('max_new_tokens')} "
        )

        if "sampling_params" in input_params:
            sampling_params = json.loads(input_params["sampling_params"])
        if "input_extra_infos" in input_params:
            input_extra_infos = json.loads(input_params["input_extra_infos"])

        if sampling_params is None:
            sampling_params = {}
        if input_extra_infos is None:
            input_extra_infos = {}

        if "max_new_tokens" not in input_params:
            if "max_new_tokens" in sampling_params:
                input_params["max_new_tokens"] = sampling_params["max_new_tokens"]
            else:
                input_params["max_new_tokens"] = 0

        # ── 按 cache_level 分流 ────────────────────────────────────────────
        # L1 (无 kv、无 history): sglang 自管 KV，全量 input_ids 直喂，零 MM 调用。
        # L2 (有 kv、无 history): 从 input_ids 算 page_id 做全局 KV pool 前缀
        #     match/alloc + publish KV，但不落 history_info。
        # L3 (有 kv、有 history): 现有全路径（读 history → alloc/publish KV +
        #     append history），不变，走下方主体。
        # 这里 sampling_params / input_extra_infos / max_new_tokens 已就绪。
        if self._cache_level == 1:
            async for _frame in self._generate_no_cache(
                meta, input_params, sampling_params, input_extra_infos,
            ):
                yield _frame
            return
        if self._cache_level == 2:
            async for _frame in self._generate_kv_only(
                meta, input_params, sampling_params, input_extra_infos,
            ):
                yield _frame
            return

        # recompute 帧只带 ``{prefix_len, recompute_len}``（见 preprocess
        # prefix_matching：recompute_len>0 时单独 yield，汇总帧绝不带它）。它的
        # ``recompute_len`` 即"要重 prefill 的长度"，语义上就是本帧的 extend_len。
        # 旧版靠图侧 ``input_name_map={"recompute_len": "extend_len"}`` 改名，现统一
        # 在此用 recompute_len 兜底初始化 extend_len，图侧不再需要该映射。
        if "extend_len" not in input_params:
            input_params["extend_len"] = input_params.get("recompute_len", 0)

        # ── 帧类型识别 ─────────────────────────────────────────────────────────
        # 三类语义不同的入帧（对应 graph.py / graph_pd.py 的 or-group）：
        #
        # 1) prefill 帧（PD 图独有，self.name == "llm_prefill"）
        #    入参：[hash_id, prefix_len, extend_len, sampling_params, input_extra_infos]
        #    语义：只做 prefill，把 KV cache 写好；用 sampling_params.max_new_tokens=1
        #          让 engine 走完一帧 prefill+sampling，输出帧带 prefill_step 让下游
        #          llm.generate 接力 decode。需要正常累积 hash + yield 输出帧。
        #
        # 2) recompute 帧（prefix_matching yield 的 recompute_len>0 + max_new_tokens=0 帧）
        #    入参：[prefix_len, recompute_len]。extend_len 在本函数顶部由
        #          recompute_len 兜底初始化（所以 extend_len>0）；max_new_tokens 由
        #          sampling_params / input_params 解析后为 0。
        #    语义：仅重建 KV cache 不产 token；用户 token 流来自后续 extend 帧。
        #          引擎在 max_new_tokens=0 时仍会产出 1 个假 token，必须从 hash
        #          累积/输出帧中剔除，否则 finally early-flush publish 的 page_id
        #          与后续 extend 帧的 prefix_unpad_page_id 不一致 → KV miss/乱码。
        #
        # 3) 普通帧（extend / decode-only）
        #    max_new_tokens > 0，按 sampling_params 正常生成。
        prefix_len = input_params["prefix_len"]
        extend_len = input_params["extend_len"]
        _is_prefill_role = self.name == "llm_prefill" or meta.config_from_graph.get("as_llm_prefill", False)
        if _is_prefill_role:
            # PD 图：prefill 角色现在显式吃 max_new_tokens（图里通过
            # llm_prefill.generate.inputs_or 传进来），sampling 仍固定为 1，
            # 用于在 prefill 阶段把 KV cache 写好并产出 "首 token"，剩余的
            # max_new_tokens - 1 由下游 decode（llm.generate）接力。
            # 注：前一版 PR 这里硬编码 max_new_tokens=0，现已升级为读取入参。
            max_new_tokens = input_params.get("max_new_tokens", 0)
            sampling_params["max_new_tokens"] = 1
        else:
            max_new_tokens = input_params["max_new_tokens"]
            sampling_params["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 1

        # recompute 帧判定：preprocess 的 prefix_matching 只在 recompute_len>0 时
        # 单独 yield 一帧 ``{prefix_len, recompute_len}``，汇总帧 / 主帧 / 多模态
        # 中间帧 / PD decode 主帧都**不带** recompute_len（见
        # preprocess.py:1700 注释）。因此"是否存在 recompute_len"即是 recompute
        # 帧的精确签名，无需再叠 sampling_params/only_prefill/need_decode 三标记。
        #
        # 历史（旧判据踩过的坑，留作回归记录）：
        # - ``max_new_tokens==0 and extend_len>0`` 误伤 hunyuan modality 中间帧。
        # - ``hash_id not in input_params`` 误伤 deepseek 主帧（也无 hash_id）。
        # - ``need_decode not in input_params`` 误伤 PD decode 主帧。
        # - ``sampling_params not in input_params`` 误伤 auto_dit 的 only_prefill /
        #   need_decode 帧（都不带 sampling_params）。
        _is_recompute_frame = "recompute_len" in input_params
        _suppress_fake_token = _is_recompute_frame

        # BUG-46 FIX: 中间帧判定（多模态 modality fanout 下 preprocess yield
        # 的非末尾 run）——既要真做 prefill 写 KV（所以不能 suppress fake
        # token，与 _is_recompute_frame 互斥），也不能让 sglang force-yield
        # 的"假 token"和 finish 信号流到 entry，否则 graph_call 会被 entry
        # 提前关闭（system_finish 注入）/ 用户看到无意义的 [128037] token。
        # 业务侧用 max_new_tokens==0 表达"我不需要采样"，正好用来识别中间帧:
        #   - hunyuan text/image run（中间）: max_new_tokens=0 → True ✓
        #   - hunyuan 末 text run: max_new_tokens=16 → False ✓
        #   - deepseek 主帧: max_new_tokens=16 → False ✓
        #   - PD prefill 角色（max_new_tokens 来自图层入参,通常>0）: False（prefill
        #     角色本就要 yield 1 个首 token,line 1374 已 return 提前结束）
        _is_intermediate_frame = (
            max_new_tokens == 0
            and extend_len > 0
            and not _is_recompute_frame
            and not _is_prefill_role
        )

        prefill_len = prefix_len + extend_len
        page_size = self.server_args.page_size
        logger.debug(
            f"[DEBUG-REQ3][generate.post_parse] session={session_id} rid={rid} "
            f"role={self.name} prefix_len={prefix_len} extend_len={extend_len} "
            f"prefill_len={prefill_len} max_new_tokens={max_new_tokens} "
            f"sampling_params.max_new_tokens={sampling_params.get('max_new_tokens')} "
            f"page_size={page_size} is_prefill_role={_is_prefill_role} "
            f"is_recompute_frame={_is_recompute_frame}"
        )

        # ── 1. 读取历史 hash_ids，计算各阶段 page_ids ─────────────────────
        history_hash_ids = self.memory_manager.get_global_params(
            "history_info",
            sub_names_list=[[self.history_input_hash_ids_key]],
            session_id=session_id,
            req_id=rid,
            end_len=prefill_len,
            tolist=True,
        )
        # BUG-27 DIAG: 打印刚读回来的 history_hash_ids 的首尾，便于对比
        # recompute/extend 两帧看到的同一段前缀是否一致。
        try:
            _hh = history_hash_ids if isinstance(history_hash_ids, list) else list(history_hash_ids or [])
            _hh_len = len(_hh)
            logger.debug(
                f"[DEBUG-REQ3][generate.read_history_hash_ids] session={session_id} rid={rid} "
                f"role={self.name} prefill_len={prefill_len} actual_len={_hh_len} "
                f"head5={_hh[:5]} tail5={_hh[max(0,_hh_len-5):]} "
                f"zero_count_in_prefix={sum(1 for x in _hh if x == 0)}"
            )
        except Exception as _e:
            logger.warning(f"[DEBUG-REQ3] read_history_hash_ids log failed: {_e}")

        if len(history_hash_ids) != prefill_len:
            # history_info 中实际数据与期望 prefill_len 不符。两种方向区别处理：
            #
            #   * len > prefill_len（多写）：history 里数据比期望多，截断到 prefill_len
            #     是良性防御——前 prefill_len 个 hash 仍然是正确前缀，KV 复用有效。
            #
            #   * len < prefill_len（短读）：这是 BUG-15 当年“降级全量 prefill”兜底的
            #     场景，但实测该兜底会把引擎拖死：短读多由上游 history_info 被误判下线
            #     清理 / 残页 flush 未完成造成，此时 request_cache 里的预计算 embedding
            #     （history_input_embs/ids/hash_ids，enable_request_cache=2）与回退后的
            #     prefix_len=0/prefill_len=len 形成不一致态。喂进 sglang 后 chunked
            #     prefill 每轮都从 chunk 1 重新 prefill（#cached-token:0）、永不 commit、
            #     不进 decode，`async for output in async_gen` 0 输出，generate 永不
            #     yield → entry 永等 → 请求永挂（watchdog 关闭时尤甚）。
            #     与其静默喂一个注定 wedge 的请求，不如 fail-fast：抛
            #     SglangBackendException，controller 会沿 ctrl_edges 下发
            #     UNREACHABLE(ERROR)，client 收到明确错误而非无限挂起。根因侧的误判
            #     清理已由 GM._node_watch_tick 防抖 + role_key_ttl 抬高修复，正常路径
            #     不应再触发此分支；此处仅作真数据损坏时的快速失败兜底。
            if len(history_hash_ids) < prefill_len:
                logger.error(
                    f"[generate] session={session_id} rid={rid} "
                    f"history_hash_ids len={len(history_hash_ids)} < prefill_len={prefill_len}, "
                    f"history_info 数据短缺（疑似误判清理/残页未 flush），fail-fast 终止本请求，"
                    f"避免静默全量回退把引擎拖入死 prefill。"
                )
                raise SglangBackendException(
                    "error",
                    {
                        "task_abort": True,
                        "__backend_msg": (
                            f"history_info inconsistency: actual_len="
                            f"{len(history_hash_ids)} < prefill_len={prefill_len}"
                        ),
                    },
                )
            # len > prefill_len：多写，截断到 prefill_len（防御性，正确前缀仍有效）
            logger.warning(
                f"[generate] session={session_id} rid={rid} "
                f"history_hash_ids len={len(history_hash_ids)} > prefill_len={prefill_len}, "
                f"truncating to prefill_len (defensive)"
            )
            history_hash_ids = history_hash_ids[:prefill_len]

        # prefix 已满整页的部分
        prefix_full_page_count = prefix_len // page_size
        # extend 已满整页的部分（从 prefix_full_page_count 页开始）
        prefill_full_page_count = prefill_len // page_size

        prefix_full_hash_ids = history_hash_ids[: prefix_full_page_count * page_size]
        prefix_paged_hash_ids = gen_page_ids(prefix_full_hash_ids, page_size)

        extend_full_hash_ids = history_hash_ids[
            prefix_full_page_count * page_size : prefill_full_page_count * page_size
        ]
        extend_paged_hash_ids = gen_page_ids(
            extend_full_hash_ids,
            page_size,
            pre_page_id=prefix_paged_hash_ids[-1] if prefix_paged_hash_ids else None,
        )

        # total slots 需求：ceil((prefill_len + max_new_tokens) / page_size)
        total_slots_len = math.ceil((prefill_len + sampling_params["max_new_tokens"]) / page_size)

        # ── 2. 调用 alloc_global_params_by_page_ids ────────────────────────
        # 第一次：匹配 prefix 全整页 + extend 全整页，alloc_num=0 先纯匹配
        all_full_paged_hash_ids = prefix_paged_hash_ids + extend_paged_hash_ids
        has_prefill_remainder = (prefill_len % page_size) != 0

        # BUG-21 FIX: 当 all_full_paged_hash_ids 为空时跳过第一次 alloc。
        #
        # 背景（decode-only 路径触发）：prefix_len=20 < page_size=64 时
        #   prefix_full_page_count = prefill_full_page_count = 0
        #   → all_full_paged_hash_ids = []
        # 此时若仍调用第一次 alloc("kv_cache", [], alloc_num=0,
        # last_page_need_copy=True)，match_or_alloc 内部会把 alloc_num 变为 1
        # 并分配一个"无对应 page" 的 copy slot，然后以 (role, instance, session, req_id)
        # 为键写入 global_params_rid_record。
        #
        # 之后第二次 alloc 调用（使用相同 req_id，传入 prefix_unpad_page_id）
        # 会命中该缓存并原样返回第一次的结果（match_slots=[]），导致
        # "match_slots2(0) != expected(1)" 断言失败。
        #
        # 修复：当没有任何完整页需要匹配时，第一次 alloc 本就是 no-op
        # （所有工作由第二次 alloc 完成），直接跳过以避免缓存污染。
        if all_full_paged_hash_ids:
            match_slots, unmatch_slots = self._alloc_gp_pages_or_raise(
                "kv_cache",
                all_full_paged_hash_ids,
                alloc_num=0,
                last_page_need_copy=has_prefill_remainder,
                req_id=rid,
                session_id=session_id,
            )
        else:
            match_slots, unmatch_slots = [], []
        assert len(match_slots) >= prefix_full_page_count, (
            f"match_slots({len(match_slots)}) < prefix_full_page_count({prefix_full_page_count})"
        )

        # BUG-48 FIX: BUG-46 逻辑提前到 if/else 分支之前执行。
        # 当 match_slots > prefix_full_page_count 时，多出的匹配是 extend 页的缓存
        # 命中（来自先前 session）。这些 extend 页的 KV 可能在不同 prefix 上下文中
        # 计算，不能直接作为 prefix 复用。只保留 prefix 部分的匹配，多余的转为 unmatch。
        #
        # 原来此逻辑在 else 分支内部（len(match_slots) != prefix_full_page_count 时），
        # 导致 cap 后虽然 len(match_slots) == prefix_full_page_count，但代码已经进入
        # else 分支，无法享受 if 分支的 prefix_unpad_page_id 残页处理。引擎收到的
        # prefix_len 被错误降低（84→64），extend 重算了 prefix 残页对应的 tokens，
        # 由于浮点路径差异导致 greedy decode 输出降级。
        _capped_extra_matched = False
        if len(match_slots) > prefix_full_page_count:
            logger.info(
                f"[BUG-46] session={session_id} rid={rid} "
                f"match_slots({len(match_slots)}) > prefix_full_page_count({prefix_full_page_count}), "
                f"capping to {prefix_full_page_count} and moving {len(match_slots) - prefix_full_page_count} "
                f"extra matched extend-page slots to unmatch"
            )
            extra_matched_as_unmatch = match_slots[prefix_full_page_count:]
            match_slots = match_slots[:prefix_full_page_count]
            unmatch_slots = extra_matched_as_unmatch + unmatch_slots
            _capped_extra_matched = True

        # PD 模式契约校验：decode 角色（非 prefill、非 recompute 帧）的 prefix 整页 KV
        # 必须从 prefill 通过 publish + cross-host preload/transfer 拿过来，绝不允许
        # 本地从空白重算（一旦本地重算，与 prefill 实际算出的 KV 不同，模型输出会乱码）。
        # 这里的 "整页" 来自 history_hash_ids[:prefix_full_page_count*page_size]，
        # 对应 prefix_paged_hash_ids 全集 —— 都必须 HIT。
        if (not _is_prefill_role
                and not _is_recompute_frame
                and prefix_full_page_count > 0):
            assert len(match_slots) >= prefix_full_page_count, (
                f"[KV-NOT-TRANSFERRED] decode role={self.name} session={session_id} "
                f"rid={rid}: only {len(match_slots)}/{prefix_full_page_count} prefix "
                f"full pages matched. prefix KV cache pages should be transferred "
                f"from prefill via publish/preload, but some are missing locally. "
                f"page_ids={prefix_paged_hash_ids}. Verify prefill role published "
                f"kv_cache page_ids and that subscriber preload completed before "
                f"this generate call."
            )

        # ── 3. 处理 prefix 残页（prefix_len 不是 page_size 整数倍时）─────
        # 以及补充分配后续 decode 所需的空 slot
        #
        # 进入条件：prefix 整页全部命中（>=），可能附带部分 extend 整页也命中。
        # 之前写 `==` 在 MemoryManager 缓存幂等机制让 match_slots 多于
        # prefix 整页时（即 prefix 全中且 extend 也部分中）会错误甩到 else
        # 分支（else 假设 match_slots < prefix_full_page_count），导致
        # `prefix_paged_hash_ids[len(match_slots) - 1]` 越界。
        # 改用 `>=` 与 line 1455 的 assert 保持一致：第一分支用
        # `_combined_paged = prefix + extend` 索引，本身就能正确处理这种情况。
        if len(match_slots) >= prefix_full_page_count:
            # prefix 全整页全部命中；可能存在 prefix 残页（prefix_len % page_size != 0）
            prefix_remainder_hash_ids = history_hash_ids[
                prefix_full_page_count * page_size : prefix_len
            ]
            if prefix_remainder_hash_ids:
                # 残页 page_id 需要基于 prefix 最后一个完整页的 page_id 生成
                prefix_unpad_page_id = gen_page_id(
                    prefix_paged_hash_ids[-1] if prefix_paged_hash_ids else None,
                    prefix_remainder_hash_ids,
                )
                logger.debug(
                    f"[DEBUG-REQ3][gen_prefix_unpad_page_id] session={session_id} rid={rid} "
                    f"prefix_unpad_page_id={prefix_unpad_page_id} "
                    f"pre_page_id={prefix_paged_hash_ids[-1] if prefix_paged_hash_ids else None} "
                    f"remainder_len={len(prefix_remainder_hash_ids)} "
                    f"remainder_type={type(prefix_remainder_hash_ids).__name__} "
                    f"remainder_head={prefix_remainder_hash_ids[:5]} "
                    f"remainder_tail={prefix_remainder_hash_ids[-5:]}"
                )
            else:
                prefix_unpad_page_id = None

            # 需要额外分配的 slot 数：总需求 - 已有 match - 已有 unmatch - 残页(若有)
            extra_alloc_num = max(
                0,
                total_slots_len
                - len(match_slots)
                - len(unmatch_slots)
                - (1 if prefix_unpad_page_id is not None else 0),
            )
            # BUG-18 FIX: 当 prefix_unpad_page_id=None 且 extra_alloc_num=0 时，
            # 第二次 alloc 调用等效于 alloc([], alloc_num=0, last_page_need_copy=False)，
            # 但由于 alloc_global_params_by_page_ids 的缓存幂等机制（同一 req_id + name 命中），
            # 会返回第一次调用的缓存结果（其中包含第一次因 last_page_need_copy=True 而多分配
            # 的 copy slot），导致 unmatch_slots 重复包含该 slot（2 个而非 1 个）。
            # 修复：当且仅当确实需要第二次 alloc 时才调用，避免缓存污染。
            if prefix_unpad_page_id is not None or extra_alloc_num > 0:
                match_slots2, unmatch_slots2 = self._alloc_gp_pages_or_raise(
                    "kv_cache",
                    [prefix_unpad_page_id] if prefix_unpad_page_id is not None else [],
                    alloc_num=extra_alloc_num,
                    last_page_need_copy=prefix_unpad_page_id is not None,
                    req_id=rid,
                    session_id=session_id,
                )
                expected_match2 = 1 if prefix_unpad_page_id is not None else 0
                # PD 契约：prefix 残页（不满整页的 prefix 尾部）的 KV 同样必须由 prefill
                # 传输过来。decode 角色这里命中 0 表示 KV 来源缺失（与整页校验同源）。
                # 非 PD（_is_prefill_role）/ recompute 帧不受此约束——它们本来就允许
                # 在本地重算 KV。
                if (not _is_prefill_role
                        and not _is_recompute_frame
                        and prefix_unpad_page_id is not None):
                    assert len(match_slots2) == 1, (
                        f"[KV-NOT-TRANSFERRED] decode role={self.name} "
                        f"session={session_id} rid={rid}: prefix_unpad_page_id="
                        f"{prefix_unpad_page_id} not found in local kv_cache "
                        f"(matched={len(match_slots2)}). 残页 KV 应由 prefill 通过 "
                        f"publish/preload 传输过来。"
                    )
                else:
                    assert len(match_slots2) == expected_match2, (
                        f"match_slots2({len(match_slots2)}) != expected({expected_match2})"
                    )
                # unmatch_slots 顺序：残页 slot（若有）在前，extend 页 + decode 页 slot 在后
                #
                # BUG-50 FIX: recompute 帧 + BUG-46 capping 同时发生时，残页 slot 不能
                # prepend，否则与引擎按 token 顺序写 KV 的对齐错开一格，导致 publish
                # "slot has page_id=X, expected Y" 批量报错 + KV 物理移位。
                #
                # 原因：capping 把 extra_matched(命中的 extend 整页 slot) 放进
                # unmatch_slots，此时 slots = match_slots(prefix整页) + unmatch_slots，
                # 引擎据 allocator slots[pos//page_size] 把 page[prefix_full_page_count+j]
                # 的 KV 写入 unmatch_slots[j] —— 要求 extra_matched[j] 恰好落在
                # unmatch_slots[j]。一旦把残页 slot(match_slots2) prepend，整列后移一格：
                # extra_matched[j] 变成承接 page[..+j+1]，而它在 match 时已绑 page[..+j]，
                # _flush_pending_decode 逐页 publish 时 ref.page_id != 期望 → 报错。
                #
                # BUG-52 FIX：capping 触发时（无论 recompute 还是普通 extend 帧），
                # extra_matched 已物理占据 slots[prefix_full_page_count..] 的位置，
                # 引擎据 slots[pos//page_size] 写入 KV，要求 extra_matched[j] 与
                # unmatch_slots[j] 一一对齐。残页 slot 必须 append 到末尾，否则前移一格
                # 破坏对齐，触发 _flush_pending_decode 的 publish "page_id mismatch" 链式报错。
                #
                # 仅在未 capping 时残页 slot 保持 prepend——此时 unmatch_slots[0] 合法承接
                # "残页+decode 拼成的第一页"，per-page decode 循环也依赖该位置。
                if _capped_extra_matched:
                    unmatch_slots = unmatch_slots + unmatch_slots2 + match_slots2
                else:
                    unmatch_slots = match_slots2 + unmatch_slots + unmatch_slots2
            # else: 无需第二次 alloc，unmatch_slots 保持第一次 alloc 的结果不变

            # last_page_id / last_hash_ids 记录"当前待累积 hash" 的上一个完整页信息
            # 用于后续按 page 生成 decode 阶段的 page_id
            #
            # BUG-19/23 FIX: last_hash_ids = 最后一个未整页的残余 hash 序列：
            #   history_hash_ids[prefill_full_page_count*page_size : prefill_len]
            # 它自然涵盖了 prefix 残余与 extend 残余在同一页的情形。
            #
            # 背景：在 recompute 路径中（prefix_len=0, extend_len>0），extend tokens
            # 是历史已有的 prefill tokens（已写入 history_info），这些 tokens 需要
            # 被 engine 重新 prefill，但它们的 hash_ids 已在 history_info 中存储。
            # extend 中不满一整页的部分（"extend 残余"）在 decode 阶段会与新 decode
            # 的 token hash_ids 拼接在一起，共同凑满一页后才能写入 kv_cache。
            # 同理 decode-only 帧（prefix_len == prefill_len、extend_len=0）只需取到
            # prefix 残余，单段 slice 即可正确表达。
            #
            # 同时更新 last_page_id 为最后一个已完整写入的页
            # （extend 最后整页优先，其次 prefix 最后整页，均无则为 None）。
            #
            # BUG-23 FIX: 不要额外拼接 prefix_remainder_hash_ids。
            # last_hash_ids 的语义是"最后一个未整页的残余 hash"，应当是唯一且连续的一段：
            #   history_hash_ids[prefill_full_page_count*page_size : prefill_len]
            # 这一段已经包含了 prefix 残余和 extend 残余两部分（当它们都落在同一页时）。
            #
            # 旧实现 `prefix_remainder + extend_remainder` 存在两类错误：
            #   1. decode-only 帧（prefix_len == prefill_len、prefix_full_page_count
            #      == prefill_full_page_count）：两段是同一 slice 的两份副本，
            #      last_hash_ids 长度翻倍（如 20 变 40），进而 prefill_hash_prefix_len
            #      被写成 40，pending_flush 记录错误，kv_cache 页定位错位。
            #   2. 部分 prefix 命中 + extend 跨到新页（例如 prefix_len=20、extend_len=80）：
            #      extend 整页已占据 history[0:64]，它包含了 prefix 残余；再拼接
            #      prefix_remainder 同样会重复。
            # 修复：改为单一 slice（对 prefix_len=0 等原 BUG-19 场景，
            # prefix_remainder 本来就是空，此改动等价，不影响 recompute 路径）。
            # BUG-30 FIX: last_hash_ids 的起点应是"最后一个已 publish 到 kv_cache 的整页
            # 之后的第一个 token"，即 `len(match_slots) * page_size`（match_slots 是
            # kv_cache 已 HIT 的整页）。
            #
            # 原逻辑从 prefill_full_page_count * page_size 切片，假设 extend_paged_hash_ids
            # 对应的整页都"会在某处被 publish 出去"。但实际上 extend 跨越新 page 边界时
            # （常见于 session 首次积累到 >= page_size tokens），extend_paged_hash_ids
            # 对应的整页的 page_id 从未 publish，_flush_pending_decode while 循环只处理
            # 残页 chunk，这些整页对应的 unmatch_slots 永不被 publish，后续请求查 kv_cache
            # 必 MISS（触发 "match_slots(0) < prefix_full_page_count(1)"）。
            #
            # 新逻辑：
            #   last_hash_ids = hist[len(match_slots)*page_size : prefill_len]
            # 这样 _flush_pending_decode while 按 page_size 切 chunk，对每个未 HIT 的
            # 整页 + 残页分别 publish 到对应 unmatch_slots[i]。
            # last_page_id 用最后一个已 HIT 的整页 page_id 作为链式起点；若无 HIT 则 None。
            _hit_full_pages = len(match_slots)
            extend_remainder_hash_ids = list(
                history_hash_ids[_hit_full_pages * page_size : prefill_len]
            )
            # match_slots 按 all_full_paged_hash_ids = prefix + extend 顺序匹配
            _combined_paged = prefix_paged_hash_ids + extend_paged_hash_ids
            last_page_id = (
                _combined_paged[_hit_full_pages - 1]
                if _hit_full_pages > 0 else None
            )
            last_hash_ids = extend_remainder_hash_ids

            # unmatch_slots 与 page 的对应关系（从位置 0 开始）：
            #   [0]:                残页 slot（对应最终完成的 prefix 残页+extend 残余 → 第一个 decode 页）
            #   [1 .. len(extend_paged_hash_ids)]: extend 整页 slots（若 extend 有整页）
            #   [len(extend_paged_hash_ids)+1 ...]: decode 阶段新增 slots
            # 注意：alloc 的 unmatch_slots 仅包含"需要写入"的 slot，
            # 不含 match_slots（已命中的 prefix 整页）。
            # 后续写入从 unmatch_slots[0] 起依次消耗。
            next_unmatch_idx = 0

        else:
            # prefix 整页未全部命中，match_slots < prefix_full_page_count
            # （BUG-46 capping 已在上方完成，此处不会出现 match_slots > prefix_full_page_count）
            extra_alloc_num = max(
                0, total_slots_len - len(match_slots) - len(unmatch_slots)
            )
            match_slots2, unmatch_slots2 = self._alloc_gp_pages_or_raise(
                "kv_cache",
                [],
                alloc_num=extra_alloc_num,
                last_page_need_copy=False,
                req_id=rid,
                session_id=session_id,
            )
            assert len(match_slots2) == 0, (
                f"match_slots2({len(match_slots2)}) != 0"
            )
            unmatch_slots = unmatch_slots + unmatch_slots2

            # 根据命中的 match_slots 数量调整 prefix_len / extend_len
            actual_prefix_len = len(match_slots) * page_size
            if has_prefill_remainder and len(unmatch_slots) == 0:
                # 没有可写入的新 slot，将整个 prefill 作为已知前缀
                last_page_id = prefix_paged_hash_ids[-2] if len(prefix_paged_hash_ids) > 1 else None
                last_hash_ids = list(history_hash_ids[prefill_full_page_count * page_size:])
                prefix_len = prefill_len
                extend_len = 0
                extend_paged_hash_ids = []
            else:
                _combined_paged_else = prefix_paged_hash_ids + extend_paged_hash_ids
                last_page_id = (
                    _combined_paged_else[len(match_slots) - 1]
                    if len(match_slots) > 0
                    else None
                )
                # BUG-47 FIX: last_hash_ids 必须包含从最后一个 HIT 整页之后到
                # prefill_len 的所有 hash_ids，与 BUG-30 修复的 if 分支保持一致。
                # 原来写 [] 导致 decode 循环中 page 边界检查永远不触发
                # （len(last_hash_ids) < page_size），extend 整页的 page_id 从未
                # publish 到 kv_cache session 记录，下一轮 match_session_prefix
                # 必然 MISS，触发不必要的 recompute 帧并产生错误的 prefix_len。
                _hit_full_pages_else = len(match_slots)
                last_hash_ids = list(
                    history_hash_ids[_hit_full_pages_else * page_size : prefill_len]
                )
                prefix_len = actual_prefix_len
                extend_len = prefill_len - prefix_len
                # 更新 extend_paged_hash_ids 为仍需写入的部分
                extend_paged_hash_ids = gen_page_ids(
                    history_hash_ids[prefix_len : prefix_len + extend_len // page_size * page_size],
                    page_size,
                    pre_page_id=last_page_id,
                )
            next_unmatch_idx = 0

        # BUG-21 FIX: 当 prefix_unpad_page_id 非空时，额外需要 1 个 copy slot
        # （match_slots2 返回匹配的残页 + unmatch_slots2 返回 copy_slot，两者都进入
        # 最终的 unmatch_slots 列表，合计比 total_slots_len 多 1）。
        # 原 BUG-9 截断会错误地丢弃这个 copy slot，导致 engine 写入丢失。
        # 将 total_slots_len 语义提升为"物理 slot 总数预算"而非"逻辑 page 数"。
        copy_slot_count = 1 if (
            len(match_slots) == prefix_full_page_count
            and history_hash_ids[prefix_full_page_count * page_size : prefix_len]
        ) else 0
        effective_slot_budget = total_slots_len + copy_slot_count
        if len(match_slots) + len(unmatch_slots) > effective_slot_budget:
            # slots 超出预算时截断，并记录详细日志
            total_actual = len(match_slots) + len(unmatch_slots)
            overflow = total_actual - effective_slot_budget
            logger.warning(
                f"match+unmatch slots({len(match_slots)}+{len(unmatch_slots)}) "
                f"> effective_slot_budget({effective_slot_budget}) "
                f"(total_slots_len={total_slots_len}, copy_slot_count={copy_slot_count}), "
                f"overflow={overflow}; truncating unmatch_slots"
            )
            # 截断 unmatch_slots（末尾多余部分），保证传给 engine 的 slots 总数正确
            excess = overflow
            if excess > 0:
                unmatch_slots = unmatch_slots[:-excess] if excess < len(unmatch_slots) else []

        # ── 4. 构造 sglang 推理参数 ───────────────────────────────────────
        input_extra_infos["omni_flow"] = {
            "session_id": session_id,
            "prefix_len": prefix_len,
            "extend_len": extend_len,
            "prefill_len": prefill_len,
            "max_new_tokens": max_new_tokens,
            "slots": match_slots + unmatch_slots,
            "page_ids": all_full_paged_hash_ids,
            "req_time": cur_time,
        }
        logger.info(f"input_extra_infos: {input_extra_infos}")

        # BUG-19 FIX: 记录 last_hash_ids 中历史 prefill 前缀的长度。
        # last_hash_ids 的初始值包含历史 prefill 中不满整页的 hash_ids（用于 page_id 链式计算），
        # decode 产生的新 hash_ids 会追加到其末尾。
        # prefill_hash_prefix_len 固定记录 decode 开始时的 last_hash_ids 长度，
        # 用于 pending_flush 时区分"历史前缀 hash"和"decode 产生的 hash"，
        # 保证 append_to_global_parameters 的 start_idx 和 tensor 数据不错位。
        prefill_hash_prefix_len = len(last_hash_ids)
        # BUG-48 FIX: 追踪下一次 append_to_global_parameters("history_info") 应写入的
        # session 绝对偏移。旧公式 `decode_start_step - _page_decode_count` 在 prefill
        # prefix 跨多页时（prefill_hash_prefix_len > page_size）会计算出比 prefill_len
        # 更小的值，导致 history_input_embs 被写到错误位置；后续 engine 通过
        # request_cache_input_names 读取该 emb 时拿到脏数据，输出退化为重复。
        _history_info_write_cursor = prefill_len
        # BUG-41 FIX: 跟踪 last_hash_ids[0] 在 session 中的绝对位置。
        # decode 循环内每 publish 一页 kv_cache 后递增 page_size。
        # 用于替代错误的 prefix_len/decode_start_step 传参（BUG-29 同类问题）。
        _kv_session_offset = prefill_len - prefill_hash_prefix_len

        # BUG-44 FIX: 将 matched prefix kv_cache 页注册到 session 的 redis 记录。
        # match_slots 对应 all_full_paged_hash_ids 前 len(match_slots) 个 page，
        # 它们的 KV 数据在本地 radix cache 中命中，但 redis session_info 中没有记录。
        # 后续 _flush_pending_decode 发布残页时 start_len > 0，
        # update_session_pages 要求 session 已有前面页的记录，否则会强制 start=0 导致校验失败。
        if match_slots and all_full_paged_hash_ids:
            _matched_page_ids = all_full_paged_hash_ids[:len(match_slots)]
            self.memory_manager.publish_global_params(
                "kv_cache", session_id, rid,
                _matched_page_ids,
                match_slots,
                prefix_len=0,
                end_len=len(match_slots) * page_size,
            )

        # ── 5. 推理主循环 ─────────────────────────────────────────────────
        session_cache_info = None
        running_rids = [rid]
        # 用于 finally 阶段的兜底变量
        decode_start_step = prefill_len
        global_params_tensor_dict = {}
        # BUG-14 FIX: 累积所有未整页提交的 decode output tensor，用于 pending_flush。
        # global_params_tensor_dict 每次回调只含当前批次数据（可能仅 1 个 token），
        # 而 last_hash_ids 是多次迭代累积的，直接 v[-remainder_len:] 只能截到 1 行。
        # acc_pending_tensor_dict 追加每批数据，保证与 last_hash_ids 长度一致。
        acc_pending_tensor_dict: Dict[str, Any] = {}
        finish_normally = False
        # BUG-24 / BUG-25 FIX: 残页是否已在 finally 之前（仍持有 slot 且引擎未回收时）
        # 就被 _flush_pending_decode publish。置位后，finally 里不再重复写 pending_flush。
        _early_flushed = False
        # BUG-1 FIX: prefill 角色的 output_dict 不直接 yield，而是缓存到这里。
        # 等 finally 块的 _flush_pending_decode 把 history_info / kv_cache 全部 publish
        # 之后再统一 drain。这样 decode 端读到 history_info 时 end_len 一定 >=
        # prefill_len + output_len，不会再触发 "len != prefill_len" fallback，
        # 也不会出现 step=380 重复一帧。
        # 非 prefill 角色（decode 主循环）仍 free-running streaming。
        _pending_yield_buffer: List[Dict[str, Any]] = []
        try:
            with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as session_cache_info:
                # ── 记录当前 generate 的 rid，供 cancel_generate 使用 ──
                session_cache_info.active_generate_rid = rid

            decode_start_step = prefill_len

            async_gen = await self.engine.async_generate(
                input_ids=[0, 0],
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                stream=self.stream,
                rid=rid,
                data_parallel_rank=dp_room,
            )

            pre_text = ""
            # ``output["output_ids"]`` arrives as per-callback deltas (only the
            # newly sampled tokens each iteration), so accumulate the full
            # generated sequence across the ``async for`` here — mirrors how
            # ``pre_text`` tracks text, except text comes back cumulative. Used
            # to emit ``full_output_tokens`` on the last frame. Only grows when
            # a trigger map is configured (the auto path); empty otherwise.
            full_output_tokens_acc: List[int] = []
            _debug_first_output_logged = False
            # Set when ``trigger_token_map`` fires; the per-token loop sets
            # this and the outer ``async for`` checks it after yielding the
            # frame so we exit cleanly through the existing finish_normally
            # → finally → publish/abort path.
            _trigger_fired_field: Optional[str] = None
            async for output in async_gen:
                output_list = []

                with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as session_cache_info:
                    finish_reasion_type = ""
                    finish_reasion_msg = ""
                    if output["meta_info"]["finish_reason"] is not None:
                        finish_reasion_type = output["meta_info"]["finish_reason"]["type"]
                        if "message" in output["meta_info"]["finish_reason"]:
                            finish_reasion_msg = output["meta_info"]["finish_reason"]["message"]
                    if not _debug_first_output_logged:
                        _debug_first_output_logged = True
                        logger.debug(
                            f"[DEBUG-REQ3][generate.first_output] session={session_id} rid={rid} "
                            f"finish_reason_type={finish_reasion_type!r} finish_reason_msg={finish_reasion_msg!r} "
                            f"completion_tokens={output['meta_info'].get('completion_tokens')} "
                            f"prompt_tokens={output['meta_info'].get('prompt_tokens')} "
                            f"prefill_len={prefill_len} max_new_tokens={max_new_tokens} "
                            f"output_ids_tail={output.get('output_ids', [])[-5:]}"
                        )
                    if finish_reasion_type and finish_reasion_type != "":
                        logger.debug(
                            f"[DEBUG-REQ3][generate.got_finish] session={session_id} rid={rid} "
                            f"finish_reason_type={finish_reasion_type!r} finish_reason_msg={finish_reasion_msg!r} "
                            f"completion_tokens={output['meta_info'].get('completion_tokens')} "
                            f"prompt_tokens={output['meta_info'].get('prompt_tokens')} "
                            f"prefill_len={prefill_len} max_new_tokens={max_new_tokens} "
                            f"decode_start_step={decode_start_step}"
                        )
                    if finish_reasion_type == "abort" and finish_reasion_msg.startswith("[REQUEST_CACHE_ERROR]"):
                        raise SglangBackendException(
                            "error",
                            {
                                "step": decode_start_step,
                                "task_abort": True,
                                "__backend_msg": "task round changed or abort",
                            },
                        )

                    completion_tokens = output["meta_info"]["completion_tokens"]
                    output_extra_info = output.get("output_extra_info", {})
                    output_tensor_meta = output_extra_info.get("output_tensors", {})
                    output_tensors = self.memory_manager.get_real_tensor(output_tensor_meta)
                    output_start = decode_start_step - prefill_len
                    output_len = completion_tokens - output_start
                    output_tensor_dict = {
                        k: v[output_start : output_start + output_len]
                        for k, v in output_tensors.items()
                    }

                    server_output_tensor_dict = {}
                    global_params_tensor_dict = {}
                    for k, v in output_tensor_dict.items():
                        if k in self.server_output_keys:
                            server_output_tensor_dict[k] = v
                        if k in self.input_keys:
                            global_params_tensor_dict[k] = v

                    if output["meta_info"]["prompt_tokens"] != prefill_len:
                        logger.warning(
                            f"session:{session_id} prompt_tokens != prefill_len, "
                            f"{prefill_len}, {output}"
                        )

                    _raw_ids = output_tensor_dict.pop(self.history_input_ids_key, None)
                    if _raw_ids is None:
                        logger.warning(
                            f"session:{session_id} {self.history_input_ids_key} missing from output_tensor_dict, "
                            f"falling back to output['output_ids']"
                        )
                        output_ids = output["output_ids"]
                    elif isinstance(_raw_ids, torch.Tensor):
                        output_ids = _raw_ids.view(-1).tolist()
                    else:
                        # get_real_tensor 将空 tensor 内联为 list（如 []），直接使用
                        output_ids = list(_raw_ids) if _raw_ids else output["output_ids"]
                    if output_ids and output_ids[-1] != output["output_ids"][-1]:
                        logger.warning(
                            f"session:{session_id} output_ids dismatch, {output_ids}, {output}"
                        )

                    # BUG-27 DIAG: 打印 engine 每次输出回来的 hash_ids 与 ids
                    try:
                        _diag_hash_raw = output_tensor_dict.get(self.history_input_hash_ids_key)
                        if isinstance(_diag_hash_raw, torch.Tensor):
                            _diag_hash = _diag_hash_raw.view(-1).tolist()
                        elif _diag_hash_raw is not None:
                            _diag_hash = list(_diag_hash_raw)
                        else:
                            _diag_hash = None
                        _diag_ids_preview = output_ids[-5:] if output_ids else []
                        logger.debug(
                            f"[DEBUG-REQ3][engine_output] session={session_id} rid={rid} "
                            f"role={self.name} suppress_fake_token={_suppress_fake_token} "
                            f"finish_reason={finish_reasion_type!r} output_len={output_len} "
                            f"output_ids_tail5={_diag_ids_preview} "
                            f"hash_ids_from_engine={_diag_hash}"
                        )
                    except Exception as _e:
                        logger.warning(f"[DEBUG-REQ3] engine_output log failed: {_e}")

                    # 将本批 decode 输出的 hash_ids 追加到 last_hash_ids（待凑满一页后 publish）
                    _raw_hash_ids = output_tensor_dict.get(self.history_input_hash_ids_key)
                    if isinstance(_raw_hash_ids, torch.Tensor):
                        hash_ids = _raw_hash_ids.view(-1).tolist()
                    else:
                        hash_ids = list(_raw_hash_ids) if _raw_hash_ids else []
                    # recompute 帧（_suppress_fake_token=True）下引擎产出的"假 token"
                    # 不属于历史，必须从 hash 累积 / 输出帧 / page 切分中剔除：
                    # - 不累积 hash，finally early-flush publish 出的 page_id 仅由
                    #   纯历史前缀决定，与下一帧 prefix_unpad_page_id 一致；
                    # - output_len=0 → 不构造 output_dict，不进入 page 切分；
                    # - decode_start_step 保持 prefill_len，committed_step 落在历史边界。
                    if not _suppress_fake_token:
                        last_hash_ids.extend(hash_ids)
                        # 与 last_hash_ids 同步累积 tensor 数据（保证两者长度一致）
                        for _k, _v in global_params_tensor_dict.items():
                            if _k in acc_pending_tensor_dict:
                                prev = acc_pending_tensor_dict[_k]
                                if isinstance(prev, torch.Tensor):
                                    acc_pending_tensor_dict[_k] = torch.cat([prev, _v], dim=0)
                                else:
                                    acc_pending_tensor_dict[_k] = list(prev) + list(_v)
                            else:
                                acc_pending_tensor_dict[_k] = (
                                    _v.clone() if isinstance(_v, torch.Tensor) else list(_v)
                                )
                    else:
                        output_len = 0

                    # 本次 callback 是否已把 finish 合并进某个 token 帧。
                    # 合并成功后，下方独立 finish 帧不再单独 yield（避免双 finish）；
                    # 仅当终止 callback 不带 token（output_len==0）时回退到独立帧。
                    _finish_merged_into_token = False

                    for output_idx in range(output_len):
                        output_tensor_dict_part = {}
                        for k, v in server_output_tensor_dict.items():
                            output_tensor_dict_part[k] = v[output_idx : output_idx + 1]

                        decode_start_step += 1

                        output_dict = {
                            "output_text": output["text"][len(pre_text):] if output_idx == 0 else "",
                            "output_tokens": output_ids[output_idx : output_idx + 1],
                            "step": decode_start_step,
                        }
                        # Accumulate the full generated sequence one token at a
                        # time. ``output_ids`` is the per-callback delta (only
                        # this batch's tokens), so appending each real token
                        # here rebuilds the whole think→…→recaption→…→ratio
                        # chain by the terminating frame. Fake/recompute frames
                        # never reach this loop (they force output_len=0), so
                        # only genuine tokens land in the accumulator.
                        full_output_tokens_acc.append(int(output_ids[output_idx]))
                        # max_new_tokens 字段透传规则（PD 图依赖此字段决定 decode 是否接力）：
                        # - prefill 角色（_is_prefill_role）：
                        #     * max_new_tokens > 1：写入 (max_new_tokens - 1)，graph_pd 通过
                        #       output_name_map 重命名为 prefill_max_new_tokens 喂给 llm.generate，
                        #       decode 接力剩余 token
                        #     * max_new_tokens <= 1：**不写**字段，下游 OR-group 缺
                        #       prefill_max_new_tokens 不激活，decode 不接力，prefill 出的 1 个
                        #       token 通过 wait_outputs_or 第二条分支直接给 entry
                        # - decode 角色（llm.generate）：始终透传剩余值（原始 max_new_tokens
                        #   减去本帧 yield 之前已生成的 token 数，本帧 yield 后此 step
                        #   还会再产 token；保持流式一致即可，entry 当前不消费）
                        if _is_prefill_role:
                            if max_new_tokens > 1:
                                output_dict["max_new_tokens"] = max_new_tokens - 1
                            # else: 不写 max_new_tokens 字段
                            # prefill 角色的这一个 token 帧即其末帧（finish 不发，
                            # 见 ~1744 行 return 的 diamond-join 说明）。但仍按统一口径
                            # 回传会话记账：extend_len 是本帧新增的 token 数（prefill
                            # 强制 sampling_params.max_new_tokens=1，只要业务
                            # max_new_tokens>=1 就真采样 1 个 → 1；max_new_tokens==0
                            # 走 suppress/output_len=0 进不到这里 → 不会被赋值），
                            # prefix_len 是该 token 之前的上下文长度（= decode_start_step
                            # 已自增到本 token 步数，减去本 token 自身）。
                            _acct_extend = 1 if max_new_tokens >= 1 else 0
                            output_dict["extend_len"] = _acct_extend
                            output_dict["prefix_len"] = decode_start_step - _acct_extend
                        else:
                            # decode_start_step 已经自增到当前 token 的步数，
                            # 已生成 token 数 = decode_start_step - prefill_len
                            output_dict["max_new_tokens"] = max(
                                0, max_new_tokens - (decode_start_step - prefill_len)
                            )

                        # Generic cross-role dispatch: if the just-sampled
                        # token id is in ``self._trigger_token_map``, append
                        # the named edge field to this step's frame. The
                        # downstream role's graph wires ``inputs_or`` against
                        # the same field name (see HunyuanImage-3 stage 3:
                        # {128000: "to_diffusion"} fires "to_diffusion" when
                        # the LLM emits <boi>). We also flag the loop to
                        # exit after this token so the LLM hands off cleanly
                        # — see the abort/finish branch a few lines below.
                        _triggered_field = None
                        if self._trigger_token_map:
                            try:
                                _tok_id = int(output_ids[output_idx])
                            except Exception:
                                _tok_id = -1
                            # Dispatch through the overridable hook. Default
                            # attaches the mapped edge field = tok_id; a
                            # subclass (HunyuanImage-3) may also run inline
                            # cross-stage work and write extra fields onto this
                            # same single-producer frame. ``full_output_tokens_acc``
                            # already holds the whole chain (appended above).
                            _triggered_field = self._on_trigger_token(
                                _tok_id, output_dict, input_params,
                                full_output_tokens_acc,
                            )
                            if _triggered_field is not None:
                                # Hard-stop: the LLM hands off to the
                                # downstream role; surface a synthetic
                                # finish_reason so the existing finish
                                # path runs (KV publish + history
                                # persist + finish frame yield) and
                                # signal the outer ``async for`` to
                                # break after it processes this batch.
                                _trigger_fired_field = _triggered_field
                                if not finish_reasion_type:
                                    finish_reasion_type = (
                                        f"{self._trigger_finish_reason_prefix}"
                                        f"{_triggered_field}"
                                    )

                        # Last frame (trigger token, or normal engine finish at
                        # the final token of this batch): attach the FULL
                        # generated sequence + text. ``full_output_tokens_acc``
                        # is built up token-by-token above (the per-callback
                        # ``output_ids`` deltas), while ``output["text"]`` comes
                        # back cumulative each callback — so on the terminating
                        # token both already hold the whole chain (think→…→
                        # recaption→…→ratio). Emitted for both the triggered and
                        # non-triggered finish (the streaming finish frame that
                        # entry / webui consume). On a trigger, a subclass hook
                        # may already have consumed ``full_output_tokens_acc``
                        # inline (see ``_on_trigger_token``), so the auto graph
                        # no longer needs this field — but it stays for the
                        # generic text-finish consumers.
                        _is_last_token = (
                            _triggered_field is not None
                            or (finish_reasion_type != ""
                                and output_idx == output_len - 1)
                        )
                        if _is_last_token:
                            output_dict["full_output_tokens"] = list(
                                full_output_tokens_acc
                            )
                            output_dict["full_output_text"] = output.get("text", "")

                        # 把 finish 合并到「最后一个真实 token 帧」（取代下方独立
                        # finish 帧）。条件与下方独立帧分支保持一致：仅 decode 角色
                        # 的真实 engine finish 才发 finish=True（recompute / 中间帧 /
                        # trigger 命中 / prefill 角色都不在此发）。同帧带上会话记账：
                        #   extend_len = 本帧是否新增 1 个 token（max_new_tokens==0
                        #     的纯 prefill 路径走 suppress/output_len=0,进不到这里 → 0）
                        #   prefix_len = 该 token 之前的上下文长度（随 KV 增长而增大）
                        # decode_start_step 此刻已自增到本 token 的绝对步数。
                        _emit_finish_here = (
                            not _is_prefill_role
                            and finish_reasion_type != ""
                            and output_idx == output_len - 1
                            and not _is_recompute_frame
                            and not _is_intermediate_frame
                            and _trigger_fired_field is None
                        )
                        if _emit_finish_here:
                            _acct_extend = 1 if max_new_tokens >= 1 else 0
                            output_dict["finish"] = True
                            output_dict["extend_len"] = _acct_extend
                            output_dict["prefix_len"] = decode_start_step - _acct_extend
                            _finish_merged_into_token = True

                        output_dict.update(output_tensor_dict_part)
                        output_dict = self.memory_manager.wrap_output_for_return(output_dict)
                        # BUG-46 FIX: 中间帧（max_new_tokens=0,multi-frame yield
                        # 非末帧）不把 sglang force-yield 的"假 token"流到 entry。
                        # 中间帧仍要真做 prefill 写 KV（hash 累积、page publish
                        # 都正常进行）,但用户语义上没产 token,output_dict 只是
                        # engine 的占位 token,entry 收到只会显示 [128037] 这种
                        # 无意义内容。
                        if not _is_intermediate_frame:
                            output_list.append(output_dict)

                        # 每凑满一个完整 page 时，append + publish 该页
                        if len(last_hash_ids) >= page_size:
                            page_hash_ids_for_page = last_hash_ids[:page_size]
                            page_id = gen_page_id(last_page_id, page_hash_ids_for_page)
                            # BUG-14 FIX: 从 acc_pending_tensor_dict 中取出前 page_size 行
                            # （原来用 global_params_tensor_dict 只包含当前批次，跨批次累积不对）
                            #
                            # BUG-19 FIX: last_hash_ids 的前 prefill_hash_prefix_len 个是
                            # 历史 prefill 的 hash，对应的 tensor 已由 merge_input 写入，
                            # 无需重复写。当前页中属于 decode 的 tensor 行数是：
                            #   page_decode_count = page_size - prefill_hash_prefix_len
                            # 之后的页 prefill_hash_prefix_len 已消耗，全部是 decode tensor。
                            #
                            # BUG-40 FIX: prefill_hash_prefix_len 可能大于 page_size——
                            # 当 round 进入 generate 时 KV cache 仅命中前 N 个整页，
                            # extend_remainder_hash_ids = history[N*page_size : prefill_len]
                            # 长度可能 > page_size（一次跨多页未 HIT）。此时第一个 page
                            # 边界发布的整页全部由 prefill prefix 构成（无任何 decode tensor），
                            # 旧逻辑：
                            #   _page_decode_count = page_size - prefill_hash_prefix_len  # 负数
                            #   page_global_dict[k] = v[:_page_decode_count]              # 切空
                            #   page_start_idx = decode_start_step - _page_decode_count   # 跑过头
                            # 会触发空 tensor append（page_start_idx > prefill_len）+ 错误的
                            # KV publish（end_len=decode_start_step 比 page 范围多）+ 后续
                            # last_hash_ids 切片把 page_size 个 prefill prefix 扔掉，
                            # decode 部分错位 → 模型读到错位 KV 输出乱码。
                            #
                            # 修复：本 page 完全在 prefill prefix 内时只 publish KV（page_id
                            # 对应的 KV 已在 round 0 / 上一轮 prefill 时正确写入相应 unmatch
                            # slot；这里只做 page_id → slot 映射），不写 history_info（数据
                            # 已存在），不消耗任何 acc_pending_tensor_dict。
                            _page_decode_count = page_size - prefill_hash_prefix_len
                            page_global_dict = {
                                k: v[:_page_decode_count]
                                for k, v in acc_pending_tensor_dict.items()
                            }
                            # BUG-49 FIX: 改用 _history_info_write_cursor 作为
                            # 权威写入位置，不再用 ``decode_start_step - _page_decode_count``。
                            # 后者因 ``decode_start_step`` 在每个输出 token 的迭代**开头**自增
                            # （line 1288 ``decode_start_step += 1``），到 partial-fill page
                            # 边界触发时已经 post-increment 一次，结果 ``page_start_idx``
                            # 比真实首字节位置大 1（prefill_len=379 时算出 380），导致
                            # ``history_input_hash_ids`` 的位置 379 永远是 0、后续按整页
                            # 写入时又用 ``decode_start_step - 64`` 回算到 379，形成位置
                            # 错位 + zero gap。round 2 ``_match_by_step`` 重算 page_id
                            # 必然 MISS，于是 ``recompute_len = base_offset``。
                            #
                            # _history_info_write_cursor 在 decode 起点初始化为 prefill_len，
                            # 仅在 ``_page_decode_count > 0`` 真正提交后通过
                            # ``+= _page_decode_count`` 单调推进（line 1445），不会受
                            # ``decode_start_step`` 的 post-increment 干扰。
                            page_start_idx = _history_info_write_cursor

                            # BUG-2 FIX: 颠倒 (history_info append) 与 (kv_cache publish) 顺序。
                            # 不变量：decode 看到 history_info.end_len = N 时，kv_cache 必须
                            # 已 publish 到 ≥ N（详见 _flush_pending_decode 处的同款注释）。

                            # ───── (A) 先 publish kv_cache ─────
                            # BUG-41 FIX: per-chunk session 偏移，与 BUG-29
                            # (_flush_pending_decode) 修复思路一致——每次 publish 单页
                            # kv_cache 时 start_len/end_len 必须精确到该页的范围，
                            # 否则 update_session_pages 校验
                            # "end_len <= start_len + len(page_ids)*page_size" 必然失败。
                            _chunk_start = _kv_session_offset
                            _chunk_end = _chunk_start + page_size
                            # BUG-KV-NOT-TRANSFERRED FIX (5b 恢复): prefill 残页 KV
                            # publish 截断到 prefill_len（排除 sampled token），保证
                            # 同 process decode 角色用 prefix-only hashes 命中此 slot。
                            _kv_pub_len = page_size
                            if _is_prefill_role and _chunk_end > prefill_len:
                                _kv_pub_len = max(0, prefill_len - _chunk_start)
                            if _kv_pub_len > 0:
                                _kv_page_hash_ids = page_hash_ids_for_page[:_kv_pub_len]
                                _kv_page_id = (
                                    page_id if _kv_pub_len == page_size
                                    else gen_page_id(last_page_id, _kv_page_hash_ids)
                                )
                                self.memory_manager.publish_global_params(
                                    "kv_cache", session_id, rid,
                                    [_kv_page_id],
                                    [unmatch_slots[next_unmatch_idx]],
                                    prefix_len=_chunk_start,
                                    end_len=_chunk_start + _kv_pub_len,
                                )
                            last_hash_ids = last_hash_ids[page_size:]
                            _kv_session_offset += page_size
                            last_page_id = page_id
                            next_unmatch_idx += 1

                            # ───── (B) 再 append history_info（仅当本 page 含 decode 数据） ─────
                            # BUG-40 FIX: prefill prefix 数据已由 merge_input / 上一轮 publish
                            # 写入，本 page 全是 prefix 时不重复写 history_info。
                            # BUG-38 DIAG 也挪进 if 内，避免对"按预期被切空"的整页 prefix
                            # 路径打误报日志。
                            # BUG-14 FIX: 同步删除 acc_pending_tensor_dict 中已提交的前
                            # _page_decode_count 行；BUG-48 FIX: 推进 _history_info_write_cursor。
                            if _page_decode_count > 0:
                                _page_global_shapes_diag = {
                                    k: (list(v.shape) if hasattr(v, "shape") else len(v))
                                    for k, v in page_global_dict.items()
                                }
                                logger.info(
                                    f"[BUG-38 DIAG][caller=decode_page_boundary] session={session_id} rid={rid} "
                                    f"page_start_idx={page_start_idx} _page_decode_count={_page_decode_count} "
                                    f"decode_start_step={decode_start_step} "
                                    f"prefill_hash_prefix_len={prefill_hash_prefix_len} "
                                    f"page_global_dict_shapes={_page_global_shapes_diag}"
                                )
                                self.memory_manager.append_to_global_parameters(
                                    "history_info", session_id, rid,
                                    page_global_dict,
                                    start_idx=page_start_idx,
                                )
                                acc_pending_tensor_dict = {
                                    k: v[_page_decode_count:]
                                    for k, v in acc_pending_tensor_dict.items()
                                }
                                _history_info_write_cursor += _page_decode_count

                            # 推进 prefill_hash_prefix_len：本 page 消耗了 page_size 个 hash，
                            # 其中 min(page_size, prefill_hash_prefix_len) 是 prefix。
                            # 旧逻辑直接置 0 在跨多页时丢失剩余 prefix 信息。
                            prefill_hash_prefix_len = max(0, prefill_hash_prefix_len - page_size)

                    pre_text = output["text"]

                    # ── 将当前残余数据实时写入 pending_flush（锁内）────────────────
                    # 无论本次 output 之后是否退出循环，preprocess 在拿到锁时都能
                    # 读到最新的残余状态并主动 flush，避免数据丢失。
                    # BUG-14 FIX: 使用 acc_pending_tensor_dict（与 last_hash_ids 长度一致）
                    # 而非 global_params_tensor_dict（仅包含当前批次）。
                    # BUG-25 FIX: 抢占点已 early-flush 成功时，_flush_pending_decode 已
                    # 把 pending_flush 置 None；此处如果再写入就是"重复发布"，会让
                    # 下一次 cancel_generate 的 flush 重复 publish 同一 page_id。
                    # 抢占路径 break 之后也不需要再传递残余状态，直接跳过。
                    if _early_flushed:
                        pass
                    elif len(last_hash_ids) > 0 and acc_pending_tensor_dict:
                        # BUG-19 FIX: last_hash_ids 包含历史 prefill 前缀（prefill_hash_prefix_len 个）
                        # + decode 产生的 hash。decode 部分的残余长度是两者之差：
                        decode_remainder_len = len(last_hash_ids) - prefill_hash_prefix_len
                        # BUG-48 FIX: 使用 _history_info_write_cursor 作为 committed_step，
                        # 它精确追踪了已经写入 history_info 的 decode token 位置。
                        _committed_step = _history_info_write_cursor
                        # clone 避免引擎下一次迭代复用同一块内存后数据被覆盖
                        pending_tensor_dict = {
                            k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
                            for k, v in acc_pending_tensor_dict.items()
                        }
                        session_cache_info.pending_flush = PendingFlushData(
                            last_hash_ids=list(last_hash_ids),
                            prefill_hash_prefix_len=prefill_hash_prefix_len,
                            global_params_tensor_dict=pending_tensor_dict,
                            last_page_id=last_page_id,
                            committed_step=_committed_step,
                            unmatch_slots=unmatch_slots,
                            next_unmatch_idx=next_unmatch_idx,
                            prefix_len=prefix_len,
                            session_id=session_id,
                            rid=rid,
                            kv_cache_publish_end=(prefill_len if _is_prefill_role else None),
                        )
                    else:
                        # 没有残余：清空旧的 pending_flush（如上一轮恰好提交完整页）
                        session_cache_info.pending_flush = None

                # BUG-1 FIX: prefill 角色不在迭代中 yield，把帧缓存起来，等 finally 块
                # 的 _flush_pending_decode 把 history_info / kv_cache 全部 publish 之后
                # 再统一 yield。否则 decode 端读到的 history_info.end_len 还停在
                # prefill_len，触发 "len != prefill_len" 的 full-prefill fallback，
                # 表现为 step 重复一帧。decode 角色仍保持 streaming。
                if _is_prefill_role:
                    _pending_yield_buffer.extend(output_list)
                else:
                    for part_out in output_list:
                        yield part_out

                # If trigger_token_map fired this batch, abort the engine
                # request so no further tokens are generated, and let the
                # finish path below run as if EOS occurred. The trigger
                # field itself was already attached to the output frame in
                # the per-token loop above, so the downstream graph edge
                # is fired before we yield the synthetic finish.
                if _trigger_fired_field is not None:
                    try:
                        self.engine.tokenizer_manager.abort_request(rid)
                    except Exception as _abort_err:
                        logger.warning(
                            f"[trigger:{_trigger_fired_field}] abort_request "
                            f"({rid}) raised: {_abort_err}; the engine may "
                            "continue producing tokens that will be discarded."
                        )
                    logger.info(
                        f"[trigger:{_trigger_fired_field}] hard-stop fired "
                        f"on rid={rid} session={session_id} step={decode_start_step}"
                    )

                # 只有在 sglang 真正返回 finish_reason（生成结束）时才发送 finish=True
                if finish_reasion_type != "":
                    finish_normally = True
                    # PD 模式下 prefill 角色的职责是把 KV cache 写好 + 产 1 个"首 token"，
                    # 剩余的 max_new_tokens - 1 由 decode（llm.generate）接力。
                    # 因此 prefill 角色只 yield 一次 per-token 输出（上面循环里已发），
                    # 此处既不能再 yield finish 帧（否则下游 diamond join 会把两次
                    # step 累积成 list 导致 TypeError），也不需要驱动后续 token，
                    # 直接 return 让外层走 finally early-flush。
                    if _is_prefill_role:
                        return
                    # BUG-46 FIX: 中间帧（recompute 帧 + 多模态 fanout 中间帧）
                    # 不向前端发 finish。前端只看到后续末帧产生的真实 token 流。
                    # finish_normally 仍要置位,让 finally 走 early-flush。
                    # 否则 entry graph_call 在第一帧 finish 时就关闭,后续 frame
                    # 全被 cancel,KV 写不完整,主帧 generate prefix 校验失败。
                    #
                    # trigger 命中场景（auto 模式 ratio token 命中后
                    # abort_request 触发的合成 finish）不发 finish=True：
                    # 此时业务还要等 diffusion.generate_image 出图，graph_call
                    # 必须等 wait_1 [image_b64, latents_summary] 凑齐才退出。
                    # 提前发 finish 会让 finish_flags=[finish] 通道触发
                    # graph_call 主循环 break，diffusion 链路被 cancel。
                    if (
                        not _is_recompute_frame
                        and not _is_intermediate_frame
                        and _trigger_fired_field is None
                        and not _finish_merged_into_token
                    ):
                        # 回退路径：终止 callback 不带 token（output_len==0），
                        # 没有 token 帧可合并，单独发一帧 finish。本 callback 未新增
                        # token → extend_len=0，prefix_len=已生成到的绝对步数。
                        yield self.memory_manager.wrap_output_for_return({
                            "finish": True,
                            "step": decode_start_step,
                            "extend_len": 0,
                            "prefix_len": decode_start_step,
                        })

                # If trigger fired we've already aborted the engine
                # above; break out of the outer async for so the
                # finally block runs (early-flush + abort_request +
                # publish remaining KV pages) without waiting for
                # additional engine yields.
                if _trigger_fired_field is not None:
                    break

        except SglangBackendException as e:
            if e.status == "error":
                logger.info(f"SglangBackendException: {session_id} {e} {e.data}")
                raise RuntimeError(e.data)
            else:
                # e.data 由 raise SglangBackendException 处直接构造（如
                # {"step": prefill_len, "prefill_down": True, ...}）——保留原始 Python 标量。
                # 下游 role._parse_and_send_one_request 要求 gen_output 中每个 value 都是
                # AllocationInfo / TensorMeta；不 wrap 会触发
                # "Invalid tensor meta type: <class 'int'> ..." assertion。
                yield self.memory_manager.wrap_output_for_return(e.data)
                return
        except Exception as e:
            logger.info(f"SglangBackend Exception {e}", exc_info=True)
            raise SglangBackendException(
                "error",
                {"__backend_msg": "task stoped for exception: " + str(e)},
            )
        finally:
            # BUG-24 FIX: 正常结束时，在 abort_request 之前就把残页 publish 给 MM。
            #
            # 背景：decode 最后一页未必满 page_size（例如总 20 token、page_size=64）。
            # 原实现把这页放进 pending_flush，等下一次请求的 cancel_generate /
            # preprocess 拿锁时才 flush。但此时本请求的 engine slot 早已被
            # abort_request 释放，MM publish 出去的 page_id → slot 映射指向的
            # 内存已被引擎复用/脏掉。下一轮用 prefix_len=20 复用该残页时，
            # 引擎读到的 KV 不是真实的 round 0 结果，decode 产出乱码。
            #
            # 修复：finish_normally 且 pending_flush 有残余 → 在锁内构造
            # pending_flush、立刻调用 _flush_pending_decode，把残页在 engine
            # 释放 slot 之前固定到 MM 的 kv_cache 副本里。_flush_pending_decode
            # 会自行清空 pending_flush。
            #
            # BUG-25 FIX 补充：抢占路径已经在 decode 循环里（仍持锁、abort 之前）
            # 完成 early-flush 并置位 _early_flushed=True，此处的 finish_normally
            # 分支仅覆盖"正常结束"。异常退出（_early_flushed 仍为 False 且非
            # finish_normally）由后续 pending_flush 写入 + cancel_generate 兜底。
            # BUG-28 FIX: recompute 帧下 acc_pending_tensor_dict 为空（history_info
            # 已持有完整历史，无需重复写），但仍需把"纯历史前缀 hash"对应的 page_id
            # publish 到 kv_cache，否则后续 extend 帧的 prefix_unpad_page_id 查询必然 MISS。
            # 触发条件放宽：recompute 帧即使 acc_pending_tensor_dict 为空也进入。
            #
            # BUG-INTERMEDIATE-FLUSH FIX: intermediate frame（多模态 modality fanout 中间帧，
            # 如 image prefill 帧）同样不产出 decode tensor（acc_pending_tensor_dict 为空），
            # 但其 prefill 写入的 kv_cache pages（unmatch_slots 中在 decode loop 里只 publish
            # 了第一页，剩余 1023 页在 last_hash_ids 中等待 flush）必须在此完成 publish，
            # 否则下一帧（generate 最终帧）的 prefix_full_page_count（1157 页）中有 1024 页
            # 无法 match，触发 "match_slots(133) < prefix_full_page_count(1157)" 断言。
            # 修复：将 _is_intermediate_frame 加入触发条件，与 _is_recompute_frame 对称。
            _need_early_flush = (
                (not _early_flushed)
                and finish_normally
                and len(last_hash_ids) > 0
                and (bool(acc_pending_tensor_dict) or _is_recompute_frame or _is_intermediate_frame)
            )
            if _need_early_flush:
                decode_remainder_len = len(last_hash_ids) - prefill_hash_prefix_len
                _committed_step = _history_info_write_cursor  # BUG-48 FIX
                pending_tensor_dict_early = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
                    for k, v in acc_pending_tensor_dict.items()
                }
                try:
                    with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as _sc:
                        _sc.pending_flush = PendingFlushData(
                            last_hash_ids=list(last_hash_ids),
                            prefill_hash_prefix_len=prefill_hash_prefix_len,
                            global_params_tensor_dict=pending_tensor_dict_early,
                            last_page_id=last_page_id,
                            committed_step=_committed_step,
                            unmatch_slots=unmatch_slots,
                            next_unmatch_idx=next_unmatch_idx,
                            prefix_len=prefix_len,
                            session_id=session_id,
                            rid=rid,
                            kv_cache_publish_end=(prefill_len if _is_prefill_role else None),
                        )
                        self._flush_pending_decode(_sc, caller=f"generate-finish-{rid}")
                        # 残页已 publish，pending_flush 已清空；置位后续不再重复写入
                        _early_flushed = True
                        logger.info(
                            f"[generate] session={session_id} rid={rid} "
                            f"early-flushed {len(last_hash_ids)} hash_ids "
                            f"(decode_part={decode_remainder_len}) to kv_cache "
                            f"before abort_request is_recompute_frame={_is_recompute_frame}"
                        )
                        # BUG-1 FIX: history_info / kv_cache 都已 publish，
                        # prefill 角色之前缓存的 output_dict 现在可以安全 yield。
                        # decode 端读 get_session_info 时 end_len 已稳定到 prefill_len+1，
                        # 不再触发 "len != prefill_len" fallback。
                        if _is_prefill_role and _pending_yield_buffer:
                            _to_yield = list(_pending_yield_buffer)
                            _pending_yield_buffer.clear()
                            for part_out in _to_yield:
                                yield part_out
                except Exception as _e:
                    logger.warning(
                        f"[generate] early _flush_pending_decode failed: {_e}; "
                        f"falling back to post-abort pending_flush"
                    )
                    # _early_flushed 保持 False（由外层初始化），走兜底路径

            for _rid in running_rids:
                self.engine.tokenizer_manager.abort_request(_rid)
            # ── 清空 active_generate_rid，避免 cancel_generate 在此之后误 abort ──
            try:
                with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as _sc:
                    if _sc.active_generate_rid == rid:
                        _sc.active_generate_rid = ""
            except Exception as _e:
                logger.warning(f"[generate] failed to clear active_generate_rid: {_e}")
            # ── 残余数据写入 pending_flush（由 preprocess 在 session lock 内消费）──
            #
            # 设计原理：
            #   generate decode 循环的每次 `with get_session_lock` 块已经在锁内将
            #   当前残余数据写入 `session_cache_info.pending_flush`。
            #   但 `finally` 在 `yield` 之外执行，此时可能无法拿到 session_cache_info
            #   的引用（asyncio 生成器被外部 cancel 后上下文变量可能已失效）。
            #
            #   因此 finally 里通过 `get_session_lock` 重新拿锁，确保把最终残余
            #   状态（`last_hash_ids` / `global_params_tensor_dict`）写入
            #   `pending_flush`，供 preprocess 消费并主动 flush。
            #
            # 触发条件：
            #   finish_normally → 正常生成结束，末尾残页需要 flush
            # cancel hook 触发的中止（cancel_generate 内 abort_request → engine
            # 在下一次 iter yield finish_reason=abort）走 finish_reason 分支，
            # 同样会把 finish_normally 置位（见下方分支）。无 finish_reason 的
            # 普通 interrupt（_interrupt_event）则不会进入此分支，由 cancel_generate
            # 钩子内的 _flush_pending_decode 兜底。
            # BUG-14 FIX: finally 块也使用 acc_pending_tensor_dict，而非 global_params_tensor_dict。
            # BUG-24 FIX: finish_normally 路径已在 abort_request 之前 early-flush；
            # 这里仅处理 early-flush 失败的兜底路径。
            if (not _early_flushed) and finish_normally and len(last_hash_ids) > 0 and acc_pending_tensor_dict:
                # BUG-19 FIX: 与 decode 循环中的 pending_flush 写入一致，
                # 使用 decode_remainder_len 修正 committed_step。
                decode_remainder_len = len(last_hash_ids) - prefill_hash_prefix_len
                _committed_step = _history_info_write_cursor  # BUG-48 FIX
                pending_tensor_dict = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else list(v))
                    for k, v in acc_pending_tensor_dict.items()
                }
                logger.info(
                    f"[generate] session={session_id} rid={rid} "
                    f"writing {len(last_hash_ids)} hash_ids (decode_part={decode_remainder_len}) "
                    f"to pending_flush (finish_normally={finish_normally})"
                )
                with self.get_session_lock(session_id, job_name="generate", cls=SglangSessionJobData) as _sc:
                    _sc.pending_flush = PendingFlushData(
                        last_hash_ids=list(last_hash_ids),
                        prefill_hash_prefix_len=prefill_hash_prefix_len,
                        global_params_tensor_dict=pending_tensor_dict,
                        last_page_id=last_page_id,
                        committed_step=_committed_step,
                        unmatch_slots=unmatch_slots,
                        next_unmatch_idx=next_unmatch_idx,
                        prefix_len=prefix_len,
                        session_id=session_id,
                        rid=rid,
                        kv_cache_publish_end=(prefill_len if _is_prefill_role else None),
                    )

            # BUG-1 FIX: 兜底 drain。正常 finish_normally 路径下，early-flush 成功时
            # 已经 drain 过，这里 buffer 为空 no-op；early-flush 失败 / 抢占 / 异常退出
            # 路径下，buffer 里可能还有未 yield 的 prefill 帧，必须在 finally 出口
            # 把它们送出去，否则下游图节点收不到 prefill 角色的输出。
            # 此时 history_info / kv_cache 可能未完整 publish，但 decode 端会走
            # "len != prefill_len" fallback 自行重 prefill，仍能恢复，不会丢 token。
            if _is_prefill_role and _pending_yield_buffer:
                _to_yield = list(_pending_yield_buffer)
                _pending_yield_buffer.clear()
                logger.info(
                    f"[generate] session={session_id} rid={rid} "
                    f"tail-drain {len(_to_yield)} buffered prefill frames in finally "
                    f"(early_flushed={_early_flushed} finish_normally={finish_normally})"
                )
                for part_out in _to_yield:
                    yield part_out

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

        # ── 2. 一次引擎合批调用 ───────────────────────────────────────────
        _t0 = time.monotonic()
        ret_dict = await self.engine.embedding_lookup(
            batch_rid,
            text_list=text_list if text_list else None,
            input_ids_list=input_ids_list if input_ids_list else None,
            aux_info={},
        )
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
