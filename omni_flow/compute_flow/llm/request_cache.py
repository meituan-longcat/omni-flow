import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import time
import concurrent
import torch
import threading
import dataclasses
import os

# from sglang.srt.utils import broadcast_wrapper
import torch.distributed as dist
from sglang.srt.server_args import ServerArgs
# from sglang.srt.managers.req import Req
# ScheduleBatch 延迟导入，避免在 scheduler 初始化过程中（schedule_batch 模块尚未完成初始化时）
# 触发循环导入（circular import）。实际使用处在 forward_postprocess_for_pd_decode 方法内。
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.distributed import (
    get_tp_group,
)
from sglang.srt.layers.dp_attention import (
    get_attention_tp_group,
    get_attention_tp_size,
    get_attention_tp_rank,
)

from omni_flow.utils import logging

from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY, HISTORY_INPUT_EMBS_KEY
from omni_flow.utils.utils import dtype_map
from omni_flow.compute_flow.utils.shared_kv_and_weight import SharedKVAndWeightManager
logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.request_cache")

def is_npu() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()

_is_npu = is_npu()

def broadcast_wrapper(tensor_size, group_src, dist_group):
    if not _is_npu:
        return dist.broadcast(tensor_size, group_src=group_src, group=dist_group)
    else:
        return dist.broadcast(tensor_size, src=group_src, group=dist_group)


def parse_cache_name_dtype_dim(request_cache_name_dtype_dim):
    request_cache_name_dtype_dim_new = []
    for name_dtype_dim_str in request_cache_name_dtype_dim:
        name_dtype_dim_list = name_dtype_dim_str.split(",")
        assert len(name_dtype_dim_list) == 3
        name = name_dtype_dim_list[0]
        dtype = dtype_map(name_dtype_dim_list[1])
        dim = int(name_dtype_dim_list[2])
        cache_name_dtype_dim = (name, dtype, dim)
        request_cache_name_dtype_dim_new.append(cache_name_dtype_dim)
    return request_cache_name_dtype_dim_new

@dataclasses.dataclass
class RequestCacheInitInfo:
    name: str
    dtype: torch.dtype
    # lenth: int
    dim: int
    tensor: Optional[torch.Tensor] = None


@dataclasses.dataclass
class ExtendCustomMaskCtx:
    """Backend-supplied context for an extend custom-mask builder.

    Carries everything a builder needs from the attention backend so the
    builder stays free of backend internals: the run device, the backend's
    pre-allocated ``mask_indptr`` buffer (may be ``None``), and whether the
    deterministic 1-stage unified kernel is active (builders that target the
    2-stage extend-column layout should bail out under deterministic mode).
    """
    device: Any
    mask_indptr_buf: Optional[torch.Tensor]
    enable_deterministic: bool


class RequestCache(SharedKVAndWeightManager):
    """请求级 cache，与请求级 buffer / history info 等业务逻辑挂钩。

    KV/权重共享、同 device barrier 这套基础设施承自基类
    :class:`SharedKVAndWeightManager`，本类仅扩展请求级语义。

    单例由基类的"按真实类做 key"机制提供：``RequestCache.get_instance(...)``
    与 ``SharedKVAndWeightManager.get_instance()`` 互不干扰。
    """

    # ── 通用 extend custom-mask builder 注册表 ───────────────────────────
    # 模型相关的 attention mask 逻辑（如 HunyuanImage-3 的 joint_full）通过这里
    # 注册一个 builder，而不是写死在 sglang fork 的 triton_backend 里。triton
    # 后端经由 ``sglang.srt.mem_cache.request_cache`` 动态 shim 拿到本类实例后
    # 调用 ``build_extend_custom_mask``。注册表是类级的，因此模型模块在 import
    # 期即可注册，无需等单例创建。
    _extend_custom_mask_builders: List[Tuple[str, Callable]] = []

    @classmethod
    def register_extend_custom_mask_builder(cls, name: str, fn: Callable) -> None:
        """Register an extend custom-mask builder under ``name`` (idempotent).

        ``fn`` signature: ``fn(forward_batch, qo_indptr, bs, ctx) -> (mask,
        mask_indptr)`` where ``ctx`` is an :class:`ExtendCustomMaskCtx`. It must
        return ``(None, None)`` when not applicable to the current batch.
        """
        for i, (existing, _) in enumerate(cls._extend_custom_mask_builders):
            if existing == name:
                cls._extend_custom_mask_builders[i] = (name, fn)
                return
        cls._extend_custom_mask_builders.append((name, fn))

    def build_extend_custom_mask(
        self, forward_batch, qo_indptr, bs, *, device,
        mask_indptr_buf, enable_deterministic,
    ):
        """Dispatch to registered builders; first non-(None, None) wins.

        Returns ``(None, None)`` when no builder applies — the attention
        backend then falls back to its default causal extend path.
        """
        if not self._extend_custom_mask_builders:
            return None, None
        ctx = ExtendCustomMaskCtx(
            device=device,
            mask_indptr_buf=mask_indptr_buf,
            enable_deterministic=enable_deterministic,
        )
        for _name, fn in self._extend_custom_mask_builders:
            mask, mask_indptr = fn(forward_batch, qo_indptr, bs, ctx)
            if mask is not None:
                return mask, mask_indptr
        return None, None

    @classmethod
    def get_instance(cls,
            server_args: ServerArgs=None, gpu_id: int=None, run_device = None, create: bool=None):
        with cls._instances_lock:
            inst = cls._instances.get(cls)
            if inst is None:
                # 首次创建必须提供完整配置
                if all(p is None for p in [server_args, gpu_id, create, run_device]):
                    raise ValueError("首次创建 RequestCache 实例时，必须提供所有配置参数")
                inst = cls(server_args, gpu_id=gpu_id, run_device=run_device, create=create)
                cls._instances[cls] = inst
                return inst
            if not all(p is None for p in [server_args, gpu_id, run_device, create]):
                raise ValueError("已经创建，无需传递参数")
            return inst

    def __init__(self,
            server_args: ServerArgs, gpu_id: int, run_device, create: bool):
        # 基类构造里建立 self.params_manager = MemoryManagerClient()
        super().__init__()

        self.server_args = server_args
        self.enable_request_cache = server_args.enable_request_cache
        # 外部 MM-backed 全局 KV pool 开关（与 enable_request_cache 正交）。
        # sglang memory_pool._alloc/_free_kv_cache 通过本属性判断 KV buffer 是否
        # 走 MM 共享分配。缺省读 server_args；老配置无该字段时按 False。
        self.enable_omni_kv_cache = bool(
            getattr(server_args, "enable_omni_kv_cache", False)
        )
        self.page_size = server_args.page_size
        self.buffer_max_seq_len = server_args.chunked_prefill_size * server_args.max_running_requests
        self.cache_device = "cpu"
        self.run_device = run_device

        request_cache_config = json.loads(server_args.request_cache_config)
        all_cache_info = parse_cache_name_dtype_dim(request_cache_config["request_cache_name_dtype_dim"])
        self.input_keys = request_cache_config["request_cache_input_names"]
        self.output_keys = request_cache_config["request_cache_output_names"]
        self.server_output_keys = request_cache_config["request_cache_server_output_names"]
        for key in self.input_keys:
            if key not in self.output_keys:
                assert False, f"output_keys must have all input_keys: {self.output_keys} {self.input_keys}"
        for key in self.server_output_keys:
            if key not in self.output_keys:
                assert False, f"output_keys must have all server_output_keys: {self.output_keys} {self.server_output_keys}"
        input_cache_init_info_list = []
        output_cache_init_info_list = []
        self.input_cache_init_info_map = {}
        for (name, dtype, dim) in all_cache_info:
            if name in self.input_keys:
                input_cache_init_info_list.append(RequestCacheInitInfo(name=name, dtype=dtype, dim=dim))
                self.input_cache_init_info_map[name] = RequestCacheInitInfo(name=name, dtype=dtype, dim=dim)
            if name in self.output_keys:
                output_cache_init_info_list.append(RequestCacheInitInfo(name=name, dtype=dtype, dim=dim))

        _dataflow_logger.debug(f"RequestCache init input_cache_init_info_list:{input_cache_init_info_list} output_cache_init_info_list {output_cache_init_info_list} buffer_max_seq_len:{self.buffer_max_seq_len} input_keys:{self.input_keys} output_keys:{self.output_keys} server_output_keys:{self.server_output_keys}")
        # input_cache_init_info_list.append(RequestCacheInitInfo(name=HISTORY_INPUT_IDS_KEY, dtype=torch.int32, dim=1))
        # output_cache_init_info_list.append(RequestCacheInitInfo(name=HISTORY_INPUT_IDS_KEY, dtype=torch.int32, dim=1))
        self.input_cache_init_info_list = input_cache_init_info_list
        self.output_cache_init_info_list = output_cache_init_info_list

        self.embedding_lookup_stream = None
        self.overlap_future_buffer_len = 0

    '''
    fluent llm inner use
    '''
    def init_buffer(self, model_config, model, model_runner):
        self.input_buffer_tensor_map = {}
        for cache_init_info in self.input_cache_init_info_list:
            if cache_init_info.name in ["input_ids"]:
                continue
            tensor = torch.empty((self.buffer_max_seq_len, cache_init_info.dim), dtype=cache_init_info.dtype, device=self.run_device)
            self.input_buffer_tensor_map[cache_init_info.name] = tensor
        self.model_config = model_config
        self.model = model
        self.model_runner = model_runner

        self.tp_group = get_tp_group()
        self.tp_rank = torch.distributed.get_rank(group=self.tp_group.device_group)
        self.tp_size = torch.distributed.get_world_size(group=self.tp_group.device_group)

        self.attn_tp_group = get_attention_tp_group()
        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()

        # CP（context parallel）：各 cp rank 负责不同 token 段，KV 按 page_id 轮询切分
        # （page_id % cp_size == cp_rank）。分层发布时需据此只发布本 cp rank 自己的
        # page。get_attention_cp_* 在未启用 CP 时返回 (rank=0, size=1)，退化为「全发」。
        try:
            from sglang.srt.layers.dp_attention import (
                get_attention_cp_rank, get_attention_cp_size,
            )
            self.attn_cp_rank = get_attention_cp_rank()
            self.attn_cp_size = get_attention_cp_size()
        except Exception:
            self.attn_cp_rank = 0
            self.attn_cp_size = 1

        self.embedding_lookup_stream = torch.get_device_module(self.run_device).Stream()
        # logger.info(f"read_from_request_cache attn_tp_rank:{attn_tp_rank} {attn_tp_size} {tp_rank} {tp_size}")

        return self

    def _install_kv_layer_publish_hook(self, model_runner) -> None:
        """在 KV pool 的 set_kv_buffer / set_mla_kv_buffer 外包一层：每写完一层，调用
        notify_kv_layer_done(layer_id - start_layer) 推进逐层进度，驱动后台 publish
        worker 逐层发布（真正的前向内按层 overlap——sglang PD 本身不做这个）。

        为何 monkeypatch 而非改 sglang：
          * sglang 是 git submodule，直接改 memory_pool.py 会在 submodule reset 时丢失；
          * set_kv_buffer 是逐层 KV 写的唯一边界，没有更上层的单一 choke point；
          * sglang 自带的 layer_transfer_counter（LayerDoneCounter）只服务 **hicache 的
            KV 加载**（cache_controller.start_loading 里 .complete()），前向 prefill
            **写** KV 时根本不触发它，且它是 CUDA event（GPU 流序）而非 Python 线程信号，
            无法用于本处「某层已写→通知 Python worker」的语义。故必须自建。
        钩子只做内存态的 notify（cond 锁 + int），对前向零阻塞；异常一律吞掉。

        仅在 **layer 模式**安装：chunk 模式（默认）不需要逐层信号，worker 在 forward
        结束后一次性发布所有层，装钩子只是徒增每层写 KV 的开销。
        """
        if not self._kv_publish_enabled() or self._kv_publish_mode() != "layer":
            return
        try:
            pool = getattr(model_runner, "token_to_kv_pool", None)
            if pool is None:
                return
            if getattr(pool, "_omni_kv_layer_hook_installed", False):
                return
            rc = self
            import types as _types
            for meth_name in ("set_kv_buffer", "set_mla_kv_buffer"):
                orig = getattr(type(pool), meth_name, None)
                if orig is None or not callable(orig):
                    continue

                def _make_wrapper(_orig):
                    def _wrapped(self_pool, layer, *args, **kwargs):
                        ret = _orig(self_pool, layer, *args, **kwargs)
                        try:
                            lid = getattr(layer, "layer_id", None)
                            if lid is not None:
                                # layer.layer_id 是**绝对**层号（make_layers 下 PP rank
                                # 的 idx 从 start_layer 起算，如 rank1 为 14..26）；而
                                # pool.start_layer 也是绝对 PP 起始层。二者相减 = 本 shard
                                # 内的**相对**偏移 [0..N-1]，正好对齐 worker 侧 wait_kv_layer
                                # 的 (relative layer_id - min(layer_ids)=0)。
                                # 注意：不能用 min(register_kv_layer_ids)——那是相对层号、
                                # min=0，用它减绝对 layer_id 会在 PP 下偏移错位。
                                rc.notify_kv_layer_done(
                                    int(lid) - int(getattr(self_pool, "start_layer", 0))
                                )
                        except Exception:
                            pass
                        return ret
                    return _wrapped

                # 绑定到实例（避免污染类：不同 role 的 pool 类型可能共享）。
                setattr(pool, meth_name, _types.MethodType(_make_wrapper(orig), pool))
            pool._omni_kv_layer_hook_installed = True
            logger.info(
                f"[kv-publish] installed set_kv_buffer layer hooks on "
                f"{type(pool).__name__} (start_layer="
                f"{getattr(pool, 'start_layer', 0)})"
            )
        except Exception as e:
            logger.warning(f"[kv-publish] failed to install kv layer hook: {e}")
    
    def init_overlap_future_buffer(self, overlap_future_buffer_len:int):
        self.overlap_future_buffer_len = overlap_future_buffer_len
        self.overlap_future_buffer_map = {}
        for cache_init_info in self.input_cache_init_info_list:
            if cache_init_info.name in ["input_ids"]:
                continue
            tensor = torch.empty((overlap_future_buffer_len, cache_init_info.dim), dtype=cache_init_info.dtype, device=self.run_device)
            self.overlap_future_buffer_map[cache_init_info.name] = tensor

    def embedding_lookup(self, rid, input_ids_list, kwargs={}):
        if not hasattr(self.model, "embedding_lookup"):
            return None

        ret_dict = {}
        # _dataflow_logger.debug(f"embedding_lookup input_ids:{input_ids_list} kwargs:{kwargs} {self.run_device}")
        with torch.get_device_module(self.run_device).stream(self.embedding_lookup_stream):
            try:
                emb = self.model.embedding_lookup(input_ids_list, device=self.run_device, kwargs=kwargs)
                tensor_list = []
                tensor_len = []
                if isinstance(emb, torch.Tensor):
                    tensor_len = [len(input_ids) for input_ids in input_ids_list]
                    assert emb.shape[0] == sum(tensor_len), f"emb.shape[0] {emb.shape} != sum(tensor_len) {tensor_len} {sum(tensor_len)}"
                    embs = emb
                else:
                    assert isinstance(emb, list)
                    for idx, input_ids in enumerate(input_ids_list):
                        assert emb[idx].shape[0] == len(input_ids), f"emb[idx].shape[0] {emb[idx].shape[0]} == len(input_ids) {len(input_ids)}"
                        tensor_list.append(emb[idx][:len(input_ids)])
                        tensor_len.append(len(input_ids))
                    embs = torch.concat(tensor_list)
                if self.attn_tp_rank == 0:
                    input_ids_concat = []
                    input_ids_offset = [0]
                    for input_ids in input_ids_list:
                        input_ids_concat.extend(input_ids)
                        input_ids_offset.append(len(input_ids_concat))
                    input_ids_concat = torch.tensor(input_ids_concat, dtype=torch.int32, device=self.cache_device)
                    input_ids_tensor = self.params_manager.create_output("input_ids", req_id=rid, session_id="", shape=(len(input_ids_concat),), dtype=torch.int32, device=self.cache_device)
                    input_ids_tensor[:] = input_ids_concat
                    input_ids_offset = torch.tensor(input_ids_offset, dtype=torch.int32, device=self.cache_device)
                    input_ids_offset_tensor = self.params_manager.create_output("input_ids_offset", req_id=rid, session_id="", shape=(len(input_ids_offset),), dtype=torch.int32, device=self.cache_device)
                    input_ids_offset_tensor[:] = input_ids_offset
                    input_embs_tensor = self.params_manager.create_output("input_embs", req_id=rid, session_id="", shape=embs.shape, dtype=embs.dtype, device=self.cache_device)
                    input_embs_tensor[:] = embs.to(input_embs_tensor.device)
                    ret_dict["input_ids"] = input_ids_tensor
                    ret_dict["input_ids_offset"] = input_ids_offset_tensor
                    ret_dict["embs"] = input_embs_tensor
                    ret_dict = self.params_manager.wrap_output_for_return(ret_dict)
                _dataflow_logger.debug(f"embedding_lookup ret_dict:{ret_dict}")
                sync_tensor = torch.zeros((1), device=self.run_device)
                broadcast_wrapper(sync_tensor, 0, self.attn_tp_group.device_group)
            except Exception as e:
                logger.error(f"embedding_lookup raise error : {e}", exc_info=True)
                return None
        return ret_dict

    @staticmethod
    def _get_extra_info(raw) -> dict:
        """从 input_extra_infos 中安全地取出单条 extra_info dict。

        sglang 发送单条请求（is_single=True）时，input_extra_infos 会以原始 dict 形式
        透传到 Req.input_extra_infos；而批量请求路径中它是 List[Dict]，代码通过 [0] 取
        第一条。此方法统一处理两种情况，避免 dict[0] 触发 KeyError。
        """
        if raw is None:
            return {}
        if isinstance(raw, list):
            return raw[0] if raw else {}
        # 直接是 dict
        return raw

    def patch_req_info(self, recv_req):
        extra_info = self._get_extra_info(recv_req.input_extra_infos)
        if "omni_flow" not in extra_info:
            logger.info(f"[ERROR][{recv_req.input_extra_infos}] omni_flow read input_extra_infos error")
            raise ValueError(f"omni_flow info not found in {recv_req.input_extra_infos}")
        rid = recv_req.rid
        omni_flow_info = extra_info["omni_flow"]
        session_id = omni_flow_info["session_id"]
        prefix_len = omni_flow_info["prefix_len"]
        extend_len = omni_flow_info["extend_len"]
        prefill_len = omni_flow_info["prefill_len"]
        max_new_tokens = omni_flow_info["max_new_tokens"]
        # paged_hash_ids = self.params_manager.get_global_params("history_paged_hash_ids", session_id=session_id, req_id=rid, tolist=True)
        # paged_hash_ids = omni_flow_info["paged_hash_ids"]
        # new_paged_hash_ids = omni_flow_info["new_paged_hash_ids"]
        # read_page_count = math.ceil(prefill_len / self.page_size)
        # omni_flow_info["paged_hash_ids"] = paged_hash_ids[read_page_count:] + new_paged_hash_ids
        # total_page_count = math.ceil((prefill_len + extend_len + max_new_tokens) / self.page_size)
        # if len(omni_flow_info["paged_hash_ids"]) != total_page_count:
        #     logger.error(f"patch_req_info paged_hash_ids error {len(paged_hash_ids)} != {total_page_count}") 
        # BUG-28 FIX: 显式传 end_len=prefill_len，防止 server 端在未指定 end_len 时
        # 从 Redis session metadata 里读到旧的 total_len。服务重启后 Redis 的
        # session meta 可能残留上一轮的 total_len（物理 slot 已无数据），MM 会按旧
        # total_len 返回比 prefill_len 多的 token（空/脏数据），导致：
        #   1. sglang scheduler 以错误的 input_ids 长度做 prefill（#new-token 膨胀）
        #   2. read_from_request_cache 的 tensor shape mismatch 崩溃
        # history_info 输入通路：仅当本 Role 绑定了 history_info（backend 注入了
        # HISTORY_INPUT_IDS_KEY 到 input_keys）时才从 history_info 读回 input_ids。
        # 否则跳过——input_ids 由 SglangBackend.generate 直接喂给 engine
        # （不再走 [0,0] dummy + history 回填的老路）。
        if HISTORY_INPUT_IDS_KEY in self.input_keys:
            input_ids = self.params_manager.get_global_params(
                "history_info",
                sub_names_list=[[HISTORY_INPUT_IDS_KEY]],
                session_id=session_id, req_id=rid,
                end_len=prefill_len,
                tolist=True,
            )
            assert len(input_ids) > 0, f"patch_req_info input_ids error {len(input_ids)} == 0 {session_id}"
            if len(input_ids) != prefill_len:
                logger.error(f"patch_req_info input_ids error {len(input_ids)} != {prefill_len}")
                # assert False
            recv_req.input_ids = input_ids
        if "slots" in omni_flow_info:
            slots = omni_flow_info["slots"]
            omni_flow_info["slots"] = slots
        # output_tensors 由 backend（SglangBackend.generate）在请求起点创建一次并
        # 随 input_extra_infos 下发（AllocationInfo 形态）。backend 与本 scheduler
        # 子进程共享同一 MM role/instance 与共享内存池，故这里用 get_real_tensor
        # 把 AllocationInfo 解回同一物理内存的实 tensor 视图，供
        # read_/write_to_request_cache 回写。不再在 scheduler 侧创建。
        # L1/L2（backend 未声明 output_keys）不下发本键——不解包、不报错。
        if "output_tensors" in omni_flow_info:
            omni_flow_info["output_tensors"] = self.params_manager.get_real_tensor(
                omni_flow_info["output_tensors"]
            )

    @staticmethod
    def _kv_publish_enabled() -> bool:
        """分层/分片发布总开关。默认开启；``OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH=0`` 关闭。"""
        return os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", "1") == "1"


    @staticmethod
    def _kv_publish_mode() -> str:
        """发布粒度模式：
          * ``chunk``（默认，对齐 sglang PD）：forward 结束后 per-chunk 投递整段 prefill，
            后台 worker 循环所有层一次性发布（不等逐层信号）；实现简单、无前向内钩子。
          * ``layer``：forward 开始入队，worker 随 set_kv_buffer 的逐层完成信号逐层发布，
            与后续层计算重叠（PD 本身不做，属本项目自研的更细粒度 overlap）。
        由 ``OMNI_FLOW_KV_PUBLISH_MODE`` 控制，取值 ``chunk`` / ``layer``，默认 ``chunk``。
        """
        m = os.environ.get("OMNI_FLOW_KV_PUBLISH_MODE", "chunk").strip().lower()
        return m if m in ("chunk", "layer") else "chunk"

    def read_from_request_cache_wrapper(self, forward_batch, new_output_dict=False):
        # ── 分层发布（layer-wise 模式）：在 forward **开始**处入队，worker 随
        #    set_kv_buffer 逐层完成信号逐层发布，与后续层计算重叠。
        #    chunk 模式（默认）不在这里入队——它在 forward 结束的 write_to_request_cache
        #    里 per-chunk 投递（对齐 sglang PD）。
        if (forward_batch.forward_mode.is_extend()
                and self._kv_publish_enabled()
                and self._kv_publish_mode() == "layer"):
            # 惰性安装 set_kv_buffer 钩子：init_buffer 阶段 token_to_kv_pool 尚未创建
            # （sglang 在 init_buffer 之后才 init_memory_pool），故那里装不上。这里是
            # forward，pool 一定已存在；幂等（pool._omni_kv_layer_hook_installed 去重）。
            self._install_kv_layer_publish_hook(self.model_runner)
            self._maybe_enqueue_layerwise_at_forward_start(forward_batch)
        if forward_batch.forward_mode.is_decode():
            self.read_from_request_cache(
                forward_batch,
                forward_batch.batch_size,
                [seq_len - 1 for seq_len in forward_batch.seq_lens_cpu.tolist()],
                [1] * forward_batch.batch_size,
                forward_batch.reqs,
            )
        elif forward_batch.forward_mode.is_extend():
            self.read_from_request_cache(
                forward_batch,
                forward_batch.batch_size,
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
                forward_batch.reqs,
            )
        elif forward_batch.forward_mode.is_idle():
            total_len = len(forward_batch.positions)
            assert forward_batch.batch_size == total_len
            self.read_from_request_cache(
                forward_batch,
                forward_batch.batch_size,
                [0] * forward_batch.batch_size,
                [1] * forward_batch.batch_size,
                [None] * forward_batch.batch_size,
            )

    def cuda_graph_capture_one_batch(self, forward_batch, extend_lens):
        extend_lens_sum = sum(extend_lens)
        ret_tensor_dict = {}
        for key, value in self.input_buffer_tensor_map.items():
            part_value = value[:extend_lens_sum]
            ret_tensor_dict[key] = part_value
        # logger.info(f"read_from_request_cache: ret_tensor_dict:{ret_tensor_dict}")
        setattr(forward_batch, f"request_cache_input", ret_tensor_dict)
        if hasattr(self.model, "capture_one_decode"):
            self.model.capture_one_decode(forward_batch, self.model_runner)
        return ret_tensor_dict

    def cuda_graph_replay(self, forward_batch, bs, prefix_lens, extend_lens, reqs):
        return self.read_from_request_cache(forward_batch, bs, prefix_lens, extend_lens, reqs)

    def _copy_from_global_params(self, session_id, rid, to_tensor_dict, from_offset, to_offset, lenth):
        tensor_buffer = {}
        for cache_init_info in self.input_cache_init_info_list:
            if cache_init_info.name not in ["input_ids"]:
                to_tensor = to_tensor_dict[cache_init_info.name][to_offset:to_offset+lenth]
                tensor_buffer[cache_init_info.name] = to_tensor
            else:
                tensor_buffer[cache_init_info.name] = None
        self.params_manager.get_global_params("history_info", session_id=session_id, req_id=rid,
            tensor_buffer=tensor_buffer, start_len=from_offset, end_len=from_offset+lenth)
            

    def _copy_tensor(self, from_tensor_dict, to_tensor_dict, tensor_keys, from_offset, to_offset, lenth):
        for input_key in tensor_keys:
            to_tensor = to_tensor_dict[input_key]
            from_tensor = from_tensor_dict[input_key]
            # logger.info(f"copy_tensor {input_key=} {from_offset=} {to_offset=} {lenth=}")
            # 防御性 bounds clamp：正常契约下 output_tensors 为 (max_new_tokens, dim)、
            # decode 每步 lenth=1 且 to_offset<max_new_tokens，恒在界内，safe==lenth，
            # 无行为变化、无日志。此处仅兜底引擎异常超产 / 极端 chunking 导致
            # to_offset+lenth（或 from_offset+lenth）越过 buffer 行数的情形——把原本
            # PyTorch 抛出的难定位 shape-mismatch 变成截断 + 明确告警，避免静默/隐晦崩溃。
            # from/to 两端都是 tensor（.to(device) 依赖），len() 等价 .shape[0]。
            safe = min(lenth, len(to_tensor) - to_offset, len(from_tensor) - from_offset)
            if safe < lenth:
                logger.warning(
                    f"_copy_tensor bounds clamp: key={input_key} to_offset={to_offset} "
                    f"from_offset={from_offset} lenth={lenth} -> {safe} "
                    f"(to_rows={len(to_tensor)} from_rows={len(from_tensor)})"
                )
            if safe <= 0:
                continue
            to_tensor[to_offset:to_offset+safe] = from_tensor[from_offset:from_offset+safe].to(to_tensor.device)

    def read_from_request_cache(self, forward_batch, bs, prefix_lens, extend_lens, reqs):
        # input_keys 为空（本 Role 未绑定任何 history_info 输入通路）时无需回读：
        # input_ids 已由 SglangBackend 直接喂入 engine，模型也没有 request_cache_input
        # 依赖。直接置空并返回，避免空 buffer 广播 / history_info 读取。
        if not self.input_keys:
            setattr(forward_batch, "request_cache_input", {})
            return {}
        output_prefix = 0
        need_broadcast = False
        # global_state = [None for _ in range(bs)]
        assert bs == len(prefix_lens), f"ERROR {bs} != {len(prefix_lens)}"
        assert bs == len(extend_lens), f"ERROR {bs} != {len(extend_lens)}"
        extend_lens_sum = sum(extend_lens)
        for idx, (req, prefix_len, extend_len) in enumerate(zip(reqs, prefix_lens, extend_lens)):
            if req is None:
                # is_idle / cuda_graph_replay padding slot — no real request to copy from.
                output_prefix += extend_len
                continue
            input_extra_infos = self._get_extra_info(req.input_extra_infos)
            output_prefix += extend_len
            if "omni_flow" not in input_extra_infos:
                logger.info(f"[WARNING][{req.input_extra_infos}] omni_flow read input_extra_infos error")
                return
            rid = req.rid
            session_id = input_extra_infos["omni_flow"]["session_id"]
            prefill_len = input_extra_infos["omni_flow"]["prefill_len"]
            # input_tensor = input_extra_infos["omni_flow"]["input_tensor"]
            output_tensors = input_extra_infos["omni_flow"]["output_tensors"]

            input_extend_len = 0
            output_extend_len = 0
            input_prefix_len = 0
            output_prefix_len = 0
            if prefix_len < prefill_len:
                input_prefix_len = prefix_len
                if prefix_len + extend_len > prefill_len:
                    input_extend_len = prefill_len - prefix_len
                    output_prefix_len = prefill_len
                    output_extend_len = prefix_len + extend_len - prefill_len
                else:
                    input_extend_len = extend_len
                    output_prefix_len = 0
                    output_extend_len = 0
            else:
                output_extend_len = extend_len
                output_prefix_len = prefix_len

            # logger.info(f"read_from_request_cache {req.rid=} {prefill_len=} {prefix_len=} {extend_len=} {input_extend_len=} {output_extend_len=} {input_prefix_len=} {output_prefix_len=}")
            if input_extend_len > 0:
                # need_broadcast 需要在所有 rank 上都设为 True，
                # broadcast_wrapper 是集体操作，必须所有 rank 一起调用
                need_broadcast = True
                if self.attn_tp_rank == 0:
                    self._copy_from_global_params(session_id, rid, self.input_buffer_tensor_map, input_prefix_len, output_prefix - input_extend_len - output_extend_len, input_extend_len)
            if output_extend_len > 0:
                # 同上，need_broadcast 在所有 rank 设为 True
                need_broadcast = True
                if self.attn_tp_rank == 0:
                    self._copy_tensor(output_tensors, self.input_buffer_tensor_map, self.input_keys, output_prefix_len-prefill_len, output_prefix - output_extend_len, output_extend_len)

            # logger.info(f"read_from_request_cache cache_offset:{len(cache_offset)} output_offset:{len(output_offset)} cache_offset2:{cache_offset2} output_offset2:{output_offset2} ")
            # {self.output_ids_tmp_tensor.shape if self.output_ids_tmp_tensor is not None else None} {self.output_embs_tmp_tensor.shape if self.output_embs_tmp_tensor is not None else None} {self.buffer_tmp_tensor_index_map}

        ret_tensor_dict = {}
        for key, value in self.input_buffer_tensor_map.items():
            if key not in self.input_keys:
                continue
            part_value = value[:extend_lens_sum]
            if self.attn_tp_size > 1 and need_broadcast:
                broadcast_wrapper(part_value, 0, self.attn_tp_group.device_group)
            ret_tensor_dict[key] = part_value
        # logger.info(f"read_from_request_cache: ret_tensor_dict:{ret_tensor_dict}")
        setattr(forward_batch, f"request_cache_input", ret_tensor_dict)
        return ret_tensor_dict

    def write_to_request_cache(self, bs, prefix_lens, extend_lens, reqs, output_ids, output_tensor_dict):
        # output_keys 为空（本 Role 未绑定 history_info 输出通路）时无需回写：
        # 采样结果不需要落进 history_info / kv session。原样返回，跳过 offset_map
        # 计算与 _copy_tensor / append。
        if not self.output_keys:
            return output_ids, output_tensor_dict
        if os.environ.get("OMNI_FLOW_USE_FLUENTLLM", "0") == "1":
            from sglang.srt.managers.req import FINISH_ABORT  # Lazy import to avoid circular dependency
        else:
            from sglang.srt.managers.schedule_batch import FINISH_ABORT

        if self.attn_tp_size > 1:
            finish_req_flag = torch.zeros(bs, dtype=torch.uint8, device=self.run_device)
        else:
            finish_req_flag = torch.zeros(bs, dtype=torch.uint8, device='cpu')
        
        output_prefix = 0
        offset_map = {}
        # cache_offset = []
        # output_offset = []
        # finish_update_fn_list = []
        # buffer_tmp_tensor_index_map = {}
        
        assert bs == len(prefix_lens), f"ERROR {bs} != {len(prefix_lens)}"
        assert bs == len(extend_lens), f"ERROR {bs} != {len(extend_lens)}"
        assert bs == len(reqs), f"ERROR {bs} != {len(reqs)}"
        # prefix_lens = copy.deepcopy(prefix_lens)
        # extend_lens = copy.deepcopy(extend_lens)
        for idx, (req, prefix_len, extend_len) in enumerate(zip(reqs, prefix_lens, extend_lens)):
            input_extra_infos = self._get_extra_info(req.input_extra_infos)
            output_prefix += extend_len
            if req.is_chunked > 0:
                continue
            if "omni_flow" not in input_extra_infos:
                logger.info(f"[WARNING][{req.input_extra_infos}] omni_flow read input_extra_infos error")
                return
            rid = req.rid
            session_id = input_extra_infos["omni_flow"]["session_id"]
            prefill_len = input_extra_infos["omni_flow"]["prefill_len"]
            req_time = input_extra_infos["omni_flow"]["req_time"]
            # input_tensor = req.input_extra_infos["omni_flow"]["input_tensor"]
            output_tensors = input_extra_infos["omni_flow"]["output_tensors"]
            # 不再把 output_tensors 回传到 req.output_extra_info：backend 已在请求
            # 起点自持这批 tensor（同一共享内存），无需每 token 重复 wrap + 跨进程
            # 回传。此处 output_tensors 是 patch_req_info 解回的实 tensor，_copy_tensor
            # 照常回写。

            if session_id not in offset_map or offset_map[session_id][0] <= req_time:
                if session_id in offset_map:
                    if self.attn_tp_rank == 0:
                        finish_req_flag[offset_map[session_id][1]] = 2
                    logger.warning(f"same session id {rid} run in one batch {offset_map[session_id][0]} -> {req_time}")
                offset_map[session_id] = (req_time, idx, output_tensors, prefix_len-prefill_len, output_prefix - extend_len, extend_len)

            # ── 分层发布：prefill 完成（is_chunked<=0）时，把本 req 的整段 prefill KV
            #    投递到后台逐层发布 worker（对齐 sglang PD 的 chunk→transfer_worker）。
            #
            #    多机/多卡拓扑下每个 rank 都必须发布自己那份 layout，不能只让 rank0 发：
            #      * TP：各 rank 的 head_ids 不同 → slice_names_list 不同 →
            #        group_layout_id 不同。一个 page 只有当所有 TP rank 的 layout_id
            #        都到齐（candidate_groups 完整）才算完整；rank0 单发无法凑齐。
            #      * CP：各 CP rank 持有不同的 page/slot，rank0 的 slots 不代表别的 rank。
            #      * 多机：每台机器的 rank 各自持有本地 shard，都要发布自己那份。
            #    RequestCache 按 rank 单独部署，各 rank 用自己的 omni_flow_info（本 rank
            #    的 slots/page_ids）+ 自己的本地 layout（本 rank 的 head 切片 × 本 rank
            #    的层）发布；每 rank 的 layout_id 在凑齐自己的全部 (sub_name,layer) 组合
            #    后由 Lua 晋升为该 layout_id 的完整副本，跨 rank 的最终完整性由既有
            #    candidate_groups 校验兜底。因此这里**不加 rank 过滤**。
            #
            #    时序（对齐 sglang PD）：sglang PD 的 send_kv_chunk 在整段 prefill 前向
            #    完成后（process_batch_result_disagg_prefill）投递整个 chunk 到后台
            #    transfer_worker，worker 再循环所有层做传输——与「下一个 batch 的计算」
            #    重叠。本处同样在 forward 完成后（write_to_request_cache 的
            #    is_chunked<=0）把整段 prefill 投递到后台 _kv_publish_worker，worker 循环
            #    所有层逐层发布 meta。不在 forward 内逐层触发（PD 也不这么做）。
            #
            #    仅 **chunk 模式**（默认）在此 forward 后入队；layer 模式已在 forward
            #    开始处（read_from_request_cache_wrapper）入队，靠 set_kv_buffer 逐层信号
            #    与后续层计算重叠，不再重复入队（_kv_published_rids 也会去重兜底）。
            if self._kv_publish_mode() == "chunk":
                self._maybe_enqueue_prefill_kv_publish(input_extra_infos["omni_flow"], rid)
            elif self._kv_publish_enabled():
                # layer 模式：逐层任务已在 forward 开始处入队并随 set_kv_buffer 信号
                # 逐层发布。forward 到此已完成——做一次 finalize：同步完整发布 + 取消
                # 本 rid 尚未跑完的逐层任务，以完整发布为准，避免异步逐层与后续轮次
                # 的 slot 复用竞争。
                _omni = input_extra_infos["omni_flow"]
                self.finalize_kv_publish_sync(
                    _omni.get("session_id"), rid,
                    _omni.get("page_ids") or [], _omni.get("slots") or [],
                    _omni.get("prefill_len") or 0,
                )


        output_tensor_dict[HISTORY_INPUT_IDS_KEY] = output_ids
        output_keys = output_tensor_dict.keys()
        for k, v in offset_map.items():
            output_tensors = v[2]
            self._copy_tensor(output_tensor_dict, output_tensors, output_keys, v[4], v[3], v[5])
  
        if self.attn_tp_size > 1:
            finish_req_flag = finish_req_flag.cuda()
            broadcast_wrapper(finish_req_flag, 0, self.attn_tp_group.device_group)
            finish_req_flag = finish_req_flag.tolist()
        # need special prefix [REQUEST_CACHE_ERROR]
        for idx, req in enumerate(reqs):
            if finish_req_flag[idx] == 1:
                err_msg = f"[REQUEST_CACHE_ERROR] session changed"
                req.finished_reason = FINISH_ABORT(message=f"{err_msg}")
            if finish_req_flag[idx] == 2:
                err_msg = f"[REQUEST_CACHE_ERROR] round changed"
                req.finished_reason = FINISH_ABORT(message=f"{err_msg}")
        return output_ids, output_tensor_dict

    def resolve_future_input_cache(self, model_worker_batch):
        reqs = model_worker_batch.reqs
        ret_tensor_dict = {}
        bs = len(model_worker_batch.input_ids)
        for name, _ in self.input_cache_init_info_map.items():
            # output_cache_dict 由 save_output_cache 按 sample 实际产出的 key 懒填，
            # input_cache_init_info_map 声明的 key 未必都在其中（如 history_input_ids：
            # 模型 sample 不产，多轮/前缀匹配走 history_info 持久化通路，不经过本
            # buffer）。声明了但未产出的 key 直接跳过——既不存真实值也不存 zero，
            # 存了也是浪费一个无人读的 buffer 槽位。
            if name not in reqs[0].output_cache_dict:
                continue
            cache0 = reqs[0].output_cache_dict[name]
            value = torch.zeros((bs, cache0.shape[1]), dtype=cache0.dtype, device=cache0.device)
            start_idx = 0
            for req in reqs:
                value[start_idx:start_idx+1].copy_(req.output_cache_dict[name])
                start_idx += 1
            ret_tensor_dict[name] = value
        setattr(model_worker_batch, f"request_cache_input", ret_tensor_dict)
        return ret_tensor_dict

    def save_output_cache(self, reqs, output_tensor_dict):
        assert output_tensor_dict is not None, f"output_tensor_dict is None"

        for key, value in output_tensor_dict.items():
            # 存储布局与 input_buffer_tensor_map 一致：单条记录一律 2D [1, dim]。
            # resolve_future_input_cache 依赖 cache0.shape[1] 读 dim。
            value = value.view(len(reqs), -1)
            start_idx = 0
            for req in reqs:
                req.output_cache_dict[key] = value[start_idx:start_idx+1]
                start_idx += 1

    def write_to_request_cache_overlap(self, batch, ids, output_tensor_dict):
        # 调用方 (scheduler_output_processor_mixin.process_batch_result_prefill)
        # 传入的是 ScheduleBatch，不是 ForwardBatch —— ScheduleBatch.batch_size
        # 是方法 (return len(self.reqs))，而 ForwardBatch.batch_size 是 dataclass
        # 字段。历史入参名是 forward_batch 造成误解；这里按实际类型 (ScheduleBatch)
        # 用 len(reqs)/seq_lens_cpu 取 batch 元数据。
        batch_size = len(batch.reqs)
        self.write_to_request_cache(
                batch_size,
                batch.seq_lens_cpu.view(batch_size).tolist(),
                [1] * batch_size,
                batch.reqs,
                ids,
                output_tensor_dict,
            )
    def write_to_request_cache_sample(self, forward_batch, batch_size, next_token_ids, output_tensor_dict, enable_overlap=False):
        if not enable_overlap:
            next_token_ids, output_tensor_dict = self.write_to_request_cache(
                    batch_size,
                    forward_batch.seq_lens_cpu.view(batch_size).tolist(),
                    [1] * batch_size,
                    forward_batch.reqs,
                    next_token_ids,
                    output_tensor_dict,
                )
        return next_token_ids, output_tensor_dict

    def read_from_request_cache_overlap(self, model_worker_batch):
        tmp_forward_batch = self.init_new_for_preprocess(model_worker_batch)
        self.read_from_request_cache_wrapper(tmp_forward_batch, True)
        extend_input_dict = tmp_forward_batch.request_cache_input
        setattr(model_worker_batch, f"request_cache_input", extend_input_dict)
    
    def init_new_for_preprocess(self, batch):
        ret = ForwardBatch(
            forward_mode=batch.forward_mode,
            batch_size=len(batch.seq_lens),
            seq_lens_cpu=batch.seq_lens_cpu,
            reqs=batch.reqs,
            input_ids=None,
            req_pool_indices=None,
            seq_lens=None,
            seq_lens_sum=None,
            out_cache_loc=None,
        )
        # Init position information
        if not ret.forward_mode.is_decode():
            ret.extend_prefix_lens_cpu = batch.extend_prefix_lens
            ret.extend_seq_lens_cpu = batch.extend_seq_lens

        return ret
    
    # alloc_global_params / free_global_params 由基类 SharedKVAndWeightManager 提供，
    # 签名一致。这里仅覆写 alloc_global_params 以在申请 kv_cache buffer 时顺带缓存
    # 本次 alloc 的 buffer 轴（sub_names）与本 shard 持有的 layer_ids，供分层发布
    # publish_kv_layer / 后台发布 worker 复用；其余行为完全委托给基类。
    def alloc_global_params(self, name, sub_names, layer_ids, *args, **kwargs):
        if name == "kv_cache":
            # sub_names 随模型而异（MHA: k_buffer/v_buffer[/scale]，MLA: kv_buffer），
            # layer_ids 是本 shard（PP 切分下可能只占部分层）持有的层号。均在
            # register 内累积去重，避免对模型形态硬编码。
            self.register_kv_sub_names(sub_names)
            self.register_kv_layer_ids(layer_ids)
            # head 分片身份（slice_names_list=[head_ids] 的 head 轴）。base 签名里
            # head_ids 是第 6 个位置参（name,sub_names,layer_ids,page_count,page_size,
            # head_ids）→ 这里 args[2]；也兼容 kwargs 传入。TP 下各 rank 不同，供分层
            # 增量 preload 的「层×head」联合组合发布。
            _head_ids = kwargs.get("head_ids")
            if _head_ids is None and len(args) >= 3:
                _head_ids = args[2]
            self.register_kv_slice_names(_head_ids)
        return super().alloc_global_params(name, sub_names, layer_ids, *args, **kwargs)

    def alloc_page_for_decode(self, req_ids, need_lens, alloc_lens):
        assert False
        # return self.params_manager.alloc_global_params_page_for_decode("kv_cache", req_ids, need_lens, alloc_lens)

    def publish_finished_req(self, req, total_token_len):
        # session_id = req.input_extra_infos["omni_flow"]["session_id"]
        # req_rid = req.rid
        # total_page_count = math.ceil(total_token_len / self.page_size)
        # pulished_page_count = req.input_extra_infos["omni_flow"].get("pulished_page_count", 0)
        # page_ids = req.input_extra_infos["omni_flow"]["paged_hash_ids"][pulished_page_count:total_page_count]
        # slots = req.input_extra_infos["omni_flow"]["slots"][pulished_page_count:total_page_count]
        # prefix_len = pulished_page_count * self.page_size
        # ret = self.params_manager.publish_global_params("kv_cache", session_id, req_rid, page_ids, slots, prefix_len, total_token_len)
        # req.input_extra_infos["omni_flow"]["pulished_page_count"] = total_page_count
        # return ret
        pass

    def publish_unfinished_req(self, req, total_token_len):
        return self.publish_finished_req(req, total_token_len)

    # ── 分层/分片发布桥接 ────────────────────────────────────────────────────
    # 把 sglang 侧「某片 KV 已写完」（通常是某一层）的信号桥接到 data_flow 的分片
    # 发布接口。kv_cache 的完整 layout 为 sub_names_list=[sub_names, layer_ids]，其中
    # sub_names 是 alloc 时传入的 buffer 轴，随模型而异（MHA 为 ['k_buffer','v_buffer']
    # 甚至含 scale buffer，MLA 为 ['kv_buffer']），layer_ids 是本 shard 的层号。因此
    # 「发布第 L 层」= 发布 sub_names_list=[sub_names, [str(L)]] 这一片。
    #
    # 设计目标（通用 + 可缓存）：
    #   * publish_kv_partial 直接接收完整 sub_names_list，对「层」不做特殊假设——
    #     任何 (sub_name, layer) 组合子集都可发布；
    #   * 若调用方只知道 layer 而拿不到 sub_names 轴，可先经 register_kv_sub_names 缓存
    #     一次（通常在 init_buffer 后由掌握 alloc 布局的一方登记），之后用
    #     publish_kv_layer(layer_id=...) 便捷方法即可，内部用缓存的 sub_names 拼出
    #     sub_names_list。缓存不存在时 publish_kv_layer 抛错，提示先登记，避免对模型
    #     形态硬编码。

    def register_kv_sub_names(self, sub_names: List[str]) -> None:
        """累积登记 kv_cache 的 buffer 轴取值（sub_names），供 publish_kv_layer 复用。

        由掌握 alloc 布局的一方（sglang ``_alloc_kv_cache`` choke point）在每次 KV
        buffer 分配时调用；本方法按插入顺序去重累积，最终得到本 shard 完整的
        buffer 轴（如 ['k_buffer','v_buffer'] 或含 scale buffer / MLA 的 ['kv_buffer']）。
        """
        cache = getattr(self, "_kv_sub_names_cache", None)
        if cache is None:
            cache = []
            self._kv_sub_names_cache = cache
        for n in ([sub_names] if isinstance(sub_names, str) else sub_names):
            if n not in cache:
                cache.append(n)

    def get_kv_sub_names(self) -> Optional[List[str]]:
        """返回已登记的 kv_cache buffer 轴取值（未登记时 None）。"""
        cache = getattr(self, "_kv_sub_names_cache", None)
        return list(cache) if cache else None

    def register_kv_layer_ids(self, layer_ids) -> None:
        """累积登记本 shard 持有的 kv_cache 层号（PP 切分下可能只占部分层）。

        由 :meth:`alloc_global_params` 在每次 KV buffer 分配时调用，按序去重累积，
        最终得到本 shard 完整的层集合，供后台发布 worker 逐层发布时遍历。
        """
        cache = getattr(self, "_kv_layer_ids_cache", None)
        if cache is None:
            cache = []
            self._kv_layer_ids_cache = cache
        for l in ([layer_ids] if isinstance(layer_ids, int) else layer_ids):
            li = int(l)
            if li not in cache:
                cache.append(li)

    def get_kv_layer_ids(self) -> Optional[List[int]]:
        """返回本 shard 已登记的 kv_cache 层号（未登记时 None）。"""
        cache = getattr(self, "_kv_layer_ids_cache", None)
        return list(cache) if cache else None

    def register_kv_slice_names(self, head_ids) -> None:
        """登记本 shard 的 kv_cache head 分片身份（``slice_names_list=[head_ids]`` 的
        head 轴）。TP 下各 rank 的 head_ids 不同——分层增量 preload 需要它把「层×head」
        联合组合发布/求交。由 :meth:`alloc_global_params` 在分配 KV buffer 时登记（累积
        去重）。空/None 时表示无 head 轴（纯 sub 布局），发布退化为二维层组合。
        """
        if not head_ids:
            return
        cache = getattr(self, "_kv_slice_names_cache", None)
        if cache is None:
            cache = []
            self._kv_slice_names_cache = cache
        for h in ([head_ids] if isinstance(head_ids, (int, str)) else head_ids):
            hs = str(h)
            if hs not in cache:
                cache.append(hs)

    def get_kv_slice_names(self) -> Optional[List[str]]:
        """返回本 shard 已登记的 kv_cache head 分片身份（未登记时 None）。"""
        cache = getattr(self, "_kv_slice_names_cache", None)
        return list(cache) if cache else None

    def get_kv_slice_names_list(self) -> Optional[List[List[str]]]:
        """返回 ``slice_names_list`` 形状（``[[head_ids...]]``）供发布透传；无则 None。"""
        heads = self.get_kv_slice_names()
        return [heads] if heads else None

    def publish_kv_partial(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        sub_names_list: List[List[str]],
        prefix_len: int,
        end_len: int,
        slice_names_list: Optional[List[List[str]]] = None,
    ) -> None:
        """通用分片发布：把 ``sub_names_list``（× 本 shard head 分片）所指的 KV 片发布到 MM。

        ``sub_names_list`` 覆盖完整 layout 的 sub 轴子集（如某一层的
        ``[['k_buffer','v_buffer'], ['3']]``）；``slice_names_list`` 覆盖 head 轴
        （TP 分片身份），未显式传入时用本 shard 登记的 head 身份
        （:meth:`register_kv_slice_names`，通常在 alloc 时登记）。data_flow 侧
        ``publish_global_params_partial`` 会把「层×head」联合组合累加到 partial-provider，
        并按联合组合键逐层增量通知订阅端 preload；各片可乱序、逐片调用。

        当 ``enable_request_cache != 2``（未启用共享 KV 池）时是 no-op。
        """
        if self.enable_request_cache != 2:
            return
        if slice_names_list is None:
            slice_names_list = self.get_kv_slice_names_list()
        self.params_manager.publish_global_params_partial(
            "kv_cache", session_id, req_id,
            list(page_ids), list(slots),
            sub_names_list,
            prefix_len, end_len,
            slice_names_list=slice_names_list,
        )

    def publish_kv_layer(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        layer_id: int,
        prefix_len: int,
        end_len: int,
        sub_names: Optional[List[str]] = None,
    ) -> None:
        """便捷分层发布：发布第 ``layer_id`` 层的 KV 分片。

        ``sub_names`` 未显式传入时，使用 :meth:`register_kv_sub_names` 缓存的 buffer 轴；
        两者都没有则抛出 ValueError，提示先登记（不对模型形态做硬编码假设）。
        由 sglang 前向过程中「第 L 层写完」的信号驱动（见
        ``register_layer_transfer_counter`` / ``LayerDoneCounter.wait_until``）。
        """
        if self.enable_request_cache != 2:
            return
        axis = sub_names if sub_names is not None else getattr(self, "_kv_sub_names_cache", None)
        if not axis:
            raise ValueError(
                "publish_kv_layer: sub_names unknown; pass sub_names= or call "
                "register_kv_sub_names(...) once after alloc to cache the buffer axis."
            )
        self.publish_kv_partial(
            session_id, req_id, list(page_ids), list(slots),
            [list(axis), [str(int(layer_id))]],
            prefix_len, end_len,
        )

    def publish_kv_full(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        prefix_len: int,
        end_len: int,
    ) -> None:
        """一次性**全量**发布本 shard 的整段 KV（chunk 模式用）。

        chunk 模式下前向已整体结束、各层 KV 均已就绪，没有逐层 overlap 的收益；此时
        应**一次带上完整 layout 的全部组合**（所有 sub_name × 所有 layer）走
        ``publish_global_params_partial``——一次把该 page 的所有组合累加进 pprov，因
        SCARD 立即等于 total 而**原子晋升为完整副本（cprov）并触发订阅端整量预取**。
        相比 layer 模式的 27 次逐层 partial（凑齐才晋升），这里一次到位、无中间态。

        为何**不用** ``publish_global_params``（完整整量 publish）：它会调
        ``slots_manager.publish`` 写本地 slot→page 映射 + session page List，且当
        ``meta_server_public_fn`` 存在时**断言 session_id 必须非 None**；而 chunk 发布
        的 page_ids 只覆盖 ceil(prefill_len/page_size) 的**满页**（残页由 role 循环单独
        算），若在此写 session 会因 ``end_len=prefill_len`` 与满页 page_ids 数量不符触发
        update_session_pages 校验失败。session page 链由 role 循环（sglang_backend）
        **独占**权威写入。故这里走 partial 路径（``session_id=None``，只累加 pprov→晋升
        cprov，不碰 session、不写本地 slot 映射）。

        与 role 循环整量 publish 对同一 prefill page 的 cprov 注册重叠是幂等，安全。
        未登记 sub_names / layer_ids（无从拼完整组合）时跳过。``enable_request_cache
        != 2`` 时 no-op。
        """
        if self.enable_request_cache != 2:
            return
        sub_names = self.get_kv_sub_names()
        layer_ids = self.get_kv_layer_ids()
        if not sub_names or not layer_ids:
            logger.warning(
                f"publish_kv_full: sub_names/layer_ids not registered "
                f"(sub_names={sub_names} layer_ids={layer_ids}); skip req={req_id}"
            )
            return
        # 完整 layout 的第二轴 = 全部层；一次 partial 覆盖所有组合 → 立即晋升 cprov。
        sub_names_list = [list(sub_names), [str(int(l)) for l in layer_ids]]
        self.publish_kv_partial(
            session_id, req_id, list(page_ids), list(slots),
            sub_names_list, prefix_len, end_len,
        )

    # ── 后台发布 worker（对齐 sglang PD 的 transfer_worker 方案）─────────────────
    # sglang PD 的分层 KV 传输并不在前向过程里逐层阻塞发送，而是在 scheduler
    # 处理完一个 chunk（post-forward，page 索引已知）后，把 chunk 投递到后台
    # transfer_worker 线程（mooncake conn.py:transfer_worker），由该线程逐层做
    # 传输，从而与下一个 batch 的计算重叠。
    #
    # 这里完全对齐该方案：omni_flow 生成循环在原有 publish 点（page_ids/slots/
    # prefix/end 均已算好）调用 enqueue_kv_chunk_publish 投递一个 chunk；后台
    # _kv_publish_worker 线程逐层调用 publish_kv_layer 完成分片发布。某 page 凑齐
    # 本 shard 全部层后，data_flow 侧 Lua 自动晋升为完整副本并通知订阅端预取。
    #
    # 若 KV pool 注册了 layer_transfer_counter（sglang 逐层完成信号），worker 在
    # 发布第 L 层前 wait_until(L)，确保该层 KV 已落盘；未注册则退化为「前向已整体
    # 结束、各层均已就绪」的直接逐层发布（与现有整量 publish 时机一致）。

    def _ensure_kv_publish_worker(self) -> None:
        """惰性启动后台逐层发布线程与队列（首次 enqueue 时创建，线程安全）。"""
        if getattr(self, "_kv_publish_thread", None) is not None:
            return
        # 双检锁：正常只有单条生成循环调用，但加锁避免并发调用各建一个队列/线程
        # 导致 enqueue 丢失。
        lock = getattr(self, "_kv_publish_init_lock", None)
        if lock is None:
            # 类级兜底：__init__ 未建锁时按需创建（get_instance 单例，竞态窗口极小）
            lock = self.__dict__.setdefault("_kv_publish_init_lock", threading.Lock())
        with lock:
            if getattr(self, "_kv_publish_thread", None) is not None:
                return
            import queue as _queue
            self._kv_publish_queue = _queue.Queue()
            self._kv_publish_stop = threading.Event()
            t = threading.Thread(
                target=self._kv_publish_worker,
                name="kv-partial-publish-worker",
                daemon=True,
            )
            self._kv_publish_thread = t
            t.start()

    def _maybe_enqueue_layerwise_at_forward_start(self, forward_batch) -> None:
        """forward（extend/prefill）开始时：reset 逐层进度，并按 req 入队发布任务。

        入队用同一 generation，让后台 worker 在本次 forward 逐层写 KV 的过程中逐层
        发布。仅对携带 omni_flow 信息的 req 生效；每 rid 幂等去重。

        chunked prefill 守卫：只对 ``is_chunked <= 0``（本轮是该 req 的**最后一个**
        prefill chunk）的 req 入队。否则——若在中间 chunk 入队——worker task 携带整段
        prefill 的全部 page，但本 chunk 只写了自己那部分 page 的 KV，逐层发布会把
        「其它 chunk 尚未写入的 page 的第 L 层」当成已写发布出去（陈旧/未初始化 KV）。
        因此 chunked prefill 的逐层 overlap 只覆盖最后一个 chunk；前面 chunk 的 KV 由
        finalize 兜底。reset 仍每 forward 做（保持 generation 语义正确）。
        """
        if self.enable_request_cache != 2:
            return
        if not self._kv_publish_enabled() or self._kv_publish_mode() != "layer":
            return
        reqs = getattr(forward_batch, "reqs", None)
        if not reqs:
            return
        gen = self.reset_kv_layer_progress()
        for req in reqs:
            if req is None:
                continue
            # 中间 chunk（is_chunked>0）不入队：本 chunk 只写部分 page，避免逐层发布
            # 未写入的 page 分片。
            if getattr(req, "is_chunked", 0) and req.is_chunked > 0:
                continue
            info = self._get_extra_info(getattr(req, "input_extra_infos", None))
            omni = info.get("omni_flow") if isinstance(info, dict) else None
            if not omni:
                continue
            self._maybe_enqueue_prefill_kv_publish(omni, req.rid, layer_gen=gen)

    def _maybe_enqueue_prefill_kv_publish(self, omni_flow_info: dict, rid: str,
                                          layer_gen: Optional[int] = None) -> None:
        """把整段 prefill KV 投递到后台逐层发布 worker（幂等）。

        从 req 的 omni_flow 信息取出 ``slots`` / ``page_ids`` / ``prefill_len``：
          * page_ids 是本 session 到 prefill_len 为止的完整 page 链；
          * slots 与 page_ids 一一对应（match_slots + unmatch_slots）；
        取前 ceil(prefill_len/page_size) 个 (page_id, slot) 作为 prefill 段发布，
        end_len 传 prefill_len 以支持末页不满。

        CP：各 cp rank 负责不同 token 段，KV 按 page_id 轮询切分
        （``page_id % cp_size == cp_rank``）——本 rank 只发布属于自己的那些 page，
        对应 slot 按同一下标选取（cp 下每 rank 的 slot 数量约为 1/cp_size）。

        每个 rid 只投递一次（``_kv_published_rids`` 去重）。``layer_gen`` 是本次
        forward 的逐层进度 generation（forward 开始时 reset 得到），透传给 worker 用于
        逐层等待。

        Feature gate：**默认开启**。设 ``OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH=0``
        可关闭。逐层异步发布是「尽力而为的提前发布」：整个 forward 完成后
        :meth:`finalize_kv_publish_sync` 做一次同步完整发布，并**取消**本 rid 尚未
        跑完的逐层任务，以完整发布为准。
        """
        if self.enable_request_cache != 2:
            return
        if not self._kv_publish_enabled():
            return
        session_id = omni_flow_info.get("session_id")
        slots = omni_flow_info.get("slots")
        page_ids = omni_flow_info.get("page_ids")
        prefill_len = omni_flow_info.get("prefill_len")
        if not slots or not page_ids or not prefill_len:
            return
        # 幂等去重：同一 rid 只发一次。check-then-set 加锁，避免与后台 worker 或
        # 未来其他调用路径并发时同一 rid 被重复入队。
        lock = self.__dict__.setdefault("_kv_published_rids_lock", threading.Lock())
        with lock:
            published = getattr(self, "_kv_published_rids", None)
            if published is None:
                from collections import OrderedDict
                published = OrderedDict()
                self._kv_published_rids = published
            if rid in published:
                return
            published[rid] = None
            while len(published) > 100000:  # 有界，防止长跑泄漏
                published.popitem(last=False)

        n_pages = math.ceil(prefill_len / self.page_size)
        cand_page_ids = list(page_ids)[:n_pages]
        cand_slots = list(slots)[:n_pages]
        if not cand_page_ids or len(cand_slots) < len(cand_page_ids):
            logger.warning(
                f"[kv-publish] skip session={session_id} rid={rid}: "
                f"page_ids/slots too short (pages={len(cand_page_ids)} "
                f"slots={len(cand_slots)} prefill_len={prefill_len})"
            )
            return

        # CP 轮询过滤：只保留属于本 cp rank 的 (page_id, slot)。
        cp_size = getattr(self, "attn_cp_size", 1) or 1
        cp_rank = getattr(self, "attn_cp_rank", 0) or 0
        if cp_size > 1:
            pub_page_ids, pub_slots = [], []
            for pid, sl in zip(cand_page_ids, cand_slots):
                if (int(pid) % cp_size) == cp_rank:
                    pub_page_ids.append(pid)
                    pub_slots.append(sl)
        else:
            pub_page_ids, pub_slots = cand_page_ids, cand_slots

        if not pub_page_ids:
            logger.info(
                f"[kv-publish] no local pages for cp_rank={cp_rank}/{cp_size} "
                f"session={session_id} rid={rid}; skip"
            )
            return
        logger.info(
            f"[kv-publish] enqueue prefill session={session_id} rid={rid} "
            f"cp_rank={cp_rank}/{cp_size} pages={len(pub_page_ids)} "
            f"prefill_len={prefill_len} layer_gen={layer_gen} "
            f"layers={self.get_kv_layer_ids()}"
        )
        self.enqueue_kv_chunk_publish(
            session_id, rid, pub_page_ids, pub_slots,
            prefix_len=0, end_len=prefill_len, layer_gen=layer_gen,
        )

    # ── 逐层完成信号（Python 线程级，供 publish worker 与 forward 同步）───────
    # sglang 自带的 LayerDoneCounter 用 CUDA event 做 GPU 流序，只服务 hicache 的 KV
    # **加载**（cache_controller.start_loading 里 .complete()）；前向 prefill **写** KV
    # 时根本不触发它，方向/语义都不对。故自建一个轻量线程级计数器：
    #   * reset_kv_layer_progress()  forward 开始清零已完成层、递增 generation；
    #   * notify_kv_layer_done(L)     set_kv_buffer 写完第 L 层后调用，推进并唤醒；
    #   * wait_kv_layer(idx, gen)     worker 发第 idx 层（相对 start_layer）前阻塞到该层
    #     已写；generation 翻篇（forward 已换轮）则放弃。
    def _kv_layer_progress(self):
        prog = getattr(self, "_kv_layer_prog", None)
        if prog is not None:
            return prog
        # 双检锁：钩子线程与前向线程理论上可能并发首次访问，若各建一个 dict/Condition，
        # wait_kv_layer 会等在一个永不被 notify 的 Condition 上。用 __dict__.setdefault
        # 原子拿锁（与本类其它惰性字段一致），锁内再判一次。
        lock = self.__dict__.setdefault("_kv_layer_prog_lock", threading.Lock())
        with lock:
            prog = getattr(self, "_kv_layer_prog", None)
            if prog is None:
                prog = {"cond": threading.Condition(), "done": 0, "gen": 0}
                self._kv_layer_prog = prog
        return prog

    def reset_kv_layer_progress(self) -> int:
        """forward 开始时调用：清零已完成层、递增 generation。返回新 generation。"""
        prog = self._kv_layer_progress()
        with prog["cond"]:
            prog["done"] = 0
            prog["gen"] += 1
            gen = prog["gen"]
            prog["cond"].notify_all()
        return gen

    def notify_kv_layer_done(self, layer_index: int) -> None:
        """set_kv_buffer 写完某层后调用（layer_index 为相对 start_layer 的偏移）。

        用「已完成层数 = max(done, layer_index+1)」推进，容忍乱序/重复调用。
        只做 cond 锁 + int + notify_all，对前向线程零阻塞。
        """
        prog = self._kv_layer_progress()
        with prog["cond"]:
            n = layer_index + 1
            if n > prog["done"]:
                prog["done"] = n
                prog["cond"].notify_all()

    def wait_kv_layer(self, layer_index: int, gen: int, timeout: float = 5.0) -> bool:
        """阻塞到第 layer_index 层已写完；generation 变化则视为 forward 换轮返回 False。

        返回 True=该层已就绪；False=generation 已变（应放弃本轮发布）或超时。
        """
        prog = self._kv_layer_progress()
        deadline = time.time() + timeout
        with prog["cond"]:
            while True:
                if prog["gen"] != gen:
                    return False
                if prog["done"] > layer_index:
                    return True
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False
                prog["cond"].wait(timeout=min(remaining, 1.0))

    def enqueue_kv_chunk_publish(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        prefix_len: int,
        end_len: int,
        layer_gen: Optional[int] = None,
    ) -> None:
        """投递一个「整 chunk」到后台逐层发布队列（对齐 PD 的 chunk 投递）。

        由 omni_flow 生成循环在 page 边界（原整量 publish 点）调用。worker 会为本
        shard 的每一层发布该 chunk 的 page/slot 分片。``enable_request_cache != 2``
        或本 shard 无已登记层时是 no-op。

        ``layer_gen``：入队时刻的 forward generation（由 reset_kv_layer_progress 返回）。
        worker 发布第 L 层前 wait_kv_layer(L, layer_gen) 等该层写完；若 generation 已
        翻篇（下一轮 forward 已开始）则放弃，避免用错 forward 的层进度。None 表示不用
        逐层信号（退化为直接逐层发布）。
        """
        if self.enable_request_cache != 2:
            return
        layer_ids = self.get_kv_layer_ids()
        if not layer_ids:
            logger.warning(
                "enqueue_kv_chunk_publish: no kv layer_ids registered; skip "
                f"session={session_id} req={req_id}"
            )
            return
        self._ensure_kv_publish_worker()
        self._kv_publish_queue.put({
            "session_id": session_id,
            "req_id": req_id,
            "page_ids": list(page_ids),
            "slots": list(slots),
            "prefix_len": prefix_len,
            "end_len": end_len,
            "layer_ids": list(layer_ids),
            "layer_gen": layer_gen,
        })

    def _kv_publish_worker(self) -> None:
        """后台线程：从队列取 chunk 并发布。

        两种模式（由 task 的 ``layer_gen`` 区分）：
          * **chunk 模式**（``layer_gen is None``）：前向已整体结束，各层就绪，直接一次
            ``publish_kv_full`` 整量发布该 chunk 的**所有层**（cprov 直接完整），**不走**
            逐层 partial/pprov 累加——对齐 role 循环的整量 publish 语义。
          * **layer 模式**（``layer_gen`` 有值）：随 set_kv_buffer 逐层信号逐层
            ``publish_kv_layer``（partial/pprov 累加、凑齐晋升），实现前向内层间 overlap。
        """
        import queue as _queue
        while not self._kv_publish_stop.is_set():
            try:
                task = self._kv_publish_queue.get(timeout=1.0)
            except _queue.Empty:
                continue
            if task is None:  # 停止哨兵
                break
            try:
                layer_ids = task["layer_ids"]
                rid = task["req_id"]
                layer_gen = task.get("layer_gen")
                _t0 = time.time()

                if layer_gen is None:
                    # ── chunk 模式：一次性整量发布所有层（不逐层 partial）───────────
                    if self._is_kv_publish_cancelled(rid):
                        logger.info(
                            f"[kv-publish-worker] cancelled(before-full) "
                            f"session={task['session_id']} req={rid}"
                        )
                    else:
                        self.publish_kv_full(
                            task["session_id"], rid,
                            task["page_ids"], task["slots"],
                            task["prefix_len"], task["end_len"],
                        )
                        logger.info(
                            f"[kv-publish-worker] done(full) "
                            f"session={task['session_id']} req={rid} "
                            f"layers={len(layer_ids)} pages={len(task['page_ids'])} "
                            f"elapsed_ms={(time.time() - _t0) * 1000:.1f}"
                        )
                    continue

                # ── layer 模式：逐层 partial 发布，随逐层信号推进 ──────────────────
                # start_layer：本 shard 的最小层号，把绝对层号换算成逐层信号的相对偏移
                # （wait_kv_layer 以 start_layer 为 0）。
                start_layer = min(layer_ids) if layer_ids else 0
                _published = 0
                _cancelled = False
                for layer_id in layer_ids:
                    # 取消检查：整个 forward 完成后 finalize_kv_publish_sync 会对本 rid
                    # 置取消位并做一次同步完整发布——此时若逐层任务还没跑完，放弃剩余
                    # 逐层发布，以完整发布为准，避免异步逐层与后续 slot 复用竞争。
                    if self._is_kv_publish_cancelled(rid):
                        _cancelled = True
                        break
                    # 等第 (layer_id-start_layer) 层写完；generation 翻篇则放弃本轮。
                    if not self.wait_kv_layer(layer_id - start_layer, layer_gen):
                        _cancelled = True
                        break
                    self.publish_kv_layer(
                        task["session_id"], rid,
                        task["page_ids"], task["slots"],
                        layer_id,
                        task["prefix_len"], task["end_len"],
                    )
                    _published += 1
                logger.info(
                    f"[kv-publish-worker] {'cancelled' if _cancelled else 'done'} "
                    f"session={task['session_id']} req={rid} "
                    f"published={_published}/{len(layer_ids)} "
                    f"pages={len(task['page_ids'])} "
                    f"elapsed_ms={(time.time() - _t0) * 1000:.1f}"
                )
            except Exception as e:
                logger.error(
                    f"[kv-publish-worker] error session={task.get('session_id')} "
                    f"req={task.get('req_id')}: {e}",
                    exc_info=True,
                )
            finally:
                self._kv_publish_queue.task_done()

    def stop_kv_publish_worker(self) -> None:
        """停止后台逐层发布线程（进程退出/清理时调用；幂等）。"""
        if getattr(self, "_kv_publish_thread", None) is None:
            return
        self._kv_publish_stop.set()
        self._kv_publish_queue.put(None)
        self._kv_publish_thread.join(timeout=5)
        self._kv_publish_thread = None

    # ── 逐层任务取消 + forward 完成后的同步完整发布 ─────────────────────────
    def _kv_cancel_lock_get(self):
        lock = getattr(self, "_kv_cancel_lock", None)
        if lock is None:
            lock = self.__dict__.setdefault("_kv_cancel_lock", threading.Lock())
        return lock

    def _is_kv_publish_cancelled(self, rid: str) -> bool:
        with self._kv_cancel_lock_get():
            cancelled = getattr(self, "_kv_cancelled_rids", None)
            return bool(cancelled) and rid in cancelled

    def _mark_kv_publish_cancelled(self, rid: str) -> None:
        with self._kv_cancel_lock_get():
            cancelled = getattr(self, "_kv_cancelled_rids", None)
            if cancelled is None:
                from collections import OrderedDict
                cancelled = OrderedDict()
                self._kv_cancelled_rids = cancelled
            cancelled[rid] = None
            while len(cancelled) > 100000:  # 有界
                cancelled.popitem(last=False)

    def finalize_kv_publish_sync(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        prefill_len: int,
    ) -> None:
        """整个 forward 完成后，做一次**同步完整发布**，并取消本 rid 的逐层任务。

        语义（用户约定）：逐层异步发布是尽力而为的提前发布；forward 全部完成时以
        本方法的一次完整发布为准。先置取消位（让 worker 在下一层前放弃剩余逐层
        发布），再对本 rid 的全部层做一次完整的分片发布——因为是在 forward 完成后
        同步执行，slots/page_ids 是稳定的、与逐层任务共用同一 (session,page)，因此
        pprov 累加幂等，凑齐即晋升。

        与逐层路径共用 CP 轮询过滤与 sub_names 拼装。``enable_request_cache != 2``
        或特性关闭时是 no-op。
        """
        if self.enable_request_cache != 2:
            return
        if not self._kv_publish_enabled():
            return
        # 幂等：write_to_request_cache 每步都回调，同一 rid 只做一次完整发布。
        finalized = getattr(self, "_kv_finalized_rids", None)
        with self._kv_cancel_lock_get():
            if finalized is None:
                from collections import OrderedDict
                finalized = OrderedDict()
                self._kv_finalized_rids = finalized
            if req_id in finalized:
                return
            finalized[req_id] = None
            while len(finalized) > 100000:
                finalized.popitem(last=False)
        # 先取消逐层任务，避免与本次同步完整发布并发写同一 pprov / 后续 slot 竞争。
        self._mark_kv_publish_cancelled(req_id)

        layer_ids = self.get_kv_layer_ids()
        sub_names = self.get_kv_sub_names()
        if not layer_ids or not sub_names or not slots or not page_ids or not prefill_len:
            return

        n_pages = math.ceil(prefill_len / self.page_size)
        cand_page_ids = list(page_ids)[:n_pages]
        cand_slots = list(slots)[:n_pages]
        if not cand_page_ids or len(cand_slots) < len(cand_page_ids):
            return

        cp_size = getattr(self, "attn_cp_size", 1) or 1
        cp_rank = getattr(self, "attn_cp_rank", 0) or 0
        if cp_size > 1:
            pub_page_ids, pub_slots = [], []
            for pid, sl in zip(cand_page_ids, cand_slots):
                if (int(pid) % cp_size) == cp_rank:
                    pub_page_ids.append(pid)
                    pub_slots.append(sl)
        else:
            pub_page_ids, pub_slots = cand_page_ids, cand_slots
        if not pub_page_ids:
            return

        # 一次性发布本 shard 的**全部层**（完整 layout 的第二轴取值）。
        sub_names_list = [list(sub_names), [str(int(l)) for l in layer_ids]]
        logger.info(
            f"[kv-publish] finalize sync session={session_id} req={req_id} "
            f"cp_rank={cp_rank}/{cp_size} pages={len(pub_page_ids)} "
            f"layers={layer_ids}"
        )
        self.publish_kv_partial(
            session_id, req_id, pub_page_ids, pub_slots,
            sub_names_list, prefix_len=0, end_len=prefill_len,
        )