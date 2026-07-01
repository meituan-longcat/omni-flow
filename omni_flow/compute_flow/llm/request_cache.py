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

        logger.info(f"RequestCache init input_cache_init_info_list:{input_cache_init_info_list} output_cache_init_info_list {output_cache_init_info_list} buffer_max_seq_len:{self.buffer_max_seq_len} input_keys:{self.input_keys} output_keys:{self.output_keys} server_output_keys:{self.server_output_keys}")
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

        self.embedding_lookup_stream = torch.get_device_module(self.run_device).Stream()
        # logger.info(f"read_from_request_cache attn_tp_rank:{attn_tp_rank} {attn_tp_size} {tp_rank} {tp_size}")
        return self
    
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
        logger.info(f"embedding_lookup input_ids:{input_ids_list} kwargs:{kwargs} {self.run_device}")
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
                logger.info(f"embedding_lookup ret_dict:{ret_dict}")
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
        output = {}
        for cache_init_info in self.output_cache_init_info_list:
            tensor = self.params_manager.create_output(cache_init_info.name, req_id=rid, session_id=session_id, shape=(max_new_tokens, cache_init_info.dim), dtype=cache_init_info.dtype, device=self.cache_device)
            # tensor = torch.zeros((max_new_tokens, cache_init_info.dim), dtype=cache_init_info.dtype, device=self.cache_device)
            output[cache_init_info.name] = tensor
        omni_flow_info["output_tensors"] = output

    def read_from_request_cache_wrapper(self, forward_batch, new_output_dict=False):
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
            to_tensor[to_offset:to_offset+lenth] = from_tensor[from_offset:from_offset+lenth].to(to_tensor.device)

    def read_from_request_cache(self, forward_batch, bs, prefix_lens, extend_lens, reqs):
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
            if "output_tensors" not in req.output_extra_info:
                req.output_extra_info["output_tensors"] = self.params_manager.wrap_output_for_return(output_tensors)

            if session_id not in offset_map or offset_map[session_id][0] <= req_time:
                if session_id in offset_map:
                    if self.attn_tp_rank == 0:
                        finish_req_flag[offset_map[session_id][1]] = 2
                    logger.warning(f"same session id {rid} run in one batch {offset_map[session_id][0]} -> {req_time}")
                offset_map[session_id] = (req_time, idx, output_tensors, prefix_len-prefill_len, output_prefix - extend_len, extend_len)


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

    def forward_postprocess_for_pd_decode(self, req, output_id, hidden_states):
        '''
        1,
        [len(decode_req.req.origin_input_ids)],
        [1], 
        [decode_req.req],
        logits_and_hidden_states,
        '''
        from sglang.srt.managers.schedule_batch import ScheduleBatch  # 延迟导入，避免循环依赖
        schedule_batch = ScheduleBatch(
            reqs=[req],
            device=self.run_device,
        )
        seq_len = len(req.origin_input_ids)
        input_ids = torch.tensor([req.origin_input_ids[-1]], device=self.run_device)
        seq_lens = torch.tensor([seq_len], device=self.run_device)
        seq_lens_cpu = seq_lens.cpu()
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=input_ids,
            req_pool_indices=None,
            sampling_info=SamplingBatchInfo.from_schedule_batch(
                schedule_batch,
                self.model_config.vocab_size,
            ),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens=seq_lens,
            extend_seq_lens_cpu=seq_lens_cpu,
            seq_lens_sum=None,
            reqs=[req],
            return_logprob=False,
            capture_hidden_mode = CaptureHiddenMode.LAST,
        )
        # hidden_states = logits_and_hidden_states[self.model_config.hidden_size:]
        # TODO @xiaobin support last n hidden states
        hidden_states = hidden_states.to(self.run_device).view(1, -1)
        logits_output = self.model.get_logits_output(
            input_ids,
            hidden_states,
            forward_batch)
        # logits_output = LogitsProcessorOutput(
        #     next_token_logits=next_token_logits,
        #     hidden_states=hidden_states,
        # )
        return self.model_runner.sample(logits_output, forward_batch)

    def resolve_future_input_cache(self, model_worker_batch):
        reqs = model_worker_batch.reqs
        ret_tensor_dict = {}
        bs = len(model_worker_batch.input_ids)
        for name, _ in self.input_cache_init_info_map.items():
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
            start_idx = 0
            for req in reqs:
                req.output_cache_dict[key] = value[start_idx:start_idx+1]
                start_idx += 1

    def write_to_request_cache_overlap(self, forward_batch, ids, output_tensor_dict):
        batch_size = forward_batch.batch_size
        self.write_to_request_cache(
                batch_size,
                forward_batch.seq_lens_cpu.view(batch_size).tolist(),
                [1] * batch_size, 
                forward_batch.reqs,
                ids,
                output_tensor_dict,
                False,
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
        )
        # Init position information
        if not ret.forward_mode.is_decode():
            ret.extend_prefix_lens_cpu = batch.extend_prefix_lens
            ret.extend_seq_lens_cpu = batch.extend_seq_lens

        return ret
    
    # alloc_global_params / free_global_params 由基类 SharedKVAndWeightManager 提供，
    # 签名一致；不需要在此重复定义。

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