import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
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
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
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


def resolve_run_device(run_device, gpu_id=None) -> torch.device:
    """Resolve an abstract accelerator device to the SGLang worker device.

    SGLang keeps the accelerator type (for example ``"cuda"``) and the local
    device index in separate ``ModelRunner.device``/``ModelRunner.gpu_id``
    fields.  Tensor allocations made with the abstract device are reported by
    PyTorch as an indexed device (for example ``cuda:0``), so retaining the
    abstract value makes strict ownership checks reject tensors allocated by
    the same worker.
    """

    device = torch.device(run_device)
    if device.type != "cpu" and device.index is None and gpu_id is not None:
        device = torch.device(device.type, int(gpu_id))
    return device

@dataclasses.dataclass
class RequestCacheInitInfo:
    name: str
    dtype: torch.dtype
    # lenth: int
    dim: int
    tensor: Optional[torch.Tensor] = None


@dataclasses.dataclass(frozen=True)
class FeedbackTensorSpec:
    """Fixed-width row contract shared by overlap and CUDA Graph staging."""

    name: str
    dtype: torch.dtype
    dim: int
    fill_value: Any = 0

    def __post_init__(self):
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "dim", int(self.dim))
        if not self.name:
            raise ValueError("feedback tensor name must not be empty")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"feedback tensor {self.name!r} has invalid dtype")
        if self.dim <= 0:
            raise ValueError(f"feedback tensor {self.name!r} has invalid dim")


@dataclasses.dataclass(frozen=True)
class FeedbackInputRefs:
    """Future slot identities captured before native token resolution."""

    indices: torch.Tensor
    mask: torch.Tensor

    @classmethod
    def capture(cls, input_ids: torch.Tensor) -> "FeedbackInputRefs":
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1:
            raise TypeError("overlap feedback expects one-dimensional input_ids")
        mask = input_ids < 0
        return cls(indices=(-input_ids).clamp_min(0).to(torch.int64), mask=mask)


def _validate_tensor_for_spec(
    *, tensor: torch.Tensor, spec: FeedbackTensorSpec, rows: int,
    device: Optional[torch.device] = None, owner: str,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{owner} {spec.name!r} must be a torch.Tensor")
    expected = (int(rows), spec.dim)
    if tuple(tensor.shape) != expected:
        raise ValueError(
            f"{owner} {spec.name!r} shape {tuple(tensor.shape)} != {expected}"
        )
    if tensor.dtype != spec.dtype:
        raise ValueError(
            f"{owner} {spec.name!r} dtype {tensor.dtype} != {spec.dtype}"
        )
    if device is not None and tensor.device != device:
        raise ValueError(
            f"{owner} {spec.name!r} device {tensor.device} != {device}"
        )


class FeedbackFutureMap:
    """Omni feedback ring keyed exclusively by SGLang ``FutureIndices``.

    The class has intentionally no allocation cursor.  Producers must pass the
    same ``FutureIndices`` allocated by native ``FutureMap`` for token IDs, so
    filter/merge/reorder semantics stay identical to SGLang's implementation.
    """

    def __init__(
        self,
        future_buffer_len: int,
        device: torch.device,
        specs: Iterable[FeedbackTensorSpec],
    ):
        self.future_buffer_len = int(future_buffer_len)
        if self.future_buffer_len <= 0:
            raise ValueError("future_buffer_len must be positive")
        self.device = torch.device(device)
        self.specs = tuple(specs)
        names = [spec.name for spec in self.specs]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate feedback tensor specs: {names}")
        self.buffers = {
            spec.name: torch.full(
                (self.future_buffer_len, spec.dim),
                spec.fill_value,
                dtype=spec.dtype,
                device=self.device,
            )
            for spec in self.specs
        }
        # ``torch.full(device="cuda")`` materializes on the current indexed
        # device and returns a ``cuda:N`` tensor.  Record that concrete device
        # so producer/consumer checks remain strict without rejecting the
        # relay's own worker device.
        if self.buffers:
            self.device = next(iter(self.buffers.values())).device

    @staticmethod
    def _interval(future_indices) -> slice:
        interval = getattr(future_indices, "interval", None)
        if not isinstance(interval, slice):
            raise TypeError("feedback store requires native FutureIndices.interval")
        return interval

    def store(self, future_indices, tensors: Mapping[str, torch.Tensor]) -> None:
        interval = self._interval(future_indices)
        start, stop, step = interval.indices(self.future_buffer_len)
        if step != 1:
            raise ValueError("feedback future interval must have unit stride")
        rows = max(stop - start, 0)
        if rows == 0:
            return
        # Transactional validation: never leave a partially published slot.
        for spec in self.specs:
            value = tensors.get(spec.name)
            if value is None:
                raise ValueError(
                    f"missing required feedback tensor {spec.name!r}"
                )
            _validate_tensor_for_spec(
                tensor=value,
                spec=spec,
                rows=rows,
                device=self.device,
                owner="feedback producer",
            )
        for spec in self.specs:
            destination = self.buffers[spec.name][interval]
            # copy_ establishes relay ownership even when the producer is a
            # CUDA Graph static output view reused by the next replay.
            destination.copy_(tensors[spec.name])

    def resolve(self, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64:
            raise TypeError("feedback resolve requires int64 future indices")
        if indices.device != self.device:
            raise ValueError(
                f"feedback indices device {indices.device} != {self.device}"
            )
        # Advanced indexing returns owned gather tensors, never a ring view.
        return {name: value[indices] for name, value in self.buffers.items()}


def stage_cuda_graph_inputs(
    dst: Mapping[str, torch.Tensor],
    src: Mapping[str, torch.Tensor],
    *,
    raw_rows: int,
    capture_rows: int,
    specs: Iterable[FeedbackTensorSpec],
) -> Dict[str, torch.Tensor]:
    """Stage one batch into fixed-address CUDA Graph input buffers.

    Every captured field and padding row is initialized on every replay.
    Validation is completed before the first write, preventing a failed batch
    from contaminating a later replay with a half-updated input set.
    """

    raw_rows = int(raw_rows)
    capture_rows = int(capture_rows)
    if raw_rows < 0 or capture_rows < raw_rows:
        raise ValueError(
            f"invalid CUDA Graph rows: raw={raw_rows}, capture={capture_rows}"
        )
    specs = tuple(specs)
    for spec in specs:
        destination = dst.get(spec.name)
        if destination is None:
            raise ValueError(f"missing CUDA Graph destination {spec.name!r}")
        if not isinstance(destination, torch.Tensor):
            raise TypeError(
                f"CUDA Graph destination {spec.name!r} must be a torch.Tensor"
            )
        if destination.ndim != 2:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} rank mismatch"
            )
        if destination.shape[1] != spec.dim:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} dim "
                f"{destination.shape[1]} != {spec.dim}"
            )
        if destination.shape[0] < capture_rows:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} capacity "
                f"{destination.shape[0]} < {capture_rows}"
            )
        if destination.dtype != spec.dtype:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} dtype "
                f"{destination.dtype} != {spec.dtype}"
            )
        source = src.get(spec.name)
        if source is None:
            raise ValueError(
                f"missing required CUDA Graph input {spec.name!r}"
            )
        _validate_tensor_for_spec(
            tensor=source,
            spec=spec,
            rows=raw_rows,
            device=destination.device,
            owner="CUDA Graph input",
        )

    result = {}
    for spec in specs:
        destination = dst[spec.name][:capture_rows]
        destination.fill_(spec.fill_value)
        source = src.get(spec.name)
        if source is not None and raw_rows:
            destination[:raw_rows].copy_(source, non_blocking=True)
        result[spec.name] = destination
    return result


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
    @classmethod
    def register_extend_custom_mask_builder(cls, name: str, fn: Callable) -> None:
        """Register an extend custom-mask builder under ``name`` (idempotent).

        ``fn`` signature: ``fn(forward_batch, qo_indptr, bs, ctx) -> (mask,
        mask_indptr)`` where ``ctx`` is an :class:`ExtendCustomMaskCtx`. It must
        return ``(None, None)`` when not applicable to the current batch.
        """
        del cls
        from omni_flow.compute_flow.utils.sglang_custom_mask import (
            register_sglang_custom_mask,
        )

        register_sglang_custom_mask(name, fn)

    def build_extend_custom_mask(
        self, forward_batch, qo_indptr, bs, *, device,
        mask_indptr_buf, enable_deterministic,
    ):
        """Dispatch to registered builders; first non-(None, None) wins.

        Returns ``(None, None)`` when no builder applies — the attention
        backend then falls back to its default causal extend path.
        """
        ctx = ExtendCustomMaskCtx(
            device=device,
            mask_indptr_buf=mask_indptr_buf,
            enable_deterministic=enable_deterministic,
        )
        from omni_flow.compute_flow.utils.sglang_custom_mask import (
            dispatch_sglang_custom_mask,
        )

        return dispatch_sglang_custom_mask(forward_batch, qo_indptr, bs, ctx)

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
        self.cache_device = "cpu"
        self.gpu_id = gpu_id
        self.run_device = resolve_run_device(run_device, gpu_id)

        request_cache_config = json.loads(server_args.request_cache_config)
        # Both scheduler knobs are batch-wide token budgets. RequestCache uses
        # the same budget and has no model-local chunk-size configuration.
        staging_tokens = int(server_args.chunked_prefill_size or 0)
        if staging_tokens <= 0:
            staging_tokens = int(server_args.max_prefill_tokens)
        if staging_tokens <= 0:
            raise ValueError("RequestCache requires a positive prefill token budget")
        graph_batch_sizes = getattr(server_args, "cuda_graph_bs", None) or ()
        graph_capacity = max(
            int(getattr(server_args, "cuda_graph_max_bs", 0) or 0),
            max((int(value) for value in graph_batch_sizes), default=0),
        )
        self.buffer_max_seq_len = max(staging_tokens, graph_capacity)
        all_cache_info = parse_cache_name_dtype_dim(request_cache_config["request_cache_name_dtype_dim"])
        cache_names = [name for name, _dtype, _dim in all_cache_info]
        if len(cache_names) != len(set(cache_names)):
            duplicates = sorted(
                name for name in set(cache_names) if cache_names.count(name) > 1
            )
            raise ValueError(f"duplicate request-cache tensor declarations: {duplicates}")
        self.cache_info_map = {
            name: RequestCacheInitInfo(name=name, dtype=dtype, dim=dim)
            for name, dtype, dim in all_cache_info
        }
        self.input_keys = request_cache_config["request_cache_input_names"]
        self.output_keys = request_cache_config["request_cache_output_names"]
        self.server_output_keys = request_cache_config["request_cache_server_output_names"]
        self.feedback_keys = tuple(
            request_cache_config.get("request_cache_feedback_names", ())
        )
        self.configured_input_defaults = dict(
            request_cache_config.get("request_cache_input_defaults", {})
        )
        unknown_fields = {
            kind: sorted(set(names) - set(self.cache_info_map))
            for kind, names in (
                ("input", self.input_keys),
                ("output", self.output_keys),
                ("server_output", self.server_output_keys),
            )
            if set(names) - set(self.cache_info_map)
        }
        if unknown_fields:
            raise ValueError(
                f"request-cache fields have no dtype/dim declaration: {unknown_fields}"
            )
        unknown_feedback = [
            name for name in self.feedback_keys if name not in self.cache_info_map
        ]
        invalid_feedback = [
            name
            for name in self.feedback_keys
            if name not in self.input_keys or name not in self.output_keys
        ]
        reserved_feedback = [
            name
            for name in self.feedback_keys
            if name in (HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY)
        ]
        if unknown_feedback or invalid_feedback or reserved_feedback:
            raise ValueError(
                "invalid request-cache feedback schema: "
                f"unknown={unknown_feedback}, not_input_and_output={invalid_feedback}, "
                f"native_or_history_only={reserved_feedback}"
            )
        # input-only buffers are valid for joined multimodal requests: prefill
        # rows come directly from join_input, while decode rows use native token
        # embedding under a false multimodal mask and need no model writeback.
        self.input_only_keys = tuple(
            key for key in self.input_keys if key not in self.output_keys
        )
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

    '''
    fluent llm inner use
    '''
    def _model_input_specs(self):
        """Return optional model-declared ``name -> (dim, dtype)`` specs.

        Models may append a third tuple item for the deterministic live/padding
        default, or expose ``_request_cache_input_defaults()`` separately.
        """
        init_fn = getattr(self.model, "_init_model_forward_input_buffers", None)
        specs = init_fn() if init_fn is not None else {}
        if specs is None:
            return {}
        if not isinstance(specs, dict):
            raise TypeError("_init_model_forward_input_buffers must return a dict")
        normalized = {}
        defaults = {}
        for name, spec in specs.items():
            if isinstance(spec, (list, tuple)) and len(spec) in (2, 3):
                dim, dtype = int(spec[0]), spec[1]
                if len(spec) == 3:
                    defaults[str(name)] = spec[2]
            else:
                raise TypeError(f"invalid model input buffer spec {name!r}: {spec!r}")
            if dim <= 0 or not isinstance(dtype, torch.dtype):
                raise TypeError(f"invalid model input buffer spec {name!r}: {spec!r}")
            normalized[str(name)] = (dim, dtype)
        default_fn = getattr(self.model, "_request_cache_input_defaults", None)
        if default_fn is not None:
            declared = default_fn() or {}
            if not isinstance(declared, dict):
                raise TypeError("_request_cache_input_defaults must return a dict")
            unknown = set(declared) - set(normalized)
            if unknown:
                raise ValueError(
                    f"request-cache defaults have no model input spec: {sorted(unknown)}"
                )
            defaults.update(declared)
        self.model_input_defaults = defaults
        return normalized

    def _model_multimodal_pad_token_ids(self) -> Tuple[int, ...]:
        """Return optional model-declared modality placeholder token IDs.

        Models which do not declare this capability retain the legacy request
        cache behaviour and no mask is synthesized.
        """
        getter = getattr(self.model, "get_multimodal_pad_token_ids", None)
        if getter is None:
            return ()
        values = getter()
        if values is None:
            return ()
        if isinstance(values, int):
            values = (values,)
        return tuple(sorted({int(value) for value in values if value is not None}))

    def _input_specs(self) -> Tuple[FeedbackTensorSpec, ...]:
        specs = {
            info.name: (info.dim, info.dtype)
            for info in getattr(self, "input_cache_init_info_list", ())
            if info.name != "input_ids"
        }
        for name, model_spec in getattr(self, "model_input_specs", {}).items():
            if name in specs and specs[name] != model_spec:
                raise ValueError(
                    f"model input buffer {name!r} conflicts with request_cache_config"
                )
            specs[name] = model_spec
        defaults = dict(getattr(self, "configured_input_defaults", {}))
        defaults.update(getattr(self, "model_input_defaults", {}))
        unknown_defaults = set(defaults) - set(specs)
        if unknown_defaults:
            raise ValueError(
                "request-cache defaults have no input tensor spec: "
                f"{sorted(unknown_defaults)}"
            )
        defaults.setdefault(MULTIMODAL_FILL_MASK_KEY, False)
        return tuple(
            FeedbackTensorSpec(
                name=name,
                dtype=dtype,
                dim=dim,
                fill_value=defaults.get(name, 0),
            )
            for name, (dim, dtype) in specs.items()
        )

    def _allocate_input_buffers(self, capacity: int):
        """Allocate configured and model-specific inputs into one buffer map."""
        specs = self.input_tensor_specs
        device = torch.device(self.run_device)
        return {
            spec.name: torch.full(
                (int(capacity), spec.dim),
                spec.fill_value,
                dtype=spec.dtype,
                device=device,
            )
            for spec in specs
        }

    def _allocate_batch_input_buffers(self, rows: int):
        """Return storage owned by exactly one scheduled forward batch."""
        return self._allocate_input_buffers(int(rows))

    def init_buffer(self, model_config, model, model_runner):
        self.model_config = model_config
        self.model = model
        self.model_runner = model_runner
        self.model_input_specs = self._model_input_specs()
        self.model_input_keys = tuple(self.model_input_specs)
        self.multimodal_pad_token_ids = self._model_multimodal_pad_token_ids()
        self.input_tensor_specs = self._input_specs()
        if self.input_tensor_specs and not model_runner.spec_algorithm.is_none():
            raise ValueError(
                "request-cache typed inputs do not yet support speculative decoding"
            )
        if (
            self.input_tensor_specs
            and getattr(self.server_args, "dllm_algorithm", None) is not None
            and not getattr(self.server_args, "disable_cuda_graph", False)
        ):
            raise ValueError(
                "request-cache CUDA Graph inputs do not yet support dLLM "
                "multi-token graph rows"
            )
        if (
            self.input_tensor_specs
            and getattr(self.server_args, "enable_two_batch_overlap", False)
        ):
            raise ValueError(
                "request-cache typed inputs do not yet support two-batch overlap"
            )
        # This map has fixed addresses and is exclusively owned by CUDA Graph.
        self.cuda_graph_input_buffers = self._allocate_input_buffers(
            self.buffer_max_seq_len
        )
        self.feedback_specs = tuple(
            FeedbackTensorSpec(
                name=name,
                dtype=self.cache_info_map[name].dtype,
                dim=self.cache_info_map[name].dim,
                fill_value=0,
            )
            for name in self.feedback_keys
        )
        self.feedback_future_map = None
        logger.info(
            "RequestCache tensor schema: inputs=%s feedback=%s server=%s",
            [spec.name for spec in self.input_tensor_specs],
            [spec.name for spec in self.feedback_specs],
            list(self.server_output_keys),
        )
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

        return self

    def embedding_lookup(self, rid, input_ids_list, kwargs={}):
        if not hasattr(self.model, "embedding_lookup"):
            return None

        ret_dict = {}
        # _dataflow_logger.debug(f"embedding_lookup input_ids:{input_ids_list} kwargs:{kwargs} {self.run_device}")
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

    @staticmethod
    def _direct_input_tensor_map(omni_flow_info: Dict[str, Any]) -> Dict[str, Any]:
        value = omni_flow_info.get("request_cache_input_tensors") or {}
        return value if isinstance(value, dict) else {}

    @classmethod
    def _direct_input_slice(cls, omni_flow_info, key, start, length):
        """Return a direct create_output slice, or None if not fully covered."""
        tensor = cls._direct_input_tensor_map(omni_flow_info).get(key)
        if tensor is None or length < 0:
            return None
        if int(start) < 0 or int(start) + int(length) > len(tensor):
            return None
        return tensor[int(start):int(start) + int(length)]

    def _input_ids_slice(self, *, omni_flow_info, session_id, rid, start, length, tolist=False):
        direct = self._direct_input_slice(omni_flow_info, HISTORY_INPUT_IDS_KEY, start, length)
        if direct is not None:
            if tolist:
                return direct.view(-1).tolist() if isinstance(direct, torch.Tensor) else list(direct)
            return direct
        return self.params_manager.get_global_params(
            "history_info", sub_names_list=[[HISTORY_INPUT_IDS_KEY]],
            session_id=session_id, req_id=rid,
            start_len=start, end_len=start + length, tolist=tolist,
        )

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
        recv_req.input_extra_infos = extra_info
        recv_req.prefill_atomic_ranges = list(
            extra_info.get("prefill_atomic_ranges") or []
        )
        # paged_hash_ids = self.params_manager.get_global_params("history_paged_hash_ids", session_id=session_id, req_id=rid, tolist=True)
        # paged_hash_ids = omni_flow_info["paged_hash_ids"]
        # new_paged_hash_ids = omni_flow_info["new_paged_hash_ids"]
        # read_page_count = math.ceil(prefill_len / self.page_size)
        # omni_flow_info["paged_hash_ids"] = paged_hash_ids[read_page_count:] + new_paged_hash_ids
        # total_page_count = math.ceil((prefill_len + extend_len + max_new_tokens) / self.page_size)
        # if len(omni_flow_info["paged_hash_ids"]) != total_page_count:
        #     logger.error(f"patch_req_info paged_hash_ids error {len(paged_hash_ids)} != {total_page_count}") 
        if "request_cache_input_tensors" in omni_flow_info:
            omni_flow_info["request_cache_input_tensors"] = self.params_manager.get_real_tensor(
                omni_flow_info["request_cache_input_tensors"]
            )
            for name, tensor in omni_flow_info["request_cache_input_tensors"].items():
                if len(tensor) != prefill_len:
                    raise ValueError(
                        f"request_cache_input_tensors[{name!r}] must be a full tensor: "
                        f"rows={len(tensor)} != prefill_len={prefill_len}"
                    )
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
        """Chunk-wise 提前发布总开关；旧变量仅作为兼容 fallback。"""
        configured = os.environ.get("OMNI_FLOW_ENABLE_CHUNKWISE_KV_PUBLISH")
        if configured is None:
            configured = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", "1")
        return configured == "1"


    def _kv_pool_enabled(self) -> bool:
        """Whether KV pages are allocated from the external MM-backed pool.

        ``enable_omni_kv_cache`` is the current independent switch.  Keep the
        legacy ``enable_request_cache == 2`` value as a compatibility fallback.
        """
        return bool(
            getattr(self, "enable_omni_kv_cache", False)
            or self.enable_request_cache == 2
        )

    @staticmethod
    def _kv_publish_mode() -> str:
        """返回唯一支持的 ``chunk`` 模式。

        旧部署可能仍配置 ``layer``；该模式已删除，明确告警后安全回退到
        post-forward chunk-wise 完整页发布。
        """
        configured = os.environ.get("OMNI_FLOW_KV_PUBLISH_MODE", "chunk").strip().lower()
        if configured == "layer":
            logger.warning(
                "OMNI_FLOW_KV_PUBLISH_MODE=layer is no longer supported; "
                "falling back to chunk-wise KV publish"
            )
        elif configured not in ("", "chunk"):
            logger.warning(
                f"Unsupported OMNI_FLOW_KV_PUBLISH_MODE={configured!r}; "
                "falling back to chunk-wise KV publish"
            )
        return "chunk"

    def read_from_request_cache_wrapper(self, forward_batch):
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

    def finish_forward(self, forward_batch) -> None:
        """Finish stream ownership and publish complete KV pages.

        Overlap inputs are prepared before model execution on a different
        stream.  Recording their forward-stream use during preparation is too
        early: the model kernels that consume them have not been queued yet.
        Refresh the allocator lifetime here, after ``model.forward`` has
        submitted its final consumer.
        """
        self.record_request_cache_input_stream(forward_batch)
        if not forward_batch.forward_mode.is_extend(
            include_draft_extend_v2=True
        ):
            return
        self._finish_kv_publish_for_forward(
            list(forward_batch.extend_prefix_lens_cpu),
            list(forward_batch.extend_seq_lens_cpu),
            forward_batch.reqs,
        )

    @staticmethod
    def record_request_cache_input_stream(forward_batch) -> None:
        """Keep batch-owned accelerator inputs alive through current work."""
        values = getattr(forward_batch, "request_cache_input", None) or {}
        streams = {}
        for value in values.values():
            if not isinstance(value, torch.Tensor) or value.device.type == "cpu":
                continue
            stream = streams.get(value.device)
            if stream is None:
                stream = torch.get_device_module(
                    value.device
                ).current_stream(value.device)
                streams[value.device] = stream
            value.record_stream(stream)

    # Compatibility alias for callers/tests that used the implementation
    # detail before the lifecycle hook became part of ModelRunner's exception
    # boundary.
    _record_request_cache_input_stream = record_request_cache_input_stream

    @staticmethod
    def _initialize_multimodal_fill_mask(buffers, offset: int, length: int):
        """Set the generic modality overlay mask for one active token range."""
        mask = buffers.get(MULTIMODAL_FILL_MASK_KEY)
        if not isinstance(mask, torch.Tensor):
            return False
        mask[offset : offset + length].zero_()
        return True

    def cuda_graph_capture_one_batch(self, forward_batch, extend_lens):
        extend_lens_sum = sum(extend_lens)
        fixed_buffers = self.cuda_graph_input_buffers
        specs = self.input_tensor_specs
        capacity = min(
            (value.shape[0] for value in fixed_buffers.values()),
            default=int(getattr(self, "buffer_max_seq_len", 0)),
        )
        if extend_lens_sum > capacity:
            raise ValueError(
                "request-cache CUDA Graph capture exceeds fixed input capacity: "
                f"{extend_lens_sum} > {capacity}"
            )
        ret_tensor_dict = {}
        for spec in specs:
            part_value = fixed_buffers[spec.name][:extend_lens_sum]
            part_value.fill_(spec.fill_value)
            ret_tensor_dict[spec.name] = part_value
        # logger.info(f"read_from_request_cache: ret_tensor_dict:{ret_tensor_dict}")
        setattr(forward_batch, f"request_cache_input", ret_tensor_dict)
        if hasattr(self.model, "capture_one_decode"):
            self.model.capture_one_decode(forward_batch, self.model_runner)
        return ret_tensor_dict

    def cuda_graph_replay(
        self,
        forward_batch,
        capture_bs,
        raw_bs,
        prefix_lens,
        extend_lens,
        reqs,
        *,
        enable_overlap=False,
    ):
        """Populate only the fixed-address graph buffers for one replay."""
        capture_bs = int(capture_bs)
        raw_bs = int(raw_bs)
        if enable_overlap:
            source = getattr(forward_batch, "request_cache_input", None) or {}
        else:
            # Build normal inputs in batch-owned storage first. Padding reqs are
            # graph implementation details and never enter history/model hooks.
            source = self.read_from_request_cache(
                forward_batch,
                raw_bs,
                list(prefix_lens[:raw_bs]),
                list(extend_lens[:raw_bs]),
                list(reqs[:raw_bs]),
            )
        staged = stage_cuda_graph_inputs(
            self.cuda_graph_input_buffers,
            source,
            raw_rows=raw_bs,
            capture_rows=capture_bs,
            specs=self.input_tensor_specs,
        )
        # Preserve explicitly declared non-tensor metadata without allowing it
        # to masquerade as a captured tensor input.
        for key, value in source.items():
            if key not in staged and not isinstance(value, torch.Tensor):
                staged[key] = value
        forward_batch.request_cache_input = staged
        return staged

    def _copy_request_inputs(
        self, *, omni_flow_info, session_id, rid, to_tensor_dict,
        from_offset, to_offset, length,
    ):
        """Copy configured inputs from direct tensors, falling back per field."""
        history_buffer = {}
        for cache_init_info in getattr(self, "input_cache_init_info_list", ()):
            name = cache_init_info.name
            if name == "input_ids" or name not in to_tensor_dict:
                continue
            destination = to_tensor_dict[name][to_offset:to_offset + length]
            direct = self._direct_input_slice(omni_flow_info, name, from_offset, length)
            if direct is not None:
                source = direct
                if not isinstance(source, torch.Tensor):
                    source = torch.as_tensor(source)
                if source.ndim == 1 and destination.ndim == 2:
                    source = source.view(-1, 1)
                destination.copy_(source.to(device=destination.device, dtype=destination.dtype))
            else:
                history_buffer[name] = destination
        if history_buffer:
            self.params_manager.get_global_params(
                "history_info",
                # history_info is a group of independent tensor layouts.
                # Ask only for the destinations present in this staging
                # buffer. Leaving sub_names_list unset asks MemoryManager for
                # every history field, including output-only fields such as
                # history_input_hash_ids, which cannot be copied into this
                # input-only tensor_buffer.
                #
                # These names are alternatives on one layout axis. Using
                # [[a], [b]] would instead request the Cartesian key (a, b)
                # and does not describe two history tensors.
                sub_names_list=[list(history_buffer)],
                session_id=session_id, req_id=rid,
                tensor_buffer=history_buffer,
                start_len=from_offset, end_len=from_offset + length,
            )

    def _fill_multimodal_mask_from_history(
        self, *, omni_flow_info, session_id, rid, buffers,
        history_offset, buffer_offset, length,
    ):
        """Fill a model-specific mask from history IDs when the model opts in."""
        mask = buffers.get(MULTIMODAL_FILL_MASK_KEY)
        pad_ids = getattr(self, "multimodal_pad_token_ids", ())
        if mask is None or not pad_ids or length <= 0:
            return False
        direct_mask = self._direct_input_slice(
            omni_flow_info, MULTIMODAL_FILL_MASK_KEY, history_offset, length,
        )
        if direct_mask is not None:
            mask[buffer_offset:buffer_offset + length, 0].copy_(
                direct_mask.view(-1).to(device=mask.device, dtype=torch.bool)
            )
            return True
        ids = self._input_ids_slice(
            omni_flow_info=omni_flow_info, session_id=session_id, rid=rid,
            start=history_offset, length=length, tolist=True,
        )
        if len(ids) != length:
            raise RuntimeError(
                f"multimodal mask history short read: {len(ids)} != {length}"
            )
        ids_tensor = torch.tensor(ids, dtype=torch.int64, device=mask.device)
        pad_tensor = torch.tensor(pad_ids, dtype=torch.int64, device=mask.device)
        mask[buffer_offset:buffer_offset + length, 0] = torch.isin(ids_tensor, pad_tensor)
        return True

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

    def read_from_request_cache(
        self,
        forward_batch,
        bs,
        prefix_lens,
        extend_lens,
        reqs,
        *,
        buffers=None,
    ):
        assert bs == len(prefix_lens), f"ERROR {bs} != {len(prefix_lens)}"
        assert bs == len(extend_lens), f"ERROR {bs} != {len(extend_lens)}"
        assert bs == len(reqs), f"ERROR {bs} != {len(reqs)}"
        extend_lens_sum = sum(extend_lens)
        if buffers is None:
            buffers = self._allocate_batch_input_buffers(extend_lens_sum)
        elif any(value.shape[0] < extend_lens_sum for value in buffers.values()):
            raise ValueError(
                "request-cache destination is smaller than the scheduled token count"
            )
        model_prefill = getattr(self.model, "fill_input_buffer_prefill", None)
        model_decode = getattr(self.model, "fill_input_buffer_decode", None)
        model_outputs = {}
        output_prefix = 0
        need_broadcast = False
        # global_state = [None for _ in range(bs)]
        if RequestCache._initialize_multimodal_fill_mask(buffers, 0, extend_lens_sum):
            model_outputs[MULTIMODAL_FILL_MASK_KEY] = True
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
            omni_flow_info = input_extra_infos["omni_flow"]
            session_id = omni_flow_info["session_id"]
            prefill_len = omni_flow_info["prefill_len"]
            # input_tensor = input_extra_infos["omni_flow"]["input_tensor"]
            output_tensors = input_extra_infos["omni_flow"].get("output_tensors", {})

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
                buffer_offset = output_prefix - input_extend_len - output_extend_len
                if self.attn_tp_rank == 0:
                    self._copy_request_inputs(
                        omni_flow_info=omni_flow_info,
                        session_id=session_id, rid=rid, to_tensor_dict=buffers,
                        from_offset=input_prefix_len, to_offset=buffer_offset,
                        length=input_extend_len,
                    )
                if model_prefill is not None:
                    model_outputs.update(model_prefill(
                        buffers=buffers, req=req,
                        history_offset=input_prefix_len,
                        buffer_offset=buffer_offset,
                        length=input_extend_len,
                    ) or {})
                if self._fill_multimodal_mask_from_history(
                    omni_flow_info=omni_flow_info,
                    session_id=session_id, rid=rid, buffers=buffers,
                    history_offset=input_prefix_len, buffer_offset=buffer_offset,
                    length=input_extend_len,
                ):
                    model_outputs[MULTIMODAL_FILL_MASK_KEY] = True
            if output_extend_len > 0:
                # 同上，need_broadcast 在所有 rank 设为 True
                need_broadcast = True
                buffer_offset = output_prefix - output_extend_len
                decode_offset = output_prefix_len - prefill_len
                if self.attn_tp_rank == 0:
                    copy_keys = tuple(
                        key for key in self.input_keys if key in output_tensors
                    )
                    self._copy_tensor(
                        output_tensors, buffers, copy_keys,
                        decode_offset, buffer_offset, output_extend_len,
                    )
                if model_decode is not None:
                    model_outputs.update(model_decode(
                        buffers=buffers, req=req,
                        decode_offset=decode_offset,
                        generation_step=max(
                            int(decode_offset) + int(output_extend_len), 0
                        ),
                        history_offset=output_prefix_len,
                        buffer_offset=buffer_offset,
                        length=output_extend_len,
                    ) or {})

            # logger.info(f"read_from_request_cache cache_offset:{len(cache_offset)} output_offset:{len(output_offset)} cache_offset2:{cache_offset2} output_offset2:{output_offset2} ")
            # {self.output_ids_tmp_tensor.shape if self.output_ids_tmp_tensor is not None else None} {self.output_embs_tmp_tensor.shape if self.output_embs_tmp_tensor is not None else None} {self.buffer_tmp_tensor_index_map}

        ret_tensor_dict = {}
        for key, buffer in buffers.items():
            part_value = buffer[:extend_lens_sum]
            if (
                key in self.input_keys
                and self.attn_tp_size > 1
                and need_broadcast
            ):
                broadcast_wrapper(part_value, 0, self.attn_tp_group.device_group)
            ret_tensor_dict[key] = part_value
        for key, value in model_outputs.items():
            if key in buffers and value is True:
                ret_tensor_dict[key] = buffers[key][:extend_lens_sum]
                continue
            if key in ret_tensor_dict and ret_tensor_dict[key] is not value:
                raise ValueError(f"model request-cache input collision: {key!r}")
            ret_tensor_dict[key] = value
        setattr(forward_batch, "request_cache_input", ret_tensor_dict)
        return ret_tensor_dict

    @staticmethod
    def _is_inactive_overlap_request(req):
        """Return whether a delayed overlap result no longer owns a write slot.

        The overlap scheduler may launch one speculative decode before the CPU
        processes the previous sample.  If that previous sample reaches the
        request's stop condition, the delayed speculative result still arrives,
        but it must not be appended to the per-request output buffer.
        """
        if bool(getattr(req, "is_retracted", False)):
            return True
        finished = getattr(req, "finished", None)
        return bool(finished()) if callable(finished) else False

    def write_to_request_cache(
        self,
        bs,
        prefix_lens,
        extend_lens,
        reqs,
        output_ids,
        output_tensor_dict,
        *,
        skip_inactive_overlap_requests=False,
    ):
        # KV publication is finalized by finish_forward immediately after the
        # extend forward; history/sample writeback must not publish decode ranges.
        # output_keys 为空（本 Role 未绑定 history_info 输出通路）时无需回写：
        # 采样结果不需要落进 history_info / kv session。原样返回，跳过 offset_map
        # 计算与 _copy_tensor / append。
        if not self.output_keys:
            return output_ids, output_tensor_dict
        # SGLang 为 prefill-only batch 生成占位 next_token_ids，但不会调用
        # model.sample，因此 output_tensor_dict 为 None。该 batch 没有新采样
        # token / multi_ids 可写回；继续执行会在下面向 None 写 history ids。
        # 这常见于含较长音频占位 prompt 的分块 prefill，不能误判成 multi_id
        # 采样失败。
        if output_tensor_dict is None:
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
            output_prefix += extend_len
            # ``output_prefix`` remains based on the original batch layout so
            # later active rows keep their source offsets.  Only the stale
            # request's destination write is suppressed.
            if (
                skip_inactive_overlap_requests
                and self._is_inactive_overlap_request(req)
            ):
                continue
            input_extra_infos = self._get_extra_info(req.input_extra_infos)
            if "omni_flow" not in input_extra_infos:
                logger.info(f"[WARNING][{req.input_extra_infos}] omni_flow read input_extra_infos error")
                return
            omni_flow_info = input_extra_infos["omni_flow"]
            prefill_len = omni_flow_info["prefill_len"]
            # Intermediate prefill chunks carry a placeholder sample.
            if prefix_len < prefill_len:
                continue
            rid = req.rid
            session_id = omni_flow_info["session_id"]
            req_time = omni_flow_info["req_time"]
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

        output_tensor_dict[HISTORY_INPUT_IDS_KEY] = output_ids
        for k, v in offset_map.items():
            output_tensors = v[2]
            # 模型可能产生比该 Role 配置更多的通用输出。例如 stateless ASR
            # sample 同时返回 next-token embedding 与 hash ids，但它只声明并创建
            # embedding output buffer；ids/hash 无需落 history。只复制源、目标都
            # 存在的 key，不能因 history hash 未配置而跳过 embedding writeback。
            copy_keys = tuple(
                key for key in output_tensor_dict if key in output_tensors
            )
            self._copy_tensor(
                output_tensor_dict, output_tensors, copy_keys,
                v[4], v[3], v[5],
            )
  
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

    def init_request_cache_overlap(self, native_future_map):
        """Bind custom feedback to the native token future-slot namespace."""
        self.native_future_map = native_future_map
        self.feedback_future_map = (
            FeedbackFutureMap(
                native_future_map.future_buffer_len,
                self.run_device,
                self.feedback_specs,
            )
            if self.feedback_specs
            else None
        )

    def prepare_request_cache_inputs(self, model_worker_batch):
        """Build storage owned by the current scheduled batch."""
        if not self.input_tensor_specs:
            model_worker_batch.request_cache_input = None
            return None
        if (
            model_worker_batch.forward_mode.is_decode()
            or model_worker_batch.forward_mode.is_idle()
        ):
            rows = int(model_worker_batch.input_ids.numel())
            model_worker_batch.request_cache_input = (
                self._allocate_batch_input_buffers(rows)
            )
        else:
            self.read_from_request_cache_overlap(model_worker_batch)
        return model_worker_batch.request_cache_input

    @staticmethod
    def _merge_model_input_updates(buffers, updates):
        for key, value in (updates or {}).items():
            if value is True and key in buffers:
                continue
            if isinstance(value, torch.Tensor):
                if key not in buffers:
                    raise ValueError(
                        f"model returned undeclared request-cache tensor {key!r}"
                    )
                if value is not buffers[key]:
                    raise ValueError(f"model request-cache input collision: {key!r}")
            else:
                buffers[key] = value

    def _fill_overlap_decode_inputs(self, model_worker_batch, buffers):
        model_decode = getattr(self.model, "fill_input_buffer_decode", None)
        if model_decode is None:
            return
        reqs = model_worker_batch.reqs
        if model_worker_batch.forward_mode.is_decode():
            seq_lens = model_worker_batch.seq_lens_cpu.view(-1).tolist()
            if len(seq_lens) != len(reqs):
                raise RuntimeError(
                    "overlap request-cache seq/request count mismatch: "
                    f"{len(seq_lens)} != {len(reqs)}"
                )
            for index, (req, seq_len) in enumerate(zip(reqs, seq_lens)):
                input_extra_infos = self._get_extra_info(req.input_extra_infos)
                omni_flow_info = input_extra_infos.get("omni_flow") or {}
                prefill_len = int(omni_flow_info.get("prefill_len", 0) or 0)
                history_offset = int(seq_len) - 1
                updates = model_decode(
                    buffers=buffers,
                    req=req,
                    decode_offset=history_offset - prefill_len,
                    generation_step=max(history_offset - prefill_len + 1, 0),
                    history_offset=history_offset,
                    buffer_offset=index,
                    length=1,
                )
                self._merge_model_input_updates(buffers, updates)
            return

        # Mixed EXTEND batches contain flattened prefill rows followed by the
        # live decode contribution of each request. Re-run only the decode
        # derivation after future feedback has overlaid schedule-side staging.
        if not model_worker_batch.forward_mode.is_extend():
            return
        cursor = 0
        for req, prefix_len, extend_len in zip(
            reqs,
            model_worker_batch.extend_prefix_lens,
            model_worker_batch.extend_seq_lens,
        ):
            input_extra_infos = self._get_extra_info(req.input_extra_infos)
            omni_flow_info = input_extra_infos.get("omni_flow") or {}
            prefill_len = int(omni_flow_info.get("prefill_len", 0) or 0)
            prefix_len = int(prefix_len)
            extend_len = int(extend_len)
            output_len = max(prefix_len + extend_len - max(prefill_len, prefix_len), 0)
            if output_len:
                history_offset = prefix_len + extend_len - output_len
                buffer_offset = cursor + extend_len - output_len
                updates = model_decode(
                    buffers=buffers,
                    req=req,
                    decode_offset=history_offset - prefill_len,
                    generation_step=max(
                        history_offset - prefill_len + output_len, 0
                    ),
                    history_offset=history_offset,
                    buffer_offset=buffer_offset,
                    length=output_len,
                )
                self._merge_model_input_updates(buffers, updates)
            cursor += extend_len

    def resolve_request_cache_futures(self, model_worker_batch):
        """Resolve typed feedback before native token IDs mutate in place."""
        if not self.input_tensor_specs:
            model_worker_batch.request_cache_input = None
            return None
        refs = FeedbackInputRefs.capture(model_worker_batch.input_ids)
        rows = int(refs.indices.numel())
        buffers = getattr(model_worker_batch, "request_cache_input", None)
        if buffers is None:
            buffers = self._allocate_batch_input_buffers(rows)
        has_future_feedback = (
            model_worker_batch.forward_mode.is_decode()
            or model_worker_batch.forward_mode.is_mixed()
        )
        if self.feedback_future_map is not None and has_future_feedback:
            gathered = self.feedback_future_map.resolve(refs.indices)
            for spec in self.feedback_specs:
                current = buffers.get(spec.name)
                if current is None:
                    raise ValueError(
                        f"feedback tensor {spec.name!r} is not a model input"
                    )
                current.copy_(
                    torch.where(
                        refs.mask.view(rows, 1),
                        gathered[spec.name],
                        current,
                    )
                )

        # The native token remains authoritative for the logical history ID.
        token_buffer = getattr(
            getattr(self, "native_future_map", None), "token_ids_buf", None
        )
        history_ids = buffers.get(HISTORY_INPUT_IDS_KEY)
        if (
            has_future_feedback
            and isinstance(token_buffer, torch.Tensor)
            and history_ids is not None
        ):
            resolved_ids = token_buffer[refs.indices].to(history_ids.dtype).view(
                rows, 1
            )
            history_ids.copy_(
                torch.where(
                    refs.mask.view(rows, 1), resolved_ids, history_ids
                )
            )

        self._fill_overlap_decode_inputs(model_worker_batch, buffers)
        model_worker_batch.request_cache_input = buffers
        device_tensors = [
            value
            for value in buffers.values()
            if isinstance(value, torch.Tensor) and value.device.type != "cpu"
        ]
        if device_tensors:
            current_stream = torch.get_device_module(
                device_tensors[0].device
            ).current_stream()
            for value in device_tensors:
                value.record_stream(current_stream)
        return buffers

    def store_request_cache_futures(self, future_indices, batch_result):
        if self.feedback_future_map is None:
            return
        output_tensors = batch_result.output_tensor_dict
        if output_tensors is None:
            # Chunked/prefill-only batches do not sample and have no consumer.
            return
        feedback = {
            spec.name: output_tensors[spec.name]
            for spec in self.feedback_specs
            if spec.name in output_tensors
        }
        self.feedback_future_map.store(future_indices, feedback)

    def write_to_request_cache_overlap(self, batch, ids, output_tensor_dict):
        # 调用方 (scheduler_output_processor_mixin.process_batch_result_prefill)
        # 传入的是 ScheduleBatch，不是 ForwardBatch —— ScheduleBatch.batch_size
        # 是方法 (return len(self.reqs))，而 ForwardBatch.batch_size 是 dataclass
        # 字段。历史入参名是 forward_batch 造成误解；这里按实际类型 (ScheduleBatch)
        # 用 len(reqs)/seq_lens_cpu 取 batch 元数据。Overlap scheduler 送入
        # result_queue 的是 ``batch.copy()``；prepare_for_decode 在 overlap 模式
        # 通过 ``seq_lens_cpu = seq_lens_cpu + 1`` 更新 live batch，因此快照仍是
        # 本次采样前的输入边界。这里不能再减一，否则首个采样 token 会写到 row -1
        # 而被丢弃，后续 token 全部左移一行，最后一行则暴露为未初始化数据。
        batch_size = len(batch.reqs)
        sampled_input_lens = [
            int(seq_len)
            for seq_len in batch.seq_lens_cpu.view(batch_size).tolist()
        ]
        if any(seq_len < 0 for seq_len in sampled_input_lens):
            raise ValueError("overlap sample writeback received a negative sequence length")
        self.write_to_request_cache(
            batch_size,
            sampled_input_lens,
            [1] * batch_size,
            batch.reqs,
            ids,
            output_tensor_dict,
            skip_inactive_overlap_requests=True,
        )

    def _validate_sample_output_tensors(
        self, output_tensor_dict, batch_size, next_token_ids
    ):
        """Validate model-produced rows before feedback/D2H publication."""
        if output_tensor_dict is None:
            if self.output_keys:
                raise ValueError("sample returned no request-cache output tensors")
            return
        # Complex-modality models publish their complete state hash through
        # the auxiliary mapping. Pure text may omit the duplicate hash, in
        # which case the native sampled token is its exact identity.
        framework_fields = {HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY}
        if HISTORY_INPUT_HASH_IDS_KEY in self.output_keys:
            info = self.cache_info_map[HISTORY_INPUT_HASH_IDS_KEY]
            hash_value = output_tensor_dict.get(HISTORY_INPUT_HASH_IDS_KEY)
            if hash_value is None:
                hash_value = next_token_ids
            if not isinstance(hash_value, torch.Tensor):
                raise TypeError(
                    f"{HISTORY_INPUT_HASH_IDS_KEY!r} must be a torch.Tensor"
                )
            expected_elements = int(batch_size) * int(info.dim)
            if hash_value.numel() != expected_elements:
                raise ValueError(
                    f"sample hash {HISTORY_INPUT_HASH_IDS_KEY!r} has "
                    f"{hash_value.numel()} elements, expected {expected_elements}"
                )
            hash_value = hash_value.to(info.dtype).reshape(
                int(batch_size), int(info.dim)
            )
            output_tensor_dict[HISTORY_INPUT_HASH_IDS_KEY] = hash_value
            _validate_tensor_for_spec(
                tensor=hash_value,
                spec=FeedbackTensorSpec(
                    info.name, info.dtype, info.dim
                ),
                rows=int(batch_size),
                device=torch.device(self.run_device),
                owner="sample hash",
            )
        required_feedback = {
            spec.name for spec in getattr(self, "feedback_specs", ())
        }
        for info in self.output_cache_init_info_list:
            if info.name in framework_fields:
                continue
            value = output_tensor_dict.get(info.name)
            if value is None:
                # Output storage may also contain prefill/history-only fields
                # which decode deterministically reconstructs (for example
                # zero deep-stack rows). Only explicitly authored feedback is
                # a mandatory sampler result.
                if info.name in required_feedback:
                    raise ValueError(
                        "sample is missing required request-cache feedback "
                        f"{info.name!r}"
                    )
                continue
            spec = FeedbackTensorSpec(
                info.name, info.dtype, info.dim
            )
            _validate_tensor_for_spec(
                tensor=value,
                spec=spec,
                rows=int(batch_size),
                device=torch.device(self.run_device),
                owner="sample output",
            )

    def write_to_request_cache_sample(self, forward_batch, batch_size, next_token_ids, output_tensor_dict, enable_overlap=False):
        # Some model-owned sample hooks consume request_cache_input after the
        # main forward. Record the lifetime at the actual final consumer too.
        self.record_request_cache_input_stream(forward_batch)
        self._validate_sample_output_tensors(
            output_tensor_dict, batch_size, next_token_ids
        )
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
        self.read_from_request_cache_wrapper(tmp_forward_batch)
        extend_input_dict = tmp_forward_batch.request_cache_input
        model_worker_batch.request_cache_input = extend_input_dict
    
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
    
    def alloc_page_for_decode(self, req_ids, need_lens, alloc_lens):
        assert False
        # return self.params_manager.alloc_global_params_page_for_decode("kv_cache", req_ids, need_lens, alloc_lens)

    def publish_finished_req(self, req, total_token_len):
        """在 sglang 释放请求页引用前等待 chunk publish 完成。

        ``OmniFlowRadixCache.cache_finished_req`` 会在本 hook 返回后立即释放
        ``req_pool_idx``。后台任务仅持有 slot id，并不持有独立 lease，因此必须在
        此处完成生命周期屏障，避免 slot 复用后按旧 page id 发布新请求的数据。
        """
        del total_token_len
        self.wait_kv_chunk_publish(req.rid)

    def publish_unfinished_req(self, req, total_token_len):
        """Chunk 间不回收 req slot，保持后台发布与后续计算重叠。"""
        del req, total_token_len

    # ── Chunk-wise 完整页提前发布 ───────────────────────────────────────────

    def publish_kv_full(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        prefix_len: int,
        end_len: int,
    ) -> None:
        """发布已完成 chunk 的完整 KV layout，用于 chunk-wise preload 通知。"""
        if not self._kv_pool_enabled():
            return
        self.params_manager.publish_global_params(
            "kv_cache", session_id, req_id,
            list(page_ids), list(slots), prefix_len, end_len,
            retain_session_mapping=False,
        )
    # ── 后台 chunk-wise 完整发布 worker ─────────────────────────────────────

    def _ensure_kv_publish_worker(self) -> None:
        """惰性启动后台 chunk 发布线程与队列（首次 enqueue 时创建，线程安全）。"""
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
                name="kv-chunk-publish-worker",
                daemon=True,
            )
            self._kv_publish_thread = t
            t.start()

    def _chunk_page_range(self, prefix_len: int, extend_len: int,
                          prefill_len: int) -> tuple:
        """返回本轮 chunk 新变为完整页的半开页下标范围。"""
        start_token = max(0, min(int(prefix_len), int(prefill_len)))
        end_token = max(start_token, min(start_token + int(extend_len), int(prefill_len)))
        return start_token // self.page_size, end_token // self.page_size

    def _maybe_enqueue_prefill_kv_publish(
        self, omni_flow_info: dict, rid: str,
        prefix_len: int, extend_len: int,
        *, ready_event=None,
    ) -> None:
        """把本轮新增完整页投递到后台 chunk-wise 发布 worker（幂等）。

        从 req 的 omni_flow 信息取出 ``slots`` / ``page_ids`` / ``prefill_len``：
          * page_ids 是本 session 到 prefill_len 为止的完整 page 链；
          * slots 与 page_ids 一一对应（match_slots + unmatch_slots）。
        只取前 floor(prefill_len/page_size) 个完整页发布；末尾不满页由 role 的
        residual flush 在数据完整后单独发布，不能在这里提前暴露。

        CP：各 cp rank 负责不同 token 段，KV 按 page_id 轮询切分
        （``page_id % cp_size == cp_rank``）——本 rank 只发布属于自己的那些 page，
        对应 slot 按同一下标选取（cp 下每 rank 的 slot 数量约为 1/cp_size）。

        每个 rid×chunk 页区间只投递一次（``_kv_published_rids`` 去重）。后台发布
        使用完整 layout 且 ``retain_session_mapping=False``；最终权威发布仍由
        ``SglangBackend._KVBookkeeper`` 负责。
        """
        if not self._kv_pool_enabled():
            return
        if not self._kv_publish_enabled():
            return
        session_id = omni_flow_info.get("session_id")
        slots = omni_flow_info.get("slots")
        page_ids = omni_flow_info.get("page_ids")
        prefill_len = omni_flow_info.get("prefill_len")
        if not slots or not page_ids or not prefill_len:
            return
        page_begin, page_end = self._chunk_page_range(
            prefix_len, extend_len, int(prefill_len)
        )
        if page_end <= page_begin:
            return
        # 幂等粒度必须是 rid×chunk 页区间，不能只按 rid，否则长 prefill 只有首个
        # chunk 能通知 preload。
        lock = self.__dict__.setdefault("_kv_published_rids_lock", threading.Lock())
        with lock:
            published = getattr(self, "_kv_published_rids", None)
            if published is None:
                from collections import OrderedDict
                published = OrderedDict()
                self._kv_published_rids = published
            publish_key = (rid, page_begin, page_end)
            if publish_key in published:
                return
            published[publish_key] = None
            while len(published) > 100000:  # 有界，防止长跑泄漏
                published.popitem(last=False)

        # 只发布本 chunk 刚完成的完整页；残页由后续 chunk 或 backend full publish 处理。
        cand_page_ids = list(page_ids)[page_begin:page_end]
        cand_slots = list(slots)[page_begin:page_end]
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
            f"prefill_len={prefill_len}"
        )
        self.enqueue_kv_chunk_publish(
            session_id, rid, pub_page_ids, pub_slots,
            prefix_len=page_begin * self.page_size,
            end_len=page_end * self.page_size,
            ready_event=ready_event,
        )

    def enqueue_kv_chunk_publish(
        self,
        session_id: str,
        req_id: str,
        page_ids: List[int],
        slots: List[int],
        prefix_len: int,
        end_len: int,
        *,
        ready_event=None,
    ) -> None:
        """投递一个 post-forward chunk。

        ``ModelRunner.forward`` returns after enqueueing CUDA work, not after
        that work has completed.  In overlap mode the publisher runs on a CPU
        thread while the forward stream may still be writing the same KV
        pages.  Carry the forward-stream completion event with the task so the
        worker, rather than the scheduler, owns the synchronization.
        """
        if not self._kv_pool_enabled():
            return
        self._ensure_kv_publish_worker()
        done_event = threading.Event()
        with self._kv_task_lock_get():
            events = getattr(self, "_kv_publish_events", None)
            if events is None:
                events = {}
                self._kv_publish_events = events
            events.setdefault(req_id, []).append(done_event)
        self._kv_publish_queue.put({
            "session_id": session_id,
            "req_id": req_id,
            "page_ids": list(page_ids),
            "slots": list(slots),
            "prefix_len": prefix_len,
            "end_len": end_len,
            "ready_event": ready_event,
            "done_event": done_event,
        })

    def _kv_publish_worker(self) -> None:
        """后台发布 post-forward 已完整就绪的 chunk 页面。"""
        import queue as _queue
        while True:
            try:
                task = self._kv_publish_queue.get(timeout=1.0)
            except _queue.Empty:
                continue
            if task is None:  # 停止哨兵
                break
            try:
                rid = task["req_id"]
                _t0 = time.time()
                ready_event = task.get("ready_event")
                if ready_event is not None:
                    # Do not make the scheduler synchronize the forward
                    # stream: only the background consumer needs the pages to
                    # be complete before publishing them.
                    ready_event.synchronize()
                self.publish_kv_full(
                    task["session_id"], rid,
                    task["page_ids"], task["slots"],
                    task["prefix_len"], task["end_len"],
                )
                logger.info(
                    f"[kv-publish-worker] done(chunk) "
                    f"session={task['session_id']} req={rid} "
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
                done_event = task.get("done_event")
                if done_event is not None:
                    done_event.set()
                self._kv_publish_queue.task_done()

    def stop_kv_publish_worker(self, timeout: float = 5.0) -> None:
        """安全停止 worker；超时保留线程引用并报错，禁止伪装成已停止。"""
        if getattr(self, "_kv_publish_thread", None) is None:
            return
        thread = self._kv_publish_thread
        self._kv_publish_stop.set()
        self._kv_publish_queue.put(None)
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise TimeoutError("KV publish worker did not stop within timeout")
        self._kv_publish_thread = None

    def _record_kv_ready_event(self):
        """Record completion of KV writes on the current accelerator stream.

        External KV publication is unsafe without a stream/event primitive:
        returning ``None`` is reserved for CPU execution, where operations are
        synchronous.  Accelerator backends must either provide the standard
        PyTorch device-module stream API or fail before metadata is published.
        """
        device = torch.device(getattr(self, "run_device", "cpu"))
        if device.type == "cpu":
            return None

        try:
            device_module = torch.get_device_module(device)
        except (AttributeError, RuntimeError) as exc:
            raise RuntimeError(
                f"external KV publication requires stream events on {device}"
            ) from exc

        is_available = getattr(device_module, "is_available", None)
        if callable(is_available) and not is_available():
            raise RuntimeError(
                f"external KV publication device is unavailable: {device}"
            )
        event_type = getattr(device_module, "Event", None)
        current_stream = getattr(device_module, "current_stream", None)
        if not callable(event_type) or not callable(current_stream):
            raise RuntimeError(
                f"external KV publication requires stream events on {device}"
            )

        try:
            event = event_type(enable_timing=False)
        except TypeError:
            # Some PrivateUse1 accelerators expose Event without CUDA's
            # optional timing keyword while retaining the same ordering API.
            event = event_type()
        event.record(current_stream(device))
        return event

    def _finish_kv_publish_for_forward(self, prefix_lens, extend_lens, reqs) -> None:
        """Post-forward 按本轮新增完整页投递 chunk-wise 提前发布。"""
        if not self._kv_pool_enabled() or not self._kv_publish_enabled():
            return
        assert len(prefix_lens) == len(extend_lens) == len(reqs)
        self._kv_publish_mode()  # 触发旧 layer/未知配置的兼容告警。
        ready_event = self._record_kv_ready_event()
        for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens):
            if req is None:
                continue
            info = self._get_extra_info(
                getattr(req, "input_extra_infos", None)
            )
            omni = info.get("omni_flow") if isinstance(info, dict) else None
            if not omni:
                logger.warning(
                    "[kv-publish] missing request metadata; skip "
                    f"rid={getattr(req, 'rid', '<unknown>')} "
                    f"prefix_len={prefix_len} extend_len={extend_len}"
                )
                continue
            self._maybe_enqueue_prefill_kv_publish(
                omni, req.rid,
                prefix_len=prefix_len, extend_len=extend_len,
                ready_event=ready_event,
            )

    # ── 请求清理屏障 ───────────────────────────────────────────────────────
    def _kv_task_lock_get(self):
        lock = getattr(self, "_kv_task_lock", None)
        if lock is None:
            lock = self.__dict__.setdefault("_kv_task_lock", threading.Lock())
        return lock

    def wait_kv_chunk_publish(self, req_id: str) -> None:
        """请求 slot 回收前等待本 rid 已入队的 chunk 发布结束。

        Chunk task 已在 post-forward 产生，不能中途取消；等待完成可防止 slot 被复用时
        后台线程仍读取旧请求。超时必须抛错以阻止调用方继续回收 slot。
        """
        if not self._kv_pool_enabled() or not self._kv_publish_enabled():
            return
        with self._kv_task_lock_get():
            publish_events = list(getattr(self, "_kv_publish_events", {}).get(req_id, []))
        wait_timeout = getattr(self, "_kv_cancel_wait_timeout", 10.0)
        if any(not event.wait(timeout=wait_timeout) for event in publish_events):
            # 保留 event，避免把仍在运行的任务误判成已退出。调用方不得继续释放
            # req_pool_idx；否则 worker 会读取已复用 slot 中的其他请求数据。
            raise TimeoutError(
                "KV chunk publish worker did not finish before slot release: "
                f"req={req_id} timeout={wait_timeout}s"
            )
        with self._kv_task_lock_get():
            events = getattr(self, "_kv_publish_events", None)
            if events is not None:
                events.pop(req_id, None)

    # 兼容曾短暂暴露的旧方法名；语义是等待而非取消。
    cancel_kv_publish_sync = wait_kv_chunk_publish
