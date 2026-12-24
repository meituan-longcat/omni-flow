from omni_flow.compute_flow.llm.request_tensors import (
    FeedbackTensorSpec, _validate_tensor_for_spec, stage_cuda_graph_inputs,
)
from omni_flow.compute_flow.llm.engine_outputs import complete_standard_sample_outputs

import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import torch
import dataclasses
import os
import time

from sglang.srt.server_args import ServerArgs
from sglang.srt.distributed.parallel_state import (
    get_attn_cp_group as get_attention_cp_group,
    get_attn_context_model_parallel_rank as get_attention_cp_rank,
    get_attn_context_model_parallel_world_size as get_attention_cp_size,
    get_attn_tp_group as get_attention_tp_group,
    get_attn_tensor_model_parallel_world_size as get_attention_tp_size,
    get_attn_tensor_model_parallel_rank as get_attention_tp_rank,
)

from omni_flow.utils import logging

from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.backends.sglang.adapter import SglangCacheAdapter
from omni_flow.compute_flow.llm.request_schema import parse_cache_name_dtype_dim
from omni_flow.compute_flow.llm.backends.sglang.plugin import register_sglang_extensions

register_sglang_extensions()

logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.request_cache")
_FRAMEWORK_HISTORY_FIELDS = frozenset((SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY))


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
class FeedbackInputRefs:
    """Pool indices and flattened input rows, captured before native resolution."""

    indices: torch.Tensor
    rows: torch.Tensor
    input_rows: int

    @classmethod
    def capture(cls, batch) -> "FeedbackInputRefs":
        prefill = getattr(batch, "prefill_input_ids_cpu", None)
        mixed = getattr(batch, "mix_running_indices", None)
        pool_indices = getattr(batch, "req_pool_indices", None)
        input_ids = getattr(batch, "input_ids", None)
        if prefill is not None:
            prefix_rows = prefill.numel()
            if mixed is not None:
                return cls(mixed, torch.arange(prefix_rows, prefix_rows + mixed.numel(),
                    device=mixed.device), prefix_rows + mixed.numel())
            device = input_ids.device if input_ids is not None else getattr(batch, "device", "cpu")
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return cls(empty, empty, prefix_rows)
        if batch.forward_mode.is_decode():
            if pool_indices is None:
                raise ValueError("decode feedback requires native req_pool_indices")
            return cls(pool_indices, torch.arange(pool_indices.numel(), device=pool_indices.device), pool_indices.numel())
        rows = 0 if input_ids is None else input_ids.numel()
        device = input_ids.device if input_ids is not None else getattr(batch, "device", "cpu")
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return cls(empty, empty, rows)


class FeedbackFutureMap:
    """Feedback storage indexed by SGLang 0.5.21 request-pool slots.

    No independent allocation cursor or negative-token-ID protocol. Scheduler
    ownership and its physical forward fence govern reuse of these slots.
    """

    def __init__(
        self,
        req_pool_size: int,
        device: torch.device,
        specs: Iterable[FeedbackTensorSpec],
    ):
        self.req_pool_size = int(req_pool_size)
        if self.req_pool_size <= 0:
            raise ValueError("req_pool_size must be positive")
        self.device = torch.device(device)
        self.specs = tuple(specs)
        names = [spec.name for spec in self.specs]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate feedback tensor specs: {names}")
        self.buffers = {
            spec.name: torch.full(
                (self.req_pool_size, spec.dim),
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

    def _validate_indices(self, indices):
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64 or indices.ndim != 1:
            raise TypeError("feedback requires one-dimensional int64 request-pool indices")
        if indices.device != self.device:
            raise ValueError(f"feedback indices device {indices.device} != {self.device}")

    def store(self, indices: torch.Tensor, tensors: Mapping[str, torch.Tensor]) -> None:
        self._validate_indices(indices)
        rows = indices.numel()
        if rows == 0:
            return
        torch._assert_async(((indices > 0) & (indices < self.req_pool_size)).all(),
                            "feedback producer indices must be live request-pool slots")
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
            # Advanced indexing with copy_ would write a temporary gather.
            # index_copy_ owns the sampled values before static graph outputs
            # are reused by the next replay; indices need not be contiguous.
            self.buffers[spec.name].index_copy_(0, indices, tensors[spec.name])

    def resolve(self, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._validate_indices(indices)
        # Advanced indexing returns owned gather tensors, never a pool view.
        return {name: value[indices] for name, value in self.buffers.items()}


def _cuda_graph_fully_disabled(server_args) -> bool:
    if getattr(server_args, "disable_cuda_graph", False):
        return True
    graph_cfg = getattr(server_args, "cuda_graph_config", None)
    if graph_cfg is not None:
        decode = (
            graph_cfg.get("decode")
            if isinstance(graph_cfg, dict)
            else getattr(graph_cfg, "decode", None)
        )
        prefill = (
            graph_cfg.get("prefill")
            if isinstance(graph_cfg, dict)
            else getattr(graph_cfg, "prefill", None)
        )
        decode_backend = (
            decode.get("backend")
            if isinstance(decode, dict)
            else getattr(decode, "backend", None)
        )
        prefill_backend = (
            prefill.get("backend")
            if isinstance(prefill, dict)
            else getattr(prefill, "backend", None)
        )
        if decode_backend == "disabled" and prefill_backend == "disabled":
            return True
    return bool(getattr(server_args, "disable_decode_cuda_graph", False)) and bool(
        getattr(server_args, "disable_prefill_cuda_graph", False)
    )


class RequestCache(SglangCacheAdapter):
    """SGLang numerical layouts and views of engine-owned resources.

    The LLM engine owns KV/history allocation and publication. Worker-side
    bindings import those capabilities and retain their actual compute/copy
    fences; they do not allocate a second KV cache or own a second session
    lifecycle. Remaining legacy RPC adapters below are migration work, not
    an alternative resource authority.
    """


    @staticmethod
    def merge_callback_outputs(callbacks, output):
        from omni_flow.compute_flow.llm.backends.sglang.request_bridge import merge_callback_outputs
        return merge_callback_outputs(callbacks, output)

    def create_auxiliary_view(self, runner):
        from .native_bundle import DraftCacheView
        return DraftCacheView(self, runner)

    def prepare_speculative_inputs(self, forward_batch):
        if (getattr(self, 'speculative_feedback_contract', None) is not None
                and forward_batch.forward_mode.is_target_verify()):
            from .speculative_feedback import candidate_inputs
            candidate_inputs(self, forward_batch)

    def bind_numerical_driver(self, runner, scheduler_bridge):
        from .native_driver_binding import bind_numerical_driver
        bind_numerical_driver(runner, self, scheduler_bridge)

    def bind_numerical_bundle(self, worker):
        from .native_driver_binding import bind_numerical_bundle
        bind_numerical_bundle(worker, self)

    def bind_numerical_result(self, batch, result):
        from .native_driver_binding import bind_numerical_result
        bind_numerical_result(batch, result)

    def validate_numerical_result(self, batch, result):
        from .native_driver_binding import validate_numerical_result
        validate_numerical_result(batch, result)

    def create_external_allocator(self, token_to_kv_pool):
        from .slots import create_external_allocator
        token_pool = getattr(token_to_kv_pool, "full_kv_pool", token_to_kv_pool)
        logical_page = getattr(token_pool, "external_logical_page_size", token_to_kv_pool.page_size)
        projector = self.slot_projector(page_size=logical_page, device=token_to_kv_pool.device)
        return create_external_allocator(token_to_kv_pool, slot_projector=projector)

    def expand_prefix_slots(
        self,
        slots,
        prefix_len,
        *,
        offset=0,
        reserved_tokens=0,
        index_capacity=None,
        page_size=None,
        device=None,
    ):
        return self.slot_projector(page_size=page_size, device=device).expand_prefix_indices(
            slots, prefix_len, offset=offset, reserved_tokens=reserved_tokens, index_capacity=index_capacity
        )

    def create_external_state_allocator(self, *, size, device, group_id):
        from .slots import ExternalStateSlotAllocator
        return ExternalStateSlotAllocator(size=size, device=device, group_id=group_id)

    def create_external_prefix_cache(self, params):
        from .external_prefix_cache import OmniExternalPrefixCache
        return OmniExternalPrefixCache(params, self)

    def bind_token_pool(self, pool, geometry):
        from .pool_binding import bind_token_pool_geometry
        return bind_token_pool_geometry(self, pool, geometry)

    def prepare_capacity_profile(self, profile):
        from .pool_binding import prepare_capacity_profile
        return prepare_capacity_profile(self, profile)

    def negotiate_capacity_profile(self, profile):
        from .pool_binding import negotiate_capacity_profile
        return negotiate_capacity_profile(self, profile)

    def state_partition(self, state_shape, shape, *, field, rank, size, replica_stride=None):
        from .state_layout import state_partition
        if replica_stride is None:
            replica_stride = getattr(self, "_linear_replica_stride", None)
        return state_partition(
            state_shape, shape, field=field, rank=rank, size=size,
            replica_stride=replica_stride,
        )

    def create_scheduler_bridge(self, scheduler):
        from omni_flow.compute_flow.llm.backends.sglang.request_bridge import bind_generation_scheduler
        return bind_generation_scheduler(scheduler, self)

    def __init__(self,
            server_args: ServerArgs, gpu_id: int, run_device, create: bool, *, params_manager=None):
        super().__init__(model=server_args.model_path,
                         revision=getattr(server_args, "revision", None),
                         params_manager=params_manager)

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
        self.prefill_cuda_graph_enabled = request_cache_config.get("prefill_cuda_graph", False)
        if type(self.prefill_cuda_graph_enabled) is not bool:
            raise ValueError("request_cache_config.prefill_cuda_graph must be boolean")
        if self.prefill_cuda_graph_enabled:
            from omni_flow.compute_flow.utils.device import get_device_backend

            if not get_device_backend(self.run_device).supports_llm_prefill_graph("sglang"):
                self.prefill_cuda_graph_enabled = False
        self.prefill_cuda_graph_input_buffers = None
        # Both scheduler knobs are batch-wide token budgets. RequestCache uses
        # the same budget and has no model-local chunk-size configuration.
        staging_tokens = int(server_args.chunked_prefill_size or 0)
        if staging_tokens <= 0:
            staging_tokens = int(server_args.max_prefill_tokens)
        if staging_tokens <= 0:
            raise ValueError("RequestCache requires a positive prefill token budget")
        from omni_flow.compute_flow.llm.backends.sglang.initialization import (
            decode_graph_batch_sizes,
        )
        graph_batch_sizes = (
            decode_graph_batch_sizes(server_args)
            or getattr(server_args, "cuda_graph_bs", None)
            or ()
        )
        graph_capacity = max(
            int(getattr(server_args, "cuda_graph_max_bs_decode", 0) or 0),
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
        from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
        self.feedback_keys = next_decode_input_names(request_cache_config)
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
        # input_cache_init_info_list.append(RequestCacheInitInfo(name=SEQUENCE_INPUT_IDS_KEY, dtype=torch.int32, dim=1))
        # output_cache_init_info_list.append(RequestCacheInitInfo(name=SEQUENCE_INPUT_IDS_KEY, dtype=torch.int32, dim=1))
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

        No mask is synthesized when the model does not declare this capability.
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
        # .21 resolves automatic page geometry in the worker's runtime config;
        # the original immutable ServerArgs can legitimately retain None.
        page_size = model_runner.page_size
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("request-cache requires resolved worker page geometry")
        self.kv_page_stripe = None
        if getattr(self, 'enable_omni_kv_cache', False):
            from sglang.srt.runtime_context import get_parallel
            from omni_flow.compute_flow.llm.backends.slot_projection import PageLayoutInterpreter
            width = get_parallel().attn_dcp_size
            if type(width) is not int or width < 1:
                raise ValueError("request-cache requires a resolved decode context width")
            if width > 1:
                try:
                    raw_interleave = getattr(get_parallel(), 'dcp_interleave_size', None)
                except (ValueError, RuntimeError):
                    raw_interleave = None
                if raw_interleave is None:
                    interleave = page_size
                    if hasattr(get_parallel(), 'override_permanently'):
                        get_parallel().override_permanently(dcp_interleave_size=page_size)
                else:
                    interleave = int(raw_interleave)
                if interleave != page_size:
                    raise ValueError(
                        f"Omni Data Flow requires page-level DCP (dcp_interleave_size == page_size == {page_size}) "
                        f"when attn_dcp_size={width} > 1, got dcp_interleave_size={interleave}"
                    )
                self.kv_page_stripe = dict(
                    stride=width,
                    first=get_parallel().attn_dcp_rank,
                )
            else:
                interleave = 1
            from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
                validate_hybrid_page_and_dcp_constraints,
            )
            server_args = getattr(self, "server_args", None)
            backend_name = (
                getattr(server_args, "decode_attention_backend", None)
                or getattr(server_args, "attention_backend", None)
            )
            has_linear = getattr(getattr(model_runner, "req_to_token_pool", None), "mamba_pool", None) is not None
            validate_hybrid_page_and_dcp_constraints(
                attention_backend=backend_name,
                compute_page_size=page_size,
                dcp_size=width,
                dcp_interleave_size=interleave,
                has_linear_state=has_linear,
            )
            self.page_layout_interpreter = PageLayoutInterpreter.from_layout(
                compute_page_tokens=page_size,
                page_stripe=self.kv_page_stripe,
            )
            page_size = self.page_layout_interpreter.logical_page_tokens
        self.page_size = page_size
        self.model_config = model_config
        self.model = model
        self.model_runner = model_runner
        from omni_flow.compute_flow.llm.backends.sglang.adapter import (
            kv_replica_participants, kv_resource_group, kv_pipeline_membership, kv_data_parallel_rank,
        )
        self.configure_model_layout(model_config, model_runner,
                                    replica_participants=kv_replica_participants(),
                                    resource_group=kv_resource_group(),
                                    pipeline=kv_pipeline_membership(),
                                    data_parallel_rank=kv_data_parallel_rank())
        self.model_input_specs = self._model_input_specs()
        self.model_input_keys = tuple(self.model_input_specs)
        self.multimodal_pad_token_ids = self._model_multimodal_pad_token_ids()
        self.input_tensor_specs = self._input_specs()
        self.speculative_feedback_contract = getattr(model, 'speculative_feedback_contract', None)
        if self.input_tensor_specs and not model_runner.spec_algorithm.is_none():
            from .speculative_feedback import TokenLocalFeedback
            if not isinstance(self.speculative_feedback_contract, TokenLocalFeedback):
                raise ValueError('typed speculation requires explicit token/position-local feedback compute')
            if not _cuda_graph_fully_disabled(self.server_args):
                raise ValueError('typed speculative feedback currently requires eager execution')
            if not self.server_args.disable_overlap_schedule:
                raise ValueError('typed speculative feedback requires synchronous accepted-output handoff')
            if self.server_args.speculative_eagle_topk != 1:
                raise ValueError('typed speculative feedback currently requires a chain proposal')
        if (
            self.input_tensor_specs
            and getattr(self.server_args, "dllm_algorithm", None) is not None
            and not _cuda_graph_fully_disabled(self.server_args)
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
        self._refresh_sample_output_caches()
        logger.info(
            "RequestCache tensor schema: inputs=%s feedback=%s server=%s",
            [spec.name for spec in self.input_tensor_specs],
            [spec.name for spec in self.feedback_specs],
            list(self.server_output_keys),
        )


        self.attn_tp_group = get_attention_tp_group()
        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()

        # CP identifies the compute/agreement group, not persistent KV ownership.
        # Zigzag prefill gathers full KV before storing it; DCP has a separate
        # token-strided layout. Resource grants must follow registered physical
        # component layouts, never an inferred page_id % cp_size rule.
        self.attn_cp_rank = get_attention_cp_rank()
        self.attn_cp_size = get_attention_cp_size()

        return self

    def _refresh_sample_output_caches(self) -> None:
        """Precompute immutable per-step validation and sampling metadata."""
        outputs = getattr(self, "output_cache_init_info_list", ())
        self._run_device_obj = torch.device(self.run_device)
        self._output_field_names = frozenset(info.name for info in outputs)
        self._required_feedback_names = frozenset(
            spec.name for spec in getattr(self, "feedback_specs", ())
        )
        self._output_validation_specs = tuple(
            (info.name, FeedbackTensorSpec(info.name, info.dtype, info.dim))
            for info in outputs
            if info.name not in _FRAMEWORK_HISTORY_FIELDS
        )
        hash_info = getattr(self, "cache_info_map", {}).get(SEQUENCE_INPUT_HASH_IDS_KEY)
        self._hash_output_spec = (
            None
            if hash_info is None
            else FeedbackTensorSpec(hash_info.name, hash_info.dtype, hash_info.dim)
        )
        self._standard_sample_required = {
            info.name: ((info.dim,), info.dtype) for info in outputs
        }

    def embedding_tensors(self, rid, input_ids_list, kwargs):
        """Numerical model lookup only; the native owner handles output IO."""
        prepare_ids = getattr(self.model, "prepare_embedding_input_ids", None)
        if callable(prepare_ids):
            input_ids_list = prepare_ids(input_ids_list, kwargs)
            if (not isinstance(input_ids_list, list) or any(not isinstance(row, list)
                    or any(type(token) is not int or token < 0 for token in row)
                    for row in input_ids_list)):
                raise ValueError("model embedding preparation must return token-ID rows")
        lookup = getattr(self.model, "embedding_lookup", None)
        if callable(lookup):
            emb = lookup(input_ids_list, device=self.run_device, kwargs=kwargs)
        else:
            from omni_flow.compute_flow.llm.engine_outputs import model_input_embeddings
            ids = torch.tensor([token for row in input_ids_list for token in row],
                               dtype=torch.long, device=self.run_device)
            emb = model_input_embeddings(self.model, ids)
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
            input_ids_offset = torch.tensor(input_ids_offset, dtype=torch.int32, device=self.cache_device)
            outputs = {"input_ids": input_ids_concat, "input_ids_offset": input_ids_offset, "embs": embs}
            return outputs
        return {}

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








    def _kv_pool_enabled(self) -> bool:
        """Whether the request uses the external MM-backed KV pool."""
        return bool(self.enable_omni_kv_cache)


    def finish_forward(self, forward_batch) -> None:
        """Numerical allocator lifetime only; native scope owns resource finish."""
        self.record_request_cache_input_stream(forward_batch)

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

    def supports_prefill_cuda_graph(self):
        if not self.prefill_cuda_graph_enabled:
            return False
        if not callable(getattr(self.model, "prepare_prefill_graph_body_inputs", None)):
            raise ValueError("prefill_cuda_graph requires a model body-input adapter")
        return True

    def cuda_graph_capture_prefill(self, forward_batch):
        if not self.supports_prefill_cuda_graph():
            raise RuntimeError("prefill CUDA graph is disabled")
        # Lazily allocate only after SGLang selects an enabled prefill backend.
        # Decode and prefill keep separate static storage; eager input views
        # never alias either capture-owned set.
        if self.prefill_cuda_graph_input_buffers is None:
            self.prefill_cuda_graph_input_buffers = self._allocate_input_buffers(self.buffer_max_seq_len)
        rows = len(forward_batch.input_ids)
        if rows > self.buffer_max_seq_len:
            raise ValueError("prefill capture bucket exceeds request input capacity")
        inputs = {}
        for spec in self.input_tensor_specs:
            value = self.prefill_cuda_graph_input_buffers[spec.name][:rows]
            value.fill_(spec.fill_value)
            inputs[spec.name] = value
        forward_batch.request_cache_input = inputs
        return inputs

    def prefill_cuda_graph_body_inputs(self, forward_batch):
        # This pure-compute semantic adapter executes INSIDE capture. Derived
        # positions/features consequently read the newly staged rows on replay.
        return self.model.prepare_prefill_graph_body_inputs(
            forward_batch.input_ids, forward_batch.positions, forward_batch)

    def cuda_graph_replay_prefill(self, forward_batch, static_forward_batch, *,
                                 raw_num_tokens, capture_num_tokens):
        if not self.prefill_cuda_graph_enabled or self.prefill_cuda_graph_input_buffers is None:
            raise RuntimeError("prefill CUDA graph input buffers were not captured")
        source = getattr(forward_batch, "request_cache_input", None)
        if source is None:
            raise ValueError("prefill CUDA graph requires scheduler-prepared request inputs")
        staged = stage_cuda_graph_inputs(self.prefill_cuda_graph_input_buffers, source,
            raw_rows=raw_num_tokens, capture_rows=capture_num_tokens,
            specs=self.input_tensor_specs)
        for key, value in source.items():
            if key not in staged and not isinstance(value, torch.Tensor):
                staged[key] = value
        static_forward_batch.request_cache_input = staged
        static_forward_batch.reqs = forward_batch.reqs
        return staged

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
        source = getattr(forward_batch, "request_cache_input", None)
        if source is not None or enable_overlap:
            # Both .21 scheduler modes resolve the request-slot relay before
            # forward. Reuse that batch-owned snapshot: rereading history would
            # discard resolved feedback and invoke model input hooks twice.
            source = source or {}
        else:
            raise RuntimeError("graph replay requires inputs from the bound native numerical driver")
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










    def init_request_cache_overlap(self, native_future_map):
        """Bind custom feedback to the native request-pool namespace."""
        # Bind the actual method once. The native bundle accepts only its
        # partial with the current numerical indices; no request resource
        # callback may enter through the on_publish numerical parameter.
        self._native_numerical_driver.bind_future_map(native_future_map)
        self.native_future_map = native_future_map
        self.feedback_future_map = (
            FeedbackFutureMap(
                native_future_map.req_pool_size,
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
        # Numerical relay storage only. The startup-bound Rust driver prepares
        # history/current inputs under the original projection on the actual
        # compute thread, before invoking model input hooks and forward.
        rows = FeedbackInputRefs.capture(model_worker_batch).input_rows
        model_worker_batch.request_cache_input = self._allocate_batch_input_buffers(rows)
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


    def resolve_request_cache_futures(self, model_worker_batch):
        """Gather slot feedback before native resolution consumes mixed staging."""
        if not self.input_tensor_specs:
            model_worker_batch.request_cache_input = None
            return None
        trace = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        began = time.perf_counter() if trace else 0.0
        refs = FeedbackInputRefs.capture(model_worker_batch)
        rows = refs.input_rows
        buffers = getattr(model_worker_batch, "request_cache_input", None)
        if buffers is None:
            buffers = self._allocate_batch_input_buffers(rows)
        has_future_feedback = refs.indices.numel() > 0
        resolved_fields = []
        if self.feedback_future_map is not None and has_future_feedback:
            gathered = self.feedback_future_map.resolve(refs.indices)
            for spec in self.feedback_specs:
                current = buffers.get(spec.name)
                if current is None:
                    raise ValueError(
                        f"feedback tensor {spec.name!r} is not a model input"
                    )
                current.index_copy_(0, refs.rows, gathered[spec.name])
                resolved_fields.append(spec.name)

        # The native token remains authoritative for the logical history ID.
        token_buffer = getattr(
            getattr(self, "native_future_map", None), "output_tokens_buf", None
        )
        history_ids = buffers.get(SEQUENCE_INPUT_IDS_KEY)
        if (
            has_future_feedback
            and isinstance(token_buffer, torch.Tensor)
            and history_ids is not None
        ):
            resolved_ids = token_buffer[refs.indices].to(history_ids.dtype).view(
                refs.indices.numel(), 1
            )
            history_ids.index_copy_(0, refs.rows, resolved_ids)
            resolved_fields.append(SEQUENCE_INPUT_IDS_KEY)

        feedback_done = time.perf_counter() if trace else 0.0
        # Model input hooks run once in the native numerical driver.
        model_done = time.perf_counter() if trace else 0.0
        if has_future_feedback and resolved_fields:
            resolved_count = int(refs.indices.numel())
            buffers["_omni_future_resolved"] = (
                rows - resolved_count,
                rows,
                tuple(resolved_fields),
            )
        model_worker_batch.request_cache_input = buffers
        self.record_request_cache_input_stream(model_worker_batch)
        if trace:
            ended = time.perf_counter()
            logger.info("[ttft.forward.inputs] rids=%s decode=%s rows=%d begin_mono=%.9f end_mono=%.9f feedback_ms=%.3f model_ms=%.3f retain_ms=%.3f", ",".join(getattr(req, "rid", "") for req in (getattr(model_worker_batch, "reqs", ()) or ())), model_worker_batch.forward_mode.is_decode(), rows, began, ended, (feedback_done-began)*1000, (model_done-feedback_done)*1000, (ended-model_done)*1000)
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
        if not feedback:
            return
        if len(feedback) == len(self.feedback_specs):
            self.feedback_future_map.store(future_indices, feedback)
            return
        self.feedback_future_map._validate_indices(future_indices)
        rows = future_indices.numel()
        if rows > 0:
            for spec in self.feedback_specs:
                value = feedback.get(spec.name)
                if value is None:
                    continue
                _validate_tensor_for_spec(
                    tensor=value,
                    spec=spec,
                    rows=rows,
                    device=self.feedback_future_map.device,
                    owner="feedback producer",
                )
                self.feedback_future_map.buffers[spec.name].index_copy_(
                    0, future_indices, value
                )

    def _validate_sample_output_tensors(
        self, output_tensor_dict, batch_size, next_token_ids
    ):
        """Validate model-produced rows before feedback/D2H publication."""
        if output_tensor_dict is None:
            if self.output_keys:
                raise ValueError("sample returned no request-cache output tensors")
            return
        batch_rows = int(batch_size)
        run_device = getattr(self, "_run_device_obj", None)
        if run_device is None:
            run_device = torch.device(self.run_device)
        # Complex-modality models publish their complete state hash through
        # the auxiliary mapping. Pure text may omit the duplicate hash, in
        # which case the native sampled token is its exact identity.
        if SEQUENCE_INPUT_HASH_IDS_KEY in self.output_keys:
            info = self.cache_info_map[SEQUENCE_INPUT_HASH_IDS_KEY]
            hash_value = output_tensor_dict.get(SEQUENCE_INPUT_HASH_IDS_KEY)
            if hash_value is None:
                hash_value = next_token_ids
            if not isinstance(hash_value, torch.Tensor):
                raise TypeError(
                    f"{SEQUENCE_INPUT_HASH_IDS_KEY!r} must be a torch.Tensor"
                )
            expected_elements = batch_rows * int(info.dim)
            if hash_value.numel() != expected_elements:
                raise ValueError(
                    f"sample hash {SEQUENCE_INPUT_HASH_IDS_KEY!r} has "
                    f"{hash_value.numel()} elements, expected {expected_elements}"
                )
            hash_value = hash_value.to(info.dtype).reshape(
                batch_rows, int(info.dim)
            )
            output_tensor_dict[SEQUENCE_INPUT_HASH_IDS_KEY] = hash_value
            hash_spec = getattr(self, "_hash_output_spec", None) or FeedbackTensorSpec(
                info.name, info.dtype, info.dim
            )
            _validate_tensor_for_spec(
                tensor=hash_value,
                spec=hash_spec,
                rows=batch_rows,
                device=run_device,
                owner="sample hash",
            )
        required_feedback = getattr(self, "_required_feedback_names", None)
        if required_feedback is None:
            required_feedback = {
                spec.name for spec in getattr(self, "feedback_specs", ())
            }
        validation_specs = getattr(self, "_output_validation_specs", None)
        if validation_specs is None:
            validation_specs = tuple(
                (info.name, FeedbackTensorSpec(info.name, info.dtype, info.dim))
                for info in self.output_cache_init_info_list
                if info.name not in _FRAMEWORK_HISTORY_FIELDS
            )
        allow_omit_embs = bool(getattr(self, "_allow_omit_ephemeral_history_embs", False))
        for name, spec in validation_specs:
            value = output_tensor_dict.get(name)
            if value is None:
                # Output storage may also contain prefill/history-only fields
                # which decode deterministically reconstructs (for example
                # zero deep-stack rows). Every derived next-step input is
                # a mandatory sampler result unless explicitly skipped for
                # stateless ephemeral multimodal-overlay requests whose decode
                # never reads cached input_embs.
                if name in required_feedback and not (
                    allow_omit_embs and name == SEQUENCE_INPUT_EMBS_KEY
                ):
                    raise ValueError(
                        "sample is missing required next-decode input "
                        f"{name!r}"
                    )
                continue
            _validate_tensor_for_spec(
                tensor=value,
                spec=spec,
                rows=batch_rows,
                device=run_device,
                owner="sample output",
            )

    def standard_sample_outputs(self, model, tokens):
        """Normal engine sampling still emits the declared standard history rows."""
        if not self.output_cache_init_info_list:
            return None
        required = getattr(self, "_standard_sample_required", None)
        if required is None:
            required = {
                info.name: ((info.dim,), info.dtype)
                for info in self.output_cache_init_info_list
            }
        return complete_standard_sample_outputs(model, tokens, required, {})

    def write_to_request_cache_sample(self, forward_batch, batch_size, next_token_ids, output_tensor_dict, enable_overlap=False):
        # Some model-owned sample hooks consume request_cache_input after the
        # main forward. Record the lifetime at the actual final consumer too.
        self.record_request_cache_input_stream(forward_batch)
        if output_tensor_dict is None:
            self._validate_sample_output_tensors(
                None, batch_size, next_token_ids
            )
            return next_token_ids, None
        # Tensor outputs use the existing prepared buffers; plain JSON columns
        # are request metadata, never MM tensors or generated history rows.
        tensors, metadata = {}, {}
        registered_outputs = getattr(self, "_output_field_names", None)
        if registered_outputs is None:
            registered_outputs = frozenset(
                info.name for info in self.output_cache_init_info_list
            )
        for name, value in output_tensor_dict.items():
            if isinstance(value, torch.Tensor):
                tensors[name] = value
            else:
                if name in registered_outputs:
                    raise ValueError("registered sample tensor cannot be replaced by metadata")
                if not isinstance(name, str) or not isinstance(value, (list, tuple)) or len(value) != batch_size:
                    raise ValueError("sample metadata must contain one JSON value per request")
                metadata[name] = value
        output_tensor_dict = tensors
        reqs = getattr(forward_batch, "reqs", None)
        allow_omit = bool(
            reqs
            and getattr(self, "multimodal_pad_token_ids", ())
            and os.environ.get("OMNI_FLOW_SKIP_EPHEMERAL_SAMPLE_EMBS", "1").strip().lower()
            not in ("0", "false", "no", "off")
            and all(
                not (
                    self._get_extra_info(getattr(r, "input_extra_infos", None))
                    .get("omni_flow", {})
                    .get("sequence_has_history", False)
                    or self._get_extra_info(getattr(r, "input_extra_infos", None))
                    .get("omni_flow", {})
                    .get("session_hold", False)
                )
                for r in reqs
                if r is not None
            )
        )
        self._allow_omit_ephemeral_history_embs = allow_omit
        try:
            self._validate_sample_output_tensors(
                output_tensor_dict, batch_size, next_token_ids
            )
        finally:
            self._allow_omit_ephemeral_history_embs = False
        # Numerical values cross the fixed sample ABI unchanged. The native
        # scope captures declared tensor rows and serializes per-row metadata;
        # Python never advances output frontiers or starts resource IO.
        output_tensor_dict.update(metadata)
        return next_token_ids, output_tensor_dict
