# SPDX-License-Identifier: Apache-2.0
"""Paged-KV and shared-weight adapter for Engine-backed direct SRT forward.

Mirrors :mod:`omni_flow.compute_flow.llm.backends.sglang.request_cache` (the generation
adapter) — both subclass :class:`SharedKVAndWeightManager` so they
share the cross-process KV / weight plumbing — but adds a Scheduler-side
``register_scheduler_endpoints`` classmethod that attaches external-forward
shortcuts (``external_forward`` / ``external_forward_ping``) to
the sglang Scheduler instance.

Selection happens via the same ``REQUEST_CACHE_MODULE_PATH`` env that
sglang's ``sglang/srt/mem_cache/request_cache.py`` already reads:

   External forward: REQUEST_CACHE_MODULE_PATH=omni_flow.compute_flow.llm.backends.sglang.external_forward_cache

sglang's Scheduler.__init__ then reaches the right subclass via the
module-level ``RequestCache`` symbol (sglang reads it through
``importlib.import_module(env)``); when the external-forward subclass is
loaded, ``Scheduler.__init__`` additionally calls
``RequestCache.register_scheduler_endpoints(self)`` so the hook lands on
that Scheduler instance.
"""
from __future__ import annotations

import os
import time
from contextlib import nullcontext
from typing import Any

import torch

from omni_flow.compute_flow.llm.backends.sglang.adapter import SglangCacheAdapter
from omni_flow.compute_flow.llm.backends.sglang.plugin import register_sglang_extensions
from omni_flow.utils import logging

register_sglang_extensions()
logger = logging.getLogger(__name__)


def _external_forward_profile_enabled() -> bool:
    """Return whether per-phase external-forward timings are requested.

    Keep profiling opt-in because the CUDA synchronizations needed for useful
    GPU timings perturb the latency they measure.  The switch applies to every
    direct-forward caller using this transport.
    """

    return os.getenv("OMNI_FLOW_EXTERNAL_FORWARD_PROFILE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _cuda_module_profile_enabled() -> bool:
    return os.getenv("OMNI_FLOW_CUDA_MODULE_PROFILE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _copy_hidden_states_to_output(out_view, hidden_states) -> None:
    out_shape = tuple(out_view.shape)
    hidden_shape = tuple(hidden_states.shape)
    if out_shape != hidden_shape:
        raise RuntimeError(
            f"[backbone] output buffer mismatch: out={out_shape}, "
            f"hidden={hidden_shape}"
        )
    out_view.copy_(hidden_states.to(out_view.dtype))


def _install_native_release_endpoints(scheduler, client, rank):
    """One startup binding; preserve actual inherited/instance declarations.

    These two slots have no built-in Scheduler implementation. A caller that
    already supplies either callback must explicitly migrate that binding;
    never silently replace its actual resource release behavior.
    """
    import inspect
    missing = object()
    names = ("external_forward_release", "external_workspace_release")
    for name in names:
        if inspect.getattr_static(scheduler, name, missing) is not missing:
            raise TypeError(f"{name}: existing release binding conflicts with native endpoint registration")
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.integration.rpc import RpcExecutionScope
    bindings = native.bind_external_release_endpoints(client, rank, RpcExecutionScope.STAGE_LOCAL)
    for name, binding in zip(names, bindings, strict=True):
        setattr(scheduler, name, binding)


def _declare_native_release_endpoints(completions):
    """Declare expectations on the original owner once it exists at startup.

    Installation precedes SchedulerBridge construction. Final native binding
    checks the actual callback types/operations/scope on every participant;
    these declarations never authorize a replacement or create a second owner.
    """
    completions.declare_native_endpoint("external_forward_release", "external.retained.release/v1")
    completions.declare_native_endpoint("external_workspace_release", "external.workspace.release/v1")


def _initialize_external_numerics(layout, slots, device):
    """Fixed Tensor allocation only, on the actual claimed compute stream.

    Rust owns validation, cache placement and the receipt. No resource wire,
    client, capability or resolver is provided to this numerical bridge.
    """
    from omni_flow.compute_flow.llm.resident_forward_spec import _prepare_batch_tensors
    tensors = _prepare_batch_tensors(layout, device)
    mapping = None
    if slots is not None:
        source = torch.tensor(slots["canonical"], device=device, dtype=torch.int64)
        target = (None if slots["canonical"] == slots["targets"] else
                  torch.tensor(slots["targets"], device=device, dtype=torch.int64))
        mapping = (slots["page_size"], source, target)
    return tensors, mapping


class RequestCache(SglangCacheAdapter):
    """External-forward RequestCache.

    Inherits shared KV/weight plumbing and adds exactly one resident-model
    forward transport. It owns no diffusion scheduling or sampling state.

    * :meth:`register_scheduler_endpoints` — called by sglang's Scheduler
      ``__init__`` (see ``sglang/srt/managers/scheduler.py``); attaches
      ``external_forward`` / ``external_forward_ping`` shortcuts
      so :class:`SglangExternalForwardRuntime` can reach them via
      ``Engine.collective_rpc``.
    """


    # Class-level handle to the live tp_worker; set once by
    # ``register_scheduler_endpoints``. Lives on the class (not the
    # singleton instance) so the unbound forward hook — which gets
    # set on the Scheduler via ``setattr`` and is invoked with
    # ``scheduler`` as its ``self`` at call time — can still find it
    # by going through ``RequestCache._tp_worker`` instead of through
    # the bound ``self``.
    _tp_worker: Any = None
    _tp_rank: int = 0
    _cuda_module_profiler: Any = None
    def bind_numerical_driver(self, runner, scheduler_bridge):
        from sglang.srt.integration.request_runtime import numerical_implementation
        import omni_flow_data_flow_v2_native as native
        self._native_numerical_driver = native.NativeBoundedNumericalDriver(
            numerical_implementation(runner))

    def bind_numerical_result(self, batch, result):
        from .native_driver_binding import bind_numerical_result
        bind_numerical_result(batch, result)

    def validate_numerical_result(self, batch, result):
        from .native_driver_binding import validate_numerical_result
        validate_numerical_result(batch, result)

    def create_external_allocator(self, token_to_kv_pool):
        from .slots import create_external_allocator
        return create_external_allocator(token_to_kv_pool)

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
        from omni_flow.compute_flow.llm.backends.sglang.request_bridge import SchedulerBridge
        bridge = SchedulerBridge(scheduler)
        _declare_native_release_endpoints(bridge.rpc.completions)
        bridge.rpc.completions.declare_native_endpoint("external_workspace_prepare", "external.workspace.prepare/v1")
        bridge.rpc.completions.declare_native_endpoint("external_forward", "external.forward/v1")
        return bridge


    def __init__(self,
            server_args, gpu_id: int, run_device, create: bool):
        # 基类构造里建立 self.params_manager = MemoryManagerClient()
        super().__init__()
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.run_device = run_device
        # request_cache 输入/输出 param buffer 开关（history/param 通路）。
        # External forward directly invokes model_runner.forward and does not
        # pass through the model runner's request preparation /
        # read_/write_to_request_cache 等 param buffer hook，故本属性目前**不被
        # 任何判定读取**。保留仅为与 LLM RequestCache 接口对齐 + 便于将来若接回
        # scheduler hook 时复用。KV 是否 MM 共享改由下方 enable_omni_kv_cache 判定。
        self.enable_request_cache = getattr(server_args, "enable_request_cache", 0)
        # 外部 MM-backed 全局 KV pool 开关（与 enable_request_cache 正交）。
        # sglang/srt/mem_cache/memory_pool.py:_alloc/_free_kv_cache 通过
        # ``RequestCache.get_instance().enable_omni_kv_cache`` 判断 KV buffer 是否
        # 走 MM 共享分配。The owning role propagates
        # ``enable_omni_kv_cache`` into the embedded Engine ServerArgs.
        self.enable_omni_kv_cache = bool(
            getattr(server_args, "enable_omni_kv_cache", False)
        )

    @classmethod
    def register_scheduler_endpoints(cls, scheduler) -> None:
        """Attach the model-forward transport to one Scheduler process.

        Called once per Scheduler subprocess from ``Scheduler.__init__``
        when the external-forward RequestCache subclass is the one resolved
        from ``REQUEST_CACHE_MODULE_PATH``.
        """
        cls._tp_worker = scheduler.tp_worker
        from sglang.srt.runtime_context import get_parallel
        cls._tp_rank = int(get_parallel().tp_rank)

        def _ping(**kwargs):
            client = cls.get_instance().params_manager._native_client
            if not all(callable(getattr(client, name, None)) for name in
                       ("prepare_retained_forward_async", "finish_retained_forward_async",
                        "prepare_workspace_grants_async", "finish_workspace_grants_async")):
                raise RuntimeError("native client lacks retained forward lifecycle support")
            logger.info(
                "[backbone] ping ok tp_rank=%s gpu_id=%s",
                cls._tp_rank,
                getattr(scheduler.tp_worker.model_runner, "gpu_id", "?"),
            )

        import inspect
        import omni_flow_data_flow_v2_native as native
        from sglang.srt.integration.rpc import RpcExecutionScope
        # Validate every actual descriptor before installing either native
        # endpoint. An existing inherited/instance callback is never replaced.
        missing = object()
        # Legacy resource hooks cannot silently survive as ignored overrides.
        # Explicit numerical overrides below receive no resource protocol.
        for name in ("_external_forward", "_external_forward_impl", "begin_native_forward", "finish_native_forward"):
            if inspect.getattr_static(cls, name, missing) is not missing:
                raise TypeError(f"{name}: legacy resource callback must migrate to a typed native endpoint")
        for name in ("external_forward", "external_workspace_prepare", "external_forward_ping"):
            if inspect.getattr_static(scheduler, name, missing) is not missing:
                raise TypeError(f"{name}: existing binding conflicts with native prepared worker")
        device = torch.device(cls._tp_worker.model_runner.device)
        if device.type != "cpu" and device.index is None:
            from omni_flow.compute_flow.utils.device import normalize_accelerator_device
            device = torch.device(normalize_accelerator_device(device))
        cache = cls.get_instance()
        prepare, forward = native.bind_external_worker_endpoints(
            cache.params_manager._native_client, cls._tp_rank, str(device),
            bool(getattr(cache, "enable_omni_kv_cache", False)),
            _initialize_external_numerics, cls._external_forward_compute,
            RpcExecutionScope.STAGE_LOCAL)
        _install_native_release_endpoints(scheduler,
            cache.params_manager._native_client, cls._tp_rank)
        scheduler.external_forward_ping = _ping
        scheduler.external_workspace_prepare = prepare
        scheduler.external_forward = forward
        logger.info(
            "[backbone] hooks registered tp_rank=%s",
            cls._tp_rank,
        )

    def init_buffer(self, model_config, model, model_runner):
        """Declare shared KV geometry; inputs and outputs use native grants."""
        if self.enable_omni_kv_cache:
            from sglang.srt.runtime_context import get_parallel
            from omni_flow.compute_flow.llm.backends.sglang.adapter import (
                kv_resource_group, kv_replica_participants, kv_pipeline_membership, kv_data_parallel_rank,
            )
            self.configure_model_layout(model_config, model_runner,
                resource_group=kv_resource_group(), replica_participants=kv_replica_participants(),
                pipeline=kv_pipeline_membership(), data_parallel_rank=kv_data_parallel_rank())
            self.attn_tp_group = get_parallel().attn_tp_group
        return self

    def read_from_request_cache_wrapper(self, forward_batch):
        """Preserve IPC inputs when the native-KV path activates this adapter.

        enable_request_cache installs the scheduler endpoint even when no
        external KV pool is used. ModelRunner then calls this hook before
        forward; the endpoint has already reconstructed its inputs via IPC.
        Ordinary generation batches must not silently bypass cache handling.
        """
        if not getattr(forward_batch, "_omni_external_forward", False):
            raise RuntimeError("external-forward adapter only accepts external-forward batches")

    @classmethod
    def _external_forward_compute(cls, inputs, prepared, native_completion_scope):
        try:
            return cls._external_forward_compute_impl(inputs, prepared, native_completion_scope)
        finally:
            # Eager external forwards rebuild attention metadata on every
            # call. Drop backend-held aliases to request inputs before the
            # outer native endpoint records completion. Persistent KV/model
            # buffers remain owned by the backend.
            backend = cls._tp_worker.model_runner.attn_backend
            if hasattr(backend, "forward_metadata"):
                backend.forward_metadata = None

    @classmethod
    def _external_forward_compute_impl(cls, inputs, prepared, native_completion_scope):
        """Invoked on every Scheduler via ``collective_rpc``. Builds a minimal
        ``ForwardBatch`` from the native Tmp capability spec, runs ``model_runner.forward``,
        writes hidden_states into the output IPC view (rank-0 only).

        Implementation lives at module scope rather than on the class to
        keep the call signature ``collective_rpc`` expects (positional
        method on Scheduler) without ``self``-bind tricks.
        """
        from omni_flow.compute_flow.llm.backends.sglang.forward_batch import (
            _build_forward_batch, _write_req_to_token,
        )
        from omni_flow.compute_flow.llm.backends.sglang.direct_forward_common import (
            pop_and_validate_flow_euler,
            run_flow_euler_loop,
        )
        from omni_flow.compute_flow.utils.attention_masks import (
            FULL_EXTEND_ATTENTION_KEY,
        )

        profile = _external_forward_profile_enabled()
        profile_start = time.perf_counter() if profile else 0.0
        # Rust has already validated geometry, selected all resources and
        # claimed the original imports. This callback receives no capabilities,
        # resource resolver, client or lifecycle state.
        from types import SimpleNamespace
        spec = SimpleNamespace(**inputs["geometry"])
        prepared_tensors, prepared_mapping = prepared
        model_runner = cls._tp_worker.model_runner
        device = str(model_runner.device)
        module_profile = _cuda_module_profile_enabled()
        if module_profile and cls._cuda_module_profiler is None:
            from omni_flow.compute_flow.llm.backends.sglang.cuda_module_profiler import (
                CudaModuleForwardProfiler,
            )

            cls._cuda_module_profiler = CudaModuleForwardProfiler(
                model_runner.model
            )
            logger.info(
                "[external_forward.cuda_profile] tp_rank=%d "
                "instrumented_modules=%d",
                cls._tp_rank,
                cls._cuda_module_profiler.instrumented_modules,
            )

        input_ids = inputs["input_ids"]
        slot_ids = inputs["slot_ids"]
        from omni_flow.compute_flow.utils.paged_kv_slots import remap_prepared_token_locations
        def remap(locations):
            return (locations if prepared_mapping is None else
                    remap_prepared_token_locations(locations, prepared_mapping))
        slot_ids = remap(slot_ids)
        extras = inputs["model_extras"]
        flow = pop_and_validate_flow_euler(extras, error_cls=RuntimeError)
        mask_kind = (
            "full"
            if bool(extras.get(FULL_EXTEND_ATTENTION_KEY, False))
            else "custom"
        )
        expected_extend = sum(int(item) for item in spec.extend_seq_lens)
        if input_ids.ndim != 1 or int(input_ids.numel()) != expected_extend:
            raise RuntimeError(
                "[backbone] packed input_ids length does not match extend lengths"
            )
        if slot_ids.ndim != 1 or int(slot_ids.numel()) != expected_extend:
            raise RuntimeError(
                "[backbone] packed slot_ids length does not match extend lengths"
            )

        # Optional pre-computed input_embeds (e2e TI2I): produced by
        # llm.get_embedding (text + image_embeds merged at <img> rows).
        # When present we set ``forward_batch.input_embeds`` so
        # model_runner.forward auto-picks the embeds path
        # (model_runner.py L2744-2745); model.forward then skips its
        # own embed_tokens(input_ids) and uses these directly.
        input_embeds = inputs["input_embeds"]
        if input_embeds is not None:
            if input_embeds.ndim < 1 or int(input_embeds.shape[0]) != expected_extend:
                raise RuntimeError("[backbone] input_embeds rows do not match extend lengths")

        fb = _build_forward_batch(spec, input_ids, slot_ids, model_runner, device, prepared_tensors)
        setattr(fb, "extra", extras)
        setattr(fb, "_omni_external_forward", True)
        # The native scheduler normally exposes RequestCache side inputs here.
        # External forward bypasses that path, so mirror the complete opaque
        # model payload. The transport does not interpret model field names.
        setattr(fb, "request_cache_input", extras)
        if input_embeds is not None:
            fb.input_embeds = input_embeds

        # Prefix-KV reuse: when any row carries a non-zero prefix, the
        # attention kernel must gather resident prefix K/V via
        # ``req_to_token`` — which the Scheduler-bypass path never writes.
        # Populate it from the supplied prefix slot ids + out_cache_loc.
        # Guarded by ``sum(extend_prefix_lens) > 0`` so the default
        # recompute-from-scratch path (prefix==0) is untouched.
        prefix_slot_ids = None
        if sum(int(x) for x in spec.extend_prefix_lens) > 0:
            prefix_slot_ids = inputs["prefix_slot_ids"]
            if prefix_slot_ids is not None:
                prefix_slot_ids = remap(prefix_slot_ids)
            _write_req_to_token(spec, fb, prefix_slot_ids, model_runner)
        if profile:
            from omni_flow.compute_flow.utils.device import get_device_backend
            get_device_backend(model_runner.device).synchronize(torch.device(model_runner.device))
            profile_model_start = time.perf_counter()
        logger.debug(
            "[external_forward] rid=%s batch=%d extend_tokens=%d extras=%s",
            spec.rid,
            spec.batch_size,
            expected_extend,
            sorted(extras),
        )

        # Normal SGLang scheduler execution enters inference mode before it
        # calls ModelRunner.  This scheduler-neutral endpoint bypasses that
        # caller, so it must establish the same boundary itself.  Without it,
        # one external forward builds and retains training-only activations
        # until its IPC copy completes, inflating the per-step high-water mark
        # enough for a long C4 request to OOM.
        module_measurement = (
            cls._cuda_module_profiler.measurement()
            if module_profile
            else nullcontext(None)
        )
        cuda_profile = None
        output = None
        logits_output = None
        with torch.inference_mode(), module_measurement as cuda_model_start:
            fb._omni_native_endpoint_scope = native_completion_scope
            def _predict_hidden():
                nonlocal output, logits_output
                output = model_runner.forward(fb)
                logits_output = getattr(output, "logits_output", None)
                if logits_output is None:
                    raise RuntimeError(
                        "[backbone] no logits_output (PP not supported)"
                    )
                hidden = getattr(logits_output, "hidden_states", None)
                if hidden is None:
                    raise RuntimeError("[backbone] hidden_states is None")
                return hidden

            if flow is None:
                hidden_states = _predict_hidden()
            else:
                hidden_states = run_flow_euler_loop(
                    flow=flow, extras=extras, device=device,
                    predict=_predict_hidden, error_cls=RuntimeError,
                ).reshape(tuple(spec.output_shape))
            if module_profile:
                cuda_profile = cls._cuda_module_profiler.finish(cuda_model_start)

            if profile:
                from omni_flow.compute_flow.utils.device import get_device_backend
                get_device_backend(model_runner.device).synchronize(torch.device(model_runner.device))
                profile_model_end = time.perf_counter()

            if int(getattr(model_runner, "tp_rank", 0)) == spec.output_rank:
                out_view = inputs["output"]
                _copy_hidden_states_to_output(out_view, hidden_states)
                # The outer native endpoint records this exact model stream
                # after all DLPack views have been dropped.
                del out_view

        if profile:
            from omni_flow.compute_flow.utils.device import get_device_backend
            get_device_backend(model_runner.device).synchronize(torch.device(model_runner.device))
            profile_output_end = time.perf_counter()

        # Drop framework views before the endpoint's native stream fence.
        del hidden_states, logits_output, output
        del input_embeds, prefix_slot_ids
        del input_ids, slot_ids, extras, fb, flow
        if profile:
            profile_end = time.perf_counter()
            logger.info(
                "[external_forward.profile] rid=%s tp_rank=%d batch=%d "
                "extend_tokens=%d prepare_ms=%.3f model_ms=%.3f "
                "output_ms=%.3f cleanup_ms=%.3f total_ms=%.3f",
                spec.rid,
                cls._tp_rank,
                spec.batch_size,
                expected_extend,
                (profile_model_start - profile_start) * 1000.0,
                (profile_model_end - profile_model_start) * 1000.0,
                (profile_output_end - profile_model_end) * 1000.0,
                (profile_end - profile_output_end) * 1000.0,
                (profile_end - profile_start) * 1000.0,
            )
        if module_profile:
            totals = cuda_profile["totals_ms"]
            model_ms = cuda_profile["model_ms"]
            percent = lambda value: 100.0 * value / model_ms if model_ms else 0.0
            attention_ms = totals.get("attention", 0.0)
            kernel_ms = totals.get("attention_kernel", 0.0)
            mlp_ms = totals.get("mlp", 0.0)
            norm_ms = totals.get("layer_norm", 0.0)
            other_ms = totals.get("other", 0.0)
            logger.info(
                "[external_forward.cuda_profile] rid=%s tp_rank=%d batch=%d "
                "extend_tokens=%d mask=%s model_ms=%.3f "
                "attention_ms=%.3f attention_pct=%.2f "
                "attention_kernel_ms=%.3f attention_kernel_pct=%.2f "
                "mlp_ms=%.3f mlp_pct=%.2f norm_ms=%.3f norm_pct=%.2f "
                "other_ms=%.3f other_pct=%.2f",
                spec.rid,
                cls._tp_rank,
                spec.batch_size,
                expected_extend,
                mask_kind,
                model_ms,
                attention_ms,
                percent(attention_ms),
                kernel_ms,
                percent(kernel_ms),
                mlp_ms,
                percent(mlp_ms),
                norm_ms,
                percent(norm_ms),
                other_ms,
                percent(other_ms),
            )
