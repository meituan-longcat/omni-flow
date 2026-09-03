# SPDX-License-Identifier: Apache-2.0
"""Paged-KV and shared-weight adapter for scheduler-neutral SRT forward.

Mirrors :mod:`omni_flow.compute_flow.llm.request_cache` (the LLM-role
specialisation) — both subclass :class:`SharedKVAndWeightManager` so they
share the cross-process KV / weight plumbing — but adds a Scheduler-side
``register_scheduler_endpoints`` classmethod that attaches external-forward
shortcuts (``external_forward`` / ``external_forward_ping``) to
the sglang Scheduler instance.

Selection happens via the same ``REQUEST_CACHE_MODULE_PATH`` env that
sglang's ``sglang/srt/mem_cache/request_cache.py`` already reads:

   External forward: REQUEST_CACHE_MODULE_PATH=omni_flow.compute_flow.utils.sglang_external_forward_cache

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
from functools import wraps
from typing import Any, Callable

import torch

from omni_flow.compute_flow.utils.shared_kv_and_weight import SharedKVAndWeightManager
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _external_forward_profile_enabled() -> bool:
    """Return whether per-phase external-forward timings are requested.

    Keep profiling opt-in because the CUDA synchronizations needed for useful
    GPU timings perturb the latency they measure.  The switch is shared by all
    diffusion-v2 models using this transport, rather than being BAGEL-specific.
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


def _collect_cuda_ipc_after_call(fn):
    """Reclaim worker-side CUDA IPC mappings on every endpoint exit path."""

    @wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            # The wrapped frame has unwound before this finally runs, so local
            # reconstructed views no longer retain their IPC storage. Cleanup
            # failures are diagnostic and must not replace a model exception.
            try:
                torch.cuda.ipc_collect()
            except Exception as exc:  # pragma: no cover - runtime teardown only
                logger.warning("[external_forward] CUDA IPC cleanup failed: %s", exc)

    return wrapped


class RequestCache(SharedKVAndWeightManager):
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
    @classmethod
    def register_extend_custom_mask_builder(cls, name: str, fn: Callable) -> None:
        """Register a model-specific extend-mask builder idempotently."""
        del cls
        from omni_flow.compute_flow.utils.sglang_custom_mask import (
            register_sglang_custom_mask,
        )

        register_sglang_custom_mask(name, fn)

    def build_extend_custom_mask(
        self, forward_batch, qo_indptr, bs, *, device,
        mask_indptr_buf, enable_deterministic,
    ):
        """Dispatch the same custom-mask contract used by the LLM role."""
        from omni_flow.compute_flow.llm.request_cache import ExtendCustomMaskCtx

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
            server_args=None, gpu_id: int=None, run_device=None, create: bool=None):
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
            server_args, gpu_id: int, run_device, create: bool):
        # 基类构造里建立 self.params_manager = MemoryManagerClient()
        super().__init__()
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.run_device = run_device
        # request_cache 输入/输出 param buffer 开关（history/param 通路）。
        # External forward directly invokes model_runner.forward and does not
        # pass through model_runner's patch_req_info /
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
        cls._tp_rank = int(getattr(scheduler, "tp_rank", 0) or 0)

        def _ping(**kwargs):
            logger.info(
                "[backbone] ping ok tp_rank=%s gpu_id=%s",
                getattr(scheduler, "tp_rank", "?"),
                getattr(scheduler, "gpu_id", "?"),
            )

        # Bind the forward hook to the *class* (not an instance), so when
        # sglang ``setattr``s it on the Scheduler the Scheduler's own
        # ``self`` is unused — the hook reaches tp_worker through
        # ``RequestCache._tp_worker``.
        setattr(scheduler, "external_forward_ping", _ping)
        setattr(scheduler, "external_forward", cls._external_forward)
        logger.info(
            "[backbone] hooks registered tp_rank=%s",
            getattr(scheduler, "tp_rank", "?"),
        )

    def init_buffer(self, *args, **kwargs):
        """No-op stub.

        sglang ``model_runner.initialize`` (see
        ``sglang/srt/model_executor/model_runner.py:528``) calls
        ``RequestCache.get_instance(...).init_buffer(...)`` whenever
        ``enable_request_cache`` is truthy. The LLM RequestCache uses it
        to allocate per-request input/output buffer maps for
        ``read_from_request_cache`` / ``write_to_request_cache``; the
        diffusion-backbone path doesn't go through those — parent ↔
        Scheduler tensor flow is IPC-based via :func:`_external_forward`.
        Returning self keeps the call site happy.
        """
        return self

    @classmethod
    @_collect_cuda_ipc_after_call
    def _external_forward(cls, spec=None, **_unused):
        """Invoked on every Scheduler via ``collective_rpc``. Builds a minimal
        ``ForwardBatch`` from the IpcMeta spec, runs ``model_runner.forward``,
        writes hidden_states into the output IPC view (rank-0 only).

        Implementation lives at module scope rather than on the class to
        keep the call signature ``collective_rpc`` expects (positional
        method on Scheduler) without ``self``-bind tricks.
        """
        # Local import: ForwardSpec / IpcMeta resolution helpers stay in
        # llm_backbone.py to keep the wire format spec colocated with the
        # parent-side ``SglangExternalForwardRuntime`` that emits it.
        from omni_flow.compute_flow.utils.sglang_external_forward import (
            ForwardSpec,
            FLOW_EULER_DELTAS_KEY,
            FLOW_EULER_MODEL_INPUT_KEY,
            FLOW_EULER_MODEL_TIMESTEP_KEY,
            FLOW_EULER_SIGMAS_KEY,
            FLOW_EULER_STATE_KEY,
            _build_forward_batch,
            _resolve_extras,
            _select_consumer_meta,
            _write_req_to_token,
        )
        from omni_flow.compute_flow.utils.flow_match import (
            batched_flow_euler_step,
        )
        from omni_flow.compute_flow.utils.sglang_custom_mask import (
            FULL_EXTEND_ATTENTION_KEY,
        )

        profile = _external_forward_profile_enabled()
        profile_start = time.perf_counter() if profile else 0.0
        if spec is None:
            raise ValueError("[backbone] external_forward: 'spec' is required")
        spec = ForwardSpec.from_dict(spec) if isinstance(spec, dict) else spec
        spec.validate()
        if cls._tp_worker is None:
            raise RuntimeError("[backbone] hook called before register_scheduler_endpoints")

        model_runner = cls._tp_worker.model_runner
        device = str(model_runner.device)
        module_profile = _cuda_module_profile_enabled()
        if module_profile and cls._cuda_module_profiler is None:
            from omni_flow.compute_flow.utils.cuda_module_profiler import (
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

        # IpcMeta.to_tensor() reconstructs the tensor view on the *parent*
        # process's CUDA device (typically cuda:0). With TP > 1 each rank's
        # model lives on its own cuda:N — passing a cuda:0 tensor straight
        # into model_runner.forward triggers
        # "Expected all tensors to be on the same device, but got index is
        # on cuda:0, different from other tensors on cuda:N" inside
        # ``index_select``. Migrate to the worker's device explicitly.
        input_ids = (
            IpcMeta.from_dict(
                _select_consumer_meta(spec.input_ids_meta, cls._tp_rank)
            )
            .to_tensor()
            .to(device, non_blocking=True)
        )
        slot_ids = (
            IpcMeta.from_dict(
                _select_consumer_meta(spec.slot_ids_meta, cls._tp_rank)
            )
            .to_tensor()
            .to(device, non_blocking=True)
        )
        extras = _resolve_extras(
            spec.model_extras,
            device=device,
            consumer_index=cls._tp_rank,
        )
        flow_sigmas = extras.pop(FLOW_EULER_SIGMAS_KEY, None)
        flow_deltas = extras.pop(FLOW_EULER_DELTAS_KEY, None)
        flow_state = extras.pop(FLOW_EULER_STATE_KEY, None)
        flow_model_input = extras.pop(FLOW_EULER_MODEL_INPUT_KEY, None)
        flow_model_timestep = extras.pop(FLOW_EULER_MODEL_TIMESTEP_KEY, None)
        flow_values = (
            flow_sigmas,
            flow_deltas,
            flow_state,
            flow_model_input,
            flow_model_timestep,
        )
        if any(value is not None for value in flow_values) and not all(
            value is not None for value in flow_values
        ):
            raise RuntimeError(
                "[backbone] fused flow-Euler requires schedule, state, and "
                "model input key"
            )
        if flow_sigmas is not None:
            if (
                not isinstance(flow_sigmas, list)
                or not isinstance(flow_deltas, list)
                or not flow_sigmas
                or len(flow_sigmas) != len(flow_deltas)
                or not torch.is_tensor(flow_state)
                or flow_state.ndim < 1
                or not isinstance(flow_model_input, str)
                or not flow_model_input
                or not isinstance(flow_model_timestep, str)
                or not flow_model_timestep
            ):
                raise RuntimeError("[backbone] invalid fused flow-Euler schedule")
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
        input_embeds = None
        if getattr(spec, "input_embeds_meta", None):
            input_embeds = (
                IpcMeta.from_dict(
                    _select_consumer_meta(
                        spec.input_embeds_meta, cls._tp_rank,
                    )
                )
                .to_tensor()
                .to(device, non_blocking=True)
            )
            if input_embeds.ndim < 1 or int(input_embeds.shape[0]) != expected_extend:
                raise RuntimeError(
                    "[backbone] input_embeds rows do not match extend lengths"
                )

        fb = _build_forward_batch(spec, input_ids, slot_ids, model_runner, device)
        setattr(fb, "extra", extras)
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
            if getattr(spec, "prefix_slot_ids_meta", None):
                prefix_slot_ids = (
                    IpcMeta.from_dict(
                        _select_consumer_meta(
                            spec.prefix_slot_ids_meta, cls._tp_rank,
                        )
                    )
                    .to_tensor()
                    .to(device, non_blocking=True)
                )
            _write_req_to_token(spec, fb, prefix_slot_ids, model_runner)
        if profile:
            torch.cuda.synchronize(model_runner.device)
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
        with torch.inference_mode(), module_measurement as cuda_model_start:
            if flow_sigmas is None:
                output = model_runner.forward(fb)
                logits_output = getattr(output, "logits_output", None)
                if logits_output is None:
                    raise RuntimeError(
                        "[backbone] no logits_output (PP not supported)"
                    )
                hidden_states = getattr(logits_output, "hidden_states", None)
                if hidden_states is None:
                    raise RuntimeError("[backbone] hidden_states is None")
            else:
                state = flow_state
                batch_size = int(state.shape[0])
                for sigma_row, delta_row in zip(
                    flow_sigmas, flow_deltas, strict=True
                ):
                    if (
                        not isinstance(sigma_row, list)
                        or not isinstance(delta_row, list)
                        or len(sigma_row) != batch_size
                        or len(delta_row) != batch_size
                    ):
                        raise RuntimeError(
                            "[backbone] fused flow-Euler row/batch mismatch"
                        )
                    extras[flow_model_timestep] = torch.as_tensor(
                        sigma_row, dtype=torch.float32, device=device
                    )
                    extras[flow_model_input] = state
                    output = model_runner.forward(fb)
                    logits_output = getattr(output, "logits_output", None)
                    if logits_output is None:
                        raise RuntimeError(
                            "[backbone] no logits_output (PP not supported)"
                        )
                    hidden_states = getattr(logits_output, "hidden_states", None)
                    if hidden_states is None:
                        raise RuntimeError("[backbone] hidden_states is None")
                    velocity = hidden_states.reshape_as(state)
                    state = batched_flow_euler_step(
                        state, velocity, delta_row
                    )
                hidden_states = state.reshape(tuple(spec.output_meta["shape"]))
            if module_profile:
                cuda_profile = cls._cuda_module_profiler.finish(cuda_model_start)

            if profile:
                torch.cuda.synchronize(model_runner.device)
                profile_model_end = time.perf_counter()

            if int(getattr(model_runner, "tp_rank", 0)) == spec.output_rank:
                out_view = IpcMeta.from_dict(spec.output_meta).to_tensor()
                _copy_hidden_states_to_output(out_view, hidden_states)
                # CUDA IPC shares storage but does not establish a stream
                # dependency between processes. The producer consumes this
                # buffer as soon as collective_rpc returns, so wait for rank
                # 0's copy to finish before releasing the view. Besides
                # preventing partially written predictions, this lets the
                # consumer IPC mapping close instead of accumulating across
                # denoising steps.
                torch.cuda.synchronize(model_runner.device)
                del out_view

        if profile:
            torch.cuda.synchronize(model_runner.device)
            profile_output_end = time.perf_counter()

        # ``IpcMeta.to_tensor`` uses torch's CUDA-IPC rebuild cache.  Diffusion
        # creates fresh input/output/extras storages on every denoising step;
        # merely dropping the Python views leaves released IPC mappings in
        # that cache until an explicit collection.  At 50 steps/C4 those
        # mappings grew the scheduler by several GiB and eventually made a
        # 20-MiB model allocation fail.  Remove every local reference first,
        # then collect only IPC storages whose producer/consumer refcounts have
        # reached zero.  This does not release model weights or the KV pool.
        del hidden_states, logits_output, output
        del input_embeds, prefix_slot_ids
        del input_ids, slot_ids, extras, fb
        del (
            flow_sigmas,
            flow_deltas,
            flow_state,
            flow_model_input,
            flow_model_timestep,
        )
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
