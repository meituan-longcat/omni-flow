# SPDX-License-Identifier: Apache-2.0
"""RequestCache for the diffusion role's LLM-backbone path.

Mirrors :mod:`omni_flow.compute_flow.llm.request_cache` (the LLM-role
specialisation) — both subclass :class:`SharedKVAndWeightManager` so they
share the cross-process KV / weight plumbing — but adds a Scheduler-side
``register_scheduler_endpoints`` classmethod that attaches diffusion-specific
shortcuts (``forward_for_diffusion`` / ``diffusion_backbone_ping``) to
the sglang Scheduler instance.

Selection happens via the same ``REQUEST_CACHE_MODULE_PATH`` env that
sglang's ``sglang/srt/mem_cache/request_cache.py`` already reads:

   Diffusion role:  REQUEST_CACHE_MODULE_PATH=omni_flow.compute_flow.diffusion.request_cache

sglang's Scheduler.__init__ then reaches the right subclass via the
module-level ``RequestCache`` symbol (sglang reads it through
``importlib.import_module(env)``); when the diffusion-role subclass is
loaded, ``Scheduler.__init__`` additionally calls
``RequestCache.register_scheduler_endpoints(self)`` so the hook lands on
that Scheduler instance.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import torch

from omni_flow.compute_flow.utils.shared_kv_and_weight import SharedKVAndWeightManager
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


class RequestCache(SharedKVAndWeightManager):
    """Diffusion-role RequestCache.

    Inherits everything LLM RequestCache does (KV/weight share, history
    persistence, paged-pool wiring) — diffusion publishes ``latents``
    through the same channel — and adds:

    * :meth:`register_scheduler_endpoints` — called by sglang's Scheduler
      ``__init__`` (see ``sglang/srt/managers/scheduler.py``); attaches
      ``forward_for_diffusion`` / ``diffusion_backbone_ping`` shortcuts
      so :class:`SrtModelRunnerBackbone` can reach them via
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
    _extend_custom_mask_builders: List[Tuple[str, Callable]] = []

    @classmethod
    def register_extend_custom_mask_builder(cls, name: str, fn: Callable) -> None:
        """Register a model-specific extend-mask builder idempotently."""
        for i, (existing, _) in enumerate(cls._extend_custom_mask_builders):
            if existing == name:
                cls._extend_custom_mask_builders[i] = (name, fn)
                return
        cls._extend_custom_mask_builders.append((name, fn))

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
        for _name, fn in self._extend_custom_mask_builders:
            mask, mask_indptr = fn(forward_batch, qo_indptr, bs, ctx)
            if mask is not None:
                return mask, mask_indptr
        return None, None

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
        # NB(vestigial): diffusion backbone 走 Scheduler-bypass（直连
        # model_runner.forward），不经过 model_runner 的 patch_req_info /
        # read_/write_to_request_cache 等 param buffer hook，故本属性目前**不被
        # 任何判定读取**。保留仅为与 LLM RequestCache 接口对齐 + 便于将来若接回
        # scheduler hook 时复用。KV 是否 MM 共享改由下方 enable_omni_kv_cache 判定。
        self.enable_request_cache = getattr(server_args, "enable_request_cache", 0)
        # 外部 MM-backed 全局 KV pool 开关（与 enable_request_cache 正交）。
        # sglang/srt/mem_cache/memory_pool.py:_alloc/_free_kv_cache 通过
        # ``RequestCache.get_instance().enable_omni_kv_cache`` 判断 KV buffer 是否
        # 走 MM 共享分配。DiffusionSglangBackend 经 backbone backend_params 把
        # ``enable_omni_kv_cache`` 透传进 embedded Engine 的 ServerArgs。
        self.enable_omni_kv_cache = bool(
            getattr(server_args, "enable_omni_kv_cache", False)
        )

    @classmethod
    def register_scheduler_endpoints(cls, scheduler) -> None:
        """Attach diffusion shortcut methods on a Scheduler instance.

        Called once per Scheduler subprocess from ``Scheduler.__init__``
        when the diffusion-role RequestCache subclass is the one resolved
        from ``REQUEST_CACHE_MODULE_PATH``.
        """
        cls._tp_worker = scheduler.tp_worker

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
        setattr(scheduler, "diffusion_backbone_ping", _ping)
        setattr(scheduler, "forward_for_diffusion", cls._forward_for_diffusion)
        logger.info(
            "[backbone] hooks registered tp_rank=%s",
            getattr(scheduler, "tp_rank", "?"),
        )

    @classmethod
    def register_diffusion_hooks(cls, scheduler) -> None:
        """Backward-compatible V1 name for out-of-tree SGLang integrations."""

        cls.register_scheduler_endpoints(scheduler)

    def init_buffer(self, *args, **kwargs):
        """No-op stub.

        sglang ``model_runner.initialize`` (see
        ``sglang/srt/model_executor/model_runner.py:528``) calls
        ``RequestCache.get_instance(...).init_buffer(...)`` whenever
        ``enable_request_cache`` is truthy. The LLM RequestCache uses it
        to allocate per-request input/output buffer maps for
        ``read_from_request_cache`` / ``write_to_request_cache``; the
        diffusion-backbone path doesn't go through those — parent ↔
        Scheduler tensor flow is IPC-based via :func:`_forward_for_diffusion`.
        Returning self keeps the call site happy.
        """
        return self

    @classmethod
    def _forward_for_diffusion(cls, spec=None, **_unused):
        """Invoked on every Scheduler via ``collective_rpc``. Builds a minimal
        ``ForwardBatch`` from the IpcMeta spec, runs ``model_runner.forward``,
        writes hidden_states into the output IPC view (rank-0 only).

        Implementation lives at module scope rather than on the class to
        keep the call signature ``collective_rpc`` expects (positional
        method on Scheduler) without ``self``-bind tricks.
        """
        # Local import: ForwardSpec / IpcMeta resolution helpers stay in
        # llm_backbone.py to keep the wire format spec colocated with the
        # parent-side ``SrtModelRunnerBackbone`` that emits it.
        from omni_flow.compute_flow.diffusion.llm_backbone import (
            ForwardSpec,
            _build_forward_batch,
            _is_rpc_output_writer,
            _rpc_consumer_index,
            _resolve_extras,
            _write_req_to_token,
        )

        if spec is None:
            raise ValueError("[backbone] forward_for_diffusion: 'spec' is required")
        spec = ForwardSpec.from_dict(spec) if isinstance(spec, dict) else spec
        spec.validate()
        if cls._tp_worker is None:
            raise RuntimeError(
                "[backbone] hook called before register_scheduler_endpoints"
            )

        model_runner = cls._tp_worker.model_runner
        device = str(model_runner.device)
        consumer_index = _rpc_consumer_index(model_runner)

        def to_local_tensor(meta_by_consumer):
            return (
                IpcMeta.from_dict(meta_by_consumer[consumer_index])
                .to_tensor()
                .to(device, non_blocking=True)
            )

        # IpcMeta.to_tensor() reconstructs the tensor view on the *parent*
        # process's CUDA device (typically cuda:0). With TP > 1 each rank's
        # model lives on its own cuda:N — passing a cuda:0 tensor straight
        # into model_runner.forward triggers
        # "Expected all tensors to be on the same device, but got index is
        # on cuda:0, different from other tensors on cuda:N" inside
        # ``index_select``. Migrate to the worker's device explicitly.
        input_ids = to_local_tensor(spec.input_ids_meta)
        slot_ids = to_local_tensor(spec.slot_ids_meta)
        extras = _resolve_extras(
            spec.model_extras, consumer_index, device=device,
        )

        # Optional pre-computed input_embeds (e2e TI2I): produced by
        # llm.get_embedding (text + image_embeds merged at <img> rows).
        # When present we set ``forward_batch.input_embeds`` so
        # model_runner.forward auto-picks the embeds path
        # (model_runner.py L2744-2745); model.forward then skips its
        # own embed_tokens(input_ids) and uses these directly.
        input_embeds = None
        if getattr(spec, "input_embeds_meta", None):
            input_embeds = to_local_tensor(spec.input_embeds_meta)

        fb = _build_forward_batch(spec, input_ids, slot_ids, model_runner, device)
        setattr(fb, "extra", extras)
        # Scheduler-bypass forwards never execute RequestCache.read_from_request_cache,
        # so explicitly expose model side channels before attention metadata is
        # initialized. The Hunyuan builder consumes this per-token packed block
        # interval ((block_start << 32) | block_end) to recover official
        # bidirectional attention inside the generated image.
        block_ids = extras.get("attention_block_ids")
        if extras.get("images") is not None and block_ids is None:
            raise RuntimeError(
                "diffusion forward requires attention_block_ids for the "
                "HunyuanImage3 causal|same-image custom attention mask"
            )
        if block_ids is not None:
            setattr(fb, "request_cache_input", {
                "attention_block_ids": block_ids,
                "custom_mask_required": True,
            })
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
                prefix_slot_ids = to_local_tensor(spec.prefix_slot_ids_meta)
            _write_req_to_token(spec, fb, prefix_slot_ids, model_runner)
        logger.info(
            "[backbone] _forward_for_diffusion: extras keys=%s "
            "images=%s timesteps=%s first_step=%s",
            sorted(extras.keys()),
            type(extras.get("images")).__name__ if "images" in extras else "absent",
            type(extras.get("timesteps")).__name__ if "timesteps" in extras else "absent",
            extras.get("first_step", "absent"),
        )

        output = model_runner.forward(fb)
        if not _is_rpc_output_writer(model_runner):
            del input_ids, slot_ids, extras, fb, output
            return

        logits_output = getattr(output, "logits_output", None)
        if logits_output is None:
            raise RuntimeError("[backbone] output writer produced no logits_output")
        hidden_states = getattr(logits_output, "hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("[backbone] hidden_states is None")

        out_view = IpcMeta.from_dict(spec.output_meta).to_tensor()
        n = hidden_states.shape[0]
        out_shape = tuple(out_view.shape)
        h_shape = tuple(hidden_states.shape)
        if out_view.shape[0] < n or out_view.shape[-1] != hidden_states.shape[-1]:
            del out_view
            raise RuntimeError(
                f"[backbone] output buffer mismatch: out={out_shape}, "
                f"hidden={h_shape}"
            )
        out_view[:n].copy_(hidden_states.to(out_view.dtype))
        del out_view

        del input_ids, slot_ids, extras, fb, output
