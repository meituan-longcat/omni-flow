# SPDX-License-Identifier: Apache-2.0
"""Diffusion (denoise) role: read inputs from RequestCache, run the
DiT denoising stack via the embedded LLM-backbone Engine, publish latents
into RequestCache.

This role is fully self-contained — it owns its own ServerArgs construction,
distributed init, module loading, RequestCache lifecycle, embedded sglang.srt
Engine (LLM-backbone), KV-slot allocation, stage instantiation, ``generate`` /
``cancel_generate`` hooks, and multi-round bookkeeping. It shares only pure
static helpers with the other two diffusion roles via ``_common``.

Inspired by ``omni_flow/compute_flow/llm/sglang_backend.py``'s LLM
``generate`` / ``cancel_generate`` pair, but simpler:

- Diffusion is one-shot: no decode-token streaming, no ``pending_flush``,
  no ``early-flush`` finalization. ``generate`` runs the three pipeline
  stages once, publishes outputs, returns.
- ``cancel_generate`` flips the ``interrupt`` flag on every constructed
  stage. sglang's ``DenoisingStage.forward`` polls this flag between
  timesteps (matching the pattern in ``denoising_dmd.py`` /
  ``glm_image.py``) and breaks out cleanly, so the in-flight forward
  exits mid-denoise rather than running to completion.

Multi-round protocol (Plan A — strict, no recompute):

  * Request may carry ``step``:
      - ``-1`` (or absent) = auto-append off current MM-side history
        length (``base_offset = len(history_input_hash_ids)``).
      - ``step >= 0`` = explicit assertion that history equals ``step``
        tokens. ``generate`` raises if this disagrees with what MM
        actually has.
  * After each ``generate`` we persist into MM ``history_info`` only
    the ``history_input_hash_ids`` chain. ``len(hash_ids)`` is the
    next round's ``base_offset``. We deliberately do NOT persist
    latents/embs — diffusion has no recompute path (rationale below).
  * ``generate`` validates that the KV-cache match length equals
    ``base_offset``. If ``history_info`` says N tokens but only M < N
    are KV-cache-resident (typical: diffusion role process restarted
    while MM survived), raise immediately and let the client decide
    whether to fully restart or start a fresh session.

Why no recompute:
  Persisting latents/embs alone isn't enough — a real recompute
  forward needs T5 prompt embeds, CLIP pooled, final timestep,
  guidance, freqs_cis, and paged-attn metadata. T5/CLIP are 4 MB+
  per round and aren't sequence-aligned (incompatible with
  history_info's per-token layout); persisting them would require a
  parallel per-round side table. The "diffusion role restarted but
  MM didn't" scenario this would help is sufficiently rare that
  fail-fast is preferred over silent quality drift.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch


# CRITICAL — must run before any ``from sglang...`` import below.
# ``sglang.srt.mem_cache.request_cache`` reads ``REQUEST_CACHE_MODULE_PATH`` at
# *module import time* (its ``_import_request_cache()`` runs at file top-level).
# If the env var isn't set yet, ``RequestCache`` resolves to ``None`` and
# ``MHATokenToKVPool._alloc_kv_cache`` falls back to ``torch.zeros`` — the
# kv_cache pool gets allocated *outside* MemoryManager, so
# ``alloc_global_params_by_page_ids`` later returns ``"kv_cache not in
# self.local_paged_mem_pool_dict"`` and the request fails with the cryptic
# ``cannot unpack non-iterable NoneType object``. Setting it inside
# ``__init__`` is too late: this file's own top-level imports already
# pulled the sglang shim in.
os.environ.setdefault(
    "REQUEST_CACHE_MODULE_PATH",
    "omni_flow.compute_flow.diffusion.request_cache",
)

# When  the diffusion role embeds an
# sglang.srt Engine that needs to find the omni_flow LLM model classes
# (e.g. ``HunyuanImage3ForCausalLM``) by arch name. sglang's
# ``ModelRegistry`` consults ``SGLANG_EXTERNAL_MODEL_PACKAGE`` at import
# time of ``sglang.srt.models.registry``; we mirror what
# ``omni_flow.compute_flow.llm.sglang_backend`` does so subprocesses
# spawned by ``Engine.collective_rpc`` inherit the env.
# os.environ.setdefault(
#     "SGLANG_EXTERNAL_MODEL_PACKAGE",
#     "omni_flow.compute_flow.llm.models",
# )


from sglang.multimodal_gen.configs.sample.sampling_params import (
    SamplingParams,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    Req,
)

from omni_flow.compute_flow.diffusion import _common
from omni_flow.compute_flow.preprocess import PreprocessMixin
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_IDS_KEY,
    gen_page_id,
    gen_page_ids,
)
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

logger = logging.getLogger(__name__)


@dataclass
class _DiffusionSessionJobData:
    """Per-session lock state mirroring LLM ``SglangSessionJobData``.

    ``cancelled_rid`` records the rid that ``cancel_generate`` last
    targeted. ``generate``'s post-stages branch checks this against its
    own rid and bails (skip publish + persist) when matched, so the
    cancellation point is the natural transaction boundary between
    "stages ran" and "external state visible to next round".
    """

    cancelled_rid: str = ""


@dataclass
class PrefixAlloc:
    """Result of resolving + allocating KV-cache slots for one generate.

    Produced by :meth:`DiffusionSglangBackend._resolve_prefix_alloc_validate`
    and consumed by :meth:`DiffusionSglangBackend._publish_and_persist_kv`.
    Single shared implementation for the LLM-backbone generate path.

    ``slots``                 — full KV slot list (matched prefix + new).
    ``page_ids``              — ``all_full_paged_hash_ids`` from alloc.
    ``new_pairs``             — freshly-allocated ``(page_id, slot_id)`` that
                                must be published after compute completes.
    ``history_hash_ids``      — the per-token hash chain for this session.
    ``base_offset``           — resolved prefix length (matched tokens).
    ``extend_len``            — number of new tokens this round computes.
    """

    slots: List[int]
    page_ids: List[int]
    new_pairs: List[Tuple[int, int]]
    history_hash_ids: List[int]
    base_offset: int
    extend_len: int


@dataclass
class SlotPlan:
    """Per-forward KV-slot layout handed to the denoise stage.

    The denoise stage is model-specific (it lives in the example role and
    only knows its own token layout — text/meta/patch counts). All KV-slot
    *management and construction* lives here on the backend base class; the
    stage merely reports its per-row token count and consumes the plan. This
    keeps slot/prefix bookkeeping in ONE place (shared by every backbone
    model) and leaves the stage as a thin, model-specific shell.

    Fields map 1:1 onto the ``backbone.forward`` kwargs:

    ``seq_lens``            — per-row total length (prefix + extend).
    ``extend_prefix_lens``  — per-row resident-prefix length (0 = recompute).
    ``extend_seq_lens``     — per-row count of newly-computed tokens.
    ``slot_ids``            — flat token-level KV slot ids for the extend span
                              (== ``out_cache_loc``); the denoise loop
                              overwrites these in place each step.
    ``req_pool_indices``    — per-row req_to_token row index.
    ``prefix_slot_ids``     — flat token-level slot ids of the resident prefix
                              (``None`` when no prefix; worker then leaves
                              ``req_to_token`` untouched).
    ``prefix_alloc``        — the underlying :class:`PrefixAlloc` when this plan
                              performed an inter-round MM allocation, else
                              ``None``. The parent uses it post-loop to publish
                              new KV pages + extend the history hash chain.
    """

    seq_lens: List[int]
    extend_prefix_lens: List[int]
    extend_seq_lens: List[int]
    slot_ids: "torch.Tensor"
    req_pool_indices: List[int]
    prefix_slot_ids: Optional["torch.Tensor"]
    prefix_alloc: Optional[PrefixAlloc]



class DiffusionSglangBackend(PreprocessMixin, RoleImpl):
    """RoleImpl that runs the DiT denoising stack via the embedded
    LLM-backbone Engine, and publishes latents to RequestCache.

    Layout (all hardcoded — no role_io yaml indirection):

    - required modules: ``transformer``, ``scheduler``
    - stages (in order): ``TimestepPreparationStage`` →
      ``LatentPreparationStage`` → ``DenoisingStage``
    - inputs from RequestCache:
        * ``prompt_embeds_clip`` → ``Req.prompt_embeds[0]``
        * ``prompt_embeds_t5``   → ``Req.prompt_embeds[1]``
        * ``pooled_embeds_clip`` → ``Req.pooled_embeds[0]``
    - outputs to RequestCache:
        * ``latents`` ← ``Req.latents``
    """


    # Hardcoded I/O contract (replaces the old role_io yaml).
    _REQUIRED_MODULES = ("transformer", "scheduler")

    # PreprocessMixin contract: diffusion has no per-token LLM-style sampling
    # (no max_new_tokens); messages are just a thin envelope around a single
    # text prompt; merge_input is unused (no separate embedding role).
    _require_max_new_tokens = False
    # Diffusion does NOT support recompute (Plan A). The mixin would
    # otherwise yield a separate ``{prefix_len, recompute_len}`` frame
    # when KV slots are evicted but history_info survives — but our
    # ``generate`` raises on that mismatch instead, so suppress the
    # frame yield entirely.
    _emit_recompute_frame = False

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        # Quiet the noisy framework loggers.
        for noisy in (
            "omni_flow.data_flow.memory_manager_client",
            "omni_flow.data_flow.global_params_memory_pool.meta_manager",
            "omni_flow.utils.zmq_server",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        backend_params = dict(config.get("backend_params", {}))
        dp_size = backend_params.get("dp_size", 1)

        # LLM-backbone is a generic capability of this role: instead of
        # an external diffusers DiT module, drive transformer forwards
        # through an embedded sglang.srt ModelRunner
        # (:class:`SrtModelRunnerBackbone`). Activation is config-driven:
        #
        #   * explicit ``use_llm_backbone: true/false`` wins if present;
        #   * else auto-on when an ``llm_backbone_params`` block exists
        #     (its mere presence signals intent — that block carries the
        #     inner Engine's TP/EP/override knobs);
        #
        # ``backbone_backend_params`` is accepted as a legacy alias for
        # ``llm_backbone_params``.
        self._llm_backbone_params: Dict[str, Any] = dict(
            config.get("llm_backbone_params")
            or config.get("backbone_backend_params")
            or {}
        )
        # KV page size for the role's own slot bookkeeping. Sourced from the
        # backbone params (the embedded Engine's KV pool uses the same page
        # size, so MM-allocated slot ids line up with Engine pool indices).
        self._page_size = int(self._llm_backbone_params.get("page_size", 64) or 64)
        explicit_backbone = config.get("use_llm_backbone")
        if explicit_backbone is not None:
            self._use_llm_backbone = bool(explicit_backbone)
        elif self._llm_backbone_params:
            self._use_llm_backbone = True
        else:
            self._use_llm_backbone = False

        # Prefix-KV reuse is always active on the LLM-backbone path — there is
        # no feature flag. The unified slot-plan path (``_build_slot_plan``)
        # degenerates to recompute-from-scratch (``extend_prefix_lens=[0]``,
        # arange slots) whenever no resident prefix exists (``prefix_len==0`` /
        # cfg_factor!=1), so it is a no-op until an upstream step feeds a
        # non-zero ``prefix_len``. Actual reuse (``prefix_len>0``) is gated on
        # causal attention inside ``_build_slot_plan`` (the bidirectional latch
        # makes cross-step/round text-prefix KV stale — see
        # ``project_sglang_bidirectional_attn``).

        # Prefix/history bookkeeping (RequestCache singleton + history_info
        # storage + the shared ``_resolve_prefix_alloc_validate`` /
        # ``_publish_and_persist_kv`` helpers) drives the backbone's
        # multi-round / intra-generate prefix reuse. The embedded Engine's
        # KV pool is MM-backed (``enable_request_cache == 2``), so
        # MM-allocated slot ids are valid Engine KV-pool indices.
        self._enable_kv_prefix_bookkeeping = True
        # role_io is no longer consumed; drop if present in old configs.
        backend_params.pop("role_io", None)

        diff_kwargs, srt_kwargs, omni_flow_kwargs = _common.split_backend_params(backend_params)
        self.server_args = _common.build_diff_server_args(diff_kwargs)
        for k, v in omni_flow_kwargs.items():
            setattr(self.server_args, k, v)
        self._srt_kwargs = srt_kwargs

        # YAML-level model_class override for the LLM-backbone Engine.
        # Subclasses may declare ``_LLM_BACKBONE_MODEL_CLASS`` as a class
        # constant; an explicit ``model_class`` field in the role config
        # wins over that. The dotted last segment is injected as
        # ``omni_architectures`` so sglang's ModelRegistry resolves to the
        # OmniFlow class instead of the HF ``architectures`` field.
        cfg_model_class = config.get("model_class")
        if cfg_model_class:
            self._LLM_BACKBONE_MODEL_CLASS = cfg_model_class

        # ``REQUEST_CACHE_MODULE_PATH`` is set at the top of this module
        # (must precede the ``from sglang...`` imports). Setting it here
        # instead would be too late — sglang's request_cache shim has
        # already cached ``RequestCache = None``.

        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, only_master_serve=False, **kwargs,
        )

        self._engine_lock = threading.Lock()
        self._pipeline = None
        self._stages: List[Tuple[str, Any]] = []
        # Optional sglang.srt-backed transformer; built lazily by
        # ``_maybe_build_llm_backbone`` when ``self._use_llm_backbone`` is
        # set. ``_build_stages`` forwards it into the denoising stage.
        # ``None`` keeps the legacy diffusers-transformer path unchanged.
        self.llm_backbone = None

        # PreprocessMixin contract: keys it reads/writes inside history_info.
        # Diffusion only persists the hash chain — Plan A drops embs/
        # latents persistence (no recompute support). The other history
        # key fields are declared for PreprocessMixin attribute parity
        # but never written to.
        self.history_input_ids_key = HISTORY_INPUT_IDS_KEY
        self.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
        self.history_input_embs_key = HISTORY_INPUT_EMBS_KEY  # unused
        self.input_keys = [
            self.history_input_hash_ids_key,
        ]

        try:
            self._ensure_pipeline()  # backbone Engine (if any) loaded here
            # Prefix/history bookkeeping runs AFTER ``_ensure_pipeline`` →
            # ``_maybe_build_llm_backbone`` → ``backbone.load_model()`` has
            # registered the embedded Engine's MM-backed ``kv_cache`` pool,
            # so ``get_page_count('kv_cache')`` resolves (and
            # ``_init_history_storage`` falls back gracefully if it doesn't).
            # It only allocates a small CPU ``history_info`` pool for the
            # page_id hash chain — Plan A keeps no recompute tensors.
            if self._enable_kv_prefix_bookkeeping:
                self._init_history_storage()
        except Exception as e:
            logger.error(
                "[%s] eager init failed: %s", type(self).__name__, e,
                exc_info=True,
            )
            raise
        self.start()

    # ── pipeline / stage construction ──────────────────────────────────

    def _ensure_pipeline(self):
        """Build the role's stage list once, lazily, at actor startup.

        Two flavours, switched on ``self._use_llm_backbone``:

        * **FLUX-style (default)** — calls
          :func:`_common.load_required_modules` to scrape a diffusers
          model_index.json layout for ``transformer`` + ``scheduler``,
          builds a :class:`PipelineShim` over those modules, then
          instantiates the three FLUX-style stages.

        * **LLM-backbone** — the model is HuggingFace
          transformers-style (e.g. HunyuanImage-3) with the DiT
          embedded inside the LLM weights and no diffusers layout on
          disk. Skip ``load_required_modules`` entirely (it would try
          to interpret the repo as diffusers and fail), construct the
          scheduler ourselves, hand a stub modules dict to
          :class:`PipelineShim`, and let :meth:`_build_stages` pick
          the model-specific stage trio (via
          :meth:`_build_backbone_stages`).
        """
        if self._pipeline is not None:
            return self._pipeline
        with self._engine_lock:
            if self._pipeline is not None:
                return self._pipeline

            _common.maybe_init_distributed(self.server_args, type(self).__name__)
            _common.set_global_server_args(self.server_args)

            if self._use_llm_backbone:
                # Skip the diffusers-layout module scrape — the ckpt is a
                # single HF transformers repo with no model_index.json.
                # Build a minimal scheduler ourselves; transformer is
                # served by the LLM-backbone Engine and doesn't need to
                # be materialised here.
                from sglang.multimodal_gen.runtime.models.schedulers.flow_match_pair import (  # noqa: E501
                    FlowMatchScheduler,
                )
                scheduler = FlowMatchScheduler(
                    num_inference_steps=int(getattr(
                        self.server_args, "num_inference_steps", None,
                    ) or 50),
                )
                modules: Dict[str, Any] = {"scheduler": scheduler}
                logger.info(
                    "[%s] LLM-backbone mode: bypassing load_required_modules; "
                    "instantiated FlowMatchScheduler (transformer is served "
                    "by SrtModelRunnerBackbone)",
                    type(self).__name__,
                )
            else:
                modules = _common.load_required_modules(
                    self.server_args,
                    list(self._REQUIRED_MODULES),
                    type(self).__name__,
                )

            self._pipeline = _common.PipelineShim(modules, self.server_args)
            _common.finalize_pipeline_config(self.server_args)
            # Optional LLM-backbone construction (opt-in). Must run before
            # _build_stages so subclasses can pick it up as self.llm_backbone.
            self._maybe_build_llm_backbone()
            self._stages = self._build_stages(modules)
            logger.info(
                "[%s] role pipeline ready (modules=%s, stages=%s)",
                type(self).__name__, sorted(modules.keys()),
                [n for (n, _) in self._stages],
            )
        return self._pipeline

    def _build_stages(self, modules: Dict[str, Any]) -> List[Tuple[str, Any]]:
        """Construct the three denoise stages.

        The DiT is embedded inside an sglang.srt-driven LLM (the
        LLM-backbone path), so the stage trio is model-specific and
        ``modules`` carries no transformer. The concrete stages come from
        :meth:`_build_backbone_stages`, which subclasses override per model
        (e.g. the HunyuanImage-3 trio).
        """
        scheduler = modules["scheduler"]
        return self._build_backbone_stages(scheduler)

    def _build_backbone_stages(self, scheduler) -> List[Tuple[str, Any]]:
        """Build the denoising stage trio for the LLM-backbone path.

        Model-specific — the embedded-DiT forward differs per model — so
        the base class has no generic implementation. Subclasses (e.g.
        ``HunyuanImage3DiffusionBackend``) override this to return their
        TimestepPrep → LatentPrep → Denoising trio.
        """
        raise NotImplementedError(
            f"{type(self).__name__} enabled the LLM-backbone path but does "
            f"not implement _build_backbone_stages(); subclass "
            f"DiffusionSglangBackend and provide the model-specific stages."
        )

    def _init_history_storage(self) -> None:
        """Allocate ``history_info`` storage pool for the per-session
        page_id hash chain.

        We deliberately register **only** ``history_input_hash_ids`` —
        diffusion does NOT support recompute (no T5/CLIP/timestep
        persistence), so we don't need any latents/embs sub-tensor.
        ``len(hash_ids)`` is the source of truth for ``prev_total`` /
        ``base_offset``; the page_id chain it produces drives the
        mixin's prefix-match.

        Diffusion enforces consistency in ``generate``: if the
        recompute_len computed by ``_match_by_step`` is non-zero (=
        history_info length disagrees with KV slot map), we raise and
        exit — see the validation block in ``generate``.

        ``page_count`` mirrors LLM convention (2× kv_cache page_count).
        """
        try:
            kv_page_count = self.memory_manager.get_page_count("kv_cache")
        except Exception as e:
            logger.warning(
                "[DiffusionSglangBackend] get_page_count(kv_cache) failed "
                "(%s); falling back to a conservative history page count", e,
            )
            kv_page_count = 1024
        history_page_count = max(64, kv_page_count * 2)
        page_size = self._page_size

        sub_specs: List[Tuple[str, torch.dtype, Tuple[int, ...]]] = [
            (HISTORY_INPUT_HASH_IDS_KEY, torch.int32, (1,)),
        ]
        for sub_name, dtype, post_shape in sub_specs:
            try:
                self.memory_manager.alloc_global_params(
                    name="history_info",
                    sub_names_list=[[sub_name]],
                    page_count=history_page_count,
                    page_size=page_size,
                    mid_shape=(1,),
                    slice_names_list=[],
                    post_shape=post_shape,
                    dtype=dtype,
                    device="cpu",
                    reuse=True,
                )
                logger.info(
                    "[DiffusionSglangBackend] history_info[%s] allocated "
                    "(page_count=%d, page_size=%d, post_shape=%s, dtype=%s)",
                    sub_name, history_page_count, page_size,
                    post_shape, dtype,
                )
            except Exception as e:
                logger.warning(
                    "[DiffusionSglangBackend] failed to alloc "
                    "history_info[%s] (%s); _persist_history for this key "
                    "will silently fail", sub_name, e,
                )
    
    # ── KV slot allocation (folded in from the old kv_alloc.py) ─────────

    @staticmethod
    def _alloc_kv_slots(
        memory_manager, *,
        session_id: str, rid: str, page_size: int,
        history_hash_ids: List[int],
        prefix_len: int, extend_len: int, max_new_tokens: int = 0,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
        """Allocate kv_cache slots for one request.

        Mirrors the LLM-side two-phase ``alloc_global_params_by_page_ids``
        dance so LLM and diffusion share matching cache behaviour.

        Returns ``(slots, all_full_paged_hash_ids, new_pairs)``.

        ``new_pairs`` are ``(page_id, slot_id)`` that were freshly
        allocated this call and must be ``publish_global_params``-ed
        after compute completes — otherwise the next round can't
        prefix-match these page_ids.
        """
        prefill_len = prefix_len + extend_len
        if len(history_hash_ids) < prefill_len:
            raise ValueError(
                f"history_hash_ids={len(history_hash_ids)} < prefill_len={prefill_len}"
            )

        prefix_full_page_count = prefix_len // page_size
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

        total_slots_len = math.ceil((prefill_len + max_new_tokens) / page_size)
        all_full_paged_hash_ids = prefix_paged_hash_ids + extend_paged_hash_ids
        has_prefill_remainder = (prefill_len % page_size) != 0

        new_pairs: List[Tuple[int, int]] = []

        # Phase 1: match-only.
        if all_full_paged_hash_ids:
            match_slots, unmatch_slots = memory_manager.alloc_global_params_by_page_ids(
                "kv_cache", all_full_paged_hash_ids, alloc_num=0,
                last_page_need_copy=has_prefill_remainder,
                req_id=rid, session_id=session_id,
            )
        else:
            match_slots, unmatch_slots = [], []

        if len(match_slots) < prefix_full_page_count:
            logger.warning(
                "[DiffusionSglangBackend] only %d/%d prefix full pages matched "
                "session=%s rid=%s",
                len(match_slots), prefix_full_page_count, session_id, rid,
            )

        # Phase-1 unmatched slots correspond to the trailing page_ids the
        # matcher couldn't satisfy — pair them up so they can be published.
        phase1_new_page_ids = all_full_paged_hash_ids[
            len(match_slots) : len(match_slots) + len(unmatch_slots)
        ]
        new_pairs.extend(zip(phase1_new_page_ids, unmatch_slots))

        # Phase 2: prefix tail copy slot + extra alloc for max_new_tokens.
        if len(match_slots) == prefix_full_page_count:
            prefix_remainder_hash_ids = history_hash_ids[
                prefix_full_page_count * page_size : prefix_len
            ]
            if prefix_remainder_hash_ids:
                prefix_unpad_page_id = gen_page_id(
                    prefix_paged_hash_ids[-1] if prefix_paged_hash_ids else None,
                    prefix_remainder_hash_ids,
                )
            else:
                prefix_unpad_page_id = None

            extra_alloc_num = max(
                0,
                total_slots_len
                - len(match_slots)
                - len(unmatch_slots)
                - (1 if prefix_unpad_page_id is not None else 0),
            )

            if prefix_unpad_page_id is not None or extra_alloc_num > 0:
                match_slots2, unmatch_slots2 = memory_manager.alloc_global_params_by_page_ids(
                    "kv_cache",
                    [prefix_unpad_page_id] if prefix_unpad_page_id is not None else [],
                    alloc_num=extra_alloc_num,
                    last_page_need_copy=prefix_unpad_page_id is not None,
                    req_id=rid, session_id=session_id,
                )
                # Of the phase-2 results, only the prefix tail page has a
                # known page_id and is publishable; ``extra_alloc_num``
                # decode filler slots have no page_id.
                if prefix_unpad_page_id is not None and unmatch_slots2:
                    new_pairs.append((prefix_unpad_page_id, unmatch_slots2[0]))
                unmatch_slots = match_slots2 + unmatch_slots + unmatch_slots2

        slots = match_slots + unmatch_slots
        return slots, all_full_paged_hash_ids, new_pairs

    @staticmethod
    def _build_omni_flow_info(
        *, session_id: str, prefix_len: int, extend_len: int,
        slots: List[int], page_ids: List[int],
        max_new_tokens: int = 0, extras: Optional[Dict] = None,
    ) -> Dict:
        info = {
            "session_id": session_id,
            "prefix_len": prefix_len,
            "extend_len": extend_len,
            "prefill_len": prefix_len + extend_len,
            "max_new_tokens": max_new_tokens,
            "slots": list(slots),
            "page_ids": list(page_ids),
        }
        if extras:
            info.update(extras)
        return info

    # ── multi-round bookkeeping (MM-side history_info) ─────────────────
    #
    # Switched from Redis JSON to LLM-aligned protocol (mirrors
    # ``omni_flow.compute_flow.llm.sglang_backend``):
    #
    #   * The session's "accumulated tokens" lives in MemoryManager's
    #     ``history_info`` global params, under the
    #     ``HISTORY_INPUT_HASH_IDS_KEY`` sub-tensor. ``len(hash_ids)`` is
    #     the authoritative ``prev_total``.
    #   * Each round may carry a ``step`` scalar:
    #       step == -1 (or absent)     → pure append (default)
    #       step == prev_total          → pure append (explicit)
    #       step <  prev_total          → rollback: truncate history to
    #                                     ``step`` tokens, then append
    #                                     this round's extend
    #       step == 0                   → fresh start (full reset)
    #
    # No more Redis JSON state. If the diffusion role process restarts,
    # ``history_info`` survives in MM (separate process), so prefix
    # reuse keeps working — the prior bug "Redis says 16384 tokens but
    # in-memory slot map empty" is solved at the source.

    @staticmethod
    def _derive_session_hash_seed(session_id: str) -> int:
        """Per-session 64-bit hash seed.

        Stable within a session (so rounds share prefix page_ids) and
        unique across sessions (so concurrent sessions don't stomp each
        other via spurious matches).
        """
        return int.from_bytes(
            hashlib.blake2b(
                f"diffusion-session|{session_id}".encode("utf-8"),
                digest_size=8,
            ).digest(),
            "big",
        )

    # ── PreprocessMixin override hooks ────────────────────────────────

    def _get_tokenizer(self):
        """Diffusion has no LLM-style tokenizer; the messages list is just
        a thin envelope around a text prompt. We return None and rely on
        ``_messages_to_prompt_ids`` to produce a synthetic id list.
        """
        return None

    def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """Build a synthetic per-character id list from the concatenated
        ``content`` of all messages. Diffusion doesn't tokenize — these
        ids are only used as a deterministic source for the page_id hash
        chain in ``_match_by_step``. Identical prompt text → identical
        id list → identical page_ids → KV cache hit.

        We use Unicode codepoints so the id stream depends purely on the
        prompt content (no model-specific BPE / vocab assumed). Length =
        number of characters in the joined prompt.
        """
        text_parts: List[str] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for chunk in content:
                    if isinstance(chunk, dict) and chunk.get("type") == "text":
                        text_parts.append(chunk.get("text", ""))
        full_text = "\n".join(p for p in text_parts if p)
        # Cap each id to int32 range (history_input_hash_ids is int32).
        return [ord(c) & 0x7FFFFFFF for c in full_text]

    def _assemble_run_frame(
        self, *,
        session_id: str, req_id: str, idx: int, is_last: bool,
        modality: str, run_start: int, run_end: int,
        run_token_ids: List[int], payload: Any,
        sampling_params: str,
        input_extra_infos: str,
        max_new_tokens: int,
        request: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Diffusion frame: LLM-shape (from mixin default) + a ``prompt`` field.

        After the parse_request / prefix_matching split, frames no longer
        carry ``base_offset`` / ``prefix_len`` / ``recompute_len`` —
        ``prefix_matching`` recovers each frame's absolute write offset
        by accumulating extend lengths on top of ``base_offset``.
        ``height`` / ``width`` ride along inside ``input_extra_infos``;
        ``num_inference_steps`` / ``seed`` ride along inside
        ``sampling_params``. Diffusion only needs to layer a ``prompt``
        passthrough so ``text_encoder.encode_prompt`` can read the raw
        user string without re-parsing messages.
        """
        ret = super()._assemble_run_frame(
            session_id=session_id, req_id=req_id, idx=idx, is_last=is_last,
            modality=modality, run_start=run_start, run_end=run_end,
            run_token_ids=run_token_ids, payload=payload,
            sampling_params=sampling_params,
            input_extra_infos=input_extra_infos,
            max_new_tokens=max_new_tokens,
            request=request,
        )

        prompt_parts: List[str] = []
        for msg in request.get("messages", []) or []:
            content = msg.get("content")
            if isinstance(content, str):
                prompt_parts.append(content)
            elif isinstance(content, list):
                for chunk in content:
                    if isinstance(chunk, dict) and chunk.get("type") == "text":
                        prompt_parts.append(chunk.get("text", ""))
        ret["prompt"] = "\n".join(p for p in prompt_parts if p)

        logger.info(
            "[DiffusionSglangBackend] parse_request.frame session=%s rid=%s "
            "prompt_len=%d max_new_tokens=%d",
            session_id, req_id, len(ret["prompt"]),
            ret.get("max_new_tokens", 0),
        )
        return ret

    # ── transport (RequestCache I/O) ───────────────────────────────────

    def _collect_backbone_request_extras(
        self, norm: Dict[str, Any], ids_raw, ext_kwargs: Dict[str, Any]
    ) -> None:
        """Hook: attach model-specific multimodal fields to ``ext_kwargs``
        for the LLM-backbone denoise path.

        Called from :meth:`_run_backbone_generate` after the generic
        text-only fields (input_ids, cfg rows, token grid, latent knobs)
        are staged. The base is a no-op so a plain text-to-image
        LLM-backbone model works without an override. HunyuanImage-3
        overrides this to splice in cond-image ``image_embeds`` /
        ``vae_latents`` / pre-computed ``text_emb`` (and the CFG=2
        uncond-emb concat).

        ``norm`` is the normalised input_params dict; ``ids_raw`` is the
        list-of-rows token ids (len 1 or 2 = cfg_factor); mutate
        ``ext_kwargs`` in place.
        """
        return None

    def _attach_extra_request_data(self, req, input_params: Dict[str, Any]) -> None:
        """Bolt model-specific scalars/tensors onto ``req.extra`` before
        stages run.

        The default behaviour now depends on whether an LLM-backbone is
        live:

        * **FLUX path (no backbone)** — no-op, behaviour unchanged.
        * **LLM-backbone path** — the denoise stage cannot reach the
          parent-side ``SrtModelRunnerBackbone`` through ``self`` because
          stages live in sglang's pipeline namespace; route it through
          ``req.extra``. Same channel carries the prompt token ids the
          backbone forward needs (HunyuanImage-3 has no separate text
          encoder; the LLM is the encoder, and ``input_ids`` are the
          actual prompt tokens).

        Subclasses may override to add more keys but should usually call
        ``super()._attach_extra_request_data(...)`` first.
        """
        if self.llm_backbone is None:
            return None
        if not isinstance(getattr(req, "extra", None), dict):
            req.extra = {}
        req.extra["llm_backbone"] = self.llm_backbone
        # ``input_ids`` is normalised to a list-of-rows by ``generate_image``
        # before invoking this hook (cfg=1 → 1 row, cfg=2 → cond+uncond).
        # JSON string → list (legacy entry path that JSON-encodes lists).
        raw_ids = input_params.get("input_ids")
        if isinstance(raw_ids, str):
            try:
                raw_ids = json.loads(raw_ids)
            except Exception:
                raise RuntimeError(
                    f"[DiffusionSglangBackend] could not parse input_ids "
                    f"(expected JSON list, got: {raw_ids[:64]!r}...)"
                )
        if raw_ids is None:
            raise RuntimeError(
                "[DiffusionSglangBackend] LLM-backbone path requires "
                "input_params['input_ids']; none was provided."
            )
        # Accept flat 1-D and nested rows; keep on req.extra as a list
        # of int lists. Stage will materialise the right tensor shape
        # depending on cfg_factor.
        if raw_ids and not isinstance(raw_ids[0], (list, tuple)):
            raw_ids = [list(raw_ids)]
        else:
            raw_ids = [list(r) for r in raw_ids]
        run_device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        # ``input_ids`` on req.extra: list[Tensor], one per cfg row.
        # cfg=1 → [tensor(N)]; cfg=2 → [tensor(N_cond), tensor(N_uncond)]
        # (lengths should be identical when emitted by hunyuan chat
        # template's cfg_factor=2 path, but we don't enforce it here).
        req.extra["input_ids"] = [
            torch.tensor(r, dtype=torch.int32, device=run_device)
            for r in raw_ids
        ]
        # Pass-through optional CFG knobs (HunyuanImage-3 supports both
        # classical two-pass CFG and a distilled-CFG variant where the
        # guidance is encoded as a model input).
        if "cfg_distilled" in input_params:
            req.extra["cfg_distilled"] = bool(input_params["cfg_distilled"])
        # LatentPreparation knobs. HunyuanImage-3 latents are
        # ``(B, latent_channels, H/f, W/f)``; both ``latent_channels``
        # and ``vae_downsample_factor`` are model-config constants so
        # we pass them through ``input_params`` (caller can override
        # for variants) with HunyuanImage-3 defaults.
        req.extra["latent_channels"] = int(input_params.get("latent_channels", 32))
        req.extra["vae_downsample_factor"] = int(
            input_params.get("vae_downsample_factor", 16)
        )
        req.extra["batch_size"] = int(input_params.get("batch_size", 1))
        # When the entry tokenized via the real HunyuanImage-3 chat
        # template, ``token_height``/``token_width`` carry the exact
        # ``<img>`` placeholder grid the chat template emitted. The
        # latent grid must match (1 latent per <img>) — otherwise
        # ``HunyuanImage3DenoisingStage`` mis-counts text vs patches
        # and the model gets ``<img>`` slots that don't receive DiT
        # embeds (see Bug 3 in example README). None / missing → fall
        # back to ``H/f, W/f`` derivation in LatentPrepStage.
        for k in ("token_height", "token_width"):
            v = input_params.get(k)
            if v is not None:
                req.extra[k] = int(v)
        # E2E TI2I: optional cond image tensors. vision/decoder.encode
        # are invoked per cond image frame from parse_request; framework
        # auto-accumulates outputs into ``List[Tensor]`` per field, with
        # one element per image:
        #   * ``image_embeds[i]``: (N_vit_i, hidden) — ViT output for
        #     image i (vision Role's projector already maps to LLM hidden)
        #   * ``vae_latents[i]``:  (N_patches_i, hidden) — VAE encode +
        #     patch_embed projection for image i (decoder Role)
        # Per-image token counts come from ``T.shape[0]`` directly, so
        # we don't need separate ``vit_token_lengths`` / ``vae_token_lengths``
        # fields anymore. Single-image frames arrive as a 1-element list
        # which we keep as a list to give the model's
        # ``_inject_cond_image_embeds`` a uniform iteration target.
        for k in ("image_embeds", "vae_latents"):
            v = input_params.get(k)
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                # Single-frame call — wrap so downstream sees uniform list.
                v = [v]
            elif not isinstance(v, list):
                continue
            if len(v) == 0:
                continue
            v = [
                t.to(device=run_device, non_blocking=True)
                for t in v
                if isinstance(t, torch.Tensor) and t.numel() > 0
            ]
            if v:
                req.extra[k] = v
        # text_emb arrives from the e2e graph (llm.get_embedding output),
        # already containing vision-substituted image_embeds at cond-image
        # <img> rows. For CFG=2 the caller (``generate_image``) has
        # already cat'd uncond onto it so the shape matches the 2-row
        # input_ids_concat. Stored under ``input_embeds`` so the denoise
        # stage picks it up and ships via ForwardSpec.input_embeds_meta.
        #
        # OMNI_FLOW_HUNYUAN3_IGNORE_EXTERNAL_EMB=1 disables this path
        # entirely so the backbone re-runs ``embed_tokens(input_ids)``
        # locally — same as the image_generate path. Useful for ruling
        # out cross-role embedding lookup differences (different sglang
        # Engine, different TP comm, different state) when debugging
        # e2e vs image_generate divergence.
        text_emb = input_params.get("text_emb")
        _ignore_external = os.environ.get("OMNI_FLOW_HUNYUAN3_IGNORE_EXTERNAL_EMB") == "1"
        if isinstance(text_emb, torch.Tensor) and not _ignore_external:
            req.extra["input_embeds"] = text_emb.to(device=run_device, non_blocking=True)
        elif _ignore_external and isinstance(text_emb, torch.Tensor):
            logger.info(
                "[_attach_extra_request_data] OMNI_FLOW_HUNYUAN3_IGNORE_EXTERNAL_EMB=1 "
                "→ dropping incoming text_emb (shape=%s); backbone will re-lookup "
                "from input_ids", list(text_emb.shape),
            )

        # No ``vit_token_lengths`` derivation needed: ``image_embeds``
        # arrives as List[Tensor] (one element per cond image, framework
        # per-frame fan-out preserves boundaries), so per-image token
        # count is just ``T.shape[0]`` consumed directly by the model's
        # ``_inject_cond_image_embeds``.
        logger.info(
            "[_attach_extra_request_data] input_params keys=%s "
            "token_h=%r token_w=%r → req.extra has token_h/w: %s/%s",
            sorted(input_params.keys()),
            input_params.get("token_height"),
            input_params.get("token_width"),
            "token_height" in req.extra,
            "token_width" in req.extra,
        )
        return None

    # ── history persistence (LLM-aligned) ─────────────────────────────

    def _persist_history(
        self,
        *,
        session_id: str,
        rid: str,
        start_idx: int,
        hash_ids: List[int],
    ) -> None:
        """Append this round's hash_ids into the session's ``history_info``
        global params.

        Only the hash chain is persisted — diffusion does NOT support
        recompute, so latents/embs persistence is intentionally absent
        (would require T5/CLIP/timestep tracking too, see Plan A
        rationale).

        Best-effort: if the sub-pool isn't allocated, log and continue
        rather than block the request.
        """
        try:
            if not hash_ids:
                return
            tensor_dict: Dict[str, torch.Tensor] = {
                HISTORY_INPUT_HASH_IDS_KEY: torch.tensor(
                    hash_ids, dtype=torch.int64,
                ).to(torch.int32),
            }
            self.memory_manager.append_to_global_parameters(
                "history_info", session_id, rid,
                tensor_dict, start_idx=start_idx,
            )
            logger.info(
                "[DiffusionSglangBackend] persisted history rid=%s "
                "session=%s start_idx=%d count=%d",
                rid, session_id, start_idx, len(hash_ids),
            )
        except Exception as e:
            logger.warning(
                "[DiffusionSglangBackend] _persist_history failed: %s", e,
            )

    # ── shared prefix bookkeeping ──────────────────────────────────────

    def _resolve_prefix_alloc_validate(
        self, memory_manager, *,
        session_id: str, rid: str, page_size: int,
        base_offset: int, extend_len: int, max_new_tokens: int = 0,
    ) -> PrefixAlloc:
        """Resolve the per-session hash chain, allocate KV slots, and
        enforce the Plan-A "no recompute" invariant.

        Shared by both generate paths. ``base_offset`` is the prefix
        length the caller expects to be KV-cache resident (history length
        for inter-round; constant-prefix length for intra-generate);
        ``extend_len`` is the count of new tokens this round computes.

        Builds the hash chain from ``_derive_session_hash_seed`` (so the
        same seed yields the same page_ids across rounds), allocates slots
        via :meth:`_alloc_kv_slots`, then validates that the matched-token
        count equals ``base_offset`` (any gap is a hard error — diffusion
        does not recompute). Returns a :class:`PrefixAlloc`.
        """
        new_total = base_offset + extend_len

        # Hash chain: same seed → same page_ids across rounds of this
        # session. Persisted in MM via ``_persist_history`` so the mixin's
        # ``_match_by_step`` can read it back next round.
        session_hash_seed = self._derive_session_hash_seed(session_id)
        history_hash_ids = [
            session_hash_seed ^ (i + 1) for i in range(new_total)
        ]
        logger.info(
            "[DiffusionSglangBackend] resolve_prefix rid=%s session=%s "
            "base_offset=%d extend_len=%d total=%d",
            rid, session_id, base_offset, extend_len, new_total,
        )

        # ``_alloc_kv_slots`` runs its own match-then-alloc dance —
        # ``prefix_len`` here means "the slice of hash_ids we expect to be
        # cached" (= base_offset). Returns matched + new slots.
        slots, page_ids, new_pairs = self._alloc_kv_slots(
            memory_manager,
            session_id=session_id, rid=rid, page_size=page_size,
            history_hash_ids=history_hash_ids,
            prefix_len=base_offset, extend_len=extend_len,
            max_new_tokens=max_new_tokens,
        )

        # Validate KV cache match equals history length. Plan A: diffusion
        # does not recompute, so any prefix gap is a hard error.
        # ``new_pairs`` are freshly-allocated (unmatched) pages.
        matched_token_count = (len(page_ids) - len(new_pairs)) * page_size
        matched_token_count = min(matched_token_count, base_offset)
        if matched_token_count != base_offset:
            raise RuntimeError(
                f"[DiffusionSglangBackend] KV/history mismatch: "
                f"history_info has {base_offset} tokens but only "
                f"{matched_token_count} are KV-cache-resident "
                f"(rid={rid} session={session_id}, missing "
                f"{base_offset - matched_token_count} tokens). "
                "Diffusion does not support recompute (Plan A); "
                "this typically means the diffusion role process "
                "restarted while MemoryManager survived. Either "
                "restart MM as well to clear history_info or "
                "send a fresh-session request."
            )

        return PrefixAlloc(
            slots=slots,
            page_ids=page_ids,
            new_pairs=new_pairs,
            history_hash_ids=history_hash_ids,
            base_offset=base_offset,
            extend_len=extend_len,
        )

    def _publish_and_persist_kv(
        self, memory_manager, *,
        session_id: str, rid: str, prefix: PrefixAlloc,
    ) -> None:
        """Publish newly-allocated KV pages and persist the hash chain.

        Runs AFTER the full denoise loop + any CFG repaint, so the KV
        physically held in ``prefix.slots`` reflects the final K/V we want
        downstream rounds to reuse. Shared by both generate paths.
        """
        base_offset = prefix.base_offset
        extend_len = prefix.extend_len
        # ── register newly allocated kv_cache slots ────────────────────
        if prefix.new_pairs:
            publish_page_ids = [pid for pid, _ in prefix.new_pairs]
            publish_slots = [sid for _, sid in prefix.new_pairs]
            memory_manager.publish_global_params(
                "kv_cache", session_id, rid,
                publish_page_ids, publish_slots,
                prefix_len=base_offset,
                end_len=base_offset + extend_len,
            )

        # ── persist hash_ids into history_info ─────────────────────────
        # Drives ``len(history_hash_ids)`` for the next round's step
        # validation + page_id chain. ``start_idx=base_offset`` means:
        # append at the boundary between this round's prefix and extend.
        self._persist_history(
            session_id=session_id, rid=rid,
            start_idx=base_offset,
            hash_ids=prefix.history_hash_ids[
                base_offset : base_offset + extend_len
            ],
        )

    def _build_slot_plan(
        self, *, session_id: str, rid: str, base_offset: int,
        n_tokens_per_row: int, cfg_factor: int, n_total: int,
        device, page_size: Optional[int] = None,
    ) -> SlotPlan:
        """Construct the per-forward KV-slot layout for the denoise stage.

        This is the single home for ALL slot management on the LLM-backbone
        path — the model-specific denoise stage only reports its token counts
        (``n_tokens_per_row`` / ``cfg_factor`` / ``n_total``) and consumes the
        returned :class:`SlotPlan`. Two regimes, chosen automatically:

        * **Recompute (no resident prefix)** — taken when ``base_offset==0``,
          ``cfg_factor!=1``, or the attention latch is bidirectional (prefix
          KV would be stale). Reproduces the legacy layout BYTE-FOR-BYTE:
          ``slot_ids=arange(n_total)``, ``extend_prefix_lens=0``,
          ``prefix_slot_ids=None`` (worker leaves ``req_to_token`` untouched),
          ``prefix_alloc=None`` (parent publishes nothing).

        * **Inter-round reuse** — ``base_offset>0`` under causal attention with
          ``cfg_factor==1``. Runs the shared MM alloc + Plan-A validation
          (:meth:`_resolve_prefix_alloc_validate`), expands page→token
          (allocator maps page ``p`` → token loc ``p*page_size + offset``),
          and splits into resident ``prefix_slot_ids`` + the extend
          ``slot_ids`` the denoise loop overwrites in place each step. The
          returned ``prefix_alloc`` drives the parent's post-loop publish.
        """
        ps = int(page_size if page_size is not None else self._page_size)

        causal = bool(getattr(self, "_causal_attn", True))
        if base_offset <= 0 or cfg_factor != 1 or not causal:
            return SlotPlan(
                seq_lens=[n_tokens_per_row] * cfg_factor,
                extend_prefix_lens=[0] * cfg_factor,
                extend_seq_lens=[n_tokens_per_row] * cfg_factor,
                slot_ids=torch.arange(n_total, dtype=torch.int32, device=device),
                req_pool_indices=list(range(cfg_factor)),
                prefix_slot_ids=None,
                prefix_alloc=None,
            )

        # ── inter-round reuse: current row is the extend span, history is the
        # prefix. extend_len == the full current image row (text+meta+patches);
        # no intra-row prefix — the prefix is purely historical.
        extend_len = n_tokens_per_row
        prefix_alloc = self._resolve_prefix_alloc_validate(
            self.memory_manager,
            session_id=session_id, rid=rid, page_size=ps,
            base_offset=base_offset, extend_len=extend_len,
            max_new_tokens=0,
        )
        prefill_len = base_offset + extend_len
        page_slots = list(prefix_alloc.slots)
        token_locs = torch.empty(prefill_len, dtype=torch.int32, device=device)
        for p in range(prefill_len):
            token_locs[p] = page_slots[p // ps] * ps + (p % ps)
        prefix_slot_ids = (
            token_locs[:base_offset].contiguous() if base_offset > 0 else None
        )
        logger.info(
            "[DiffusionSglangBackend] slot_plan inter-round rid=%s base_offset=%d "
            "extend_len=%d prefill_len=%d page_size=%d n_pages=%d",
            rid, base_offset, extend_len, prefill_len, ps, len(page_slots),
        )
        return SlotPlan(
            seq_lens=[prefill_len],
            extend_prefix_lens=[base_offset],
            extend_seq_lens=[extend_len],
            slot_ids=token_locs[base_offset:prefill_len].contiguous(),
            req_pool_indices=[0],
            prefix_slot_ids=prefix_slot_ids,
            prefix_alloc=prefix_alloc,
        )

    # ── public role entry: generate_image (dispatches on llm_backbone) ──

    async def generate_image(self, meta: RequestMeta, input_params :Dict[str, List[AllocationInfo]]):
        """Single public denoise entry (LLM-backbone path).

        Raw ``input_ids`` → denoise → latents (+ summary). The role must be
        configured with ``llm_backbone_params`` / ``use_llm_backbone`` so
        the embedded sglang.srt Engine is live. See
        :meth:`_run_backbone_generate`.
        """
        if self.llm_backbone is None:
            raise RuntimeError(
                f"{type(self).__name__}.generate_image requires the "
                "LLM-backbone path: configure ``llm_backbone_params`` "
                "(or ``use_llm_backbone: true``) on the diffusion role."
            )
        async for out in self._run_backbone_generate(meta, input_params):
            yield out

    async def _run_backbone_generate(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """Minimal LLM-backbone path: tokens → denoise → latents summary.

        Parallel to :meth:`generate` but skips the FLUX-specific
        plumbing (text-encoder upstream, RequestCache prompt_embeds,
        multi-round history_info, KV-slot match validation) — all of
        those exist for the diffusers-DiT path where the prompt is
        already encoded by an external text encoder. HunyuanImage-3
        embeds its own text encoder inside the LLM backbone, so the
        prompt arrives as raw token ids on ``input_params['input_ids']``.

        ``input_params`` schema (entry's responsibility to populate; all
        scalars are coerced from JSON strings as graph_call delivers
        them):

            {
              "input_ids":            List[int]   (required)
              "height":               int         (default 1024)
              "width":                int         (default 1024)
              "num_inference_steps":  int         (default 50)
              "guidance_scale":       float       (default 7.5)
              "seed":                 int         (default 0)
              "cfg_distilled":        bool        (default false)
              "rid":                  str         (optional override)
            }

        Yields once a small JSON-encodable summary of the final latents
        (shape / dtype / mean / std / sha256) — the actual tensor stays
        on GPU; downstream VAE decoding is intentionally out of scope
        for this bring-up entry. Adding decoding later just means
        wiring a Decoder role on top.
        """
        session_id = meta.session_id
        rid = meta.rid

        # Normalise scalars + parse JSON-stringified fields. graph_call
        # serialises lists/dicts to JSON strings on the wire (see
        # entry._build_input_params).
        ip = self.memory_manager.get_real_tensor(input_params, flatten=True)
        norm: Dict[str, Any] = {}
        for k, v in ip.items():
            if isinstance(v, str) and k in (
                "input_ids", "sampling_params", "input_extra_infos",
                "diffusion_params",
            ):
                try:
                    norm[k] = json.loads(v)
                    continue
                except Exception:
                    pass
            norm[k] = v

        # H4: ``diffusion_params`` is the canonical source of truth for
        # all generate-time diffusion scalars (disjoint from the text
        # ``sampling_params`` bag). Carrying:
        #   - height / width (already snapped onto vae_reso_group by
        #     ``SglangBackend._canonicalize_sampling_params`` at
        #     parse_request entry / rebuilt on the auto path by generate's
        #     ``_on_trigger_token`` ratio-resolution hook)
        #   - token_height / token_width (derived from the snap at the
        #     same step)
        #   - num_inference_steps / guidance_scale / seed / cfg_distilled
        # ``sampling_params`` / ``input_extra_infos`` / top-level ``norm``
        # are kept as fallback sources for legacy payloads (e.g. the
        # image_generate path that supplies top-level scalars).
        sampling_obj: Dict[str, Any] = norm.get("sampling_params") or {}
        if isinstance(sampling_obj, str):
            try:
                sampling_obj = json.loads(sampling_obj) or {}
            except Exception:
                sampling_obj = {}
        if not isinstance(sampling_obj, dict):
            sampling_obj = {}
        extras_obj: Dict[str, Any] = norm.get("input_extra_infos") or {}
        if isinstance(extras_obj, str):
            try:
                extras_obj = json.loads(extras_obj) or {}
            except Exception:
                extras_obj = {}
        if not isinstance(extras_obj, dict):
            extras_obj = {}
        diffusion_obj: Dict[str, Any] = norm.get("diffusion_params") or {}
        if isinstance(diffusion_obj, str):
            try:
                diffusion_obj = json.loads(diffusion_obj) or {}
            except Exception:
                diffusion_obj = {}
        if not isinstance(diffusion_obj, dict):
            diffusion_obj = {}

        # Lookup precedence: diffusion_params (canonical) → sampling_params
        # (legacy entry-supplied) → input_extra_infos → top-level (legacy
        # image_generate path) → defaults.
        def _lookup(key, default):
            for src in (diffusion_obj, sampling_obj, extras_obj, norm):
                if key in src and src[key] is not None:
                    return src[key]
            return default

        height = int(_lookup("height", 1024))
        width = int(_lookup("width", 1024))
        num_inference_steps = int(_lookup("num_inference_steps", 50))
        guidance_scale = float(_lookup("guidance_scale", 7.5))
        seed = int(_lookup("seed", 0))
        cfg_distilled = bool(_lookup("cfg_distilled", False))
        ids_raw = norm.get("input_ids")
        # 三种合法上游形态：
        #   - ``list/tuple`` —— entry / parse_request 内联 list[int] 经
        #     wrap_output_for_return → get_real_tensor 路径回到 list；
        #   - ``torch.Tensor`` —— 内联 list 在 alloc_info_list_to_tensor_meta
        #     里被标了 ``is_tensor=True``、走 copy_output_to_input 远端分配
        #     路径转成 Tensor 拉过来（``llm.parse_request → diffusion`` 这条
        #     full_text_ids 链路当前就是这一形态）。
        #   - ``None`` —— 缺字段，validator 报错。
        if isinstance(ids_raw, torch.Tensor):
            ids_raw = ids_raw.detach().cpu().tolist()
        if not isinstance(ids_raw, (list, tuple)) or len(ids_raw) == 0:
            raise RuntimeError(
                f"[DiffusionSglangBackend] generate_image: "
                f"input_params['input_ids'] missing or empty (got {type(ids_raw).__name__})"
            )
        # On-the-wire formats accepted:
        #   - list-of-rows (legacy image_generate path; entry already
        #     emits 1 or 2 rows under ``input_ids``).
        #   - flat list[int] / 1-D Tensor (e2e path; cond row only,
        #     uncond comes through the parallel ``full_text_uncond_ids``
        #     / ``full_text_uncond_emb`` fields populated by graph).
        if not isinstance(ids_raw[0], (list, tuple)):
            ids_raw = [list(ids_raw)]
        else:
            ids_raw = [list(r) for r in ids_raw]
        # CFG=2 e2e path: pull uncond ids from the parallel graph field
        # and append as second row. text_emb concat happens further
        # below where input_embeds is staged.
        uncond_ids = norm.get("full_text_uncond_ids")
        _u_orig_type = type(uncond_ids).__name__
        if isinstance(uncond_ids, torch.Tensor):
            uncond_ids = uncond_ids.detach().cpu().tolist()
        elif isinstance(uncond_ids, list) and uncond_ids and isinstance(uncond_ids[0], torch.Tensor):
            # Some get_real_tensor paths wrap the tensor in a 1-element list.
            uncond_ids = uncond_ids[0].detach().cpu().tolist()
        logger.info(
            "[generate_image] uncond_ids orig_type=%s post_type=%s "
            "len=%s ids_raw_rows=%d (cfg_factor will be %d)",
            _u_orig_type,
            type(uncond_ids).__name__,
            len(uncond_ids) if isinstance(uncond_ids, (list, tuple)) else "n/a",
            len(ids_raw),
            (2 if (uncond_ids and isinstance(uncond_ids, (list, tuple)) and uncond_ids and len(ids_raw) == 1) else len(ids_raw)),
        )
        if uncond_ids and len(ids_raw) == 1:
            if isinstance(uncond_ids, (list, tuple)) and uncond_ids:
                if isinstance(uncond_ids[0], (list, tuple)):
                    ids_raw.append(list(uncond_ids[0]))
                else:
                    ids_raw.append(list(uncond_ids))
        if len(ids_raw) not in (1, 2):
            raise RuntimeError(
                f"[DiffusionSglangBackend] generate_image: input_ids must be "
                f"1 or 2 rows (cfg_factor=1 or 2), got {len(ids_raw)}"
            )

        self._ensure_pipeline()

        # Build a minimal SamplingParams. Avoid SamplingParams.from_pretrained
        # — hunyuan_image_3 ckpts don't carry a model_index.json. The
        # denoise stage only reads ``guidance_scale`` from this object,
        # everything else is per-call kwargs.
        sampling = SamplingParams(
            height=height, width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        req = Req(sampling_params=sampling, prompt="")
        req.is_prompt_processed = True
        req.height_latents = None
        req.width_latents = None

        # The denoise stage routes through req.extra; mirror_request_data does on the FLUX path so we don't
        # double-decode input_ids here.
        if not isinstance(getattr(req, "extra", None), dict):
            req.extra = {}
        # Forward LatentPreparation knobs the user may have overridden
        # in input_params (defaults applied inside the hook).
        ext_kwargs: Dict[str, Any] = {
            "input_ids": ids_raw,
            "cfg_distilled": cfg_distilled,
        }
        for k in (
            "latent_channels", "vae_downsample_factor", "batch_size",
        ):
            if k in norm:
                ext_kwargs[k] = norm[k]
        # ``token_height`` / ``token_width``: stamped into
        # ``diffusion_params`` by ``SglangBackend._canonicalize_sampling_params``
        # at parse_request entry / by generate's ``_on_trigger_token`` hook on
        # the auto path. Canonical source — read from there first, then
        # sampling_params (legacy),
        # then top-level (legacy image_generate).
        for k in ("token_height", "token_width"):
            if k in diffusion_obj:
                ext_kwargs[k] = int(diffusion_obj[k])
            elif k in sampling_obj:
                ext_kwargs[k] = int(sampling_obj[k])
            elif k in norm:
                ext_kwargs[k] = int(norm[k])

        # Model-specific multimodal request fields (cond-image embeds,
        # external text_emb, CFG uncond-emb cat). The generic LLM-backbone
        # path is text-only, so the base hook is a no-op; HunyuanImage-3
        # overrides ``_collect_backbone_request_extras`` to splice in
        # image_embeds / vae_latents / text_emb. Kept out of the base so a
        # plain text-to-image LLM-backbone model needs no override.
        self._collect_backbone_request_extras(norm, ids_raw, ext_kwargs)
        logger.info(
            "[generate_image] norm keys=%s ext_kwargs keys=%s "
            "token_h=%r token_w=%r",
            sorted(norm.keys()), sorted(ext_kwargs.keys()),
            norm.get("token_height"), norm.get("token_width"),
        )
        self._attach_extra_request_data(req, ext_kwargs)

        # ── slot-plan builder (always attached) ─────────────────────────
        # The denoise stage owns the model-specific token layout but NOT slot
        # management. It reports its per-row token count and calls this closure
        # to get a fully-resolved :class:`SlotPlan`. The closure binds the
        # session/rid/base_offset the stage can't see (it lives in sglang's
        # pipeline namespace and can't reach ``self``); ``_build_slot_plan``
        # then degenerates to recompute-from-scratch when ``base_offset==0`` /
        # ``cfg_factor!=1`` / bidirectional, so the default path is unchanged.
        # ``base_offset`` (=``prefix_len``) comes from the same input field the
        # external-DiT path reads; 0 unless an upstream step populated it.
        base_offset = int(_lookup("prefix_len", 0))

        def _slot_plan_builder(*, n_tokens_per_row, cfg_factor, n_total, device):
            return self._build_slot_plan(
                session_id=session_id, rid=rid, base_offset=base_offset,
                n_tokens_per_row=int(n_tokens_per_row),
                cfg_factor=int(cfg_factor), n_total=int(n_total),
                device=device,
            )

        req.extra["slot_plan_builder"] = _slot_plan_builder

        logger.info(
            "[DiffusionSglangBackend] generate_image rid=%s session=%s "
            "n_tokens=%d hxw=%dx%d steps=%d gs=%.2f cfg_distilled=%s seed=%d "
            "base_offset=%d causal=%s",
            rid, session_id, len(ids_raw), height, width,
            num_inference_steps, guidance_scale, cfg_distilled, seed,
            base_offset, getattr(self, "_causal_attn", True),
        )

        for stage_name, stage in self._stages:
            with torch.no_grad():
                logger.info(
                    "[DiffusionSglangBackend.generate_image] running stage %r",
                    stage_name,
                )
                req = stage.forward(req, self.server_args)

        latents = req.latents
        if latents is None:
            raise RuntimeError(
                "[DiffusionSglangBackend.generate_image] denoising "
                "stage returned req.latents is None"
            )

        # ── inter-round: register KV pages + extend history chain ───────
        # Runs AFTER the full denoise loop so ``prefix.slots`` hold the final
        # K/V the next round reuses (each step overwrote in place; we never
        # publish a mid-step KV). The stage stashes the :class:`SlotPlan` it
        # consumed on ``req.extra``; its ``prefix_alloc`` is None on the
        # recompute path (nothing to publish).
        slot_plan = req.extra.get("slot_plan") \
            if isinstance(getattr(req, "extra", None), dict) else None
        prefix_alloc = getattr(slot_plan, "prefix_alloc", None) \
            if slot_plan is not None else None
        if prefix_alloc is not None:
            self._publish_and_persist_kv(
                self.memory_manager,
                session_id=session_id, rid=rid, prefix=prefix_alloc,
            )
        h_cpu = latents.detach().to(torch.float32).cpu()
        digest = hashlib.sha256(h_cpu.numpy().tobytes()).hexdigest()[:16]
        summary = {
            "shape": list(latents.shape),
            "dtype": str(latents.dtype),
            "mean": float(h_cpu.mean()),
            "std": float(h_cpu.std()),
            "abs_max": float(h_cpu.abs().max()),
            "sha256_16": digest,
        }
        logger.info("[DiffusionSglangBackend.generate_image] done %s", summary)
        del h_cpu

        # Publish latents to a cross-role tmp pool so a downstream
        # decoder role can ``consume_inputs(["latents"], ...)`` it.
        # ``publish_outputs`` flattens to 2-D + allocates via
        # ``create_output``; the matching ``wrap_output_for_return``
        # below resolves the same data_ptrs out of the role's
        # MemoryManagerClient view. Mirrors TextEncoderBackend's
        # publish pattern.
        shared_outputs, shapes = _common.publish_outputs(
            self.memory_manager,
            session_id=session_id, rid=rid,
            outputs={"latents": latents},
        )
        latent_handle = {
            "session_id": session_id, "rid": rid,
            "upstream_keys": list(shared_outputs.keys()),
            "upstream_shapes": shapes,
        }
        yield self.memory_manager.wrap_output_for_return({
            "latent_handle": json.dumps(latent_handle, ensure_ascii=False),
            "latents_summary": json.dumps(summary, ensure_ascii=False),
            **shared_outputs,
        })

    # ── (Plan A) recompute deliberately omitted ────────────────────────
    # Diffusion does not support KV recompute; if generate finds
    # ``recompute_len > 0`` (history_info length disagrees with KV slot
    # map) it raises immediately. See the validation in ``generate``.
    # Rationale: persisting the additional context the recompute forward
    # would need (T5 prompt embeds, CLIP pooled, final timestep, etc.)
    # is too expensive relative to the rare process-restart-of-just-the-
    # diffusion-role scenario it would help. Letting the request fail
    # fast is simpler and less surprising than silent quality drift.

    def cancel_generate(self, session_id: str, rid: str) -> None:
        """Framework-invoked when a newer GC cancels this session's
        in-flight ``generate``.

        Mirrors LLM ``SglangBackend.cancel_generate`` but simpler — there
        is no engine to abort and no pending_flush to drain:

        1. Under session lock, mark ``cancelled_rid = rid`` so the matching
           ``generate`` skips publish/persist after stages return.
        2. Flip the stage ``interrupt`` flag so ``DenoisingStage.forward``
           bails at the next timestep boundary (sglang's denoising loop
           polls this).

        ``generate`` re-acquires the session lock after ``_run_stages`` to
        check ``cancelled_rid`` against its own rid; on match, it returns
        without writing kv_cache / history_info / latents.
        """
        logger.info(
            "[cancel_generate] session=%s rid=%s — marking cancelled + "
            "signaling stage interrupt",
            session_id, rid,
        )
        with self.get_session_lock(
            session_id=session_id, job_name="generate",
            cls=_DiffusionSessionJobData,
        ) as job:
            job.cancelled_rid = rid
        for _, stage in self._stages:
            try:
                stage.interrupt = True
            except Exception:
                pass

    def stop(self) -> None:
        """Release the in-process pipeline before joining workers."""
        self._pipeline = None
        self._stages = []
        if self.llm_backbone is not None:
            try:
                self.llm_backbone.unload()
            except Exception as e:
                logger.warning("[stop] llm_backbone.unload failed: %s", e)
            self.llm_backbone = None
        super().stop()

    def is_alive(self) -> bool:
        # DiT 管线在进程内运行（硬崩溃会直接拖垮 actor 进程，由 Ray 侧判死）；
        # 此处额外校验唯一的子进程后端——可选的 llm_backbone（sglang Engine）。
        if not super().is_alive():
            return False
        backbone = getattr(self, "llm_backbone", None)
        if backbone is not None and not backbone.is_healthy():
            return False
        return True

    # ── LLM-backbone construction ──────────────────────────────────────

    # The LLM-backbone path drives transformer forwards through an
    # sglang.srt-style ModelRunner instead of a diffusers HF transformer.
    # Activation is config-driven (see ``__init__``: ``use_llm_backbone``
    # flag / ``llm_backbone_params`` presence /). Subclasses declare which sglang.srt model class to
    # load via ``_LLM_BACKBONE_MODEL_CLASS`` (or the role config's
    # ``model_class``). The arch name is plumbed into the backbone's
    # ``json_model_override_args.omni_architectures`` — sglang's
    # ``get_config`` merges it onto ``hf_config`` and
    # ``get_model_architecture`` resolves the model class through
    # ``ModelRegistry`` like any other ``omni_architectures`` config.
    _BACKBONE_PORT_ENV = "OMNI_FLOW_LLM_BACKBONE_PORT"
    _LLM_BACKBONE_MODEL_CLASS: Optional[str] = None

    def _maybe_build_llm_backbone(self):
        """Lazily construct an :class:`SrtModelRunnerBackbone` when the
        LLM-backbone path is active. Stores it on ``self.llm_backbone``
        so ``_build_stages`` can wire it into the denoising stage.

        Gated on ``self._use_llm_backbone``; when False we leave
        ``self.llm_backbone = None`` and ``generate_image`` raises (the
        external-DiT path has been removed — the backbone is required).

        backend_params for the backbone are projected from this role's
        own ``server_args`` then overlaid with the config
        ``llm_backbone_params`` block. Model arch is injected via
        ``json_model_override_args.omni_architectures`` (taking the last
        dotted segment of ``_LLM_BACKBONE_MODEL_CLASS`` as the
        ModelRegistry-resolvable arch name).
        """
        if not self._use_llm_backbone:
            return

        # PyTorch caching-allocator hint. Set in this process *before*
        # sglang.srt's ``Engine`` spawns its TP subprocesses so the env
        # is captured into their os.environ at fork time. ray's
        # ``env_vars`` block on the actor was unreliable here — we saw
        # OOM diagnostics still recommending this same flag, meaning
        # the TP subproc did not inherit it. Setting it directly here
        # is a backstop. Use ``setdefault`` so an explicit operator
        # override at start.sh / cluster level still wins.
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True",
        )

        from omni_flow.compute_flow.diffusion.llm_backbone import (
            SrtModelRunnerBackbone,
        )

        sa = self.server_args
        backend_params: Dict[str, Any] = {
            "model_path": sa.model_path,
            "trust_remote_code": True,
            "tp_size": int(getattr(sa, "tp_size", 1) or 1),
            "skip_tokenizer_init": True,
            "max_running_requests": int(getattr(sa, "max_running_requests", 4) or 4),
            "mem_fraction_static": 0.6,
            "chunked_prefill_size": int(getattr(sa, "chunked_prefill_size", 512) or 512),
            "page_size": self._page_size,
            "attention_backend": getattr(sa, "attention_backend", None) or "triton",
            "host": "127.0.0.1",
            "port": int(os.environ.get(self._BACKBONE_PORT_ENV, "31000")),
            # The diffusion stage drives the backbone with shape variation
            # not seen during LLM decode (per-step prompt+latent token
            # counts vary across the timestep loop, extras-driven forward
            # paths). Disable cuda graph capture to remove warmup time
            # and avoid capture failures. Operator can re-enable via
            # ``llm_backbone_params`` YAML override if needed.
            "disable_cuda_graph": True,
            "disable_piecewise_cuda_graph": True,
        }
        # config ``llm_backbone_params`` overrides anything we projected
        # from server_args. This is how the operator points the backbone
        # at TP=2 / EP=2 / json_model_override_args / etc. while keeping
        # the diffusion role itself single-process.
        if self._llm_backbone_params:
            backend_params.update(self._llm_backbone_params)
            logger.info(
                "[%s] applying llm_backbone_params overrides: %s",
                type(self).__name__,
                sorted(self._llm_backbone_params.keys()),
            )

        # Inject the subclass-declared sglang model class as
        # ``omni_architectures`` so sglang's ModelRegistry resolves to it
        # instead of the HF ``architectures`` field. Any prior value in
        # ``json_model_override_args`` is preserved (operator may set
        # additional config patches like ``v_head_dim`` for HunyuanImage-3
        # whose config.json is missing sglang-required fields).
        if self._LLM_BACKBONE_MODEL_CLASS:
            arch_name = self._LLM_BACKBONE_MODEL_CLASS.rpartition(".")[2] \
                or self._LLM_BACKBONE_MODEL_CLASS
            override_args = dict(backend_params.get("json_model_override_args") or {})
            override_args.setdefault("omni_architectures", [arch_name])
            backend_params["json_model_override_args"] = override_args

        # ── Phase-0 correctness latch (recorded, not refused) ──────────
        # Prefix-KV reuse across rounds is numerically correct ONLY under
        # causal text attention. The triton backend latches
        # DECODER_BIDIRECTIONAL ON iff ``disable_cuda_graph AND
        # chunked_prefill_size == -1``. The backbone always forces
        # ``disable_cuda_graph=True`` (above), so the latch is governed solely
        # by ``chunked_prefill_size``: -1 → bidirectional (text attends to
        # image-latent tokens → text-prefix KV mutates → reuse INCORRECT);
        # != -1 → causal → reuse correct. We no longer refuse at startup: the
        # always-on slot path is a no-op (``base_offset==0`` → recompute) until
        # an upstream step feeds ``prefix_len>0``. ``_build_slot_plan`` then
        # consults ``self._causal_attn`` and falls back to recompute under the
        # bidirectional latch, so a bidirectional config simply never reuses
        # rather than producing wrong images.
        _cps = int(backend_params.get("chunked_prefill_size", 512) or 512)
        _dcg = bool(backend_params.get("disable_cuda_graph", True))
        self._causal_attn = not (_dcg and _cps == -1)
        logger.info(
            "[%s] attention latch: disable_cuda_graph=%s chunked_prefill_size=%s "
            "→ causal=%s (prefix-KV reuse %s)",
            type(self).__name__, _dcg, _cps, self._causal_attn,
            "active when prefix_len>0" if self._causal_attn
            else "disabled — bidirectional, recompute only",
        )

        logger.info(
            "[%s] enabling LLM backbone (model_class=%s, tp=%d, model_path=%s)",
            type(self).__name__, self._LLM_BACKBONE_MODEL_CLASS or "(auto)",
            backend_params["tp_size"], sa.model_path,
        )
        backbone = SrtModelRunnerBackbone(
            backend_params=backend_params,
        )
        backbone.load_model()
        self.llm_backbone = backbone
