# SPDX-License-Identifier: Apache-2.0
"""Diffusion role backed by the same native SGLang model as its LLM role.

Self-contained: owns its ServerArgs, distributed init, embedded sglang.srt
Engine (LLM-backbone), KV-slot allocation, stage instantiation,
``generate_image`` / ``cancel_generate_image`` hooks, and decoder tensor transport.
Shares only pure static helpers with the other diffusion roles via ``_common``.

Simpler than the LLM ``sglang_backend.py``:
- One-shot: no decode-token streaming, no ``pending_flush`` / early-flush.
  ``generate_image`` runs the stage trio once, publishes latents, returns.
- ``cancel_generate_image`` flips each stage's ``interrupt`` flag; the denoise stage
  polls it between timesteps and breaks out.
- The upstream LLM owns immutable condition KV pages. Diffusion reads those
  pages and allocates request-scoped scratch KV for dynamic/CFG rows; scratch
  is never published as history and is released in ``finally``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from omni_flow.compute_flow.utils.sglang_runtime import (
    bootstrap_bundled_sglang,
)


# CRITICAL — this must run before torch or any ``from sglang...`` import.
# Ray idle workers and SGLang's spawned scheduler workers must resolve the
# same patched tree, while this role selects its diffusion-specific adapter.
_SGLANG_BOOTSTRAP = bootstrap_bundled_sglang(
    "omni_flow.compute_flow.diffusion.request_cache",
)

import torch


# ``sglang.srt.mem_cache.request_cache`` reads ``REQUEST_CACHE_MODULE_PATH`` at
# *module import time* (its ``_import_request_cache()`` runs at file top-level).
# If the env var isn't set yet, ``RequestCache`` resolves to ``None`` and
# ``MHATokenToKVPool._alloc_kv_cache`` falls back to ``torch.zeros`` — the
# kv_cache pool gets allocated *outside* MemoryManager, so
# ``alloc_global_params_by_page_ids`` later returns ``"kv_cache not in
# self.local_paged_mem_pool_dict"``.  The typed allocation facade now reports
# that failure explicitly, but setting this inside ``__init__`` would still be
# too late: this file's own top-level imports already pulled the sglang shim in.
# ``bootstrap_bundled_sglang`` above selected the diffusion RequestCache.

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
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistorySessionPlan,
    HistorySnapshot,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistoryFieldSpec,
    HistorySchemaError,
    PersistedHistorySchema,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
    plan_contiguous_pages,
)

logger = logging.getLogger(__name__)


class ScratchReleaseError(RuntimeError):
    """One or more child KV owners could not be strictly released.

    ``MemoryManagerClient.release_tmp_cache`` raises when its acknowledgement
    contract is not met. Keep every failure so callers get one deterministic
    error after all independent owners were attempted.
    """

    def __init__(
        self, reason: str,
        failures: Sequence[Tuple[Tuple[str, str], BaseException]],
    ) -> None:
        self.reason = str(reason)
        self.failures = tuple(failures)
        details = "; ".join(
            f"rid={ref[0]} session={ref[1]}: "
            f"{type(error).__name__}: {error}"
            for ref, error in self.failures
        )
        super().__init__(
            f"scratch KV release failed ({self.reason}): {details}"
        )


@dataclass
class PrefixAlloc:
    """Result of resolving + allocating KV-cache slots for one generate.

    Produced and consumed by the shared LLM-backbone slot planner. Immutable
    pages remain owned by the upstream LLM; diffusion allocations are scratch.

    ``slots``                 — full KV slot list (matched prefix + new).
    ``page_ids``              — ``all_full_paged_hash_ids`` from alloc.
    ``new_pairs``             — freshly-allocated ``(page_id, slot_id)`` kept
                                for allocation diagnostics/ownership.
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


@dataclass(frozen=True)
class KVBranchSpec:
    """One logical conditioning row in the shared global KV pool."""

    name: str
    prefix_len: int
    session_id: str
    prefix_hash_ids: Optional[Tuple[int, ...]] = None
    # Internal-only.  Request payloads cannot choose the MemoryManager owner
    # id: it is always re-derived from the parent request + branch index/name.
    scratch_rid: Optional[str] = None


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
    ``prefix_alloc``        — allocation details for the legacy one/two-row
                              planner; used only while building row locations.
    """

    seq_lens: List[int]
    extend_prefix_lens: List[int]
    extend_seq_lens: List[int]
    slot_ids: "torch.Tensor"
    req_pool_indices: List[int]
    prefix_slot_ids: Optional["torch.Tensor"]
    prefix_alloc: Optional[PrefixAlloc]
    # Logical row names are optional for the legacy one/two-row path.
    branch_names: List[str] = field(default_factory=list)
    # Every child allocation uses the same ownership contract, including the
    # legacy Hunyuan uncond row and arbitrary BAGEL/Lance branches.
    scratch_refs: List[Tuple[str, str]] = field(default_factory=list)

    def with_resident_prefix(self, prefix_len: int) -> "SlotPlan":
        """Derive a one-row resident-prefix view after step-0 prefill."""
        if len(self.seq_lens) != 1 or len(self.extend_seq_lens) != 1:
            raise ValueError("resident-prefix conversion requires one row")
        full_len = int(self.seq_lens[0])
        prefix_len = int(prefix_len)
        if not 0 < prefix_len < full_len:
            raise ValueError(
                f"prefix_len must be within (0, {full_len}), got {prefix_len}"
            )
        if self.extend_prefix_lens != [0] or self.prefix_slot_ids is not None:
            raise ValueError("slot plan already has a resident prefix")
        if int(self.slot_ids.numel()) != full_len:
            raise ValueError(
                f"slot_ids length {int(self.slot_ids.numel())} != {full_len}"
            )
        return SlotPlan(
            seq_lens=[full_len],
            extend_prefix_lens=[prefix_len],
            extend_seq_lens=[full_len - prefix_len],
            slot_ids=self.slot_ids[prefix_len:].contiguous(),
            req_pool_indices=list(self.req_pool_indices),
            prefix_slot_ids=self.slot_ids[:prefix_len].contiguous(),
            prefix_alloc=self.prefix_alloc,
            branch_names=list(self.branch_names),
            scratch_refs=list(self.scratch_refs),
        )



class DiffusionSglangBackend(PreprocessMixin, RoleImpl):
    """Run a model-specific denoise stage stack on an embedded SGLang Engine."""

    # Model-specific token axes persisted beside the three common history
    # tensors. Subclasses declare only genuine per-token fields here; compact
    # round/layout metadata remains in the session page plan.
    _HISTORY_EXTRA_STORAGE_SPECS: Mapping[
        str, Tuple[torch.dtype, Tuple[int, ...]]
    ] = {}

    # PreprocessMixin contract: diffusion has no per-token LLM-style sampling
    # (no max_new_tokens); messages are just a thin envelope around a single
    # text prompt; merge_input is unused (no separate embedding role).
    _require_max_new_tokens = False
    # Immutable condition KV is owned by the upstream LLM. Diffusion cannot
    # reconstruct a missing condition prefix, so it never emits a separate
    # recompute frame.
    _emit_recompute_frame = False

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:

        backend_params = dict(config.get("backend_params", {}))

        # LLM-backbone is a generic capability of this role: instead of
        # an external diffusers DiT module, drive transformer forwards
        # through an embedded sglang.srt ModelRunner
        # (:class:`SrtModelRunnerBackbone`). Activation is presence-driven:
        # on when an ``llm_backbone_params`` block exists (its knobs carry the
        # inner Engine's TP/EP/override config). ``backbone_backend_params``
        # is a legacy alias for ``llm_backbone_params``.
        self._llm_backbone_params: Dict[str, Any] = dict(
            config.get("llm_backbone_params")
            or config.get("backbone_backend_params")
            or {}
        )
        self._page_size = int(self._llm_backbone_params.get("page_size", 64) or 64)
        self._use_llm_backbone = bool(self._llm_backbone_params)
        self._replica_dist_init_addr: Optional[str] = None
        if int(kwargs.get("node_world_size", 1) or 1) == 1:
            master_addr = kwargs.get("master_addr")
            master_port = kwargs.get("master_port")
            if master_addr and master_port is not None:
                port = int(master_port)
                if not 1 <= port <= 65535:
                    raise ValueError(f"invalid replica master_port: {port}")
                self._replica_dist_init_addr = f"{master_addr}:{port}"

        diff_kwargs, srt_kwargs, omni_flow_kwargs = _common.split_backend_params(backend_params)
        self.server_args = _common.build_diff_server_args(
            diff_kwargs, resolve_pipeline_config=not self._use_llm_backbone,
        )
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
        self.llm_backbone = None

        # ``REQUEST_CACHE_MODULE_PATH`` is set at the top of this module
        # (must precede the ``from sglang...`` imports). Setting it here
        # instead would be too late — sglang's request_cache shim has
        # already cached ``RequestCache = None``.

        dp_size = backend_params.get("dp_size", 1)
        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, only_master_serve=False, **kwargs,
        )

        self._engine_lock = threading.Lock()
        self._scratch_release_quarantine_lock = threading.Lock()
        self._scratch_release_quarantine: Dict[Tuple[str, str], str] = {}
        self._kv_capacity_initialized = False
        self._kv_page_count = 0
        self._kv_capacity_tokens = 0
        self._pipeline = None
        self._stages: List[Tuple[str, Any]] = []
        # PreprocessMixin field names used to read the LLM-owned condition
        # history. Diffusion never appends to that history.
        self.history_input_ids_key = HISTORY_INPUT_IDS_KEY
        self.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
        self.history_input_embs_key = HISTORY_INPUT_EMBS_KEY  # unused
        self._validated_backbone_history_field_map: Dict[str, str] = {}

        # history_info carries logical condition tensors/metadata; kv_cache
        # carries the corresponding LLM-published immutable prefix pages.
        _bound_gp = self._bound_global_param_names()
        _history_binding = self._bound_global_param_name("history_info")
        _kv_binding = self._bound_global_param_name("kv_cache")
        self._has_history_info = _history_binding is not None
        self._has_kv_cache = _kv_binding is not None
        # CFG=2 时 uncond 行是否读取 LLM 发布的前缀 KV slot（cond-prefix）。
        #   False（默认，对齐官方 HunyuanImage-3）：uncond 只算自身 extend、**不读**
        #     cond 前缀 KV（extend_prefix_lens=0），符合"无条件分支不带 cond prompt
        #     信息"的 CFG 语义——官方 cond/uncond 是两个独立 KV 行、互不读取。
        #   True：uncond 也复用 cond 前缀 KV（独立 COW 一份），非官方语义、作可选优化。
        # YAML ``cfg_reuse_prefix`` 覆盖。cond 行恒复用（不受此开关影响）。
        self._cfg_reuse_prefix = bool(
            config.get("cfg_reuse_prefix",
                       backend_params.get("cfg_reuse_prefix", False))
        )
        logger.info(
            "[%s] bound global_parameters=%s has_kv_cache=%s "
            "has_history_info=%s cfg_reuse_prefix=%s",
            type(self).__name__, sorted(_bound_gp), self._has_kv_cache,
            self._has_history_info, self._cfg_reuse_prefix,
        )
        # input_keys 仅当持久化 history 时含 hash 链；否则置空。
        if self._has_history_info:
            self.input_keys = [
                self.history_input_hash_ids_key,
            ]
        else:
            self.input_keys = []

        try:
            self._ensure_pipeline()  # backbone Engine (if any) loaded here
            # The embedded model registers its MM-backed KV layout during
            # pipeline construction.  Capacity is a KV capability, not a
            # history side effect: a kv-only role must enforce the same hard
            # token bound as a role that also persists history_info.
            self._init_kv_capacity()
            # History storage is initialized only when that independent
            # capability is bound.
            if self._has_history_info:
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

        LLM-backbone only: the ckpt is a single HF transformers repo (e.g.
        HunyuanImage-3) with the DiT embedded in the LLM weights and no
        diffusers ``model_index.json`` — so we skip ``load_required_modules``,
        build a minimal scheduler ourselves, and let
        :meth:`_build_backbone_stages` pick the model-specific stage trio.
        ``_use_llm_backbone`` must be set (``generate_image`` /
        ``_maybe_build_llm_backbone`` require the embedded Engine).
        """
        if self._pipeline is not None:
            return self._pipeline
        with self._engine_lock:
            if self._pipeline is not None:
                return self._pipeline

            if not self._use_llm_backbone:
                raise RuntimeError(
                    f"{type(self).__name__} requires the LLM-backbone path: "
                    "configure an ``llm_backbone_params`` block on the "
                    "diffusion role."
                )

            _common.maybe_init_distributed(self.server_args, type(self).__name__)
            _common.set_global_server_args(self.server_args)

            from sglang.multimodal_gen.runtime.models.schedulers.flow_match_pair import (  # noqa: E501
                FlowMatchScheduler,
            )
            scheduler = FlowMatchScheduler(
                num_inference_steps=int(getattr(
                    self.server_args, "num_inference_steps", None,
                ) or 50),
            )
            modules: Dict[str, Any] = {"scheduler": scheduler}

            self._pipeline = _common.PipelineShim(modules, self.server_args)
            _common.finalize_pipeline_config(self.server_args)
            # Must run before _build_backbone_stages so subclasses can pick
            # it up as self.llm_backbone.
            self._maybe_build_llm_backbone()
            self._stages = self._build_backbone_stages(scheduler)
            logger.info(
                "[%s] role pipeline ready (stages=%s)",
                type(self).__name__, [n for (n, _) in self._stages],
            )
        return self._pipeline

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

    def _init_kv_capacity(self) -> int:
        """Resolve the external KV pool and initialize its token capacity.

        The KV and history bindings are intentionally orthogonal.  Keep this
        initialization independent from :meth:`_init_history_storage` so a
        kv-only diffusion role cannot silently skip its capacity check.

        Returns the finalized KV page count, or zero when no external KV pool
        is bound.  The method is idempotent after a successful initialization.
        """
        if self._kv_capacity_initialized:
            return int(self._kv_page_count)

        if self._has_kv_cache:
            kv_page_count = self.memory_manager.get_page_count("kv_cache")
            if (
                isinstance(kv_page_count, bool)
                or not isinstance(kv_page_count, int)
                or kv_page_count <= 0
            ):
                raise RuntimeError(
                    "shared kv_cache must be finalized with a positive page "
                    f"count before diffusion cache initialization; got "
                    f"{kv_page_count!r}"
                )
        else:
            # A history-only role must not query or initialize the independent
            # KV pool.
            kv_page_count = 0
        page_size = self._page_size
        _cp_size = int(getattr(self.server_args, "attn_cp_size", 1) or 1) \
            if hasattr(self, "server_args") else 1
        self._kv_page_count = int(kv_page_count)
        self._kv_capacity_tokens = (
            int(kv_page_count) * int(page_size) * _cp_size
            if self._has_kv_cache else 0
        )
        self._kv_capacity_initialized = True
        logger.info(
            "[DiffusionSglangBackend][capacity-init] kv_page_count=%d "
            "page_size=%d cp_size=%d kv_capacity_tokens=%d",
            kv_page_count, page_size, _cp_size, self._kv_capacity_tokens,
        )
        return int(kv_page_count)

    def _init_history_storage(self) -> None:
        """Register the complete shared history tensor schema."""
        # The constructor initializes the independent KV capability first.
        # Keeping startup ordering explicit avoids a hidden second entry point
        # into KV initialization from history setup.
        kv_page_count = self._kv_page_count
        history_page_count = (
            max(64, kv_page_count * 2) if self._has_kv_cache else 1024
        )
        page_size = self._page_size

        model_config = dict(
            getattr(self.llm_backbone, "model_config", {}) or {}
        )
        hidden_size = int(model_config.get("hidden_size") or 0)
        if hidden_size <= 0:
            raise RuntimeError(
                "history_info requires the LLM-backbone hidden_size"
            )
        raw_emb_dtype = (
            self._llm_backbone_params.get("dtype")
            or model_config.get("dtype")
            or model_config.get("torch_dtype")
            or "bfloat16"
        )
        if isinstance(raw_emb_dtype, torch.dtype):
            emb_dtype = raw_emb_dtype
        else:
            dtype_name = str(raw_emb_dtype).removeprefix("torch.")
            emb_dtype = getattr(torch, dtype_name, None)
            if not isinstance(emb_dtype, torch.dtype):
                raise ValueError(
                    f"invalid history embedding dtype: {raw_emb_dtype!r}"
                )

        # Allocation and model hydration are validated against one immutable
        # declaration before the first storage field is registered.  This
        # prevents a derived adapter from partially allocating history_info
        # and only discovering a misspelled field at request time.
        schema = self._build_persisted_history_schema(
            emb_dtype=emb_dtype,
            hidden_size=hidden_size,
        )
        field_map = self._validate_backbone_history_field_map(schema)
        self._history_schema = schema
        self._validated_backbone_history_field_map = field_map

        # Every role bound to history_info registers the same base group. This
        # makes startup order irrelevant: diffusion can start before LLM
        # without leaving a hash-only layout behind.
        for field_spec in schema.fields:
            sub_name = field_spec.name
            dtype = field_spec.dtype
            post_shape = field_spec.post_shape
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
                raise RuntimeError(
                    "failed to register complete diffusion history schema for "
                    f"history_info[{sub_name!r}]"
                ) from e

    def _build_persisted_history_schema(
        self, *, emb_dtype: torch.dtype, hidden_size: int,
    ) -> PersistedHistorySchema:
        """Build the one authoritative diffusion history row schema."""

        fields = [
            HistoryFieldSpec(HISTORY_INPUT_IDS_KEY, torch.int32, (1,)),
            HistoryFieldSpec(HISTORY_INPUT_HASH_IDS_KEY, torch.int32, (1,)),
            HistoryFieldSpec(
                HISTORY_INPUT_EMBS_KEY, emb_dtype, (int(hidden_size),),
            ),
        ]
        extra_specs = self._HISTORY_EXTRA_STORAGE_SPECS
        if not isinstance(extra_specs, Mapping):
            raise HistorySchemaError(
                "diffusion _HISTORY_EXTRA_STORAGE_SPECS must be a mapping"
            )
        for name, raw_spec in extra_specs.items():
            if not isinstance(raw_spec, (tuple, list)) or len(raw_spec) != 2:
                raise HistorySchemaError(
                    "diffusion history storage specs must be "
                    "(dtype, post_shape) pairs: "
                    f"field={name!r} spec={raw_spec!r}"
                )
            dtype, post_shape = raw_spec
            try:
                normalized_shape = tuple(post_shape)
                fields.append(
                    HistoryFieldSpec(name, dtype, normalized_shape)
                )
            except (TypeError, ValueError) as exc:
                raise HistorySchemaError(
                    "invalid diffusion history storage spec: "
                    f"field={name!r} spec={raw_spec!r}"
                ) from exc
        return PersistedHistorySchema.from_specs(fields)

    def _validate_backbone_history_field_map(
        self, schema: PersistedHistorySchema,
    ) -> Dict[str, str]:
        """Validate and freeze the storage-to-request hydration mapping."""

        raw_field_map = self._backbone_history_field_map()
        if not isinstance(raw_field_map, Mapping):
            raise HistorySchemaError(
                "diffusion _backbone_history_field_map() must return a mapping"
            )
        items = tuple(raw_field_map.items())
        storage_names = tuple(item[0] for item in items)
        request_names = tuple(item[1] for item in items)
        if any(
            not isinstance(name, str) or not name
            for name in (*storage_names, *request_names)
        ):
            raise HistorySchemaError(
                "diffusion backbone history field names must be non-empty strings"
            )
        if len(set(storage_names)) != len(storage_names):
            raise HistorySchemaError(
                "diffusion backbone history map has duplicate storage fields"
            )
        if len(set(request_names)) != len(request_names):
            raise HistorySchemaError(
                "diffusion backbone history map has duplicate request fields"
            )
        missing = sorted(set(storage_names) - set(schema.names))
        if missing:
            raise HistorySchemaError(
                "diffusion backbone history map references fields absent from "
                f"the persisted schema: {missing!r}"
            )
        return dict(items)
    
    # ── KV slot allocation (folded in from the old kv_alloc.py) ─────────

    @staticmethod
    def _alloc_kv_slots(
        memory_manager, *,
        session_id: str, rid: str, page_size: int,
        history_hash_ids: List[int],
        prefix_len: int, extend_len: int,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
        """按**页位置**解析 KV slot：``slots[k]`` = 第 k 页的物理 slot。

        diffusion 的分配远比 LLM 简单（无 decode、
        prefix 要么完整命中要么报错，无 partial/recompute/surplus 语义）：

          1. prefix 段（``[0, prefix_len)``，含末残页）必须**完整命中** kv_cache —
             命中 token 数 < ``prefix_len`` 即抛错（前缀 KV 由上游 LLM prefill role
             按同一 hash 链发布，缺失说明进程重启/协议不一致，不 recompute）。
          2. extend 段（``[prefix_len, prefill_len)``）全是本请求首次写的新页，**不进
             MM 匹配**，由 ``alloc_num`` 直接申请空 slot；``new_pairs`` = 新页
             ``(page_id, slot)``，仅用于核对页位置与 slot 所有权。
          3. prefix 末残页与 extend 首 token 若同页（``prefix_len`` 非页对齐的 straddle
             页）：该页要写 extend 数据、但需含 prefix KV，故 ``last_page_need_copy``
             让 MM COW 一个含前缀 KV 的可写副本（落在 match 段末位），排 ``new_pairs``
             最前（session 位置 = ``prefix_len // ps``）。

        **一次 MM 调用完成 match + alloc**（原来是两次：先 match prefix、再 alloc extend）：
        查询 = prefix 整页 + [prefix 残页]，``alloc_num`` = extend 写页数。extend 不进
        查询使写页数确定，无需两段式反推。

        Returns ``(slots, all_full_paged_hash_ids, new_pairs)``。``all_full_paged_hash_ids``
        = prefix+extend 的整页 page_id（供 slot 规划和诊断）；``new_pairs`` 是本次
        scratch 分配的 ``(page_id, slot)``，其生命周期由 compute ref 管理，不发布为
        可复用前缀。
        """
        ps = page_size
        prefill_len = prefix_len + extend_len
        if len(history_hash_ids) < prefill_len:
            raise ValueError(
                f"history_hash_ids={len(history_hash_ids)} < prefill_len={prefill_len}"
            )

        prefix_full_pages = prefix_len // ps
        prefill_full_pages = prefill_len // ps
        # 整页 page_id：前 prefix_full_pages 是可复用前缀整页，其余是 extend 整页。
        prefix_paged = gen_page_ids(history_hash_ids[: prefix_full_pages * ps], ps)
        extend_paged = gen_page_ids(
            history_hash_ids[prefix_full_pages * ps: prefill_full_pages * ps], ps,
            pre_page_id=prefix_paged[-1] if prefix_paged else None,
        )
        all_full_paged_hash_ids = prefix_paged + extend_paged

        prefix_remainder = history_hash_ids[prefix_full_pages * ps: prefix_len]
        prefix_unpad_page_id = (
            gen_page_id(prefix_paged[-1] if prefix_paged else None, prefix_remainder)
            if prefix_remainder else None
        )

        # One typed intent captures the physical semantics: immutable complete
        # prefix pages, an optional residual-page COW, and fresh extend pages.
        intent = plan_contiguous_pages(
            prefix_paged,
            math.ceil(prefill_len / ps),
            partial_prefix_page_id=prefix_unpad_page_id,
        )
        assignment = memory_manager.allocate_page_intent(
            "kv_cache", intent,
            req_id=rid,
            session_id=session_id,
            blocking=True,
        )
        reuse_slots = list(assignment.read_slots)
        write_slots = list(assignment.writable_slots)

        logger.debug(
            "[DiffusionSglangBackend][KV-MATCH] rid=%s session=%s "
            "prefix_len=%d prefix_full_pages=%d matched=%d "
            "prefix_page_ids=%s match_slots=%s "
            "hash_head=%s hash_tail=%s",
            rid, session_id, prefix_len, prefix_full_pages,
            len(intent.query_page_ids), prefix_paged,
            list(assignment.position_slots),
            history_hash_ids[:4],
            history_hash_ids[max(0, prefix_len - 4):prefix_len],
        )
        if prefix_unpad_page_id is not None:
            logger.debug(
                "[DiffusionSglangBackend][KV-MATCH-REM] rid=%s session=%s "
                "remainder tokens[%d:%d] unpad_page_id=%s cow_slot=%s",
                rid, session_id, prefix_full_pages * ps, prefix_len,
                prefix_unpad_page_id, assignment.cow_slot,
            )

        # ── 写页拼装 + new_pairs（升序 session 位置）──
        # 写页序列 = [straddle 残页 COW 副本（若有）] + extend 新 slot。COW 副本落在
        # match 段，extend 空 slot 在 private_slots。
        new_pairs: List[Tuple[int, int]] = []
        # 位置 k（从 prefix_full_pages 起）的 page_id：整页取 all_full 对应项，末残页取
        # unpad page_id（gen_page_id 逐页链式推导，天然覆盖两种情况）。
        for i, slot in enumerate(write_slots):
            page_pos = prefix_full_pages + i  # session 页索引
            start = page_pos * ps
            end = min(start + ps, prefill_len)
            chunk = history_hash_ids[start:end]
            pre = (all_full_paged_hash_ids[page_pos - 1]
                   if page_pos > 0 else None)
            pid = gen_page_id(pre, chunk)
            new_pairs.append((pid, slot))

        slots = reuse_slots + write_slots
        logger.debug(
            "[DiffusionSglangBackend][KV-ALLOC] rid=%s session=%s slots=%s "
            "reuse=%d write=%d new_pairs(page_id,slot)=%s",
            rid, session_id, slots, len(reuse_slots), len(write_slots),
            new_pairs,
        )
        return slots, all_full_paged_hash_ids, new_pairs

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

        当本 Role 未绑定 kv_cache（``_has_kv_cache`` 为 False）时，改为
        生成 **session + 当前时间** 相关的伪 input_id：把一个随每次调用变化的
        salt 混进每个 id。这样 page_id 每次都不同，``_match_by_step`` 永远 MISS
        → 永不复用前缀 KV，天然退化为单发。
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
        base_ids = [ord(c) & 0x7FFFFFFF for c in full_text]

        if self._has_kv_cache:
            # 启用 KV：用真实内容 id，同 prompt 命中同 page → 跨请求/跨 role KV 复用。
            # Cap each id to int32 range (history_input_hash_ids is int32).
            return base_ids

        # 无 KV 复用：混入 session + 时间 salt，保证 page_id 永不命中。
        sid = ""
        if isinstance(request, dict):
            meta = request.get("meta")
            if isinstance(meta, dict):
                sid = str(meta.get("session_id", "") or "")
            if not sid:
                sid = str(request.get("session_id", "") or "")
        salt = int.from_bytes(
            hashlib.blake2b(
                f"{sid}|{time.time_ns()}".encode("utf-8"), digest_size=8,
            ).digest(),
            "big",
        ) & 0x7FFFFFFF
        # 每个 id 与 salt 异或；空 prompt 时也至少产出一个 salt token，
        # 使 page_id 链非空且唯一。
        if not base_ids:
            return [salt]
        return [((i ^ salt) & 0x7FFFFFFF) for i in base_ids]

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
        ``vae_latents`` / pre-computed ``prompt_embs`` (and the CFG=2
        uncond-emb concat).

        ``norm`` is the normalised input_params dict; ``ids_raw`` is the
        list-of-rows token ids (len 1 or 2 = cfg_factor); mutate
        ``ext_kwargs`` in place.
        """
        return None

    def _backbone_history_field_map(self) -> Mapping[str, str]:
        """Map persisted ``history_info`` tensors to model request fields.

        The generic diffusion backend only needs the history hash chain for KV
        slot planning. MoT subclasses override this mapping when locally
        prefilled CFG branches also need the immutable condition IDs,
        embeddings, or model-specific token axes.
        """

        return {}

    @staticmethod
    def _coalesce_history_tensor(value: Any, *, field_name: str) -> torch.Tensor:
        """Join the page views returned by ``get_global_params``."""

        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (list, tuple)):
            if not value:
                return torch.empty(0)
            if all(isinstance(part, torch.Tensor) for part in value):
                return torch.cat(list(value), dim=0)
            return torch.as_tensor(value)
        raise TypeError(
            f"history_info[{field_name!r}] returned {type(value).__name__}, "
            "expected a tensor or page-view list"
        )

    @staticmethod
    def _read_history_snapshot(
        memory_manager, *, session_id: str, rid: str, end_len: int,
        fields: Sequence[str], tolist: bool = False,
    ) -> HistorySnapshot:
        """Resolve and read one exact session-addressed history snapshot."""

        plan: HistorySessionPlan = memory_manager.get_history_plan_strict(
            session_id, start_len=0, end_len=end_len,
        )
        plan.require_end(end_len)
        return memory_manager.read_history_snapshot(
            plan,
            fields,
            req_id=rid,
            tolist=tolist,
        )

    def _hydrate_backbone_history_inputs(
        self, *, norm: Dict[str, Any], session_id: str, rid: str,
        prefix_len: int,
    ) -> None:
        """Load one authoritative condition snapshot from ``history_info``.

        This removes duplicate graph edges carrying the same joined tensors
        from preprocess to both LLM and diffusion. The LLM publishes the
        immutable prefix KV; model-specific diffusion stages read only the
        logical inputs needed to construct their independent CFG rows.
        """

        # Production startup freezes this map against ``_history_schema``.
        # Request handling only consumes that validated declaration.
        field_map = self._validated_backbone_history_field_map
        if not field_map:
            return
        if not self._has_history_info or prefix_len <= 0:
            raise RuntimeError(
                f"{type(self).__name__} requires a non-empty history_info "
                "condition prefix"
            )
        history_names = list(field_map)
        snapshot = self._read_history_snapshot(
            self.memory_manager,
            session_id=session_id,
            rid=rid,
            end_len=prefix_len,
            fields=history_names,
        )
        for history_name, request_name in field_map.items():
            tensor = self._coalesce_history_tensor(
                snapshot.field(history_name), field_name=history_name,
            )
            norm[request_name] = tensor
        norm["history_extra_metadata"] = dict(snapshot.extra_metadata)
        self._postprocess_backbone_history_inputs(norm)

    def _postprocess_backbone_history_inputs(
        self, norm: Dict[str, Any]
    ) -> None:
        """Hook for derived condition fields such as embedding masks."""

        return None

    def _collect_kv_branch_specs(
        self, norm: Dict[str, Any], *, session_id: str, rid: str,
    ) -> Optional[List["KVBranchSpec | Mapping[str, Any]"]]:
        """Parse an optional generic N-branch prefix plan from role inputs.

        Model subclasses only need to emit ``kv_branches`` (or a
        ``kv_branch_plan`` mapping containing ``branches``) from their normal
        ``generate`` path.  No model-specific cache-export object is involved:
        each item is small session/hash metadata that resolves pages already
        published in ``global_parameters['kv_cache']``.
        """
        raw = norm.get("kv_branches")
        if raw is None:
            raw = norm.get("kv_branch_plan")
        if raw is None:
            return None
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception as exc:
                raise ValueError("kv_branch_plan is not valid JSON") from exc
        if isinstance(raw, Mapping):
            raw = raw.get("branches")
        if not isinstance(raw, (list, tuple)):
            raise TypeError(
                "kv_branch_plan must be a list or {'branches': [...]}, got "
                f"{type(raw).__name__}"
            )
        # Validation and scratch-owner derivation happen exactly once at the
        # slot-planner boundary.  Collectors only decode the request envelope.
        return list(raw)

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
        raw_uncond_full = input_params.get("uncond_full_input_ids")
        if isinstance(raw_uncond_full, str):
            raw_uncond_full = json.loads(raw_uncond_full)
        if isinstance(raw_uncond_full, torch.Tensor):
            raw_uncond_full = raw_uncond_full.detach().cpu().tolist()
        if (isinstance(raw_uncond_full, (list, tuple))
                and raw_uncond_full):
            if isinstance(raw_uncond_full[0], (list, tuple)):
                raw_uncond_full = raw_uncond_full[0]
            req.extra["uncond_full_input_ids"] = torch.tensor(
                list(raw_uncond_full), dtype=torch.int32, device=run_device
            )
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
        # Optional per-cond-image spatial grids (HunyuanImage-3 TI2I recompute
        # path). ``vae_spatial_shapes`` / ``vit_spatial_shapes`` are (N_img, 2)
        # int32 tensors giving each cond image's (token_h, token_w). The model's
        # DiT position builder uses them to lay a 2-D mRoPE grid over the cond
        # image's <img> tokens (matching HF ``build_2d_rope``) instead of the
        # 1-D text fallback. Absent for text-only / non-Hunyuan models — the
        # loop simply skips. Framework per-frame fan-out may deliver these as a
        # list of (1,2) tensors (one per image); keep whatever arrives and let
        # the model normalise.
        for k in ("vae_spatial_shapes", "vit_spatial_shapes"):
            v = input_params.get(k)
            if v is None:
                continue
            if isinstance(v, torch.Tensor) and v.numel() > 0:
                req.extra[k] = v.to(device=run_device, non_blocking=True)
            elif isinstance(v, list) and len(v) > 0:
                v = [
                    t.to(device=run_device, non_blocking=True)
                    for t in v
                    if isinstance(t, torch.Tensor) and t.numel() > 0
                ]
                if v:
                    req.extra[k] = v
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
        prompt_embs = input_params.get("prompt_embs")
        _ignore_external = os.environ.get("OMNI_FLOW_HUNYUAN3_IGNORE_EXTERNAL_EMB") == "1"
        if isinstance(prompt_embs, torch.Tensor) and not _ignore_external:
            req.extra["input_embeds"] = prompt_embs.to(device=run_device, non_blocking=True)
        elif _ignore_external and isinstance(prompt_embs, torch.Tensor):
            logger.info(
                "[_attach_extra_request_data] OMNI_FLOW_HUNYUAN3_IGNORE_EXTERNAL_EMB=1 "
                "→ dropping incoming prompt_embs (shape=%s); backbone will re-lookup "
                "from input_ids", list(prompt_embs.shape),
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

    # ── shared prefix bookkeeping ──────────────────────────────────────

    @staticmethod
    def _synth_extend_hashes(
        session_id: str, base_offset: int, extend_len: int,
    ) -> List[int]:
        """Synthesize deterministic request-local hashes for scratch rows."""
        seed = int.from_bytes(
            hashlib.blake2b(
                f"diffusion-extend|{session_id}".encode("utf-8"), digest_size=8,
            ).digest(),
            "big",
        )
        return [
            (seed ^ (base_offset + i + 1)) & 0x7FFFFFFF
            for i in range(extend_len)
        ]

    def _resolve_prefix_alloc_validate(
        self, memory_manager, *,
        session_id: str, rid: str, page_size: int,
        base_offset: int, extend_len: int,
        input_ids: Optional[List[int]] = None,
        prefix_hash_ids: Optional[Sequence[int]] = None,
    ) -> PrefixAlloc:
        """Resolve the per-session hash chain, allocate KV slots, enforce the
        invariant that every declared immutable prefix must fully match.

        ``base_offset`` = 前缀长度（由上游 LLM prefill 发布、diffusion 只复用不重算）；
        ``extend_len`` = 本轮 diffusion 新生成、需要新申请 slot 的 token 数。二者
        **不相交**：``[0, base_offset)`` 是 LLM 前缀，``[base_offset, base_offset+
        extend_len)`` 是 diffusion 的 extend。

        hash 链构造（对齐 LLM ``_resolve_hash_plan`` 的 page_id 算法，使跨 role 复用
        真正命中）：
          - **prefix** ``[0, base_offset)``：从 MM ``history_info`` 读
            ``history_input_hash_ids``（``end_len=base_offset``）——这正是 LLM prefill
            侧写入并据以 publish KV 的同一条链，故 diffusion 算出的 page_id 逐页命中。
            读到的 token 数 < ``base_offset`` 即 raise（condition KV 不在 diffusion 重算）。
          - **extend** ``[base_offset, prefill_len)``：dynamic denoise rows use
            deterministic hashes only to obtain isolated scratch slots. They
            are not published or appended to history.
        """
        prefill_len = base_offset + extend_len

        prefix_hashes, prefix_source = self._resolve_prefix_hashes(
            memory_manager,
            session_id=session_id,
            rid=rid,
            prefix_len=base_offset,
            input_ids=input_ids,
            prefix_hash_ids=prefix_hash_ids,
        )

        # extend：diffusion 新生成段，确定性合成 hash（session 种子 ^ 绝对位置+1）。
        # 与 prefix 拼成完整 [0, prefill_len) 链供 _alloc_kv_slots 算 page_id。
        extend_hashes = self._synth_extend_hashes(
            session_id, base_offset, extend_len)
        history_hash_ids = prefix_hashes + extend_hashes

        logger.info(
            "[DiffusionSglangBackend] resolve_prefix rid=%s session=%s "
            "base_offset=%d extend_len=%d prefill_len=%d prefix_src=%s "
            "prefix_hash_head=%s extend_hash_head=%s",
            rid, session_id, base_offset, extend_len, prefill_len,
            prefix_source,
            prefix_hashes[:2], extend_hashes[:2],
        )

        # _alloc_kv_slots：prefix 完整匹配（缺失 raise）+ 只分配 extend 新页。
        slots, page_ids, new_pairs = self._alloc_kv_slots(
            memory_manager,
            session_id=session_id, rid=rid, page_size=page_size,
            history_hash_ids=history_hash_ids,
            prefix_len=base_offset, extend_len=extend_len,
        )

        return PrefixAlloc(
            slots=slots,
            page_ids=page_ids,
            new_pairs=new_pairs,
            history_hash_ids=history_hash_ids,
            base_offset=base_offset,
            extend_len=extend_len,
        )

    def _resolve_prefix_hashes(
        self, memory_manager, *, session_id: str, rid: str,
        prefix_len: int, input_ids: Optional[List[int]] = None,
        prefix_hash_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], str]:
        """Return the authoritative token-hash chain for an immutable prefix."""
        if prefix_hash_ids is not None:
            hashes = [int(item) for item in prefix_hash_ids]
            source = "explicit"
        elif self._has_history_info:
            snapshot = (
                self._read_history_snapshot(
                    memory_manager,
                    session_id=session_id,
                    rid=rid,
                    end_len=prefix_len,
                    fields=(self.history_input_hash_ids_key,),
                    tolist=True,
                )
                if prefix_len > 0 else None
            )
            hashes = (
                snapshot.field(self.history_input_hash_ids_key)
                if snapshot is not None else []
            )
            source = "history_info"
        else:
            hashes = list(input_ids or [])
            source = "input_ids"

        if len(hashes) < prefix_len:
            raise RuntimeError(
                "[DiffusionSglangBackend] immutable prefix hash chain is "
                f"incomplete: source={source} actual_len={len(hashes)} < "
                f"prefix_len={prefix_len} (rid={rid} session={session_id}). "
                "Diffusion does not recompute condition KV."
            )
        return list(hashes[:prefix_len]), source

    @staticmethod
    def _page_slots_to_token_locs(
        page_slots: Sequence[int], *, token_count: int, page_size: int,
        device, context: str,
    ) -> "torch.Tensor":
        """Expand physical page slots into token-level cache locations."""
        token_count = int(token_count)
        if token_count < 0:
            raise ValueError(f"{context}: negative token_count={token_count}")
        required_pages = math.ceil(token_count / page_size) if token_count else 0
        if len(page_slots) < required_pages:
            raise RuntimeError(
                f"{context}: slot under-allocation: need {required_pages} pages "
                f"for {token_count} tokens, got {len(page_slots)}"
            )
        token_locs = torch.empty(
            token_count, dtype=torch.int32, device=device,
        )
        for pos in range(token_count):
            token_locs[pos] = (
                int(page_slots[pos // page_size]) * page_size
                + (pos % page_size)
            )
        return token_locs

    def _alloc_branch_scratch_row(
        self, *, session_id: str, scratch_rid: str,
        extend_len: int, page_size: int, device,
    ) -> "torch.Tensor":
        """Allocate one branch's prefix-free denoise-query scratch row."""
        page_count = math.ceil(int(extend_len) / page_size)
        intent = PageAllocationIntent(private_pages=page_count)
        assignment = self.memory_manager.allocate_page_intent(
            "kv_cache", intent,
            req_id=scratch_rid,
            session_id=session_id,
            blocking=True,
        )
        return self._page_slots_to_token_locs(
            assignment.private_slots,
            token_count=int(extend_len), page_size=page_size,
            device=device,
            context=(
                "[DiffusionSglangBackend] branch scratch "
                f"rid={scratch_rid} session={session_id}"
            ),
        )

    def _alloc_branch_prefix_and_scratch(
        self, *, session_id: str, scratch_rid: str,
        prefix_len: int, extend_len: int, page_size: int, device,
        prefix_hash_ids: Optional[Sequence[int]] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Map a read-only prefix and an independent writable query row.

        A non-page-aligned prefix and its query are logically contiguous but
        do not need to share a physical page.  Keeping the canonical residual
        prefix page read-only avoids the COW residual being used as both the
        condition source and the denoise write target.
        """
        prefix_hashes, _prefix_source = self._resolve_prefix_hashes(
            self.memory_manager,
            session_id=session_id,
            rid=scratch_rid,
            prefix_len=prefix_len,
            prefix_hash_ids=prefix_hash_ids,
        )
        full_page_count = prefix_len // page_size
        prefix_page_ids = gen_page_ids(
            prefix_hashes[:full_page_count * page_size], page_size,
        )
        remainder = prefix_hashes[full_page_count * page_size:]
        if remainder:
            prefix_page_ids.append(gen_page_id(
                prefix_page_ids[-1] if prefix_page_ids else None,
                remainder,
            ))

        scratch_page_count = math.ceil(extend_len / page_size)
        # Prefix and query occupy independent logical rows: canonical prefix
        # pages are read-only while every branch receives private scratch.
        intent = PageAllocationIntent(
            read_page_ids=tuple(prefix_page_ids),
            private_pages=scratch_page_count,
        )
        assignment = self.memory_manager.allocate_page_intent(
            "kv_cache", intent,
            req_id=scratch_rid,
            session_id=session_id,
            blocking=True,
        )

        prefix_locs = self._page_slots_to_token_locs(
            assignment.read_slots,
            token_count=prefix_len,
            page_size=page_size,
            device=device,
            context=(
                "[DiffusionSglangBackend] immutable branch prefix "
                f"rid={scratch_rid} session={session_id}"
            ),
        )
        scratch_locs = self._page_slots_to_token_locs(
            assignment.private_slots,
            token_count=extend_len,
            page_size=page_size,
            device=device,
            context=(
                "[DiffusionSglangBackend] branch query scratch "
                f"rid={scratch_rid} session={session_id}"
            ),
        )
        return prefix_locs, scratch_locs

    @staticmethod
    def _normalize_kv_branches(
        branches: Sequence["KVBranchSpec | Mapping[str, Any]"], *,
        default_session_id: str, parent_rid: str,
    ) -> List[KVBranchSpec]:
        if not branches:
            raise ValueError("KV branch plan must contain at least one branch")
        if not parent_rid:
            raise ValueError("KV branch plan requires a non-empty parent rid")
        normalized = []
        for index, value in enumerate(branches):
            if isinstance(value, KVBranchSpec):
                branch = value
            elif isinstance(value, Mapping):
                supported = {
                    "name", "prefix_len", "session_id", "prefix_hash_ids",
                }
                unknown = set(value) - supported
                if unknown:
                    raise ValueError(
                        "unsupported KV branch fields: "
                        f"{sorted(map(str, unknown))}; supported="
                        f"{sorted(supported)}"
                    )
                hashes = value.get("prefix_hash_ids")
                if isinstance(hashes, torch.Tensor):
                    hashes = hashes.detach().cpu().reshape(-1).tolist()
                branch = KVBranchSpec(
                    name=str(value.get("name") or "").strip(),
                    prefix_len=int(value.get("prefix_len", 0) or 0),
                    session_id=str(value.get("session_id") or default_session_id),
                    prefix_hash_ids=(tuple(map(int, hashes))
                                     if hashes is not None else None),
                )
            else:
                raise TypeError(
                    "KV branch must be KVBranchSpec or mapping, got "
                    f"{type(value).__name__}"
                )
            if not branch.name or branch.prefix_len < 0 or not branch.session_id:
                raise ValueError(f"invalid KV branch: {branch}")
            if branch.session_id != default_session_id:
                raise ValueError(
                    "cross-session KV branches require an explicit lifecycle "
                    "lease protocol and are not supported: "
                    f"branch={branch.name!r} session={branch.session_id!r} "
                    f"parent_session={default_session_id!r}"
                )
            # Never trust/forward a caller-provided scratch_rid.  MM tracks
            # compute refs in a Set[str]; allowing two in-flight requests to
            # choose the same id lets one request's release drop the other's
            # eviction guard.  The index makes the owner unique even when a
            # branch name contains delimiters or shares a prefix.
            scratch_rid = (
                f"{parent_rid}-kv-branch-{index}-{branch.name}"
            )
            if scratch_rid == parent_rid:
                raise AssertionError("derived branch scratch rid equals parent rid")
            normalized.append(KVBranchSpec(
                branch.name, int(branch.prefix_len), branch.session_id,
                branch.prefix_hash_ids, scratch_rid,
            ))
        names = [branch.name for branch in normalized]
        if len(set(names)) != len(names):
            raise ValueError(f"KV branch names must be unique, got {names}")
        scratch_rids = [str(branch.scratch_rid) for branch in normalized]
        if len(set(scratch_rids)) != len(scratch_rids):
            raise ValueError(
                f"KV branch scratch_rids must be unique, got {scratch_rids}"
            )
        return normalized

    def _build_n_branch_slot_plan(
        self, *, rid: str, branches: Sequence[KVBranchSpec],
        extend_lens: Sequence[int], device, page_size: int,
    ) -> SlotPlan:
        """Build independent logical KV rows in one shared physical pool.

        This is the BAGEL/Lance-style path.  Every row resolves its own
        prefix hash chain/session, then receives private scratch locations for
        the dynamic denoise query.  The returned tensors are flattened in row
        order, exactly matching ``ForwardSpec``'s existing contract.

        Branch query K/V is scratch-only and is never exposed through the
        legacy ``prefix_alloc`` publication slot; ``scratch_refs`` owns cleanup.
        """
        ps = int(page_size)
        branch_specs = list(branches)
        row_extend_lens = list(extend_lens)

        # Without the global KV pool there is nowhere to resolve a resident
        # branch prefix.  Prefix-free rows retain the engine-private arange
        # layout used by the legacy path.
        if not self._has_kv_cache:
            nonzero = [
                branch.name for branch in branch_specs if branch.prefix_len > 0
            ]
            if nonzero:
                raise RuntimeError(
                    "N-branch resident prefixes require a bound kv_cache; "
                    f"branches with prefixes={nonzero}"
                )
            total = sum(row_extend_lens)
            return SlotPlan(
                seq_lens=list(row_extend_lens),
                extend_prefix_lens=[0] * len(branch_specs),
                extend_seq_lens=list(row_extend_lens),
                slot_ids=torch.arange(total, dtype=torch.int32, device=device),
                req_pool_indices=list(range(len(branch_specs))),
                prefix_slot_ids=None,
                prefix_alloc=None,
                branch_names=[branch.name for branch in branch_specs],
            )

        prefix_parts: List[torch.Tensor] = []
        extend_parts: List[torch.Tensor] = []
        scratch_refs: List[Tuple[str, str]] = []
        try:
            for branch, extend_len in zip(branch_specs, row_extend_lens):
                scratch_rid = str(branch.scratch_rid)
                # Record before allocation so an MM call that partially
                # succeeds and then raises can still be cleaned up.
                scratch_refs.append((scratch_rid, branch.session_id))
                if branch.prefix_len > 0:
                    prefix_locs, scratch_locs = (
                        self._alloc_branch_prefix_and_scratch(
                            session_id=branch.session_id,
                            scratch_rid=scratch_rid,
                            page_size=ps,
                            prefix_len=branch.prefix_len,
                            extend_len=extend_len,
                            prefix_hash_ids=branch.prefix_hash_ids,
                            device=device,
                        )
                    )
                    prefix_parts.append(prefix_locs)
                    extend_parts.append(scratch_locs)
                else:
                    extend_parts.append(self._alloc_branch_scratch_row(
                        session_id=branch.session_id,
                        scratch_rid=scratch_rid,
                        extend_len=extend_len,
                        page_size=ps,
                        device=device,
                    ))
            # Tensor assembly can itself fail (for example device OOM).  Keep
            # it inside the pre-SlotPlan ownership transaction as well.
            prefix_slot_ids = (
                torch.cat(prefix_parts) if prefix_parts else None
            )
            slot_ids = torch.cat(extend_parts)
            prefix_lens = [branch.prefix_len for branch in branch_specs]
            seq_lens = [
                prefix_len + extend_len
                for prefix_len, extend_len in zip(prefix_lens, row_extend_lens)
            ]
            logger.info(
                "[DiffusionSglangBackend] slot_plan n-branch rid=%s "
                "branches=%s prefix_lens=%s extend_lens=%s scratch_refs=%s",
                rid, [branch.name for branch in branch_specs], prefix_lens,
                row_extend_lens, scratch_refs,
            )
            return SlotPlan(
                seq_lens=seq_lens,
                extend_prefix_lens=prefix_lens,
                extend_seq_lens=row_extend_lens,
                slot_ids=slot_ids,
                req_pool_indices=list(range(len(branch_specs))),
                prefix_slot_ids=prefix_slot_ids,
                # N-branch query K/V is scratch-only.  Upstream LLM generate
                # owns and publishes each immutable prefix.
                prefix_alloc=None,
                branch_names=[branch.name for branch in branch_specs],
                scratch_refs=scratch_refs,
            )
        except BaseException as primary_error:
            # No SlotPlan exists yet, so the outer request cleanup cannot see
            # these owners. Allocation and tensor assembly share one rollback
            # transaction and preserve the original failure.
            self._release_scratch_refs_preserving_primary(
                list(reversed(scratch_refs)),
                reason="n-branch-build-failed",
                primary_error=primary_error,
            )
            raise

    def _enforce_slot_plan_capacity(
        self, *, session_id: str, rid: str, page_size: int,
        demand_pages: int, layout: str,
    ) -> None:
        """Reject a slot layout whose aggregate physical demand cannot fit."""

        capacity_tokens = int(self._kv_capacity_tokens or 0)
        if capacity_tokens <= 0:
            return
        demand_tokens = int(demand_pages) * int(page_size)
        logger.info(
            "[DiffusionSglangBackend][slot-capacity-check] rid=%s "
            "session=%s layout=%s demand_pages=%d demand_tokens=%d "
            "kv_capacity_tokens=%d",
            rid, session_id, layout, demand_pages, demand_tokens,
            capacity_tokens,
        )
        if demand_tokens > capacity_tokens:
            raise ValueError(
                "[DiffusionSglangBackend] aggregate KV slot demand exceeds "
                f"capacity: layout={layout} demand_pages={demand_pages} "
                f"demand_tokens={demand_tokens} > "
                f"capacity_tokens={capacity_tokens}"
            )

    @staticmethod
    def _contiguous_row_demand_pages(
        *, prefix_len: int, extend_len: int, page_size: int,
    ) -> int:
        """Conservative physical footprint of one legacy contiguous row.

        A residual immutable prefix page remains resident while its writable
        straddle position uses a private COW page, hence the extra page beyond
        the row's position count.
        """

        prefix_len = max(0, int(prefix_len))
        extend_len = max(0, int(extend_len))
        position_pages = math.ceil((prefix_len + extend_len) / page_size)
        residual_cow_pages = int(bool(prefix_len % page_size))
        return position_pages + residual_cow_pages

    def _build_slot_plan(
        self, *, session_id: str, rid: str, base_offset: int = 0,
        n_tokens_per_row: Optional[int] = None,
        cfg_factor: Optional[int] = None,
        n_total: Optional[int] = None,
        device=None, page_size: Optional[int] = None,
        input_ids: Optional[List[int]] = None,
        branches: Optional[
            Sequence["KVBranchSpec | Mapping[str, Any]"]
        ] = None,
        extend_lens: Optional[Sequence[int]] = None,
    ) -> SlotPlan:
        """Construct the per-forward KV-slot layout for the denoise stage.

        This is the single home for ALL slot management on the LLM-backbone
        path — the model-specific denoise stage only reports its token counts
        (``n_tokens_per_row`` / ``cfg_factor`` / ``n_total``) and consumes the
        returned :class:`SlotPlan`. Two regimes, chosen automatically:

        * **Recompute (no resident prefix)** — taken when KV reuse is disabled
        or ``base_offset==0``. 未绑定 kv_cache 时保留 legacy 私有布局
        ``slot_ids=arange(n_total)``；绑定 kv_cache 时改为向 MM
        申请 scratch 页——裸 arange 会物理占住池内前 N 页（可能正是上游
        LLM 已发布的内容寻址页），denoise 覆写后跨请求串线。两种布局都是
        ``extend_prefix_lens=0`` / ``prefix_slot_ids=None``（worker 不动
        ``req_to_token``）/ ``prefix_alloc=None``（scratch 不 publish）。

        * **Frozen-prefix reuse** — ``base_offset>0`` for CFG=1 or CFG=2,
          including bidirectional attention inside the dynamic image block.
          Runs the shared MM allocation and full-prefix validation
          (:meth:`_resolve_prefix_alloc_validate`), expands page→token
          (allocator maps page ``p`` → token loc ``p*page_size + offset``),
          and splits into resident ``prefix_slot_ids`` + the extend
          ``slot_ids`` the denoise loop overwrites in place each step. The
          ``prefix_alloc`` only records the allocation used to build the rows.
        """
        if device is None:
            raise ValueError("slot plan requires a torch device")
        ps = int(page_size if page_size is not None else self._page_size)
        if branches is not None:
            branch_count = len(branches)
            if extend_lens is None:
                if n_tokens_per_row is None:
                    raise ValueError(
                        "N-branch slot plan requires extend_lens or "
                        "n_tokens_per_row"
                    )
                extend_lens = [int(n_tokens_per_row)] * branch_count
            if cfg_factor is not None and int(cfg_factor) != branch_count:
                raise ValueError(
                    "N-branch cfg_factor mismatch: "
                    f"cfg_factor={cfg_factor} branches={branch_count}"
                )
            row_extend_lens = [int(value) for value in extend_lens]
            derived_total = sum(row_extend_lens)
            if n_total is not None and int(n_total) != derived_total:
                raise ValueError(
                    "N-branch n_total mismatch: "
                    f"n_total={n_total} derived={derived_total}"
                )
            normalized_branches = self._normalize_kv_branches(
                branches,
                default_session_id=session_id,
                parent_rid=rid,
            )
            if len(row_extend_lens) != len(normalized_branches):
                raise ValueError(
                    "N-branch extend length count mismatch: "
                    f"branches={len(normalized_branches)} "
                    f"extend_lens={len(row_extend_lens)}"
                )
            if any(value <= 0 for value in row_extend_lens):
                raise ValueError(
                    "N-branch extend_lens must all be positive, got "
                    f"{row_extend_lens}"
                )
            # Prefix and query scratch are deliberately independent rows in
            # the physical pool.  Round each component separately, then sum
            # every simultaneously-live branch without assuming cross-branch
            # content sharing.
            branch_demand_pages = [
                math.ceil(branch.prefix_len / ps)
                + math.ceil(extend_len / ps)
                for branch, extend_len in zip(
                    normalized_branches, row_extend_lens,
                )
            ]
            self._enforce_slot_plan_capacity(
                session_id=session_id,
                rid=rid,
                page_size=ps,
                demand_pages=sum(branch_demand_pages),
                layout=(
                    "n-branch["
                    + ",".join(
                        f"{branch.name}:{pages}p"
                        for branch, pages in zip(
                            normalized_branches, branch_demand_pages,
                        )
                    )
                    + "]"
                ),
            )
            return self._build_n_branch_slot_plan(
                rid=rid,
                branches=normalized_branches,
                extend_lens=row_extend_lens,
                device=device,
                page_size=ps,
            )

        if n_tokens_per_row is None or cfg_factor is None or n_total is None:
            raise ValueError(
                "legacy slot plan requires n_tokens_per_row, cfg_factor, and "
                "n_total"
            )
        n_tokens_per_row = int(n_tokens_per_row)
        cfg_factor = int(cfg_factor)
        n_total = int(n_total)
        if cfg_factor not in (1, 2):
            raise ValueError(
                f"legacy slot plan supports cfg_factor 1 or 2, got "
                f"{cfg_factor}; pass branches=... for N-branch layouts"
            )
        if n_total != n_tokens_per_row * cfg_factor:
            raise ValueError(
                "legacy slot plan n_total mismatch: "
                f"n_total={n_total} expected="
                f"{n_tokens_per_row * cfg_factor}"
            )
        if base_offset <= 0:
            demand_pages = math.ceil(max(0, n_total) / ps)
            capacity_layout = f"legacy-recompute-cfg{cfg_factor}"
        else:
            cfg_reuse_prefix = bool(getattr(
                self, "_cfg_reuse_prefix", False,
            ))
            cond_pages = self._contiguous_row_demand_pages(
                prefix_len=base_offset,
                extend_len=n_tokens_per_row,
                page_size=ps,
            )
            if cfg_factor == 1:
                demand_pages = cond_pages
            elif cfg_reuse_prefix:
                demand_pages = cond_pages * 2
            else:
                demand_pages = (
                    cond_pages + math.ceil(n_tokens_per_row / ps)
                )
            capacity_layout = (
                f"legacy-prefix-cfg{cfg_factor}-"
                f"reuse{int(cfg_reuse_prefix)}"
            )
        self._enforce_slot_plan_capacity(
            session_id=session_id,
            rid=rid,
            page_size=ps,
            demand_pages=demand_pages,
            layout=capacity_layout,
        )

        # recompute-from-scratch：仅在未绑定 KV cache 或没有上游前缀时触发。
        # DiT 当前 extend span 可以是双向 attention；resident LLM prefix 在本次
        # forward 中不产生 query，只作为 frozen、read-only K/V 被 image tokens
        # 读取，因此不会被 noisy latent 反向修改，可以跨 denoise step 复用。
        # 注意：cfg_factor!=1（经典 CFG=2）**不再**无条件走此路——见下方 mixed 分支。
        if not self._has_kv_cache:
            # 未绑定 kv_cache：引擎私有 KV 池、非 MM 共享，保留 arange 布局。
            # history_info 若独立开启，仍构造纯 history bookkeeping plan；它没有
            # KV slot/page；仅保留本次 forward 的 history bookkeeping。
            history_alloc = None
            if self._has_history_info:
                prefix_hashes, _source = self._resolve_prefix_hashes(
                    self.memory_manager,
                    session_id=session_id,
                    rid=rid,
                    prefix_len=base_offset,
                )
                history_hash_ids = prefix_hashes + self._synth_extend_hashes(
                    session_id, base_offset, n_tokens_per_row
                )
                history_alloc = PrefixAlloc(
                    slots=[], page_ids=[], new_pairs=[],
                    history_hash_ids=history_hash_ids,
                    base_offset=base_offset,
                    extend_len=n_tokens_per_row,
                )
            return SlotPlan(
                seq_lens=[n_tokens_per_row] * cfg_factor,
                extend_prefix_lens=[0] * cfg_factor,
                extend_seq_lens=[n_tokens_per_row] * cfg_factor,
                slot_ids=torch.arange(n_total, dtype=torch.int32, device=device),
                req_pool_indices=list(range(cfg_factor)),
                prefix_slot_ids=None,
                prefix_alloc=history_alloc,
            )

        if base_offset <= 0:
            # MM 单点接管 slot 生命周期：recompute 的物理页同样必须向 MM 申请，
            # 禁止 arange 裸写共享 kv_cache 池。裸写占住 [0, n_pages) 物理页——
            # 那里可能正是上游 LLM 已发布的内容寻址页（本 role 按设计对上游页
            # 只读！），denoise 多步覆写后 page_id→slot 映射仍在、物理内容却已
            # 被本请求的 scratch K/V 冲掉 → 后续请求 match "命中"读到错内容
            # （跨请求串线根因：ti2i→ti2i→t2i→ti2i 序列中 t2i 触发）。
            #
            # scratch 语义不变：不 publish、不 persist（DiT KV 跨 timestep 反复
            # 覆写、非权威缓存）；主 rid 的 compute ref 由框架在 interface 收尾
            # release_tmp_cache 统一释放，orphan 页自动回池。
            page_cnt = math.ceil(n_total / ps)
            assignment = self.memory_manager.allocate_page_intent(
                "kv_cache",
                PageAllocationIntent(private_pages=page_cnt),
                req_id=rid,
                session_id=session_id,
                blocking=True,
            )
            page_slots = list(assignment.private_slots)
            token_locs = self._page_slots_to_token_locs(
                page_slots,
                token_count=n_total,
                page_size=ps,
                device=device,
                context=(
                    "[DiffusionSglangBackend] recompute scratch "
                    f"rid={rid} session={session_id}"
                ),
            )
            logger.info(
                "[DiffusionSglangBackend] slot_plan recompute(mm-scratch) "
                "rid=%s session=%s n_total=%d n_pages=%d",
                rid, session_id, n_total, page_cnt,
            )
            return SlotPlan(
                seq_lens=[n_tokens_per_row] * cfg_factor,
                extend_prefix_lens=[0] * cfg_factor,
                extend_seq_lens=[n_tokens_per_row] * cfg_factor,
                slot_ids=token_locs,
                req_pool_indices=list(range(cfg_factor)),
                prefix_slot_ids=None,
                prefix_alloc=None,
            )

        # LLM prefill ends exactly at the immutable prefix boundary; diffusion
        # forwards only the dynamic window.
        extend_len = n_tokens_per_row
        prefix_alloc = self._resolve_prefix_alloc_validate(
            self.memory_manager,
            session_id=session_id, rid=rid, page_size=ps,
            base_offset=base_offset, extend_len=extend_len,
            input_ids=input_ids,
        )
        prefill_len = base_offset + extend_len
        page_slots = list(prefix_alloc.slots)
        token_locs = self._page_slots_to_token_locs(
            page_slots,
            token_count=prefill_len,
            page_size=ps,
            device=device,
            context=(
                "[DiffusionSglangBackend] conditional row "
                f"rid={rid} session={session_id}"
            ),
        )
        cond_prefix_slots = token_locs[:base_offset].contiguous()
        cond_extend_slots = token_locs[base_offset:prefill_len].contiguous()

        if cfg_factor == 1:
            logger.info(
                "[DiffusionSglangBackend] slot_plan reuse(cfg=1) rid=%s "
                "base_offset=%d extend_len=%d prefill_len=%d n_pages=%d",
                rid, base_offset, extend_len, prefill_len, len(page_slots),
            )
            return SlotPlan(
                seq_lens=[prefill_len],
                extend_prefix_lens=[base_offset],
                extend_seq_lens=[extend_len],
                slot_ids=cond_extend_slots,
                req_pool_indices=[0],
                prefix_slot_ids=cond_prefix_slots,
                prefix_alloc=prefix_alloc,
            )

        # ── CFG=2 mixed plan：cond / uncond 各自**独立**复用前缀 KV。
        # ``_cfg_reuse_prefix``（默认 False）控制 uncond 行是否读 cond 前缀：
        #   ON：uncond 也复用 LLM 前缀，但拿**自己独立的一份**（残页独立 COW、extend
        #       独立 slot），与 cond 物理隔离——避免共享同一 COW 残页 slot。
        #   OFF：uncond 纯重算（extend_prefix_lens=0、不读前缀）。
        # 独立分配挂在子 rid ``f"{rid}-uncond"``，统一记录在
        # SlotPlan.scratch_refs，由 generate_image 在 loop 后释放。
        uncond_rid = f"{rid}-uncond"
        # Register ownership before the MM call.  The allocator may commit the
        # child compute ref and then fail while binding its reply; likewise the
        # local token-location expansion / torch.cat below can fail before a
        # SlotPlan exists for the outer finally to inspect.
        uncond_scratch_ref = (uncond_rid, session_id)
        try:
            if self._cfg_reuse_prefix:
                # 用**同一条前缀 hash 链**为 uncond 独立 match/alloc：残页独立
                # COW（自己的可写副本）+ extend 独立整页。
                uncond_alloc = self._resolve_prefix_alloc_validate(
                    self.memory_manager,
                    session_id=session_id, rid=uncond_rid, page_size=ps,
                    base_offset=base_offset, extend_len=extend_len,
                    input_ids=input_ids,
                )
                u_page_slots = list(uncond_alloc.slots)
                u_locs = self._page_slots_to_token_locs(
                    u_page_slots,
                    token_count=prefill_len,
                    page_size=ps,
                    device=device,
                    context=(
                        "[DiffusionSglangBackend] unconditional row "
                        f"rid={uncond_rid} session={session_id}"
                    ),
                )
                uncond_prefix = u_locs[:base_offset].contiguous()
                uncond_extend = u_locs[base_offset:prefill_len].contiguous()
                slot_ids = torch.cat([cond_extend_slots, uncond_extend])
                prefix_slot_ids = torch.cat([
                    cond_prefix_slots, uncond_prefix,
                ])
                extend_prefix_lens = [base_offset, base_offset]
                seq_lens = [prefill_len, prefill_len]
            else:
                # uncond 纯重算：不读前缀、extend 独立向 MM 申请（子 rid，避免与
                # cond 碰撞 + 框架不自动释放 → 记 scratch_rid 供显式回收）。
                uncond_page_cnt = math.ceil(extend_len / ps)
                uncond_assignment = self.memory_manager.allocate_page_intent(
                    "kv_cache",
                    PageAllocationIntent(private_pages=uncond_page_cnt),
                    req_id=uncond_rid,
                    session_id=session_id,
                    blocking=True,
                )
                u_page_slots = list(uncond_assignment.private_slots)
                uncond_extend = self._page_slots_to_token_locs(
                    u_page_slots,
                    token_count=extend_len,
                    page_size=ps,
                    device=device,
                    context=(
                        "[DiffusionSglangBackend] unconditional scratch "
                        f"rid={uncond_rid} session={session_id}"
                    ),
                )
                slot_ids = torch.cat([cond_extend_slots, uncond_extend])
                prefix_slot_ids = cond_prefix_slots
                extend_prefix_lens = [base_offset, 0]
                seq_lens = [prefill_len, extend_len]

            logger.info(
                "[DiffusionSglangBackend] slot_plan reuse(cfg=2 mixed) "
                "rid=%s base_offset=%d extend_len=%d "
                "cfg_reuse_prefix=%s extend_prefix_lens=%s "
                "uncond_scratch_ref=%s",
                rid, base_offset, extend_len, self._cfg_reuse_prefix,
                extend_prefix_lens, uncond_scratch_ref,
            )
            return SlotPlan(
                seq_lens=seq_lens,
                extend_prefix_lens=extend_prefix_lens,
                extend_seq_lens=[extend_len, extend_len],
                slot_ids=slot_ids,
                req_pool_indices=[0, 1],
                prefix_slot_ids=prefix_slot_ids,
                prefix_alloc=prefix_alloc,
                scratch_refs=[uncond_scratch_ref],
            )
        except BaseException as primary_error:
            self._release_scratch_refs_preserving_primary(
                [uncond_scratch_ref],
                reason="legacy-cfg2-build-failed",
                primary_error=primary_error,
            )
            raise

    @staticmethod
    def _slot_plan_scratch_refs(
        slot_plan: Optional[SlotPlan],
    ) -> List[Tuple[str, str]]:
        """Return the child MM owners recorded by one slot plan."""
        if slot_plan is None:
            return []
        return [
            (str(req_id), str(session_id))
            for req_id, session_id in slot_plan.scratch_refs
        ]

    def _release_scratch_refs(
        self, refs: Sequence[Tuple[str, str]], *, reason: str,
    ) -> None:
        """Strictly release every unique child owner, then aggregate failures."""
        attempted = set()
        failures: List[Tuple[Tuple[str, str], BaseException]] = []
        for scratch_rid, branch_session_id in refs:
            ref = (str(scratch_rid), str(branch_session_id))
            if ref in attempted:
                continue
            attempted.add(ref)
            try:
                self.memory_manager.release_tmp_cache(*ref)
                self._clear_scratch_release_quarantine(ref)
                logger.info(
                    "[DiffusionSglangBackend] %s: released scratch "
                    "rid=%s session=%s",
                    reason, ref[0], ref[1],
                )
            except Exception as exc:
                failures.append((ref, exc))
                self._mark_scratch_release_quarantined(
                    [ref], reason=reason, error=exc,
                )
                logger.error(
                    "[DiffusionSglangBackend] %s: release scratch "
                    "rid=%s session=%s failed; owner remains quarantined: %s",
                    reason, ref[0], ref[1], exc,
                )
        if failures:
            error = ScratchReleaseError(reason, failures)
            raise error from failures[0][1]

    def _mark_scratch_release_quarantined(
        self, refs: Sequence[Tuple[str, str]], *, reason: str,
        error: BaseException,
    ) -> None:
        diagnostic = f"{reason}: {type(error).__name__}: {error}"
        with self._scratch_release_quarantine_lock:
            for scratch_rid, branch_session_id in refs:
                self._scratch_release_quarantine[
                    (str(scratch_rid), str(branch_session_id))
                ] = diagnostic

    def _clear_scratch_release_quarantine(
        self, ref: Tuple[str, str],
    ) -> None:
        with self._scratch_release_quarantine_lock:
            self._scratch_release_quarantine.pop(
                (str(ref[0]), str(ref[1])), None,
            )

    def _release_scratch_refs_preserving_primary(
        self, refs: Sequence[Tuple[str, str]], *, reason: str,
        primary_error: BaseException,
    ) -> None:
        """Best-effort cleanup that never replaces an in-flight root cause.

        Failed strict releases are already retained by MM ownership and are
        recorded locally as quarantined.  Attach the aggregate cleanup error to
        the primary exception (``add_note`` on Python 3.11+, args fallback on
        3.10), matching the control-flow rollback convention.
        """
        try:
            self._release_scratch_refs(refs, reason=reason)
        except Exception as cleanup_error:
            if not isinstance(cleanup_error, ScratchReleaseError):
                # The normal aggregate path already records only the refs that
                # actually failed.  A helper-level failure has unknown scope,
                # so conservatively retain every requested owner.
                self._mark_scratch_release_quarantined(
                    refs, reason=reason, error=cleanup_error,
                )
            note = (
                "diffusion scratch cleanup failed; refs remain quarantined: "
                f"{cleanup_error}"
            )
            add_note = getattr(primary_error, "add_note", None)
            try:
                if callable(add_note):
                    add_note(note)
                else:  # Python 3.10 compatibility.
                    primary_error.args = (*primary_error.args, note)
            except Exception:
                # Diagnostics must never become a third exception that masks
                # both the primary failure and the cleanup failure.
                logger.exception(
                    "[DiffusionSglangBackend] failed to annotate primary "
                    "exception with scratch cleanup failure"
                )
            logger.critical(
                "[DiffusionSglangBackend] %s while preserving primary %s: %s",
                note, type(primary_error).__name__, primary_error,
                exc_info=True,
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
                "LLM-backbone path: configure an ``llm_backbone_params`` "
                "block on the diffusion role."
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
            }

        Yields once a small JSON-encodable summary of the final latents
        (shape / dtype / mean / std / sha256) — the actual tensor stays
        on GPU; downstream VAE decoding is intentionally out of scope
        for this bring-up entry. Adding decoding later just means
        wiring a Decoder role on top.
        """
        session_id = meta.session_id
        rid = meta.gc_id

        # Normalise scalars + parse JSON-stringified fields. graph_call
        # serialises lists/dicts to JSON strings on the wire (see
        # entry._build_input_params).
        ip = self.memory_manager.get_real_tensor(input_params, flatten=True)
        norm: Dict[str, Any] = {}
        for k, v in ip.items():
            if isinstance(v, str) and k in (
                "prompt_input_ids", "dynamic_input_ids", "cond_input_ids",
                "sampling_params",
                "input_extra_infos", "diffusion_params",
                "kv_branches", "kv_branch_plan",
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
        base_offset = int(_lookup("prefix_len", 0))
        self._hydrate_backbone_history_inputs(
            norm=norm,
            session_id=session_id,
            rid=rid,
            prefix_len=base_offset,
        )
        kv_branches = self._collect_kv_branch_specs(
            norm, session_id=session_id, rid=rid,
        )

        def _branch_hint(branch, field, default):
            # Branches intentionally remain wire-format mappings until the
            # slot-plan boundary, where validation also derives scratch
            # ownership.  Diagnostics and immutable stage hints must accept
            # both the wire form and an already-normalized KVBranchSpec.
            if isinstance(branch, KVBranchSpec):
                return getattr(branch, field)
            if isinstance(branch, Mapping):
                return branch.get(field, default)
            return default

        def _token_rows(value, field):
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except Exception as exc:
                    raise RuntimeError(
                        f"generate_image: {field} is not valid JSON"
                    ) from exc
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().tolist()
            if (isinstance(value, list) and len(value) == 1
                    and isinstance(value[0], torch.Tensor)):
                value = value[0].detach().cpu().tolist()
            if not isinstance(value, (list, tuple)) or not value:
                raise RuntimeError(
                    f"generate_image: {field} is missing or empty"
                )
            if isinstance(value[0], (list, tuple)):
                rows = [list(row) for row in value]
            else:
                rows = [list(value)]
            if any(not row for row in rows):
                raise RuntimeError(f"generate_image: {field} has an empty row")
            return [[int(token) for token in row] for row in rows]

        ids_raw = _token_rows(norm.get("cond_input_ids"), "cond_input_ids")
        if kv_branches is None:
            if len(ids_raw) not in (1, 2):
                raise RuntimeError(
                    f"generate_image: cond_input_ids must have 1 or 2 rows "
                    f"without kv_branches, got {len(ids_raw)}"
                )
        elif len(ids_raw) != len(kv_branches):
            raise RuntimeError(
                "generate_image: cond_input_ids row count must match "
                f"kv_branches: rows={len(ids_raw)} "
                f"branches={len(kv_branches)}"
            )
        uncond_ids = None
        if (kv_branches is not None
                and norm.get("prompt_uncond_input_ids") is not None):
            raise RuntimeError(
                "prompt_uncond_input_ids is a legacy two-row field and cannot "
                "be combined with kv_branches"
            )
        if norm.get("prompt_uncond_input_ids") is not None:
            uncond_rows = _token_rows(
                norm["prompt_uncond_input_ids"],
                "prompt_uncond_input_ids",
            )
            if len(uncond_rows) != 1:
                raise RuntimeError(
                    "prompt_uncond_input_ids must contain exactly one row"
                )
            uncond_ids = uncond_rows[0]
            if len(ids_raw) == 1:
                ids_raw.append(uncond_ids)
        elif len(ids_raw) == 2:
            uncond_ids = list(ids_raw[1])
        if cfg_distilled and len(ids_raw) > 1:
            raise RuntimeError(
                "cfg_distilled request must not include a classical uncond row"
            )
        image_value = norm.get("image_embeds")
        image_count = (
            len(image_value) if isinstance(image_value, list)
            else (1 if isinstance(image_value, torch.Tensor) else 0)
        )
        logger.info(
            "[generate_image] cond_mode=%s prefix_len=%d rows=%d "
            "branches=%s uncond_full_len=%s images=%d",
            ("n_branch_kv" if kv_branches is not None else
             ("external_kv" if base_offset > 0 else "self_prefill")),
            base_offset, len(ids_raw),
            ([str(_branch_hint(branch, "name", "") or "")
              for branch in kv_branches]
             if kv_branches is not None else None),
            len(uncond_ids) if uncond_ids is not None else "n/a",
            image_count,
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
        # Prefix-reuse CFG baseline: keep the complete tokenizer-generated
        # <cfg> row so the denoise stage can recompute uncond from position 0
        # on every sampling step.  The cond row still consumes resident KV.
        if uncond_ids:
            ext_kwargs["uncond_full_input_ids"] = list(uncond_ids)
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
        # external prompt_embs, CFG uncond-emb cat). The generic LLM-backbone
        # path is text-only, so the base hook is a no-op; HunyuanImage-3
        # overrides ``_collect_backbone_request_extras`` to splice in
        # image_embeds / vae_latents / prompt_embs. Kept out of the base so a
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
        # then degenerates to recompute-from-scratch only when KV reuse is
        # disabled or ``base_offset==0``.
        # 无 history_info 时 prefix hash 源为本请求 cond-row token ids；有 history 时走
        # history_info、忽略此项。ids_raw 是 list-of-rows（cfg=1→1 行、cfg=2→2 行），
        # 取 cond 行（第 0 行）。
        prefix_src_ids = list(ids_raw[0]) if ids_raw else []
        # Child MM owners allocated by the callback must survive outside the
        # model-specific stage frame.  A stage can fail after building a plan
        # but before stashing it in ``req.extra['slot_plan']``; keeping this
        # parent-side registry is what makes cleanup exception-safe.
        owned_scratch_refs: set[Tuple[str, str]] = set()

        def _slot_plan_builder(
            *, n_tokens_per_row, cfg_factor, n_total, device,
            force_recompute=False, scratch_suffix=None,
            extend_lens=None,
        ):
            plan_rid = rid
            plan_base_offset = base_offset
            if force_recompute:
                plan_base_offset = 0
                if scratch_suffix:
                    plan_rid = f"{rid}{scratch_suffix}"
            active_branches = (
                kv_branches if (kv_branches is not None and not force_recompute)
                else None
            )
            try:
                plan = self._build_slot_plan(
                    session_id=session_id, rid=plan_rid,
                    base_offset=plan_base_offset,
                    n_tokens_per_row=int(n_tokens_per_row),
                    cfg_factor=int(cfg_factor), n_total=int(n_total),
                    device=device,
                    input_ids=prefix_src_ids,
                    branches=active_branches,
                    extend_lens=extend_lens,
                )
            except BaseException as primary_error:
                # A child recompute allocation can fail before returning a
                # SlotPlan, so it cannot be discovered by the outer finally.
                if plan_rid != rid:
                    self._release_scratch_refs_preserving_primary(
                        [(plan_rid, session_id)],
                        reason="slot-plan-failed",
                        primary_error=primary_error,
                    )
                raise
            owned_scratch_refs.update(self._slot_plan_scratch_refs(plan))
            if plan_rid != rid:
                owned_scratch_refs.add((plan_rid, session_id))
            return plan

        branch_prefix_lens = (
            [
                int(_branch_hint(branch, "prefix_len", 0) or 0)
                for branch in kv_branches
            ]
            if kv_branches else [base_offset]
        )
        _slot_plan_builder.physical_prefix_len = branch_prefix_lens[0]
        # New N-branch stages must consume the per-row lengths from the returned
        # SlotPlan.extend_prefix_lens.  This immutable hint is available before
        # plan construction for layout preparation; physical_prefix_len above
        # remains a scalar solely for the legacy Hunyuan stage.
        _slot_plan_builder.branch_prefix_lens = branch_prefix_lens
        _slot_plan_builder.branch_names = (
            [
                str(_branch_hint(branch, "name", "") or "")
                for branch in kv_branches
            ]
            if kv_branches else []
        )
        _slot_plan_builder.uncond_recompute_ref = (
            f"{rid}-uncond-recompute", session_id,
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

        # Clear any stale ``interrupt`` before running: stages are shared
        # instances reused across requests, and a late cancel_generate for a
        # PRIOR request could have left the flag set. Without this reset the
        # post-loop interrupt gate below would falsely abandon THIS request.
        # (Session-level FIFO guarantees the prior request has already exited,
        # so nothing live is being cleared.)
        for _, stage in self._stages:
            try:
                stage.interrupt = False
            except Exception:
                pass

        primary_error: Optional[BaseException] = None
        try:
            for stage_name, stage in self._stages:
                with torch.no_grad():
                    logger.info(
                        "[DiffusionSglangBackend.generate_image] running stage %r",
                        stage_name,
                    )
                    req = stage.forward(req, self.server_args)

            # ── interrupt gate ──────────────────────────────────────────
            # cancel_generate_image flips each stage's ``interrupt`` between
            # timesteps. Never return partially denoised output.
            interrupted = any(
                getattr(stage, "interrupt", False) for _, stage in self._stages
            )
            if interrupted:
                for _, stage in self._stages:
                    try:
                        stage.interrupt = False
                    except Exception:
                        pass
                logger.info(
                    "[DiffusionSglangBackend.generate_image] interrupted rid=%s "
                    "session=%s — releasing scratch KV and returning no output",
                    rid, session_id,
                )
                return

            latents = req.latents
            if latents is None:
                raise RuntimeError(
                    "[DiffusionSglangBackend.generate_image] denoising "
                    "stage returned req.latents is None"
                )
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            # Cover stage exceptions, missing latents and interruption. The
            # callback-side registry also covers a
            # stage that allocated a plan but failed before putting it on req.
            current_plan = req.extra.get("slot_plan") \
                if isinstance(getattr(req, "extra", None), dict) else None
            owned_scratch_refs.update(self._slot_plan_scratch_refs(current_plan))
            cleanup_refs = sorted(owned_scratch_refs)
            if primary_error is None:
                # A successful/interrupted request is not successful cleanup
                # until every strict release ACK has arrived.
                self._release_scratch_refs(
                    cleanup_refs, reason="generate-finally",
                )
            else:
                # Preserve the stage/validation/cancellation root cause while
                # retaining failed child owners as a quarantined leak.
                self._release_scratch_refs_preserving_primary(
                    cleanup_refs,
                    reason="generate-finally",
                    primary_error=primary_error,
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
        # MemoryManagerClient view. Mirrors the common text encoder role's
        # publish pattern.
        shared_outputs, shapes = _common.publish_outputs(
            self.memory_manager,
            session_id=session_id, rid=rid,
            outputs={"latents": latents},
        )
        latent_handle = {
            "session_id": session_id, "gc_id": rid,
            "upstream_keys": list(shared_outputs.keys()),
            "upstream_shapes": shapes,
        }
        wrapped_output = self.memory_manager.wrap_output_for_return({
            "latent_handle": json.dumps(latent_handle, ensure_ascii=False),
            "latents_summary": json.dumps(summary, ensure_ascii=False),
            **shared_outputs,
        })

        # The result is in the CPU shared pool; drop request-owned CUDA tensors
        # before this generator suspends at yield.
        req.latents = None
        if isinstance(getattr(req, "extra", None), dict):
            req.extra.clear()
        del latents
        yield wrapped_output

    def cancel_generate_image(self, session_id: str, gc_id: str) -> None:
        """Framework hook for cancelling an in-flight ``generate_image``.

        Diffusion is one-shot (no decode streaming, no pending_flush): the
        only cancellation point is the denoise loop. Flip every stage's
        ``interrupt`` flag; ``DenoisingStage.forward`` polls it between
        timesteps and breaks out cleanly, so the in-flight forward exits
        mid-denoise without returning final latents.
        """
        logger.info(
            "[cancel_generate_image] session=%s gc_id=%s — signaling stage interrupt",
            session_id, gc_id,
        )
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
    # Subclasses declare which sglang.srt model class to load via
    # ``_LLM_BACKBONE_MODEL_CLASS`` (or the role config's ``model_class``);
    # the arch name is plumbed into the backbone's
    # ``json_model_override_args.omni_architectures`` so sglang's
    # ``ModelRegistry`` resolves the OmniFlow class.
    _LLM_BACKBONE_MODEL_CLASS: Optional[str] = None

    def _maybe_build_llm_backbone(self):
        """Construct the embedded :class:`SrtModelRunnerBackbone` and store it
        on ``self.llm_backbone`` for the denoising stage to consume.

        The backbone's ``backend_params`` are the operator's YAML
        ``llm_backbone_params`` block VERBATIM — YAML is the source of truth
        for tp/ep/page_size/chunked_prefill/attention_backend/mem_fraction/etc.
        We do NOT project defaults from the role's own ``server_args`` (that
        only duplicated what YAML already sets and risked emitting both
        ``tp_size`` and ``tensor_parallel_size``). We layer on only:
          * ``model_path`` — the role's resolved ckpt path (forced);
          * a few system defaults via ``setdefault`` (YAML still overrides):
            ``skip_tokenizer_init`` / ``disable_cuda_graph`` /
            ``disable_piecewise_cuda_graph`` / ``chunked_prefill_size=-1`` /
            ``attention_backend=triton``;
          * ``enable_request_cache=0`` — scheduler param-buffer hooks are not
            part of the embedded scheduler-bypass forward;
          * ``enable_omni_kv_cache`` — derived from the graph's KV binding;
          * ``json_model_override_args.omni_architectures`` — the subclass /
            config model-class arch name, so sglang's ModelRegistry resolves
            the OmniFlow class instead of the HF ``architectures`` field.
        """
        if not self._use_llm_backbone:
            return

        # PyTorch caching-allocator hint, set before sglang.srt's Engine forks
        # its TP subprocesses so they inherit it. ``setdefault`` lets an
        # explicit operator override at start.sh / cluster level win.
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True",
        )

        from omni_flow.compute_flow.diffusion.llm_backbone import (
            SrtModelRunnerBackbone,
        )

        # YAML block verbatim; forced/derived values layered on below.
        backend_params: Dict[str, Any] = dict(self._llm_backbone_params)
        # model_path is the role's resolved ckpt path (forced).
        backend_params["model_path"] = self.server_args.model_path
        # The launcher reserves a distinct port for every role replica.  The
        # embedded backbone must use the diffusion role's port instead of
        # probing an ephemeral port that may have been reserved for a
        # concurrently starting LLM role.
        if self._replica_dist_init_addr is not None:
            backend_params["dist_init_addr"] = self._replica_dist_init_addr
        # System defaults — YAML may override each via ``setdefault``:
        #   skip_tokenizer_init: the backbone is a raw forward engine (no
        #     tokenizer); load_model force-sets this downstream regardless.
        #   disable_cuda_graph / disable_piecewise_cuda_graph: the diffusion
        #     stage drives per-step shape variation (prompt+latent token counts
        #     vary across the timestep loop) that breaks cuda-graph capture.
        #   chunked_prefill_size=-1 + attention_backend=triton: the backbone's
        #     default triton bidirectional path (see the causal latch below).
        backend_params.setdefault("skip_tokenizer_init", True)
        backend_params.setdefault("disable_cuda_graph", True)
        backend_params.setdefault("disable_piecewise_cuda_graph", True)
        backend_params.setdefault("chunked_prefill_size", -1)
        backend_params.setdefault("attention_backend", "triton")

        # The embedded path calls model_runner.forward through the diffusion
        # collective hook and supplies all model side inputs explicitly. It
        # never enters SGLang's request-cache param-buffer/overlap lifecycle;
        # enabling that lifecycle asks the lean diffusion RequestCache for
        # unrelated scheduler APIs. External paged KV is an independent flag.
        backend_params["enable_request_cache"] = 0
        backend_params["enable_omni_kv_cache"] = 1 if self._has_kv_cache else 0

        # Inject the subclass-declared model class as ``omni_architectures``
        # (preserve any operator-set config patches like ``v_head_dim``).
        if self._LLM_BACKBONE_MODEL_CLASS:
            arch_name = self._LLM_BACKBONE_MODEL_CLASS.rpartition(".")[2] \
                or self._LLM_BACKBONE_MODEL_CLASS
            override_args = dict(backend_params.get("json_model_override_args") or {})
            override_args.setdefault("omni_architectures", [arch_name])
            backend_params["json_model_override_args"] = override_args

        # Record the extend-attention mode for diagnostics. It must not gate
        # frozen-prefix reuse: resident LLM prefix tokens are omitted from the
        # query span and remain read-only K/V, while the current DiT extend span
        # may still use bidirectional attention and is recomputed every step.
        _cps = int(backend_params.get("chunked_prefill_size", 0) or 0)
        _dcg = bool(backend_params.get("disable_cuda_graph", False))
        self._causal_attn = not (_dcg and _cps == -1)
        logger.info(
            "[%s] attention latch: disable_cuda_graph=%s chunked_prefill_size=%s "
            "→ causal=%s (frozen-prefix KV reuse remains enabled)",
            type(self).__name__, _dcg, _cps, self._causal_attn,
        )

        logger.info(
            "[%s] enabling LLM backbone (model_class=%s, model_path=%s, "
            "llm_backbone_params keys=%s)",
            type(self).__name__, self._LLM_BACKBONE_MODEL_CLASS or "(auto)",
            self.server_args.model_path, sorted(self._llm_backbone_params.keys()),
        )
        backbone = SrtModelRunnerBackbone(
            backend_params=backend_params,
        )
        backbone.load_model()
        self.llm_backbone = backbone
