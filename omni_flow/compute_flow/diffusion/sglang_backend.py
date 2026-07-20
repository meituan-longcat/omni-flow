# SPDX-License-Identifier: Apache-2.0
"""Diffusion (denoise) role: read inputs from RequestCache, run the
DiT denoising stack via the embedded LLM-backbone Engine, publish latents
into RequestCache.

Self-contained: owns its ServerArgs, distributed init, embedded sglang.srt
Engine (LLM-backbone), KV-slot allocation, stage instantiation,
``generate_image`` / ``cancel_generate`` hooks, and multi-round bookkeeping.
Shares only pure static helpers with the other diffusion roles via ``_common``.

Simpler than the LLM ``sglang_backend.py``:
- One-shot: no decode-token streaming, no ``pending_flush`` / early-flush.
  ``generate_image`` runs the stage trio once, publishes latents, returns.
- ``cancel_generate`` flips each stage's ``interrupt`` flag; sglang's
  ``DenoisingStage.forward`` polls it between timesteps and breaks out.

Multi-round protocol (Plan A — strict, no recompute):
  * Per-session history lives in MM ``history_info`` under the
    ``history_input_hash_ids`` chain; ``len(hash_ids)`` = next round's
    ``base_offset``. We persist ONLY the hash chain (no latents/embs).
  * ``generate`` validates the KV-cache match length == ``base_offset``;
    any gap (e.g. diffusion role restarted while MM survived) raises.

Why no recompute: a real recompute forward needs T5/CLIP embeds, timestep,
guidance, freqs_cis, paged-attn metadata — 4 MB+/round, not sequence-aligned
with history_info's per-token layout. The restart-of-just-diffusion scenario
it would help is rare enough that fail-fast beats silent quality drift.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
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
    # CFG=2 时 uncond 行独立分配的 scratch slot 所挂的 req_id（``f"{rid}-uncond"``）。
    # 这些 slot 不 publish（纯本轮用），须在 denoise loop 结束后由 generate_image
    # 显式 ``release_tmp_cache`` 释放其 compute ref——框架只按主 rid 释放一次，不会
    # 自动回收该子 rid，缺释放会泄漏 KV pool slot。None = 无需释放（cfg=1/recompute）。
    uncond_scratch_rid: Optional[str] = None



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
        self._pipeline = None
        self._stages: List[Tuple[str, Any]] = []
        # PreprocessMixin contract: keys it reads/writes inside history_info.
        # Diffusion only persists the hash chain — Plan A drops embs/
        # latents persistence (no recompute support). The other history
        # key fields are declared for PreprocessMixin attribute parity
        # but never written to.
        self.history_input_ids_key = HISTORY_INPUT_IDS_KEY
        self.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
        self.history_input_embs_key = HISTORY_INPUT_EMBS_KEY  # unused

        # 三级能力阶梯（同 LLM SglangBackend，见 RoleImpl._bound_global_param_names）：
        #   _has_history_info: 图里本 Role 是否绑定 ``history_info``（多轮 hash 链）。
        #   _has_kv_cache:     图里本 Role 是否绑定 ``kv_cache``（MM-backed 前缀 KV 复用）。
        # L1 (无 kv、无 history): 不做 KV 复用、不建 history 池；``_messages_to_prompt_ids``
        #     生成 session+时间伪 id → page_id 恒变 → 每次 recompute 单发。
        # L2 (有 kv、无 history): 开 KV 复用（match/alloc + publish KV），但不持久化
        #     history。hash 源用真实内容 id（同 prompt 命中同 page）。
        # L3 (有 kv、有 history): L2 + history 持久化（_persist_history / history 池）。
        # history 依赖 kv（前缀 page_id 由 hash 链算出），故 "有 history 无 kv" 非法。
        _bound_gp = self._bound_global_param_names()
        self._has_history_info = "history_info" in _bound_gp
        self._has_kv_cache = "kv_cache" in _bound_gp
        if self._has_history_info and not self._has_kv_cache:
            raise ValueError(
                f"[{type(self).__name__}] 绑定 history_info 必须同时绑定 kv_cache："
                f"has_history_info=True has_kv_cache=False。请检查图里该 Role 的 "
                f"interface ``global_parameters=[...]`` 声明。"
            )
        if not self._has_kv_cache:
            self._cache_level = 1
        elif not self._has_history_info:
            self._cache_level = 2
        else:
            self._cache_level = 3
        # 两个正交能力位（由 cache_level 派生）：
        #   _enable_kv_reuse:       L2+ —— _build_slot_plan 走 MM alloc、
        #                           _publish_and_persist_kv 发布 KV page（跨请求/跨 role 复用）。
        #   _enable_history_persist: L3 only —— _persist_history / _init_history_storage。
        self._enable_kv_reuse = self._cache_level >= 2
        self._enable_history_persist = self._cache_level == 3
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
            "[%s] bound global_parameters=%s cache_level=L%d "
            "enable_kv_reuse=%s enable_history_persist=%s cfg_reuse_prefix=%s",
            type(self).__name__, sorted(_bound_gp), self._cache_level,
            self._enable_kv_reuse, self._enable_history_persist,
            self._cfg_reuse_prefix,
        )
        # input_keys 仅当 L3（持久化 history）时含 hash 链；否则置空。
        if self._enable_history_persist:
            self.input_keys = [
                self.history_input_hash_ids_key,
            ]
        else:
            self.input_keys = []

        try:
            self._ensure_pipeline()  # backbone Engine (if any) loaded here
            # Prefix/history bookkeeping runs AFTER ``_ensure_pipeline`` →
            # ``_maybe_build_llm_backbone`` → ``backbone.load_model()`` has
            # registered the embedded Engine's MM-backed ``kv_cache`` pool,
            # so ``get_page_count('kv_cache')`` resolves (and
            # ``_init_history_storage`` falls back gracefully if it doesn't).
            # It only allocates a small CPU ``history_info`` pool for the
            # page_id hash chain — Plan A keeps no recompute tensors.
            # 仅 L3（_enable_history_persist）建 history_info 池；L2 只做 KV 复用不落
            # history，无需该池。
            if self._enable_history_persist:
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

        # KV cache 总 token 容量（常量，请求期容量校验用）：
        #   page_count × page_size × cp_size。CP 下各 rank 只存 1/cp_size 的 KV。
        _cp_size = int(getattr(self.server_args, "attn_cp_size", 1) or 1) \
            if hasattr(self, "server_args") else 1
        self._kv_capacity_tokens = int(kv_page_count) * int(page_size) * _cp_size
        logger.info(
            "[DiffusionSglangBackend][capacity-init] kv_page_count=%d "
            "page_size=%d cp_size=%d kv_capacity_tokens=%d",
            kv_page_count, page_size, _cp_size, self._kv_capacity_tokens,
        )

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
        """按**页位置**解析 KV slot：``slots[k]`` = 第 k 页的物理 slot。

        diffusion 的分配远比 LLM 简单（Plan A：无 decode、``max_new_tokens`` 恒 0、
        prefix 要么完整命中要么报错，无 partial/recompute/surplus 语义）：

          1. prefix 段（``[0, prefix_len)``，含末残页）必须**完整命中** kv_cache —
             命中 token 数 < ``prefix_len`` 即抛错（前缀 KV 由上游 LLM prefill role
             按同一 hash 链发布，缺失说明进程重启/协议不一致，不 recompute）。
          2. extend 段（``[prefix_len, prefill_len)``）全是本请求首次写的新页，**不进
             MM 匹配**，由 ``alloc_num`` 直接申请空 slot；``new_pairs`` = 新页
             ``(page_id, slot)``，天然对齐 batch publish 的 ``update_session_pages``。
          3. prefix 末残页与 extend 首 token 若同页（``prefix_len`` 非页对齐的 straddle
             页）：该页要写 extend 数据、但需含 prefix KV，故 ``last_page_need_copy``
             让 MM COW 一个含前缀 KV 的可写副本（落在 match 段末位），排 ``new_pairs``
             最前（session 位置 = ``prefix_len // ps``）。

        **一次 MM 调用完成 match + alloc**（原来是两次：先 match prefix、再 alloc extend）：
        查询 = prefix 整页 + [prefix 残页]，``alloc_num`` = extend 写页数。extend 不进
        查询使写页数确定，无需两段式反推。

        Returns ``(slots, all_full_paged_hash_ids, new_pairs)``。``all_full_paged_hash_ids``
        = prefix+extend 的整页 page_id（供 publish/persist）；``new_pairs`` 是本次新分配、
        须 ``publish_global_params`` 的 ``(page_id, slot)``。
        """
        ps = page_size
        prefill_len = prefix_len + extend_len
        if len(history_hash_ids) < prefill_len:
            raise ValueError(
                f"history_hash_ids={len(history_hash_ids)} < prefill_len={prefill_len}"
            )

        prefix_full_pages = prefix_len // ps
        prefill_full_pages = prefill_len // ps
        prefix_has_remainder = (prefix_len % ps) != 0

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

        # ── 一次 alloc 完成 prefix 匹配 + extend 写页分配（原两次调用合并）──────
        # MM 查询**只传必须命中的 reuse 源**：prefix 整页 + prefix 残页。extend 整页是本
        # 请求首次写的新页，**不进匹配**（命中也不可复用），由 alloc_num 直接申请空 slot。
        # last_page_need_copy=有残页：MM 为 straddle 页（含 [页边界, prefix_len) 的前缀 KV）
        # COW 一份可写副本，就地替换 match 段末位 slot。
        #   查询页 = prefix 整页 + [残页]，写页 = extend（+straddle 由 COW 承载）。
        write_pages = math.ceil(prefill_len / ps) - prefix_full_pages
        query_pages = list(prefix_paged)
        if prefix_unpad_page_id is not None:
            query_pages.append(prefix_unpad_page_id)
        # alloc_num = extend 写页数（straddle 残页由 last_page_need_copy 的 COW 副本承载，
        # 不占 alloc_num）。extend 不进查询 → 写页数确定，直接算。
        extend_write_pages = max(
            0, write_pages - (1 if prefix_has_remainder else 0))

        match_slots, new_slots = memory_manager.alloc_global_params_by_page_ids(
            "kv_cache", query_pages, alloc_num=extend_write_pages,
            last_page_need_copy=prefix_has_remainder,
            req_id=rid, session_id=session_id,
        )
        n_matched = len(match_slots)
        reuse_slots = list(match_slots[:prefix_full_pages])

        logger.debug(
            "[DiffusionSglangBackend][KV-MATCH] rid=%s session=%s "
            "prefix_len=%d prefix_full_pages=%d matched=%d "
            "prefix_page_ids=%s match_slots=%s "
            "hash_head=%s hash_tail=%s",
            rid, session_id, prefix_len, prefix_full_pages,
            n_matched, prefix_paged, list(match_slots),
            history_hash_ids[:4],
            history_hash_ids[max(0, prefix_len - 4):prefix_len],
        )

        # ── Plan A 完整匹配校验：prefix 整页 + 残页都必须命中（缺失即报错，不 recompute）──
        if len(reuse_slots) < prefix_full_pages:
            logger.error(
                "[DiffusionSglangBackend][KV-MISS] rid=%s session=%s prefix "
                "KV incomplete: %d/%d full pages matched. Expected page_ids=%s "
                "got match_slots=%s. LLM prefill 侧未发布或 hash 链不一致。",
                rid, session_id, len(reuse_slots), prefix_full_pages,
                prefix_paged, list(match_slots),
            )
            raise RuntimeError(
                f"[DiffusionSglangBackend] KV/history mismatch: prefix "
                f"{prefix_full_pages} full pages required but only "
                f"{len(reuse_slots)} matched (rid={rid} session={session_id}). "
                "Diffusion does not recompute (Plan A); prefix KV must be "
                "published upstream. Restart MM or start a fresh session."
            )

        # prefix 残页 slot（straddle 写页，含前缀 KV 的 COW 副本，落在 match 段位置
        # prefix_full_pages）。残页必须命中（match 覆盖到该位置）。
        rem_match = ([match_slots[prefix_full_pages]]
                     if (prefix_unpad_page_id is not None
                         and prefix_full_pages < n_matched) else [])
        if prefix_unpad_page_id is not None and not rem_match:
            logger.error(
                "[DiffusionSglangBackend][KV-MISS-REM] rid=%s session=%s "
                "prefix remainder page unpad_page_id=%s not resident.",
                rid, session_id, prefix_unpad_page_id,
            )
            raise RuntimeError(
                f"[DiffusionSglangBackend] KV/history mismatch: prefix "
                f"remainder page (tokens [{prefix_full_pages * ps}:"
                f"{prefix_len})) not resident (rid={rid} "
                f"session={session_id}). Diffusion does not recompute "
                "(Plan A); prefix KV must be published upstream."
            )
        if prefix_unpad_page_id is not None:
            logger.debug(
                "[DiffusionSglangBackend][KV-MATCH-REM] rid=%s session=%s "
                "remainder tokens[%d:%d] unpad_page_id=%s cow_slot=%s",
                rid, session_id, prefix_full_pages * ps, prefix_len,
                prefix_unpad_page_id, rem_match,
            )

        # ── 写页拼装 + new_pairs（升序 session 位置）──
        # 写页序列 = [straddle 残页 COW 副本（若有）] + extend 新 slot。COW 副本落在
        # match 段（rem_match），extend 空 slot 在 new_slots。
        new_pairs: List[Tuple[int, int]] = []
        write_slots: List[int] = (list(rem_match) + list(new_slots))[:write_pages]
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

        当本 Role 未绑定 kv_cache（L1，``_enable_kv_reuse`` 为 False）时，改为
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

        if getattr(self, "_enable_kv_reuse", True):
            # L2+：用真实内容 id，同 prompt 命中同 page → 跨请求/跨 role KV 复用。
            # Cap each id to int32 range (history_input_hash_ids is int32).
            return base_ids

        # L1：无 KV 复用，混入 session + 时间 salt，保证 page_id 永不命中。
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
        # prompt_embs arrives from the e2e graph (llm.get_embedding output),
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

    @staticmethod
    def _synth_extend_hashes(
        session_id: str, base_offset: int, extend_len: int,
    ) -> List[int]:
        """为 diffusion extend 段（新生成 token）合成确定性 hash。

        extend token 是 diffusion 本轮新写的 KV（不在 history_info），其 hash 值只需
        **确定 + session 内位置唯一**（同 session 同位置恒定 → 下一轮从 history_info
        读回后 page_id 可复现；跨 session 用 session 种子隔离，避免误命中他人 KV）。
        值域截到 int32（history_input_hash_ids 是 int32）。
        """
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
        base_offset: int, extend_len: int, max_new_tokens: int = 0,
        input_ids: Optional[List[int]] = None,
    ) -> PrefixAlloc:
        """Resolve the per-session hash chain, allocate KV slots, enforce the
        Plan-A "prefix must fully match" invariant.

        ``base_offset`` = 前缀长度（由上游 LLM prefill 发布、diffusion 只复用不重算）；
        ``extend_len`` = 本轮 diffusion 新生成、需要新申请 slot 的 token 数。二者
        **不相交**：``[0, base_offset)`` 是 LLM 前缀，``[base_offset, base_offset+
        extend_len)`` 是 diffusion 的 extend。

        hash 链构造（对齐 LLM ``_resolve_hash_plan`` 的 page_id 算法，使跨 role 复用
        真正命中）：
          - **prefix** ``[0, base_offset)``：从 MM ``history_info`` 读
            ``history_input_hash_ids``（``end_len=base_offset``）——这正是 LLM prefill
            侧写入并据以 publish KV 的同一条链，故 diffusion 算出的 page_id 逐页命中。
            读到的 token 数 < ``base_offset`` 即 raise（Plan A 不 recompute）。
          - **extend** ``[base_offset, prefill_len)``：diffusion 新内容，用**确定性合成
            hash**（session 种子 ^ 绝对位置）。这些 token 从未在 history_info，需本轮
            新申请 slot、compute 后 publish + persist 进 history_info，供下一轮复用。
        """
        new_total = base_offset + extend_len

        # ── 容量校验：输入 token 是否能被 KV cache 容纳 ─────────────────────
        # _kv_capacity_tokens 在 _ensure_history_info_pool 里算好。超容量直接 raise，
        # 避免在后续 alloc / forward 里 hang 或越界。
        _cap = getattr(self, "_kv_capacity_tokens", 0) or 0
        _need = new_total + int(max_new_tokens or 0)
        logger.info(
            "[DiffusionSglangBackend][capacity-check] rid=%s session=%s "
            "new_total=%d max_new_tokens=%d need_tokens=%d kv_capacity_tokens=%d",
            rid, session_id, new_total, max_new_tokens, _need, _cap,
        )
        if _cap > 0 and _need > _cap:
            raise ValueError(
                f"[DiffusionSglangBackend] input too long for KV cache: "
                f"need {_need} tokens (new_total={new_total} + "
                f"max_new_tokens={max_new_tokens}) > capacity {_cap}"
            )
        prefill_len = base_offset + extend_len

        if self._enable_history_persist:
            prefix_hashes = memory_manager.get_global_params(
                "history_info",
                sub_names_list=[[self.history_input_hash_ids_key]],
                session_id=session_id, req_id=rid,
                end_len=base_offset, tolist=True,
            ) if base_offset > 0 else []
            if len(prefix_hashes) < base_offset:
                raise RuntimeError(
                    f"[DiffusionSglangBackend] history_info prefix inconsistency: "
                    f"actual_len={len(prefix_hashes)} < base_offset={base_offset} "
                    f"(rid={rid} session={session_id}). LLM prefill 侧未写入或 "
                    "history 链不完整；diffusion 不 recompute (Plan A)。"
                )
            prefix_hashes = list(prefix_hashes[:base_offset])
        else:
            # L2：input_ids 即前缀 hash 源（同 prompt → 同 page → 跨请求命中）。
            ids = list(input_ids or [])
            if len(ids) < base_offset:
                raise RuntimeError(
                    f"[DiffusionSglangBackend] input_ids too short for prefix: "
                    f"len={len(ids)} < base_offset={base_offset} "
                    f"(rid={rid} session={session_id})."
                )
            prefix_hashes = ids[:base_offset]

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
            "history_info" if self._enable_history_persist else "input_ids",
            prefix_hashes[:2], extend_hashes[:2],
        )

        # _alloc_kv_slots：prefix 完整匹配（缺失 raise）+ 只分配 extend 新页。
        slots, page_ids, new_pairs = self._alloc_kv_slots(
            memory_manager,
            session_id=session_id, rid=rid, page_size=page_size,
            history_hash_ids=history_hash_ids,
            prefix_len=base_offset, extend_len=extend_len,
            max_new_tokens=max_new_tokens,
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
            logger.info(
                "[DiffusionSglangBackend][KV-PUBLISH] rid=%s session=%s "
                "prefix_len=%d end_len=%d page_ids=%s slots=%s",
                rid, session_id, base_offset, base_offset + extend_len,
                publish_page_ids, publish_slots,
            )
            memory_manager.publish_global_params(
                "kv_cache", session_id, rid,
                publish_page_ids, publish_slots,
                prefix_len=base_offset,
                end_len=base_offset + extend_len,
            )

        # ── persist hash_ids into history_info (仅 L3) ─────────────────
        # Drives ``len(history_hash_ids)`` for the next round's step
        # validation + page_id chain. ``start_idx=base_offset`` means:
        # append at the boundary between this round's prefix and extend.
        # L2（_enable_history_persist=False）只 publish KV 不落 history：KV page
        # 已由上方 publish_global_params 发布，跨请求/跨 role 复用不依赖 history。
        if self._enable_history_persist:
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
        input_ids: Optional[List[int]] = None,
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

        # recompute-from-scratch：不申请 MM slot、不复用前缀。触发条件：
        #   - 未绑定 kv_cache（L1）/ 无前缀（base_offset<=0）/ 双向 attention latch。
        # 注意：cfg_factor!=1（经典 CFG=2）**不再**无条件走此路——见下方 mixed 分支。
        causal = bool(getattr(self, "_causal_attn", True))
        if not self._enable_kv_reuse or base_offset <= 0 or not causal:
            return SlotPlan(
                seq_lens=[n_tokens_per_row] * cfg_factor,
                extend_prefix_lens=[0] * cfg_factor,
                extend_seq_lens=[n_tokens_per_row] * cfg_factor,
                slot_ids=torch.arange(n_total, dtype=torch.int32, device=device),
                req_pool_indices=list(range(cfg_factor)),
                prefix_slot_ids=None,
                prefix_alloc=None,
            )

        # ── inter-round reuse: 前缀纯历史（由 LLM prefill 发布），当前整行是 extend。
        extend_len = n_tokens_per_row
        prefix_alloc = self._resolve_prefix_alloc_validate(
            self.memory_manager,
            session_id=session_id, rid=rid, page_size=ps,
            base_offset=base_offset, extend_len=extend_len,
            max_new_tokens=0, input_ids=input_ids,
        )
        prefill_len = base_offset + extend_len
        page_slots = list(prefix_alloc.slots)
        token_locs = torch.empty(prefill_len, dtype=torch.int32, device=device)
        for p in range(prefill_len):
            token_locs[p] = page_slots[p // ps] * ps + (p % ps)
        # cond 行前缀 slot（token 级）+ extend slot。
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
                prefix_slot_ids=cond_prefix_slots if base_offset > 0 else None,
                prefix_alloc=prefix_alloc,
            )

        # ── CFG=2 mixed plan：cond / uncond 各自**独立**复用前缀 KV。
        # ``_cfg_reuse_prefix``（默认 True）控制 uncond 行是否读前缀：
        #   ON：uncond 也复用 LLM 前缀，但拿**自己独立的一份**（残页独立 COW、extend
        #       独立 slot），与 cond 物理隔离——避免共享同一 COW 残页 slot。
        #   OFF：uncond 纯重算（extend_prefix_lens=0、不读前缀）。
        # 独立分配挂在子 rid ``f"{rid}-uncond"``（返回 SlotPlan.uncond_scratch_rid，由
        # generate_image 在 loop 后 release_tmp_cache 释放——框架只按主 rid 释放一次）。
        cond_row_prefix = cond_prefix_slots if base_offset > 0 else None
        if self._cfg_reuse_prefix and base_offset > 0:
            uncond_rid = f"{rid}-uncond"
            # 用**同一条前缀 hash 链**为 uncond 独立 match/alloc：残页独立 COW（自己的
            # 可写副本）+ extend 独立整页。_resolve_prefix_alloc_validate 复用同源
            # history_info，故命中同一 LLM 前缀 KV、但 COW 到 uncond 专属 slot。
            uncond_alloc = self._resolve_prefix_alloc_validate(
                self.memory_manager,
                session_id=session_id, rid=uncond_rid, page_size=ps,
                base_offset=base_offset, extend_len=extend_len,
                max_new_tokens=0, input_ids=input_ids,
            )
            u_page_slots = list(uncond_alloc.slots)
            u_locs = torch.empty(prefill_len, dtype=torch.int32, device=device)
            for p in range(prefill_len):
                u_locs[p] = u_page_slots[p // ps] * ps + (p % ps)
            uncond_prefix = u_locs[:base_offset].contiguous()
            uncond_extend = u_locs[base_offset:prefill_len].contiguous()
            slot_ids = torch.cat([cond_extend_slots, uncond_extend])
            prefix_slot_ids = torch.cat([cond_prefix_slots, uncond_prefix])
            extend_prefix_lens = [base_offset, base_offset]
            seq_lens = [prefill_len, prefill_len]
            uncond_scratch_rid = uncond_rid
        else:
            # uncond 纯重算：不读前缀、extend 独立向 MM 申请（子 rid，避免与 cond 碰撞
            # + 框架不自动释放 → 记 scratch_rid 供显式回收）。
            uncond_rid = f"{rid}-uncond"
            uncond_page_cnt = math.ceil(extend_len / ps)
            _um, uncond_new = self.memory_manager.alloc_global_params_by_page_ids(
                "kv_cache", [], alloc_num=uncond_page_cnt,
                last_page_need_copy=False, req_id=uncond_rid,
                session_id=session_id,
            )
            u_page_slots = list(uncond_new)[:uncond_page_cnt]
            uncond_extend = torch.empty(extend_len, dtype=torch.int32, device=device)
            for p in range(extend_len):
                uncond_extend[p] = u_page_slots[p // ps] * ps + (p % ps)
            slot_ids = torch.cat([cond_extend_slots, uncond_extend])
            prefix_slot_ids = cond_row_prefix
            extend_prefix_lens = [base_offset, 0]
            seq_lens = [prefill_len, extend_len]
            uncond_scratch_rid = uncond_rid
        logger.info(
            "[DiffusionSglangBackend] slot_plan reuse(cfg=2 mixed) rid=%s "
            "base_offset=%d extend_len=%d cfg_reuse_prefix=%s "
            "extend_prefix_lens=%s uncond_scratch_rid=%s",
            rid, base_offset, extend_len, self._cfg_reuse_prefix,
            extend_prefix_lens, uncond_scratch_rid,
        )
        return SlotPlan(
            seq_lens=seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=[extend_len, extend_len],
            slot_ids=slot_ids,
            req_pool_indices=[0, 1],
            prefix_slot_ids=prefix_slot_ids,
            prefix_alloc=prefix_alloc,
            uncond_scratch_rid=uncond_scratch_rid,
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
                "prompt_input_ids", "sampling_params", "input_extra_infos",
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
        ids_raw = norm.get("prompt_input_ids")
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
                f"input_params['prompt_input_ids'] missing or empty "
                f"(got {type(ids_raw).__name__})"
            )
        # On-the-wire formats accepted:
        #   - list-of-rows (legacy image_generate path; entry already
        #     emits 1 or 2 rows under ``input_ids``).
        #   - flat list[int] / 1-D Tensor (e2e path; cond row only,
        #     uncond comes through the parallel ``prompt_uncond_input_ids``
        #     / ``prompt_uncond_embs`` fields populated by graph).
        if not isinstance(ids_raw[0], (list, tuple)):
            ids_raw = [list(ids_raw)]
        else:
            ids_raw = [list(r) for r in ids_raw]
        # CFG=2 e2e path: pull uncond ids from the parallel graph field
        # and append as second row. prompt_embs concat happens further
        # below where input_embeds is staged.
        uncond_ids = norm.get("prompt_uncond_input_ids")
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
        # then degenerates to recompute-from-scratch when ``base_offset==0`` /
        # ``cfg_factor!=1`` / bidirectional, so the default path is unchanged.
        # ``base_offset`` (=``prefix_len``) comes from the same input field the
        # external-DiT path reads; 0 unless an upstream step populated it.
        base_offset = int(_lookup("prefix_len", 0))
        # L2 (no history_info) prefix hash 源：本请求 cond-row token ids。L3 走
        # history_info、忽略此项。ids_raw 是 list-of-rows（cfg=1→1 行、cfg=2→2 行），
        # 取 cond 行（第 0 行）。
        prefix_src_ids = list(ids_raw[0]) if ids_raw else []

        def _slot_plan_builder(*, n_tokens_per_row, cfg_factor, n_total, device):
            return self._build_slot_plan(
                session_id=session_id, rid=rid, base_offset=base_offset,
                n_tokens_per_row=int(n_tokens_per_row),
                cfg_factor=int(cfg_factor), n_total=int(n_total),
                device=device, input_ids=prefix_src_ids,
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

        for stage_name, stage in self._stages:
            with torch.no_grad():
                logger.info(
                    "[DiffusionSglangBackend.generate_image] running stage %r",
                    stage_name,
                )
                req = stage.forward(req, self.server_args)

        # ── interrupt gate ──────────────────────────────────────────────
        # cancel_generate flips each stage's ``interrupt`` between timesteps;
        # DenoisingStage breaks out mid-denoise, leaving partial/half-denoised
        # latents. Any KV written this round is half-baked and any history append
        # would desync the hash chain — so on interrupt we ABANDON both:
        # skip publish_and_persist entirely, yield nothing, return. The KV
        # slots were only overwritten in place (never published), so dropping
        # them here means the next round simply re-derives from the last
        # published prefix. Reset the flags so the stages are reusable.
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
                "session=%s — abandoning unpublished KV/history, no output",
                rid, session_id,
            )
            return

        latents = req.latents
        if latents is None:
            raise RuntimeError(
                "[DiffusionSglangBackend.generate_image] denoising "
                "stage returned req.latents is None"
            )

        # ── inter-round: register KV pages + extend history chain ───────
        # Runs AFTER the full denoise loop (never interrupted — guarded above)
        # so ``prefix.slots`` hold the final K/V the next round reuses (each
        # step overwrote in place; we never publish a mid-step KV). The stage
        # stashes the :class:`SlotPlan` it consumed on ``req.extra``; its
        # ``prefix_alloc`` is None on the recompute path (nothing to publish).
        slot_plan = req.extra.get("slot_plan") \
            if isinstance(getattr(req, "extra", None), dict) else None
        prefix_alloc = getattr(slot_plan, "prefix_alloc", None) \
            if slot_plan is not None else None
        if prefix_alloc is not None:
            self._publish_and_persist_kv(
                self.memory_manager,
                session_id=session_id, rid=rid, prefix=prefix_alloc,
            )
        # CFG=2 uncond 行独立分配的 scratch slot（子 rid）本轮用完即弃、不 publish；
        # 框架只按主 rid 释放一次，故须显式 release 子 rid 的 compute ref（否则泄漏
        # KV pool slot）。在整个 denoise loop 结束、KV 不再被读之后释放。
        uncond_scratch_rid = getattr(slot_plan, "uncond_scratch_rid", None) \
            if slot_plan is not None else None
        if uncond_scratch_rid:
            try:
                self.memory_manager.release_tmp_cache(
                    uncond_scratch_rid, session_id)
                logger.info(
                    "[DiffusionSglangBackend] released uncond scratch rid=%s",
                    uncond_scratch_rid,
                )
            except Exception as e:
                logger.warning(
                    "[DiffusionSglangBackend] release uncond scratch %s failed: %s",
                    uncond_scratch_rid, e,
                )
        # 本轮 extend 段的 hash + 总 step（= base_offset + extend_len）。**任何情况**
        # 都返回：inter-round 复用路径取自 prefix_alloc；recompute 路径（prefix_alloc
        # 为 None、无 MM slot）仍按实际 extend token 数合成 hash（base_offset=0），使
        # 下游拿到一致的 step 语义与可持久化的 extend hash 链。
        if prefix_alloc is not None:
            extend_hashes = list(prefix_alloc.history_hash_ids[
                prefix_alloc.base_offset:
                prefix_alloc.base_offset + prefix_alloc.extend_len
            ])
            total_step = prefix_alloc.base_offset + prefix_alloc.extend_len
        else:
            # recompute 路径（prefix_alloc=None）：SlotPlan 无 n_total 字段（BUG-1），
            # 从 ``extend_seq_lens[0]`` 取**单行**新 token 数（CFG=2 时两行等长、不取
            # sum 以免翻倍）。base_offset 记 slot_plan.extend_prefix_lens[0]（复用则
            # >0、纯 recompute 为 0），使 step 语义 = 前缀 + 本行 extend 与复用路径一致。
            row_extend = int(slot_plan.extend_seq_lens[0]) \
                if (slot_plan is not None and slot_plan.extend_seq_lens) else 0
            row_prefix = int(slot_plan.extend_prefix_lens[0]) \
                if (slot_plan is not None and slot_plan.extend_prefix_lens) else 0
            extend_hashes = self._synth_extend_hashes(
                session_id, row_prefix, row_extend)
            total_step = row_prefix + row_extend
        logger.info(
            "[DiffusionSglangBackend][KV-RETURN] rid=%s session=%s total_step=%d "
            "extend_hash_count=%d extend_hash_head=%s",
            rid, session_id, total_step, len(extend_hashes), extend_hashes[:2],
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
            # 本轮 extend hash 链 + 总 step（prefix_len + extend_len）——供下游/下一轮
            # 记账。任何路径都返回（见上）。
            # "extend_hash_ids": json.dumps(extend_hashes),
            "step": total_step,
            **shared_outputs,
        })

    def cancel_generate(self, session_id: str, rid: str) -> None:
        """Framework-invoked when a newer GC cancels this session's
        in-flight ``generate_image``.

        Diffusion is one-shot (no decode streaming, no pending_flush): the
        only cancellation point is the denoise loop. Flip every stage's
        ``interrupt`` flag; ``DenoisingStage.forward`` polls it between
        timesteps and breaks out cleanly, so the in-flight forward exits
        mid-denoise. The post-loop publish/persist is skipped because the
        interrupted forward returns no final latents.
        """
        logger.info(
            "[cancel_generate] session=%s rid=%s — signaling stage interrupt",
            session_id, rid,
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
          * ``enable_request_cache`` / ``enable_omni_kv_cache`` — DERIVED from
            the graph's global-param bindings (L1/L2/L3), force-written so a
            stale YAML value can't defeat the derivation;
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

        # enable_request_cache (0/1): request_cache buffers（含 history_info 多轮
        #   通路）。L3 或声明了 input_keys 时置 1。
        # enable_omni_kv_cache (0/1): 外部 MM-backed KV pool。L2+ 开、L1 关。
        # 由图里 global param 绑定派生，force-write（YAML 手写会被覆盖、失效）。
        backend_params["enable_request_cache"] = (
            1 if (self._cache_level == 3 or self.input_keys) else 0
        )
        backend_params["enable_omni_kv_cache"] = 1 if self._cache_level >= 2 else 0

        # Inject the subclass-declared model class as ``omni_architectures``
        # (preserve any operator-set config patches like ``v_head_dim``).
        if self._LLM_BACKBONE_MODEL_CLASS:
            arch_name = self._LLM_BACKBONE_MODEL_CLASS.rpartition(".")[2] \
                or self._LLM_BACKBONE_MODEL_CLASS
            override_args = dict(backend_params.get("json_model_override_args") or {})
            override_args.setdefault("omni_architectures", [arch_name])
            backend_params["json_model_override_args"] = override_args

        # ── Phase-0 correctness latch (recorded, not refused) ──────────
        # Prefix-KV reuse across rounds is numerically correct ONLY under causal
        # text attention. The triton backend latches DECODER_BIDIRECTIONAL ON
        # iff ``disable_cuda_graph AND chunked_prefill_size == -1``: -1 →
        # bidirectional (text attends to image-latent tokens → text-prefix KV
        # mutates → reuse INCORRECT); != -1 → causal → reuse correct. We don't
        # refuse — ``_build_slot_plan`` consults ``self._causal_attn`` and falls
        # back to recompute under the bidirectional latch, so a bidirectional
        # config simply never reuses rather than producing wrong images.
        _cps = int(backend_params.get("chunked_prefill_size", 0) or 0)
        _dcg = bool(backend_params.get("disable_cuda_graph", False))
        self._causal_attn = not (_dcg and _cps == -1)
        logger.info(
            "[%s] attention latch: disable_cuda_graph=%s chunked_prefill_size=%s "
            "→ causal=%s (prefix-KV reuse %s)",
            type(self).__name__, _dcg, _cps, self._causal_attn,
            "active when prefix_len>0" if self._causal_attn
            else "disabled — bidirectional, recompute only",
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
