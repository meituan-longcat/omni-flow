# SPDX-License-Identifier: Apache-2.0
"""LLM backbone for diffusion pipelines.

Drives a sglang.srt-style transformer (e.g. HunyuanImage-3 LLM) from a
diffusion role. Same multi-process layout the LLM-serving role uses
(``Engine`` → Scheduler subprocesses → ModelRunner +
KV pool + cuda graph). The diffusion role calls
``backbone.forward(...)`` instead of ``engine.generate(...)``; the call
fans out through ``Engine.collective_rpc("forward_for_diffusion",
spec=...)`` to every Scheduler, which dispatches into the hook
installed by
:meth:`omni_flow.compute_flow.diffusion.request_cache.RequestCache.register_scheduler_endpoints`.
That subclass is selected via the same ``REQUEST_CACHE_MODULE_PATH`` env
sglang already reads for KV/weight sharing; the diffusion role's
``sglang_backend`` sets it to
``omni_flow.compute_flow.diffusion.request_cache``.

Tensor I/O is out-of-band via CUDA IPC handles (see
:class:`omni_flow.data_flow.ipc_meta.IpcMeta`):

  * Parent allocates input/output tensors in its **own** cuda process. Inputs
    get one independently reference-counted ``IpcMeta`` per RPC consumer;
    only the final pipeline stage's TP rank 0 receives the output handle.
  * Worker subprocess does ``IpcMeta.from_dict(...).to_tensor()`` to
    rebuild a tensor view onto the same physical CUDA memory, runs
    ``model_runner.forward``, writes hidden_states into the output
    view (rank-0 only), then drops its view.
  * Parent reads the output tensor and ``del``-s it after the
    diffusion stage consumed the data, so the underlying CUDA buffer
    is freed once both ends have released their refs.

This avoids the MemoryManager round-trip (no ``__OMNI_FLOW_ROLE__`` env
required, no MM service dependency).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, List, Optional

from omni_flow.compute_flow.utils.sglang_runtime import (
    bootstrap_bundled_sglang,
    validate_sglang_runtime_contract,
)


# ─── sglang env injection (must happen before sglang imports) ──────────
# sglang's ``ModelRegistry`` (in ``sglang/srt/models/registry.py``) reads
# ``SGLANG_EXTERNAL_MODEL_PACKAGE`` at *module-import time* — once and
# only once, in every Scheduler subprocess as well (the value is inherited
# across the multiprocessing fork). If we set it inside ``__init__`` it's
# already too late: any earlier ``from sglang.srt...`` import (including
# transitive ones from ``omni_flow.data_flow.ipc_meta``) has already
# pulled the registry shim.
#
# Same rationale as the ``REQUEST_CACHE_MODULE_PATH`` setdefault in
# ``omni_flow.compute_flow.diffusion.sglang_backend`` and in the LLM-role
# ``omni_flow.compute_flow.llm.sglang_backend`` — kept at module top-
# level so any code path that ends up using ``SrtModelRunnerBackbone``
# (including standalone test entry points like ``test_llm_backbone.py``)
# inherits the registration.
# os.environ.setdefault(
#     "SGLANG_EXTERNAL_MODEL_PACKAGE",
#     "omni_flow.compute_flow.llm.models",
# )
_SGLANG_BOOTSTRAP = bootstrap_bundled_sglang(
    "omni_flow.compute_flow.diffusion.request_cache",
)
# DiT mode is the whole reason this backbone exists. Anyone importing
# llm_backbone is by definition driving a diffusion-flavored forward
# (text-only smoke is just the warm-up case). Flip the model-class
# self-check (``HunyuanImage3ForCausalLM._dit_enabled``) so its forward
# routes through ``_dit_pre_forward`` / ``_dit_post_forward`` whenever
# ``forward_batch.extra["images"]`` is present, and so its __init__
# instantiates the DiT submodules (patch_embed / time_embed /
# final_layer / etc.) instead of skipping their weights at load time.
os.environ.setdefault("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "1")


import torch

from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)

def _serialize_for_consumers(
    tensor: torch.Tensor, name: str, consumer_count: int,
) -> List[Dict[str, Any]]:
    return [
        meta.to_dict()
        for meta in IpcMeta.from_tensor_for_consumers(
            tensor, name, consumer_count,
        )
    ]


def _rpc_consumer_index(model_runner: Any) -> int:
    """Return the process index used by SGLang's collective-RPC topology."""
    return (
        int(model_runner.pp_rank) * int(model_runner.tp_size)
        + int(model_runner.tp_rank)
    )


def _is_rpc_output_writer(model_runner: Any) -> bool:
    """Whether this collective-RPC consumer owns the final model output."""
    return (
        int(model_runner.tp_rank) == 0
        and int(model_runner.pp_rank) == int(model_runner.pp_size) - 1
    )


# ═════════════════════════════════════════════════════════════════════
# ForwardSpec — RPC payload (parent → Scheduler subprocesses)
# ═════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class ForwardSpec:
    """Per-step forward request.

    Core fields map 1:1 to ``sglang.srt.ForwardBatch``. Tensor I/O is
    carried as ``IpcMeta.to_dict()`` payloads:
      ``input_ids_meta``     — one input_ids CUDA IPC handle per RPC consumer
      ``slot_ids_meta``      — one KV-slot CUDA IPC handle per RPC consumer
      ``output_meta``        — pre-allocated hidden_states buffer
      ``model_extras``       — diffusion-specific extras; tensor values are
                               per-consumer IpcMeta lists, scalars pass through
      ``input_embeds_meta``  — optional pre-computed input_embeds
                               (text_emb output from llm.get_embedding,
                               含 vision Role 替换好的 image_embeds 行).
                               When set, ``model.forward`` skips its own
                               ``embed_tokens(input_ids)`` step. ``input_ids``
                               itself stays required because ``_dit_pre_forward``
                               needs it to find ``<img>`` placeholder
                               positions for cond image / DiT patch
                               scatter logic.
      ``prefix_slot_ids_meta`` — optional flat KV-pool slot indices of the
                               already-resident prefix tokens, concatenated
                               per row (length == sum(extend_prefix_lens)).
                               Present only when prefix KV reuse is active
                               (some ``extend_prefix_lens[i] > 0``); the
                               worker writes ``req_to_token`` from it +
                               ``out_cache_loc`` so the attention kernel can
                               gather prefix KV. ``None`` → legacy
                               recompute-from-scratch path (req_to_token
                               untouched).
    """
    input_ids_meta: List[Dict[str, Any]]
    output_meta: Dict[str, Any]
    slot_ids_meta: List[Dict[str, Any]]
    forward_mode: str  # "extend" | "decode"
    batch_size: int
    seq_lens: List[int]
    extend_seq_lens: List[int]
    extend_prefix_lens: List[int]
    req_pool_indices: List[int]
    capture_hidden_mode: str = "all"  # "all" | "last"
    model_extras: Dict[str, Any] = dataclasses.field(default_factory=dict)
    rid: str = ""
    input_embeds_meta: Optional[List[Dict[str, Any]]] = None
    prefix_slot_ids_meta: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ForwardSpec":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in payload.items() if k in known})

    def validate(self) -> None:
        if self.forward_mode not in ("extend", "decode"):
            raise ValueError(f"forward_mode must be 'extend'|'decode': {self.forward_mode!r}")
        if self.capture_hidden_mode not in ("all", "last"):
            raise ValueError(f"capture_hidden_mode must be 'all'|'last': {self.capture_hidden_mode!r}")
        bs = self.batch_size
        for k in ("seq_lens", "extend_seq_lens", "extend_prefix_lens", "req_pool_indices"):
            v = getattr(self, k)
            if len(v) != bs:
                raise ValueError(f"len({k})={len(v)} != batch_size={bs}")
        for i, (sl, pl, el) in enumerate(zip(
            self.seq_lens, self.extend_prefix_lens, self.extend_seq_lens,
        )):
            if sl != pl + el:
                raise ValueError(
                    f"row {i}: seq_lens({sl}) != extend_prefix_lens({pl}) + extend_seq_lens({el})"
                )
        if self.forward_mode == "decode":
            for i, el in enumerate(self.extend_seq_lens):
                if el != 1:
                    raise ValueError(
                        f"decode mode: extend_seq_lens[{i}]={el} (must be 1)"
                    )
        # When prefix slots are supplied, at least one row must claim a
        # prefix; conversely a non-zero total prefix without slots means
        # the worker has nothing to write into req_to_token → attention
        # would read stale/garbage prefix KV. Catch both mismatches early.
        total_prefix = sum(int(x) for x in self.extend_prefix_lens)
        if self.prefix_slot_ids_meta is not None and total_prefix == 0:
            raise ValueError(
                "prefix_slot_ids_meta supplied but sum(extend_prefix_lens)==0"
            )
        if self.prefix_slot_ids_meta is None and total_prefix > 0:
            raise ValueError(
                "sum(extend_prefix_lens)>0 but prefix_slot_ids_meta is missing"
            )


# ═════════════════════════════════════════════════════════════════════
# Parent-process API
# ═════════════════════════════════════════════════════════════════════


class SrtModelRunnerBackbone:
    """Engine-backed LLM backbone used by diffusion stages.

    Construct with ``backend_params`` (LLM-style dict, identical to the
    LLM ``SglangBackend`` YAML shape) — internally delegates to
    :func:`omni_flow.compute_flow.utils.sglang_init.build_server_args_from_backend_params`
    so both roles produce the same ``ServerArgs``.

    Model arch selection is now driven by ``backend_params``'s
    ``json_model_override_args.omni_architectures`` field — the caller
    (typically :meth:`DiffusionSglangBackend._maybe_build_llm_backbone`)
    injects the desired arch name there, sglang's ``get_config`` merges
    it into ``hf_config`` and ``get_model_architecture`` resolves it
    through ``ModelRegistry``. No env-var indirection.
    """

    def __init__(
        self,
        *,
        backend_params: Dict[str, Any],
    ):
        from omni_flow.compute_flow.utils.sglang_init import (
            build_server_args_from_backend_params,
        )
        server_args, model_config, _host_ip = (
            build_server_args_from_backend_params(backend_params)
        )
        if hasattr(server_args, "skip_tokenizer_init"):
            server_args.skip_tokenizer_init = True

        self._server_args = server_args
        self._model_config = model_config
        self._tp_size = int(server_args.tp_size)
        pp_size = int(server_args.pp_size)
        # collective_rpc reaches every TP rank in every PP stage of its
        # scheduler group. Attention-DP, EP and CP ranks are already part of
        # that TP world; independent Engine-level DP replicas are separate RPC
        # groups and therefore are not additional consumers of this call.
        self._consumer_count = self._tp_size * pp_size
        self._device = torch.device(
            f"cuda:{int(getattr(server_args, 'base_gpu_id', 0) or 0)}"
        )
        self._engine = None
        self._loaded = False

    # ── load / unload ───────────────────────────────────────────────

    def load_model(self) -> None:
        if self._loaded:
            return

        # Re-assert the role-specific selector for subprocesses spawned by
        # Engine. If another adapter was already frozen in the parent shim,
        # the capability check below rejects it before model weights load.
        # os.environ.setdefault(
        #     "SGLANG_EXTERNAL_MODEL_PACKAGE",
        #     "omni_flow.compute_flow.llm.models",
        # )
        os.environ["REQUEST_CACHE_MODULE_PATH"] = (
            "omni_flow.compute_flow.diffusion.request_cache"
        )
        os.environ["REQUEST_CACHE_CLASS_NAME"] = "RequestCache"

        from sglang.srt.entrypoints.engine import Engine

        _request_cache_enabled = bool(
            getattr(self._server_args, "enable_request_cache", False)
        )
        _external_kv_enabled = bool(
            getattr(self._server_args, "enable_omni_kv_cache", False)
        )
        validate_sglang_runtime_contract(
            _SGLANG_BOOTSTRAP,
            server_args=self._server_args,
            engine_cls=Engine,
            require_request_cache=_request_cache_enabled,
            require_external_kv=_external_kv_enabled,
            require_diffusion_hooks=True,
        )
        # Engine.__init__ calls signal.signal(...) (main-thread only).
        # Same dance as the LLM role to survive Ray async actor init.
        import signal as _sig, threading as _th
        _orig_signal = _sig.signal

        def _safe(signum, handler):
            if _th.current_thread() is _th.main_thread():
                return _orig_signal(signum, handler)

        _sig.signal = _safe
        try:
            # Refresh after all validation/import work and immediately before
            # Engine construction.  The launch-time probe can otherwise be
            # stale by the time this co-located diffusion backbone binds it.
            from omni_flow.compute_flow.utils.sglang_init import (
                refresh_single_node_dist_init_addr,
            )
            refresh_single_node_dist_init_addr(self._server_args)
            self._engine = Engine(server_args=self._server_args)
        finally:
            _sig.signal = _orig_signal

        # Pull rank-0 scheduler info into model_config for downstream stages.
        sched = getattr(self._engine, "_scheduler_init_result", None)
        if sched is not None and sched.scheduler_infos:
            for k, v in dict(sched.scheduler_infos[0]).items():
                self._model_config.setdefault(k, v)

        self._engine.collective_rpc("diffusion_backbone_ping")
        self._loaded = True
        logger.info(
            "[backbone] ready: tp_size=%d device=%s",
            self._tp_size, self._device,
        )

    def unload(self) -> None:
        if not self._loaded:
            return
        try:
            self._engine.shutdown()
        except Exception as e:
            logger.warning("[backbone] engine.shutdown() failed: %s", e)
        self._engine = None
        self._loaded = False

    # ── accessors ───────────────────────────────────────────────────

    @property
    def engine(self):
        return self._engine

    @property
    def model_config(self) -> Dict[str, Any]:
        return self._model_config

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tp_size(self) -> int:
        return self._tp_size

    def is_healthy(self) -> bool:
        """轻量健康检查：引擎已加载时，校验 sglang Engine 的 scheduler /
        detokenizer 子进程是否仍存活。

        子进程崩溃（如 NCCL 超时触发 C++ std::terminate）时 Python 异常处理器
        不会运行，父 actor 进程会沦为僵尸服务——本检查让上层 Role.is_alive()
        能据此返回 False 并触发重启。任何无法确定的情况一律返回 True，避免误判
        导致无谓重启。
        """
        if not self._loaded or self._engine is None:
            return True
        try:
            tm = getattr(self._engine, "tokenizer_manager", None)
            watchdog = getattr(tm, "_subprocess_watchdog", None)
            procs = getattr(watchdog, "_processes", None)
            if not procs:
                return True
            for proc in procs:
                # 与 sglang SubprocessWatchdog 一致：存活或干净退出(exitcode==0)
                # 视为正常；非零退出码即为崩溃。
                if not (proc.is_alive() or proc.exitcode == 0):
                    logger.error(
                        "[backbone] sglang subprocess pid=%s crashed (exitcode=%s)",
                        proc.pid, proc.exitcode,
                    )
                    return False
        except Exception as e:
            logger.debug("[backbone] is_healthy check skipped: %s", e)
        return True

    # ── per-step forward ────────────────────────────────────────────

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        seq_lens: List[int],
        extend_prefix_lens: List[int],
        extend_seq_lens: List[int],
        slot_ids: torch.Tensor,
        req_pool_indices: List[int],
        forward_mode: str = "extend",
        capture_hidden_mode: str = "all",
        output_num_tokens: Optional[int] = None,
        output_dtype: torch.dtype = torch.bfloat16,
        output_shape: Optional[List[int]] = None,
        extras: Optional[Dict[str, torch.Tensor]] = None,
        rid: str = "",
        input_embeds: Optional[torch.Tensor] = None,
        prefix_slot_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one forward across all TP workers; return rank-0
        hidden_states (caller owns the returned tensor — `del` it after
        consuming the data so the CUDA buffer can be freed).

        Tensor extras (latents / attention_mask / ...) are passed via
        ``extras`` kwarg as plain torch tensors; scalars (guidance,
        first_step, cfg_distilled flags, ...) go through unchanged.

        ``output_shape`` (optional): explicit output buffer shape —
        normally ``(output_num_tokens, hidden_size)``, but DiT-mode
        forwards return a flat ``(latent_channels * H * W, 1)``
        prediction from ``_dit_post_forward`` which doesn't fit the
        text-mode shape. Caller passes the exact shape they expect.
        """
        if not self._loaded:
            raise RuntimeError("[backbone] not loaded; call load_model() first")
        if output_num_tokens is None:
            output_num_tokens = int(input_ids.shape[0])

        hidden_size = int(self._model_config.get("hidden_size") or 0)
        if hidden_size <= 0:
            raise RuntimeError(
                "[backbone] hidden_size missing from model_config"
            )

        if output_shape is None:
            output_shape = (output_num_tokens, hidden_size)
        # Allocate the output buffer in our own cuda context.
        output_tensor = torch.empty(
            tuple(output_shape),
            dtype=output_dtype, device=self._device,
        )

        # Pack tensors as IpcMeta dicts. ``input_ids`` and ``slot_ids``
        # may already live on cuda; if so the call is just an IPC
        # handle export, not a copy.
        input_ids = input_ids.to(self._device, non_blocking=True)
        slot_ids = slot_ids.to(self._device, non_blocking=True)

        wire_extras: Dict[str, Any] = {}
        for k, v in (extras or {}).items():
            if isinstance(v, torch.Tensor):
                v_cuda = v.to(self._device, non_blocking=True)
                wire_extras[k] = _serialize_for_consumers(
                    v_cuda, f"extra_{k}", self._consumer_count,
                )
            else:
                wire_extras[k] = v

        # Optional pre-computed input_embeds path (e2e TI2I flow):
        # llm.get_embedding has already merged image_embeds into the
        # text embedding rows; ship those via IPC and let the worker
        # bypass model.embed_tokens(input_ids).
        input_embeds_meta_dict = None
        if input_embeds is not None:
            input_embeds = input_embeds.to(self._device, non_blocking=True)
            input_embeds_meta_dict = _serialize_for_consumers(
                input_embeds, "input_embeds", self._consumer_count,
            )

        # Optional prefix-KV reuse: flat slot ids of the resident prefix
        # tokens (concat per row). Worker writes req_to_token from these +
        # out_cache_loc so attention gathers prefix KV. Absent → legacy
        # recompute-from-scratch (req_to_token untouched).
        prefix_slot_ids_meta_dict = None
        if prefix_slot_ids is not None:
            prefix_slot_ids = prefix_slot_ids.to(self._device, non_blocking=True)
            prefix_slot_ids_meta_dict = _serialize_for_consumers(
                prefix_slot_ids, "prefix_slot_ids", self._consumer_count,
            )

        spec = ForwardSpec(
            input_ids_meta=_serialize_for_consumers(
                input_ids, "input_ids", self._consumer_count,
            ),
            output_meta=IpcMeta.from_tensor(output_tensor, "hidden_out").to_dict(),
            slot_ids_meta=_serialize_for_consumers(
                slot_ids, "slot_ids", self._consumer_count,
            ),
            forward_mode=forward_mode,
            batch_size=len(seq_lens),
            seq_lens=list(seq_lens),
            extend_seq_lens=list(extend_seq_lens),
            extend_prefix_lens=list(extend_prefix_lens),
            req_pool_indices=list(req_pool_indices),
            capture_hidden_mode=capture_hidden_mode,
            model_extras=wire_extras,
            rid=rid,
            input_embeds_meta=input_embeds_meta_dict,
            prefix_slot_ids_meta=prefix_slot_ids_meta_dict,
        )
        spec.validate()

        try:
            self._engine.collective_rpc(
                "forward_for_diffusion", spec=spec.to_dict(),
            )
        except Exception:
            # On RPC failure the output tensor is unwritten — drop it
            # before bubbling up so we don't leak the CUDA alloc.
            del output_tensor
            raise

        # Output is now populated by rank-0. Caller is responsible for
        # ``del``-ing it after consuming the data.
        return output_tensor


# ═════════════════════════════════════════════════════════════════════
# Scheduler-side helpers — used by the hook installed in
# ``omni_flow.compute_flow.diffusion.request_cache.RequestCache.register_scheduler_endpoints``
# ═════════════════════════════════════════════════════════════════════


def _resolve_extras(
    extras: Dict[str, Any],
    consumer_index: int,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert IpcMeta dicts to tensor views; pass scalars/lists
    through unchanged. One-level dict nesting allowed.

    ``consumer_index`` selects that process's independently reference-counted
    CUDA IPC handle. ``device`` (when provided) migrates each tensor onto
    that device. ``IpcMeta.to_tensor`` always returns on the parent's
    cuda device (typically cuda:0); under TP > 1 each scheduler worker
    lives on cuda:N and must move the tensor to N before handing it to
    the model. Passing ``device=None`` keeps the legacy behaviour
    (raw IPC view, no migration).
    """
    out: Dict[str, Any] = {}
    for k, v in extras.items():
        if (
            isinstance(v, list)
            and len(v) > consumer_index
            and isinstance(v[consumer_index], dict)
            and "buffer_name" in v[consumer_index]
        ):
            t = IpcMeta.from_dict(v[consumer_index]).to_tensor()
            if device is not None:
                t = t.to(device, non_blocking=True)
            out[k] = t
        else:
            out[k] = v
    return out


def _engine_slot_ids(slot_ids, model_runner):
    """Translate MM actor token slots to SGLang's dummy-page-offset address space."""
    # ModelRunner exposes the allocator under this name.  Keep the legacy
    # fallback for lightweight integrations, but do not let it shadow the
    # allocator actually consumed by SGLang attention backends.
    allocator = getattr(model_runner, "token_to_kv_pool_allocator", None)
    if allocator is None:
        allocator = getattr(model_runner, "kv_allocator", None)
    dummy_pages = int(getattr(allocator, "dummy_page_offset", 0) or 0)
    page_size = int(getattr(allocator, "page_size", 1) or 1)
    if dummy_pages:
        return slot_ids + dummy_pages * page_size
    return slot_ids


def _build_forward_batch(spec: ForwardSpec, input_ids, slot_ids, model_runner, device):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode

    # Parent/MM slots are relative to the real KV region. SGLang reserves one
    # or more leading dummy pages, normally translated by OmniKVAllocator; this
    # Scheduler-bypass path must perform the same translation explicitly.
    slot_ids = _engine_slot_ids(slot_ids, model_runner)
    fmode = ForwardMode.EXTEND if spec.forward_mode == "extend" else ForwardMode.DECODE
    cmode = CaptureHiddenMode.FULL if spec.capture_hidden_mode == "all" else CaptureHiddenMode.LAST

    seq_lens_cpu = torch.tensor(spec.seq_lens, dtype=torch.int32)
    extend_seq_lens_cpu = torch.tensor(spec.extend_seq_lens, dtype=torch.int32)
    extend_prefix_lens_cpu = torch.tensor(spec.extend_prefix_lens, dtype=torch.int32)

    # ``ForwardBatch.positions`` is normally populated by sglang's
    # ScheduleBatch.prepare_for_extend / prepare_for_decode pipeline,
    # which we bypass by going directly into ``model_runner.forward``.
    # ``forward_extend`` then dereferences it (``forward_batch.positions``
    # is passed straight as the ``positions`` arg to model.forward), and
    # nearly every model class calls ``positions.dim()`` somewhere — so
    # ``None`` here surfaces as ``AttributeError: 'NoneType' object has
    # no attribute 'dim'``. Build the standard 1-D positions tensor
    # ourselves: per request, ``positions = arange(prefix_len, prefix_len
    # + extend_len)``, concatenated across the (single-request) batch.
    pos_chunks = []
    for prefix_len, extend_len in zip(spec.extend_prefix_lens, spec.extend_seq_lens):
        pos_chunks.append(
            torch.arange(int(prefix_len), int(prefix_len) + int(extend_len),
                         dtype=torch.int64)
        )
    positions = torch.cat(pos_chunks).to(device, non_blocking=True)

    return ForwardBatch(
        forward_mode=fmode,
        batch_size=spec.batch_size,
        input_ids=input_ids,
        positions=positions,
        req_pool_indices=torch.tensor(spec.req_pool_indices, dtype=torch.int32, device=device),
        seq_lens=seq_lens_cpu.to(device, non_blocking=True),
        out_cache_loc=slot_ids,
        seq_lens_sum=int(sum(spec.seq_lens)),
        seq_lens_cpu=seq_lens_cpu,
        extend_seq_lens=extend_seq_lens_cpu.to(device, non_blocking=True),
        extend_seq_lens_cpu=extend_seq_lens_cpu,
        extend_prefix_lens=extend_prefix_lens_cpu.to(device, non_blocking=True),
        extend_prefix_lens_cpu=extend_prefix_lens_cpu,
        return_logprob=False,
        capture_hidden_mode=cmode,
        req_to_token_pool=model_runner.req_to_token_pool,
        token_to_kv_pool=model_runner.token_to_kv_pool,
        attn_backend=model_runner.attn_backend,
    )


def _write_req_to_token(spec, fb, prefix_slot_ids, model_runner) -> None:
    """Populate ``req_to_token`` for prefix-KV reuse (worker-side).

    The backbone bypasses sglang's Scheduler, so ``req_to_token`` — the
    per-request map from logical token position → KV-pool slot id that the
    attention kernel reads to gather prefix K/V — is never written by the
    normal ``prepare_for_extend`` pipeline. With ``prefix_len == 0`` that's
    fine (nothing to gather). When a row carries a non-zero prefix we must
    fill, per request row ``r`` at ``req_pool_indices[r]``:

      * ``[0:prefix_len]``        ← ``prefix_slot_ids`` slice for this row
      * ``[prefix_len:seq_len]``  ← ``out_cache_loc`` slice (the freshly
                                     allocated extend slots, == fb.out_cache_loc)

    ``prefix_slot_ids`` is the flat per-row concatenation of resident
    prefix slot ids (length == sum(extend_prefix_lens)); ``fb.out_cache_loc``
    is the flat per-row concatenation of extend slot ids (length ==
    sum(extend_seq_lens)). Both are sliced by walking the per-row lengths.

    No-op when every ``extend_prefix_lens`` is 0 (guarded by the caller).
    """
    req_to_token = model_runner.req_to_token_pool.req_to_token
    out_cache_loc = fb.out_cache_loc
    device = req_to_token.device
    if prefix_slot_ids is not None:
        prefix_slot_ids = _engine_slot_ids(
            prefix_slot_ids.to(device, non_blocking=True), model_runner
        )
    expected_prefix_slots = sum(int(x) for x in spec.extend_prefix_lens)
    actual_prefix_slots = (
        int(prefix_slot_ids.numel()) if prefix_slot_ids is not None else 0
    )
    if actual_prefix_slots != expected_prefix_slots:
        raise RuntimeError(
            "[backbone] prefix slot count mismatch: "
            f"expected={expected_prefix_slots}, actual={actual_prefix_slots}"
        )
    out_cache_loc = out_cache_loc.to(device, non_blocking=True)

    prefix_off = 0  # cursor into the flat prefix_slot_ids
    extend_off = 0  # cursor into the flat out_cache_loc
    for r in range(spec.batch_size):
        prefix_len = int(spec.extend_prefix_lens[r])
        extend_len = int(spec.extend_seq_lens[r])
        req_idx = int(spec.req_pool_indices[r])
        if prefix_len > 0:
            if prefix_slot_ids is None:
                raise RuntimeError(
                    f"[backbone] row {r} has prefix_len={prefix_len} but no "
                    "prefix_slot_ids supplied"
                )
            req_to_token[req_idx, :prefix_len] = prefix_slot_ids[
                prefix_off : prefix_off + prefix_len
            ]
        req_to_token[req_idx, prefix_len : prefix_len + extend_len] = (
            out_cache_loc[extend_off : extend_off + extend_len]
        )
        prefix_off += prefix_len
        extend_off += extend_len
