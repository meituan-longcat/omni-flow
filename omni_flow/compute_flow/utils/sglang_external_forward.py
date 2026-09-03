# SPDX-License-Identifier: Apache-2.0
"""Scheduler-neutral external-forward transport for a resident SRT model.

Drives a sglang.srt-style transformer (e.g. HunyuanImage-3 LLM) from a
external-forward role. Same multi-process layout the LLM-serving role uses
(``Engine`` → one Scheduler subprocess per TP rank → full ModelRunner +
KV pool + cuda graph). The external-forward role calls
``backbone.forward(...)`` instead of ``engine.generate(...)``; the call
fans out through ``Engine.collective_rpc("external_forward",
spec=...)`` to every Scheduler, which dispatches into the hook
installed by
:meth:`omni_flow.compute_flow.utils.sglang_external_forward_cache.RequestCache.register_scheduler_endpoints`.
That subclass is selected via the same ``REQUEST_CACHE_MODULE_PATH`` env
sglang already reads for KV/weight sharing; the external-forward role's
``sglang_backend`` sets it to
``omni_flow.compute_flow.utils.sglang_external_forward_cache``.

Tensor I/O is out-of-band via CUDA IPC handles (see
:class:`omni_flow.data_flow.ipc_meta.IpcMeta`):

  * Parent allocates input/output tensors in its **own** cuda
    process, packs them as ``IpcMeta`` dicts (one ``reduce_tensor``
    handle per tensor), and ships them inside the spec.
  * Worker subprocess does ``IpcMeta.from_dict(...).to_tensor()`` to
    rebuild a tensor view onto the same physical CUDA memory, runs
    ``model_runner.forward``, writes hidden_states into the output
    view (one configured TP rank), then drops its view.
  * Parent reads the output tensor and ``del``-s it after the
    diffusion stage consumed the data, so the underlying CUDA buffer
    is freed once both ends have released their refs.

This avoids the MemoryManager round-trip (no ``__OMNI_FLOW_ROLE__`` env
required, no MM service dependency); the cost is one ``reduce_tensor``
call per tensor per forward — that's a few microseconds.
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence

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
# Same rationale as the ``REQUEST_CACHE_MODULE_PATH`` selector in the LLM role
# ``omni_flow.compute_flow.llm.sglang_backend`` — kept at module top-
# level so any code path that ends up using ``SglangExternalForwardRuntime``
# (including standalone test entry points like ``test_llm_backbone.py``)
# inherits the registration.
# os.environ.setdefault(
#     "SGLANG_EXTERNAL_MODEL_PACKAGE",
#     "omni_flow.compute_flow.llm.models",
# )
_SGLANG_BOOTSTRAP = bootstrap_bundled_sglang(
    "omni_flow.compute_flow.utils.sglang_external_forward_cache",
)


import torch

from omni_flow.compute_flow.utils.flow_match import batched_flow_euler_step
from omni_flow.data_flow.ipc_meta import IpcMeta
from omni_flow.data_flow.memory_manager_client import (
    synchronize_output_tensors_for_publication,
)
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# Reserved external-forward extras for final-only flow-matching loop lowering.
# They intentionally describe solver semantics rather than a model family, so
# image/video/action adapters can share the same single-RPC worker fast path.
FLOW_EULER_SIGMAS_KEY = "_omni_flow_flow_euler_sigmas"
FLOW_EULER_DELTAS_KEY = "_omni_flow_flow_euler_deltas"
FLOW_EULER_STATE_KEY = "_omni_flow_flow_euler_state"
FLOW_EULER_MODEL_INPUT_KEY = "_omni_flow_flow_euler_model_input"
FLOW_EULER_MODEL_TIMESTEP_KEY = "_omni_flow_flow_euler_model_timestep"


def build_flow_euler_extras(
    extras: Dict[str, Any],
    *,
    state: torch.Tensor,
    model_input_key: str,
    model_timestep_key: str = "timesteps",
    sigmas: Sequence[Sequence[float]],
    deltas: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Attach a model-neutral resident flow-Euler loop to forward extras.

    The state may be actions, image latents, or video latents with any
    ``[batch, ...]`` shape. ``model_input_key`` is the only model mapping: the
    scheduler worker installs the evolving state and schedule value under the
    supplied model keys before each forward and writes the final state to the
    ordinary output buffer.
    """

    if not torch.is_tensor(state) or state.ndim < 1 or int(state.shape[0]) < 1:
        raise ValueError("flow-Euler state must be a non-empty [batch, ...] tensor")
    if not isinstance(model_input_key, str) or not model_input_key.strip():
        raise ValueError("flow-Euler model_input_key must be non-empty")
    if not isinstance(model_timestep_key, str) or not model_timestep_key.strip():
        raise ValueError("flow-Euler model_timestep_key must be non-empty")
    reserved = {
        FLOW_EULER_SIGMAS_KEY,
        FLOW_EULER_DELTAS_KEY,
        FLOW_EULER_STATE_KEY,
        FLOW_EULER_MODEL_INPUT_KEY,
        FLOW_EULER_MODEL_TIMESTEP_KEY,
    }
    if model_input_key in reserved or model_timestep_key in reserved:
        raise ValueError("flow-Euler model keys must not be reserved keys")
    if model_input_key == model_timestep_key:
        raise ValueError("flow-Euler model input and timestep keys must differ")
    model_collision = {model_input_key, model_timestep_key}.intersection(extras)
    if model_collision:
        raise ValueError(
            f"flow-Euler extras contain model-owned keys: {sorted(model_collision)}"
        )
    collision = reserved.intersection(extras)
    if collision:
        raise ValueError(
            f"flow-Euler extras contain reserved keys: {sorted(collision)}"
        )
    try:
        sigma_rows = [list(map(float, row)) for row in sigmas]
        delta_rows = [list(map(float, row)) for row in deltas]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "flow-Euler sigmas/deltas must be finite [steps, batch] matrices"
        ) from exc
    batch_size = int(state.shape[0])
    if (
        not sigma_rows
        or len(sigma_rows) != len(delta_rows)
        or any(len(row) != batch_size for row in sigma_rows)
        or any(len(row) != batch_size for row in delta_rows)
        or not all(
            math.isfinite(value)
            for rows in (sigma_rows, delta_rows)
            for row in rows
            for value in row
        )
    ):
        raise ValueError(
            "flow-Euler sigmas/deltas must be finite [steps, batch] matrices"
        )
    result = dict(extras)
    result.update(
        {
            FLOW_EULER_SIGMAS_KEY: sigma_rows,
            FLOW_EULER_DELTAS_KEY: delta_rows,
            FLOW_EULER_STATE_KEY: state,
            FLOW_EULER_MODEL_INPUT_KEY: model_input_key,
            FLOW_EULER_MODEL_TIMESTEP_KEY: model_timestep_key,
        }
    )
    return result


# A CUDA IPC export owns exactly one producer/consumer reference-counter
# ticket. ``Engine.collective_rpc`` fans one payload out to every TP scheduler,
# so reusing the same export for all ranks corrupts that ticket's lifecycle.
# Tensor leaves consumed by all TP ranks are therefore encoded as an explicit
# per-consumer envelope.  The output buffer is excluded: only the configured
# output TP rank opens and writes it.
_IPC_CONSUMER_METAS_KEY = "__omni_flow_ipc_consumer_metas__"
_CUDA_IPC_REEXPORT_ERROR = (
    "Attempted to send CUDA tensor received from another process"
)


# ═════════════════════════════════════════════════════════════════════
# ForwardSpec — RPC payload (parent → Scheduler subprocesses)
# ═════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class ForwardSpec:
    """Per-step forward request.

    Core fields map 1:1 to ``sglang.srt.ForwardBatch``. Tensor I/O is
    carried as ``IpcMeta.to_dict()`` payloads:
      ``input_ids_meta``     — input_ids tensor on cuda
      ``slot_ids_meta``      — KV-pool slot indices
      ``output_meta``        — pre-allocated hidden_states buffer
      ``model_extras``       — external-forward extras; tensor values
                               must be IpcMeta dicts, scalars pass through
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
    input_ids_meta: Dict[str, Any]
    output_meta: Dict[str, Any]
    slot_ids_meta: Dict[str, Any]
    forward_mode: str  # "extend" | "decode"
    batch_size: int
    seq_lens: List[int]
    extend_seq_lens: List[int]
    extend_prefix_lens: List[int]
    req_pool_indices: List[int]
    capture_hidden_mode: str = "all"  # "all" | "last"
    model_extras: Dict[str, Any] = dataclasses.field(default_factory=dict)
    rid: str = ""
    input_embeds_meta: Optional[Dict[str, Any]] = None
    prefix_slot_ids_meta: Optional[Dict[str, Any]] = None
    output_rank: int = 0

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
        if (
            isinstance(self.output_rank, bool)
            or not isinstance(self.output_rank, int)
            or self.output_rank < 0
        ):
            raise ValueError("output_rank must be a non-negative integer")
        bs = self.batch_size
        if isinstance(bs, bool) or not isinstance(bs, int) or bs <= 0:
            raise ValueError("batch_size must be a positive integer")
        for k in ("seq_lens", "extend_seq_lens", "extend_prefix_lens", "req_pool_indices"):
            v = getattr(self, k)
            if len(v) != bs:
                raise ValueError(f"len({k})={len(v)} != batch_size={bs}")
            if any(isinstance(item, bool) or not isinstance(item, int) for item in v):
                raise ValueError(f"{k} must contain integers")
        if any(item < 0 for item in self.req_pool_indices):
            raise ValueError("req_pool_indices must be non-negative")
        if len(set(self.req_pool_indices)) != bs:
            raise ValueError("req_pool_indices must be unique within a batch")
        for i, (sl, pl, el) in enumerate(zip(
            self.seq_lens, self.extend_prefix_lens, self.extend_seq_lens,
        )):
            if sl <= 0 or pl < 0 or el <= 0:
                raise ValueError(
                    f"row {i}: seq_len and extend_len must be positive and "
                    "prefix_len must be non-negative"
                )
            if sl != pl + el:
                raise ValueError(
                    f"row {i}: seq_lens({sl}) != extend_prefix_lens({pl}) + extend_seq_lens({el})"
                )
        if self.forward_mode == "decode":
            for i, el in enumerate(self.extend_seq_lens):
                if el != 1:
                    raise ValueError(f"decode mode: extend_seq_lens[{i}]={el} (must be 1)")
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


class SglangExternalForwardRuntime:
    """Engine-backed leaf runtime used by Diffusion V2 executors.

    Construct with ``backend_params`` (LLM-style dict, identical to the
    LLM ``SglangBackend`` YAML shape) — internally delegates to
    :func:`omni_flow.compute_flow.utils.sglang_init.build_server_args_from_backend_params`
    so both roles produce the same ``ServerArgs``.

    Model arch selection is driven by ``backend_params``'s
    ``json_model_override_args.omni_architectures`` field — the caller
    injects the desired arch name there; SRT's ``get_config`` merges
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
        runtime_params = dict(backend_params)
        io_device = runtime_params.pop("external_forward_io_device", None)
        output_rank = runtime_params.pop("external_forward_output_rank", None)
        server_args, model_config, _host_ip = (
            build_server_args_from_backend_params(runtime_params)
        )
        if hasattr(server_args, "skip_tokenizer_init"):
            server_args.skip_tokenizer_init = True

        self._server_args = server_args
        self._model_config = model_config
        self._tp_size = int(getattr(server_args, "tp_size", 1) or 1)
        base_gpu_id = int(getattr(server_args, "base_gpu_id", 0) or 0)
        gpu_id_step = int(getattr(server_args, "gpu_id_step", 1) or 1)
        if gpu_id_step <= 0:
            raise ValueError("gpu_id_step must be positive")
        self._tp_devices = tuple(
            torch.device(f"cuda:{base_gpu_id + rank * gpu_id_step}")
            for rank in range(self._tp_size)
        )
        visible_devices = torch.cuda.device_count()
        invalid_devices = tuple(
            device
            for device in self._tp_devices
            if device.index is None or device.index >= visible_devices
        )
        if invalid_devices:
            raise ValueError(
                "tensor-parallel devices must be visible to the external-forward "
                f"producer, got {invalid_devices} with {visible_devices} visible"
            )
        self._output_rank = (
            int(output_rank) if output_rank is not None else 0
        )
        if self._output_rank < 0 or self._output_rank >= self._tp_size:
            raise ValueError(
                "external_forward_output_rank must be in "
                f"[0, {self._tp_size}), got {self._output_rank}"
            )
        io_device_id = (
            int(io_device) if io_device is not None else base_gpu_id
        )
        if io_device_id < 0 or io_device_id >= visible_devices:
            raise ValueError(
                "external_forward_io_device must address a visible CUDA "
                f"device, got {io_device_id} with {visible_devices} visible"
            )
        self._device = torch.device(
            f"cuda:{io_device_id}"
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
            "omni_flow.compute_flow.utils.sglang_external_forward_cache"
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
            require_external_forward=True,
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
            self._engine = Engine(server_args=self._server_args)
        finally:
            _sig.signal = _orig_signal

        # Pull rank-0 scheduler info into model_config for downstream stages.
        sched = getattr(self._engine, "_scheduler_init_result", None)
        if sched is not None and sched.scheduler_infos:
            for k, v in dict(sched.scheduler_infos[0]).items():
                self._model_config.setdefault(k, v)

        self._engine.collective_rpc("external_forward_ping")
        self._loaded = True
        logger.info(
            "[backbone] ready: tp_size=%d io_device=%s output_rank=%d",
            self._tp_size, self._device, self._output_rank,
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

    @property
    def tp_devices(self) -> tuple[torch.device, ...]:
        """Visible devices that back this tensor-parallel runtime."""

        return self._tp_devices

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
        profile = os.getenv(
            "OMNI_FLOW_EXTERNAL_FORWARD_PROFILE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        profile_start = time.perf_counter() if profile else 0.0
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
        profile_pack_start = time.perf_counter() if profile else 0.0

        ipc_holders: List[torch.Tensor] = []
        wire_extras = _pack_extras(
            extras or {},
            device=self._device,
            holders=ipc_holders,
            consumer_count=self._tp_size,
            consumer_devices=self._tp_devices,
        )

        # Optional pre-computed input_embeds path (e2e TI2I flow):
        # llm.get_embedding has already merged image_embeds into the
        # text embedding rows; ship those via IPC and let the worker
        # bypass model.embed_tokens(input_ids).
        input_embeds_meta_dict = None
        if input_embeds is not None:
            input_embeds = input_embeds.to(self._device, non_blocking=True)
            input_embeds_meta_dict = _pack_tensor_meta_for_consumers(
                input_embeds,
                "input_embeds",
                self._tp_size,
                consumer_devices=self._tp_devices,
                holders=ipc_holders,
            )

        # Optional prefix-KV reuse: flat slot ids of the resident prefix
        # tokens (concat per row). Worker writes req_to_token from these +
        # out_cache_loc so attention gathers prefix KV. Absent → legacy
        # recompute-from-scratch (req_to_token untouched).
        prefix_slot_ids_meta_dict = None
        if prefix_slot_ids is not None:
            prefix_slot_ids = prefix_slot_ids.to(self._device, non_blocking=True)
            prefix_slot_ids_meta_dict = _pack_tensor_meta_for_consumers(
                prefix_slot_ids,
                "prefix_slot_ids",
                self._tp_size,
                consumer_devices=self._tp_devices,
                holders=ipc_holders,
            )

        spec = ForwardSpec(
            input_ids_meta=_pack_tensor_meta_for_consumers(
                input_ids,
                "input_ids",
                self._tp_size,
                consumer_devices=self._tp_devices,
                holders=ipc_holders,
            ),
            output_meta=IpcMeta.from_tensor(output_tensor, "hidden_out").to_dict(),
            slot_ids_meta=_pack_tensor_meta_for_consumers(
                slot_ids,
                "slot_ids",
                self._tp_size,
                consumer_devices=self._tp_devices,
                holders=ipc_holders,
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
            output_rank=self._output_rank,
        )
        spec.validate()
        profile_pack_end = time.perf_counter() if profile else 0.0

        # CUDA IPC does not carry producer-stream dependencies. Use the same
        # publication contract as graph outputs before schedulers open these
        # per-rank materializations.
        synchronize_output_tensors_for_publication(ipc_holders)
        profile_sync_end = time.perf_counter() if profile else 0.0

        try:
            self._engine.collective_rpc(
                "external_forward", spec=spec.to_dict(),
            )
        except Exception:
            # On RPC failure the output tensor is unwritten — drop it
            # before bubbling up so we don't leak the CUDA alloc.
            del output_tensor
            raise
        finally:
            profile_rpc_end = time.perf_counter() if profile else 0.0
            # ``reduce_tensor`` registers every exported CUDA storage in the
            # *producer* process' sent-tensor/reference-counter cache.  The TP
            # workers have synchronized and dropped their rebuilt views when
            # collective_rpc returns, so this is the first safe point at which
            # the producer can reclaim completed IPC bookkeeping.  Calling
            # ipc_collect only in the consumer does not clean this cache and a
            # 50-step/C4 run otherwise grows rank-0 VRAM on every iteration.
            del ipc_holders
            torch.cuda.ipc_collect()
            if profile:
                profile_end = time.perf_counter()
                logger.info(
                    "[external_forward.parent_profile] rid=%s tp_size=%d "
                    "setup_ms=%.3f pack_ms=%.3f sync_ms=%.3f "
                    "rpc_ms=%.3f cleanup_ms=%.3f total_ms=%.3f",
                    rid,
                    self._tp_size,
                    (profile_pack_start - profile_start) * 1000.0,
                    (profile_pack_end - profile_pack_start) * 1000.0,
                    (profile_sync_end - profile_pack_end) * 1000.0,
                    (profile_rpc_end - profile_sync_end) * 1000.0,
                    (profile_end - profile_rpc_end) * 1000.0,
                    (profile_end - profile_start) * 1000.0,
                )

        # Output is now populated by rank-0. Caller is responsible for
        # ``del``-ing it after consuming the data.
        return output_tensor


# ═════════════════════════════════════════════════════════════════════
# Scheduler-side helpers — used by the hook installed in
# ``omni_flow.compute_flow.utils.sglang_external_forward_cache.RequestCache.register_scheduler_endpoints``
# ═════════════════════════════════════════════════════════════════════


def _resolve_extras(
    extras: Dict[str, Any],
    device: Optional[str] = None,
    consumer_index: int = 0,
) -> Dict[str, Any]:
    """Recursively rebuild tensor leaves while preserving containers.

    ``device`` (when provided): migrate every reconstructed tensor onto
    that device. ``IpcMeta.to_tensor`` always returns on the parent's
    cuda device (typically cuda:0); under TP > 1 each scheduler worker
    lives on cuda:N and must move the tensor to N before handing it to
    the model. Passing ``device=None`` keeps the legacy behaviour
    (raw IPC view, no migration).
    """
    return {
        key: _resolve_extra_value(
            value, device=device, consumer_index=consumer_index,
        )
        for key, value in extras.items()
    }


def _pack_extras(
    extras: Dict[str, Any],
    *,
    device: torch.device,
    holders: List[torch.Tensor],
    consumer_count: int = 1,
    consumer_devices: tuple[torch.device, ...] | None = None,
) -> Dict[str, Any]:
    """Recursively export tensor leaves and retain migrated CUDA buffers.

    ``holders`` keeps tensors produced by ``Tensor.to`` alive until the
    synchronous collective RPC has rebuilt every IPC handle. Without it, a
    temporary nested tensor can be freed before a worker opens the handle.
    """

    if not isinstance(extras, dict):
        raise TypeError("external-forward extras must be a dict")
    return {
        str(key): _pack_extra_value(
            value,
            device=device,
            holders=holders,
            path=f"extra_{key}",
            consumer_count=consumer_count,
            consumer_devices=consumer_devices,
        )
        for key, value in extras.items()
    }


def _pack_extra_value(
    value: Any,
    *,
    device: torch.device,
    holders: List[torch.Tensor],
    path: str,
    consumer_count: int,
    consumer_devices: tuple[torch.device, ...] | None,
) -> Any:
    if isinstance(value, torch.Tensor):
        return _pack_tensor_meta_for_consumers(
            value.to(device, non_blocking=True),
            path,
            consumer_count,
            consumer_devices=consumer_devices,
            holders=holders,
        )
    if isinstance(value, dict):
        return {
            str(key): _pack_extra_value(
                item,
                device=device,
                holders=holders,
                path=f"{path}.{key}",
                consumer_count=consumer_count,
                consumer_devices=consumer_devices,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _pack_extra_value(
                item,
                device=device,
                holders=holders,
                path=f"{path}.{index}",
                consumer_count=consumer_count,
                consumer_devices=consumer_devices,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _pack_extra_value(
                item,
                device=device,
                holders=holders,
                path=f"{path}.{index}",
                consumer_count=consumer_count,
                consumer_devices=consumer_devices,
            )
            for index, item in enumerate(value)
        )
    return value


def _encode_ipc_tensor(
    tensor: torch.Tensor,
    name: str,
    consumer_count: int,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Encode a tensor, materializing only a received CUDA IPC view.

    PyTorch exposes no Python provenance getter. Its received-storage check
    raises before allocating an IPC handle, so this exact retry is side-effect
    free while every exportable tensor keeps the zero-copy path.
    """

    def encode(value: torch.Tensor) -> Dict[str, Any]:
        if consumer_count == 1 or value.device.type != "cuda":
            return IpcMeta.from_tensor(value, name).to_dict()
        return {
            _IPC_CONSUMER_METAS_KEY: [
                meta.to_dict()
                for meta in IpcMeta.from_tensor_for_consumers(
                    value, name, consumer_count,
                )
            ]
        }

    try:
        return tensor, encode(tensor)
    except RuntimeError as error:
        if (
            tensor.device.type != "cuda"
            or not str(error).startswith(_CUDA_IPC_REEXPORT_ERROR)
        ):
            raise
        tensor = tensor.clone()
        return tensor, encode(tensor)


def _pack_tensor_meta_for_consumers(
    tensor: torch.Tensor,
    name: str,
    consumer_count: int,
    *,
    holders: List[torch.Tensor],
    consumer_devices: tuple[torch.device, ...] | None = None,
) -> Dict[str, Any]:
    """Return one independently ref-counted, device-local export per consumer.

    When the producer owns the complete TP device set, materialize one tensor
    replica on every consumer device before RPC. Each scheduler then opens an
    IPC view already resident on its model device instead of allocating and
    copying a remote rank-0 view on every denoise step. Without an explicit
    device list this preserves the legacy ref-ticket-only fanout. ``holders``
    retains the exact exported storage until the synchronous RPC completes.
    """
    if isinstance(consumer_count, bool) or consumer_count < 1:
        raise ValueError("consumer_count must be positive")
    if consumer_devices is not None:
        if len(consumer_devices) != consumer_count:
            raise ValueError(
                "consumer_devices must align with consumer_count"
            )
        encoded = []
        for index, device in enumerate(consumer_devices):
            replica = tensor.to(device, non_blocking=True)
            replica, meta = _encode_ipc_tensor(
                replica,
                name if consumer_count == 1 else f"{name}_consumer{index}",
                1,
            )
            encoded.append(meta)
            holders.append(replica)
        if consumer_count == 1 or consumer_devices[0].type != "cuda":
            return encoded[0]
        return {_IPC_CONSUMER_METAS_KEY: encoded}
    tensor, encoded = _encode_ipc_tensor(tensor, name, consumer_count)
    holders.append(tensor)
    return encoded


def _select_consumer_meta(value: Dict[str, Any], consumer_index: int) -> Dict[str, Any]:
    if _IPC_CONSUMER_METAS_KEY not in value:
        return value
    metas = value[_IPC_CONSUMER_METAS_KEY]
    if not isinstance(metas, list) or not metas:
        raise ValueError("CUDA IPC consumer envelope must contain metadata")
    if (
        isinstance(consumer_index, bool)
        or not isinstance(consumer_index, int)
        or consumer_index < 0
        or consumer_index >= len(metas)
    ):
        raise ValueError(
            "CUDA IPC consumer index is outside the exported TP rank range"
        )
    selected = metas[consumer_index]
    if not isinstance(selected, dict):
        raise ValueError("CUDA IPC consumer metadata must be a dictionary")
    return selected


def _resolve_extra_value(
    value: Any,
    *,
    device: Optional[str],
    consumer_index: int = 0,
) -> Any:
    if isinstance(value, dict) and _IPC_CONSUMER_METAS_KEY in value:
        value = _select_consumer_meta(value, consumer_index)
    if (
        isinstance(value, dict)
        and "buffer_name" in value
        and "dtype" in value
        and "shape" in value
        and "device" in value
    ):
        tensor = IpcMeta.from_dict(value).to_tensor()
        return (
            tensor
            if device is None
            else tensor.to(device, non_blocking=True)
        )
    if isinstance(value, dict):
        return {
            key: _resolve_extra_value(
                item, device=device, consumer_index=consumer_index,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _resolve_extra_value(
                item, device=device, consumer_index=consumer_index,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _resolve_extra_value(
                item, device=device, consumer_index=consumer_index,
            )
            for item in value
        )
    return value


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
    expected_extend_slots = sum(int(x) for x in spec.extend_seq_lens)
    if int(out_cache_loc.numel()) != expected_extend_slots:
        raise RuntimeError(
            "[backbone] extend slot count mismatch: "
            f"expected={expected_extend_slots}, actual={int(out_cache_loc.numel())}"
        )

    prefix_off = 0  # cursor into the flat prefix_slot_ids
    extend_off = 0  # cursor into the flat out_cache_loc
    for r in range(spec.batch_size):
        prefix_len = int(spec.extend_prefix_lens[r])
        extend_len = int(spec.extend_seq_lens[r])
        req_idx = int(spec.req_pool_indices[r])
        if req_idx >= int(req_to_token.shape[0]):
            raise RuntimeError(
                f"[backbone] req_pool_indices[{r}]={req_idx} is out of range"
            )
        if prefix_len + extend_len > int(req_to_token.shape[1]):
            raise RuntimeError(
                f"[backbone] row {r} length exceeds req_to_token capacity: "
                f"prefix_len={prefix_len}, extend_len={extend_len}, "
                f"total_len={prefix_len + extend_len}, "
                f"capacity={int(req_to_token.shape[1])}"
            )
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
