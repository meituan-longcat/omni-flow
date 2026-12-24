# SPDX-License-Identifier: Apache-2.0
"""Engine-backed direct-forward transport for a resident SRT transformer.

Drives a sglang.srt-style transformer from a direct-forward caller. Same multi-process layout the LLM-serving role uses
(``Engine`` → one Scheduler subprocess per TP rank → full ModelRunner +
KV pool + cuda graph). The external-forward role calls
``backbone.forward(...)`` instead of ``engine.generate(...)``; the call
fans out through ``Engine.collective_rpc("external_forward",
spec=...)`` to every Scheduler, which dispatches into the hook
installed by
:meth:`omni_flow.compute_flow.llm.backends.sglang.external_forward_cache.RequestCache.register_scheduler_endpoints`.
That subclass is selected via the same ``REQUEST_CACHE_MODULE_PATH`` env
sglang already reads for KV/weight sharing; the external-forward role's
``sglang_backend`` sets it to
``omni_flow.compute_flow.llm.backends.sglang.external_forward_cache``.

Tensor I/O uses the original request's native Tmp arenas and grants.
Inputs are batched per physical consumer device; workers attach read-only
capabilities and the output writer attaches its original producer capability.
Actual framework streams complete all access before frame buffers retire.
No PyTorch storage-IPC tickets or independent temporary request scopes exist.
"""
from __future__ import annotations
from functools import partial

from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import os
import time
from typing import Any, Dict, List, Optional

from omni_flow.compute_flow.llm.backends.sglang.runtime import (
    bootstrap_bundled_sglang,
)
from omni_flow.compute_flow.llm.backends.sglang.runtime_contract import validate_sglang_runtime_contract


# ─── sglang env injection (must happen before sglang imports) ──────────
# sglang's ``ModelRegistry`` (in ``sglang/srt/models/registry.py``) reads
# ``SGLANG_EXTERNAL_MODEL_PACKAGE`` at *module-import time* — once and
# only once, in every Scheduler subprocess as well (the value is inherited
# across the multiprocessing fork). If we set it inside ``__init__`` it's
# already too late: any earlier ``from sglang.srt...`` import (including
# transitive framework imports) have already
# pulled the registry shim.
#
# Same rationale as the ``REQUEST_CACHE_MODULE_PATH`` selector in the LLM role
# ``omni_flow.compute_flow.llm.llm_backend`` — kept at module top-
# level so any code path that ends up using ``SglangExternalForwardRuntime``
# (including standalone test entry points like ``test_llm_backbone.py``)
# inherits the registration.
# os.environ.setdefault(
#     "SGLANG_EXTERNAL_MODEL_PACKAGE",
#     "omni_flow.compute_flow.llm.models",
# )
_SGLANG_BOOTSTRAP = bootstrap_bundled_sglang(
    "omni_flow.compute_flow.llm.backends.sglang.external_forward_cache",
)


import torch

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# The numerical ABI is shared with the independent resident provider. This
# legacy Engine transport remains for callers outside diffusion migration.
from omni_flow.compute_flow.llm.resident_forward_spec import normalize_forward_layouts


class SglangExternalForwardRuntime:
    supports_native_kv_capabilities = True
    supports_retained_native_kv = True
    """Engine-backed direct transformer forward, including forced alignment.

    Construct with ``backend_params`` (LLM-style dict, identical to the
    LLM ``SglangBackend`` YAML shape) — internally delegates to
    :func:`omni_flow.compute_flow.llm.backends.sglang.initialization.build_server_args_from_backend_params`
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
        from omni_flow.compute_flow.utils.async_workspace_contract import require_async_workspace_contract
        require_async_workspace_contract(self)
        from omni_flow.compute_flow.llm.backends.sglang.initialization import (
            build_server_args_from_backend_params,
        )
        runtime_params = dict(backend_params)
        io_device = runtime_params.pop("external_forward_io_device", None)
        output_rank = runtime_params.pop("external_forward_output_rank", None)
        server_args, model_config = (
            build_server_args_from_backend_params(runtime_params)
        )
        if hasattr(server_args, "skip_tokenizer_init"):
            server_args.skip_tokenizer_init = True

        import omni_flow_data_flow_v2_native as native
        # All asynchronous collective calls share one native pinned owner.
        # In particular, per-request cleanup cannot race the engine socket.
        self._rpc_session = native.NativeBusinessSession()
        self._native_workspace_executor = self._rpc_session.export_native_executor()
        self._server_args = server_args
        self._model_config = model_config
        from omni_flow.compute_flow.llm.backends.sglang.direct_forward_common import (
            resolve_direct_forward_devices,
        )
        from omni_flow.compute_flow.utils.device import (
            default_accelerator_type,
            get_device_backend,
        )
        configured_device = getattr(server_args, "device", None)
        device_type = (
            str(configured_device).split(":", 1)[0].lower()
            if configured_device not in (None, "", "auto")
            else (default_accelerator_type() or "cuda")
        )
        if device_type == "cpu":
            device_type = default_accelerator_type() or "cuda"
        (
            self._tp_size,
            self._tp_devices,
            self._output_rank,
            self._device,
        ) = resolve_direct_forward_devices(
            server_args=server_args,
            device_type=device_type,
            visible_devices=get_device_backend(device_type).device_count(),
            io_device=io_device,
            output_rank=output_rank,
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
            "omni_flow.compute_flow.llm.backends.sglang.external_forward_cache"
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
        # Upstream .21 guards main-thread-only signal registration itself.
        self._engine = Engine(server_args=self._server_args)
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import install_native_rpc
        try:
            if getattr(self._engine, "_native_rpc_transport", None) is None:
                install_native_rpc(self._engine)
            participants = getattr(self._engine, "_native_rpc_participants", None)
            if not participants:
                raise RuntimeError("prepared external execution requires the original native stage-local RPC participant binding")
            self._workspace_control_participants = tuple(participants)
        except BaseException:
            self._engine.shutdown()
            self._engine = None
            raise

        # Pull rank-0 scheduler info into model_config for downstream stages.
        sched = getattr(self._engine, "_scheduler_init_result", None)
        if sched is not None and sched.scheduler_infos:
            for k, v in dict(sched.scheduler_infos[0]).items():
                self._model_config.setdefault(k, v)

        # The constructor can run on a Ray owner loop. Probe through the
        # native async transport before the first workspace/forward instead
        # of nesting an event loop during synchronous engine registration.
        self._startup_probe_pending = True
        self._loaded = True
        from omni_flow.control_flow.sdk.profiler import external_backends
        external_backends.add(self)
        logger.info(
            "[backbone] ready: tp_size=%d io_device=%s output_rank=%d",
            self._tp_size, self._device, self._output_rank,
        )

    def unload(self) -> None:
        if not self._loaded:
            return
        # Failed RPC drain must retain the engine/transport owner; clearing it
        # would lose the only handle capable of confirming physical completion.
        self._engine.shutdown()
        self._engine = None
        self._loaded = False
        from omni_flow.control_flow.sdk.profiler import external_backends
        external_backends.discard(self)

    async def profiler_control(self, body) -> None:
        """Reach resident scheduler children via their tokenizer control channel.

        The forward collective_rpc socket stays owned by the compute worker.
        Reuse Engine's event loop because tokenizer response tasks live there.
        """
        import asyncio
        active = getattr(self, '_profiler_session', None)
        session = body['session']
        engine = self._engine

        async def invoke(method, **kwargs):
            call = partial(method, **kwargs)
            if engine.loop is asyncio.get_running_loop():
                return await call()
            if engine.loop.is_running():
                return await bridge_asyncio.wrap_future(bridge_asyncio.submit_python(call(), engine.loop))
            raise RuntimeError("external profiler requires its original tokenizer loop to be running; "
                               "starting a replacement loop or worker is unsupported")

        if body['action'] == 'start':
            if active == session:
                return
            if active is not None:
                raise RuntimeError('stop the previous external-forward profiler first')
            self._profiler_session = session
            try:
                await invoke(engine.tokenizer_manager.start_profile,
                    output_dir=body.get('output_dir') or '/tmp/omni_flow_profiler',
                    activities=body.get('activities', ['CPU', 'GPU']),
                    with_stack=False, record_shapes=False,
                    profile_prefix=f'{session}-external-{id(self):x}')
            except Exception:
                await invoke(engine.tokenizer_manager.stop_profile)
                self._profiler_session = None
                raise
        elif body['action'] == 'stop' and active == session:
            await invoke(engine.tokenizer_manager.stop_profile)
            self._profiler_session = None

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

    async def release_native_kv(self, capabilities):
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
        await collective_rpc_exchange(self._engine, "external_forward_release",
                                      capabilities=capabilities)

    release_native_kv_async = release_native_kv

    def _workspace_transport(self):
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import _collective_transport
        return dict(rpc=_collective_transport(self._engine)._actor,
                    participants=list(self._workspace_control_participants), tp_size=self._tp_size)


    async def _ensure_startup_probe(self):
        if not self._startup_probe_pending:
            return
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
        await collective_rpc_exchange(self._engine, "external_forward_ping")
        # Failed or cancelled probes remain pending. Concurrent first callers
        # may repeat this idempotent check; each joins its own native receipt.
        self._startup_probe_pending = False

    async def prepare_workspace_async(self, context, input_bytes, output_bytes,
            native_kv_capabilities, forward_layouts=None, native_kv_slot_bindings=None):
        await self._ensure_startup_probe()
        import omni_flow_data_flow_v2_native as native
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        from omni_flow.utils.native_runtime.asyncio import call_native
        workspace = await PreparedForwardWorkspace.create_async(context, self._tp_devices,
            input_bytes, output_bytes, self._output_rank,
            executor=self._native_workspace_executor,
            forward_layouts=normalize_forward_layouts(forward_layouts),
            slot_bindings=native_kv_slot_bindings)
        await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
            capabilities=native_kv_capabilities, **self._workspace_transport())
        return workspace


    async def release_workspace_async(self, workspace, *, kv_capabilities=None):
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        kwargs = self._workspace_transport()
        if kv_capabilities:
            kwargs["kv_capabilities"] = kv_capabilities
        await call_native(workspace._native.release_async, native.NativeCompletionPort, **kwargs)

    # ── per-step forward ────────────────────────────────────────────


    async def forward_async(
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
        native_kv_capabilities=None,
        native_kv_retained=False,
        native_tensor_context=None,
        native_kv_slot_bindings=None,
        prepared_workspace=None,
    ) -> torch.Tensor:
        """Run one forward across all TP workers; return rank-0
        hidden_states (caller owns the returned tensor — `del` it after
        consuming the data so the CUDA buffer can be freed).

        Tensor extras (audio features / attention_mask / ...) are passed via
        ``extras`` kwarg as plain torch tensors; scalars (guidance,
        first_step, cfg_distilled flags, ...) go through unchanged.

        ``output_shape`` (optional): explicit output buffer shape —
        normally ``(output_num_tokens, hidden_size)``. Callers with a different
        output contract, such as alignment logits, declare their exact shape.
        """
        if not self._loaded:
            raise RuntimeError("[backbone] not loaded; call load_model() first")
        await self._ensure_startup_probe()
        if output_num_tokens is None:
            output_num_tokens = int(input_ids.shape[0])

        hidden_size = int(self._model_config.get("hidden_size") or 0)
        if hidden_size <= 0:
            raise RuntimeError(
                "[backbone] hidden_size missing from model_config"
            )

        if output_shape is None:
            output_shape = (output_num_tokens, hidden_size)
        if len(self._tp_devices) != self._tp_size:
            raise ValueError("native consumer devices must align with TP size")
        if prepared_workspace is None:
            raise ValueError("external forward requires request-prepared resources")
        if native_kv_capabilities or native_tensor_context is not None:
            raise ValueError("prepared forward cannot introduce per-step resource capabilities")
        input_values = dict(input_ids=input_ids, slot_ids=slot_ids, extras=extras or {},
                            input_embeds=input_embeds, prefix_slot_ids=prefix_slot_ids)
        import omni_flow_data_flow_v2_native as native
        from omni_flow.data_flow.client.resources import _spec
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(prepared_workspace._native.forward_async,
            native.NativeCompletionPort, values=input_values,
            output_spec=_spec(output_shape, output_dtype),
            parameters=dict(forward_mode=forward_mode, seq_lens=seq_lens,
                extend_seq_lens=extend_seq_lens, extend_prefix_lens=extend_prefix_lens,
                req_pool_indices=req_pool_indices, capture_hidden_mode=capture_hidden_mode,
                rid=rid, output_rank=self._output_rank,
                native_kv_retained=native_kv_retained,
                native_kv_slot_bindings=native_kv_slot_bindings),
            **self._workspace_transport())


# ═════════════════════════════════════════════════════════════════════
# Scheduler-side helpers — used by the hook installed in
# ``omni_flow.compute_flow.llm.backends.sglang.external_forward_cache.RequestCache.register_scheduler_endpoints``
# ═════════════════════════════════════════════════════════════════════
