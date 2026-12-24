# SPDX-License-Identifier: Apache-2.0
"""Thin native-process client for independently owned resident computation."""
from __future__ import annotations
import os
import sys
import time
from typing import Any, Dict, List, Optional
import omni_flow_data_flow_v2_native as _native
import torch
from omni_flow.compute_flow.utils.device import get_device_backend, resolve_actor_device
from omni_flow.data_flow.client.resources import _spec as _resource_spec
from omni_flow.utils import logging
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.compute_flow.llm.resident_forward_spec import (
    normalize_forward_layouts,
)
logger = logging.getLogger(__name__)


class ResidentRuntime:
    supports_native_kv_capabilities = True
    supports_retained_native_kv = True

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
        model_compile = runtime_params.pop("model_compile", None)
        io_device = runtime_params.pop("external_forward_io_device", None)
        output_rank = runtime_params.pop("external_forward_output_rank", None)
        server_args, model_config = (
            build_server_args_from_backend_params(runtime_params)
        )
        if hasattr(server_args, "skip_tokenizer_init"):
            server_args.skip_tokenizer_init = True

        # All asynchronous collective calls share one native pinned owner.
        # In particular, per-request cleanup cannot race accepted native process exchanges.
        self._rpc_session = _native.NativeBusinessSession()
        self._native_workspace_executor = self._rpc_session.export_native_executor()
        self._server_args = server_args
        self._model_config = model_config
        configured_device = runtime_params.get("device") or getattr(server_args, "device", None)
        device_type = (
            str(configured_device).split(":", 1)[0].lower()
            if configured_device not in (None, "", "auto")
            else resolve_actor_device().type
        )
        if device_type == "cpu":
            from omni_flow.compute_flow.utils.device import default_accelerator_type
            device_type = default_accelerator_type() or "cuda"
        device_backend = get_device_backend(device_type)
        from omni_flow.compute_flow.llm.backends.sglang.direct_forward_common import (
            resolve_direct_forward_devices,
        )
        (
            self._tp_size,
            self._tp_devices,
            self._output_rank,
            self._device,
        ) = resolve_direct_forward_devices(
            server_args=server_args,
            device_type=device_type,
            visible_devices=device_backend.device_count(),
            io_device=io_device,
            output_rank=output_rank,
        )
        self._group = None
        self._runtime_params = dict(runtime_params, model_compile=model_compile)
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        from omni_flow.compute_flow.llm.backends.sglang.initialization import refresh_single_node_dist_init_addr
        if self._server_args.nnodes != 1:
            raise NotImplementedError('resident process transport currently requires one node')
        address = refresh_single_node_dist_init_addr(self._server_args)
        self._group = _native.start_resident_group(sys.executable,
            [['-u', '-m', 'omni_flow.compute_flow.llm.backends.sglang.resident_worker']
             for _ in range(self._tp_size)], self._runtime_params,
            f'tcp://{address}', 8, _native.DEFAULT_MAX_FRAME_BYTES)
        self._loaded = True
        from omni_flow.control_flow.sdk.profiler import external_backends
        external_backends.add(self)

    async def unload(self):
        from omni_flow.control_flow.sdk.profiler import external_backends
        group = self._group
        if group is not None:
            profiler_error = None
            try:
                session = getattr(self, '_profiler_session', None)
                if session is not None and group.is_alive():
                    await self.profiler_control({'action': 'stop', 'session': session})
            except BaseException as error:
                profiler_error = error
            await call_native(_native.shutdown_resident_group_async,
                _native.NativeCompletionPort, group=group)
            self._group = None
            self._loaded = False
            self._profiler_session = None
            external_backends.discard(self)
            if profiler_error is not None:
                raise profiler_error
        self._loaded = False

    async def profiler_control(self, body):
        """Forward the shared profiler lifecycle to every numerical rank.

        NativeComputeGroup serializes control with physical forward completion.
        NativeProcessProfiler in each child owns capture, deadlines and export.
        Keep the session identity on partial failure so the coordinator can retry
        its existing rollback/stop without abandoning a live child capture.
        """
        action, session = body.get('action'), body.get('session')
        active = getattr(self, '_profiler_session', None)
        if action not in {'start', 'stop', 'status'}:
            raise ValueError('unknown resident profiler action')
        if action != 'status' and (not isinstance(session, str) or not session):
            raise ValueError('resident profiler requires a session')
        if action == 'start':
            if active is not None and active != session:
                raise RuntimeError('stop the previous resident profiler session first')
        elif action == 'stop' and active != session:
            return None
        if not self.is_healthy():
            raise RuntimeError('resident profiler requires a live compute group')
        if action == 'start':
            self._profiler_session = session
        results = await call_native(_native.exchange_resident_control_async,
            _native.NativeCompletionPort, group=self._group,
            command="profiler_control", arguments={"body": body})
        if action == 'stop':
            self._profiler_session = None
        return results

    def is_healthy(self):
        return self._loaded and self._group is not None and self._group.is_alive()

    @property
    def model_config(self):
        return self._model_config

    @property
    def device(self):
        return self._device

    @property
    def tp_size(self):
        return self._tp_size

    @property
    def tp_devices(self):
        return self._tp_devices

    async def release_native_kv_async(self, capabilities):
        await call_native(_native.exchange_resident_control_async,
            _native.NativeCompletionPort, group=self._group,
            command="release_native_kv", arguments={"capabilities": capabilities})


    async def prepare_workspace_async(self, context, input_bytes, output_bytes,
            native_kv_capabilities, forward_layouts=None, native_kv_slot_bindings=None):
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        workspace = await PreparedForwardWorkspace.create_async(context, self._tp_devices,
            input_bytes, output_bytes, self._output_rank,
            executor=self._native_workspace_executor,
            forward_layouts=normalize_forward_layouts(forward_layouts),
            slot_bindings=native_kv_slot_bindings)
        await call_native(workspace._native.prepare_async, _native.NativeCompletionPort,
            capabilities=native_kv_capabilities, group=self._group, tp_size=self._tp_size)
        return workspace


    supports_coalesced_workspace_release = True

    async def release_workspace_async(self, workspace, *, kv_capabilities=None):
        kwargs = dict(group=self._group, tp_size=self._tp_size)
        if kv_capabilities:
            kwargs["kv_capabilities"] = kv_capabilities
        await call_native(workspace._native.release_async, _native.NativeCompletionPort, **kwargs)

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
        if prepared_workspace is None or not native_kv_retained or native_kv_capabilities:
            raise ValueError("resident forward requires request-prepared workspace")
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
        input_values = dict(input_ids=input_ids, slot_ids=slot_ids, extras=extras or {},
                            input_embeds=input_embeds, prefix_slot_ids=prefix_slot_ids)
        return await call_native(prepared_workspace._native.forward_async,
            _native.NativeCompletionPort, values=input_values,
            output_spec=_resource_spec(output_shape, output_dtype),
            parameters=dict(forward_mode=forward_mode, seq_lens=seq_lens,
                extend_seq_lens=extend_seq_lens, extend_prefix_lens=extend_prefix_lens,
                req_pool_indices=req_pool_indices, capture_hidden_mode=capture_hidden_mode,
                rid=rid, output_rank=self._output_rank,
                native_kv_retained=native_kv_retained,
                native_kv_slot_bindings=native_kv_slot_bindings),
            group=self._group, tp_size=self._tp_size)
