"""Startup binding of the original native generation resource owner.

This module has no per-request submission, polling, cancellation, TP agreement,
input-range resolver, or terminal driver. Native transport calls the exported
versioned service directly; numerical SGLang bindings obtain the exact ready
projection from that same control owner.
"""
import json


class InputPreparation:
    def __init__(self, runner, group, *, request_cache=None, loop=None,
                 compute_stream=None):
        import torch
        import omni_flow_data_flow_v2_native as native
        from .request_bridge import validate_preparation_contract

        cache = runner if request_cache is None else request_cache
        validate_preparation_contract(cache)
        # Verify the original scheduler group at startup, including singleton.
        # No per-request Python collective or group creation occurs here.
        from .native_collective import bind_original_cpu_group
        members, rank, collective = bind_original_cpu_group(group)
        if len(members) != cache.tp_size:
            raise ValueError("generation original group membership/rank/topology differs")
        self.members, self.rank = members, rank
        self.collective_service = collective
        self.request_cache = cache
        self._owns_loop = loop is None
        self.loop = native.NativeAsyncLoop() if loop is None else loop
        device = torch.device(cache.run_device)
        from omni_flow.compute_flow.utils.device import (
            registered_device_types,
            resolve_stream_ptr,
        )
        if device.type not in registered_device_types():
            raise ValueError(f"native generation requires a registered device context, got {device.type!r}")
        if device.type != "cpu" and (device.index is None or compute_stream is None):
            raise ValueError("native generation requires the actual indexed compute device/stream")
        stream = 0 if device.type == "cpu" else int(resolve_stream_ptr(compute_stream))
        streams = dict(cache.params_manager._native_cuda_streams.capture()) if (
            cache.params_manager._native_cuda_streams is not None) else {}
        if device.type != "cpu":
            streams[device.index] = stream
        enabled = cache._kv_pool_enabled()
        pools = [row["pool"] for row in cache.params_manager.model_manifests[
            "kv_cache"]["components"]] if enabled else []
        topology = dict(rank=cache.request_rank, page_size=cache.page_size,
            kv_pools=pools, kv_enabled=enabled, tp_size=cache.tp_size,
            attn_tp_size=cache.attn_tp_size, default_cuda_ordinal=device.index or 0)
        self.control = native.NativeComputeControl(cache.params_manager._native_client,
            self.loop)
        self.control.bind_generation(cache.params_manager._native_client,
            json.dumps(topology), list(streams.items()), compute_device=str(device),
            compute_stream=stream, resources=cache.params_manager._resources)
        self.service = self.control.export_generation_service()
        # Startup references only. Resource state lives on the exported Owner;
        # these references never become a request-local pending/cleanup map.
        runner._omni_input_preparation = cache._omni_input_preparation = self

    def close(self):
        """Shutdown validation only; actual terminal IO was already joined."""
        self.control.close()
        if self._owns_loop:
            self.loop.close()
            self._owns_loop = False
