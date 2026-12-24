# SPDX-License-Identifier: Apache-2.0
"""Fresh-process numerical worker; the shared native bridge owns all pipe IO."""
import os
import sys


def main():
    # Reserve stdout for the native protocol before importing any model code.
    output = os.dup(1)
    os.dup2(2, 1)
    import asyncio
    import importlib.abc

    class ServingRuntimeGuard(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in {
                'sglang.srt.entrypoints.engine',
                'sglang.srt.managers.scheduler',
                'sglang.srt.model_executor.model_runner',
            }:
                raise ImportError(f'resident computation cannot import serving runtime: {fullname}')
    sys.meta_path.insert(0, ServingRuntimeGuard())
    from omni_flow.compute_flow.llm.backends.sglang.runtime import bootstrap_bundled_sglang
    state = bootstrap_bundled_sglang(
        'omni_flow.compute_flow.llm.backends.sglang.layer_provider',
        request_cache_class='ResidentModelResources')
    if state.selector_conflict:
        raise RuntimeError(state.selector_conflict)
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native

    def initialize(arguments):
        # This function runs only for the original startup frame, on the same
        # original numerical executor subsequently used by fixed tensor calls.
        if set(arguments) != {"params", "rank", "rendezvous"}:
            raise ValueError("resident startup arguments differ from the declared protocol")
        from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider
        from .resident_forward import ResidentNumerics
        from .external_forward_cache import _initialize_external_numerics
        from .native_collective import bind_original_cpu_group
        from omni_flow.control_flow.sdk.profiler import process_profiler
        provider = SrtLayerProvider(arguments["params"], rank=arguments["rank"],
            rendezvous=arguments["rendezvous"])
        numerical = ResidentNumerics(provider)
        members, rank, collective = bind_original_cpu_group(provider.tp_group)
        if rank != provider.tp_rank:
            raise ValueError("resident numerical rank differs from the actual original CPU group")
        import gc
        native_resources = getattr(provider.resources.params_manager, "_resources", None)
        if native_resources is not None and str(provider.device).startswith(("cuda:", "npu:")):
            try:
                native_resources.pin_device_tmp_pool(str(provider.device))
            except Exception:
                pass
        binding = native.bind_resident_worker(
            provider.resources.params_manager._native_client, rank, str(provider.device),
            members, bool(provider.resources.enable_omni_kv_cache),
            _initialize_external_numerics, numerical.compute,
            process_profiler.export_native_service(), collective, native_resources)
        gc.collect()
        gc.freeze()
        return binding

    async def serve():
        # Exactly one original compute executor per process. No per-request
        # dispatcher, coroutine management callback, or Python frame decoder.
        session = native.NativeBusinessSession()
        service = native.export_resident_service(initialize, session.export_native_executor())
        try:
            await call_native(native.serve_compute_native_async, native.NativeCompletionPort,
                service=service, input_fd=0, output_fd=output,
                max_frame_bytes=native.DEFAULT_MAX_FRAME_BYTES)
        finally:
            os.close(output)
    asyncio.run(serve())


if __name__ == '__main__':
    main()
