"""Real MM-backed pool sealing and CUDA graph padding through the adapter hook.

Requires OMNI_FLOW_V2_DAEMON and the matching native extension. This exercises
pool registration/graph writes, not model forward or speculative acceptance.
"""
import asyncio
import gc
import json
from threading import RLock
from types import SimpleNamespace as NS

import pytest
import torch
import test_native_client as base

from omni_flow.compute_flow.llm.backends.sglang.adapter import SglangCacheAdapter
from omni_flow.data_flow.client.manager import NativeDataFlowManager
from sglang.srt.integration.external_pool import finalize_external_bundle
from omni_flow.utils.native_runtime.asyncio import call_native


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph execution")
@pytest.mark.parametrize("hybrid", [False, True])
def test_adapter_seals_real_pools_before_graph_replay(hybrid):
    with base.fixture(device=True) as (client, _):
        manager = object.__new__(NativeDataFlowManager)
        manager._native_client = client
        from pathlib import Path
        manager._native_cuda_streams = base.native.NativeCudaStreams(
            str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"), [0])
        manager.model, manager.revision = "pool-finalization", "r1"
        manager._equivalents, manager._mm_ordinals = {}, {}
        manager._models, manager._model_tensors = {}, {}
        manager._model_lock = RLock()
        manager._restored_model_manifests, manager.model_manifests, manager.config = {}, {}, {}
        manager.configure_model_layout(1, [["0"]])
        cache = object.__new__(SglangCacheAdapter)
        cache.params_manager = manager
        cache.tp_rank, cache.tp_size = 0, 1
        cache.enable_omni_kv_cache = True
        cache._native_padding_views = []
        pool = NS(req_to_token=torch.zeros((2, 32), dtype=torch.int64, device="cuda"),
                  req_index_to_mamba_index_mapping=torch.zeros(2, dtype=torch.int64, device="cuda"),
                  mamba_pool=NS())
        runner = NS(request_cache=cache, req_to_token_pool=pool,
                    token_to_kv_pool_allocator=NS())
        layouts = [("full", "token_pages", 4)]
        if hybrid:
            layouts += [("window:8", "window_pages", 4), ("linear_state", "state_slots", 1)]
        graph = None
        try:
            for group, kind, page_size in layouts:
                tensor, count = manager.alloc_global_params(
                    "kv_cache", sub_names_list=[[group]], page_count=8, page_size=page_size,
                    mid_shape=[1], slice_names_list=[["0"]], post_shape=[2],
                    dtype=torch.uint8, device="cuda:0", first_n_token_for_dummy_output=page_size,
                    slot_group=group, resource_group=dict(group_id=group, kind=kind, same_slots=True))
                assert count == 8
                tensor.fill_(13)
                cache._native_padding_views.append((group, tensor))
            torch.cuda.synchronize()
            addresses = [tensor.data_ptr() for _, tensor in cache._native_padding_views]
            finalize_external_bundle(runner)
            finalize_external_bundle(runner)
            assert cache._native_bundle_sealed
            assert addresses == [tensor.data_ptr() for _, tensor in cache._native_padding_views]
            assert int(pool.req_to_token[0, 0]) == runner.external_padding_token

            def padded_write():
                for group, tensor in cache._native_padding_views:
                    grant = runner.external_padding_groups[group]
                    sink = grant.discard_parent_slot if grant.kind == "state_slots" else grant.first_physical_row
                    tensor[sink].fill_(19)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                padded_write()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                padded_write()
            graph.replay()
            graph.replay()
            torch.cuda.synchronize()
            for group, tensor in cache._native_padding_views:
                grant = runner.external_padding_groups[group]
                expected = torch.full_like(tensor, 13)
                rows = grant.physical_page_size or grant.page_size
                expected[grant.first_physical_row:grant.first_physical_row + rows].zero_()
                sink = grant.discard_parent_slot if grant.kind == "state_slots" else grant.first_physical_row
                expected[sink].fill_(19)
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        finally:
            torch.cuda.synchronize()
            graph = None
            cache._native_padding_views.clear()
            tensor = None
            gc.collect()
            # Model close owns the padding grants and their mapped pools.
            manager._model_tensors.clear()
            gc.collect()
            async def close_models():
                for model in manager._models.values():
                    await call_native(
                        model.close_async, base.native.NativeCompletionPort,
                        streams_json=json.dumps({0: torch.cuda.current_stream().cuda_stream}),
                    )

            asyncio.run(close_models())
        assert base.call(client, "health")["global_private_reserved_pages"] == 0
