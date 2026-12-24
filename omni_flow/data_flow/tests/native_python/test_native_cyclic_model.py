"""Real CPU MM registration and admission for compact cyclic-token views.

Run with a private matching extension/daemon. No serving environment is replaced.
GPU kernel indices, cross-host transport and SGLang integration remain separate.
"""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import json
from pathlib import Path
import unittest
import test_native_client as base


class CyclicModelTest(unittest.TestCase):
    def test_compact_mapping_complete_seal_and_native_request_drain(self):
        import torch
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.utils.native_runtime.asyncio import call_native

        async def call(owner, method, **kwargs):
            return await call_native(getattr(owner, method + '_async'),
                                     base.native.NativeCompletionPort, **kwargs)

        with base.fixture() as (controller, config):
            clients = [base.native.Client(config['socket']) for _ in range(2)]
            models, handles, tensors, manifests = [], [], [], []
            async def scenario():
                canonical = dict(version=2, sub_axes=[['kv']], slice_axes=[['0']],
                    tensor=dict(page_size=4, mid_shape=[], post_shape=[1], dtype='u8',
                                dummy_prefix_rows=4, sliding_window=None),
                    codec=dict(kind='l1_block'))
                resource = dict(name='cyclic-model', parameter='cyclic-kv', revision='r',
                                schema='u8', layout='canonical', components=[])
                for rank, client in enumerate(clients):
                    model = client.model_pools(json.dumps(dict(resource=resource, tp_size=2,
                        replica=dict(participants=[0, 1]))))
                    models.append(model)
                    handle = await call(model, 'add_component', config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                        layout=canonical, canonical_layout=canonical, page_count=4, device=None,
                        page_stripe=dict(stride=2, first=rank))))
                    handles.append(handle)
                    tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
                    # Pure L1Block(4): four local 4-token pages + one dummy page = 20 rows.
                    self.assertEqual(tuple(tensor.shape), (20, 1, 1))
                    self.assertEqual(handle.page_count, 4)
                    tensors.append(tensor)
                    del tensor  # Only the tracked list may retain the mapped DLPack view.
                declarations = [json.loads(model.declaration_json(rank))
                                for rank, model in enumerate(models)]
                missing = dict(declarations[0], coverage=dict(declarations[0]["coverage"], rank=1))
                with self.assertRaisesRegex(ValueError, 'coverage'):
                    await call(models[0], 'seal', rank=0,
                               coverage_json=json.dumps([declarations[0], missing]))
                for rank, model in enumerate(models):
                    manifest = json.loads(await call(model, 'seal', rank=rank,
                                                      coverage_json=json.dumps(declarations)))
                    manifests.append(manifest)
                    self.assertEqual(manifest['components'][0]['layout']['codec'], dict(kind='l1_block'))
                    self.assertEqual(manifest['components'][0]['page_stripe'], dict(stride=2, first=rank))
                await asyncio.gather(*(call(model, 'reserve_padding') for model in models))
                await asyncio.gather(*(call(model, 'activate', streams_json=base.initialization_streams()) for model in models))
                kv, page_size, participants = KvResourceProjection.kv_config_from_manifests(manifests)
                self.assertEqual(page_size, 4)
                self.assertEqual([item['rank'] for item in participants], [0, 1])
                request = await call(controller, 'begin_request', name='cyclic-request', session='one')
                lease = await call(controller, 'kv_sequence_prepare', config_json=json.dumps(kv),
                    request=request, intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None,
                                                               private_pages=2)), allow_prefix_miss=False)
                slots = json.loads(lease.pool_slots_json)
                self.assertEqual(set(slots), {handle.pool for handle in handles})
                # Canonical widened slots are length 4 (2 local pages per rank = 4 logical pages)
                self.assertTrue(all(len(value) == 4 for value in slots.values()))
                await call(lease, 'close')
                await call(controller, 'end_request_named', name='cyclic-request', session='one', cancel=False)
                tensors.clear()
                for model in models:
                    await call(model, 'close', streams_json='{}')
                for handle in handles:
                    await call(handle, 'close')
                health = json.loads(await call(controller, 'call_json', request='{"method":"health"}'))
                self.assertEqual(health['global_private_reserved_pages'], 0)
                self.assertEqual(health['global_held_references'], 0)
            try:
                asyncio.run(scenario())
            finally:
                tensors.clear()
                handles.clear()
                for client in clients:
                    client.close()

    def test_shared_sdk_preserves_canonical_page_and_compact_tensor_geometry(self):
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with base.fixture() as (controller, config):
            managers, tensors = [], []
            async def scenario():
                for rank in range(2):
                    manager = NativeDataFlowManager(config=dict(socket=config['socket'],
                        model='cyclic-sdk', revision='r', devices={'cpu': dict(weight='cpu', tmp='cpu')}))
                    managers.append(manager)
                    manager.configure_model_layout(2, [['0']], replica_participants=[0, 1])
                    tensor, pages = await manager.alloc_global_params_async('kv_cache',
                        resource_group=dict(group_id='full', kind='token_pages', same_slots=True), sub_names_list=[['kv']], page_count=4, page_size=4, mid_shape=[],
                        slice_names_list=[['0']], post_shape=[1], dtype=torch.uint8,
                        device='cpu', first_n_token_for_dummy_output=4,
                        page_stripe=dict(stride=2, first=rank))
                    self.assertEqual(pages, 4)
                    self.assertEqual(tuple(tensor.shape), (20, 1, 1))
                    tensors.append(tensor)
                    del tensor
                coverage = [manager.global_params_declarations(rank=rank)
                            for rank, manager in enumerate(managers)]
                for rank, manager in enumerate(managers):
                    await manager.global_params_final_handle_async(rank=rank, coverage=coverage)
                    manifest = manager.model_manifests['kv_cache']
                    component = manifest['components'][0]
                    self.assertEqual(component['layout']['tensor']['page_size'], 4)
                    self.assertEqual(component['layout']['codec'], dict(kind='l1_block'))
                    self.assertEqual(component['page_stripe'], dict(stride=2, first=rank))
                    declarations = manifest['resource']['layout_coverage']['declarations']
                    self.assertTrue(all(layout['codec']['kind'] == 'l1_block'
                        for declaration in declarations
                        for layout in declaration['canonical_component_layouts'].values()))
                tensors.clear()
                for manager in managers:
                    await manager.stop_async()
                from omni_flow.utils.native_runtime.asyncio import call_native
                health = json.loads(await call_native(controller.call_json_async,
                    base.native.NativeCompletionPort, request='{"method":"health"}'))
                self.assertEqual(health['global_held_references'], 0)
            try:
                asyncio.run(scenario())
            finally:
                tensors.clear()
                for manager in managers:
                    manager._native_client.close()

    def test_real_sglang_mla_pool_uses_native_compact_token_views(self):
        self._real_sglang_pool("cpu")

    def test_real_sglang_mla_cuda_pool_scatter_uses_native_compact_token_views(self):
        if not base.cuda:
            self.skipTest("explicit private CUDA integration gate")
        self._real_sglang_pool("cuda:0")

    def _real_sglang_pool(self, device):
        import torch
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
        from sglang.srt.integration import external_pool
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        with base.fixture(device=device != "cpu") as (controller, config):
            managers, caches, pools = [], [], []
            async def scenario():
                for rank in range(2):
                    manager = NativeDataFlowManager(config=dict(socket=config['socket'],
                        model='cyclic-sglang-pool', revision='r', devices={'cpu': dict(weight='cpu', tmp='cpu')} if device == 'cpu' else
                        {device: dict(weight='gpu', tmp='gpu')}))
                    managers.append(manager)
                    manager.configure_model_layout(2, [['0']], replica_participants=[0, 1])
                    cache = SharedKVAndWeightManager(params_manager=manager)
                    caches.append(cache)
                    cache.kv_page_stripe = dict(stride=2, first=rank)
                    cache.model_runner = NS(model_config=NS(is_hybrid_swa=False, linear_attn_registry_result=None))
                    with patch.object(external_pool, 'initialized_external_cache', return_value=cache):
                        pool = MLATokenToKVPool(size=8, page_size=2, dtype=torch.float32,
                            kv_lora_rank=2, qk_rope_head_dim=0, layer_num=1, device=device,
                            enable_memory_saver=False)
                    pools.append(pool)
                    self.assertEqual(tuple(pool.kv_buffer[0].shape), (10, 1, 2))
                    from omni_flow.compute_flow.llm.backends.sglang.slots import create_external_allocator
                    allocator = create_external_allocator(pool)
                    self.assertEqual(allocator.page_size, 2)
                    self.assertEqual(allocator.size, 16)
                    self.assertEqual(allocator.physical_token_capacity, 10)
                    self.assertEqual(allocator.index_token_capacity, 20)
                    # Canonical widened slots for 4 pages (2 tokens each): [2, 3, 6, 7]
                    # page 0 -> rank0 slot1 (c=2), page 1 -> rank1 slot1 (c=3),
                    # page 2 -> rank0 slot3 (c=6), page 3 -> rank1 slot3 (c=7).
                    req = NS(input_extra_infos={'omni_flow': {'slots': [2, 3, 6, 7]}})
                    indices = allocator.map_extend([req], [0], [8], 8)
                    self.assertEqual(indices.tolist(), [4, 5, 6, 7, 12, 13, 14, 15])
                    if device != 'cpu':
                        from sglang.kernels.ops.kvcache import mla_buffer
                        from sglang.srt.layers.dcp import layout as dcp_layout
                        pool.kv_buffer[0].fill_(-77.)
                        source = torch.arange(16, dtype=torch.float32, device=device).view(8, 1, 2)
                        fake_parallel = NS(attn_dcp_size=2, attn_dcp_rank=rank, dcp_interleave_size=2)
                        with patch.object(mla_buffer, 'get_parallel', return_value=fake_parallel), \
                             patch.object(dcp_layout, 'get_parallel', return_value=fake_parallel):
                            pool._scatter_mla_rows(pool.kv_buffer[0], indices, source, None)
                        torch.cuda.synchronize()
                        expected = torch.full((10, 1, 2), -77., dtype=torch.float32)
                        for index in range(8):
                            loc = int(indices[index])
                            blk = loc // 2
                            if blk % 2 == rank:
                                expected[(blk // 2) * 2 + (loc % 2)] = source[index].cpu()
                        torch.testing.assert_close(pool.kv_buffer[0].cpu(), expected, rtol=0, atol=0)
                coverage = [manager.global_params_declarations(rank=rank)
                            for rank, manager in enumerate(managers)]
                for rank, manager in enumerate(managers):
                    await manager.global_params_final_handle_async(rank=rank, coverage=coverage)
                    component = manager.model_manifests['kv_cache']['components'][0]
                    self.assertEqual(component['layout']['tensor']['page_size'], 2)
                    self.assertEqual(component['layout']['codec'], dict(kind='l1_block'))
                    self.assertEqual(component['page_stripe'], dict(stride=2, first=rank))
                for pool in pools:
                    pool.kv_buffer.clear()
                for cache in caches:
                    cache._native_padding_views.clear()
                for manager in managers:
                    await manager.stop_async()
                from omni_flow.utils.native_runtime.asyncio import call_native
                health = json.loads(await call_native(controller.call_json_async,
                    base.native.NativeCompletionPort, request='{"method":"health"}'))
                self.assertEqual(health['global_held_references'], 0)
            try:
                asyncio.run(scenario())
            finally:
                for pool in pools:
                    pool.kv_buffer.clear()
                for cache in caches:
                    cache._native_padding_views.clear()
                for manager in managers:
                    manager._native_client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    base.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
