"""Actual native ownership through shared handoff and SGLang group projections."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from omni_flow.compute_flow.llm.backends.tests.native_mm_fixture import client as base


class SharedHybridHandoffTest(unittest.TestCase):
    def test_legacy_packed_planes_use_real_native_model_pool_storage(self):
        import torch
        from unittest.mock import patch
        from sglang.srt.integration import external_pool
        from omni_flow.compute_flow.llm.backends.sglang.padding import install_private_padding
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolFP4, MLATokenToKVPoolFP4
        from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
        def configure(config):
            config.update(metadata_domain='packed-pools')
            config['registration']['max_pools'] = 32
        with base.fixture(configure=configure) as (client, _):
            for mode in ('mha', 'mha_recipe', 'mla', 'index'):
                heads = 2 if mode in ('mha', 'mha_recipe') else 1
                fields = ({'k_buffer': 16, 'v_buffer': 16, 'k_scale_buffer': 2, 'v_scale_buffer': 2}
                          if mode in ('mha', 'mha_recipe') else {'kv_buffer': 16, 'kv_scale_buffer': 2}
                          if mode == 'mla' else {'index_k_with_scale_buffer': 132})
                model = client.model_pools(json.dumps(dict(resource=dict(name=mode, parameter=mode,
                    revision='r', schema='u8', layout=mode, components=[]))))
                handles = {}
                for name, width in fields.items():
                    for layer in (3, 4):
                        layout = dict(version=2, sub_axes=[[name], [str(layer)]], slice_axes=[[str(head) for head in range(heads)]],
                            tensor=dict(page_size=64, mid_shape=[], post_shape=[width], dtype='u8',
                                        dummy_prefix_rows=64, sliding_window=None), codec=dict(kind='l1_block'))
                        handles[name, layer] = model.add_component(json.dumps(dict(layout=layout,
                            canonical_layout=layout, page_count=2, device=None,
                            resource_group=dict(same_slots=False, group_id='full', kind='token_pages'))))
                manifest = json.loads(base.seal_model(model))
                tensors = {key: torch.utils.dlpack.from_dlpack(value.dlpack()) for key, value in handles.items()}
                for tensor in tensors.values():
                    tensor.fill_(37)
                def alloc(name, fields, layers, pages, page_size, head_ids, shape, dtype, device, **kwargs):
                    self.assertEqual((pages, page_size, len(head_ids), dtype), (2, 64, heads, torch.uint8))
                    return tensors[fields[0], layers[0]], 2
                config = SimpleNamespace(is_hybrid_swa=False, linear_attn_registry_result=None,
                                         get_total_num_kv_heads=lambda: heads)
                cache = SimpleNamespace(model_config=config, model_runner=SimpleNamespace(model_config=config), attn_tp_group=SimpleNamespace(world_size=1, rank_in_group=0), alloc_global_params=alloc)
                pool = SimpleNamespace(size=128, page_size=64, start_layer=3, layer_num=2, device='cpu',
                    head_num=heads, head_dim=32, v_head_dim=32, kv_cache_dim=32, store_dtype=torch.uint8,
                    kv_cache_layout='nhd', post_capture_active=False, skip_topk_layers=[False, False],
                    index_head_dim=128, quant_block_size=128, index_k_with_scale_buffer_dtype=torch.uint8)
                with patch.object(external_pool, 'initialized_external_cache', return_value=cache):
                    if mode == 'mha_recipe':
                        from contextlib import nullcontext
                        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
                        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import FP4MXBlock16KVCacheMethod
                        pool.quant_method = FP4MXBlock16KVCacheMethod()
                        pool.enable_custom_mem_pool = False
                        pool.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())
                        pool._check_quantized_buffer_access_requirements = lambda: MHATokenToKVPool._check_quantized_buffer_access_requirements(pool)
                        MHATokenToKVPool._create_quantized_buffers(pool)
                        buffers = {name: getattr(pool, name) for name in fields}
                    elif mode == 'index':
                        buffers = {'index_k_with_scale_buffer': IndexKeyCache(pool, 128).buffer}
                    else:
                        (MHATokenToKVPoolFP4 if mode == 'mha' else MLATokenToKVPoolFP4)._create_buffers(pool)
                        buffers = {name: getattr(pool, name) for name in fields}
                # Mapping must preserve every existing row. Private padding is
                # installed only after the real native pool grants its slot;
                # row zero belongs to shared storage, not engine scratch.
                for values in buffers.values():
                    for value in values:
                        self.assertTrue(torch.all(value == 37))
                cache.params_manager = SimpleNamespace(model_manifests={'kv_cache': manifest},
                    _model_pools=lambda name: model,
                    activate_global_params=lambda: model.activate(streams_json=base.initialization_streams()))
                cache.tp_rank = 0
                cache.tp_size = 1
                runner = SimpleNamespace(request_cache=cache,
                    req_to_token_pool=SimpleNamespace(req_to_token=torch.full((2, 4), -1)),
                    token_to_kv_pool=None,
                    token_to_kv_pool_allocator=SimpleNamespace())
                install_private_padding(runner)
                first = runner.external_padding_token
                self.assertGreaterEqual(first, 64)
                self.assertLess(first, 192)
                self.assertTrue(torch.all(runner.req_to_token_pool.req_to_token[0] == first))
                self.assertTrue(torch.all(runner.req_to_token_pool.req_to_token[1] == -1))
                for name, values in buffers.items():
                    for index, value in enumerate(values):
                        self.assertEqual(value.data_ptr(), tensors[name, index + 3].data_ptr())
                        logical = value.view(192, -1)
                        self.assertTrue(torch.all(logical[first:first + 64] == 0))
                        self.assertTrue(torch.all(logical[:first] == 37))
                        self.assertTrue(torch.all(logical[first + 64:] == 37))
                del pool, value, logical, tensor, values
                buffers.clear()
                tensors.clear()
                cache._native_padding_views.clear()
                handles.clear()
                # ModelPools must drain its private padding lease before it
                # unregisters component pools; child handles are borrowed.
                model.close()

    def test_cold_full_window_state_guards_feed_engine_tables_and_drain(self):
        import torch
        from omni_flow.compute_flow.llm.backends.tests.native_held_checkpoint_fixture import NativeHybridCheckpointFixture
        from omni_flow.compute_flow.llm.backends.sglang.slots import create_external_allocator, ExternalStateSlotAllocator
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        # Use the production generation owner and numerical driver. The removed
        # Python begin/terminal callbacks are not a second resource authority.
        fixture = NativeHybridCheckpointFixture()
        # Two independently held requests each need 3 resident + 4 workspace
        # window pages, plus the original padding page.
        fixture.window_page_count = 16
        with fixture:
            info, resident = fixture.writer(prefill=9)
            wire, checkpoint = fixture.checkpoint_output()
            info.update(checkpoint, max_new_tokens=0, native_publication_stride=1024)
            request = fixture.admit(info)
            fixture.require_ready([request])
            state, tracking = ExternalStateSlotAllocator(
                size=fixture.state_page_count, device='cpu').request_slots(request, tracking_slots=2)
            self.assertEqual(state.tolist(), [resident])
            self.assertEqual(tracking.numel(), 2)
            pool = object.__new__(SWAKVPool)
            pool.size = fixture.token_page_count * 4
            pool.size_swa = fixture.window_page_count * 4
            pool.page_size, pool.device, pool.dtype = 4, 'cpu', torch.float32
            pool.full_kv_pool = SimpleNamespace(size=pool.size, page_size=4,
                external_physical_token_capacity=pool.size + 4, external_reserved_tokens=4)
            pool.swa_kv_pool = SimpleNamespace(size=pool.size_swa, page_size=4,
                external_sliding_window=8, external_resource_group='window:8',
                external_physical_token_capacity=pool.size_swa + 4, external_reserved_tokens=4)
            allocator = create_external_allocator(pool)
            full = allocator.map_extend([request], [0], [9], 9)
            window = allocator.translate_loc_from_full_to_swa(full)
            self.assertEqual(window.unique().numel(), 9)
            def kernel(batch):
                for plane in fixture.planes.values():
                    plane[resident].fill_(19)
                    plane[tracking] = 29
                fixture.window_plane[window] = 23
            batch, _ = fixture.forward_state(request, resident, 0, 9, kernel=kernel)
            self.assertEqual(request.native_prepared_request.accepted_end, 9)
            request.output_ids, request.finished_len = [], None
            fixture.finish(request)
            self.assertEqual(fixture.control.active_requests, 0)
            # Only the original terminal/IO fence permits source reuse. The
            # checkpoint must keep the exact numerical rows after that reuse.
            for plane in fixture.planes.values():
                plane[resident].fill_(97)
            snapshot = fixture.read_output(wire)
            metadata = request.output_extra_info['native_state_checkpoint']
            self.assertEqual(metadata['end'], 9)
            for name in fixture.field_names:
                self.assertTrue(torch.all(snapshot[name][metadata['row']] == 19))
            next_info, target = fixture.writer(prefill=10)
            self.assertNotEqual(target, resident)
            next_info.update(prefix_len=9, max_new_tokens=0,
                native_state_restore=fixture.restore_descriptor(wire, 9, metadata['row']))
            next_request = fixture.admit(next_info)
            fixture.require_ready([next_request])
            _, next_tracking = ExternalStateSlotAllocator(
                size=fixture.state_page_count, device='cpu').request_slots(next_request, tracking_slots=2)
            for plane in fixture.planes.values():
                plane[target].fill_(0)
                plane[next_tracking] = 71
            observed = []
            def restored(batch):
                for plane in fixture.planes.values():
                    self.assertTrue(torch.all(plane[target] == 19))
                    self.assertTrue(torch.all(plane[next_tracking] == 71))
                observed.append(True)
            restored_batch, _ = fixture.forward_state(next_request, target, 9, 1, kernel=restored)
            self.assertEqual(observed, [True])
            fixture.finish(next_request, cancelled=True)
            self.assertEqual(fixture.control.active_requests, 0)
            del batch, restored_batch, plane


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    base.cuda = False
    unittest.main(argv=[__file__], verbosity=2)
