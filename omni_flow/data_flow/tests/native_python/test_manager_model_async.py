"""Real shared manager async registration and mixed cache resource layouts."""
import argparse
import asyncio
import gc
from pathlib import Path
from threading import RLock
import unittest

import torch
import test_native_client as base
from omni_flow.data_flow.client.manager import NativeDataFlowManager
from omni_flow.utils.native_runtime.asyncio import call_native


class ManagerModelAsync(unittest.TestCase):
    def test_async_registration_seals_full_window_and_state_pools(self):
        with base.fixture() as (client, _):
            manager = object.__new__(NativeDataFlowManager)
            manager._native_client = client
            manager._native_cuda_streams = None
            manager.model, manager.revision = 'manager-async', 'r1'
            manager._equivalents, manager._mm_ordinals = {}, {}
            manager._models, manager._model_tensors = {}, {}
            manager._model_lock = RLock()
            manager._restored_model_manifests, manager.model_manifests, manager.config = {}, {}, {}
            manager.configure_model_layout(1, [['0']])

            async def scenario():
                tensors = []
                for group, kind, pages, page_size in (
                    ('full', 'token_pages', 4, 4), ('window', 'window_pages', 3, 4),
                    ('linear', 'state_slots', 2, 1),
                ):
                    args = dict(sub_names_list=[[group]], page_count=pages, page_size=page_size,
                        mid_shape=[1], slice_names_list=[['0']], post_shape=[2], dtype=torch.uint8,
                        device='cpu', first_n_token_for_dummy_output=page_size, slot_group=group,
                        resource_group=dict(same_slots=False, group_id=group, kind=kind))
                    if group == 'linear':
                        tensor, count = await manager.alloc_global_params_async('kv_cache', **args)
                    else:
                        views, count = await manager.alloc_global_param_views_async('kv_cache', **args)
                        tensor = views.pop((group,))
                    self.assertEqual(count, pages)
                    tensor.fill_(pages)
                    tensors.append(tensor)
                manifests = await manager.global_params_final_handle_async()
                self.assertEqual(set(manifests), {'kv_cache'})
                self.assertEqual(await manager.finalized_global_params_page_count_async(
                    name='kv_cache', page_size=4, device='cpu', rank=0, tp_size=1), 4)
                groups = manager.restored_global_params_resource_capacities(name='kv_cache', device='cpu')
                self.assertEqual({g['group_id']: (g['slots'], g['page_size']) for g in groups},
                                 {'full': (4, 4), 'window': (3, 4), 'linear': (2, 1)})
                self.assertTrue(all(torch.all(t == n).item() for t, n in zip(tensors, (4, 3, 2))))
                del tensor
                tensors.clear()
                gc.collect()
                for handle in manager._model_tensors['kv_cache']:
                    await call_native(handle.close_async, base.native.NativeCompletionPort)
                self.assertTrue(await call_native(manager._models['kv_cache'].retire_async,
                                                  base.native.NativeCompletionPort))
                await call_native(manager._models['kv_cache'].close_async, base.native.NativeCompletionPort)
            asyncio.run(scenario())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
