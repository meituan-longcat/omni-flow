"""Shared model workspace uses one allocation and every real participant fence."""
import asyncio
import json
import unittest

import test_native_client as base
from omni_flow.utils.native_runtime.asyncio import call_native


async def invoke(client, method, **kwargs):
    return await call_native(getattr(client, method + '_async'), base.native.NativeCompletionPort, **kwargs)


async def rpc(client, **request):
    return json.loads(await invoke(client, 'call_json', request=json.dumps(request)))


class ModelWorkspaceTest(unittest.TestCase):
    def test_explicit_byte_and_gb_capacity_cold_tiers_allocate_exact_slots(self):
        with base.fixture() as (controller, server):
            peer = base.native.Client(server['socket'])
            layout = dict(
                version=2,
                sub_axes=[['kv']],
                slice_axes=[['0']],
                tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype='u8',
                            dummy_prefix_rows=4, sliding_window=None),
                codec=dict(kind='l1_block'),
            )
            component_cfg = dict(
                layout=layout,
                canonical_layout=layout,
                resource_group=dict(group_id='tokens', kind='token_pages', same_slots=True),
                page_count=4,
                device=None,
            )
            try:
                for name, tier, expected_slots in (
                    ('cold-bytes', dict(storage=dict(medium='host'), capacity_bytes=40), 5),
                    ('cold-gb', dict(storage=dict(medium='host'), capacity_gb=48.0 / (1024 ** 3)), 6),
                ):
                    resource = dict(name=name, parameter=name, revision='r',
                                    schema='u8', layout='native', components=[])
                    model = peer.model_pools(json.dumps(dict(resource=resource, tiers=[tier])))
                    handle = model.add_component(json.dumps(component_cfg))
                    try:
                        declaration = json.loads(model.declaration_json(0))
                        self.assertEqual(len(declaration['cold_tiers']), 1)
                        cold_component = declaration['cold_tiers'][0]['components'][0]
                        self.assertEqual(cold_component['slots'], expected_slots)
                        self.assertLessEqual(cold_component['slots'] * 8, 48)
                        manifest = json.loads(model.seal(0, json.dumps([declaration])))
                        self.assertEqual(len(manifest['cold_tiers']), 1)
                    finally:
                        handle.close()
                        model.close('{}')

                bad_resource = dict(name='cold-too-small', parameter='cold-too-small', revision='r',
                                    schema='u8', layout='native', components=[])
                bad_model = peer.model_pools(json.dumps(dict(
                    resource=bad_resource,
                    tiers=[dict(storage=dict(medium='host'), capacity_bytes=4)],
                )))
                bad_handle = bad_model.add_component(json.dumps(component_cfg))
                try:
                    with self.assertRaisesRegex(ValueError, 'smaller than one logical page'):
                        bad_model.declaration_json(0)
                finally:
                    bad_handle.close()
                    bad_model.close('{}')
            finally:
                peer.close()

    def test_domain_rendezvous_and_last_physical_fence(self):
        self.exercise('complete')

    def test_missing_member_deadline_is_terminal(self):
        self.exercise('missing')

    def test_conflicting_member_geometry_is_invalid_without_allocation(self):
        self.exercise('conflict')

    def test_manager_shutdown_retains_owner_until_mapped_alias_drops(self):
        import gc
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with base.fixture() as (controller, config):
            manager = NativeDataFlowManager(config=dict(socket=config['socket'],
                model='workspace-close-alias', revision='r', devices={}))
            async def scenario():
                manager.configure_model_layout(1, [['0']])
                tensor, _ = await manager.alloc_global_params_async('kv_cache',
                    resource_group=dict(group_id='full', kind='token_pages', same_slots=True), sub_names_list=[['kv']], page_count=4, page_size=1, mid_shape=[],
                    slice_names_list=[['0']], post_shape=[2], dtype=torch.uint8,
                    device='cpu', first_n_token_for_dummy_output=1)
                await manager.global_params_final_handle_async()
                await invoke(manager._model_pools('kv_cache'), 'reserve_padding')
                with self.assertRaisesRegex(RuntimeError, 'view'):
                    await manager.stop_async()
                self.assertTrue(base.owner(manager._native_client))
                del tensor
                gc.collect()
                await manager.stop_async()
                with self.assertRaisesRegex(RuntimeError, 'stopping'):
                    base.owner(manager._native_client)
                self.assertEqual((await rpc(controller, method='health'))['global_private_reserved_pages'], 0)
            try:
                asyncio.run(scenario())
            finally:
                manager._native_client.close()

    def test_cuda_workspace_uses_importer_ordinal_and_joined_mapping_fence(self):
        import os
        import subprocess
        import sys
        import torch
        if not base.cuda or torch.cuda.device_count() < 2:
            self.skipTest('explicit two-device CUDA integration gate')
        with base.fixture() as (controller, config):
            code = r'''import json,sys,torch
import omni_flow_data_flow_v2_native as native
assert torch.cuda.device_count() == 1
client=native.Client(sys.argv[1])
resource=dict(name='visible-workspace',parameter='visible-workspace',revision='r',schema='u8',layout='native',components=[])
model=client.model_pools(json.dumps(dict(resource=resource)))
layout=dict(version=2,sub_axes=[['kv']],slice_axes=[['0']],tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype='u8',dummy_prefix_rows=1,sliding_window=None),codec=dict(kind='l1_block'))
handle=model.add_component(json.dumps(dict(resource_group=dict(group_id='full',kind='token_pages',same_slots=True),layout=layout,canonical_layout=layout,page_count=4,device=1,consumer_device=0)))
tensor=torch.utils.dlpack.from_dlpack(handle.dlpack())
model.seal()
receipt=json.loads(model.reserve_padding())
slot=receipt['components'][0]['slots'][0]
tensor[slot].fill_(37)
assert tensor[slot].cpu().flatten().tolist()==[37,37]
stream=torch.cuda.current_stream().cuda_stream
del tensor
handle.close()
model.close(json.dumps({0:stream}))
client.close()
'''
            environment=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-'+str(torch.cuda.get_device_properties(1).uuid).removeprefix('GPU-'))
            result=subprocess.run([sys.executable,'-c',code,config['socket']],env=environment,
                text=True,capture_output=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual(base.call(controller,'health')['global_private_reserved_pages'],0)

    def exercise(self, mode):
        with base.fixture(configure=lambda config: config.update(
                model_registration_timeout_ms=100 if mode == 'missing' else 10000)) as (controller, server):
            peers = [base.native.Client(server['socket']) for _ in range(2)]
            models, handles = [], []

            async def scenario():
                resource = dict(name='workspace', parameter='workspace', revision='r',
                                schema='u8', layout='native', components=[])
                for rank, peer in enumerate(peers):
                    model = peer.model_pools(json.dumps(dict(resource=resource, tp_size=2)))
                    models.append(model)
                    layout = dict(version=2, sub_axes=[['kv']], slice_axes=[[str(rank)]],
                                  tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype='u8',
                                              dummy_prefix_rows=4, sliding_window=None), codec=dict(kind='l1_block'))
                    handles.append(await invoke(model, 'add_component', config_json=json.dumps(dict(
                        layout=layout, canonical_layout=dict(layout, slice_axes=[['0', '1']]),
                        resource_group=dict(group_id='tokens', kind='token_pages', same_slots=True),
                        page_count=4, device=None))))
                declarations = [json.loads(model.declaration_json(rank)) for rank, model in enumerate(models)]
                manifests = [json.loads(await invoke(model, 'seal', rank=rank,
                             coverage_json=json.dumps(declarations))) for rank, model in enumerate(models)]
                # Register replay users explicitly so their original request
                # scopes can be cancelled independently of the mapped tensors.
                requests = []
                for rank, peer in enumerate(peers):
                    request = await invoke(peer, 'begin_request', name='workspace-registration', session=str(rank))
                    requests.append(request)
                    component = manifests[rank]['components'][0]
                    await rpc(peer, method='register', request=dict(owner=base.owner(peer), request=request,
                        resources=[manifests[rank]['resource']], pools=[dict(
                            config=dict(name=component['pool'], slots=component['slots'], page_bytes=8,
                                        reserved_prefix_slots=1, storage=dict(medium='host')),
                            domain='global', aligned_group=component['slot_group'])]))
                async def observe(rank, wait_ms=100):
                    return await rpc(peers[rank], method='model_workspace', owner=base.owner(peers[rank]),
                        request=requests[rank], counts={handles[rank].pool: 2 if mode == 'conflict' and rank == 1 else 1}, wait_ms=wait_ms)
                first = await observe(0, 0)
                self.assertFalse(first['ready'])
                with self.assertRaisesRegex(ValueError, 'immutable'):
                    await rpc(peers[0], method='model_workspace', owner=base.owner(peers[0]),
                        request=requests[0], counts={handles[0].pool: 2}, wait_ms=0)
                with self.assertRaisesRegex(ValueError, 'original model registration'):
                    await rpc(peers[1], method='model_workspace', owner=base.owner(peers[1]),
                        request=requests[1], counts={handles[0].pool: 1}, wait_ms=0)
                self.assertEqual((await rpc(controller, method='health'))['global_private_reserved_pages'], 0)
                async def ready(rank):
                    while True:
                        receipt = await observe(rank)
                        if receipt['ready']:
                            return receipt
                if mode in ('missing', 'conflict'):
                    error_type, message = ((RuntimeError, 'registration deadline expired') if mode == 'missing'
                                           else (ValueError, 'counts differ within a logical slot group'))
                    with self.assertRaisesRegex(error_type, message):
                        if mode == 'missing':
                            await asyncio.wait_for(ready(0), 3)
                        else:
                            outcomes = await asyncio.wait_for(asyncio.gather(ready(0), ready(1), return_exceptions=True), 3)
                            self.assertTrue(all(isinstance(error, ValueError) for error in outcomes))
                            raise outcomes[0]
                    # Preserve failure classification and terminality on poll.
                    with self.assertRaisesRegex(error_type, message):
                        await observe(0, 0)
                    self.assertEqual((await rpc(controller, method='health'))['global_private_reserved_pages'], 0)
                    for rank, peer in enumerate(peers):
                        await invoke(peer, 'end_request_named', name='workspace-registration', session=str(rank), cancel=True)
                    for handle in handles:
                        await invoke(handle, 'close')
                    for model in models:
                        await invoke(model, 'close', streams_json='{}')
                    return
                receipts = await asyncio.wait_for(asyncio.gather(ready(0), ready(1)), 10)
                self.assertEqual(receipts[0]['owner'], receipts[1]['owner'])
                self.assertEqual(receipts[0]['operation'], receipts[1]['operation'])
                self.assertEqual(receipts[0]['components'][0]['slots'], receipts[1]['components'][0]['slots'])
                grants = []
                for rank, receipt in enumerate(receipts):
                    self.assertEqual(len(receipt['capabilities']), 1)
                    grant = await invoke(peers[rank], 'attach_owned_grant',
                        capability_json=json.dumps(receipt['capabilities'][0]), host=True)
                    grant.authorize_pool_access()
                    grants.append(grant)
                reserved = (await rpc(controller, method='health'))['global_private_reserved_pages']
                self.assertGreater(reserved, 0)
                # Ending one registration cancels admission, not the other
                # process's accepted Host access or the allocation behind it.
                await invoke(peers[0], 'end_request_named', name='workspace-registration', session='0', cancel=True)
                await invoke(grants[0], 'close')
                self.assertEqual((await rpc(controller, method='health'))['global_private_reserved_pages'], reserved)
                await invoke(grants[1], 'close')
                async def drained():
                    while (await rpc(controller, method='health'))['global_private_reserved_pages']:
                        await asyncio.sleep(.01)
                await asyncio.wait_for(drained(), 5)
                await invoke(peers[1], 'end_request_named', name='workspace-registration', session='1', cancel=True)
                for handle in handles:
                    await invoke(handle, 'close')
                for model in models:
                    await invoke(model, 'close', streams_json='{}')
            try:
                asyncio.run(scenario())
            finally:
                handles.clear()
                for peer in peers:
                    peer.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
