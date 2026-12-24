"""Real Host MM stage-local TP coverage and complete pipeline admission."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import copy
import json
from pathlib import Path
import unittest
import test_native_client as base


class PipelineModelTest(unittest.TestCase):
    def test_two_stage_tp2_registration_padding_and_atomic_request(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.model_resources import ModelPoolResources
        async def invoke(owner, method, **kwargs):
            return await call_native(getattr(owner, method + '_async'), base.native.NativeCompletionPort, **kwargs)
        with base.fixture() as (controller, server):
            peers = [base.native.Client(server['socket']) for _ in range(4)]
            models, handles, manifests, adapters = [], [], [], []
            async def scenario():
                resource = dict(name='pipeline', parameter='pipeline-kv', revision='r', schema='u8',
                                layout='native', components=[])
                for rank, peer in enumerate(peers):
                    stage, local_rank = divmod(rank, 2)
                    layout = dict(version=2, sub_axes=[[f'layer-{stage}']], slice_axes=[[str(local_rank)]],
                        tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype='u8',
                                    dummy_prefix_rows=4, sliding_window=None), codec=dict(kind='l1_block'))
                    # Exercise the shared engine startup adapter, then the real
                    # native registration/seal/admission protocol underneath it.
                    adapter = ModelPoolResources()
                    adapter.model, adapter.revision = 'pipeline-model', 'r'
                    adapter.config = dict(global_resources={'kv': dict(resource)})
                    adapter._equivalents, adapter._models = {}, {}
                    adapter._mm_ordinals, adapter._restored_model_manifests = {}, {}
                    adapters.append(adapter)
                    adapter.configure_model_layout(2, [['0', '1']],
                        replica_participants=[8,2,9,3], pipeline=dict(stage=stage, stages=[[8,2],[9,3]]))
                    configuration = adapter.model_pool_configuration('kv')
                    model = peer.model_pools(json.dumps(configuration))
                    models.append(model)
                    handles.append(await invoke(model, 'add_component', config_json=json.dumps(dict(
                        layout=layout, canonical_layout=dict(layout, slice_axes=[['0','1']]),
                        resource_group=dict(group_id='full', kind='token_pages', same_slots=True),
                        page_count=4, device=None))))
                declarations = [[json.loads(models[stage*2+rank].declaration_json(rank)) for rank in range(2)]
                                for stage in range(2)]
                complete = [member for stage_members in declarations for member in stage_members]
                with self.assertRaisesRegex(ValueError, 'complete all-rank'):
                    await invoke(models[0], 'seal', rank=0, coverage_json=json.dumps(declarations[0]))
                for rank, model in enumerate(models):
                    stage, local_rank = divmod(rank, 2)
                    manifest = json.loads(await invoke(model, 'seal', rank=local_rank,
                                                        coverage_json=json.dumps(complete)))
                    self.assertEqual(manifest['rank'], rank)
                    manifests.append(manifest)
                    discovered = json.loads(await invoke(controller, 'call_json', request=json.dumps(dict(
                        method='describe_models', parameter=manifest['resource']['parameter'], revision='r'))))
                    self.assertEqual(discovered['models'], [], 'seal does not complete initialization')
                    if rank == 0:
                        first_padding = asyncio.create_task(invoke(model, 'reserve_padding'))
                        await asyncio.sleep(.01)
                        self.assertFalse(first_padding.done(), 'workspace must await unsealed peer members')
                    if rank == 1:
                        with self.assertRaisesRegex(ValueError, 'incomplete'):
                            KvResourceProjection.kv_config_from_manifests(manifests)
                paddings = await asyncio.gather(first_padding, *(invoke(model, 'reserve_padding') for model in models[1:]))
                slots = []
                for rank, encoded in enumerate(paddings):
                    padding = json.loads(encoded)
                    self.assertEqual(padding['components'][0]['rank'], rank)
                    slots.append(padding['components'][0]['slots'])
                self.assertTrue(all(value == slots[0] for value in slots))
                config, _, _ = KvResourceProjection.kv_config_from_manifests(manifests)
                blocked = await invoke(controller, 'begin_request', name='before-activation', session='before')
                async def allocate_before_ready():
                    return await invoke(controller, 'kv_sequence_prepare', config_json=json.dumps(config),
                        request=blocked, intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
                with self.assertRaisesRegex(RuntimeError, 'initialization is not complete'):
                    await allocate_before_ready()
                with self.assertRaisesRegex(ValueError, 'original model registration'):
                    await invoke(controller, 'call_json', request=json.dumps(dict(method='activate_model',
                        owner=base.owner(controller), request=blocked, pools=[handles[0].pool])))
                branches = [dict(branch=index, resource=component.get('resource', config['resource']),
                    component=component['component'], source=component['pool'], target=component['pool'],
                    read_page_ids=[], cow_page_ids=[], scratch_pages=1)
                    for index, component in enumerate(config['components'])]
                with self.assertRaisesRegex(RuntimeError, 'initialization is not complete'):
                    await invoke(controller, 'call_json', request=json.dumps(dict(method='transfer', request=dict(
                        operation='submit_allocation_groups', owner=base.owner(controller), request=blocked,
                        items=[dict(operation=12345, branches=branches, aligned=True, persistent_workspace=True)]))))
                for rank, model in enumerate(models):
                    active = await invoke(model, 'activate', streams_json='{}')
                    self.assertEqual(active, rank == len(models) - 1)
                    discovered = json.loads(await invoke(controller, 'call_json', request=json.dumps(dict(
                        method='describe_models', parameter=manifests[0]['resource']['parameter'], revision='r'))))
                    self.assertEqual(len(discovered['models']), 4 if active else 0)
                    if not active:
                        with self.assertRaisesRegex(RuntimeError, 'initialization is not complete'):
                            await allocate_before_ready()
                await invoke(controller, 'end_request_named', name='before-activation', session='before')
                # Bypass SDK validation: the daemon must validate the complete
                # domain against real backing, including other PP stages.
                probe = await invoke(controller, 'begin_request', name='domain-probe', session='domain-probe')
                async def register_domain(domain):
                    return await invoke(controller, 'call_json', request=json.dumps(dict(
                        method='register_model', owner=base.owner(controller), request=probe,
                        manifest=manifests[0], domain=domain)))
                for fault in ('missing-stage', 'epoch', 'endpoint', 'pool', 'device', 'slots', 'peer-group'):
                    bad = copy.deepcopy(complete)
                    if fault == 'missing-stage':
                        bad = bad[:2]
                    elif fault == 'epoch':
                        for member in bad:
                            member['mm_epoch'] += 1
                    elif fault == 'endpoint':
                        for member in bad:
                            member['mm_endpoint'] = 'forged-resource-service'
                    elif fault == 'pool':
                        bad[-1]['components'][0]['pool'] = 'nonexistent-backing'
                    elif fault == 'device':
                        bad[-1]['components'][0]['device'] = 42
                    elif fault == 'slots':
                        for member in bad[2:]:
                            member['components'][0]['slots'] += 1
                    else:
                        for member in bad[2:]:
                            member['components'][0]['resource_group']['group_id'] = 'forged-peer-group'
                    with self.subTest(domain_fault=fault), self.assertRaisesRegex(ValueError, 'DP registration'):
                        await register_domain(bad)
                await register_domain(complete)
                await invoke(controller, 'end_request_named', name='domain-probe', session='domain-probe', cancel=False)
                # Different canonical coverage must not hide overlapping worker
                # identities between two declarations of the same deployment.
                rejected = []
                for stage in range(2):
                    model = controller.model_pools(json.dumps(dict(resource=configuration['resource'], tp_size=1,
                        replica=dict(participants=[8,7]), pipeline=dict(stage=stage, stages=[[8],[7]]))))
                    rejected.append(model)
                    models.append(model)
                    other_layout = dict(layout, sub_axes=[[f'other-layer-{stage}']], slice_axes=[['0']])
                    handles.append(await invoke(model, 'add_component', config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                        layout=other_layout, canonical_layout=other_layout, page_count=4, device=None))))
                rejected_coverage = [json.loads(model.declaration_json(0)) for model in rejected]
                with self.assertRaisesRegex(ValueError, 'participant sets overlap'):
                    await invoke(rejected[0], 'seal', coverage_json=json.dumps(rejected_coverage))
                selected = KvResourceProjection.select_replica_manifests(manifests, [8,2,9,3])
                config, page_size, participants = KvResourceProjection.kv_config_from_manifests(selected)
                # Compute's shared token slot-table contract is explicit; the
                # MM must not infer it from stage names or equal pool sizes.
                self.assertNotIn('same_slot_groups', config)
                self.assertNotIn('publication_groups', config)
                self.assertEqual(len({component['slot_group'] for manifest in manifests
                                     for component in manifest['components']}), 1)
                self.assertEqual([item['rank'] for item in participants], [0,1,2,3])
                self.assertEqual(page_size, 4)
                for rank, adapter in enumerate(adapters):
                    self.assertEqual(adapter._finalized_global_params_page_count(
                        dict(models=manifests), name='kv', page_size=4, device='cpu',
                        rank=rank % 2, tp_size=2), 4)
                    restored = adapter._restored_model_manifests[('kv', None)]
                    self.assertEqual([item['rank'] for item in restored], [rank])
                # A stage-local allocation is now rejected by the registered
                # physical owner. Capacity pressure must cover the full owner.
                pressure_request = await invoke(controller, 'begin_request', name='slot-pressure', session='pressure')
                pressure_config = dict(config, components=config['components'][:2])
                pressure_config.pop('publication_groups', None)
                pressure_config['resource_groups'] = [dict(group, components=[0, 1])
                                                      for group in config['resource_groups']]
                with self.assertRaisesRegex(base.native.NativeOperationFailed, 'allocation omits registered slot owner member'):
                    await invoke(controller, 'kv_sequence_prepare', config_json=json.dumps(pressure_config),
                        request=pressure_request,
                        intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)),
                        allow_prefix_miss=False)
                pressure = await invoke(controller, 'kv_sequence_prepare', config_json=json.dumps(config),
                    request=pressure_request,
                    intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)),
                    allow_prefix_miss=False)
                request = await invoke(controller, 'begin_request', name='pipeline-forward', session='one')
                lease = await invoke(controller, 'kv_sequence_prepare', config_json=json.dumps(config), request=request,
                    intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2)),
                    allow_prefix_miss=False)
                slots = json.loads(lease.pool_slots_json)
                self.assertEqual(set(slots), {handle.pool for handle in handles[:4]})
                self.assertTrue(all(len(value) == 2 for value in slots.values()))
                self.assertTrue(all(value == next(iter(slots.values())) for value in slots.values()),
                    f'one request must retain aligned slots across stage/TP pools: {slots}')
                # Raw callers cannot split a registered physical owner by
                # supplying only one stage, even without SDK group validation.
                original = json.loads(lease.export_forward())
                with self.assertRaisesRegex(ValueError, 'complete same-slot component coverage'):
                    await invoke(controller, 'call_json', request=json.dumps(dict(method='transfer', request=dict(
                        operation='submit_native_producer', owner=base.owner(controller), request=request,
                        producer_operation=controller.next_id(), allocation_operation=original['operation'],
                        ranks=[dict(branch=rank, participant=dict(rank=rank, component=0), indices=[0])
                               for rank in range(2)], pages=[]))))
                # Request and publication ownership cover the complete domain.
                from types import SimpleNamespace as NS
                from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
                from omni_flow.utils.native_runtime.calls import run_async
                pool = handles[0].pool
                producer = controller.forward_producer_guard(lease, slots[pool], pool)
                await invoke(producer, 'prepare')
                ticket = json.loads(producer.ticket_json)
                self.assertEqual([row['rank'] for row in ticket['participants']], [0, 1, 2, 3])
                self.assertEqual(ticket['publication_delegate'], 0)
                producers, requests = [producer], []
                for stage in range(2):
                    for local_rank in range(2):
                        rank = stage * 2 + local_rank
                        runner = NS(tp_rank=local_rank, request_rank=rank, page_size=4,
                            run_device='cpu', _kv_pool_enabled=lambda: True,
                            params_manager=NS(_native_client=peers[rank],
                                _resources=None,
                                model_manifests={'kv_cache': manifests[rank]}))
                        omni = dict(native_forward_handoff=dict(authority=lease.export_forward(), ticket=producer.ticket_json,
                            first=0, completion_templates=await invoke(producer, "completion_templates"),
                            capabilities=producer.capabilities_json),
                            sequence_has_history=False,
                            prefix_len=0, prefill_len=8, slots=slots[handles[rank].pool])
                        req = NS(input_extra_infos={'omni_flow': omni})
                        print(f'prepare worker rank {rank}', flush=True)
                        await run_async(prepare_worker_steps(runner, req, omni), base.native)
                        print(f'prepared worker rank {rank}', flush=True)
                        self.assertEqual(req.native_forward_guard.participant_rank, rank)
                        self.assertEqual(len(req.native_forward_producers), int(rank == 0))
                        self.assertEqual(req.native_forward_guard.publication_delegate, rank == 0)
                        requests.append(req)
                # Transfer one complete logical slot to immutable storage,
                # then release the other private slot across every PP/TP member.
                # This used to be vulnerable to stage-local partial adoption.
                import torch
                for rank, handle in enumerate(handles[:4]):
                    view = torch.utils.dlpack.from_dlpack(handle.dlpack()).reshape(-1, 8)
                    for slot in slots[handle.pool]:
                        view[slot].fill_(rank + 11)
                    del view
                selected_slots = slots[pool][:1]
                delegate = requests[0].native_forward_guard
                proof, descriptor = delegate.publication.plan(selected_slots, None, delegate.producer.operation)
                publication = delegate.publication.publish_prefill(4, 0, 4, [proof], selected_slots, [123])
                pending = asyncio.create_task(invoke(publication, 'result', timeout=None))
                for req in requests[:-1]:
                    req.native_forward_guard.submit_publication_completion(descriptor, None)
                await asyncio.sleep(.02)
                self.assertFalse(pending.done(), 'incomplete PP/TP group became visible')
                requests[-1].native_forward_guard.submit_publication_completion(descriptor, None)
                await asyncio.wait_for(pending, 5)
                for req in requests:
                    req.native_forward_guard.record_completion(None)
                for req in requests:
                    print(f'close worker rank {req.native_forward_guard.participant_rank}', flush=True)
                    await invoke(req.native_forward_guard, 'close')
                for producer in producers:
                    print('close stage producer', flush=True)
                    # Publication moved one complete slot; seal and drain the
                    # original producer before freeing the remaining slot.
                    completion = await invoke(producer.producer, 'finish_private')
                    await invoke(completion, 'result', timeout=None)
                    await invoke(producer, 'close')
                await invoke(lease, 'close')
                await invoke(pressure, 'close')
                await invoke(controller, 'end_request_named', name='slot-pressure', session='pressure', cancel=False)
                await invoke(controller, 'end_request_named', name='pipeline-forward', session='one', cancel=False)
                # A warm request must see every published shard and reuse all
                # safely released capacity without losing a partial owner slot.
                reader = await invoke(controller, 'begin_request', name='pipeline-reader', session='reader')
                warm = await invoke(controller, 'kv_sequence_prepare', config_json=json.dumps(config), request=reader,
                    intent_json=json.dumps(dict(read_page_ids=[123], cow_source_page_id=None, private_pages=2)),
                    allow_prefix_miss=False)
                for rank, component in enumerate(config['components']):
                    data = json.loads(await invoke(controller, 'call_json', request=json.dumps(dict(method='read',
                        resource=component.get('resource', config['resource']), component=component['component'],
                        page_id=123, pool=component['pool']))))
                    self.assertEqual(data['bytes'], [rank + 11] * 8)
                await invoke(warm, 'close')
                await invoke(controller, 'end_request_named', name='pipeline-reader', session='reader', cancel=False)
                health = json.loads(await invoke(controller, 'call_json', request='{"method":"health"}'))
                self.assertEqual(health['global_private_quarantined_pages'], 0)
                handles.clear()
                for index, model in enumerate(models):
                    await invoke(model, 'retire')
                    await invoke(model, 'close', streams_json='{}')
                    if index == 0:
                        discovered = json.loads(await invoke(controller, 'call_json', request=json.dumps(dict(
                            method='describe_models', parameter=manifests[0]['resource']['parameter'], revision='r'))))
                        self.assertEqual(discovered['models'], [], 'retiring member must withdraw its whole DP domain')
            try:
                asyncio.run(scenario())
            finally:
                handles.clear()
                for peer in peers:
                    peer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
