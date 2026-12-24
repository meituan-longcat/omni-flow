"""Actual independent worker clients complete one original multi-rank child."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
from contextlib import ExitStack
import threading
import asyncio
import copy
import json
import os
from pathlib import Path
import socket
import unittest

import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native, await_native
from omni_flow.data_flow.client.sequence import DataFlowV2Sequence


async def call(owner, method, **kwargs):
    value = await call_native(getattr(owner, method + '_async'), h.native.NativeCompletionPort, **kwargs)
    return json.loads(value) if isinstance(value, str) else value


class FrozenChildTest(unittest.TestCase):
    def test_two_workers_complete_one_child_before_source_export(self):
        self.exercise(cancel_before_second=False)

    def test_coalesced_parent_keeps_all_child_components(self):
        self.exercise(cancel_before_second=False, components_per_rank=2)

    def test_coalesced_parent_completion_only_worker_keeps_child_components(self):
        self.exercise(cancel_before_second=False, import_all=False, components_per_rank=2)

    def test_cancelled_observer_does_not_complete_other_rank(self):
        self.exercise(cancel_before_second=True)

    def test_original_request_cancels_unexported_child_rank(self):
        self.exercise(cancel_before_second=False, cancel_request_early=True)

    def test_original_request_cancel_before_seal_retires_confirmed_child(self):
        self.exercise(cancel_before_second=False, cancel_before_seal=True)

    def test_completion_only_worker_does_not_need_producer_import(self):
        self.exercise(cancel_before_second=False, import_all=False)

    def test_modified_ticket_cannot_select_another_submission_delegate(self):
        self.exercise(cancel_before_second=False, forged_delegate=True)

    def test_bounded_children_cover_257_slots_on_each_rank(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257)

    def test_collection_cancelled_freeze_observer_keeps_all_children(self):
        self.exercise(cancel_before_second=True, collection=True, pages=257)

    def test_partial_child_creation_failure_drains_original_scope(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257, bad_last_slot=True)

    def test_collection_cancel_before_seal_has_explicit_drain(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257, cancel_before_seal=True)

    def test_collection_cancel_and_drain_uses_original_request_fences(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257, cancel_collection=True)

    def test_collection_lost_cancel_ack_still_drains_original_sources(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257,
                      cancel_collection=True, lose_cancel_ack=True)

    def test_lost_prepare_observer_is_retained_by_original_guard(self):
        self.exercise(cancel_before_second=False, collection=True, pages=257, lost_prepare=True)

    def test_multiple_components_keep_original_fence_contract(self):
        cases = ({}, {'cancel_before_second': True}, {'cancel_request_early': True},
                 {'cancel_before_seal': True}, {'import_all': False},
                 {'forged_delegate': True}, {'collection': True, 'pages': 257},
                 {'collection': True, 'lost_prepare': True, 'pages': 257},
                 {'collection': True, 'cancel_before_second': True, 'pages': 257},
                 {'collection': True, 'bad_last_slot': True, 'pages': 257},
                 {'collection': True, 'cancel_before_seal': True, 'pages': 257})
        for case in cases:
            with self.subTest(case=case):
                self.exercise(**dict(cancel_before_second=False, components_per_rank=2) | case)

    def test_publication_prefix_does_not_wait_for_unwritten_tail(self):
        for unused in (2, 32):
            with self.subTest(unused_pages=unused):
                self.exercise(cancel_before_second=False, pages=23,
                              unused_pages=unused, components_per_rank=2)

    def exercise(self, *, cancel_before_second, cancel_request_early=False, cancel_before_seal=False, forged_delegate=False, import_all=True, collection=False, pages=2, bad_last_slot=False, lost_prepare=False, components_per_rank=1, unused_pages=0, cancel_collection=False, lose_cancel_ack=False):
        library = os.environ.get('OMNI_FLOW_V2_TRANSFER_LIBRARY')
        if not library:
            self.skipTest('explicit real TransferEngine library required')
        def port():
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                return probe.getsockname()[1]
        secret = 'NATIVE_CHILD_TEST_SECRET'
        previous = os.environ.get(secret)
        os.environ[secret] = 'native-child-authenticated-test-secret-00000000'
        def configure(config):
            config.update(endpoint=f'127.0.0.1:{port()}', namespace='native-child', metadata_domain='native-child')
            config['transport'] = dict(kind='mooncake', library=library, host='127.0.0.1', port=port(), protocol='tcp', timeout_ms=5000)
            config['remote'] = dict(bind=config['endpoint'], namespace=config['namespace'], token_env=secret,
                allowed_peers=['127.0.0.1'], max_connections=8, handshake_ms=3000, staging_pool='staging')
            config['pools'].append(dict(name='staging', slots=max(16, min(pages, 256)), page_bytes=64, storage=dict(medium='host', pinned=True)))
        try:
            with h.kv_fixture(configure=configure) as (controller, config):
                resource = dict(name='distributed-child', parameter='child-kv', revision='r1', schema='u8',
                    layout='split-heads', components=[])
                models = [controller.model_pools(json.dumps(dict(resource=resource, tp_size=2))) for _ in range(2)]
                full = dict(version=2, sub_axes=[['kv']], slice_axes=[['h0', 'h1']],
                    tensor=dict(page_size=32, mid_shape=[], post_shape=[], dtype='u8', dummy_prefix_rows=0, sliding_window=None),
                    codec=dict(kind='l1_block'))
                handles = []
                for rank, model in enumerate(models):
                    shard = copy.deepcopy(full)
                    shard['slice_axes'] = [[f'h{rank}']]
                    for component in range(components_per_rank):
                        shard['sub_axes'] = [[f'kv{component}']]
                        full['sub_axes'] = [[f'kv{component}']]
                        handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=shard, canonical_layout=full, page_count=pages + unused_pages + 2, device=None))))
                declarations = [json.loads(model.declaration_json(rank)) for rank, model in enumerate(models)]
                manifests = [json.loads(h.seal_model(model, rank, json.dumps(declarations))) for rank, model in enumerate(models)]
                barriers = ExitStack()
                entered, release = threading.Event(), threading.Event()
                submitted_children = 0
                cancellation_dropped = False
                drained_observations = []
                def after_response(packet, reply):
                    nonlocal cancellation_dropped
                    if packet.get('method') == 'transfer' and packet['request'].get('operation') == 'cancel_request' and not cancellation_dropped:
                        self.assertEqual(reply['status'], 'ok')
                        cancellation_dropped = True
                        return False
                    if cancellation_dropped and packet.get('method') == 'observe_operations':
                        drained_observations.append(reply)
                def before_request(packet):
                    nonlocal submitted_children
                    if packet.get('request', {}).get('operation') == 'submit_publication_fence_v1':
                        submitted_children += 1
                        if submitted_children == 2:
                            entered.set()
                            if not release.wait(10):
                                raise RuntimeError('test child submission barrier timed out')
                worker_socket = barriers.enter_context(h.rpc_barrier_proxy(config['socket'], before_request)) if lost_prepare else config['socket']
                if lose_cancel_ack:
                    worker_socket = barriers.enter_context(h.rpc_barrier_proxy(
                        config['socket'], lambda packet: None, after_response=after_response, control=True))
                workers = [h.native.Client(worker_socket) for _ in range(2)]
                async def scenario():
                    serving = controller.begin_request('serving', 'child')
                    request = controller.begin_request('request', 'child')
                    await call(controller, 'register_serving', request=serving,
                        declaration_json=json.dumps(dict(revision='r1', participants=[0, 1])))
                    lease = await call(controller, 'kv_sequence_prepare',
                        config_json=json.dumps(KvResourceProjection.kv_config_from_manifests(manifests)[0]), request=request,
                        intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=pages + unused_pages)))
                    slots = json.loads(lease.summary_json)['assignment']['private_slots']
                    parent = controller.forward_producer_guard(lease, slots, manifests[0]['components'][0]['pool'])
                    await call(parent, 'prepare')
                    slots = slots[:pages]
                    tickets = [json.loads(parent.ticket_json) for _ in workers]
                    if forged_delegate:
                        tickets[1]['publication_delegate'] = 1
                    guards = [worker.forward_worker_guard(lease.export_forward(), json.dumps(tickets[rank]), parent.capabilities_json,
                        [component['pool'] for component in manifest['components']], rank=rank, ordinal=0, host=True,
                        sequence_has_history=False, import_lease=(import_all or rank == 0))
                        for rank, (worker, manifest) in enumerate(zip(workers, manifests, strict=True))]
                    await asyncio.gather(*(call(guard, 'prepare') for guard in guards))
                    self.assertEqual([guard.producer is not None for guard in guards], [True, import_all])
                    self.assertTrue(guards[0].publication_delegate)
                    self.assertEqual(guards[1].publication_delegate, forged_delegate)
                    groups = [json.loads(guard.publication_group_json) for guard in guards]
                    self.assertEqual({row['rank'] for row in groups[0]['participants']}, {0, 1})
                    self.assertEqual(groups[0]['publication_delegate'], 0)
                    self.assertEqual(groups[1]['publication_delegate'], int(forged_delegate))
                    for key in ('owner', 'request', 'parent_operation', 'participants'):
                        self.assertEqual(groups[0][key], groups[1][key])
                    with self.assertRaisesRegex(Exception, 'submission delegate|original parent producer'):
                        await await_native(guards[1].submit_prepare_frozen_child(slots[:256], serving, 1))
                    prepare = guards[0].submit_prepare_frozen_children if collection else guards[0].submit_prepare_frozen_child
                    complete = 'submit_complete_frozen_children' if collection else 'submit_complete_frozen_child'
                    if bad_last_slot:
                        with self.assertRaises(Exception):
                            await await_native(prepare(slots[:-1] + [2**32 - 1], serving, 1))
                        for guard in guards:
                            guard.record_completion(None)
                        await asyncio.gather(*(call(guard, 'close') for guard in guards))
                        await call(parent, 'close', cancel=True)
                        await call(lease, 'close')
                        self.assertGreater((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                        await call(controller, 'end_request_named', name='request', session='child', cancel=True)
                        self.assertEqual((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                        await call(controller, 'end_request_named', name='serving', session='child')
                        return
                    if lost_prepare:
                        pending = prepare(slots, serving, 1)
                        observation = asyncio.create_task(await_native(pending))
                        async with asyncio.timeout(10):
                            while not entered.is_set():
                                await asyncio.sleep(.001)
                        observation.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await observation
                        await await_native(guards[0].submit_cancel_request())
                        release.set()
                        # No child collection handle was delivered to Python.
                        # Original guard close still joins every retained child.
                        for guard in guards:
                            guard.record_completion(None)
                        await asyncio.gather(*(call(guard, 'close') for guard in guards))
                        await call(parent, 'close', cancel=True)
                        await call(lease, 'close')
                        self.assertGreater((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                        await call(controller, 'end_request_named', name='request', session='child', cancel=True)
                        self.assertEqual((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                        await call(controller, 'end_request_named', name='serving', session='child')
                        return
                    child = await await_native(prepare(slots, serving, 1))
                    wire = json.loads(child.descriptor_json)
                    descriptor = wire['children'][0] if collection else wire
                    if collection:
                        self.assertEqual(len(wire['children']), (pages + 255) // 256)
                    for key in ('owner', 'request', 'parent_operation'):
                        self.assertEqual(groups[0][key], descriptor[key])
                    self.assertEqual(len(groups[0]['participants']), 2)
                    self.assertEqual(len(descriptor['participants']), 2 * components_per_rank)
                    forged = copy.deepcopy(descriptor)
                    forged['participants'][0]['component'] = 9999
                    incomplete = dict(descriptor, participants=descriptor['participants'][1:])
                    duplicate = dict(descriptor, participants=descriptor['participants'] * 2)
                    for invalid in (forged, incomplete, duplicate):
                        with self.assertRaisesRegex(Exception, 'participant|parent ranks'):
                            await await_native(guards[1].submit_complete_frozen_child(json.dumps(invalid)))
                    self.assertEqual({row['rank'] for row in descriptor['participants']}, {0, 1})
                    bad = dict(descriptor, parent_operation=descriptor['allocation_operation'])
                    with self.assertRaisesRegex(Exception, 'parent'):
                        await await_native(guards[1].submit_complete_frozen_child(json.dumps(bad)))
                    if components_per_rank > 1:
                        for participants in (descriptor['participants'][:-1],
                                [dict(row, component=999) if index == 0 else row
                                 for index, row in enumerate(descriptor['participants'])]):
                            bad = dict(descriptor, participants=participants)
                            with self.assertRaisesRegex(Exception, 'physical participant coverage'):
                                await await_native(guards[1].submit_complete_frozen_child(json.dumps(bad)))
                    if cancel_before_seal:
                        await await_native(guards[0].submit_cancel_request())
                    freezing = child.submit_freeze_source()
                    observed = asyncio.create_task(await_native(freezing))
                    if not cancel_before_seal:
                        await await_native(getattr(guards[0], complete)(child.descriptor_json))
                        await asyncio.sleep(.02)
                        self.assertFalse(freezing.done(), 'rank 0 cannot prove rank 1 physical completion')
                    source = None
                    if cancel_request_early or cancel_before_seal:
                        if not cancel_before_seal:
                            await await_native(guards[0].submit_cancel_request())
                        with self.assertRaises(h.native.NativeCancelled):
                            await observed
                    elif cancel_before_second:
                        observed.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await observed
                        # The cancelled observer is terminal, not the native
                        # operation. A new observer still waits for rank 1.
                        reobserving = child.submit_freeze_source()
                        await asyncio.sleep(.02)
                        self.assertFalse(reobserving.done(), 'observer cancellation cannot complete another rank')
                    if not (cancel_request_early or cancel_before_seal):
                        await await_native(getattr(guards[1], complete)(child.descriptor_json))
                        source = await await_native(reobserving if cancel_before_second else child.submit_freeze_source())
                        batches = json.loads(source.descriptor_json)['sources']
                        self.assertEqual(sum(len(batch['ranges']) for batch in batches), pages * 2 * components_per_rank)
                        self.assertEqual(len(batches), 2 * components_per_rank * ((pages + 255) // 256))
                        for batch in batches:
                            self.assertEqual(len({row['participant']['rank'] for row in batch['ranges']}), 1)
                        if not cancel_before_second:
                            self.assertIsNotNone(await observed)
                    if cancel_collection:
                        if lose_cancel_ack:
                            with self.assertRaisesRegex(Exception, 'cancellation unconfirmed'):
                                await await_native(child.submit_drain(cancel_request=True))
                            self.assertTrue(cancellation_dropped)
                            self.assertTrue(drained_observations,
                                'lost cancellation reply must not skip original operation observations')
                            # A second drain uses the same retained handles. It
                            # must finish without needing another cancellation.
                            await await_native(child.submit_drain())
                        else:
                            await await_native(child.submit_drain(cancel_request=True))
                    else:
                        await await_native(guards[0].submit_cancel_request())
                        if collection:
                            await await_native(child.submit_drain())
                    if source is not None:
                        await await_native(source.submit_drain())
                    for guard in guards:
                        guard.record_completion(None)
                    await asyncio.gather(*(call(guard, 'close') for guard in guards))
                    await call(parent, 'close', cancel=True)
                    await call(lease, 'close')
                    # Cancelled operations stay in the original request ledger;
                    # physical drain alone must not manufacture a success ACK.
                    self.assertGreater((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                    await call(controller, 'end_request_named', name='request', session='child', cancel=True)
                    self.assertEqual((await call(controller, 'serving_status', request=serving))['active_activations'], 0)
                    await call(controller, 'end_request_named', name='serving', session='child')
                try:
                    asyncio.run(asyncio.wait_for(scenario(), 60))
                finally:
                    release.set()
                    for worker in workers:
                        worker.close()
                    barriers.close()
                    for handle in handles:
                        handle.close()
                    for model in models:
                        asyncio.run(call(model, 'close'))
        finally:
            if previous is None:
                os.environ.pop(secret, None)
            else:
                os.environ[secret] = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
