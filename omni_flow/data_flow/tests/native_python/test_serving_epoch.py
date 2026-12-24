"""Serving admission is borrowed by actual MM allocations, not Python counters."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native


class ServingEpoch(unittest.TestCase):
    def test_held_writer_activation_fence_drains_without_releasing_parent(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('held-serving', 'r1')
            request = client.begin_request('held-writer', 'session')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                lease = await call(client, 'kv_sequence_prepare', config_json=json.dumps(dict(
                    resource='state', component='data', pool='cpu', rank=None, components=[])),
                    request=request, intent_json='{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
                slots = json.loads(lease.summary_json)['assignment']['private_slots']
                rows = await call(client, 'prepare_forward', operations=[(lease, slots, 'cpu', None)],
                    host=True, request_scope=True)
                parents, parent_grants = rows[0]
                for value in parents + parent_grants:
                    if isinstance(value, BaseException):
                        raise value
                for update in (1, 2):
                    rows = await call(client, 'prepare_activation_fences',
                        operations=[(lease, slots, 'cpu', None)], parents=[parents[0].operation],
                        serving_request=serving, epoch=1, host=True)
                    children, grants = rows[0]
                    for value in children + grants:
                        if isinstance(value, BaseException):
                            raise value
                    await call(client, 'begin_serving_drain', request=serving, epoch=1, update_operation=update)
                    completion = await call(children[0], 'finish_private')
                    finishing = asyncio.create_task(call(completion, 'result', timeout=None))
                    await asyncio.sleep(.01)
                    self.assertFalse(finishing.done(), 'empty seal is not physical completion')
                    self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                    # Host grants use their real completion protocol; CUDA uses
                    # record_completion(actual_stream) at this same boundary.
                    for grant in grants:
                        await call(grant, 'close')
                    await asyncio.wait_for(finishing, 5)
                    self.assertTrue((await call(client, 'wait_serving_drained', request=serving,
                        epoch=1, update_operation=update))['drained'])
                    self.assertTrue(all(not grant.closed for grant in parent_grants))
                    await call(client, 'abort_serving_drain', request=serving, epoch=1, update_operation=update)
                for grant in parent_grants:
                    await call(grant, 'close')
                completion = await call(parents[0], 'finish_private')
                await call(completion, 'result', timeout=None)
                await call(lease, 'close')
                await call(client, 'end_request_named', name='held-writer', session='session')
                await call(client, 'end_request_named', name='held-serving', session='r1')
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_cancel_unattached_activation_child_joins_original_request(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('cancel-serving', 'r1')
            request = client.begin_request('cancel-writer', 'session')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                lease = await call(client, 'kv_sequence_prepare', config_json=json.dumps(dict(
                    resource='state', component='data', pool='cpu', rank=None, components=[])),
                    request=request, intent_json='{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
                slots = json.loads(lease.summary_json)['assignment']['private_slots']
                rows = await call(client, 'prepare_forward', operations=[(lease, slots, 'cpu', None)],
                    host=True, request_scope=True)
                parents, parent_grants = rows[0]
                rows = await call(client, 'prepare_activation_fences',
                    operations=[(lease, slots[:1], 'cpu', None)], parents=[parents[0].operation],
                    serving_request=serving, epoch=1, host=True, attach=False)
                children, grants = rows[0]
                self.assertFalse(grants)
                # No worker attached the child. Cancellation must close those
                # unclaimed original grants before waiting, not attempt a seal.
                await asyncio.wait_for(call(children[0], 'cancel_and_drain'), 5)
                for grant in parent_grants:
                    await call(grant, 'close')
                await call(parents[0], 'cancel_and_drain')
                await call(lease, 'close')
                await call(client, 'end_request_named', name='cancel-writer', session='session', cancel=True)
                self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 0)
                await call(client, 'end_request_named', name='cancel-serving', session='r1')
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_unsubmitted_borrow_requires_original_request_retirement(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('failed-prepare', 'session')
            async def call(method, **kw):
                return json.loads(await call_native(getattr(client, method + '_async'),
                                                   h.native.NativeCompletionPort, **kw))
            async def run():
                await call('register_serving', request=serving,
                           declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                await call('admit_serving_operation', request=request, operation=19,
                           serving_request=serving, epoch=1)
                await call('begin_serving_drain', request=serving, epoch=1, update_operation=1)
                # Retried exact admission remains legal; no new operation can enter.
                await call('admit_serving_operation', request=request, operation=19,
                           serving_request=serving, epoch=1)
                with self.assertRaises(h.native.NativeBusy):
                    await call('admit_serving_operation', request=request, operation=20,
                               serving_request=serving, epoch=1)
                self.assertEqual((await call('serving_status', request=serving))['active_activations'], 1)
                observer = asyncio.create_task(call('wait_serving_drained', request=serving, epoch=1, update_operation=1))
                await asyncio.sleep(.01)
                await call('abort_serving_drain', request=serving, epoch=1, update_operation=1)
                with self.assertRaises(h.native.NativeStale):
                    await asyncio.wait_for(observer, 5)
                await call('begin_serving_drain', request=serving, epoch=1, update_operation=2)
                await call('end_request_named', name='failed-prepare', session='session', cancel=True)
                self.assertTrue((await call('serving_status', request=serving))['drained'])
                await call('end_request_named', name='serving', session='revision')
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_cancelled_observer_does_not_reopen_admission(self):
        from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            async def run():
                loop = asyncio.get_running_loop()
                with completion_scope(h.native.NativeCompletionPort) as port:
                    await await_native(client.register_serving_async(loop, port, serving,
                        json.dumps(dict(revision='r1', participants=[0]))))
                    native_future = client.begin_serving_drain_async(loop, port, serving, 1, 71)
                    observer = asyncio.create_task(await_native(native_future))
                    observer.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await observer
                    for _ in range(100):
                        status = json.loads(await await_native(client.serving_status_async(loop, port, serving)))
                        if status['closing_operation'] == 71:
                            break
                        await asyncio.sleep(.001)
                    self.assertEqual(status['closing_operation'], 71)
                    self.assertFalse(status['admission_open'])
                    await await_native(client.abort_serving_drain_async(loop, port, serving, 1, 71))
                    await await_native(client.end_request_named_async('serving', loop, port, 'revision'))
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_independent_group_counts_share_one_activation_operation(self):
        def configure(config):
            config['pools'].append(dict(name='state-slots', slots=16, page_bytes=32,
                                        storage=dict(medium='host')))
            config.setdefault('pool_domains', {})['state-slots'] = 'global'
        with h.kv_fixture(configure=configure) as (client, _):
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('hybrid', 'session')
            config = dict(resource='state', component='data', pool=None, rank=None,
                independent_groups=True,
                components=[dict(component='data', pool=pool, rank=dict(rank=0, component=i))
                            for i, pool in enumerate(['cpu', 'state-slots'])],
                resource_groups=[dict(group_id='full', kind='token_pages', components=[0]),
                                 dict(group_id='linear', kind='state_slots', components=[1])])
            demands = [dict(component_index=i, intent=dict(read_page_ids=[],
                cow_source_page_id=None, private_pages=count)) for i, count in enumerate([3, 1])]
            async def run():
                async def call(method, **kw):
                    value = await call_native(getattr(client, method + '_async'), h.native.NativeCompletionPort, **kw)
                    return json.loads(value) if isinstance(value, str) else value
                await call('register_serving', request=serving,
                           declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                lease = await call('kv_serving_components_prepare', config_json=json.dumps(config),
                    request=request, intents_json=json.dumps(demands), serving_request=serving, epoch=1)
                self.assertEqual(len(json.loads(lease.local_binding_json('cpu'))['slots']), 3)
                self.assertEqual(len(json.loads(lease.local_binding_json('state-slots'))['slots']), 1)
                self.assertEqual((await call('serving_status', request=serving))['active_activations'], 1)
                await call_native(lease.close_async, h.native.NativeCompletionPort)
                self.assertTrue((await call('serving_status', request=serving))['drained'])
                await call('end_request_named', name='hybrid', session='session')
                await call('end_request_named', name='serving', session='revision')
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_participant_binding_uses_actual_worker_owner_tokens(self):
        with h.kv_fixture() as (client, config):
            serving = client.begin_request('serving', 'revision')
            worker = h.native.Client(config['socket'])
            peer = h.native.Client(config['socket'])
            async def call(method, **kw):
                return json.loads(await call_native(getattr(client, method + '_async'), h.native.NativeCompletionPort, **kw))
            async def run():
                await call('register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[3, 9])))
                workers = [dict(participant=3, owner=h.owner(worker)), dict(participant=9, owner=h.owner(peer))]
                for invalid in [workers[:1], workers + workers[:1],
                                [dict(participant=8, owner=h.owner(worker)), workers[1]]]:
                    with self.assertRaises(ValueError):
                        await call('bind_serving_participants', request=serving, workers_json=json.dumps(invalid))
                bound = await call('bind_serving_participants', request=serving, workers_json=json.dumps(workers))
                self.assertEqual(bound['workers'], workers)
                self.assertEqual((await call('bind_serving_participants', request=serving,
                    workers_json=json.dumps(workers)))['workers'], workers)
                with self.assertRaisesRegex(ValueError, 'immutable'):
                    await call('bind_serving_participants', request=serving, workers_json=json.dumps([
                        dict(participant=3, owner=h.owner(peer)), workers[1]]))
                await call('end_request_named', name='serving', session='revision')
            try:
                asyncio.run(asyncio.wait_for(run(), 15))
            finally:
                worker.close()
                peer.close()

    def test_abort_unsubmitted_is_not_a_success_receipt_and_rejects_late_submission(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('preparation', 'session')
            async def call(method, **kw):
                value = await call_native(getattr(client, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def rpc(body):
                return await call('call_json', request=json.dumps(dict(method='transfer', request=body)))
            async def run():
                await call('register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                kw = dict(request=request, operation=37, serving_request=serving, epoch=1)
                await call('admit_serving_operation', **kw)
                await call('abort_unsubmitted_serving_operation', **kw)
                self.assertTrue((await call('abort_unsubmitted_serving_operation', **kw))['aborted'])
                self.assertTrue((await call('serving_status', request=serving))['drained'])
                with self.assertRaises(h.native.NativeStale):
                    await call('admit_serving_operation', **kw)
                with self.assertRaises(h.native.NativeStale):
                    await rpc(dict(operation='submit_allocation_groups', owner=h.owner(client), request=request,
                        items=[dict(operation=37, branches=[dict(branch=0, resource='state', component='data',
                            source='cpu', target='cpu', read_page_ids=[], cow_page_ids=[], scratch_pages=1)], aligned=True)]))
                with self.assertRaises(Exception):
                    await rpc(dict(operation='retire_native_operations', owner=h.owner(client), request=request, operations=[37]))
                lease = await call('kv_serving_prepare', config_json=json.dumps(dict(resource='state', component='data',
                    pool='cpu', rank=dict(rank=0, component=0), components=[])), request=request,
                    intent_json=json.dumps(dict(read_page_ids=[],cow_source_page_id=None,private_pages=1)),
                    serving_request=serving, epoch=1)
                op = json.loads(lease.summary_json)['operation']
                with self.assertRaises(h.native.NativeBusy):
                    await call('abort_unsubmitted_serving_operation', request=request, operation=op,
                               serving_request=serving, epoch=1)
                self.assertEqual((await call('serving_status', request=serving))['active_activations'], 1)
                await call_native(lease.close_async, h.native.NativeCompletionPort)
                await call('end_request_named', name='preparation', session='session')
                await call('end_request_named', name='serving', session='revision')
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_activation_return_is_independent_of_retained_named_request(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('retained', 'session')
            config = json.dumps(dict(resource='state', component='data', pool='cpu',
                                     rank=dict(rank=0, component=0), components=[]))
            intent = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))
            async def call(method, **kw):
                value = await call_native(getattr(client, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call('register_serving', request=serving,
                           declaration_json=json.dumps(dict(revision='r1', participants=[0, 1])))
                async def prepare(epoch=1):
                    return await call('kv_serving_prepare', config_json=config, request=request,
                                      intent_json=intent, serving_request=serving, epoch=epoch)
                a, b = await prepare(), await prepare()
                status = await call('serving_status', request=serving)
                self.assertEqual(status['active_activations'], 2)
                closing = await call('begin_serving_drain', request=serving, epoch=1, update_operation=100)
                self.assertFalse(closing['admission_open'])
                drain = asyncio.create_task(call('wait_serving_drained', request=serving,
                                                epoch=1, update_operation=100))
                await asyncio.sleep(.01)
                self.assertFalse(drain.done())
                with self.assertRaises(h.native.NativeBusy):
                    await prepare()
                # A worker retains the actual grant until the private completion chain.
                slots = json.loads(a.local_binding_json('cpu'))['slots']
                producer = client.forward_producer_guard(a, slots, 'cpu')
                await call_native(producer.prepare_async, h.native.NativeCompletionPort)
                worker = client.forward_worker_guard(a.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await call_native(worker.prepare_async, h.native.NativeCompletionPort)
                self.assertEqual((await call('serving_status', request=serving))['active_activations'], 2)
                worker.record_completion(None)
                await call_native(worker.finish_private_async, h.native.NativeCompletionPort)
                await call_native(producer.close_async, h.native.NativeCompletionPort)
                await call_native(a.close_async, h.native.NativeCompletionPort)
                self.assertEqual((await call('serving_status', request=serving))['active_activations'], 1)
                await call_native(b.close_async, h.native.NativeCompletionPort)
                self.assertTrue((await call('serving_status', request=serving))['drained'])
                self.assertTrue((await asyncio.wait_for(drain, 5))['drained'])
                with self.assertRaises(h.native.NativeStale):
                    await call('abort_serving_drain', request=serving, epoch=1, update_operation=99)
                await call('abort_serving_drain', request=serving, epoch=1, update_operation=100)
                c = await prepare()
                await call_native(c.close_async, h.native.NativeCompletionPort)
                with self.assertRaises(h.native.NativeStale):
                    await prepare(epoch=2)
                with self.assertRaises(h.native.NativeStale):
                    await call('begin_serving_drain', request=serving, epoch=1, update_operation=100)
                await call('begin_serving_drain', request=serving, epoch=1, update_operation=101)
                with self.assertRaises(h.native.NativeStale):
                    await call('abort_serving_drain', request=serving, epoch=1, update_operation=100)
                await call('abort_serving_drain', request=serving, epoch=1, update_operation=101)
                for name, session in [('retained', 'session'), ('serving', 'revision')]:
                    await call('end_request_named', name=name, session=session)
            asyncio.run(asyncio.wait_for(run(), 15))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args, rest = parser.parse_known_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__, *rest])
