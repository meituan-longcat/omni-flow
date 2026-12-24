"""Split-phase KV preparation keeps its original serving allocation operation."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native


async def _select_zero(snapshot):
    return 0


class ServingKvPrefix(unittest.TestCase):
    def test_shared_sequence_protocol_passes_epoch_before_prefix_callback(self):
        from types import SimpleNamespace
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.protocol.sequence import SequenceIO, PrepareRequest
        from omni_flow.compute_flow.llm.serving import ServingBinding
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            client.begin_request('prefix', 'session')
            provider = DataFlowV2Sequence(SimpleNamespace(parameter_name=lambda name: 'resource:' + name,
                _native_client=client, resolve_request=client.resolve_request),
                dict(kv=dict(resource='state', component='data', pool='cpu',
                             rank=dict(rank=0, component=0), components=[]), kv_page_size=2))
            async def call(method, **kw):
                return json.loads(await call_native(getattr(client, method + '_async'), h.native.NativeCompletionPort, **kw))
            async def before_allocate(snapshot):
                status = await call('serving_status', request=serving)
                self.assertEqual(status['active_activations'], 1)
                await call('begin_serving_drain', request=serving, epoch=1, update_operation=1)
            async def run():
                receipt = await call('register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                binding = ServingBinding.from_receipt(receipt)
                request = binding.prepare_request(PrepareRequest(session_id='session', request_id='prefix',
                    history=False, input_ids=(11, 12), hash_ids=(11, 12), history_output_len=0,
                    select_prefix=_select_zero, before_allocate=before_allocate))
                prepared = await SequenceIO(provider).prepare_async(request)
                self.assertEqual(len(prepared.assignment.private_slots), 1)
                await call_native(prepared.lease.close_async, h.native.NativeCompletionPort)
                self.assertTrue((await call('wait_serving_drained', request=serving, epoch=1, update_operation=1))['drained'])
                await call('end_request_named', name='prefix', session='session')
                await call('end_request_named', name='serving', session='revision')
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_static_and_input_match_are_admitted_before_finishing_allocation(self):
        for kind in ('static', 'input'):
            with self.subTest(kind=kind), h.kv_fixture() as (client, _):
                serving = client.begin_request('serving', 'revision')
                request = client.begin_request('prefix', 'session')
                async def call(obj, method, **kw):
                    result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                    return json.loads(result) if isinstance(result, str) else result
                async def run():
                    await call(client, 'register_serving', request=serving,
                        declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                    options = dict(config_json=json.dumps(dict(resource='state', component='data', pool='cpu', rank=None, components=[])),
                        request=request, page_size=2, serving_request=serving, serving_epoch=1)
                    if kind == 'static':
                        options['intent_json'] = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))
                    else:
                        options.update(input_ids=[1, 2], hash_ids=[], budget=2)
                    prepared = await call(client, f'kv_{kind}_prepare', **options)
                    self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                    await call(client, 'begin_serving_drain', request=serving, epoch=1, update_operation=1)
                    with self.assertRaises(h.native.NativeBusy):
                        await call(client, f'kv_{kind}_prepare', **options)
                    lease = await call(prepared, 'finish_alloc', prefix_len=0,
                                       **({'total_len': 4} if kind == 'input' else {}))
                    self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                    await call(lease, 'close')
                    self.assertTrue((await call(client, 'wait_serving_drained', request=serving,
                                               epoch=1, update_operation=1))['drained'])
                    await call(client, 'end_request_named', name='prefix', session='session')
                    await call(client, 'end_request_named', name='serving', session='revision')
                asyncio.run(asyncio.wait_for(run(), 15))

    def test_required_missing_prefix_aborts_only_reserved_allocation(self):
        with h.kv_fixture() as (client, _):
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('prefix', 'session')
            async def call(obj, method, **kw):
                result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(result) if isinstance(result, str) else result
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                config = json.dumps(dict(resource='state', component='data', pool='cpu', rank=None, components=[]))
                with self.assertRaises(h.native.NativeStale):
                    await call(client, 'kv_static_prepare', config_json=config, request=request, page_size=2,
                        intent_json=json.dumps(dict(read_page_ids=[1234567], cow_source_page_id=None, private_pages=1)),
                        serving_request=serving, serving_epoch=1)
                self.assertTrue((await call(client, 'serving_status', request=serving))['drained'])
                prepared = await call(client, 'kv_input_prepare', config_json=config, request=request, page_size=2,
                    input_ids=[1, 2], hash_ids=[], budget=1, serving_request=serving, serving_epoch=1)
                lease = await call(prepared, 'finish_alloc', prefix_len=0, total_len=3)
                await call(lease, 'close')
                self.assertTrue((await call(client, 'serving_status', request=serving))['drained'])
                await call(client, 'end_request_named', name='prefix', session='session')
                await call(client, 'end_request_named', name='serving', session='revision')
            asyncio.run(asyncio.wait_for(run(), 15))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
