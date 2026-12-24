"""Request retention and independent publication fences through real MM IPC."""
import argparse
import gc
import json
from pathlib import Path
import unittest

import test_native_client as base


class RequestWriterTest(unittest.TestCase):
    def exercise(self, device=False, pages=4, cancel=False):
        import torch
        pool = 'gpu' if device else 'cpu'
        def configure(config):
            for row in config['pools']:
                if row['name'] == pool:
                    row['slots'] = max(16, pages)
        with base.kv_fixture(device=device, configure=configure) as (client, _):
            request = client.begin_request('writer', 'session')
            config = json.dumps(dict(resource='state', component='data', pool=pool,
                rank=dict(rank=0, component=0), components=[]))
            lease = client.kv_sequence_prepare(config, request, json.dumps(dict(
                read_page_ids=[], cow_source_page_id=None, private_pages=pages)))
            slots = json.loads(lease.summary_json)['assignment']['private_slots']
            mapping = client.map_pool(request, client.next_id(), pool)
            tensor = torch.utils.dlpack.from_dlpack(mapping.dlpack(json.dumps(dict(
                dtype='u8', shape=[max(16, pages), 32]))))
            accesses = []
            def prepare(selected, **kwargs):
                rows = client.prepare_forward([(lease, selected, pool, 0)],
                    host=not device, ordinal=0, **kwargs)
                producers, grants = rows[0]
                for item in producers + grants:
                    if isinstance(item, BaseException):
                        raise item
                for grant in grants:
                    grant.authorize_pool_access()
                    accesses.append(grant)
                    # Event-only grants never expose an unprotected page view.
                    with self.assertRaises(ValueError):
                        grant.dlpack(0, '{"dtype":"u8","shape":[32]}')
                self.assertEqual(len(producers), 1)
                return producers[0], grants
            def complete(grants):
                for grant in grants:
                    if not grant.closed:
                        if device:
                            grant.record_completion_async(torch.cuda.current_stream().cuda_stream)
                            grant.wait_completion(5)
                        else:
                            grant.close()
            parent = None
            try:
                parent, parent_grants = prepare(slots, request_scope=True)
                parent_id = json.loads(parent.ticket_json)['operation']
                for index in range(min(2, pages)):
                    tensor[slots[index]].fill_(37 + index)
                    child, child_grants = prepare([slots[index]], parents=[parent_id])
                    future = lease.publish_many([child], [slots[index]], [700 + index])
                    self.assertFalse(future.done(), 'descriptor receipt is not completion')
                    self.assertTrue(all(not grant.closed for grant in parent_grants))
                    complete(child_grants)
                    future.result(5)
                    # Published data can be read while the request retains the rest.
                    self.assertEqual(base.call(client, 'read', resource='state',
                        component='data', page_id=700 + index, pool=pool)['bytes'], [37 + index] * 32)
                if cancel and device:
                    torch.cuda._sleep(50_000_000)
                    tensor[slots[-1]].fill_(99)
                    done = torch.cuda.Event()
                    done.record()
                if cancel:
                    client.cancel_named_request('writer', 'session')
                    self.assertTrue(all(not grant.closed for grant in parent_grants))
                complete(parent_grants)
                if cancel and device:
                    self.assertTrue(done.query(), "request retired before terminal CUDA completion")
                if not cancel:
                    parent.finish_private().result(5)
            finally:
                complete(accesses)
                del tensor
                gc.collect()
                mapping.close()
                lease.close()
                receipt = json.loads(client.end_request_named('writer', 'session'))
                self.assertTrue(receipt['released'])

    def retained_remote(self, device=False, cancel=False, partial=False):
        import torch
        pool = 'gpu' if device else 'cpu'
        with base.kv_fixture(device=device) as (client, _):
            request = client.begin_request('remote-writer', 'session')
            config = json.dumps(dict(resource='state', component='data', pool=pool,
                rank=dict(rank=0, component=0), components=[]))
            lease = client.kv_sequence_prepare(config, request, json.dumps(dict(
                read_page_ids=[], cow_source_page_id=None, private_pages=2)))
            slots = json.loads(lease.summary_json)['assignment']['private_slots']
            producers, grants = client.prepare_forward([(lease, slots, pool, 0)],
                host=not device, ordinal=0, attach=False, request_scope=True)[0]
            self.assertFalse(grants)
            parent, = producers
            if isinstance(parent, BaseException):
                raise parent
            capabilities = parent.capabilities_json
            stream = torch.cuda.current_stream().cuda_stream if device else 0
            args = (0, 0, not device, stream)
            try:
                if partial:
                    values = json.loads(capabilities)
                    values.append(dict(values[0], operation=999999999))
                    capabilities = json.dumps(values)
                    with self.assertRaises(Exception):
                        client.begin_retained_forward(capabilities, *args)
                else:
                    for _ in range(20):
                        step = client.begin_retained_forward(capabilities, *args)
                        with self.assertRaises(base.native.NativeBusy):
                            client.begin_retained_forward(capabilities, *args)
                        with self.assertRaises(base.native.NativeBusy):
                            client.finish_retained_forward(capabilities, 0)
                        step.finish()
                    if device:
                        other = torch.cuda.Stream()
                        with self.assertRaises(ValueError):
                            client.begin_retained_forward(capabilities, 0, 0, False, other.cuda_stream)
                        torch.cuda._sleep(50_000_000)
                        done = torch.cuda.Event()
                        done.record()
                if cancel:
                    client.cancel_named_request('remote-writer', 'session')
                client.finish_retained_forward(capabilities, 0)
                if device and not partial:
                    self.assertTrue(done.query(), 'terminal release preceded physical IO')
                # Cleanup retries are safe, but no live step can reacquire a
                # completed producer capability from the removed registry row.
                client.finish_retained_forward(capabilities, 0)
                if not cancel:
                    parent.finish_private().result(5)
            finally:
                client.finish_retained_forward(capabilities, 0)
                lease.close()
                receipt = json.loads(client.end_request_named('remote-writer', 'session'))
                self.assertTrue(receipt['released'])

    def prepared_workspace_forward(self, device=False, cancel=False, asynchronous=False):
        import asyncio
        import torch
        from omni_flow.data_flow.client.resources import DataFlowV2Resources
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        pool='gpu' if device else 'cpu'
        name='cuda:0' if device else 'cpu'
        def configure(config):
            storage=dict(medium='device',ordinal=0) if device else dict(medium='host')
            config['pools'].append(dict(name='workspace',slots=32,page_bytes=32,storage=storage))
            config.setdefault('pool_domains',{})['workspace']='tmp'
        with base.kv_fixture(device=device,configure=configure) as (client,_):
            request=client.begin_request('prepared-writer','session')
            lease=client.kv_sequence_prepare(json.dumps(dict(resource='state',component='data',pool=pool,
                rank=dict(rank=0,component=0),components=[])),request,json.dumps(dict(
                read_page_ids=[],cow_source_page_id=None,private_pages=2)))
            slots=json.loads(lease.summary_json)['assignment']['private_slots']
            producers,grants=client.prepare_forward([(lease,slots,pool,0)],host=not device,
                ordinal=0,attach=False,request_scope=True)[0]
            parent,=producers
            if isinstance(parent,BaseException):raise parent
            capabilities=parent.capabilities_json
            resources=DataFlowV2Resources(client,{name:dict(weight=pool,tmp='workspace')},model='test',revision='r1')
            async def scenario():
                async def io(name, *args):
                    if not asynchronous:
                        return getattr(client, name)(*args)
                    from omni_flow.utils.native_runtime.asyncio import call_native
                    names = {
                        'prepare_workspace_grants': ('capabilities', 'ordinal', 'host', 'stream'),
                        'prepare_retained_forward': ('capabilities', 'rank', 'ordinal', 'host', 'stream'),
                        'finish_workspace_grants': ('capabilities',),
                        'finish_retained_forward': ('capabilities', 'rank'),
                    }
                    return await call_native(getattr(client, name + '_async'),
                        base.native.NativeCompletionPort, **dict(zip(names[name], args, strict=True)))
                executor=base.native.NativeBusinessSession().export_native_executor()
                workspace=await PreparedForwardWorkspace.create_async((resources,request),(name,),256,128,0,executor=executor)
                caps=json.dumps(workspace.peer_caps[0]);anchor=json.dumps(workspace.input_caps[0])
                stream=torch.cuda.current_stream().cuda_stream if device else 0
                args=(0,not device,stream)
                try:
                    await io('prepare_workspace_grants',caps,*args)
                    with self.assertRaisesRegex(ValueError,'bound before compute'):
                        client.claim_workspace_forward(anchor,*args)
                    if asynchronous:
                        with self.assertRaisesRegex(ValueError, 'prepared before compute'):
                            client.claim_retained_forward(capabilities, 0, *args)
                        await io('prepare_retained_forward', capabilities, 0, *args)
                        prepared = client.claim_retained_forward(capabilities, 0, *args)
                        with self.assertRaises(base.native.NativeBusy):
                            client.claim_retained_forward(capabilities, 0, *args)
                        prepared.finish()
                    else:
                        prepared=await io('begin_retained_forward',capabilities,0,*args);prepared.finish()
                    client.bind_workspace_forward(anchor,capabilities,0)
                    client.bind_workspace_forward(anchor,capabilities,0)
                    # Computation-only payload lifetime follows the original
                    # workspace registry, and cannot be rebound or used after
                    # its step claim finishes. It contains no DLPack views.
                    import weakref
                    payload_tensor = torch.arange(3)
                    payload_ref = weakref.ref(payload_tensor)
                    client.bind_workspace_compute(anchor, (payload_tensor,))
                    with self.assertRaisesRegex(ValueError, 'unique'):
                        client.bind_workspace_compute(anchor, (payload_tensor,))
                    claim = client.claim_workspace_grant(anchor, *args)
                    self.assertIs(claim.compute_payload[0], payload_tensor)
                    with self.assertRaises(base.native.NativeBusy):
                        await io('finish_workspace_grants',caps)
                    claim.finish()
                    with self.assertRaisesRegex(ValueError, 'finished'):
                        _ = claim.compute_payload
                    del payload_tensor
                    self.assertIsNotNone(payload_ref())
                    # Empty external KV is valid for engine-owned KV, but an
                    # already-bound workspace cannot change to that contract.
                    with self.assertRaisesRegex(ValueError,'binding is immutable'):
                        client.bind_workspace_forward(anchor,'[]',0)
                    with self.assertRaisesRegex(ValueError,'no capability'):
                        client.bind_workspace_forward(anchor,capabilities,999)
                    with self.assertRaisesRegex(ValueError,'binding changed'):
                        client.claim_workspace_forward(anchor,1,not device,stream)
                    for _ in range(20):
                        step=client.claim_workspace_forward(anchor,*args)
                        with self.assertRaises(base.native.NativeBusy):
                            client.claim_workspace_forward(anchor,*args)
                        with self.assertRaises(base.native.NativeBusy):
                            await io('finish_workspace_grants',caps)
                        with self.assertRaises(base.native.NativeBusy):
                            await io('finish_retained_forward',capabilities,0)
                        step.finish()
                    if device:
                        other=torch.cuda.Stream()
                        with self.assertRaises(ValueError):
                            client.claim_workspace_forward(anchor,0,False,other.cuda_stream)
                        torch.cuda._sleep(50_000_000)
                        done=torch.cuda.Event();done.record()
                    if cancel:client.cancel_named_request('prepared-writer','session')
                    await io('finish_retained_forward',capabilities,0)
                    if device:self.assertTrue(done.query(),'KV release preceded physical completion')
                    with self.assertRaisesRegex(ValueError,'grant was retired'):
                        client.claim_workspace_forward(anchor,*args)
                finally:
                    await io('finish_workspace_grants',caps)
                    if 'payload_ref' in locals():
                        gc.collect()
                        self.assertIsNone(payload_ref())
                    await workspace.close_async()
                    await io('finish_retained_forward',capabilities,0)
                with self.assertRaisesRegex(ValueError,'retired'):
                    client.claim_workspace_forward(anchor,*args)
            try:
                asyncio.run(scenario())
                if not cancel:parent.finish_private().result(5)
            finally:
                client.finish_retained_forward(capabilities,0)
                lease.close();resources.close_resources()
                self.assertTrue(json.loads(client.end_request_named('prepared-writer','session'))['released'])

    def test_async_prepared_workspace_forward_host(self):
        self.prepared_workspace_forward(asynchronous=True)

    def test_async_prepared_workspace_forward_host_cancel(self):
        self.prepared_workspace_forward(asynchronous=True, cancel=True)

    def test_async_prepared_workspace_forward_cuda(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        self.prepared_workspace_forward(asynchronous=True, device=True)

    def test_async_prepared_workspace_forward_cuda_cancel(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        self.prepared_workspace_forward(asynchronous=True, device=True, cancel=True)

    def test_prepared_workspace_forward_host(self):
        self.prepared_workspace_forward()

    def test_prepared_workspace_forward_host_cancel(self):
        self.prepared_workspace_forward(cancel=True)

    def test_prepared_workspace_forward_cuda(self):
        if not base.cuda:self.skipTest('requires --cuda')
        self.prepared_workspace_forward(device=True)

    def test_prepared_workspace_forward_cuda_cancel(self):
        if not base.cuda:self.skipTest('requires --cuda')
        self.prepared_workspace_forward(device=True,cancel=True)

    def test_host_remote_writer_reused_and_terminally_drained(self):
        self.retained_remote()

    def test_host_remote_partial_attachment_preserves_cleanup(self):
        self.retained_remote(partial=True)

    def test_host_remote_cancel_drains_original_grants(self):
        self.retained_remote(cancel=True)

    def test_cuda_remote_cancel_waits_for_terminal_stream(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        self.retained_remote(device=True, cancel=True)

    def test_host_request_crosses_publication_boundaries(self):
        self.exercise()

    def test_host_request_exceeds_tensor_descriptor_limit(self):
        self.exercise(pages=600)

    def test_host_cancellation_drains_original_request(self):
        self.exercise(cancel=True)

    def test_cuda_request_crosses_publication_boundaries(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        self.exercise(device=True)

    def test_cuda_cancellation_drains_original_request(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        self.exercise(device=True, cancel=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    base.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
