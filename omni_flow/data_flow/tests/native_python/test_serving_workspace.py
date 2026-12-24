"""No-KV serving drain follows actual workspace producer completion."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest

import test_native_client as h
from test_native_resources import adapter, configure
from omni_flow.utils.native_runtime.asyncio import call_native


class ServingWorkspace(unittest.TestCase):
    def test_external_release_joins_worker_reply_and_parent_even_after_cancellation(self):
        import threading
        import msgpack
        import zmq
        from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket

        for outcome in ('success', 'cancel', 'failed', 'malformed'):
            with self.subTest(outcome=outcome), h.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                request = client.begin_request('release-workspace', 'session')
                context = zmq.Context()
                socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
                server.setsockopt(zmq.RCVTIMEO, 10000)
                server.bind('inproc://workspace-release')
                socket.connect('inproc://workspace-release')
                transport = NativeRpcSocket(h.native, socket)
                received, reply_ready = threading.Event(), threading.Event()
                seen, errors = [], []

                def respond():
                    try:
                        correlation, payload = server.recv_multipart()
                        seen.append(msgpack.unpackb(payload, raw=False))
                        received.set()
                        if not reply_ready.wait(10):
                            raise TimeoutError('worker completion was not released')
                        reply = (b'malformed' if outcome == 'malformed' else msgpack.packb(
                            ['RpcReqOutput', None, None, outcome != 'failed', 'worker failure'],
                            use_bin_type=True))
                        server.send_multipart([correlation, reply])
                    except BaseException as error:
                        errors.append(error)

                thread = threading.Thread(target=respond)
                thread.start()

                async def run():
                    owners = await call_native(resources._resources.prepare_external_workspaces_async,
                        h.native.NativeCompletionPort, request=request, layouts_json=json.dumps([
                            dict(device='cpu', names=['input'], specs=[dict(dtype='i64', shape=[8])],
                                 participants=2)]))
                    owner = owners[0]
                    capability = json.loads(owner.peer_capabilities)[0]
                    peer = await call_native(client.attach_owned_grant_async,
                        h.native.NativeCompletionPort, capability_json=json.dumps(capability),
                        ordinal=0, host=True, read_only=False)
                    async def release(capabilities, bindings):
                        await transport._request_async(h.native.release_llm_workspace_async,
                            rpc=transport._actor, capabilities=capabilities,
                            workspaces=bindings)
                    # Invalid rosters must not dispatch RPC or retire any owner.
                    for capabilities, bindings in (([[dict(capability, operation=0)]], [(owner, None)]),
                                                    ([[capability]], [(owner, None), (owner, None)])):
                        with self.assertRaises(ValueError):
                            await release(capabilities, bindings)
                    task = asyncio.create_task(release([[capability]], [(owner, None)]))
                    while not received.is_set():
                        await asyncio.sleep(.001)
                    self.assertFalse(owner.grant.closed)
                    if outcome == 'cancel':
                        task.cancel()
                        await asyncio.sleep(.01)
                        self.assertFalse(task.done())
                        self.assertFalse(owner.grant.closed)
                    await call_native(peer.close_async, h.native.NativeCompletionPort)
                    reply_ready.set()
                    expected = {'cancel': asyncio.CancelledError,
                                'failed': h.native.NativeOperationFailed,
                                'malformed': h.native.NativeRpcUnconfirmed}.get(outcome)
                    if expected:
                        with self.assertRaises(expected):
                            await task
                    else:
                        await task
                    self.assertEqual(owner.grant.closed, outcome in ('success', 'cancel'))
                    if outcome in ('failed', 'malformed'):
                        # Test harness joined the peer above; a failed remote
                        # acknowledgement alone must never close the parent.
                        await call_native(owner.close_async, h.native.NativeCompletionPort)
                    await call_native(client.end_request_named_async, h.native.NativeCompletionPort,
                                      name='release-workspace', session='session')
                    await resources.close_resources_async()

                async def scenario():
                    try:
                        await run()
                    finally:
                        reply_ready.set()
                        await transport.close_async()

                try:
                    asyncio.run(asyncio.wait_for(scenario(), 15))
                    thread.join(10)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(errors, [])
                    self.assertEqual(len(seen), 1)
                    self.assertEqual(seen[0][3], 'external_workspace_release')
                finally:
                    reply_ready.set()
                    thread.join(10)
                    server.close(linger=0)
                    context.term()

    def test_shared_startup_uses_actual_worker_owners_and_resource_scope(self):
        from omni_flow.compute_flow.llm.serving import initialize_serving_binding, observe_serving_binding
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with h.fixture(configure=configure) as (_, service):
            manager = NativeDataFlowManager(config=dict(socket=service['socket'], model='serving-startup',
                revision='r1', devices={'cpu': {'weight': 'weights', 'tmp': 'cpu'}}))
            workers = [h.native.Client(service['socket']) for _ in range(2)]
            rows = [dict(participant=rank, owner=h.owner(client)) for rank, client in enumerate(workers)]
            class Engine:
                def serving_participants(self):
                    return rows
                def serving_bundle_keys(self):
                    return ['engine']
            try:
                binding = initialize_serving_binding(manager, Engine())
                self.assertEqual(binding.participants, (0, 1))
                self.assertEqual(binding.bundle, ('engine',))
                self.assertEqual(binding.revision, 'r1')
                async def run():
                    self.assertEqual(await observe_serving_binding(manager, binding.request), binding)
                    await manager.close_resources_async()
                    with self.assertRaises(h.native.NativeStale):
                        await observe_serving_binding(manager, binding.request)
                    await manager.stop_async()
                asyncio.run(run())
            finally:
                for client in workers:
                    client.close()

    def test_workspace_batch_rolls_back_earlier_allocations_on_later_rejection(self):
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request('workspace-batch', 'session')
            async def run():
                layout = dict(device='cpu', names=['input'],
                              specs=[dict(dtype='i64', shape=[8])], participants=2)
                # The first workspace is imported by the parent. Its declared
                # peer has not imported, and must be cancelled during rollback.
                invalid = dict(layout, names=['duplicate', 'duplicate'],
                               specs=layout['specs'] * 2)
                with self.assertRaises(ValueError):
                    await call_native(resources._resources.prepare_external_workspaces_async,
                        h.native.NativeCompletionPort, request=request,
                        layouts_json=json.dumps([layout, invalid]))
                owners = await call_native(resources._resources.prepare_external_workspaces_async,
                    h.native.NativeCompletionPort, request=request,
                    layouts_json=json.dumps([layout, layout]))
                self.assertEqual(len(owners), 2)
                caps = [json.loads(owner.peer_capabilities)[0] for owner in owners]
                self.assertNotEqual(caps[0]['operation'], caps[1]['operation'])
                for owner in owners:
                    await call_native(owner.close_async, h.native.NativeCompletionPort)
                # Original request drain must observe real producer completion,
                # including the unexposed first workspace from the failed batch.
                await call_native(client.end_request_named_async, h.native.NativeCompletionPort,
                                  name='workspace-batch', session='session')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_resource_owner_closes_admission_but_allows_physical_workspace_return(self):
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request('owned-forward', 'session')
            async def call(obj, method, **kw):
                result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(result) if isinstance(result, str) else result
            async def run():
                serving = await call(resources._resources, 'create_serving_request',
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                workspace = await call(resources._resources, 'prepare_external_workspace', request=request,
                    names=['forward'], specs_json=json.dumps([dict(dtype='i64', shape=[8])]),
                    device_name='cpu', participants=1, serving_request=serving, serving_epoch=1)
                with self.assertRaises(h.native.NativeBusy):
                    await resources.close_resources_async()
                status = await call(client, 'serving_status', request=serving)
                self.assertFalse(status['admission_open'])
                self.assertFalse(status['drained'])
                await call(workspace, 'close')
                await resources.close_resources_async()
                await resources.close_resources_async()
                with self.assertRaises(h.native.NativeStale):
                    await call(client, 'serving_status', request=serving)
                await call(client, 'end_request_named', name='owned-forward', session='session')
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_input_readers_gate_compute_independently_of_source_storage(self):
        import torch
        from omni_flow.data_flow.client.forward.external import NativeForwardPacket, grant_tensor
        for prepared in (False, True):
            with self.subTest(prepared=prepared), h.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                resources._native_client = client
                serving = client.begin_request('serving', 'revision')
                request = client.begin_request('read-forward', 'session')
                async def call(obj, method, **kw):
                    result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                    return json.loads(result) if isinstance(result, str) else result
                async def run():
                    await call(client, 'register_serving', request=serving,
                        declaration_json=json.dumps(dict(revision='r1', participants=[0, 1])))
                    if prepared:
                        source = (await resources.create_outputs_async([dict(param_name='source', req_id=request,
                            shape=(8,), dtype=torch.int32, device='cpu')]))[0]
                        source.fill_(9)
                    else:
                        source = torch.full((8,), 9, dtype=torch.int32)
                    packet = await NativeForwardPacket.create_async((resources, request), {'input': source},
                        ['cpu', 'cpu'], serving_request=serving, serving_epoch=1)
                    if prepared:
                        self.assertEqual(packet.bundles, [])
                    grants = []
                    for reader in packet.readers:
                        grant = await call(client, 'attach_owned_grant',
                            capability_json=json.dumps(reader['capability']), ordinal=0, host=True, read_only=True)
                        tensor = grant_tensor(grant, 0, reader['specs'][0])
                        self.assertEqual(tensor.tolist(), [9] * 8)
                        del tensor
                        grants.append(grant)
                    await call(client, 'begin_serving_drain', request=serving, epoch=1, update_operation=1)
                    waiting = asyncio.create_task(call(client, 'wait_serving_drained', request=serving,
                                                       epoch=1, update_operation=1))
                    closing = asyncio.create_task(packet.close_async())
                    await call(grants[0], 'close')
                    await asyncio.sleep(.01)
                    self.assertFalse(waiting.done())
                    await call(grants[1], 'close')
                    await asyncio.wait_for(closing, 5)
                    self.assertTrue((await asyncio.wait_for(waiting, 5))['drained'])
                    self.assertEqual(source.tolist(), [9] * 8)
                    del source
                    if prepared:
                        await resources.release_tmp_cache_async(request)
                    await call(client, 'end_request_named', name='read-forward', session='session')
                    await call(client, 'end_request_named', name='serving', session='revision')
                    await resources.close_resources_async()
                asyncio.run(asyncio.wait_for(run(), 15))

    def test_drain_waits_for_worker_but_not_copied_output_tensor(self):
        from omni_flow.data_flow.client.forward.external import grant_tensor
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('forward', 'session')
            async def call(obj, method, **kw):
                result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(result) if isinstance(result, str) else result
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                spec = dict(dtype='i64', shape=[8])
                workspace = await call(resources._resources, 'prepare_external_workspace', request=request,
                    names=['forward'], specs_json=json.dumps([spec]), device_name='cpu', participants=2,
                    serving_request=serving, serving_epoch=1)
                peer = await call(client, 'attach_owned_grant',
                    capability_json=json.dumps(json.loads(workspace.peer_capabilities)[0]),
                    ordinal=0, host=True, read_only=False)
                tensor = grant_tensor(peer, 0, spec)
                tensor.fill_(7)
                output = tensor.clone()
                del tensor
                await call(client, 'begin_serving_drain', request=serving, epoch=1, update_operation=1)
                waiting = asyncio.create_task(call(client, 'wait_serving_drained', request=serving,
                                                   epoch=1, update_operation=1))
                with self.assertRaises(h.native.NativeBusy):
                    await call(resources._resources, 'prepare_external_workspace', request=request,
                        names=['rejected'], specs_json=json.dumps([spec]), device_name='cpu', participants=1,
                        serving_request=serving, serving_epoch=1)
                closing = asyncio.create_task(call(workspace, 'close'))
                await asyncio.sleep(.02)
                self.assertFalse(waiting.done())
                self.assertFalse(closing.done())
                await call(peer, 'close')
                await asyncio.wait_for(closing, 5)
                self.assertTrue((await asyncio.wait_for(waiting, 5))['drained'])
                self.assertEqual(output.tolist(), [7] * 8)
                await call(client, 'end_request_named', name='forward', session='session')
                await call(client, 'end_request_named', name='serving', session='revision')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 15))

    def test_rejected_submission_retires_only_unsubmitted_borrow(self):
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            serving = client.begin_request('serving', 'revision')
            request = client.begin_request('invalid-forward', 'session')
            async def call(obj, method, **kw):
                result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(result) if isinstance(result, str) else result
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                with self.assertRaises(Exception):
                    await call(resources._resources, 'prepare_external_workspace', request=request,
                        names=['duplicate', 'duplicate'], specs_json=json.dumps([dict(dtype='i64', shape=[8])] * 2),
                        device_name='cpu', participants=1, serving_request=serving, serving_epoch=1)
                self.assertTrue((await call(client, 'serving_status', request=serving))['drained'])
                await call(client, 'end_request_named', name='invalid-forward', session='session')
                await call(client, 'end_request_named', name='serving', session='revision')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 15))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
