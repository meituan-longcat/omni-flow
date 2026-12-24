"""Shared output mappings retain the original request ledger through streaming."""
import argparse
import asyncio
import json
from pathlib import Path
import select
import unittest

import test_native_client as base
from test_native_forward_handoff import native_call


def configure(config):
    config['pools'].append(dict(name='prepared_outputs', slots=64, page_bytes=64,
                                storage=dict(medium='host')))
    config.setdefault('pool_domains', {})['prepared_outputs'] = 'tmp'


def resources(client):
    return client.resources(json.dumps(dict(model='shared-output', revision='v1',
        devices={'cpu': dict(weight='cpu', tmp='prepared_outputs')})))


class PreparedOutputTest(unittest.TestCase):
    def test_shared_rows_use_original_output_and_survive_worker_drain(self):
        import torch
        with base.kv_fixture(configure=configure) as (client, config):
            native_resources = resources(client)
            worker = base.native.Client(config['socket'])
            request = client.begin_request('shared-output', 'session')
            async def scenario():
                handles = await native_call(native_resources, 'create_outputs', request=request,
                    names=['ids', 'features'], specs_json=json.dumps([
                        dict(shape=[8, 1], dtype='i64'), dict(shape=[8, 2], dtype='f32')]),
                    device_name='cpu', participants=2)
                self.assertEqual([h.allocation_index for h in handles], [0, 1])
                capabilities = handles[0].peer_capabilities
                await native_call(worker, 'prepare_workspace_grants', capabilities=capabilities,
                                  ordinal=0, host=True, stream=0)
                cap, = json.loads(capabilities)
                claim = worker.claim_workspace_grant(json.dumps(cap), 0, True, 0)
                backend_views = [torch.utils.dlpack.from_dlpack(h.dlpack()) for h in handles]
                worker_views = [torch.utils.dlpack.from_dlpack(claim.grant.dlpack(
                    h.allocation_index, h.spec_json)) for h in handles]
                # All iterations use retained tensors. No MM method is called.
                for row in range(8):
                    worker_views[0][row].fill_(row + 17)
                    worker_views[1][row].fill_(row + 0.5)
                    self.assertEqual(backend_views[0][row].item(), row + 17)
                    self.assertEqual(backend_views[1][row].tolist(), [row + 0.5] * 2)
                worker_views.clear()
                claim.finish()
                await native_call(worker, 'finish_workspace_grants', capabilities=capabilities)
                await native_call(worker, 'finish_workspace_grants', capabilities=capabilities)
                # Worker drain must not invalidate slices still owned downstream.
                self.assertEqual(backend_views[0].flatten().tolist(), list(range(17, 25)))
                with self.assertRaises(base.native.NativeBusy):
                    await native_call(native_resources, 'release_tmp', request=request, streams_json='{}')
                backend_views.clear()
                await native_call(native_resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('shared-output', 'session')
            worker.close()

    def test_shared_tensor_across_processes(self):
        import subprocess
        import sys
        import torch
        with base.kv_fixture(configure=configure) as (client, config):
            native_resources = resources(client)
            request = client.begin_request('process-output', 'session')
            handles = asyncio.run(native_call(native_resources, 'create_outputs', request=request,
                names=['ids'], specs_json=json.dumps([dict(shape=[8, 1], dtype='i64')]),
                device_name='cpu', participants=2))
            parent = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
            script = """
import asyncio, json, sys, torch
from pathlib import Path
import test_native_client as base
from test_native_forward_handoff import native_call
packet=json.loads(sys.stdin.readline())
base.native=base.load_extension(Path(packet['library']))
client=base.native.Client(packet['socket'])
async def scenario():
    await native_call(client,'prepare_workspace_grants',capabilities=packet['caps'],ordinal=0,host=True,stream=0)
    cap,=json.loads(packet['caps'])
    claim=client.claim_workspace_grant(json.dumps(cap),0,True,0)
    view=torch.utils.dlpack.from_dlpack(claim.grant.dlpack(0,packet['spec']))
    for row in range(8):
        view[row].fill_(row+91)
        print(row,flush=True)
        assert sys.stdin.readline().strip()=='ack'
    del view
    claim.finish()
    await native_call(client,'finish_workspace_grants',capabilities=packet['caps'])
asyncio.run(scenario())
client.close()
"""
            child = subprocess.Popen([sys.executable, '-c', script], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                cwd=str(Path(__file__).parent))
            try:
                child.stdin.write(json.dumps(dict(library=base.native.__file__, socket=config['socket'],
                    caps=handles[0].peer_capabilities, spec=handles[0].spec_json)) + '\n')
                child.stdin.flush()
                for row in range(8):
                    self.assertTrue(select.select([child.stdout], [], [], 10)[0], 'child output timeout')
                    self.assertEqual(child.stdout.readline().strip(), str(row))
                    self.assertEqual(parent[row].item(), row + 91)
                    child.stdin.write('ack\n'); child.stdin.flush()
                self.assertEqual(child.wait(timeout=10), 0, child.stderr.read())
            finally:
                if child.poll() is None:
                    child.kill(); child.wait()
                child.stdin.close(); child.stdout.close(); child.stderr.close()
            del parent
            asyncio.run(native_call(native_resources, 'release_tmp', request=request, streams_json='{}'))
            client.end_request_named('process-output', 'session')

    def test_prepared_input_reader_retains_view_without_cloning(self):
        import torch
        with base.kv_fixture(configure=configure) as (client, config):
            native_resources = resources(client)
            worker = base.native.Client(config['socket'])
            request = client.begin_request('prepared-input', 'session')
            async def scenario():
                bundle_json = await native_call(native_resources, 'prepare_external_outputs',
                    request=request, names=['input'], specs_json=json.dumps([
                        dict(shape=[8, 1], dtype='i64')]), device_name='cpu')
                bundle = json.loads(bundle_json)
                producer = await native_call(client, 'attach_owned_grant',
                    capability_json=json.dumps(bundle['capability']), host=True, read_only=False)
                view = torch.utils.dlpack.from_dlpack(producer.dlpack(0, json.dumps(bundle['specs'][0])))
                view.fill_(43)
                del view
                await native_call(producer, 'close')
                reader_json = await native_call(native_resources, 'prepare_external_readers', bundle_json=bundle_json)
                reader = json.loads(reader_json)
                caps = json.dumps([reader['capability']])
                await native_call(worker, 'prepare_workspace_grants', capabilities=caps,
                    ordinal=0, host=True, stream=0, read_only=True)
                with self.assertRaises(ValueError):
                    worker.claim_workspace_grant(json.dumps(reader['capability']), 0, True, 0)
                claim = worker.claim_workspace_grant(json.dumps(reader['capability']), 0, True, 0, read_only=True)
                cached = torch.utils.dlpack.from_dlpack(claim.grant.dlpack(0, json.dumps(reader['specs'][0])))
                self.assertEqual(cached.flatten().tolist(), [43] * 8)
                with self.assertRaises(base.native.NativeBusy):
                    await native_call(worker, 'finish_workspace_grants', capabilities=caps)
                del cached
                claim.finish()
                await native_call(worker, 'finish_workspace_grants', capabilities=caps)
                await native_call(native_resources, 'release_external_outputs', bundle_json=reader_json)
                await native_call(native_resources, 'release_external_outputs', bundle_json=bundle_json)
            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('prepared-input', 'session')
            worker.close()

    def test_immediate_cancel_waits_for_native_prepare_before_retirement(self):
        with base.kv_fixture(configure=configure) as (client, config):
            native_resources = resources(client)
            worker = base.native.Client(config['socket'])
            for attempt in range(4):
                name = f'cancel-immediate-{attempt}'
                request = client.begin_request(name, 'session')
                handles = asyncio.run(native_call(native_resources, 'create_outputs', request=request,
                    names=['ids'], specs_json=json.dumps([dict(shape=[8, 1], dtype='i64')]),
                    device_name='cpu', participants=2))
                capabilities = handles[0].peer_capabilities
                loop, port = asyncio.new_event_loop(), base.native.NativeCompletionPort()
                try:
                    pending = worker.prepare_workspace_grants_async(event_loop=loop, port=port,
                        capabilities=capabilities, ordinal=0, host=True, stream=0)
                    self.assertTrue(pending.cancel())
                    port.close()
                    asyncio.run(asyncio.wait_for(native_call(worker, 'finish_workspace_grants',
                        capabilities=capabilities), 5))
                    asyncio.run(native_call(native_resources, 'release_tmp', request=request, streams_json='{}'))
                    client.end_request_named(name, 'session')
                finally:
                    port.close(); loop.close()
            worker.close()

    def test_cancelled_worker_prepare_observer_keeps_import_for_drain(self):
        with base.kv_fixture(configure=configure) as (client, config):
            native_resources = resources(client)
            worker = base.native.Client(config['socket'])
            request = client.begin_request('cancel-output', 'session')
            handles = asyncio.run(native_call(native_resources, 'create_outputs', request=request,
                names=['ids'], specs_json=json.dumps([dict(shape=[8, 1], dtype='i64')]),
                device_name='cpu', participants=2))
            capabilities = handles[0].peer_capabilities
            loop, port = asyncio.new_event_loop(), base.native.NativeCompletionPort()
            try:
                pending = worker.prepare_workspace_grants_async(event_loop=loop, port=port,
                    capabilities=capabilities, ordinal=0, host=True, stream=0)
                self.assertTrue(select.select([port.fileno()], [], [], 5)[0])
                self.assertTrue(pending.cancel())
                port.close()
                asyncio.run(asyncio.wait_for(native_call(worker, 'finish_workspace_grants',
                    capabilities=capabilities), 5))
                asyncio.run(native_call(native_resources, 'release_tmp', request=request, streams_json='{}'))
                client.end_request_named('cancel-output', 'session')
            finally:
                port.close(); loop.close(); worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
