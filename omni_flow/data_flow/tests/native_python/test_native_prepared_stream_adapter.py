"""Exercise the production prepared stream adapters against real native MM."""
import argparse
import asyncio
import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
import test_native_client as base
from test_native_prepared_outputs import configure
from test_native_forward_handoff import native_call
from omni_flow.data_flow.client.resources import DataFlowV2Resources
from omni_flow.data_flow.client.forward.stream import (
    prepare_output_tensors_steps, prepare_compute_buffers_steps,
    close_compute_buffers_steps, export_stream, publish_rows_batch, consume_rows_async,
)
from omni_flow.data_flow.client.forward.external import NativeForwardPacket
from omni_flow.data_flow.client.forward.inputs import (
    prepare_request_input_views_steps, close_request_input_views_steps,
)
from omni_flow.utils.native_runtime.calls import run_async


def capture_output_grants_child(library, socket_path, authority, device, connection):
    """Independent worker imports only serialized authority, never parent tensors."""
    try:
        from omni_flow.data_flow.client.forward.stream import plan_output_grant_groups
        from omni_flow.data_flow.client.resources import _FROM_NATIVE
        base.native = base.load_extension(Path(library))
        worker = base.native.Client(socket_path)
        adapter = SimpleNamespace(_native_client=worker)
        info = {}
        async def scenario():
            bindings, resolve = plan_output_grant_groups(adapter, {'state': authority}, 0, info)
            await native_call(worker, 'prepare_workspace_grants_batch', bindings=bindings)
            fields = resolve()['state']
            for descriptor in fields.values():
                spec = descriptor['spec']
                source = torch.full(spec['shape'], 43, dtype=_FROM_NATIVE[spec['dtype']], device=device)
                stream = torch.cuda.current_stream().cuda_stream if device == 'cuda' else None
                await native_call(descriptor['grant'], 'copy_from_tensor', tensor=source,
                                  index=descriptor['index'], offset=0, stream=stream)
                source.fill_(97)
            del descriptor
            await run_async(close_compute_buffers_steps(adapter, info), base.native)
            assert not fields and not info['native_output_claims']
        asyncio.run(asyncio.wait_for(scenario(), 15))
        worker.close()
        connection.send(None)
    except BaseException:
        import traceback
        connection.send(traceback.format_exc())
    finally:
        connection.close()


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Resolve the mocked transport dependency as fixture setup. Its first
        # SGLang import can exceed the 10-second resource-operation timeout;
        # the tests below bound staging/retirement, not framework cold startup.
        import omni_flow.compute_flow.llm.backends.sglang.async_rpc  # noqa: F401

    def test_typed_prepared_owner_reads_original_worker_rows_and_retains_grants(self):
        self._typed_prepared_owner(False)

    def test_typed_prepared_owner_exports_completed_slices(self):
        self._typed_prepared_owner(True)

    def test_typed_prepared_owner_exports_graph_tensor_metadata(self):
        self._typed_prepared_owner(True, graph=True)

    def test_typed_prepared_owner_exports_auxiliary_graph_chunks(self):
        self._typed_prepared_owner(True, graph=True, auxiliary=True)

    def test_typed_prepared_owner_disjoint_producers(self):
        self._typed_prepared_owner(False, workers=2)

    def test_typed_prepared_owner_zero_sampling_budget(self):
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='typed-empty', revision='v1')
            request = client.begin_request('typed-empty')
            async def scenario():
                groups = await native_call(manager._resources, 'prepare_output_groups', request=request,
                    workers=1, groups_json=json.dumps([dict(name='primary', fields=[
                        dict(name='ids', allocation_name='ids', spec=dict(dtype='i32', shape=[0, 1]), producer_ranks=[0])])]))
                group = groups.pop('primary')
                self.assertIsNone(json.loads(group.descriptor_json))
                self.assertEqual(group.consume_json('[]'), 0)
                self.assertEqual(await native_call(group, 'read_identity', start=0, count=0, name='ids'), [])
                del group
                await manager.release_tmp_cache_async(request)
                await native_call(client, 'release_request', request=request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            asyncio.run(asyncio.wait_for(scenario(), 20))
            client.end_request_named('typed-empty')

    def _typed_prepared_owner(self, export_slices, workers=1, graph=False, auxiliary=False):
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='typed-output', revision='v1')
            request = client.begin_request('typed-output')
            worker_clients = [base.native.Client(config['socket']) for _ in range(workers)]
            adapters = [SimpleNamespace(_native_client=worker) for worker in worker_clients]
            async def scenario():
                groups = await native_call(manager._resources, 'prepare_output_groups',
                    request=request, workers=workers, groups_json=json.dumps([dict(name='primary', fields=[
                        dict(name=name, allocation_name=name, spec=dict(dtype=dtype, shape=[4, 1]), producer_ranks=[index % workers])
                        for index, (name, dtype) in enumerate([('ids', 'i32'), ('hashes', 'u64')])])]))
                group = groups.pop('primary')
                authority = group.descriptor_json
                infos = [{} for _ in adapters]
                outputs = {}
                for rank, (adapter, info) in enumerate(zip(adapters, infos)):
                    outputs.update(await run_async(prepare_compute_buffers_steps(adapter, authority, rank, info), base.native))
                outputs['ids'][:2].copy_(torch.tensor([[7], [8]], dtype=torch.int32))
                outputs['hashes'][:2].copy_(torch.tensor([[2**64-1], [2**63+1]], dtype=torch.uint64))
                with self.assertRaisesRegex(Exception, 'completed rows'):
                    await native_call(group, 'read_identity', start=0, count=1, name='ids')
                packet = dict(format='prepared_stream_v1', start=0, end=2, names=['ids', 'hashes'])
                self.assertEqual(group.consume_json(json.dumps([packet])), 2)
                self.assertEqual(await native_call(group, 'read_identity', start=0, count=2, name='ids'), [7, 8])
                self.assertEqual(await native_call(group, 'read_identity', start=0, count=2, name='hashes'), [2**64-1, 2**63+1])
                self.assertIsNone(await native_call(group, 'read_identity', start=0, count=2, name='absent'))
                with self.assertRaises(Exception):
                    group.consume_json(json.dumps([dict(packet, start=2, end=3), dict(packet, start=4, end=5)]))
                self.assertEqual(group.completed_rows, 2)
                if export_slices:
                    if graph:
                        with self.assertRaisesRegex(Exception, 'absent'):
                            await native_call(group, 'export_graph_slices', start=1, count=1, names=['ids', 'absent'])
                        wire = json.loads(await native_call(group, 'export_graph_slices',
                            start=1, count=1, names=['ids', 'hashes']))
                        self.assertEqual(wire['ids'][0]['__omni_transport_adapter_v1__'], 'omni.tensor-meta/v1')
                        self.assertEqual(wire['ids'][0]['value']['dtype'], 'torch.int32')
                        self.assertEqual(wire['hashes'][0]['value']['dtype'], 'torch.uint64')
                        self.assertEqual(wire['ids'][0]['value']['shape'], [1, 1])
                        sources = {name: items[0]['value']['source'] for name, items in wire.items()}
                        if auxiliary:
                            packet = dict(field='ids', start=0, end=1, shape=[1])
                            self.assertEqual(group.consume_auxiliary_json('ids', json.dumps([packet]), True), 1)
                            packet2 = dict(field='ids', start=1, end=2, shape=[1])
                            with self.assertRaises(Exception):
                                group.consume_auxiliary_json('ids', json.dumps([packet2, dict(packet2, start=3, end=4)]), False)
                            self.assertEqual(group.consume_auxiliary_json('ids', json.dumps([packet2]), False), 2)
                            chunks = json.loads(await native_call(group, 'export_auxiliary_graph',
                                name='ids', packets_json=json.dumps([packet2]), single=True))
                            self.assertEqual(chunks[0]['value']['shape'], [1])
                            sources['ids'] = chunks[0]['value']['source']
                    else:
                        sources = json.loads(await native_call(group, 'export_slices', start=1, count=1))
                    self.assertEqual(sources['ids']['view']['shape'], [1] if auxiliary else [1, 1])
                    self.assertEqual(sources['ids']['view']['offset'], 4)
                    self.assertIn('binding', sources['hashes'])
                    readers = await native_call(manager._resources, 'get_outputs', request=request,
                        names=[sources[name]['name'] for name in ('ids', 'hashes')], device_name='cpu')
                    materialized = [torch.from_dlpack(reader.dlpack()) for reader in readers]
                    self.assertEqual(materialized[0].tolist(), [8] if auxiliary else [[8]])
                    self.assertEqual(materialized[1].tolist(), [[2**63+1]])
                    materialized.clear()
                    readers.clear()
                outputs.clear()
                for adapter, info in zip(adapters, infos):
                    await run_async(close_compute_buffers_steps(adapter, info), base.native)
                with self.assertRaisesRegex(Exception, 'live views'):
                    await manager.release_tmp_cache_async(request)
                del group
                await manager.release_tmp_cache_async(request)
                await native_call(client, 'release_request', request=request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            asyncio.run(asyncio.wait_for(scenario(), 30))
            for worker in worker_clients:
                worker.close()
            client.end_request_named('typed-output')

    def test_shared_allocation_cannot_mix_retained_and_activation_outputs(self):
        from omni_flow.data_flow.client.forward.stream import plan_output_grant_groups
        capability = {"allocation": "same-owner"}
        authority = json.dumps(dict(format="prepared_stream_v1",
            allocations_by_rank=[{"field": {"capability": capability}}]))
        info = {"native_output_retained_groups": ["primary"]}
        with self.assertRaisesRegex(ValueError, "share an allocation"):
            plan_output_grant_groups(None, {"primary": authority, "checkpoint": authority}, 0, info)
        self.assertEqual(info, {"native_output_retained_groups": ["primary"]})

    def test_workspace_batch_close_drains_siblings_and_retries_live_view(self):
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.data_flow.client.resources import _spec
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='workspace-batch', revision='v1')
            request = client.begin_request('workspace-batch')
            async def scenario():
                executor = base.native.NativeBusinessSession().export_native_executor()
                workspaces = [await PreparedForwardWorkspace.create_async(
                    (manager, request), ['cpu'], 64, 0, 0, executor=executor) for _ in range(8)]
                # One real live parent tensor must prevent only its own close.
                # The other seven include entries beyond native concurrency 4.
                view = grant_tensor(workspaces[0].owners['cpu'].grant, 0,
                                    _spec((8,), torch.int64))
                view.fill_(37)
                with self.assertRaises(BaseExceptionGroup) as caught:
                    await PreparedForwardWorkspace.close_many_async(workspaces)
                self.assertEqual(len(caught.exception.exceptions), 1)
                self.assertIn('views are still alive', str(caught.exception.exceptions[0]))
                self.assertFalse(workspaces[0].owners['cpu'].grant.closed)
                self.assertTrue(all(w.owners['cpu'].grant.closed for w in workspaces[1:]))
                self.assertEqual(view.tolist(), [37] * 8)
                del view
                # Keep the original exception alive during retry: its traceback
                # must not keep a now-retired tensor allocation pinned.
                await PreparedForwardWorkspace.close_many_async(workspaces + workspaces)
                await PreparedForwardWorkspace.close_many_async(workspaces)
                await PreparedForwardWorkspace.close_many_async([])
                await manager.release_tmp_cache_async(request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            asyncio.run(asyncio.wait_for(scenario(), 20))
            client.end_request_named('workspace-batch')

    def test_session_input_staging_does_not_retain_source_views_with_gc_disabled(self):
        import gc
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='input-source-lifetime', revision='v1')
            manager._native_client = client
            graph_request = client.begin_request('source-graph')
            held_request = client.begin_request('held-buffers')
            async def scenario():
                sources = dict(zip(('a', 'b'), await manager.create_outputs_async([
                    dict(param_name=name, req_id=graph_request, shape=(2, 1), dtype=torch.int64,
                         device='cpu') for name in ('a', 'b')]), strict=True))
                enabled = gc.isenabled()
                gc.disable()
                try:
                    executor = base.native.NativeBusinessSession().export_native_executor()
                    workspace = await PreparedForwardWorkspace.create_async(
                        (manager, held_request), ['cpu'], 512, 0, 0, executor=executor)
                    await workspace.pack_async(sources, None, None)
                    sources.clear()
                    # No gc.collect: successful packing must drop all source
                    # references before the ordinary graph request is retired.
                    await manager.release_tmp_cache_async(graph_request)
                finally:
                    if enabled:
                        gc.enable()
                await workspace.close_async()
                await manager.release_tmp_cache_async(held_request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('source-graph')
            client.end_request_named('held-buffers')

    def test_segment_staging_reserves_occupied_rows_and_releases_sources(self):
        import gc
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='segment-staging', revision='v1')
            manager._native_client = client
            graph_request = client.begin_request('segment-source')
            held_request = client.begin_request('segment-held')

            async def scenario():
                sources = await manager.create_outputs_async([
                    dict(param_name=name, req_id=graph_request, shape=(2, 1),
                         dtype=torch.int64, device='cpu') for name in ('a', 'b')])
                sources[0].fill_(7)
                sources[1].fill_(11)
                values = {'features': dict(rows=4096, dtype='int64', post_shape=[1],
                    segments=[dict(offset=5, tensor=sources[0]),
                              dict(offset=4000, tensor=sources[1])])}
                enabled = gc.isenabled()
                gc.disable()
                try:
                    executor = base.native.NativeBusinessSession().export_native_executor()
                    workspace = await PreparedForwardWorkspace.create_async(
                        (manager, held_request), ['cpu'], 512, 0, 0, executor=executor)
                    packed, _ = await workspace.pack_async(values, None, None)
                    self.assertEqual(workspace.input_bytes, 512)
                    self.assertEqual(packed['features']['rows'], 4096)
                    self.assertEqual([s['offset'] for s in packed['features']['segments']],
                                     [5, 4000])
                    values.clear()
                    sources.clear()
                    await manager.release_tmp_cache_async(graph_request)
                finally:
                    if enabled:
                        gc.enable()
                await workspace.close_async()
                await manager.release_tmp_cache_async(held_request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)

            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('segment-source')
            client.end_request_named('segment-held')

    def test_native_session_arenas_reuse_and_grow_without_overwriting_completed_offsets(self):
        """Explicit test windows, original native owners; no session buffer policy."""
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        from omni_flow.data_flow.client.forward.stream import PreparedOutputTensors
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='session-buffers', revision='v1', request_resolver=client.resolve_request)
            workers = [base.native.Client(config['socket']) for _ in range(2)]
            graph_request = client.begin_request('graph', 'session')
            sessions = base.native.NativeComputeSessions(client, 60, 1000, 0)
            async def scenario():
                request = await native_call(sessions, 'begin', session='session', gc='graph')
                scope = sessions.request_name('session', 'graph')
                self.assertEqual(client.resolve_request(scope, 'session'), request)
                self.assertNotEqual(request, graph_request)
                executor = base.native.NativeBusinessSession().export_native_executor()
                input_owner = await PreparedForwardWorkspace.create_async(
                    (manager, request), ['cpu', 'cpu'], 256, 0, 0, executor=executor)
                output_owners, saved, sizes, addresses = [], [], [], []
                # This fixture supplies the original admitted windows explicitly.
                # Native output_rows validates completion; no Python cursor owner.
                windows = ((3, 2, 0), (3, 3, 2), (5, 4, 0))
                for step, (budget, produced, start) in enumerate(windows):
                    if step in (0, 2):
                        tensor, = await manager.create_outputs_async([dict(param_name=f'ids-{step}',
                            req_id=scope, session_id='session', shape=(8, 1), dtype=torch.int64, device='cpu',
                            participants=3, producer_ranks=[0, 1])])
                        allocation = tensor.__data_flow_v2_peer_allocation__
                        current = PreparedOutputTensors({'ids': tensor}, [dict(ids=dict(
                            capability=cap, index=allocation['index'], spec=allocation['spec']))
                            for cap in allocation['capabilities']])
                        output_owners.append(current)
                        del tensor
                    output_tensor = current['ids'][start:start + budget]
                    for attr in ('__data_flow_v2_resource__', '__data_flow_v2_output_binding__'):
                        setattr(output_tensor, attr, getattr(current['ids'], attr))
                    layouts = []
                    for fields in current.allocations_by_rank:
                        field = fields['ids']
                        spec = dict(field['spec'], shape=[budget, 1], offset=start * 8)
                        layouts.append({'ids': dict(field, spec=spec)})
                    outputs = PreparedOutputTensors({'ids': output_tensor}, layouts)
                    del output_tensor
                    addresses.append(outputs['ids'].data_ptr())
                    values, _ = await input_owner.pack_async(
                        {'ids': torch.tensor([[step + 10]], dtype=torch.int64)}, None, None)
                    self.assertEqual(len(input_owner.owners), 1)
                    for rank, worker in enumerate(workers):
                        adapter = SimpleNamespace(_native_client=worker)
                        info = {'native_input_retained': True, 'native_output_retained_groups': ['outputs']}
                        inputs, _ = await run_async(prepare_request_input_views_steps(adapter, values, rank, info), base.native)
                        info['request_cache_input_tensors'] = inputs
                        self.assertEqual(inputs['ids'].item(), step + 10)
                        targets = await run_async(prepare_compute_buffers_steps(adapter,
                            export_stream(manager, request, outputs), rank, info), base.native)
                        if rank == 0:
                            targets['ids'][:produced].fill_(step + 1)
                        await run_async(close_request_input_views_steps(adapter, info), base.native)
                        await run_async(close_compute_buffers_steps(adapter, info), base.native)
                    packet = dict(format='prepared_stream_v1', start=0, end=produced, names=['ids'])
                    self.assertEqual(base.native.plan_output_rows([packet], [('ids', budget)], 0), (0, produced))
                    saved.append(outputs['ids'][:produced])
                    for previous, view in enumerate(saved):
                        self.assertTrue(torch.all(view == previous + 1).item())
                    sizes.append(base.call(client, 'health')['tmp_used_bytes'])
                    await manager.release_tmp_cache_async('graph', 'session')
                    self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], sizes[-1],
                                     'graph cleanup must not release session-owned Tmp')
                    outputs.clear()
                self.assertEqual(addresses[1] - addresses[0], 2 * 8)
                self.assertEqual(sizes[0], sizes[1], 'hot activation must not allocate Tmp storage')
                self.assertGreater(sizes[2], sizes[1], 'growth must preserve the earlier live output')
                with self.assertRaises(ValueError):
                    base.native.plan_output_rows([dict(format='prepared_stream_v1', start=0,
                        end=6, names=['ids'])], [('ids', 5)], 0)
                # Retire the actual complete worker roster before the parent.
                # No mock RPC success substitutes for physical close.
                for rank, worker in enumerate(workers):
                    capabilities = [*input_owner.peer_caps[rank],
                        *(owner.allocations_by_rank[rank]['ids']['capability'] for owner in output_owners)]
                    await native_call(worker, 'finish_workspace_grants', capabilities=json.dumps(capabilities))
                current.clear()
                output_owners.clear()
                await input_owner.close_async()
                with self.assertRaisesRegex(Exception, 'live views'):
                    await manager.release_tmp_cache_async(scope, 'session')
                saved.clear()
                del view
                await manager.release_tmp_cache_async(scope, 'session')
                await manager.release_tmp_cache_async(scope, 'session')
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
                await native_call(sessions, 'finish', session='session', gc='graph')
                await native_call(sessions, 'release', session='session', gc='graph', cancel=True)
            asyncio.run(asyncio.wait_for(scenario(), 20))
            client.end_request_named('graph', 'session')
            for worker in workers:
                worker.close()

    def test_output_grants_allow_native_capture_without_exported_worker_views(self):
        from omni_flow.data_flow.client.forward.stream import (
            prepare_output_groups_steps, plan_output_grant_groups,
        )
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='grant-output', revision='v1')
            worker = base.native.Client(config['socket'])
            request = client.begin_request('grant-output', 'session')
            async def scenario():
                outputs = await run_async(prepare_output_groups_steps(manager, request, None, {
                    'state': ([('resident', torch.int64, (2,)),
                               ('convolution', torch.float32, (4,))], 1),
                }, 1), base.native)
                info = {}
                adapter = SimpleNamespace(_native_client=worker)
                bindings, resolve = plan_output_grant_groups(adapter,
                    {'state': export_stream(manager, request, outputs['state'])}, 0, info)
                self.assertEqual(len(bindings), 1)
                await native_call(worker, 'prepare_workspace_grants_batch', bindings=bindings)
                fields = resolve()['state']
                self.assertEqual(len(info['native_output_claims']), 1)
                self.assertNotIn('native_output_tensor_groups', info)
                for name, descriptor in fields.items():
                    source = torch.full_like(outputs['state'][name], 31)
                    await native_call(descriptor['grant'], 'copy_from_tensor', tensor=source,
                                      index=descriptor['index'], offset=0, stream=None)
                    source.fill_(97)
                    self.assertTrue(torch.all(outputs['state'][name] == 31).item())
                del descriptor
                await run_async(close_compute_buffers_steps(adapter, info), base.native)
                self.assertEqual(fields, {})
                self.assertEqual(info['native_output_claims'], [])
                outputs['state'].clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('grant-output', 'session')
            worker.close()

    def test_output_grant_descriptor_imports_in_an_independent_process(self):
        import multiprocessing
        context = multiprocessing.get_context('spawn')
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='grant-process', revision='v1')
            request = client.begin_request('grant-process', 'session')
            async def scenario():
                output = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('resident', torch.float32, (4,))], 1, 1), base.native)
                reader, writer = context.Pipe(duplex=False)
                child = context.Process(target=capture_output_grants_child,
                    args=(base.native.__file__, config['socket'],
                          export_stream(manager, request, output), 'cuda' if base.cuda else 'cpu', writer))
                child.start()
                writer.close()
                try:
                    child.join(30)
                    self.assertFalse(child.is_alive(), 'output capture worker did not drain')
                    self.assertEqual(child.exitcode, 0)
                    self.assertTrue(reader.poll(1), 'worker completion missing')
                    self.assertIsNone(reader.recv())
                    self.assertEqual(output['resident'].tolist(), [[43.0] * 4])
                finally:
                    if child.is_alive():
                        child.kill()
                        child.join()
                    reader.close()
                output.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(scenario())
            client.end_request_named('grant-process', 'session')

    def test_activation_snapshot_finishes_while_primary_output_is_retained(self):
        from omni_flow.data_flow.client.forward.stream import plan_compute_buffer_groups
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='retained-snapshot', revision='v1')
            worker = base.native.Client(config['socket'])
            request = client.begin_request('retained-snapshot', 'session')
            async def scenario():
                outputs = {}
                for name in ('primary', 'state'):
                    outputs[name] = await run_async(prepare_output_tensors_steps(manager, request, None,
                        [(name, torch.float32, (4,))], 1, 1), base.native)
                authorities = {name: export_stream(manager, request, value) for name, value in outputs.items()}
                adapter = SimpleNamespace(_native_client=worker)
                info = {'native_output_retained_groups': ['primary']}
                bindings, resolve = plan_compute_buffer_groups(adapter, authorities, 0, info, tensor_groups=())
                await native_call(worker, 'prepare_workspace_grants_batch', bindings=bindings)
                resolve()
                for name in outputs:
                    descriptor = info['native_output_grant_groups'][name][name]
                    await native_call(descriptor['grant'], 'copy_from_tensor',
                        tensor=torch.full((1, 4), 29.), index=descriptor['index'], offset=0, stream=None)
                del descriptor
                retained = [field['capability'] for field in
                    json.loads(authorities['primary'])['allocations_by_rank'][0].values()]
                await run_async(close_compute_buffers_steps(adapter, info), base.native)
                # This must not wait for the session's retained primary writer.
                await asyncio.wait_for(manager.finish_output_async('state', request, 'cpu'), 5)
                self.assertEqual(outputs['state']['state'].tolist(), [[29.] * 4])
                await native_call(worker, 'finish_workspace_grants', capabilities=json.dumps(retained))
                await manager.finish_output_async('primary', request, 'cpu')
                for value in outputs.values():
                    value.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('retained-snapshot', 'session')

    def test_mapped_and_copy_outputs_share_cleanup_but_not_allocation(self):
        from omni_flow.data_flow.client.forward.stream import (
            prepare_output_groups_steps, plan_compute_buffer_groups,
        )
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                         model='mixed-output', revision='v1')
            worker = base.native.Client(config['socket'])
            request = client.begin_request('mixed-output', 'session')
            async def scenario():
                coalesced = await run_async(prepare_output_groups_steps(manager, request, None, {
                    'primary': ([('ids', torch.int64, (1,))], 1),
                    'state': ([('state', torch.float32, (4,))], 1),
                }, 1), base.native)
                adapter, info = SimpleNamespace(_native_client=worker), {}
                with self.assertRaisesRegex(ValueError, 'must not share'):
                    plan_compute_buffer_groups(adapter,
                        {name: export_stream(manager, request, value) for name, value in coalesced.items()},
                        0, info, tensor_groups=('primary',))
                self.assertEqual(info, {})  # Rejected before accepting any imports.
                separate = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('separate_state', torch.float32, (4,))], 1, 1), base.native)
                bindings, resolve = plan_compute_buffer_groups(adapter, {
                    'primary': export_stream(manager, request, coalesced['primary']),
                    'state': export_stream(manager, request, separate),
                }, 0, info, tensor_groups=('primary',))
                await native_call(worker, 'prepare_workspace_grants_batch', bindings=bindings)
                mapped = resolve()
                self.assertEqual(set(mapped), {'primary'})
                self.assertEqual(len(info['native_output_claims']), 2)
                mapped['primary']['ids'].fill_(7)
                descriptor = info['native_output_grant_groups']['state']['separate_state']
                await native_call(descriptor['grant'], 'copy_from_tensor',
                    tensor=torch.full((1, 4), 29.), index=descriptor['index'], offset=0, stream=None)
                self.assertEqual(separate['separate_state'].tolist(), [[29.] * 4])
                self.assertEqual(coalesced['primary']['ids'].item(), 7)
                del descriptor
                await run_async(close_compute_buffers_steps(adapter, info), base.native)
                self.assertFalse(mapped['primary'])
                self.assertEqual(info['native_output_claims'], [])
                separate.clear()
                for group in coalesced.values():
                    group.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('mixed-output', 'session')
            worker.close()

    def test_grouped_outputs_claim_shared_allocation_once_and_drain_all_views(self):
        from omni_flow.data_flow.client.forward.stream import (
            prepare_output_groups_steps, plan_compute_buffer_groups,
        )
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='grouped', revision='v1')
            manager._native_client = client
            worker = base.native.Client(config['socket'])
            request = client.begin_request('grouped', 'session')
            async def scenario():
                outputs = await run_async(prepare_output_groups_steps(manager, request, None, {
                    'primary': ([('ids', torch.int64, (1,))], 8),
                    'auxiliary': ([('hidden_states', torch.float32, (4,))], 16),
                }, 1), base.native)
                info = {}
                adapter = SimpleNamespace(_native_client=worker)
                bindings, resolve = plan_compute_buffer_groups(adapter,
                    {key: export_stream(manager, request, value) for key, value in outputs.items()},
                    0, info)
                self.assertEqual(len(bindings), 1)
                self.assertEqual(len(json.loads(bindings[0][0])), 1)
                await native_call(worker, 'prepare_workspace_grants_batch', bindings=bindings)
                views = resolve()
                self.assertEqual(len(info['native_output_claims']), 1)
                views['primary']['ids'].fill_(17)
                views['auxiliary']['hidden_states'].fill_(23)
                self.assertEqual(outputs['primary']['ids'][0].item(), 17)
                self.assertEqual(outputs['auxiliary']['hidden_states'][0, 0].item(), 23)
                await run_async(close_compute_buffers_steps(adapter, info), base.native)
                self.assertTrue(all(not group for group in views.values()))
                for group in outputs.values():
                    group.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('grouped', 'session')
            worker.close()

    def test_auxiliary_outputs_use_shared_rows_and_metadata_only_notifications(self):
        import pickle
        from omni_flow.compute_flow.llm.engine_outputs import prepare_outputs, append_output, resolve_outputs
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='adapter', revision='v1')
            manager._native_client = client
            workers = [base.native.Client(config['socket']) for _ in range(2)]
            request = client.begin_request('auxiliary', 'session')
            async def scenario():
                outputs = await prepare_outputs(manager, request, None,
                    [('hidden_states', torch.float32, (4,)), ('extra', torch.int64, (2,))], 8, 2)
                authority = export_stream(manager, request, outputs)
                infos = [{'rank': rank, 'frontiers': {}} for rank in range(2)]
                for rank, worker in enumerate(workers):
                    info = infos[rank]
                    info['output_tensors'] = await run_async(prepare_compute_buffers_steps(
                        SimpleNamespace(_native_client=worker), authority, rank, info), base.native)
                source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
                packet = append_output({'native_auxiliary_outputs': infos[0]}, 'hidden_states', source)
                append_output({'native_auxiliary_outputs': infos[1]}, 'hidden_states', source + 100)
                decoded, = resolve_outputs([packet], outputs, 'hidden_states')
                self.assertEqual(decoded.data_ptr(), outputs['hidden_states'].data_ptr())
                torch.testing.assert_close(decoded, source)
                self.assertLess(len(pickle.dumps(packet)), 200)
                next_packet = append_output({'native_auxiliary_outputs': infos[0]}, 'hidden_states', source[0])
                views = resolve_outputs([packet, next_packet], outputs, 'hidden_states')
                self.assertEqual(tuple(views[1].shape), (4,))
                with self.assertRaisesRegex(ValueError, 'layout/budget'):
                    append_output({'native_auxiliary_outputs': infos[0]}, 'hidden_states', torch.zeros(6, 4))
                self.assertEqual(infos[0]['frontiers']['hidden_states'], 4)
                with self.assertRaisesRegex(ValueError, 'field/range'):
                    resolve_outputs([dict(packet, end=9)], outputs, 'hidden_states')
                for worker, info in zip(workers, infos):
                    await run_async(close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), base.native)
                # Producer close does not invalidate the backend's own read view.
                torch.testing.assert_close(views[0], source)
                del decoded, views
                outputs.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('auxiliary', 'session')
            for worker in workers:
                worker.close()

    def test_tp_shared_output_and_retained_input(self):
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='adapter', revision='v1')
            manager._native_client = client
            workers = [base.native.Client(config['socket']) for _ in range(2)]
            request = client.begin_request('adapter', 'session')
            async def scenario():
                outputs = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('ids', torch.int64, (1,))], 8, 2), base.native)
                authority = export_stream(manager, request, outputs)
                infos = [{}, {}]
                for rank, worker in enumerate(workers):
                    info = infos[rank]
                    info['output_tensors'] = await run_async(prepare_compute_buffers_steps(
                        SimpleNamespace(_native_client=worker), authority, rank, info), base.native)
                infos[0]['output_tensors']['ids'].copy_(torch.arange(8).reshape(8, 1))
                self.assertEqual(infos[1]['output_tensors']['ids'].flatten().tolist(), list(range(8)))
                for worker, info in zip(workers, infos):
                    await run_async(close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), base.native)
                packet, = publish_rows_batch(None, [(authority, {}, 0, 8)])
                await consume_rows_async(None, packet, outputs)
                self.assertEqual(outputs['ids'].flatten().tolist(), list(range(8)))
                outputs.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
                source = torch.arange(4).reshape(4, 1)
                packet = await NativeForwardPacket.create_async((manager, request), {'ids': source}, [None, None])
                for rank, worker in enumerate(workers):
                    info = {}
                    values, _ = await run_async(prepare_request_input_views_steps(
                        SimpleNamespace(_native_client=worker), packet.values, rank, info), base.native)
                    info['request_cache_input_tensors'] = values
                    self.assertEqual(values['ids'].flatten().tolist(), [0, 1, 2, 3])
                    self.assertEqual(values['ids'].data_ptr(), info['native_input_views_held'][0].data_ptr())
                    await run_async(close_request_input_views_steps(SimpleNamespace(_native_client=worker), info), base.native)
                await packet.close_async()
            asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('adapter', 'session')
            for worker in workers: worker.close()

    def test_joint_native_preparation_keeps_kv_inputs_outputs_in_original_owners(self):
        from test_native_forward_handoff import make_parent
        from omni_flow.data_flow.client.forward.inputs import plan_request_input_views
        from omni_flow.data_flow.client.forward.stream import plan_compute_buffers
        def configured(config):
            configure(config)
            config["metadata_domain"] = "joint-preparation"
        with base.kv_fixture(configure=configured) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='joint-prepare', revision='v1')
            manager._native_client = client
            worker = base.native.Client(config['socket'])
            parent, slots = make_parent(client, 'joint-prepare')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            request = parent.request
            async def scenario():
                outputs = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('ids', torch.int64, (1,))], 8, 1), base.native)
                packet = await NativeForwardPacket.create_async((manager, request),
                    {'ids': torch.arange(4).reshape(4, 1)}, [None])
                info = {}
                adapter = SimpleNamespace(_native_client=worker)
                input_bindings, resolve_inputs = plan_request_input_views(adapter, packet.values, 0, info)
                output_bindings, resolve_outputs = plan_compute_buffers(
                    adapter, export_stream(manager, request, outputs), 0, info)
                await native_call(producer, 'prepare')
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await native_call(guard, 'prepare', workspace_bindings=input_bindings + output_bindings)
                info['request_cache_input_tensors'], _ = resolve_inputs()
                info['output_tensors'] = resolve_outputs()
                self.assertEqual(info['request_cache_input_tensors']['ids'].flatten().tolist(), [0, 1, 2, 3])
                info['output_tensors']['ids'].fill_(73)
                self.assertEqual(outputs['ids'].flatten().tolist(), [73]*8)
                guard.record_completion(None)
                await native_call(guard, 'wait_completion')
                result = await native_call(guard.producer, 'finish_private')
                await native_call(result, 'result', timeout=None)
                await native_call(guard, 'close')
                await native_call(producer, 'close')
                await run_async(close_request_input_views_steps(adapter, info), base.native)
                await run_async(close_compute_buffers_steps(adapter, info), base.native)
                await packet.close_async()
                outputs.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            parent.close()
            client.end_request_named('joint-prepare', 'joint-prepare')
            self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            worker.close()

    def test_first_graph_slice_publishes_before_worker_finishes(self):
        # Exact immutable rows publish while the canonical producer remains live.
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='slice-barrier', revision='v1')
            manager._native_client = client
            worker = base.native.Client(config['socket'])
            request = client.begin_request('slice-barrier', 'session')
            async def scenario():
                outputs = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('features', torch.float32, (1,))], 8, 1), base.native)
                authority = export_stream(manager, request, outputs)
                info = {}
                info['output_tensors'] = await run_async(prepare_compute_buffers_steps(
                    SimpleNamespace(_native_client=worker), authority, 0, info), base.native)
                info['output_tensors']['features'][0].fill_(31)
                first = outputs['features'][:1]
                first.__data_flow_v2_completed_output__ = True
                # This is the exact native wrapper invoked by graph output.
                result = await asyncio.wait_for(native_call(manager._resources, 'wrap_outputs',
                    values={'features': first}), 2)
                source = result['features'][0].source
                handles = await native_call(manager._resources, 'get_outputs', request=request,
                    names=[source['name']], device_name='cpu')
                visible = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
                self.assertEqual(visible.data_ptr(), first.data_ptr())
                self.assertEqual(visible.tolist(), [[31]])
                info['output_tensors']['features'][1].fill_(32)
                second = outputs['features'][1:2]
                second.__data_flow_v2_completed_output__ = True
                later = await asyncio.wait_for(native_call(manager._resources, 'wrap_outputs',
                    values={'features': second}), 2)
                self.assertEqual(visible.tolist(), [[31]], 'later rows cannot alter first snapshot')
                later_source = later['features'][0].source
                self.assertEqual(source['allocation'], later_source['allocation'])
                self.assertEqual(later_source['view']['offset'], 4)
                self.assertNotEqual(source['binding'], later_source['binding'])
                # The original writable allocation still exists until its peer
                # really closes. Releasing snapshots cannot substitute that IO fence.
                await run_async(close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), base.native)
                del visible, handles, first, second
                outputs.clear()
                result.clear()
                later.clear()
                await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('slice-barrier', 'session')
            worker.close()

    def test_workspace_batch_close_preserves_nondefault_cuda_stream_fence(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        from test_native_grants import configure as configure_gpu
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.data_flow.client.resources import _spec
        with base.fixture(device=True, configure=configure_gpu) as (client, _):
            manager = DataFlowV2Resources(client, {'cuda:0': dict(weight='gpu_weights', tmp='gpu')},
                                         model='workspace-fence', revision='v1')
            request = client.begin_request('workspace-fence')
            stream = torch.cuda.Stream()
            async def scenario():
                executor = base.native.NativeBusinessSession().export_native_executor()
                workspaces = [await PreparedForwardWorkspace.create_async(
                    (manager, request), ['cuda:0'], 64, 0, 0, executor=executor) for _ in range(2)]
                views = [grant_tensor(w.owners['cuda:0'].grant, 0, _spec((8,), torch.int64))
                         for w in workspaces]
                torch.cuda._sleep(100_000_000)
                for view in views:
                    view.fill_(73)
                done = torch.cuda.Event()
                done.record(stream)
                del view
                views.clear()
                self.assertFalse(done.query(), 'test must begin with actual CUDA work pending')
                await PreparedForwardWorkspace.close_many_async(workspaces)
                self.assertTrue(done.query(), 'workspace release must join its submitting stream')
                self.assertTrue(all(w.owners['cuda:0'].grant.closed for w in workspaces))
                await PreparedForwardWorkspace.close_many_async(workspaces)
                await manager.release_tmp_cache_async(request)
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
            with torch.cuda.stream(stream):
                asyncio.run(asyncio.wait_for(scenario(), 15))
            client.end_request_named('workspace-fence')

    def test_completed_cuda_subview_awaits_real_stream_checkpoint(self):
        if not base.cuda:
            self.skipTest('explicit --cuda required')
        from test_native_grants import configure as configure_gpu
        with base.fixture(device=True, configure=configure_gpu) as (client, _):
            manager = DataFlowV2Resources(client, {'cuda:0': dict(weight='gpu_weights', tmp='gpu')},
                                           model='cuda-completed', revision='v1')
            request = client.begin_request('cuda-completed')
            stream = torch.cuda.Stream()
            async def scenario():
                handles = await native_call(manager._resources, 'create_outputs', request=request,
                    names=['rows'], specs_json=json.dumps([dict(dtype='f32', shape=[8, 1])]),
                    device_name='cuda:0', participants=1)
                parent = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
                torch.cuda._sleep(50_000_000)
                parent[0].fill_(41)
                done = torch.cuda.Event()
                done.record(stream)
                first = parent[:1]
                first.__data_flow_v2_completed_output__ = True
                wrapped = await native_call(manager._resources, 'wrap_outputs', values={'rows': first})
                self.assertTrue(done.query(), 'metadata publication must await actual CUDA event completion')
                self.assertEqual(first.cpu().tolist(), [[41]])
                parent[1].fill_(42)
                second = parent[1:2]
                second.__data_flow_v2_completed_output__ = True
                later = await native_call(manager._resources, 'wrap_outputs', values={'rows': second})
                self.assertEqual(first.cpu().tolist(), [[41]])
                self.assertEqual(second.cpu().tolist(), [[42]])
                self.assertEqual(wrapped['rows'][0].source['allocation'], later['rows'][0].source['allocation'])
                del parent, first, second, handles
                await native_call(manager._resources, 'release_tmp', request=request,
                                  streams_json=json.dumps({'0': stream.cuda_stream}))
            with torch.cuda.stream(stream):
                asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('cuda-completed')

    def test_completed_subview_materializes_same_pool_and_cross_device(self):
        from test_native_grants import configure as configure_pools
        devices = ['cpu', 'cuda:0'] if base.cuda else ['cpu']
        with base.fixture(device=base.cuda, configure=configure_pools) as (client, _):
            pools = {'cpu': dict(weight='weights', tmp='cpu')}
            if base.cuda:
                pools['cuda:0'] = dict(weight='gpu_weights', tmp='gpu')
            manager = DataFlowV2Resources(client, pools, model='completed-transfer', revision='v1')
            async def scenario():
                for source_device in devices:
                    for target_device in devices:
                        label = f'{source_device}-{target_device}'
                        request = client.begin_request('source-' + label)
                        target_request = client.begin_request('target-' + label)
                        handles = await native_call(manager._resources, 'create_outputs', request=request,
                            names=['rows'], specs_json=json.dumps([dict(dtype='i64', shape=[8, 1])]),
                            device_name=source_device, participants=1)
                        parent = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
                        parent.fill_(99)
                        parent[1].fill_(47)
                        row = parent[1:2]
                        row.__data_flow_v2_completed_output__ = True
                        wrapped = await native_call(manager._resources, 'wrap_outputs', values={'rows': row})
                        parameters = {'rows': [wrapped['rows'][0].to_dict()]}
                        copied = json.loads(await native_call(manager._resources, 'prepare_inputs',
                            request=target_request, parameters_json=json.dumps(parameters),
                            targets_json=json.dumps({'rows': target_device})))
                        source = copied['rows'][0]['source']
                        read_handles = await native_call(manager._resources, 'get_outputs', request=target_request,
                            names=[source['name']], device_name=target_device)
                        visible = torch.utils.dlpack.from_dlpack(read_handles[0].dlpack())
                        self.assertEqual(visible.cpu().tolist(), [[47]])
                        if source_device == target_device:
                            self.assertEqual(source['allocation'], wrapped['rows'][0].source['allocation'])
                            self.assertEqual(visible.data_ptr(), row.data_ptr())
                        parent[2].fill_(48)
                        self.assertEqual(visible.cpu().tolist(), [[47]])
                        del parent, row, handles
                        streams = {'0': torch.cuda.current_stream().cuda_stream} if base.cuda else {}
                        await native_call(manager._resources, 'release_tmp', request=request, streams_json=json.dumps(streams))
                        self.assertEqual(visible.cpu().tolist(), [[47]], 'consumer must retain canonical backing after producer release')
                        del visible, read_handles
                        await native_call(manager._resources, 'release_tmp', request=target_request, streams_json=json.dumps(streams))
                        client.end_request_named('source-' + label)
                        client.end_request_named('target-' + label)
            asyncio.run(asyncio.wait_for(scenario(), 30))

    def test_publication_uses_one_metadata_rpc_and_no_new_allocation(self):
        calls = []
        with base.kv_fixture(configure=configure) as (_, config):
            with base.rpc_barrier_proxy(config['socket'], lambda request: calls.append(
                    (request.get('method'), request.get('request', {}).get('operation')))) as proxy:
                client = base.native.Client(proxy)
                manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                               model='publication-accounting', revision='v1')
                request = client.begin_request('publication-accounting')
                async def scenario():
                    handles = await native_call(manager._resources, 'create_outputs', request=request,
                        names=['rows'], specs_json=json.dumps([dict(dtype='i64', shape=[32, 1])]),
                        device_name='cpu', participants=1)
                    parent = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
                    used = base.call(client, 'health')['tmp_used_bytes']
                    calls.clear()
                    started = time.perf_counter()
                    for index in range(32):
                        parent[index].fill_(index)
                        row = parent[index:index + 1]
                        row.__data_flow_v2_completed_output__ = True
                        await native_call(manager._resources, 'wrap_outputs', values={'rows': row})
                    elapsed = time.perf_counter() - started
                    self.assertEqual(calls, [('tmp', 'publish_completed_tensor')] * 32)
                    self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], used)
                    print(json.dumps({'completed_publications': 32, 'metadata_rpcs': 32,
                        'new_physical_bytes': 0, 'mean_publication_ms': elapsed * 1000 / 32}), flush=True)
                    del parent, row, handles
                    await native_call(manager._resources, 'release_tmp', request=request, streams_json='{}')
                    self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 0)
                asyncio.run(asyncio.wait_for(scenario(), 10))
                client.end_request_named('publication-accounting')
                client.close()

    def test_completed_subview_two_mm_bounded_transfer(self):
        if not getattr(base, 'tcp', False):
            self.skipTest('explicit --tcp required')
        from test_native_grants import configure as configure_pools
        library = os.environ.get('OMNI_FLOW_V2_TRANSFER_LIBRARY')
        self.assertTrue(library and Path(library).is_file())
        host = os.environ.get('OMNI_FLOW_V2_TRANSFER_HOST') or socket.gethostbyname(socket.gethostname())
        def free_port():
            with socket.socket() as probe:
                probe.bind((host, 0))
                return probe.getsockname()[1]
        secret = 'DFV2_COMPLETED_REMOTE_SECRET'
        old = os.environ.get(secret)
        os.environ[secret] = 'completed-remote-secret-000000000000000000000000'
        def setup(config):
            configure_pools(config)
            config['endpoint'] = f'{host}:{free_port()}'
            config['namespace'] = 'completed-remote-test'
            config['transport'] = dict(kind='mooncake', library=library, host=host,
                                       port=free_port(), protocol='tcp', timeout_ms=5000)
            config['remote'] = dict(bind=config['endpoint'], namespace='completed-remote-test',
                                    token_env=secret, allowed_peers=[host], max_connections=16,
                                    handshake_ms=5000, staging_pool='cpu')
        try:
            with base.fixture(device=base.cuda, configure=setup) as (source_client, _), \
                    base.fixture(device=base.cuda, configure=setup) as (target_client, _):
                pools = {'cpu': dict(weight='weights', tmp='cpu')}
                if base.cuda:
                    pools['cuda:0'] = dict(weight='gpu_weights', tmp='gpu')
                source = DataFlowV2Resources(source_client, pools, model='remote-completed', revision='v1')
                target = DataFlowV2Resources(target_client, pools, model='remote-completed', revision='v1')
                async def scenario():
                    for source_device, target_device in ([('cpu', 'cpu'), ('cpu', 'cuda:0'),
                            ('cuda:0', 'cpu'), ('cuda:0', 'cuda:0')] if base.cuda else [('cpu', 'cpu')]):
                        label = f'{source_device}-{target_device}'
                        source_request = source_client.begin_request(label)
                        target_request = target_client.begin_request(label)
                        handles = await native_call(source._resources, 'create_outputs', request=source_request,
                            names=['rows'], specs_json=json.dumps([dict(dtype='i64', shape=[8, 1])]),
                            device_name=source_device, participants=1)
                        parent = torch.utils.dlpack.from_dlpack(handles[0].dlpack())
                        parent.fill_(99)
                        parent[1].fill_(53)
                        row = parent[1:2]
                        row.__data_flow_v2_completed_output__ = True
                        wrapped = await native_call(source._resources, 'wrap_outputs', values={'rows': row})
                        copied = json.loads(await native_call(target._resources, 'prepare_inputs',
                            request=target_request, parameters_json=json.dumps({'rows': [wrapped['rows'][0].to_dict()]}),
                            targets_json=json.dumps({'rows': target_device})))
                        target_source = copied['rows'][0]['source']
                        read_handles = await native_call(target._resources, 'get_outputs', request=target_request,
                            names=[target_source['name']], device_name=target_device)
                        visible = torch.utils.dlpack.from_dlpack(read_handles[0].dlpack())
                        self.assertEqual(visible.cpu().tolist(), [[53]])
                        parent[2].fill_(54)
                        self.assertEqual(visible.cpu().tolist(), [[53]])
                        del parent, row, handles, visible, read_handles
                        streams = {'0': torch.cuda.current_stream().cuda_stream} if base.cuda else {}
                        await native_call(source._resources, 'release_tmp', request=source_request, streams_json=json.dumps(streams))
                        await native_call(target._resources, 'release_tmp', request=target_request, streams_json=json.dumps(streams))
                        source_client.end_request_named(label)
                        target_client.end_request_named(label)
                asyncio.run(asyncio.wait_for(scenario(), 45))
        finally:
            if old is None:
                os.environ.pop(secret, None)
            else:
                os.environ[secret] = old

    def test_completed_slice_cancel_waits_for_live_worker(self):
        with base.kv_fixture(configure=configure) as (client, config):
            manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                           model='cancel-slice', revision='v1')
            manager._native_client = client
            worker = base.native.Client(config['socket'])
            request = client.begin_request('cancel-slice')
            async def scenario():
                outputs = await run_async(prepare_output_tensors_steps(manager, request, None,
                    [('ids', torch.int64, (1,))], 8, 1), base.native)
                authority = export_stream(manager, request, outputs)
                info = {}
                info['output_tensors'] = await run_async(prepare_compute_buffers_steps(
                    SimpleNamespace(_native_client=worker), authority, 0, info), base.native)
                info['output_tensors']['ids'][0].fill_(19)
                first = outputs['ids'][:1]
                first.__data_flow_v2_completed_output__ = True
                await native_call(manager._resources, 'wrap_outputs', values={'ids': first})
                del first
                outputs.clear()
                await native_call(client, 'cancel_named_request', name='cancel-slice')
                release = asyncio.create_task(native_call(manager._resources, 'release_tmp',
                    request=request, streams_json='{}'))
                await asyncio.sleep(.05)
                self.assertFalse(release.done(), 'immutable publication cannot close the live producer')
                await run_async(close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), base.native)
                await asyncio.wait_for(release, 5)
            asyncio.run(asyncio.wait_for(scenario(), 10))
            client.end_request_named('cancel-slice')
            worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--tcp', action='store_true')
    args = parser.parse_args()
    base.tcp = args.tcp
    base.cuda = args.cuda
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
