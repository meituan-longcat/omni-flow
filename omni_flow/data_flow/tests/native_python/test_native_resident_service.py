"""Real Host MM + original child pipe/service ABI/Registry completion gates.

The child substitutes only fixed Tensor arithmetic for a model. Allocation,
claim, transport ordering, rank agreement, IO completion and retirement are the
production native implementations. Deliberate Unknown is process isolation,
not a successful resource drain. No fake Future/group or fabricated ACK.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest
import torch

import test_native_client as base
from test_native_parent_workspace import manager_for, parameters, values, native_identity
from test_native_prepared_outputs import configure
from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
from omni_flow.data_flow.client.resources import _spec
from omni_flow.utils.native_runtime.asyncio import call_native


def worker():
    # stdout belongs exclusively to the ORIGINAL native pipe framing.
    output = os.dup(1)
    os.dup2(2, 1)
    import omni_flow_data_flow_v2_native as native
    from omni_flow.control_flow import native as control_native
    original = []
    def initialize(arguments):
        params, rank = arguments['params'], arguments['rank']
        client = native.Client(params['socket'])
        members = list(range(params['ranks']))
        collective = None
        if len(members) > 1:
            import torch.distributed as dist
            dist.init_process_group('gloo', init_method=arguments['rendezvous'],
                rank=rank, world_size=len(members))
            collective = native.NativeCollectiveGroup(dist.group.WORLD, members, rank).export_service()
        profiler = control_native().NativeProcessProfiler()
        original.append((client, params, rank))
        def initialize_numeric(layout, slots, device):
            assert device == "cpu"
            return None, None
        def numeric(inputs, prepared, scope):
            geometry = inputs['geometry']
            assert geometry['forward_mode'] == 'decode'
            assert geometry['seq_lens'] == geometry['extend_seq_lens'] == [1]
            assert geometry['extend_prefix_lens'] == [0] and geometry['req_pool_indices'] == [0]
            assert geometry['capture_hidden_mode'] == 'all'
            assert not any(name.startswith('native_kv') for name in geometry)
            if params['mode'] == 'cancel_observer' and rank == 0:
                Path(params['entered']).touch()
                deadline = time.monotonic() + 15
                while not Path(params['release']).exists():
                    assert time.monotonic() < deadline, 'fixture did not resume actual numeric callback'
                    time.sleep(.001)
            if params['mode'] == 'unknown' and rank == 0:
                raise ValueError('original numerical wrapper') from native.NativeQuarantined('actual typed unconfirmed boundary')
            if params['mode'] == 'business_failure' and rank == 0:
                raise ValueError('actual numerical business failure')
            output_tensor = inputs['output']
            if output_tensor is not None:
                output_tensor.copy_(inputs['input_embeds'] * 7)
        return native.bind_resident_worker(client, rank, 'cpu', members, False,
            initialize_numeric, numeric, profiler.export_native_service(), collective)
    async def serve():
        session = native.NativeBusinessSession()
        service = native.export_resident_service(initialize, session.export_native_executor())
        try:
            await call_native(native.serve_compute_native_async, native.NativeCompletionPort,
                service=service, input_fd=0, output_fd=output,
                max_frame_bytes=native.DEFAULT_MAX_FRAME_BYTES)
            for client, params, rank in original:
                if params['mode'] == 'unknown':
                    # Directly observe the SAME original Registry after the
                    # transport observer goes away. This is not a release RPC
                    # rejected only by the service's sticky-Unknown gate.
                    try:
                        await call_native(client.finish_workspace_grants_async,
                            native.NativeCompletionPort,
                            capabilities=json.dumps(params['probe_caps'][rank]))
                    except (native.NativeBusy, native.NativeQuarantined) as error:
                        Path(params['probe']).write_text(json.dumps({'retained': True,
                            'type': type(error).__name__, 'message': str(error)}))
                    else:
                        Path(params['probe']).write_text(json.dumps({'retained': False}))
                        raise AssertionError('original Registry retired an Unknown frame')
        finally:
            os.close(output)
    asyncio.run(serve())


def start(config, tmp_path, mode, ranks, probe_caps=None):
    native = base.native
    if ranks > 1 and not hasattr(native, 'NativeCollectiveGroup'):
        pytest.skip('real TP2 Gloo requires matched torch-collective build; no fake group fallback')
    import socket
    with socket.socket() as available:
        available.bind(('127.0.0.1', 0))
        port = available.getsockname()[1]
    return native.start_resident_group(sys.executable,
        [['-u', str(Path(__file__).resolve()), '--worker'] for _ in range(ranks)],
        dict(socket=config['socket'], ranks=ranks, mode=mode,
             entered=str(tmp_path / 'entered'), release=str(tmp_path / 'release'),
             probe=str(tmp_path / 'registry-probe.json'), probe_caps=probe_caps),
        f'tcp://127.0.0.1:{port}', 8, native.DEFAULT_MAX_FRAME_BYTES)


@pytest.mark.parametrize('ranks', [1, 2])
@pytest.mark.parametrize('mode', ['ordinary', 'business_failure'])
@pytest.mark.parametrize('composite', [False, True])
def test_resident_original_registry_and_pipe_complete_then_retire(tmp_path, ranks, mode, composite):
    native_identity()
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('resident-real-host')
        group = start(config, tmp_path, mode, ranks)
        closed = False
        async def scenario():
            nonlocal closed
            executor = native.NativeBusinessSession().export_native_executor()
            def bindings(ids):
                return dict(page_size=4, canonical=ids, by_rank={str(rank): [n + rank * 100 for n in ids] for rank in range(ranks)})
            slots = bindings([1]) if composite else None
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu'] * ranks, 1024, 64, 0,
                executor=executor, slot_bindings=slots)
            if composite:
                from omni_flow.data_flow.client.forward.workspace import CompositeForwardWorkspace
                second = await PreparedForwardWorkspace.create_async((manager, request),
                    ['cpu'] * ranks, 1024, 64, 0, executor=executor, slot_bindings=bindings([3]))
                for original in (workspace, second):
                    await call_native(original._native.prepare_async, native.NativeCompletionPort,
                        capabilities=[], group=group, tp_size=ranks)
                slots = bindings([1, 3])
                workspace = CompositeForwardWorkspace((workspace, second), slots)
            else:
                await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                    capabilities=[], group=group, tp_size=ranks)
            forward_parameters = dict(parameters(), native_kv_slot_bindings=slots)
            if composite:
                with pytest.raises(native.NativeOperationFailed, match='slot binding changed'):
                    await call_native(workspace._native.forward_async, native.NativeCompletionPort,
                        values=values(0), output_spec=_spec((1, 4), torch.float32),
                        parameters=dict(forward_parameters, native_kv_slot_bindings=bindings([1, 3, 5])), group=group, tp_size=ranks)
            for step in range(2):
                source = values(step)
                if mode == 'business_failure':
                    with pytest.raises(native.NativeOperationFailed, match='actual numerical business failure'):
                        await call_native(workspace._native.forward_async, native.NativeCompletionPort,
                            values=source, output_spec=_spec((1, 4), torch.float32),
                            parameters=forward_parameters, group=group, tp_size=ranks)
                else:
                    result = await call_native(workspace._native.forward_async, native.NativeCompletionPort,
                        values=source, output_spec=_spec((1, 4), torch.float32),
                        parameters=forward_parameters, group=group, tp_size=ranks)
                    torch.testing.assert_close(result, source['input_embeds'] * 7)
                    del result
            # Actual CF provider -> DF consumer crosses two extension ABIs.
            # A byte-only V2 provider remains valid for its ordinary call path.
            statuses = await call_native(native.exchange_resident_control_async,
                native.NativeCompletionPort, group=group, command='profiler_control',
                arguments={'body': {'action': 'status'}})
            assert len(statuses) == ranks
            assert all(row['version'] == 1 and row['success'] and 'pid' in row['process'] for row in statuses)
            await workspace.close_async()
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
            await call_native(group.close_async, native.NativeCompletionPort)
            closed = True
        try:
            asyncio.run(asyncio.wait_for(scenario(), 60))
        finally:
            if not closed:
                asyncio.run(call_native(group.close_async, native.NativeCompletionPort))
        client.end_request_named('resident-real-host')


@pytest.mark.parametrize("composite", [False, True])
def test_resident_observer_cancel_does_not_bypass_actual_frame_or_parent_fence(tmp_path, composite):
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('resident-observer')
        group = start(config, tmp_path, 'cancel_observer', 1)
        async def scenario():
            executor = native.NativeBusinessSession().export_native_executor()
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu'], 1024, 64, 0,
                executor=executor)
            await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                capabilities=[], group=group, tp_size=1)
            retiring = workspace
            if composite:
                from omni_flow.data_flow.client.forward.workspace import CompositeForwardWorkspace
                retiring = await PreparedForwardWorkspace.create_async((manager, request),
                    ['cpu'], 1024, 64, 0, executor=executor)
                await call_native(retiring._native.prepare_async, native.NativeCompletionPort,
                    capabilities=[], group=group, tp_size=1)
                workspace = CompositeForwardWorkspace((workspace, retiring), None)
            operation = asyncio.create_task(call_native(workspace._native.forward_async,
                native.NativeCompletionPort, values=values(), output_spec=_spec((1, 4), torch.float32),
                parameters=parameters(), group=group, tp_size=1))
            deadline = time.monotonic() + 15
            while not (tmp_path / 'entered').exists():
                assert time.monotonic() < deadline
                assert not operation.done()
                await asyncio.sleep(.001)
            used = base.call(client, 'health')['tmp_used_bytes']
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await operation
            cleanup = asyncio.create_task(retiring.close_async())
            await asyncio.sleep(.02)
            assert not cleanup.done(), 'original allocation gate must await actual numerical return and receipt'
            assert base.call(client, 'health')['tmp_used_bytes'] == used > 0
            (tmp_path / 'release').touch()
            await asyncio.wait_for(cleanup, 15)
            await workspace.close_async()
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
        try:
            asyncio.run(asyncio.wait_for(scenario(), 45))
        finally:
            (tmp_path / 'release').touch()
            asyncio.run(call_native(group.close_async, native.NativeCompletionPort))
        client.end_request_named('resident-observer')


def test_resident_wrapped_unknown_retains_original_owner_after_observer_drop(tmp_path):
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('resident-unknown')
        workspace = asyncio.run(PreparedForwardWorkspace.create_async((manager, request),
            ['cpu'], 1024, 64, 0,
            executor=native.NativeBusinessSession().export_native_executor()))
        group = start(config, tmp_path, 'unknown', 1, probe_caps=workspace.peer_caps)
        async def scenario():
            nonlocal workspace
            await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                capabilities=[], group=group, tp_size=1)
            used = base.call(client, 'health')['tmp_used_bytes']
            with pytest.raises(native.NativeQuarantined, match='unconfirmed|wrapper'):
                await call_native(workspace._native.forward_async, native.NativeCompletionPort,
                    values=values(), output_spec=_spec((1, 4), torch.float32),
                    parameters=parameters(), group=group, tp_size=1)
            # Check the actual child Registry finish, not merely parent SDK
            # error handling. The same current frame remains sticky Unknown.
            with pytest.raises(native.NativeQuarantined):
                await call_native(native.exchange_resident_control_async,
                    native.NativeCompletionPort, group=group, command='release_native_kv',
                    arguments={'capabilities': []})
            with pytest.raises(native.NativeQuarantined):
                await call_native(native.shutdown_resident_group_async,
                    native.NativeCompletionPort, group=group)
            assert group.is_alive(), 'Unknown shutdown must retain the original group instead of reporting EOF as drain'
            del workspace
            with pytest.raises(native.NativeQuarantined):
                await manager.release_tmp_cache_async(request)
            assert base.call(client, 'health')['tmp_used_bytes'] == used > 0
        try:
            asyncio.run(asyncio.wait_for(scenario(), 30))
        finally:
            # EOF/reaping is only process isolation. No end_request, forcefree
            # or successful MM ACK is manufactured for retained Unknown.
            asyncio.run(call_native(group.isolate_async, native.NativeCompletionPort))
        assert json.loads((tmp_path / 'registry-probe.json').read_text())['retained'] is True
        assert base.call(client, 'health')['tmp_used_bytes'] > 0


def test_byte_only_provider_is_rejected_before_native_worker_accepts_descriptors():
    from omni_flow.control_flow import native as control_native
    native = base.native
    profiler = control_native().NativeProcessProfiler()
    async def scenario():
        with pytest.raises(RuntimeError, match='lacks framed-v1'):
            await call_native(native.serve_compute_native_async, native.NativeCompletionPort,
                service=profiler.export_native_service(), input_fd=-1, output_fd=-1,
                max_frame_bytes=native.DEFAULT_MAX_FRAME_BYTES)
        assert not profiler.worker_started
    asyncio.run(scenario())




def test_resident_parent_request_path_does_not_encode_or_decode_python_json(tmp_path, monkeypatch):
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('resident-no-python-json')
        group = start(config, tmp_path, 'ordinary', 1)
        async def scenario():
            workspace = await PreparedForwardWorkspace.create_async((manager, request), ['cpu'],
                1024, 64, 0, executor=native.NativeBusinessSession().export_native_executor())
            with monkeypatch.context() as patch:
                def forbidden(*args, **kwargs):
                    raise AssertionError('default resident request path called Python JSON')
                patch.setattr(json, 'dumps', forbidden)
                patch.setattr(json, 'loads', forbidden)
                await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                    capabilities=[], group=group, tp_size=1)
                source = values()
                result = await call_native(workspace._native.forward_async, native.NativeCompletionPort,
                    values=source, output_spec=_spec((1, 4), torch.float32), parameters=parameters(),
                    group=group, tp_size=1)
                torch.testing.assert_close(result, source['input_embeds'] * 7)
                del result
                await workspace.close_async()
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
        try:
            asyncio.run(asyncio.wait_for(scenario(), 30))
        finally:
            asyncio.run(call_native(group.close_async, native.NativeCompletionPort))
        client.end_request_named('resident-no-python-json')


@pytest.mark.parametrize('ranks', [1, 2])
def test_resident_shutdown_seals_original_registry_drains_and_reuses_receipt(tmp_path, ranks):
    native_identity()
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('resident-sealed-shutdown')
        group = start(config, tmp_path, 'ordinary', ranks)
        closed = False
        async def scenario():
            nonlocal closed
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu'] * ranks, 1024, 64, 0,
                executor=native.NativeBusinessSession().export_native_executor())
            await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                capabilities=[], group=group, tp_size=ranks)
            async def shutdown_frame():
                return await call_native(native.exchange_resident_control_async,
                    native.NativeCompletionPort, group=group, command='shutdown', arguments={})
            first, second = await asyncio.gather(shutdown_frame(), shutdown_frame())
            assert first == second == [None] * ranks
            # The actual child original Registry has already retired its real
            # imports. It must never reopen when another prepare arrives on
            # the same still-live original process transport.
            with pytest.raises(native.NativeOperationFailed, match='sealed'):
                await call_native(workspace._native.prepare_async, native.NativeCompletionPort,
                    capabilities=[], group=group, tp_size=ranks)
            await workspace.close_async()
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
            await call_native(native.shutdown_resident_group_async,
                native.NativeCompletionPort, group=group)
            closed = True
        try:
            asyncio.run(asyncio.wait_for(scenario(), 60))
        finally:
            if not closed:
                asyncio.run(call_native(group.close_async, native.NativeCompletionPort))
        client.end_request_named('resident-sealed-shutdown')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    assert args.worker
    worker()
