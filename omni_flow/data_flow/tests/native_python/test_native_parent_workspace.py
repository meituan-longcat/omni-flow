"""Parent workspace transactions over actual native MM, RPC and receipts.

Only fixed tensor computations are Python. The worker fixture drives the
production native ingress/endpoint/FIFO/sender; it never fabricates a reply or
MM completion. Deliberate Unknown cases retain their original owner until this
private fixture process exits, which is isolation, not successful retirement.
"""
import asyncio
import gc
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import zmq

import test_native_client as base
from test_native_prepared_outputs import configure
from omni_flow.data_flow.client.resources import DataFlowV2Resources, _spec
from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
from sglang.srt.integration.rpc import RpcExecutionScope


def native_identity():
    native = base.native
    assert native is not None
    path = Path(native.__file__).resolve(strict=True)
    expected = os.environ.get('OMNI_FLOW_NATIVE_LIBRARY')
    if expected:
        assert path == Path(expected).resolve(strict=True)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class OriginalWorker:
    """Test driver around original native owners, not a second request owner."""
    def __init__(self, socket_path, address, numerical, *, initialize=None):
        self.socket_path, self.address = socket_path, address
        self.numerical, self.initialize = numerical, initialize
        self.stop, self.started = threading.Event(), threading.Event()
        self.errors, self.seen = [], []
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        assert self.started.wait(15), 'native worker startup timed out'
        if self.errors:
            raise self.errors[0]

    def run(self):
        native_identity()
        native = base.native
        context = zmq.Context()
        socket = context.socket(zmq.DEALER)
        client = None
        try:
            socket.setsockopt(zmq.IDENTITY, (0).to_bytes(8, 'little'))
            socket.connect(self.address)
            # Original actor's startup registration, not a request/reply ACK.
            socket.send(b'omni-native-rpc-ready-v1')
            transport = bind_scheduler_socket(socket, duplex=True)
            loop = native.NativeAsyncLoop()
            queue = native.NativeRpcCompletions([0], 0)
            client = native.Client(self.socket_path)
            def initialize(layout, slots, actual_device):
                assert actual_device == 'cpu'
                if self.initialize is not None:
                    self.initialize(layout, slots, actual_device)
                return None, None
            prepare, forward = native.bind_external_worker_endpoints(
                client, 0, 'cpu', False, initialize, self.numerical,
                RpcExecutionScope.STAGE_LOCAL)
            release = native.bind_external_release_endpoints(
                client, 0, RpcExecutionScope.STAGE_LOCAL)[1]
            scheduler = SimpleNamespace(external_workspace_prepare=prepare,
                external_forward=forward, external_workspace_release=release)
            for method, operation in (
                ('external_workspace_prepare', 'external.workspace.prepare/v1'),
                ('external_forward', 'external.forward/v1'),
                ('external_workspace_release', 'external.workspace.release/v1')):
                queue.declare_native_endpoint(method, operation)
            queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
            queue.bind_sender(transport.sender_service(), loop)
            ingress = native.NativeSchedulerRpcIngress([0], 0, transport,
                stage_local=True)
            self.started.set()
            while not self.stop.is_set() or queue.pending:
                for request in ingress.drain(16):
                    self.seen.append(request.method)
                    assert queue.dispatch_native(scheduler, request) is True
                queue.deliver_ready_owned()
                loop.wait_for_progress(timeout_ms=1)
            assert queue.retained_admission_counts() == (0, 0)
            queue.close()
            loop.close()
            transport.close()
        except BaseException as error:
            self.errors.append(error)
            self.started.set()
        finally:
            if client is not None:
                client.close()
            socket.close(linger=0)
            context.term()

    def close(self):
        self.stop.set()
        self.thread.join(20)
        assert not self.thread.is_alive(), 'original worker still has pending receipts'
        assert not self.errors, self.errors


def manager_for(client):
    return DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
        model='native-parent-workspace', revision='v1')


def parameters():
    return dict(forward_mode='decode', seq_lens=[1], extend_seq_lens=[1],
        extend_prefix_lens=[0], req_pool_indices=[0], capture_hidden_mode='all',
        rid='parent-numerical', output_rank=0, native_kv_retained=True,
        native_kv_slot_bindings=None)


def values(step=0):
    source = torch.arange(8, dtype=torch.float32)[::2].unsqueeze(0)
    source.add_(step)
    return dict(input_ids=torch.tensor([step], dtype=torch.int64),
        slot_ids=torch.tensor([0], dtype=torch.int64), extras={},
        input_embeds=source,
        prefix_slot_ids=None)


@pytest.mark.parametrize('mode', ['ordinary', 'cancel_observer', 'cancel_close', 'drop_projection'])
def test_parent_transaction_uses_original_transport_and_resource_anchor(tmp_path, mode):
    native_identity()
    native = base.native
    entered, proceed = threading.Event(), threading.Event()
    def numerical(inputs, prepared, scope):
        if mode in ('cancel_observer', 'cancel_close'):
            entered.set()
            assert proceed.wait(10), 'fixture did not release actual numerical operation'
        inputs['output'].copy_(inputs['input_embeds'] * 3)
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('native-parent')
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        address = f'ipc://{tmp_path}/parent.sock'
        socket.bind(address)
        worker = OriginalWorker(config['socket'], address, numerical)
        rpc = NativeRpcSocket(native, socket, peer_ready_timeout_ms=10_000)
        transport_closed = False
        async def scenario():
            nonlocal transport_closed
            executor = native.NativeBusinessSession().export_native_executor()
            workspace = await PreparedForwardWorkspace.create_async(
                (manager, request), ['cpu'], 1024, 64, 0, executor=executor)
            transport = dict(rpc=rpc._actor, participants=[0], tp_size=1)
            await call_native(workspace._native.prepare_async,
                native.NativeCompletionPort, capabilities=[], **transport)
            retained = base.call(client, 'health')['tmp_used_bytes']
            for step in range(2 if mode == 'ordinary' else 1):
                source = values(step)
                operation = asyncio.create_task(call_native(workspace._native.forward_async,
                    native.NativeCompletionPort, values=source,
                    output_spec=_spec((1, 4), torch.float32), parameters=parameters(), **transport))
                if mode in ('cancel_observer', 'cancel_close'):
                    deadline = time.monotonic() + 10
                    while not entered.is_set():
                        assert time.monotonic() < deadline
                        await asyncio.sleep(.001)
                    observer = operation if mode == 'cancel_observer' else asyncio.create_task(workspace.close_async())
                    # close is accepted behind the SAME original allocation
                    # gate while its real numerical operation is still active.
                    await asyncio.sleep(.01)
                    assert not observer.done()
                    observer.cancel()
                    await asyncio.sleep(.01)
                    # Cancellation detaches this Python observer. The original
                    # native owner must still retain and drain its actual IO.
                    with pytest.raises(asyncio.CancelledError):
                        await observer
                    retirement = asyncio.create_task(workspace.close_async())
                    await asyncio.sleep(.01)
                    assert not retirement.done(), 'owner retired before its physical numerical fence'
                    assert base.call(client, 'health')['tmp_used_bytes'] == retained
                    proceed.set()
                    if mode == 'cancel_close':
                        actual = await operation
                        torch.testing.assert_close(actual, source['input_embeds'] * 3)
                        del actual
                    await retirement
                else:
                    actual = await operation
                    torch.testing.assert_close(actual, source['input_embeds'] * 3)
                    del actual
                assert base.call(client, 'health')['tmp_used_bytes'] == (0 if mode in ('cancel_observer', 'cancel_close') else retained)
            if mode == 'drop_projection':
                del workspace
                gc.collect()
                # Same canonical ResourceEntryCell still owns remote release
                # and original transfer/grant, despite loss of the SDK view.
                await manager.release_tmp_cache_async(request)
            else:
                await call_native(workspace._native.release_async,
                    native.NativeCompletionPort, **transport)
                await workspace.close_async()
                await manager.release_tmp_cache_async(request)
            await manager.release_tmp_cache_async(request)
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
            await rpc.close_async()
            transport_closed = True
        try:
            asyncio.run(asyncio.wait_for(scenario(), 30))
            assert worker.seen.count('external_workspace_prepare') == 1
            assert worker.seen.count('external_workspace_release') == 1
        finally:
            proceed.set()
            if not transport_closed:
                # Reconcile the original actor, even after a correctness
                # assertion. Unknown close is propagated, never force-ACKed.
                asyncio.run(rpc.close_async())
            worker.close()
            context.term()
        client.end_request_named('native-parent')


def test_prepare_failure_preserves_primary_and_actual_parent_retirement_failure(tmp_path):
    native = base.native
    assert native is not None
    def numerical(inputs, prepared, scope):
        pytest.fail('failed parameter admission must not reach actual computation')
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('native-parent-prepare-failure')
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        address = f'ipc://{tmp_path}/prepare-failure.sock'
        socket.bind(address)
        worker = OriginalWorker(config['socket'], address, numerical)
        rpc = NativeRpcSocket(native, socket, peer_ready_timeout_ms=10_000)
        transport_closed = False
        async def scenario():
            nonlocal transport_closed
            from omni_flow.data_flow.client.forward.external import grant_tensor
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu'], 1024, 64, 0,
                executor=native.NativeBusinessSession().export_native_executor())
            alias = grant_tensor(workspace.owners['cpu'].grant, 0, _spec((8,), torch.int64))
            transport = dict(rpc=rpc._actor, participants=[0], tp_size=1)
            with pytest.raises(BaseExceptionGroup) as caught:
                await call_native(workspace._native.prepare_async,
                    native.NativeCompletionPort, capabilities={}, **transport)
            def messages(error):
                return [str(error), *(message for child in getattr(error, 'exceptions', ())
                    for message in messages(child))]
            diagnostic = '\n'.join(messages(caught.value))
            assert 'KV capabilities must be array' in diagnostic
            assert 'views' in diagnostic
            assert base.call(client, 'health')['tmp_used_bytes'] > 0
            del alias
            # Remote rollback was already physically confirmed. A retry closes
            # the same local owner and MUST NOT replay another remote release.
            await workspace.close_async()
            await manager.release_tmp_cache_async(request)
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
            await rpc.close_async()
            transport_closed = True
        try:
            asyncio.run(asyncio.wait_for(scenario(), 30))
            assert worker.seen == ['external_workspace_prepare', 'external_workspace_release']
        finally:
            if not transport_closed:
                asyncio.run(rpc.close_async())
            worker.close()
            context.term()
        client.end_request_named('native-parent-prepare-failure')


def test_original_resource_admission_serializes_prepare_against_close():
    native = base.native
    assert native is not None
    with base.kv_fixture(configure=configure) as (client, config):
        manager, holder = manager_for(client), manager_for(client)
        request = client.begin_request('parent-waiting')
        holding = client.begin_request('parent-capacity-holder')
        unrelated = client.begin_request('parent-unrelated')
        capacity = next(pool for pool in config['pools'] if pool['name'] == 'prepared_outputs')
        async def scenario():
            tensors = await holder.create_outputs_async([dict(param_name='full-pool',
                req_id=holding, shape=(capacity['slots'] * capacity['page_bytes'],),
                dtype=torch.uint8, device='cpu')])
            executor = native.NativeBusinessSession().export_native_executor()
            pending = asyncio.create_task(PreparedForwardWorkspace.create_async(
                (manager, request), ['cpu'], 64, 0, 0, executor=executor))
            try:
                deadline = time.monotonic() + 10
                while not base.call(client, 'health')['allocation_scheduler']['statuses'].get('waiting_capacity'):
                    assert not pending.done(), 'actual workspace admission failed before capacity wait'
                    assert time.monotonic() < deadline
                    await asyncio.sleep(.001)
                with pytest.raises(native.NativeBusy, match='preparation'):
                    await manager.release_tmp_cache_async(request)
                # Admission is scoped to the exact original request, not an
                # unrelated manager-wide Python/global serialization gate.
                await manager.release_tmp_cache_async(unrelated)
                with pytest.raises(native.NativeBusy, match='preparation'):
                    await manager.close_resources_async()
                assert not pending.done()
            finally:
                tensors.clear()
                await holder.release_tmp_cache_async(holding)
            workspace = await asyncio.wait_for(pending, 10)
            assert base.call(client, 'health')['tmp_used_bytes'] > 0
            # The accepted prepare can finish/mount after close has sealed new
            # admission. The same original root closes it on retry.
            with pytest.raises(RuntimeError):
                await PreparedForwardWorkspace.create_async((manager, request), ['cpu'],
                    64, 0, 0, executor=executor)
            await manager.close_resources_async()
            assert workspace.owners['cpu'].grant.closed
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
        asyncio.run(asyncio.wait_for(scenario(), 30))
        for name in ('parent-waiting', 'parent-capacity-holder', 'parent-unrelated'):
            client.end_request_named(name)


def test_wrapped_unknown_during_capture_retains_original_resource_root():
    """Typed classification negative; not an injected MM producer-loss proof."""
    native = base.native
    assert native is not None
    class UnknownDevice(torch.Tensor):
        @property
        def device(self):
            raise ValueError('tensor adapter original wrapper') from native.NativeQuarantined(
                'original typed completion remains unconfirmed')
    def errors(error, seen=None):
        if seen is None:
            seen = set()
        if id(error) in seen:
            return
        seen.add(id(error))
        yield error
        for child in getattr(error, 'exceptions', ()):
            yield from errors(child, seen)
        for child in (error.__cause__, error.__context__):
            if child is not None:
                yield from errors(child, seen)
    with base.kv_fixture(configure=configure) as (client, config):
        manager = manager_for(client)
        request = client.begin_request('parent-capture-unknown')
        async def scenario():
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu'], 1024, 0, 0,
                executor=native.NativeBusinessSession().export_native_executor())
            retained = base.call(client, 'health')['tmp_used_bytes']
            source = torch.arange(4).as_subclass(UnknownDevice)
            with pytest.raises(BaseException) as caught:
                await workspace.pack_async({'value': source}, None, None)
            graph = list(errors(caught.value))
            assert any(isinstance(error, native.NativeQuarantined) for error in graph)
            assert any('tensor adapter original wrapper' in str(error) for error in graph)
            with pytest.raises(native.NativeQuarantined):
                await manager.release_tmp_cache_async(request)
            assert base.call(client, 'health')['tmp_used_bytes'] == retained > 0
            del workspace
            gc.collect()
            with pytest.raises(native.NativeQuarantined):
                await manager.release_tmp_cache_async(request)
            assert base.call(client, 'health')['tmp_used_bytes'] == retained
            # Deliberately no end_request/ACK/force-free. The disposable daemon
            # exits with this original Unknown owner; this is not normal drain.
        asyncio.run(asyncio.wait_for(scenario(), 20))


def test_original_resource_batch_admission_covers_later_arenas_after_close_seals():
    """Real second-arena capacity wait; third allocation continues accepted batch.

    No hook pauses an artificial Rust boundary. The original allocator blocks
    the second arena while the first is already imported, then real close seals
    new admission. A per-arena guard would reject the third arena as Stopping.
    """
    native_identity()
    native = base.native
    with base.kv_fixture(configure=configure) as (client, config):
        manager, holder = manager_for(client), manager_for(client)
        request = client.begin_request('parent-batch-admission')
        holding = client.begin_request('parent-batch-capacity-holder')
        capacity = next(pool for pool in config['pools'] if pool['name'] == 'prepared_outputs')
        page_bytes = capacity['page_bytes']
        async def scenario():
            tensors = await holder.create_outputs_async([dict(param_name='all-but-first-arena',
                req_id=holding, shape=((capacity['slots'] - 1) * page_bytes,),
                dtype=torch.uint8, device='cpu')])
            baseline = base.call(client, 'health')['tmp_used_bytes']
            layouts = [dict(names=[f'arena-{index}'], specs=[dict(shape=[page_bytes],
                dtype='u8')], device='cpu', participants=1) for index in range(3)]
            pending = asyncio.create_task(call_native(manager._resources.prepare_external_workspaces_async,
                native.NativeCompletionPort, request=request, layouts_json=json.dumps(layouts)))
            try:
                deadline = time.monotonic() + 10
                while not base.call(client, 'health')['allocation_scheduler']['statuses'].get('waiting_capacity'):
                    assert not pending.done(), 'batch must reach real second-arena capacity wait'
                    assert time.monotonic() < deadline
                    await asyncio.sleep(.001)
                # Actual first arena is allocated/imported; second cannot fit.
                assert base.call(client, 'health')['tmp_used_bytes'] > baseline
                with pytest.raises(native.NativeBusy, match='preparation'):
                    await manager.release_tmp_cache_async(request)
                with pytest.raises(native.NativeBusy, match='preparation'):
                    await manager.close_resources_async()
                assert not pending.done()
            finally:
                tensors.clear()
                await holder.release_tmp_cache_async(holding)
            arenas = await asyncio.wait_for(pending, 10)
            assert len(arenas) == 3, 'all originally accepted arenas must finish after close seals admission'
            assert all(not arena.grant.closed for arena in arenas)
            actual = []
            for index, arena in enumerate(arenas):
                view = torch.utils.dlpack.from_dlpack(arena.grant.dlpack(0,
                    json.dumps(dict(shape=[page_bytes], dtype='u8'))))
                view.fill_(index + 1)
                actual.append(view)
            assert [view[0].item() for view in actual] == [1, 2, 3]
            actual.clear()
            del view
            await manager.close_resources_async()
            assert all(arena.grant.closed for arena in arenas)
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
        asyncio.run(asyncio.wait_for(scenario(), 30))
        for name in ('parent-batch-admission', 'parent-batch-capacity-holder'):
            client.end_request_named(name)
