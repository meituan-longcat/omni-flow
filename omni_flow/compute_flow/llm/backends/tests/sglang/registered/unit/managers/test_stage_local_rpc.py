"""Stage RPC uses real Gloo stage groups and the native routed ZMQ owner.

The default fixture routes RequestCache endpoints to a stub preparation adapter.
Native MM tests reuse the same peer with an explicit resource configuration.
Neither path runs model forward or establishes PP GPU accuracy.
"""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ADAPTER = 'omni_flow.compute_flow.llm.backends.sglang.async_rpc:NATIVE_ASYNC_RPC_ADAPTER'


def _wait_for_stage_peers(peers, started, timeout=120):
    """Bound fixture startup separately from production request/ACK deadlines."""
    begin = time.monotonic()
    deadline = begin + timeout
    while not all(event.is_set() for event in started):
        assert all(peer.is_alive() for peer in peers), [peer.exitcode for peer in peers]
        assert time.monotonic() < deadline, 'stage peer startup did not finish'
        time.sleep(.02)
    return time.monotonic() - begin


def _stage_peer(rank, rendezvous, endpoint, directory, stop, ack_release, started=None):
    import datetime
    import torch
    import torch.distributed as dist
    from sglang.srt.integration.rpc import (
        dispatch_rpc, resolve_async_rpc_adapter, send_rpc_response, stage_local_rpc,
    )
    from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
    from sglang.srt.managers.scheduler_components import request_receiver as receiver_module
    from sglang.srt.integration.request_runtime import initialize_scheduler_bridge, poll_request_bridge, close_scheduler_bridges

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank,
                            world_size=4, timeout=datetime.timedelta(seconds=60))
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    stage, local = divmod(rank, 2)

    from sglang.srt.distributed.parallel_state import GroupCoordinator
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = 2
    group.ranks = [stage * 2, stage * 2 + 1]
    group.rank = rank
    group.rank_in_group = local
    group.cpu_group = groups[stage]
    group.device_group = None
    def _all_gather_object(value):
        values = [None, None]
        dist.all_gather_object(values, value, group=group.cpu_group)
        return values
    group.all_gather_object = _all_gather_object
    parallel = SimpleNamespace(tp_size=2, tp_rank=local, pp_rank=stage, tp_group=group,
        attn_dp_enabled=True, attn_dp_rank=local, num_dp_ranks=2)
    receiver_module.get_parallel = lambda: parallel
    import sglang.srt.runtime_context as runtime_context
    runtime_context.get_parallel = lambda: parallel
    args = SimpleNamespace(async_rpc_adapter=ADAPTER, pp_size=2, dp_size=1, nnodes=1)
    adapter = resolve_async_rpc_adapter(args)
    channels = SchedulerIpcChannels.create(
        port_args=SimpleNamespace(rpc_ipc_name=endpoint,
            scheduler_input_ipc_name=f'ipc://{directory}/input',
            tokenizer_ipc_name=f'ipc://{directory}/tokenizer',
            detokenizer_ipc_name=f'ipc://{directory}/detokenizer'),
        is_rank_zero=rank == 0, skip_tokenizer_init=True, metrics_enabled=False,
        enable_scripted_runtime=False, rpc_stage=stage if local == 0 else None,
        native_transport_factory=adapter.bind_transport_socket)
    events = []

    class Scheduler:
        @stage_local_rpc
        async def work(self, label, fail_stage=-1):
            start = self.steps
            if label == "shutdown":
                Path(directory, f"shutdown-started-{rank}").write_text("accepted")
            async def preparation():
                await asyncio.sleep(.05 if stage == 0 else .3)
                if label != 'shutdown':
                    # First Gloo polling may exceed a fixed sleep on a cold
                    # process. Require real scheduler progress, bounded so a
                    # blocking bridge still fails instead of deadlocking.
                    async with asyncio.timeout(5):
                        while self.steps == start:
                            await asyncio.sleep(.002)
                return rank
            if label == 'prepared_receipt':
                import omni_flow_data_flow_v2_native as native
                from omni_flow.utils.native_runtime.asyncio import call_native
                # Both callbacks run on the original owner. Readiness must
                # await that receipt without blocking its own event loop.
                original = self.rpc_bridge.loop.submit(preparation())
                assert await call_native(original.wait_async, native.NativeCompletionPort) == rank
            else:
                await preparation()
            events.append(dict(label=label, rank=rank, progressed=self.steps > start))
            if label == 'ack_gap':
                Path(directory, f'ack-gap-done-{rank}').write_text('physically complete')
                if stage == 1:
                    deadline = time.monotonic() + 10
                    while not ack_release.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(.005)
            if stage == fail_stage:
                raise ValueError(f'physical failure {label}')
            if label == 'invalid_result' and rank == 1:
                class UnserializableReply:
                    def __reduce__(self):
                        raise ValueError("pickle rejected injected reply")
                # Deterministic serialization failure across Python versions.
                # Only this TP peer fails; all physical replies still drain.
                return UnserializableReply()
            return {'rank': rank, 'label': label}
        def unscoped(self):
            raise AssertionError('unscoped binding must never execute')
    scheduler = Scheduler()
    scheduler.steps = 0
    scheduler.server_args = args
    scheduler._async_rpc_adapter = adapter
    scheduler.tp_group = group
    scheduler.pp_group = SimpleNamespace(world_size=2, rank_in_group=stage)
    scheduler.ipc_channels = channels
    scheduler.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(request_cache=None))
    # Any WORLD access is a protocol regression, even if a test happens to
    # advance all stages in the same order.
    class ForbiddenWorld:
        def __getattr__(self, name):
            raise AssertionError(f'cross-stage collective forbidden: {name}')
    scheduler.world_group = ForbiddenWorld()
    initialize_scheduler_bridge(scheduler)
    adapter.bind_response_sender(scheduler)
    native_rpc_ingress = adapter.bind_ingress(scheduler)
    receiver = receiver_module.SchedulerRequestReceiver(
        recv_from_tokenizer=None, recv_from_rpc=channels.recv_from_rpc,
        recv_skipper=None, input_blocker=None, mm_receiver=None, server_args=args,
        model_config=SimpleNamespace(is_multimodal=False), max_recv_per_poll=8,
        request_retirer=None, rust_server_mode=False,
        get_last_batch=lambda: None, stage_rpc=True,
        native_rpc_ingress=native_rpc_ingress)
    # Test setup readiness is distinct from the native request/ACK deadline.
    if started is not None:
        started.set()
    try:
        while True:
            flag = torch.tensor([int(stop.is_set())])
            dist.broadcast(flag, src=stage * 2, group=group.cpu_group)
            if flag.item():
                break
            for request in receiver._recv_scoped_rpcs():
                output = dispatch_rpc(scheduler, request, pp_size=2)
                if output is not None and channels.recv_from_rpc is not None:
                    if isinstance(request, adapter.native_request_type):
                        request.send_response(channels.recv_from_rpc, output.success, output.message, output.stage_results)
                    else:
                        send_rpc_response(channels.recv_from_rpc, request, output)
            poll_request_bridge(scheduler)
            scheduler.steps += 1
            time.sleep(.002)
        close_scheduler_bridges(scheduler)
        assert not scheduler.rpc_bridge
        Path(directory, f'rank-{rank}.json').write_text(json.dumps(events))
    finally:
        dist.destroy_process_group()


def test_pp2_tp2_native_stage_replies_delay_failure_and_cancel(tmp_path):
    import multiprocessing as mp
    import socket
    import zmq
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import NATIVE_ASYNC_RPC_ADAPTER

    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        endpoint = f'tcp://127.0.0.1:{reservation.getsockname()[1]}'
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.bind(endpoint)
    engine = SimpleNamespace(send_to_rpc=socket, _native_rpc_participants=(0, 1),
                             server_args=SimpleNamespace(tp_size=2))
    NATIVE_ASYNC_RPC_ADAPTER.install_engine_rpc(engine)
    spawn = mp.get_context('spawn')
    stop = spawn.Event()
    ack_release = spawn.Event()
    started = [spawn.Event() for _ in range(4)]
    peers = [spawn.Process(target=_stage_peer, args=(rank, str(tmp_path/'gloo'), endpoint,
                str(tmp_path), stop, ack_release, started[rank])) for rank in range(4)]
    for peer in peers:
        peer.start()
    async def scenario():
        values = await asyncio.wait_for(NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'ok'}), 60)
        assert [(row.stage, row.tp_results) for row in values] == [
            (stage, tuple({'rank': stage * 2 + local, 'label': 'ok'} for local in range(2)))
            for stage in range(2)]
        values = await asyncio.wait_for(NATIVE_ASYNC_RPC_ADAPTER.exchange(
            engine, 'work', {'label': 'prepared_receipt'}), 10)
        assert [(row.stage, row.tp_results) for row in values] == [
            (stage, tuple({'rank': stage * 2 + local, 'label': 'prepared_receipt'}
                          for local in range(2))) for stage in range(2)]
        started = time.monotonic()
        with pytest.raises(RuntimeError, match='physical failure failed'):
            await NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'failed', 'fail_stage': 0})
        assert time.monotonic() - started >= .25  # Failure is not an early ACK.
        with pytest.raises(RuntimeError, match='pickle'):
            await NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'invalid_result'})
        task = asyncio.create_task(NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'cancelled'}))
        await asyncio.sleep(.08)
        task.cancel()
        await asyncio.sleep(.05)
        assert not task.done()  # Observer cancellation cannot abandon stage 1.
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(RuntimeError, match='stage-local execution'):
            await NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'unscoped', {})
        missing = asyncio.create_task(NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'ack_gap'}))
        async with asyncio.timeout(10):
            while not all((tmp_path/f'ack-gap-done-{rank}').exists() for rank in range(4)):
                await asyncio.sleep(.002)
        await asyncio.sleep(.05)
        assert not missing.done()  # Callback completion is not a received ACK.
        missing.cancel()
        await asyncio.sleep(.05)
        assert not missing.done()  # Lost ACK cannot be turned into cancellation success.
        ack_release.set()
        with pytest.raises(asyncio.CancelledError):
            await missing
        final = asyncio.create_task(NATIVE_ASYNC_RPC_ADAPTER.exchange(engine, 'work', {'label': 'shutdown'}))
        async with asyncio.timeout(10):
            while not all((tmp_path/f'shutdown-started-{rank}').exists() for rank in range(4)):
                await asyncio.sleep(.002)
        assert not final.done()
        stop.set()
        await final
    try:
        print(json.dumps({'stage_peer_startup_seconds': _wait_for_stage_peers(peers, started)}))
        asyncio.run(scenario())
        engine._native_rpc_transport.close()
        stop.set()
        for peer in peers:
            peer.join(30)
            assert peer.exitcode == 0
        rows = [json.loads((tmp_path/f'rank-{rank}.json').read_text()) for rank in range(4)]
        assert all([event['label'] for event in events] == ['ok', 'prepared_receipt', 'failed', 'invalid_result', 'cancelled', 'ack_gap', 'shutdown'] for events in rows)
        assert all(event['progressed'] for events in rows for event in events if event['label'] != 'shutdown')
    finally:
        ack_release.set()
        stop.set()
        for peer in peers:
            if peer.is_alive():
                peer.terminate()
            peer.join(10)
        # Successful path already closed the native actor. Never close a
        # Python socket underneath accepted unconfirmed native IO on failure.
        if socket.closed:
            context.term()


def test_adapter_binding_and_actual_method_scope():
    from sglang.srt.integration.rpc import resolve_async_rpc_adapter, dispatch_rpc, stage_local_rpc
    assert resolve_async_rpc_adapter(SimpleNamespace()) is None
    assert resolve_async_rpc_adapter(SimpleNamespace(async_rpc_adapter=ADAPTER,
        dp_size=2, attn_dp_size=1, _resolved_overrides=[('parallel_resolution',
            {'dp_size': 1, 'attn_dp_size': 2})])) is not None
    for dimensions in ({'pp_size': 2, 'nnodes': 2}, {'pp_size': 2, 'dp_size': 2}, {'disaggregation_mode': 'prefill'}):
        with pytest.raises(ValueError):
            resolve_async_rpc_adapter(SimpleNamespace(async_rpc_adapter=ADAPTER, **dimensions))
    with pytest.raises(TypeError):
        stage_local_rpc(lambda: None)
    class Base:
        @stage_local_rpc
        async def scoped(self): pass
    class Inherited(Base): pass
    scheduler = Inherited()
    scheduler._async_rpc_adapter = resolve_async_rpc_adapter(SimpleNamespace(async_rpc_adapter=ADAPTER))
    scheduler.tp_group = SimpleNamespace(world_size=1)
    submitted = []
    scheduler.rpc_bridge = SimpleNamespace(submit=lambda req, cb: submitted.append(cb))
    from sglang.srt.managers.io_struct import RpcReqInput
    req = RpcReqInput(method='scoped', rpc_stage_local=True, rpc_correlation=b'12345678')
    assert dispatch_rpc(scheduler, req, pp_size=2) is None
    assert submitted == [scheduler.scoped]
    async def override(): pass
    scheduler.scoped = override
    result = dispatch_rpc(scheduler, req, pp_size=2)
    assert not result.success and len(submitted) == 1


def test_stage_ingress_is_not_relayed_to_next_stage():
    import ast
    source = Path(__file__).resolve().parents[9] / 'sglang/python/sglang/srt/managers/scheduler.py'
    method = next(node for node in ast.walk(ast.parse(source.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == 'ingest_requests')
    method.decorator_list = []
    namespace = dict(List=list, time=time, get_parallel=lambda: SimpleNamespace(pp_rank=1))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), 'exec'), namespace)
    from sglang.srt.managers.io_struct import RpcReqInput
    local = RpcReqInput(method='endpoint', rpc_stage_local=True, rpc_correlation=b'12345678')
    ordinary = object()
    calls = []
    scheduler = SimpleNamespace(_deferred_input_requests=[],
        uocr_runtime=None,
        pause_state=SimpleNamespace(
            holds_inputs=lambda: False,
            take_inputs=lambda reqs, stop_at_pause=False: reqs,
        ),
        request_receiver=SimpleNamespace(recv_requests=lambda **_: [ordinary, local]),
        metrics_reporter=SimpleNamespace(record_scheduler_active=lambda _: None),
        process_input_requests=lambda reqs: calls.append(('dispatch', reqs)))
    namespace['ingest_requests'](scheduler, relay=lambda reqs: calls.append(('relay', reqs)))
    assert calls == [('relay', [ordinary]), ('dispatch', [ordinary, local])]


def test_engine_adapter_failure_closes_socket_and_false_binding_is_still_explicit(tmp_path, monkeypatch):
    import ast
    import sys
    import types
    import zmq
    from sglang.srt.integration.rpc import AsyncRpcAdapter
    from sglang.srt.utils.network import get_zmq_socket
    source = Path(__file__).resolve().parents[9] / 'sglang/python/sglang/srt/entrypoints/engine.py'
    methods = [node for node in ast.walk(ast.parse(source.read_text()))
               if isinstance(node, ast.FunctionDef)
               and node.name in ('_init_rpc_socket', '_close_rpc_socket')]
    assert len(methods) == 2
    namespace = dict(zmq=zmq, get_zmq_socket=get_zmq_socket,
                     get_parallel=lambda: SimpleNamespace(node_rank=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(source), 'exec'), namespace)
    class FailedAdapter(AsyncRpcAdapter):
        native_transport_version = 1
        def __bool__(self): return False
        def create_scheduler_rpc(self, scheduler): raise AssertionError
        def install_engine_rpc(self, engine):
            assert engine.send_to_rpc.getsockopt(zmq.TYPE) == zmq.ROUTER
            raise RuntimeError('installation failed')
        async def exchange(self, engine, method, parameters): raise AssertionError
    module = types.ModuleType('stage_rpc_failure_fixture')
    module.binding = FailedAdapter()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    engine = SimpleNamespace(server_args=SimpleNamespace(pp_size=2,
        async_rpc_adapter=f'{module.__name__}:binding'))
    engine._close_rpc_socket = types.MethodType(namespace['_close_rpc_socket'], engine)
    with pytest.raises(RuntimeError, match='installation failed'):
        namespace['_init_rpc_socket'](engine, SimpleNamespace(rpc_ipc_name=f'ipc://{tmp_path}/engine'))
    assert engine.send_to_rpc is None and engine._rpc_context is None


def test_request_and_management_bridge_share_exact_native_owner(monkeypatch):
    from sglang.srt.integration import request_runtime
    from sglang.srt import runtime_context
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import AsyncSchedulerRpc, NATIVE_ASYNC_RPC_ADAPTER
    from omni_flow.compute_flow.llm.backends.sglang import native_collective
    from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
    import zmq
    group = SimpleNamespace(ranks=[0], world_size=1, rank_in_group=0)
    monkeypatch.setattr(native_collective, 'bind_original_cpu_group', lambda g: ([0], 0, None))
    context = zmq.Context()
    raw_socket = context.socket(zmq.DEALER)
    raw_socket.connect('inproc://test-share-exact-owner')
    native_socket = bind_scheduler_socket(raw_socket, duplex=True)
    raw_out = context.socket(zmq.PUSH)
    raw_out.connect('inproc://test-share-exact-owner-out')
    native_out = bind_scheduler_socket(raw_out, duplex=False)
    scheduler = SimpleNamespace(tp_group=group, _async_rpc_adapter=NATIVE_ASYNC_RPC_ADAPTER,
        ipc_channels=SimpleNamespace(recv_from_rpc=native_socket,
            send_to_tokenizer=SimpleNamespace(socket=native_out),
            send_to_detokenizer=SimpleNamespace(socket=None)),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(request_cache=SimpleNamespace(
            bind_numerical_driver=lambda *_: None,
            bind_numerical_sampler=lambda *_: None))))
    scheduler.pp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    scheduler.draft_worker = None
    owner = AsyncSchedulerRpc(scheduler)
    owner.embedding.bind_sender(native_out.sender_service())
    calls = []
    class Bridge:
        rpc = owner
        def poll(self): calls.append('poll'); self.rpc.poll()
        def close(self): calls.append('close'); self.rpc.close()
    bridge = Bridge()
    monkeypatch.setattr(request_runtime, 'create_request_bridge', lambda *_: bridge)
    monkeypatch.setattr(runtime_context, 'get_parallel', lambda: SimpleNamespace(pp_rank=0, tp_size=1, tp_rank=0))
    request_runtime.initialize_scheduler_bridge(scheduler)
    assert scheduler.rpc_bridge is owner and scheduler.request_bridge.rpc is owner
    request_runtime.poll_request_bridge(scheduler)
    request_runtime.close_scheduler_bridges(scheduler)
    assert calls == ['poll', 'close'] and not owner
    context.destroy(linger=0)


def _unknown_peer(rank, rendezvous, endpoint, directory, started):
    """Synthetic unknown IO in a real native callback, agreed on real Gloo."""
    import datetime
    import torch
    import torch.distributed as dist
    import zmq
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import AsyncSchedulerRpc, NATIVE_ASYNC_RPC_ADAPTER
    from sglang.srt.integration.rpc import dispatch_rpc, recv_rpc_request, stage_local_rpc
    # The real scheduler imports its wire structs before declaring readiness.
    # recv_rpc_request imports them lazily; doing that after this fixture's
    # ready frame measures SDK/quantization imports as a physical ACK timeout.
    from sglang.srt.managers import io_struct
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank,
                            world_size=2, timeout=datetime.timedelta(seconds=60))
    # SDK imports on shared storage are fixture setup, not a physical RPC
    # deadline. Use the same explicit startup gate as the other stage peers.
    started.set()
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = 2
    group.ranks = [0, 1]
    group.rank = rank
    group.rank_in_group = rank
    group.cpu_group = dist.group.WORLD  # The only group is this stage's two TP ranks.
    group.device_group = None
    def _all_gather_object(value):
        values = [None, None]
        dist.all_gather_object(values, value)
        return values
    group.all_gather_object = _all_gather_object
    context = zmq.Context()
    channel = context.socket(zmq.DEALER) if rank == 0 else None
    if channel is not None:
        channel.setsockopt(zmq.IDENTITY, b'\0' * 8)
        channel.setsockopt(zmq.RCVTIMEO, 60000)
        channel.connect(endpoint)
        channel.send(b'omni-native-rpc-ready-v1')
    rpc_channel = bind_scheduler_socket(channel, duplex=True) if channel is not None else None
    owners = []
    try:
        for mode in ('rpc', 'quarantined_chain', 'quarantined_hidden', 'group', 'native_timeout', 'native_cancel'):
            scheduler = SimpleNamespace(tp_group=group, pp_group=SimpleNamespace(world_size=2, rank_in_group=1),
                _async_rpc_adapter=NATIVE_ASYNC_RPC_ADAPTER,
                ipc_channels=SimpleNamespace(recv_from_rpc=rpc_channel,
                    send_to_tokenizer=SimpleNamespace(socket=None),
                    send_to_detokenizer=SimpleNamespace(socket=None)))
            owner = scheduler.rpc_bridge = AsyncSchedulerRpc(scheduler)
            NATIVE_ASYNC_RPC_ADAPTER.bind_response_sender(scheduler)
            owners.append(owner)
            ingress = NATIVE_ASYNC_RPC_ADAPTER.bind_ingress(scheduler)
            reqs = []
            deadline = time.monotonic() + 15
            while not reqs:
                reqs = ingress.drain(1)
                if not reqs:
                    assert time.monotonic() < deadline
                    time.sleep(.002)
            request = reqs[0]
            delayed = None
            if mode.startswith('native_') and rank == 1:
                import threading
                from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
                release, physically_replied = threading.Event(), threading.Event()
                io_socket = context.socket(zmq.DEALER)
                port = io_socket.bind_to_random_port('tcp://127.0.0.1')
                def io_peer():
                    peer_context = zmq.Context()
                    peer = peer_context.socket(zmq.DEALER)
                    peer.setsockopt(zmq.RCVTIMEO, 10000)
                    peer.connect(f'tcp://127.0.0.1:{port}')
                    try:
                        correlation, payload = peer.recv_multipart()
                        assert payload == b'physical IO'
                        assert release.wait(10)
                        peer.send_multipart([correlation, b'physical completion'])
                        physically_replied.set()
                    finally:
                        peer.close(linger=1000)
                        peer_context.term()
                io_thread = threading.Thread(target=io_peer)
                io_thread.start()
                delayed = NativeRpcSocket(native, io_socket)
            @stage_local_rpc
            async def unknown():
                await asyncio.sleep(.02)
                if rank == 0:
                    return  # The leader must still withhold its own success ACK.
                if mode.startswith('native_'):
                    from omni_flow.utils.native_runtime.asyncio import call_native
                    async def bare_io():
                        # Deliberately bypass run_owned to reproduce an adapter
                        # that cancels delivery before its actual native IO ends.
                        return await call_native(delayed._actor.request_async,
                            native.NativeCompletionPort, payload=b'physical IO')
                    if mode == 'native_timeout':
                        async with asyncio.timeout(.03):
                            await bare_io()
                    else:
                        task = asyncio.current_task()
                        asyncio.get_running_loop().call_later(.03, task.cancel)
                        await bare_io()
                    raise AssertionError('the bare IO observer must have been cancelled')
                if mode == 'rpc':
                    raise native.NativeRpcUnconfirmed('missing native physical receipt')
                if mode in ('quarantined_chain', 'quarantined_hidden'):
                    try:
                        raise native.NativeQuarantined('physical buffer still owned')
                    except native.NativeQuarantined as error:
                        if mode == 'quarantined_hidden':
                            raise RuntimeError('adapter wrapper') from None
                        raise RuntimeError('adapter wrapper') from error
                raise BaseExceptionGroup('mixed completion', [asyncio.CancelledError(),
                    ExceptionGroup('nested', [native.NativeRpcUnconfirmed('unknown nested fence')])])
            scheduler.unknown = unknown
            assert dispatch_rpc(scheduler, request, pp_size=2) is None
            deadline = time.monotonic() + 10
            while True:
                try:
                    owner.poll()
                except native.NativeRpcUnconfirmed:
                    break
                assert time.monotonic() < deadline
                time.sleep(.002)
            with pytest.raises(native.NativeRpcUnconfirmed):
                bool(owner)
            with pytest.raises(native.NativeRpcUnconfirmed):
                owner.poll()
            with pytest.raises(native.NativeRpcUnconfirmed):
                owner.close()
            if delayed is not None:
                assert not physically_replied.is_set(), 'native IO must still be pending after callback observer ended'
                release.set()
                io_thread.join(10)
                assert not io_thread.is_alive() and physically_replied.is_set()
                delayed.close()  # Actual native reply now joined, not guessed.
            Path(directory, f'unknown-{mode}-{rank}').write_text('retained; no ACK; close refused')
    finally:
        # Fixture exceptions describe hypothetical IO; no resource was created.
        # Do not call the production owner close or manufacture an ACK. These
        # isolated test processes exit with the deliberately retained owners.
        context.destroy(linger=0)
        dist.destroy_process_group()


def test_native_unknown_fence_never_becomes_a_physical_reply(tmp_path):
    import multiprocessing as mp
    import zmq
    from sglang.srt.managers.io_struct import RpcReqInput, msgpack_encode
    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.setsockopt(zmq.RCVTIMEO, 60000)
    endpoint = f'ipc://{tmp_path}/unknown'
    router.bind(endpoint)
    spawn = mp.get_context('spawn')
    started = [spawn.Event() for _ in range(2)]
    peers = [spawn.Process(target=_unknown_peer,
                args=(rank, str(tmp_path/'unknown-gloo'), endpoint, str(tmp_path), started[rank])) for rank in range(2)]
    for peer in peers:
        peer.start()
    try:
        _wait_for_stage_peers(peers, started)
        identity, ready = router.recv_multipart()
        assert ready == b'omni-native-rpc-ready-v1'
        for index, mode in enumerate(('rpc', 'quarantined_chain', 'quarantined_hidden', 'group', 'native_timeout', 'native_cancel')):
            router.send_multipart([identity, index.to_bytes(8, 'little'), msgpack_encode(
                RpcReqInput(method='unknown', rpc_stage_local=True))])
            deadline = time.monotonic() + 15
            while not all((tmp_path/f'unknown-{mode}-{rank}').exists() for rank in range(2)):
                assert time.monotonic() < deadline
                time.sleep(.005)
            assert not router.poll(30), 'unknown physical fence was sent as a confirmed failure ACK'
        for peer in peers:
            peer.join(20)
            assert peer.exitcode == 0
    finally:
        for peer in peers:
            if peer.is_alive(): peer.terminate()
            peer.join(10)
        router.close(linger=0)
        context.term()



# The removed Python _unconfirmed_completion predicate's 3 branches now run
# through real business/native receipts in test_native_business_rpc.py:
# test_settled_native_failure_keeps_historical_unknown_context_without_reclassification
# (cancelled/failed, direct/group), and isolated mixed_settled_cancelled/failed
# cases of test_business_unknown_retains_original_receipt_and_never_replays_or_acks.
