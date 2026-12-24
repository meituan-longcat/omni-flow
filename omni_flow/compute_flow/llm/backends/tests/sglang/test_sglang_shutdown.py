"""Native backend-close order with a real correlated RPC actor and wire.

Peer threads return control envelopes only; they are not GPU/MM completion
proofs. Original SG shutdown remains responsible for its own process handles.
"""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock
import asyncio
import threading

import pytest

from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter


@contextmanager
def real_engine(*, required=True, attached=False):
    import zmq
    native = pytest.importorskip("omni_flow_data_flow_v2_native")
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket, ExclusivelyOwnedSocket
    from sglang.srt.entrypoints.engine import Engine
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    address = f"tcp://127.0.0.1:{socket.bind_to_random_port('tcp://127.0.0.1')}"
    transport = NativeRpcSocket(native, socket)
    events = []
    engine = SimpleNamespace(server_args=SimpleNamespace(tp_size=1),
        _native_rpc_transport=transport, send_to_rpc=ExclusivelyOwnedSocket(),
        _rpc_context=context, _native_worker_shutdown_required=required,
        _attached=attached, tokenizer_manager=None, _owned_frontends=(),
        _owned_processes=[], _scheduler_init_result=None,
        _shutdown_schedulers=lambda: None, _close_external_frontends=lambda: None,
        _terminate_owned_processes=lambda processes: None)
    engine._close_rpc_socket = lambda: Engine._close_rpc_socket(engine)
    def shutdown():
        assert socket.closed, "SG process teardown preceded the real native RPC join"
        assert engine._native_rpc_transport is None
        events.append("processes")
        Engine.shutdown(engine)
    engine.shutdown = shutdown
    try:
        yield engine, native, transport, address, events
    finally:
        if not socket.closed:
            try:
                transport.close()
            except native.NativeRpcUnconfirmed:
                # The actor is terminal Unknown in malformed-wire tests. This
                # fixture has only byte replies, no MM/GPU resource to retire.
                socket.close(linger=0)
        if not context.closed:
            context.term()


@contextmanager
def control_peer(address, events, *, failure=None):
    """Use the actual scheduler envelope; failure is an explicit peer reply."""
    import zmq
    from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_decode, msgpack_encode
    errors = []
    def peer():
        context = zmq.Context()
        channel = context.socket(zmq.DEALER)
        channel.setsockopt(zmq.RCVTIMEO, 5000)
        channel.connect(address)
        try:
            for expected in ("prepare_native_shutdown", "close_native_resources"):
                frames = channel.recv_multipart()
                assert len(frames) == 2
                request = msgpack_decode(frames[-1])
                assert request.method == expected
                events.append(expected)
                failed = failure == expected
                channel.send_multipart([frames[0], msgpack_encode(RpcReqOutput(
                    success=not failed, message="unconfirmed worker drain" if failed else ""))])
                if failed:
                    break
        except BaseException as error:
            errors.append(error)
        finally:
            channel.close(linger=1000)
            context.term()
    thread = threading.Thread(target=peer)
    thread.start()
    try:
        yield
    finally:
        thread.join(7)
        assert not thread.is_alive(), "owned control peer did not exit"
        assert not errors, errors


def test_adapter_uses_actual_engine_shutdown_and_drains_once():
    with real_engine() as (engine, native, transport, address, events):
        adapter = SglangEngineAdapter(engine)
        with control_peer(address, events):
            asyncio.run(adapter.close())
        asyncio.run(adapter.close())
        assert events == ["prepare_native_shutdown", "close_native_resources", "processes", "processes"]
        assert transport._socket.closed
        assert engine._native_rpc_transport is None
        assert engine.send_to_rpc is None
        assert engine._rpc_context is None  # actual SG _close_rpc_socket called term


def test_unconfirmed_rpc_drain_retains_owner_and_peers():
    import zmq
    with real_engine(required=False) as (engine, native, transport, address, events):
        arrived, release = threading.Event(), threading.Event()
        errors = []
        def peer():
            context = zmq.Context()
            channel = context.socket(zmq.DEALER)
            channel.setsockopt(zmq.RCVTIMEO, 5000)
            channel.connect(address)
            try:
                channel.recv_multipart()
                arrived.set()
                assert release.wait(5)
                channel.send_multipart([b"bad-correlation", b"physical-reply-unconfirmed"])
            except BaseException as error:
                errors.append(error)
            finally:
                channel.close(linger=1000)
                context.term()
        thread = threading.Thread(target=peer)
        thread.start()
        adapter = SglangEngineAdapter(engine)
        marker = engine.send_to_rpc
        async def run():
            request = asyncio.create_task(transport.request_async(b"accepted"))
            async def accepted():
                while not arrived.is_set():
                    await asyncio.sleep(.001)
            await asyncio.wait_for(accepted(), 5)
            close = asyncio.create_task(adapter.close())
            await asyncio.sleep(.02)
            assert not transport._socket.closed and not events
            release.set()
            results = await asyncio.wait_for(asyncio.gather(request, close, return_exceptions=True), 5)
            assert all(isinstance(error, native.NativeRpcUnconfirmed) for error in results)
        try:
            asyncio.run(run())
        finally:
            release.set()
            thread.join(7)
        assert not thread.is_alive() and not errors
        assert engine._native_rpc_transport is transport
        assert engine.send_to_rpc is marker
        assert not transport._socket.closed and not events


def test_actual_engine_collective_startup_rpc_uses_native_owner():
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_encode, msgpack_decode
    from omni_flow.utils.native_runtime.zmq_rpc import ExclusivelyOwnedSocket
    seen = []
    def request(payload):
        seen.append(msgpack_decode(payload))
        return msgpack_encode(RpcReqOutput(success=True, message=''))
    engine = SimpleNamespace(server_args=SimpleNamespace(pp_size=1),
        _native_rpc_transport=SimpleNamespace(request=request), send_to_rpc=ExclusivelyOwnedSocket())
    Engine.collective_rpc(engine, 'external_forward_ping')
    assert seen[0].method == 'external_forward_ping'
    engine.server_args.pp_size = 2
    with pytest.raises(ValueError, match='pp_size'):
        Engine.collective_rpc(engine, 'external_forward_ping')
    assert len(seen) == 1


def test_actual_engine_shutdown_drains_before_attached_return():
    from sglang.srt.entrypoints.engine import Engine
    from omni_flow.utils.native_runtime.zmq_rpc import ExclusivelyOwnedSocket
    close = Mock()
    engine = SimpleNamespace(_native_rpc_transport=SimpleNamespace(close_async=close),
        send_to_rpc=ExclusivelyOwnedSocket(), _attached=True, tokenizer_manager=None)
    engine._native_rpc_transport = SimpleNamespace(close=Mock())
    close = engine._native_rpc_transport.close
    engine._close_rpc_socket = lambda: Engine._close_rpc_socket(engine)
    Engine.shutdown(engine)
    close.assert_called_once()
    assert engine.send_to_rpc is None
    assert engine._native_rpc_transport is None


def test_direct_forward_unload_retains_engine_on_failed_drain():
    from omni_flow.compute_flow.llm.backends.sglang.external_forward import SglangExternalForwardRuntime
    engine = SimpleNamespace(shutdown=Mock(side_effect=RuntimeError('unconfirmed drain')))
    backbone = SimpleNamespace(_loaded=True, _engine=engine)
    with pytest.raises(RuntimeError, match='unconfirmed drain'):
        SglangExternalForwardRuntime.unload(backbone)
    assert backbone._engine is engine and backbone._loaded


@pytest.mark.parametrize("failure", ["resolve_page_size", "install_native_rpc"])
def test_startup_failure_before_native_handoff_unwinds_spawned_engine(monkeypatch, failure):
    from sglang.srt.entrypoints import engine as engine_module
    from omni_flow.compute_flow.llm.backends.sglang import async_rpc as sglang_async_rpc
    shutdown = Mock()
    engine = SimpleNamespace(shutdown=shutdown, _scheduler_init_result=SimpleNamespace(
        scheduler_infos=[{"page_size": 0 if failure == "resolve_page_size" else 64}]))
    monkeypatch.setattr(engine_module, "Engine", lambda **kwargs: engine)
    install = Mock(side_effect=RuntimeError("handoff failed"))
    monkeypatch.setattr(sglang_async_rpc, "install_native_rpc", install)
    with pytest.raises((ValueError, RuntimeError), match="page size|handoff failed"):
        SglangEngineAdapter.create(server_args=object())
    shutdown.assert_called_once()
    assert install.call_count == int(failure == "install_native_rpc")


def test_startup_keeps_primary_and_cleanup_errors(monkeypatch):
    from sglang.srt.entrypoints import engine as engine_module
    from omni_flow.compute_flow.llm.backends.sglang import async_rpc as sglang_async_rpc
    primary, cleanup = RuntimeError("handoff failed"), OSError("startup reap failed")
    engine = SimpleNamespace(shutdown=Mock(side_effect=cleanup), _scheduler_init_result=SimpleNamespace(
        scheduler_infos=[{"page_size": 64}]))
    monkeypatch.setattr(engine_module, "Engine", lambda **kwargs: engine)
    monkeypatch.setattr(sglang_async_rpc, "install_native_rpc", Mock(side_effect=primary))
    with pytest.raises(BaseExceptionGroup) as caught:
        SglangEngineAdapter.create(server_args=object())
    assert caught.value.exceptions == (primary, cleanup)


def test_native_close_constructor_failure_still_uses_actual_sg_startup_rollback(monkeypatch):
    from sglang.srt.entrypoints import engine as engine_module
    from sglang.srt.entrypoints.engine import Engine
    with real_engine(required=False) as (engine, native, transport, address, events):
        engine._scheduler_init_result = SimpleNamespace(scheduler_infos=[{"page_size": 64}],
                                                       stop_grpc_server=lambda: None)
        # Startup rollback invokes the real SG method, which owns RPC context
        # cleanup even when the new close binding could not be constructed.
        engine.shutdown = lambda: Engine.shutdown(engine)
        monkeypatch.setattr(engine_module, "Engine", lambda **kwargs: engine)
        def invalid_binding(engine):
            return native.NativeSglangBackendClose(engine, transport._actor, transport._socket,
                                                   tp_size=0)
        monkeypatch.setattr(SglangEngineAdapter, "_bind_native_close", staticmethod(invalid_binding))
        with pytest.raises(ValueError, match="geometry"):
            SglangEngineAdapter.create(server_args=engine.server_args)
        assert transport._socket.closed
        assert engine._native_rpc_transport is None and engine._rpc_context is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_constructor_rollback_on_actor_loop_joins_async_close(failed):
    actor_thread = threading.get_ident()
    with real_engine() as (engine, native, transport, address, events):
        actual = engine.shutdown
        def shutdown():
            assert threading.get_ident() != actor_thread
            actual()
        engine.shutdown = shutdown
        adapter = SglangEngineAdapter(engine)
        with control_peer(address, events, failure="close_native_resources" if failed else None):
            if failed:
                with pytest.raises(native.NativeOperationFailed, match="unconfirmed worker drain"):
                    adapter.shutdown_startup()
                assert events == ["prepare_native_shutdown", "close_native_resources"]
                assert engine._native_rpc_transport is transport
            else:
                adapter.shutdown_startup()
                assert events == ["prepare_native_shutdown", "close_native_resources", "processes"]
                assert engine._native_rpc_transport is None


@pytest.mark.parametrize("failure", [None, "prepare_native_shutdown", "close_native_resources"])
def test_async_shutdown_fences_workers_before_transport_and_processes(failure):
    with real_engine() as (engine, native, transport, address, events):
        adapter = SglangEngineAdapter(engine)
        with control_peer(address, events, failure=failure):
            if failure is None:
                asyncio.run(adapter.close())
                assert events == ["prepare_native_shutdown", "close_native_resources", "processes"]
                assert not engine._native_worker_shutdown_required
                assert engine._native_rpc_transport is None
            else:
                with pytest.raises(native.NativeOperationFailed, match="unconfirmed worker drain"):
                    asyncio.run(adapter.close())
                assert events[-1] == failure and "processes" not in events
                assert engine._native_rpc_transport is transport
                assert engine._native_worker_shutdown_required


def test_missing_optional_engine_flags_keep_original_false_defaults():
    with real_engine(required=False) as (engine, native, transport, address, events):
        del engine._native_worker_shutdown_required
        del engine._attached
        # This test captures a genuine custom owned-process boundary, not an
        # incomplete fake of SG Engine.shutdown's own required object fields.
        engine.shutdown = lambda: events.append("custom-processes")
        asyncio.run(SglangEngineAdapter(engine).close())
        assert transport._socket.closed and events == ["custom-processes"]


@pytest.mark.parametrize("cancel_observer", [False, True])
@pytest.mark.parametrize("required", [False, True])
def test_simultaneous_transport_closes_join_the_same_accepted_native_reply(cancel_observer, required):
    import zmq
    with real_engine(required=required) as (engine, native, transport, address, events):
        arrived, release = threading.Event(), threading.Event()
        failures = []
        def peer():
            context = zmq.Context()
            channel = context.socket(zmq.DEALER)
            channel.setsockopt(zmq.RCVTIMEO, 5000)
            channel.connect(address)
            try:
                frames = channel.recv_multipart()
                arrived.set()
                assert release.wait(5)
                channel.send_multipart(frames)
                if required:
                    from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_decode, msgpack_encode
                    for expected in ("prepare_native_shutdown", "close_native_resources"):
                        frames = channel.recv_multipart()
                        assert msgpack_decode(frames[-1]).method == expected
                        events.append(expected)
                        channel.send_multipart([frames[0], msgpack_encode(RpcReqOutput(success=True, message=""))])
            except BaseException as error:
                failures.append(error)
            finally:
                channel.close(linger=1000)
                context.term()
        thread = threading.Thread(target=peer)
        thread.start()
        adapter = SglangEngineAdapter(engine)
        async def run():
            request = asyncio.create_task(transport.request_async(b"accepted"))
            async def accepted():
                while not arrived.is_set():
                    await asyncio.sleep(.001)
            await asyncio.wait_for(accepted(), 5)
            closes = [asyncio.create_task(adapter.close()) for _ in range(2)]
            await asyncio.sleep(.02)
            assert not transport._socket.closed and not events
            if cancel_observer:
                closes[0].cancel('first')
                await asyncio.sleep(.02)
                closes[0].cancel('second')
                await asyncio.sleep(0)
                assert not closes[0].done(), "observer cancellation escaped the original physical close fence"
            release.set()
            assert await asyncio.wait_for(request, 5) == b"accepted"
            if cancel_observer:
                with pytest.raises(asyncio.CancelledError) as caught:
                    await asyncio.wait_for(closes[0], 5)
                assert caught.value.args == ('first',)
            results = await asyncio.wait_for(asyncio.gather(*closes, return_exceptions=True), 5)
            if cancel_observer:
                assert isinstance(results[0], asyncio.CancelledError) and results[1] is None
            else:
                assert results == [None, None]
        try:
            asyncio.run(run())
        finally:
            release.set()
            thread.join(7)
        assert not thread.is_alive() and not failures
        assert transport._socket.closed and engine._native_rpc_transport is None
        expected = ["prepare_native_shutdown", "close_native_resources"] if required else []
        assert events == [*expected, "processes", "processes"]
