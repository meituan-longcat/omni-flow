"""Exercise the real IPC codecs and ZMQ frames used by the native RPC owner."""
import pickle

import msgspec
import pytest
import zmq

from sglang.srt.integration.rpc import recv_rpc_request, send_rpc_response
from sglang.srt.managers import io_struct
from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput


@pytest.fixture
def sockets():
    context = zmq.Context()
    sender = context.socket(zmq.PAIR)
    receiver = context.socket(zmq.PAIR)
    for socket in (sender, receiver):
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        socket.setsockopt(zmq.SNDTIMEO, 1000)
    sender.bind('inproc://rpc')
    receiver.connect('inproc://rpc')
    try:
        yield sender, receiver
    finally:
        sender.close()
        receiver.close()
        context.term()


@pytest.mark.parametrize('pickle_ipc', [False, True])
@pytest.mark.parametrize('correlated', [False, True])
def test_real_request_and_response_roundtrip(sockets, monkeypatch, pickle_ipc, correlated):
    monkeypatch.setattr(io_struct, '_USE_PICKLE_IPC', pickle_ipc)
    client, server = sockets
    request = RpcReqInput(method='prepare', parameters={'count': 3})
    correlation = b'\x00\x01\x02\x03\x04\x05\x06\xff'
    if correlated:
        client.send_multipart([correlation, io_struct.msgpack_encode(request)])
    else:
        io_struct.sock_send(client, request)
    received = recv_rpc_request(server)
    assert received.parameters == {'count': 3}
    assert received.rpc_correlation == (correlation if correlated else None)
    send_rpc_response(server, received, RpcReqOutput(success=False, message='drained failure'))
    if correlated:
        frames = client.recv_multipart()
        assert len(frames) == 2 and frames[0] == correlation
        response = io_struct.msgpack_decode(frames[1])
    else:
        response = io_struct.sock_recv(client)
    assert not response.success and response.message == 'drained failure'


@pytest.mark.parametrize('kind', ['count', 'short_id', 'wrong_type', 'injected_id', 'conflicting_id'])
def test_invalid_transport_rejected(sockets, monkeypatch, kind):
    monkeypatch.setattr(io_struct, '_USE_PICKLE_IPC', True)
    client, server = sockets
    request = RpcReqInput(method='prepare')
    frames = [pickle.dumps(request)]
    error = ValueError
    if kind == 'count':
        frames = [b'a', b'b', frames[0]]
    elif kind == 'short_id':
        frames = [b'123', frames[0]]
    elif kind == 'wrong_type':
        frames = [pickle.dumps({'method': 'prepare'})]
        error = TypeError
    else:
        request.rpc_correlation = b'12345678'
        frames = [pickle.dumps(request)]
        if kind == 'conflicting_id':
            frames = [b'abcdefgh', io_struct.msgpack_encode(request)]
    client.send_multipart(frames)
    with pytest.raises(error):
        recv_rpc_request(server)
    with pytest.raises(zmq.Again):
        client.recv(flags=zmq.NOBLOCK)  # Invalid input never produces an ACK.


def test_old_msgpack_sender_omits_new_tail_field():
    request = RpcReqInput(method='prepare')
    wire = msgspec.msgpack.decode(io_struct.msgpack_encode(request))
    wire.pop()
    received = io_struct.msgpack_decode(msgspec.msgpack.encode(wire))
    assert received.method == 'prepare' and received.rpc_correlation is None


def test_public_schema_framing_aliases_preserve_the_same_implementation():
    assert io_struct.recv_rpc_request is recv_rpc_request
    assert io_struct.send_rpc_response is send_rpc_response


@pytest.mark.parametrize('cancel', [False, True])
def test_sglang_codec_with_native_routed_participants(tmp_path, cancel):
    import asyncio
    import threading
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket

    # The ROUTER supplies transport channel identity; the SGLang codec
    # must not append another participant frame to its correlated response.
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    endpoint = 'ipc://' + str(tmp_path / 'routed.sock')
    socket.bind(endpoint)
    first, release = threading.Event(), threading.Event()
    failures = []

    def peer(identity):
        peer_context = zmq.Context()
        channel = peer_context.socket(zmq.DEALER)
        channel.setsockopt(zmq.IDENTITY, identity.to_bytes(8, 'little'))
        channel.setsockopt(zmq.RCVTIMEO, 10000)
        channel.setsockopt(zmq.SNDTIMEO, 10000)
        channel.connect(endpoint)
        try:
            channel.send(b'omni-native-rpc-ready-v1')
            request = recv_rpc_request(channel)
            assert request.method == 'prepare'
            if identity == 7:
                assert release.wait(10)
            send_rpc_response(channel, request, RpcReqOutput(
                success=identity == 2, message=f'drained-{identity}'))
            if identity == 2:
                first.set()
        except BaseException as error:
            failures.append(error)
        finally:
            channel.close(1000)
            peer_context.term()

    workers = [threading.Thread(target=peer, args=(identity,)) for identity in (2, 7)]
    for worker in workers:
        worker.start()
    transport = NativeRpcSocket(native, socket, peer_ready_timeout_ms=10000)

    async def run():
        task = asyncio.create_task(transport.request_group_async(
            io_struct.msgpack_encode(RpcReqInput(method='prepare')), [7, 2]))
        async with asyncio.timeout(10):
            while not first.is_set():
                await asyncio.sleep(.005)
        if cancel:
            task.cancel()
        await asyncio.sleep(.03)
        assert not task.done(), 'partial stage reply cannot retire native ownership'
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            replies = await asyncio.wait_for(task, 5)
            assert [identity for identity, _ in replies] == [2, 7]
            assert io_struct.msgpack_decode(replies[0][1]).success
            assert not io_struct.msgpack_decode(replies[1][1]).success
            assert io_struct.msgpack_decode(replies[1][1]).message == 'drained-7'

    try:
        asyncio.run(run())
    finally:
        release.set()
        for worker in workers:
            worker.join(12)
            assert not worker.is_alive()
        transport.close()
        context.term()
    assert not failures


def test_native_rpc_adapter_bind_response_sender_skips_non_leader():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import (
        AsyncSchedulerRpc,
        NativeAsyncRpcAdapter,
    )

    bound = []
    non_leader_rpc = AsyncSchedulerRpc.__new__(AsyncSchedulerRpc)
    non_leader_rpc._is_rpc_leader = False
    non_leader_rpc.embedding = SimpleNamespace(bind_sender=lambda sender: bound.append(sender))
    non_leader_rpc.completions = SimpleNamespace(bind_native_endpoints=lambda *args: None)
    scheduler = SimpleNamespace(
        rpc_bridge=non_leader_rpc,
        rust_server=None,
        ipc_channels=SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(socket=MagicMock())
        ),
    )
    NativeAsyncRpcAdapter.bind_response_sender(scheduler)
    assert bound == [None]


def test_bind_session_management_passes_dp_rank_and_skips_sibling_dp(monkeypatch):
    from types import SimpleNamespace
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.llm.backends.sglang import request_bridge, input_preparation
    from sglang.srt import runtime_context
    from sglang.srt.integration import rpc

    captured = []
    scheduler = SimpleNamespace(enable_overlap=True, forward_stream=object(), schedule_stream=object())
    cache = SimpleNamespace(tp_group=object(), request_rank=0, params_manager=SimpleNamespace(_native_client=object()))
    bridge = SimpleNamespace(rpc=SimpleNamespace(loop=object(), completions=object(), close=lambda: None))
    monkeypatch.setattr(request_bridge, "SchedulerBridge", lambda _: bridge)
    monkeypatch.setattr(request_bridge, "validate_generation_readiness", lambda _: None)
    monkeypatch.setattr(request_bridge, "validate_preparation_contract", lambda _: None)
    monkeypatch.setattr(rpc, "install_native_rpc_endpoints", lambda *_: None)
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(pp_size=1, attn_dp_enabled=True, attn_dp_rank=1, dp_rank=0),
    )
    monkeypatch.setattr(
        native,
        "bind_session_management",
        lambda *args: captured.append(args) or (object(), object(), object()),
    )

    class Stop(Exception):
        pass

    monkeypatch.setattr(input_preparation, "InputPreparation", lambda *a, **kw: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        request_bridge.bind_generation_scheduler(scheduler, cache)
    assert len(captured) == 1
    assert captured[0][1] == 0
    assert captured[0][3] == 1
