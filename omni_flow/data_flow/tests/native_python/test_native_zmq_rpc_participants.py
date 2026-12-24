"""Real process peers; native actor alone owns multi-participant completion."""
import asyncio
import multiprocessing as mp

import pytest
import zmq
import omni_flow_data_flow_v2_native as native

from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket


def _participant(identity, receiver, replies, release):
    correlation, payload = receiver.recv()
    if identity == 7:
        if not release.wait(10):
            raise RuntimeError("test physical peer was never released")
    replies.put((correlation, identity.to_bytes(8, "little"), payload + str(identity).encode()))
    receiver.close()


def _proxy(endpoint, ready, first_ack, release, malformed):
    # Test-only forwarding peer. No aggregate result: every worker physical
    # reply is immediately forwarded; native Rust decides when to complete.
    ctx = mp.get_context("spawn")
    replies = ctx.Queue()
    children, senders = [], []
    for identity in (2, 7):
        receiver, sender = ctx.Pipe(duplex=False)
        child = ctx.Process(target=_participant, args=(identity, receiver, replies, release))
        child.start()
        receiver.close()
        children.append(child)
        senders.append(sender)
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    socket.setsockopt(zmq.RCVTIMEO, 10000)
    socket.setsockopt(zmq.SNDTIMEO, 10000)
    socket.bind(endpoint)
    ready.set()
    try:
        request = socket.recv_multipart()
        for sender in senders:
            sender.send(request)
            sender.close()
        reply = replies.get(timeout=10)
        socket.send_multipart(reply)
        if malformed:
            # A duplicate physical ACK cannot stand in for the other worker.
            if malformed == "duplicate":
                socket.send_multipart(reply)
            elif malformed == "unknown":
                socket.send_multipart([reply[0], (99).to_bytes(8, "little"), reply[2]])
            else:
                socket.send_multipart([reply[0], reply[2]])
        first_ack.set()
        reply = replies.get(timeout=10)
        if not malformed:
            socket.send_multipart(reply)
    finally:
        for child in children:
            child.join(10)
            assert child.exitcode == 0
        socket.close(0)
        context.term()
        replies.close()
        replies.join_thread()


@pytest.mark.parametrize("cancel,malformed", [(False, None), (True, None), (True, "duplicate"), (True, "unknown"), (True, "legacy")])
def test_group_physical_completion(tmp_path, cancel, malformed):
    ctx = mp.get_context("spawn")
    ready, first_ack, release = (ctx.Event() for _ in range(3))
    endpoint = "ipc://" + str(tmp_path / "rpc.sock")
    peer = ctx.Process(target=_proxy, args=(endpoint, ready, first_ack, release, malformed))
    peer.start()
    assert ready.wait(10)
    context = zmq.Context()
    client = context.socket(zmq.DEALER)
    client.connect(endpoint)
    transport = NativeRpcSocket(native, client)

    async def scenario():
        task = asyncio.create_task(transport.request_group_async(b"reply-", [7, 2]))
        async with asyncio.timeout(10):
            while not first_ack.is_set():
                await asyncio.sleep(.005)
        if cancel:
            task.cancel()
        await asyncio.sleep(.03)
        if not malformed:
            assert not task.done(), "partial physical ACK completed group ownership"
        release.set()
        if malformed:
            with pytest.raises(native.NativeRpcUnconfirmed):
                await asyncio.wait_for(task, 5)
            with pytest.raises(native.NativeRpcUnconfirmed):
                transport.close()
            assert not client.closed
        elif cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            assert await asyncio.wait_for(task, 5) == [(2, b"reply-2"), (7, b"reply-7")]
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        peer.join(12)
        if not malformed:
            transport.close()
        # A malformed transport is not a remote completion proof. Only this
        # test's joined child processes permit closing its retained socket.
        assert peer.exitcode == 0
        client.close(0)
        context.term()


def test_participants_validated_before_native_send():
    context = zmq.Context()
    client = context.socket(zmq.DEALER)
    transport = NativeRpcSocket(native, client)
    async def scenario():
        for members in ([], [1, 1], [2**32], list(range(257))):
            with pytest.raises(ValueError):
                await transport.request_group_async(b"never sent", members)
    try:
        asyncio.run(scenario())
    finally:
        transport.close()
        context.term()


def test_interleaved_groups_complete_independently():
    import threading
    context = zmq.Context()
    client, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 5000)
    server.bind("inproc://native-participant-interleave")
    client.connect("inproc://native-participant-interleave")
    transport = NativeRpcSocket(native, client)
    second_done, release_first = threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            requests = dict((payload, correlation) for correlation, payload in
                            (server.recv_multipart(), server.recv_multipart()))
            for participant in (5, 2):
                server.send_multipart([requests[b"second"], participant.to_bytes(8, "little"), b"second"])
            second_done.set()
            assert release_first.wait(5)
            for participant in (2, 5):
                server.send_multipart([requests[b"first"], participant.to_bytes(8, "little"), b"first"])
        except BaseException as error:
            errors.append(error)
    peer = threading.Thread(target=respond)
    peer.start()
    async def scenario():
        first = asyncio.create_task(transport.request_group_async(b"first", [2, 5]))
        second = asyncio.create_task(transport.request_group_async(b"second", [2, 5]))
        assert await asyncio.wait_for(second, 5) == [(2, b"second"), (5, b"second")]
        assert second_done.is_set() and not first.done()
        release_first.set()
        assert await asyncio.wait_for(first, 5) == [(2, b"first"), (5, b"first")]
    try:
        asyncio.run(scenario())
    finally:
        release_first.set()
        peer.join(6)
        transport.close()
        server.close(0)
        context.term()
    assert not errors and not peer.is_alive()


def _routed_participant(endpoint, identity, acked, release, native_ready=False):
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    socket.setsockopt(zmq.IDENTITY, identity.to_bytes(8, 'little'))
    socket.setsockopt(zmq.RCVTIMEO, 10000)
    socket.connect(endpoint)
    socket.send(b'omni-native-rpc-ready-v1' if native_ready else b'ready')
    try:
        correlation, payload = socket.recv_multipart()
        if identity == 7:
            assert release.wait(10)
        socket.send_multipart([correlation, payload + str(identity).encode()])
        acked.set()
    finally:
        socket.close(1000)
        context.term()


@pytest.mark.parametrize('cancel', [False, True])
def test_router_dispatches_to_each_real_worker_without_proxy(tmp_path, cancel):
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.setsockopt(zmq.RCVTIMEO, 10000)
    endpoint = 'ipc://' + str(tmp_path / 'routed.sock')
    socket.bind(endpoint)
    ctx = mp.get_context('spawn')
    release, first_ack, second_ack = ctx.Event(), ctx.Event(), ctx.Event()
    peers = [ctx.Process(target=_routed_participant, args=(endpoint, identity, ack, release))
             for identity, ack in ((2, first_ack), (7, second_ack))]
    for peer in peers:
        peer.start()
    # Startup readiness precedes exclusive native handoff, like engine ready.
    ready = [socket.recv_multipart(), socket.recv_multipart()]
    assert {int.from_bytes(row[0], 'little') for row in ready} == {2, 7}
    transport = NativeRpcSocket(native, socket)
    async def scenario():
        task = asyncio.create_task(transport.request_group_async(b'direct-', [7, 2]))
        async with asyncio.timeout(10):
            while not first_ack.is_set():
                await asyncio.sleep(.005)
        if cancel:
            task.cancel()
        await asyncio.sleep(.03)
        assert not task.done()
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            assert await asyncio.wait_for(task, 5) == [(2, b'direct-2'), (7, b'direct-7')]
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        for peer in peers:
            peer.join(12)
            assert peer.exitcode == 0
        transport.close()
        context.term()


def test_router_missing_participant_is_unconfirmed_not_silently_dropped(tmp_path):
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.bind('ipc://' + str(tmp_path / 'absent.sock'))
    transport = NativeRpcSocket(native, socket)
    async def scenario():
        with pytest.raises(native.NativeRpcUnconfirmed, match='send'):
            await asyncio.wait_for(transport.request_group_async(b'work', [23]), 5)
    try:
        asyncio.run(scenario())
        with pytest.raises(native.NativeRpcUnconfirmed):
            transport.close()
        assert not socket.closed
    finally:
        # No peer was connected, so this test itself certifies zero remote work.
        socket.close(0)
        context.term()


def test_router_owned_readiness_waits_for_late_real_peers(tmp_path):
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    endpoint = 'ipc://' + str(tmp_path / 'late.sock')
    socket.bind(endpoint)
    transport = NativeRpcSocket(native, socket, peer_ready_timeout_ms=10000)
    ctx = mp.get_context('spawn')
    release, ack = ctx.Event(), ctx.Event()
    release.set()
    peers = [ctx.Process(target=_routed_participant, args=(endpoint, identity, ack, release, True))
             for identity in (2,7)]
    async def scenario():
        task = asyncio.create_task(transport.request_group_async(b'late-', [2,7]))
        await asyncio.sleep(.03)
        assert not task.done()
        for peer in peers:
            peer.start()
        assert await asyncio.wait_for(task, 12) == [(2,b'late-2'), (7,b'late-7')]
    try:
        asyncio.run(scenario())
    finally:
        for peer in peers:
            if peer.pid is not None:
                peer.join(12)
                assert peer.exitcode == 0
        transport.close()
        context.term()


def test_router_owned_readiness_deadline_is_not_physical_ack(tmp_path):
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.bind('ipc://' + str(tmp_path / 'not-ready.sock'))
    transport = NativeRpcSocket(native, socket, peer_ready_timeout_ms=30)
    async def scenario():
        with pytest.raises(native.NativeRpcUnconfirmed, match='readiness deadline'):
            await asyncio.wait_for(transport.request_group_async(b'work', [23]), 5)
    try:
        asyncio.run(scenario())
        with pytest.raises(native.NativeRpcUnconfirmed):
            transport.close()
        assert not socket.closed
    finally:
        socket.close(0)  # No peer exists: test certifies no accepted remote work.
        context.term()
