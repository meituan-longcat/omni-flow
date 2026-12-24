"""Real libzmq/native actor: pipelined replies and cancellation physical drain."""
import asyncio
import threading

import pytest
import zmq
import omni_flow_data_flow_v2_native as native

from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket


def _sockets():
    context = zmq.Context()
    client, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 5000)
    server.setsockopt(zmq.SNDTIMEO, 5000)
    server.bind("inproc://native-correlated-rpc")
    client.connect("inproc://native-correlated-rpc")
    return context, client, server


def test_concurrent_requests_receive_reversed_physical_replies_without_serialization():
    context, client, server = _sockets()
    transport = NativeRpcSocket(native, client)
    errors = []
    def respond():
        try:
            # No reply is sent until all eight requests arrive. A whole-RPC
            # gate would deadlock here; native correlation permits pipelining.
            pending = [server.recv_multipart() for _ in range(8)]
            assert all(len(parts) == 2 and len(parts[0]) == 8 for parts in pending)
            assert len({parts[0] for parts in pending}) == 8
            for correlation, payload in reversed(pending):
                server.send_multipart([correlation, payload + b"-done"])
            correlation, payload = server.recv_multipart()
            server.send_multipart([correlation, payload + b"-done"])
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        values = [str(index).encode() for index in range(8)]
        replies = await asyncio.wait_for(asyncio.gather(*(
            transport.request_async(value) for value in values)), 5)
        assert replies == [value + b"-done" for value in values]
    try:
        asyncio.run(scenario())
        assert transport.request(b"sync") == b"sync-done"
    finally:
        worker.join(6)
        transport.close()
        server.close(0)
        context.term()
    assert not worker.is_alive() and not errors


def test_cancelled_observer_keeps_native_response_owner_until_actual_reply():
    context, client, server = _sockets()
    transport = NativeRpcSocket(native, client)
    received, release = threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            correlation, payload = server.recv_multipart()
            received.set()
            assert release.wait(5)
            server.send_multipart([correlation, payload])
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        task = asyncio.create_task(transport.request_async(b"owned"))
        while not received.is_set():
            await asyncio.sleep(.001)
        task.cancel()
        await asyncio.sleep(.02)
        assert not task.done(), "cancellation abandoned a submitted RPC response"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        worker.join(6)
        transport.close()
        server.close(0)
        context.term()
    assert not worker.is_alive() and not errors


def test_cancelled_observer_with_bad_reply_remains_unconfirmed():
    context, client, server = _sockets()
    transport = NativeRpcSocket(native, client)
    received, release = threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            server.recv_multipart()
            received.set()
            assert release.wait(5)
            server.send_multipart([b"invalid", b"unconfirmed"])
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        task = asyncio.create_task(transport.request_async(b"owned"))
        while not received.is_set():
            await asyncio.sleep(.001)
        task.cancel()
        await asyncio.sleep(.02)
        assert not task.done()
        release.set()
        with pytest.raises(native.NativeRpcUnconfirmed) as caught:
            await asyncio.wait_for(task, 3)
        assert isinstance(caught.value.__cause__, asyncio.CancelledError)
        with pytest.raises(native.NativeRpcUnconfirmed):
            transport.close()
        assert not client.closed
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        worker.join(6)
        # The test peer has now physically exited. Production retains owners
        # until its separate failure policy proves remote resource drainage.
        client.close(0)
        server.close(0)
        context.term()
    assert not worker.is_alive() and not errors
