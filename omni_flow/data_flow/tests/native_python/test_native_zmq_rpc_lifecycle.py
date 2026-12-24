"""Native DEALER transport failure never proves remote resource retirement."""
import asyncio
import os
import subprocess
import sys
import threading

import pytest
import zmq
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket


def sockets():
    context = zmq.Context()
    client, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 5000)
    server.bind('inproc://native-lifecycle')
    client.connect('inproc://native-lifecycle')
    return context, client, server


def test_close_waits_for_accepted_reply_and_rejects_new_work():
    context, client, server = sockets()
    transport = NativeRpcSocket(native, client)
    arrived, release = threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            frames = server.recv_multipart()
            arrived.set()
            assert release.wait(5)
            server.send_multipart(frames)
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def run():
        request = asyncio.create_task(transport.request_async(b'accepted'))
        while not arrived.is_set():
            await asyncio.sleep(.001)
        closing = asyncio.create_task(call_native(transport._actor.close_async, native.NativeCompletionPort))
        await asyncio.sleep(.02)
        assert not closing.done()
        with pytest.raises(RuntimeError, match='closed'):
            transport.request(b'not accepted')
        release.set()
        assert await request == b'accepted'
        await closing
    try:
        asyncio.run(asyncio.wait_for(run(), 5))
    finally:
        release.set()
        worker.join(6)
        transport.close()
        transport.close()
        server.close(0)
        context.term()
    assert not errors


@pytest.mark.parametrize('correlation', [b'invalid', (999999).to_bytes(8, 'little')])
def test_protocol_failure_is_unconfirmed_and_does_not_close_socket(correlation):
    context, client, server = sockets()
    transport = NativeRpcSocket(native, client)
    errors = []
    def respond():
        try:
            # Both calls have reached the remote actor. A bad reply cannot
            # certify either remote operation's resource cleanup.
            server.recv_multipart()
            server.recv_multipart()
            server.send_multipart([correlation, b'unconfirmed'])
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def run():
        results = await asyncio.wait_for(asyncio.gather(
            transport.request_async(b'one'), transport.request_async(b'two'),
            return_exceptions=True), 5)
        assert all(isinstance(error, native.NativeRpcUnconfirmed) for error in results)
        with pytest.raises(native.NativeRpcUnconfirmed):
            transport.close()
        assert not client.closed, 'an unconfirmed close released the socket owner'
    try:
        asyncio.run(run())
    finally:
        worker.join(6)
        # Test peer has exited: this explicit socket teardown is not an MM
        # release or a claim that an arbitrary production peer drained.
        client.close(0)
        server.close(0)
        context.term()
    assert not errors


def test_peer_loss_remains_unconfirmed_until_external_failure_policy():
    # DEALER does not promise a disconnect notification or a response deadline.
    # Observe the unresolved state in a disposable process; never fake a reply
    # or cancel a native accepted owner merely to let a test interpreter exit.
    code = r'''
import asyncio, os, threading, zmq
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
context=zmq.Context(); client=context.socket(zmq.DEALER); server=context.socket(zmq.DEALER)
server.bind('inproc://lost-peer'); client.connect('inproc://lost-peer')
transport=NativeRpcSocket(native,client); gone=threading.Event()
def peer():
    server.recv_multipart(); server.close(0); gone.set()
threading.Thread(target=peer).start()
async def run():
    pending=asyncio.create_task(transport.request_async(b'accepted'))
    while not gone.is_set(): await asyncio.sleep(.001)
    closing=asyncio.create_task(call_native(transport._actor.close_async,native.NativeCompletionPort))
    await asyncio.sleep(.05)
    assert not pending.done() and not closing.done() and not client.closed
    print('accepted-owner-and-close-unconfirmed',flush=True)
    os._exit(0)
asyncio.run(run())
'''
    result = subprocess.run([sys.executable, '-c', code], env=os.environ.copy(),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'accepted-owner-and-close-unconfirmed' in result.stdout
