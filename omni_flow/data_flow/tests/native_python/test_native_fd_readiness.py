"""Real bridge readiness: libzmq edge notifications and cancellation drain."""
import asyncio
import os
import threading

import pytest

import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.zmq import request_reply


def test_readiness_duplicates_without_consuming_owned_descriptor():
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        readiness = native.NativeFdReadiness(read)
        assert readiness.fileno() != read
        async def scenario():
            task = asyncio.create_task(call_native(readiness.readable_async, native.NativeCompletionPort))
            await asyncio.sleep(0)
            os.write(write, b"owner-data")
            await asyncio.wait_for(task, 3)
            assert os.read(read, 64) == b"owner-data"
        asyncio.run(scenario())
    finally:
        os.close(read)
        os.close(write)


def test_zmq_native_readiness_repeated_edges_and_cancelled_reply_drain():
    import zmq
    context = zmq.Context()
    client = context.socket(zmq.REQ)
    server = context.socket(zmq.REP)
    server.setsockopt(zmq.RCVTIMEO, 5000)
    server.setsockopt(zmq.SNDTIMEO, 5000)
    server.bind("inproc://native-readiness")
    client.connect("inproc://native-readiness")
    received, release = threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            for index in range(33):
                assert server.recv_pyobj() == index
                if index == 32:
                    received.set()
                    assert release.wait(5)
                server.send_pyobj(index + 1)
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        for index in range(32):
            assert await asyncio.wait_for(request_reply(native, client, index), 3) == index + 1
        task = asyncio.create_task(request_reply(native, client, 32))
        while not received.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done(), "observer cancellation lost the physical RPC reply"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        worker.join(6)
        client.close(0)
        server.close(0)
        context.term()
    assert not worker.is_alive() and not errors


def test_cancelled_readiness_without_an_event_releases_duplicate_fd():
    import gc
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        async def scenario():
            readiness = native.NativeFdReadiness(read)
            duplicate = readiness.fileno()
            task = asyncio.create_task(call_native(readiness.readable_async, native.NativeCompletionPort))
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task, readiness
            gc.collect()
            await asyncio.sleep(0.05)
            with pytest.raises(OSError):
                os.fstat(duplicate)
            os.write(write, b"still-owned")
            assert os.read(read, 64) == b"still-owned"
        asyncio.run(scenario())
    finally:
        os.close(read)
        os.close(write)
