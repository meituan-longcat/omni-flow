"""Orderly exit releases owned IPC without bypassing resource tracking."""
from types import SimpleNamespace as NS

import pytest
import zmq
import zmq.asyncio

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import ShutdownReq, sock_recv
from sglang.srt.distributed.device_communicators.shm_broadcast import ShmRingBuffer, MessageQueue


def test_shutdown_dispatch_works_without_an_asyncio_loop():
    context = zmq.Context()
    receiver = context.socket(zmq.PAIR)
    sender = zmq.asyncio.Socket(context, zmq.PAIR)
    receiver.setsockopt(zmq.RCVTIMEO, 2000)
    receiver.bind('inproc://shutdown-test')
    sender.connect('inproc://shutdown-test')
    alive = [True]
    def join(timeout):
        assert timeout >= 0
        assert isinstance(sock_recv(receiver), ShutdownReq)
        alive[0] = False
    proc = NS(pid=123, is_alive=lambda: alive[0], join=join)
    owner = Engine.__new__(Engine)
    owner._scheduler_init_result = NS(scheduler_processes=[proc])
    owner.tokenizer_manager = NS(send_to_scheduler=sender)
    try:
        owner._shutdown_schedulers(timeout=2)
        assert not alive[0]
        # Closing the temporary sync view must not close the owner socket.
        assert not sender.closed
        owner._shutdown_schedulers(timeout=2)
    finally:
        sender.close(linger=0)
        receiver.close(linger=0)
        context.term()


def test_shared_memory_reader_close_does_not_unlink_creator():
    from multiprocessing.shared_memory import SharedMemory
    owner = ShmRingBuffer(1, 64, 2)
    name = owner.shared_memory.name
    reader = ShmRingBuffer(1, 64, 2, name=name)
    try:
        reader.close()
        reader.close()
        probe = SharedMemory(name=name)
        probe.close()
        owner.close()
        owner.close()
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    finally:
        reader.close()
        owner.close()


def test_queue_close_releases_live_references_without_gc():
    from multiprocessing.shared_memory import SharedMemory
    queue = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=64, max_chunks=2)
    buffer = queue.buffer
    name = buffer.shared_memory.name
    context = queue._context
    queue.close()
    queue.close()
    assert buffer.shared_memory is None and context.closed
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)


def test_exported_memory_view_preserves_owner_for_retry():
    from multiprocessing.shared_memory import SharedMemory
    owner = ShmRingBuffer(1, 64, 2)
    name = owner.shared_memory.name
    view = owner.shared_memory.buf[:1]
    try:
        with pytest.raises(BufferError):
            owner.close()
        assert owner.shared_memory is not None
        probe = SharedMemory(name=name)
        probe.close()
    finally:
        view.release()
        owner.close()
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=name)


def test_distributed_host_cleanup_keeps_communicators_alive(monkeypatch):
    from unittest.mock import Mock
    from sglang.srt.distributed import parallel_state
    queue = NS(close=Mock())
    communicator = object()
    group = NS(mq_broadcaster=queue, device_group=communicator)
    monkeypatch.setattr(parallel_state, '_groups', {'test': lambda: group})
    parallel_state.close_distributed_message_queues()
    parallel_state.close_distributed_message_queues()
    queue.close.assert_called_once()
    assert group.mq_broadcaster is None and group.device_group is communicator
