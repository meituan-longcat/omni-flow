"""Engine startup recovery joins the real native RPC owner before releasing IPC."""
import threading

import zmq
import omni_flow_data_flow_v2_native as native

from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket, ExclusivelyOwnedSocket
from sglang.srt.entrypoints.engine import Engine


def test_failed_startup_shutdown_waits_for_real_accepted_reply():
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    arrived, release, closing, closed = (threading.Event() for _ in range(4))
    failures, replies = [], []

    def peer():
        peer_context = zmq.Context()
        channel = peer_context.socket(zmq.DEALER)
        channel.setsockopt(zmq.RCVTIMEO, 5000)
        channel.setsockopt(zmq.SNDTIMEO, 5000)
        channel.connect(f"tcp://127.0.0.1:{port}")
        try:
            frames = channel.recv_multipart()
            arrived.set()
            assert release.wait(5)
            channel.send_multipart(frames)
        except BaseException as error:
            failures.append(error)
        finally:
            channel.close(linger=1000)
            peer_context.term()

    transport = NativeRpcSocket(native, socket)
    engine = object.__new__(Engine)
    engine._attached = False
    engine.tokenizer_manager = None
    engine._owned_processes = []
    engine._startup_cleanup_pending = True
    engine._native_worker_shutdown_required = True
    engine._native_rpc_transport = transport
    engine.send_to_rpc = ExclusivelyOwnedSocket()
    engine._rpc_context = context

    def request():
        try:
            replies.append(transport.request(b"accepted"))
        except BaseException as error:
            failures.append(error)

    def shutdown():
        try:
            closing.set()
            engine.shutdown()
        except BaseException as error:
            failures.append(error)
        finally:
            closed.set()

    peer_thread = threading.Thread(target=peer)
    request_thread = threading.Thread(target=request)
    close_thread = threading.Thread(target=shutdown)
    peer_thread.start()
    request_thread.start()
    try:
        assert arrived.wait(5)
        close_thread.start()
        assert closing.wait(5)
        assert not closed.wait(.05), "startup recovery retired an accepted RPC early"
        assert not socket.closed and not context.closed
        release.set()
        assert closed.wait(5)
    finally:
        release.set()
        for thread in (peer_thread, request_thread, close_thread):
            if thread.ident is not None:
                thread.join(6)
                assert not thread.is_alive()
        if not closed.is_set():
            transport.close()
            context.term()
    assert not failures
    assert replies == [b"accepted"]
    assert socket.closed and context.closed
    assert engine._native_rpc_transport is None
    assert not engine._startup_cleanup_pending
    engine.shutdown()
