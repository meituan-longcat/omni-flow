"""Original sockets and typed codec boundaries, never simulated MM fences."""
import select

import msgspec
import pytest
import zmq


def test_original_duplex_socket_is_read_once_and_preserves_native_control_route():
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
    context = zmq.Context()
    raw = context.socket(zmq.DEALER)
    peer = context.socket(zmq.DEALER)
    endpoint = "inproc://original-native-rpc-boundary"
    raw.bind(endpoint)
    peer.connect(endpoint)
    peer.setsockopt(zmq.RCVTIMEO, 5000)
    peer.setsockopt(zmq.SNDTIMEO, 5000)
    owned = bind_scheduler_socket(raw, duplex=True)
    ingress = native.NativeSchedulerRpcIngress([0], 0, owned, stage_local=True)
    try:
        correlation = (19).to_bytes(8, "little")
        peer.send_multipart([correlation, msgspec.msgpack.encode([
            "RpcReqInput", "original", "return-ipc", "prepare", {"nested": [1, None]}, None, True])])
        assert select.select([owned.fileno()], [], [], 5)[0]
        assert ingress.drain(0) == []
        requests = ingress.drain(1)
        assert len(requests) == 1 and type(requests[0]) is native.NativeRpcRequest
        request = requests[0]
        assert (request.rid, request.http_worker_ipc, request.method,
                request.parameters, request.rpc_correlation, request.rpc_stage_local) == (
                    "original", "return-ipc", "prepare", {"nested": [1, None]}, correlation, True)
        assert ingress.drain(1) == []
        request.send_response(owned, True, "accepted", [b"rank-result"])
        returned = peer.recv_multipart()
        assert returned[0] == correlation
        assert msgspec.msgpack.decode(returned[1]) == [
            "RpcReqOutput", "original", "return-ipc", True, "accepted", [b"rank-result"]]
    finally:
        owned.close()
        del ingress, owned
        raw.close(linger=0)
        peer.close(linger=0)
        context.term()


def test_numerical_sender_keeps_original_push_acceptance_interface():
    from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
    context = zmq.Context()
    raw, peer = context.socket(zmq.PUSH), context.socket(zmq.PULL)
    raw.bind("inproc://original-native-push-boundary")
    peer.connect("inproc://original-native-push-boundary")
    peer.setsockopt(zmq.RCVTIMEO, 5000)
    owned = bind_scheduler_socket(raw, duplex=False)
    try:
        with pytest.raises(ValueError, match="complete"):
            owned.send(b"not-submitted", flags=zmq.NOBLOCK)
        owned.send(b"numerical-result")
        assert peer.recv() == b"numerical-result"
    finally:
        owned.close()
        del owned
        raw.close(linger=0)
        peer.close(linger=0)
        context.term()
