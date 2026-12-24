"""Startup-only transfer of one original SGLang socket to native IO.

The Python socket/library remain keepalives; no Python socket operation is
permitted after this function returns. Numerical output serialization remains
SGLang's explicit result boundary, while resource replies use ServiceV2 bytes.
"""
import ctypes


def bind_scheduler_socket(socket, *, duplex):
    import zmq
    from zmq.backend.cython import _zmq
    import omni_flow_data_flow_v2_native as native

    expected = zmq.DEALER if duplex else zmq.PUSH
    if socket.getsockopt(zmq.TYPE) != expected:
        raise TypeError("native scheduler transport requires its original DEALER/PUSH")
    library = ctypes.CDLL(_zmq.__file__)
    names = ("zmq_send", "zmq_msg_init", "zmq_msg_recv", "zmq_msg_data",
             "zmq_msg_size", "zmq_msg_close", "zmq_getsockopt", "zmq_errno")
    addresses = [ctypes.cast(getattr(library, name), ctypes.c_void_p).value
                 for name in names]
    return native.NativeSchedulerSocket((socket, library), socket.underlying,
        socket.getsockopt(zmq.FD), addresses, duplex)
