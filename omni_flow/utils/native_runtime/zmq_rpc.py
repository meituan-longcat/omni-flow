"""Exclusive libzmq handoff to the shared native correlated RPC actor."""
import ctypes

from .asyncio import call_native_owned


class NativeRpcSocket:
    def __init__(self, native, socket, *, peer_ready_timeout_ms=0):
        import zmq
        from zmq.backend.cython import _zmq
        # Resolve against pyzmq's own extension/dependency namespace. A system
        # libzmq can have a different ABI/context from this socket's library.
        library = ctypes.CDLL(_zmq.__file__)
        names = ("zmq_send", "zmq_msg_init", "zmq_msg_recv", "zmq_msg_data",
                 "zmq_msg_size", "zmq_msg_close", "zmq_getsockopt", "zmq_errno")
        if socket.getsockopt(zmq.TYPE) == zmq.ROUTER:
            names += ('zmq_setsockopt',)
        addresses = [ctypes.cast(getattr(library, name), ctypes.c_void_p).value for name in names]
        self._native = native
        self._socket = socket
        options = {'routed': True} if socket.getsockopt(zmq.TYPE) == zmq.ROUTER else {}
        if peer_ready_timeout_ms:
            options['peer_ready_timeout_ms'] = peer_ready_timeout_ms
        self._actor = native.NativeZmqRpc((socket, library), socket.underlying,
                                         socket.getsockopt(zmq.FD), addresses, **options)

    async def request_async(self, payload):
        return await self._request_async(self._actor.request_async, payload=payload)

    async def request_group_async(self, payload, participants):
        # Participant validation, reply identity, deduplication and physical
        # completion all belong to the same native socket actor.
        return await self._request_async(self._actor.request_group_async,
            payload=payload, participants=participants)

    async def _request_async(self, method, **parameters):
        try:
            return await call_native_owned(method,
                self._native.NativeCompletionPort, **parameters)
        except BaseException as error:
            # Owned completion preserves observer cancellation as the outer
            # error. An unconfirmed physical reply must still reach callers as
            # such, so they retain resource owners instead of retiring them.
            cause = error
            seen = set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if isinstance(cause, self._native.NativeRpcUnconfirmed):
                    if cause is error:
                        raise
                    raise self._native.NativeRpcUnconfirmed(str(cause)) from error
                cause = cause.__cause__ or cause.__context__
            raise

    def request(self, payload):
        return self._actor.request(payload)

    async def close_async(self):
        # The actor already owns an async physical-join Future. Keep socket
        # ownership on cancellation/failure so a later close can reconcile it.
        await call_native_owned(self._actor.close_async,
            self._native.NativeCompletionPort)
        self._socket.close(linger=0)

    def close(self):
        # Native close joins every accepted physical response before allowing
        # Python/libzmq to close the original descriptor/context.
        self._actor.close()
        self._socket.close(linger=0)


class ExclusivelyOwnedSocket:
    """Reject accidental Python IO after native ownership was transferred."""
    def __getattr__(self, name):
        raise RuntimeError("RPC socket is exclusively owned by the native multiplexer")
