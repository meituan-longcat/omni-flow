"""Thin libzmq adapter; readiness and physical observation use the native bridge."""
from .asyncio import call_native
from .calls import run_owned


async def request_reply(native, socket, message):
    """Exchange on an exclusively owned REQ socket, draining after cancellation.

    The caller serializes complete exchanges. Register the notification FD
    before inspecting EVENTS: libzmq uses edge notifications, whose bytes must
    only be consumed by libzmq. NativeFdReadiness never reads that descriptor.
    """
    import zmq

    async def exchange():
        readiness = native.NativeFdReadiness(socket.getsockopt(zmq.FD))

        async def perform(event, operation):
            while True:
                if socket.getsockopt(zmq.EVENTS) & event:
                    try:
                        return operation()
                    except zmq.Again:
                        pass
                await call_native(readiness.readable_async, native.NativeCompletionPort)

        await perform(zmq.POLLOUT, lambda: socket.send_pyobj(message, flags=zmq.DONTWAIT))
        return await perform(zmq.POLLIN, lambda: socket.recv_pyobj(flags=zmq.DONTWAIT))

    return await run_owned(exchange)
