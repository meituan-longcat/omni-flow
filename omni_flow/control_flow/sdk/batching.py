"""Python business iterators and opaque values at native batching admission boundaries."""
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import asyncio
import inspect
from dataclasses import dataclass
from functools import wraps
from typing import Any
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.callbacks import close_async_iterator


DynamicBatchAdmission = native().DynamicBatchAdmission


@dataclass(frozen=True)
class _RoleBatchFrames:
    """Opaque Role business iterator for the native fixed batch workers."""
    frames: Any

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.frames.__anext__()

    async def aclose(self):
        await close_async_iterator(self.frames, native=native())



def _role_batch_callback(callback):
    """Project Role streams without changing generic one-frame callbacks.

    This only adapts the business result. The existing native owner performs
    iterator execution, cancellation and physical drain; no iteration runs here.
    """
    def project(value):
        if isinstance(value, _RoleBatchFrames):
            return value
        if inspect.isgenerator(value) or hasattr(value, '__aiter__'):
            return _RoleBatchFrames(value)
        return value

    @wraps(callback)
    def invoke(*args, **kwargs):
        # Native batching invokes this on its original business worker, so a
        # synchronous numerical callback/factory keeps its execution context.
        value = callback(*args, **kwargs)
        if inspect.isawaitable(value):
            async def projected():
                return project(await value)
            return projected()
        return project(value)

    return invoke


def _sync_frames(value):
    if inspect.isgenerator(value):
        try:
            yield from value
        finally:
            try:
                value.close()
            finally:
                value = None
    elif value is not None:
        try:
            yield value
        finally:
            value = None


async def _normalize_to_async_gen(result):
    """Convert opaque SDK return values; native workers drive sync iterators."""
    if inspect.isasyncgen(result):
        iterator = result.__aiter__()
        try:
            async for item in iterator:
                yield item
        finally:
            await close_async_iterator(iterator, native=native())
    elif inspect.isawaitable(result):
        value = await result
        if value is not None:
            yield value
    elif inspect.isgenerator(result):
        from omni_flow.utils.native_runtime.iterators import BusinessIterator
        stream = BusinessIterator(native(), result)
        try:
            async for value in stream:
                yield value
        finally:
            try:
                await stream.aclose()
            finally:
                stream = result = value = None
    elif result is not None:
        yield result


class DynamicBatchingManager:
    """Opaque business callback adapter for the native batch coordinator."""

    def __init__(self, interface_name, forward_fn, max_batch_size=32,
                 max_wait_ms=20.0, max_concurrent_batches=1, loop=None,
                 native_resources=None, batch_request_arg=False,
                 dispatch_immediately_when_idle=False):
        if batch_request_arg and native_resources is None:
            raise ValueError('batch_request_arg requires native_resources')
        self.interface_name = interface_name
        self.forward_fn = forward_fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.max_concurrent_batches = int(max_concurrent_batches)
        self.dispatch_immediately_when_idle = bool(dispatch_immediately_when_idle)
        if isinstance(forward_fn, native().RustImplementation):
            self._callback_host = None
            if self.dispatch_immediately_when_idle:
                self._native = native().DynamicBatchingManager(
                    forward_fn, max_batch_size, max_wait_ms, self.max_concurrent_batches,
                    interface_name, native_resources, None, True,
                )
            else:
                self._native = native().DynamicBatchingManager(
                    forward_fn, max_batch_size, max_wait_ms, self.max_concurrent_batches,
                    interface_name, native_resources, None,
                )
            return
        # This original shared host executes awaitable numerical callbacks.
        # Native batching owns admission, scheduling and its terminal drain.
        callback_host = (native().NativeAsyncLoop.from_loop(loop) if loop is not None
                         else native().NativeAsyncLoop())
        self._callback_host = callback_host

        async def drain(value, emitter):
            frame = iterator = None
            try:
                if inspect.isawaitable(value):
                    value = await value
                    if not isinstance(value, _RoleBatchFrames):
                        if value is not None:
                            if native_resources is None:
                                emitter.emit(value)
                            else:
                                await bridge_asyncio.call_native(
                                    emitter.emit_async, native().NativeCompletionPort, value=value)
                        value = None
                        emitter.finish()
                        return
                if isinstance(value, _RoleBatchFrames):
                    value = value.frames
                    if inspect.isgenerator(value):
                        emitter.transfer_iterator(value)
                        value = None
                        return
                if hasattr(value, '__aiter__'):
                    iterator = value.__aiter__()
                    try:
                        async for frame in iterator:
                            if native_resources is None:
                                emitter.emit(frame)
                            else:
                                await bridge_asyncio.call_native(
                                    emitter.emit_async, native().NativeCompletionPort, value=frame)
                            frame = None
                    finally:
                        await close_async_iterator(iterator, native=native())
                value = frame = iterator = None
                emitter.finish()
            except BaseException as error:
                value = frame = iterator = None
                emitter.fail(error)

        def callback(batch, emitter, batch_rid=None):
            value = (forward_fn(batch, batch_rid) if batch_request_arg
                     else forward_fn(batch))
            if isinstance(value, _RoleBatchFrames):
                if hasattr(value.frames, '__aiter__'):
                    return callback_host.submit(drain(value, emitter))
                value = value.frames
            if inspect.isasyncgen(value) or inspect.isawaitable(value):
                return callback_host.submit(drain(value, emitter))
            if native_resources is None and isinstance(value, dict):
                emitter.emit(value)
                emitter.finish()
                return None
            emitter.transfer_iterator(iter(_sync_frames(value)))

        try:
            if self.dispatch_immediately_when_idle:
                self._native = native().DynamicBatchingManager(
                    callback, max_batch_size, max_wait_ms, self.max_concurrent_batches,
                    interface_name, native_resources, callback_host, True,
                )
            else:
                self._native = native().DynamicBatchingManager(
                    callback, max_batch_size, max_wait_ms, self.max_concurrent_batches,
                    interface_name, native_resources, callback_host,
                )
        except BaseException:
            callback_host.close()
            raise

    @property
    def _pending_tasks(self):
        return self._native.pending_tasks()

    def enqueue(self, gc_id, session_id, meta, input_params, caller_loop,
                *, request_key=None, input_lease=None):
        request_key = request_key or RequestKey(str(session_id), str(gc_id))
        if not isinstance(request_key, RequestKey):
            raise TypeError('request_key must be RequestKey')
        if str(gc_id) != request_key.gc_id or str(session_id) != request_key.session_id:
            raise ValueError('gc_id/session_id do not match request_key')
        return self.enqueue_request(
            request_key, meta, input_params, caller_loop, input_lease=input_lease,
        )

    def enqueue_request(self, request_key, meta, input_params, caller_loop,
                        *, input_lease=None):
        if not isinstance(request_key, RequestKey):
            raise TypeError('request_key must be RequestKey')
        if self._native.stopped:
            raise RuntimeError('batch manager is closing')
        if input_lease is not None and not isinstance(input_lease, native().RequestResourceHold):
            raise TypeError('batch input_lease must be a native RequestResourceHold')
        future = self._native.enqueue_request(
            request_key, meta, input_params, input_lease,
        )
        return bridge_asyncio.wrap_future(future, loop=caller_loop)

    @property
    def _cancelled(self): return self._native

    def cancel_request(self, request_key):
        self._native.cancel_request(request_key)

    def stop(self):
        self._native.stop()

    async def close(self):
        # Native close includes accepted work, resource release and the same
        # business callback host. Observer cancellation keeps its physical fence.
        await bridge_asyncio.join_owned(bridge_asyncio.wrap_future(self._native.close()))

    @property
    def active_input_count(self):
        return self._native.active_input_count

    @property
    def _submission_counts(self):
        return self._native

    @property
    def _all_inputs_released(self):
        return self._native


class NoBatchingManager:
    def __init__(self, forward_one):
        self.forward_one = forward_one
        self._native = native().BatchingFence()

    @property
    def _cancelled(self): return self._native

    def cancel_request(self, request_key):
        self._native.cancel_request(request_key)

    def forget_request(self, request_key):
        self._native.forget_request(request_key)

    async def close(self):
        self._native.close()

    async def execute(self, request_key, meta, input_params):
        self._native.check(request_key)
        result = self.forward_one(request_key, meta, input_params)
        if inspect.isawaitable(result):
            result = await result
        self._native.check(request_key)
        return result


class ContinueBatchingManager(NoBatchingManager):
    async def iterate(self, request_key, meta, input_params):
        self._native.check(request_key)
        value = self.forward_one(request_key, meta, input_params)
        if inspect.isasyncgen(value):
            try:
                async for frame in value:
                    self._native.check(request_key)
                    yield frame
            finally:
                await close_async_iterator(value, native=native())
        elif inspect.isawaitable(value):
            value = await value
            if value is not None:
                self._native.check(request_key)
                yield value
        else:
            for frame in _sync_frames(value):
                self._native.check(request_key)
                yield frame


__all__ = ['DynamicBatchAdmission', 'DynamicBatchingManager', 'NoBatchingManager', 'ContinueBatchingManager']
