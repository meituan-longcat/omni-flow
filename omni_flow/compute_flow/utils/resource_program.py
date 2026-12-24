"""Compute programs that suspend at native resource boundaries.

The generator contains only compute/adapter work and yields shared bridge calls.
Synchronous callers retain their calling thread; asynchronous callers use the
existing pinned business session and owned Rust Futures. This module does not
create an executor, resource owner, or cancellation mechanism.
"""

from functools import wraps, partial
import sys
from contextvars import ContextVar
from contextlib import contextmanager

_cuda_context = ContextVar("compute_cuda_context", default=None)

from omni_flow.utils.native_runtime.hook_adapters import async_implementation
from omni_flow.utils.native_runtime.calls import run, run_async


def resource_program(program=None, *, owner_session=None):
    """Expose one generator as an explicitly paired sync/async compute method.

    Assign ``method_async = method.asynchronous`` beside the decorated method.
    Exact method identity preserves real subclass/instance overrides. Closing
    over the original program also preserves ``super()`` without redispatching
    a base implementation into a derived program. When owner_session names an
    instance's NativeBusinessSession, async compute continuations share that
    native owner. Resource waits still suspend outside the compute worker.
    Synchronous callers retain their existing serialized caller contract.
    """
    if program is None:
        return partial(resource_program, owner_session=owner_session)

    @wraps(program)
    def synchronous(*args, **kwargs):
        return run(program(*args, **kwargs))

    @async_implementation(synchronous)
    @wraps(program)
    async def asynchronous(*args, **kwargs):
        import omni_flow_data_flow_v2_native as native

        try:
            return await _run_compute_program(program(*args, **kwargs), native,
                business_session=getattr(args[0], owner_session) if owner_session is not None else None)
        except BaseException as error:
            # run_async has joined submitted work and closed the program on its
            # compute owner. Keep stack locations, but do not make diagnostic
            # frames additional owners of borrowed inputs after that fence.
            import traceback
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            args = kwargs = None

    asynchronous.__name__ = program.__name__ + "_async"
    synchronous.steps = program
    synchronous.asynchronous = asynchronous
    return synchronous


def is_default_resource_program_async(callback, default_sync):
    """Recognize this generated adapter across Ray/cloudpickle boundaries.

    Ray may serialize the generated async function by value while importing
    its declared synchronous hook by reference. Identity alone then rejects
    the same adapter. Verify the generated body, declared hook, owner policy
    and shared runner; ordinary async overrides remain distinct.
    """
    from omni_flow.utils.native_runtime.hook_adapters import is_default_hook, _declared_sync
    expected = getattr(default_sync, "asynchronous", None)
    if callback is None or expected is None:
        return False
    function = getattr(callback, "__func__", callback)
    while hasattr(function, "__wrapped__") and is_default_hook(function, function.__wrapped__):
        function = function.__wrapped__
    if function is expected:
        return True
    if (getattr(function, "__code__", None) != expected.__code__
            or not is_default_hook(_declared_sync(function), default_sync)
            or function.__globals__.get("_run_compute_program") is not _run_compute_program):
        return False
    actual_cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
    expected_cells = dict(zip(expected.__code__.co_freevars, expected.__closure__ or ()))
    return actual_cells["owner_session"].cell_contents == expected_cells["owner_session"].cell_contents


async def _run_compute_program(body, native, *, business_session=None, business_steps=True):
    # Keep ContextVar out of decorator closures. Ray serializes decorated
    # methods by value; this module-level helper is imported by reference.
    from omni_flow.utils.native_runtime.calls import current_business_session
    context = _cuda_context.get() or _capture_cuda_context()
    business = business_session or current_business_session()
    if not business_steps and business is None:
        business = native.NativeBusinessSession()
    if context is None:
        return await run_async(body, native, business_session=business, business_steps=business_steps)
    if not isinstance(business, _CudaBusinessSession) or business.context != context:
        business = _CudaBusinessSession(business or native.NativeBusinessSession(), context)
    token = _cuda_context.set(context)
    try:
        return await run_async(_CudaProgram(body, *context), native,
                               business_session=business, business_steps=business_steps)
    finally:
        _cuda_context.reset(token)


def _invoke_cuda(context, callback, args):
    backend, device, stream = context
    with backend.device_context(device), backend.stream_context(stream):
        return callback(*args)


class _CudaBusinessSession:
    """Reuse the bridge's actual pinned worker, including nested adapter work."""
    def __init__(self, session, context):
        self.session, self.context = session, context

    def call_async(self, *, callback, args, **kwargs):
        return self.session.call_async(callback=_invoke_cuda,
            args=(self.context, callback, args), **kwargs)

    def call_owned_async(self, *, callback, args, **kwargs):
        return self.session.call_owned_async(callback=_invoke_cuda,
            args=(self.context, callback, args), **kwargs)

    def export_native_executor(self):
        return self.session.export_native_executor()

    @contextmanager
    def native_callback_scope(self):
        backend, device, stream = self.context
        with backend.device_context(device), backend.stream_context(stream):
            yield


class _CudaAwaitable:
    """Restore TLS only while a coroutine advances, never across suspension."""
    def __init__(self, coroutine, context):
        self.coroutine, self.context = coroutine, context

    def __await__(self):
        return (yield from _CudaIterator(self.coroutine.__await__(), self.context))


class _CudaIterator:
    def __init__(self, iterator, context):
        self.iterator, self.context = iterator, context

    def __iter__(self):
        return self

    def __next__(self):
        return self.send(None)

    def send(self, value):
        return _invoke_cuda(self.context, self.iterator.send, (value,))

    def throw(self, *error):
        return _invoke_cuda(self.context, self.iterator.throw, error)

    def close(self):
        return _invoke_cuda(self.context, self.iterator.close, ())


class _CudaAdapterCall:
    def __init__(self, call, context):
        self.call, self.context = call, context

    async def run_async(self, native, business, owners):
        return await _CudaAwaitable(self.call.run_async(native, business, owners), self.context)


class _CudaProgram:
    def __init__(self, body, backend, device, stream):
        self.body, self.backend, self.device, self.stream = body, backend, device, stream

    def _invoke(self, name, *args):
        from omni_flow.utils.native_runtime.calls import AdapterCall, BusinessCall
        context = (self.backend, self.device, self.stream)
        # send/throw/close already run inside the shared CUDA business session.
        # Only async adapter continuations need a separate per-step TLS scope.
        value = getattr(self.body, name)(*args)
        return _CudaAdapterCall(value, context) if isinstance(value, (AdapterCall, BusinessCall)) else value

    def send(self, value):
        return self._invoke("send", value)

    def throw(self, error):
        return self._invoke("throw", error)

    def close(self):
        return self._invoke("close")


class _RuntimeStreamScope:
    """Lightweight device/stream context adapter for module-level accelerator runtimes."""

    __slots__ = ("_runtime",)

    def __init__(self, runtime):
        self._runtime = runtime

    def device_context(self, device):
        return self._runtime.device(device)

    def stream_context(self, stream):
        return self._runtime.stream(stream)

    def __eq__(self, other):
        return isinstance(other, _RuntimeStreamScope) and self._runtime is other._runtime


def _capture_cuda_context(device=None):
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    cuda = getattr(torch, "cuda", None)
    if device is not None:
        from omni_flow.compute_flow.utils.device import (
            _parse_device_spec,
            try_get_device_backend,
        )
        device_type, index = _parse_device_spec(device)
        if device_type in ("cpu", "meta"):
            return None
        if device_type == "cuda":
            if cuda is None or not cuda.is_initialized():
                return None
            resolved_index = index if index is not None else cuda.current_device()
            return _RuntimeStreamScope(cuda), resolved_index, cuda.current_stream(resolved_index)
        backend = try_get_device_backend(device_type)
        if backend is None or not backend.is_available() or not backend.supports_streams():
            return None
        resolved = device if index is not None else backend.current_device()
        stream = backend.current_stream(resolved)
        return (backend, resolved, stream) if stream is not None else None
    if cuda is not None and cuda.is_initialized():
        resolved_index = cuda.current_device()
        return _RuntimeStreamScope(cuda), resolved_index, cuda.current_stream(resolved_index)
    from omni_flow.compute_flow.utils.device import iter_initialized_accelerator_backends

    for backend in iter_initialized_accelerator_backends():
        if backend.device_type == "cuda" or not backend.supports_streams():
            continue
        resolved = backend.current_device()
        stream = backend.current_stream(resolved)
        if stream is not None:
            return backend, resolved, stream
    return None


@contextmanager
def capture_compute_context(*, reuse_existing=False, device=None):
    """Snapshot CUDA context without keeping a TLS scope across suspension.

    Async adapters reuse a context already exported by their compute host.
    A synchronous host captures its current thread by default.
    """
    if reuse_existing and device is not None:
        raise ValueError("explicit device cannot be combined with reuse_existing")
    context = _cuda_context.get() if reuse_existing else None
    token = _cuda_context.set(context or _capture_cuda_context(device))
    try:
        yield
    finally:
        _cuda_context.reset(token)


def bind_compute_context(callback, args=()):
    """Capture numerical CUDA TLS for one cross-thread synchronous callback."""
    context = _cuda_context.get() or _capture_cuda_context()
    if context is not None:
        return _invoke_cuda, (context, callback, args)
    return callback, args


def bind_native_compute(callback, args=(), *, business_session):
    """Adapt numerical CUDA context to the shared versioned executor ABI."""
    callback, args = bind_compute_context(callback, args)
    return business_session.export_native_executor(), callback, args


def _clear_exception_chain_frames(error: BaseException) -> None:
    import traceback

    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        traceback.clear_frames(current.__traceback__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


async def invoke_compute_async(callback, args=(), *, kwargs=None, business_session=None):
    """Run pure computation with owned completion and the caller's CUDA context.

    A retained business_session keeps repeated calls on one compute owner.
    Resource IO belongs in native async adapters, never in this callback.
    """
    from functools import partial
    from omni_flow.utils.native_runtime.calls import business_call
    import omni_flow_data_flow_v2_native as native
    def program():
        return (yield business_call(partial(callback, *args, **(kwargs or {}))))
    try:
        # This generator only describes one call: it performs no computation.
        # Dispatch the actual callback on its native owner, without dispatching
        # the wrapper's send/close as additional compute work.
        return await _run_compute_program(program(), native, business_session=business_session,
                                          business_steps=False)
    except BaseException as error:
        # Owned work has drained before its exception reaches this boundary.
        _clear_exception_chain_frames(error)
        raise
    finally:
        callback = args = kwargs = None


def compute_call(callback, *args):
    """One synchronous computation on the shared worker with its CUDA context.

    Adapter bookkeeping can stay on its owner loop while this pure CPU/GPU
    step reuses the normal owned business call and cancellation drain.
    """
    from omni_flow.utils.native_runtime.calls import business_call
    context = _cuda_context.get() or _capture_cuda_context()
    if context is None:
        return business_call(callback, *args)
    return business_call(_invoke_cuda, context, callback, args)
