"""Drive one adapter program through synchronous or native asynchronous calls.

Adapter programs contain boundary conversion and ownership bookkeeping. Compute
programs opt into pinned business steps. IO calls must supply their native async
entry explicitly; synchronous user overrides remain explicit business callbacks.
"""
from dataclasses import dataclass
import asyncio
import inspect
import contextvars
from contextlib import contextmanager

# Weak native callback metadata only; the original Rust owner decides liveness.
_native_close_callback = contextvars.ContextVar("native_close_callback", default=())

_native_dispatch_activity = contextvars.ContextVar("native_dispatch_activity_v1", default=None)

_active_owner = contextvars.ContextVar("native_operation_owner", default=None)
_active_business = contextvars.ContextVar("native_compute_business", default=None)

from .asyncio import call_native, join_owned, completion_scope
from .gates import capture_business_ownership, invoke_with_ownership, owned_task_scope


def current_business_session():
    """Borrow this owned adapter chain's pinned compute session, if present."""
    return _active_business.get()


@contextmanager
def business_session_scope(native):
    """Keep compatibility hook phases on their existing owned business lane.

    This is an adapter affinity scope, not a separate cancellation owner.
    Each asynchronous operation still joins its native physical completion.
    """
    session = _active_business.get()
    if session is None:
        session = native.NativeBusinessSession()
    token = _active_business.set(session)
    try:
        yield
    finally:
        _active_business.reset(token)


def create_callback_task(coroutine, *, context=None):
    """Start an accepted async callback on its owner loop without a ready hop.

    Keep a separate Task and context, and respect caller-installed factories.
    This is only for declared async callbacks; synchronous business stays on
    its pinned worker. Cancellation/drain remain owned by the dispatcher.
    """
    loop = asyncio.get_running_loop()
    if hasattr(asyncio, "eager_task_factory") and loop.get_task_factory() is None:
        return asyncio.Task(coroutine, loop=loop, context=context, eager_start=True)
    return loop.create_task(coroutine, context=context)


def normalize_dispatch_awaitable(value):
    """Preserve existing Future ownership; adapt new coroutine callbacks."""
    if asyncio.iscoroutine(value):
        return create_callback_task(value)
    return asyncio.ensure_future(value)


def invoke_on_loop_in_context(context, callback, args=(), kwargs=None):
    """Adapt a native-dispatched business callback in its caller's context.

    The dispatcher owns cancellation and physical completion. This function
    only restores contextvars and creates the actual owner-loop awaitable.
    Sequential callbacks may reuse the context; concurrent requests must use
    independent captures.
    """
    activity = _native_dispatch_activity.get()
    if activity is not None:
        return activity.invoke(context, callback, args, kwargs)
    return _invoke_on_loop_in_context(context, callback, args, kwargs)


def _invoke_on_loop_in_context(context, callback, args=(), kwargs=None):
    import inspect
    value = context.run(callback, *args, **(kwargs or {}))
    if asyncio.isfuture(value):
        return value
    if asyncio.iscoroutine(value):
        return create_callback_task(value, context=context)
    if inspect.isawaitable(value):
        async def resolve():
            return await value
        return create_callback_task(resolve(), context=context)
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


@dataclass(frozen=True)
class NativeCall:
    target: object
    name: str
    kwargs: dict

    def run(self):
        return getattr(self.target, self.name)(**self.kwargs)

    async def run_async(self, native, business, owners):
        return await call_native(getattr(self.target, self.name + '_async'),
                                 native.NativeCompletionPort, **self.kwargs)


@dataclass(frozen=True)
class BusinessCall:
    callback: object
    args: tuple

    def run(self):
        import inspect
        value = self.callback(*self.args)
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            raise TypeError('async business hook requires the async adapter API')
        return value

    async def run_async(self, native, business, owners):
        # The native program owns this callback through physical completion.
        # Observer cancellation cannot interrupt its accepted resource work.
        import inspect
        from .callbacks import is_async_callable
        if is_async_callable(self.callback):
            with owned_task_scope(owners):
                value = self.callback(*self.args)
                return await value if inspect.isawaitable(value) else value
        value = await call_native(business.call_async, native.NativeCompletionPort,
                                  callback=invoke_with_ownership,
                                  args=(owners, self.callback, self.args))
        return await value if inspect.isawaitable(value) else value



@dataclass(frozen=True)
class PairedBusinessCall(BusinessCall):
    kwargs: dict

    def run(self):
        from functools import partial
        return BusinessCall(partial(self.callback, **self.kwargs), self.args).run()

    async def run_async(self, native, business, owners):
        from .hook_adapters import paired_async_callback
        callback = paired_async_callback(self.callback) or self.callback
        from functools import partial
        return await BusinessCall(partial(callback, **self.kwargs), self.args).run_async(native, business, owners)


def paired_business_call(callback, *args, **kwargs):
    """Use a verified compute/resource pair; preserve ordinary user callbacks."""
    return PairedBusinessCall(callback, args, kwargs)


@dataclass(frozen=True)
class AdapterCall(NativeCall):
    args: tuple = ()

    def run(self):
        return getattr(self.target, self.name)(*self.args, **self.kwargs)

    async def run_async(self, native, business, owners):
        resolver = getattr(self.target, 'native_async_method', None)
        if resolver is not None:
            asynchronous = resolver(self.name)
            if asynchronous is None:
                raise TypeError(f'{type(self.target).__name__}.{self.name} requires an explicit async adapter; synchronous IO fallback is disabled')
        else:
            asynchronous = getattr(self.target, self.name + '_async')
        return await asynchronous(*self.args, **self.kwargs)


@dataclass(frozen=True)
class CompletionCall:
    future: object

    def run(self):
        return self.future.result()

    async def run_async(self, native, business, owners):
        from concurrent.futures import Future
        if isinstance(self.future, Future):
            return await asyncio.wrap_future(self.future)
        return await call_native(self.future.result_async, native.NativeCompletionPort)


@dataclass(frozen=True)
class ParallelCalls:
    """Execute independent adapter/native calls concurrently in async mode."""

    calls: tuple

    def run(self):
        return tuple(call.run() for call in self.calls)

    async def run_async(self, native, business, owners):
        if not self.calls:
            return ()
        if len(self.calls) == 1:
            return (await self.calls[0].run_async(native, business, owners),)
        return tuple(
            await asyncio.gather(
                *(call.run_async(native, business, owners) for call in self.calls)
            )
        )


def overridable_adapter_call(target, name, default, /, *args, **kwargs):
    """Use native async adaptation only for the verified default sync hook.

    An explicit user override remains business code even when the class also
    inherits an async entry. It must not be silently bypassed by that entry.
    """
    from functools import partial
    from .hook_adapters import is_default_hook
    callback = getattr(target, name)
    if is_default_hook(callback, default):
        return adapter_call(target, name, *args, **kwargs)
    return business_call(partial(callback, *args, **kwargs))


def adapter_call(target, name, /, *args, **kwargs):
    return AdapterCall(target, name, kwargs, args)


def required_async_call(target, name, /, *args, **kwargs):
    """Bind an async-only business hook on the existing native program owner."""
    from functools import partial
    from .hook_adapters import require_async_override
    callback = require_async_override(target, name)
    return business_call(partial(callback, **kwargs), *args)


def completion_call(future):
    return CompletionCall(future)

def native_call(target, name, /, **kwargs):
    return NativeCall(target, name, kwargs)


def business_call(callback, *args):
    return BusinessCall(callback, args)


def parallel_calls(*calls):
    """Run independent adapter calls concurrently on the owner event loop."""
    return ParallelCalls(tuple(calls))


def run(program):
    """Blocking API: business remains on its calling thread."""
    value = None
    failure = None
    try:
        while True:
            try:
                call = program.throw(failure) if failure is not None else program.send(value)
            except StopIteration as done:
                return done.value
            failure = None
            try:
                value = call.run()
            except BaseException as error:
                failure = error
    finally:
        program.close()
        program = call = value = failure = None


async def run_owned(operation):
    """Join a serial async operation, reusing only this Task's ownership barrier.

    A nested adapter may execute in the accepted physical body directly. A
    separately scheduled child must establish its own barrier: inherited
    ContextVars alone never grant cancellation or keyed-gate ownership.
    """
    try:
        return await _run_owned(operation, capture_business_ownership())
    finally:
        operation = None


async def _run_owned(operation, owners):
    # Only the actual accepted callback has a Python Task. Rust owns its
    # completion and cancellation barrier, including late successful results.
    from omni_flow.control_flow import native as load_native
    async def invoke_operation():
        return await operation()
    def program():
        return (yield business_call(invoke_operation))
    try:
        if _active_owner.get() is asyncio.current_task():
            return await operation()
        return await run_async(program(), load_native())
    finally:
        operation = owners = None


async def run_async(program, native, *, business_session=None, business_steps=False):
    """Adapt business steps; the shared Rust Future drives and closes the program."""
    from .asyncio import CallbackDispatcher, await_native
    owners = capture_business_ownership()
    business = business_session or _active_business.get()
    if business_steps and business is None:
        business = native.NativeBusinessSession()
    context = contextvars.copy_context()
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native.NativeDispatchPort,
                                    native.NativeCompletionPort)

    def step(value, failure):
        try:
            return False, program.throw(failure) if failure is not None else program.send(value)
        except StopIteration as done:
            return True, done.value

    def adapt_step(callback, args):
        token = _active_business.set(business)
        try:
            with owned_task_scope(owners):
                return invoke_with_ownership(owners, callback, args)
        finally:
            _active_business.reset(token)

    def on_worker(callback, args):
        scope = getattr(business, "native_callback_scope", None)
        if scope is not None:
            with scope():
                return adapt_step(callback, args)
        return adapt_step(callback, args)

    def advance(value, failure):
        if business_steps:
            return on_worker(step, (value, failure))
        return context.run(adapt_step, step, (value, failure))

    def close():
        if business_steps:
            return on_worker(program.close, ())
        return context.run(adapt_step, program.close, ())

    async def invoke(call):
        nonlocal business
        if business is None:
            from .callbacks import is_async_callable
            if isinstance(call, NativeCallbackCall) or (isinstance(call, BusinessCall)
                    and not is_async_callable(call.callback)):
                business = native.NativeBusinessSession()
        owner_token = _active_owner.set(asyncio.current_task())
        business_token = _active_business.set(business)
        try:
            with owned_task_scope(owners):
                return await call.run_async(native, business, owners)
        finally:
            _active_business.reset(business_token)
            _active_owner.reset(owner_token)
            call = None

    def dispatch(call):
        return create_callback_task(invoke(call), context=context)

    pending = None
    try:
        with completion_scope(native.NativeCompletionPort) as port:
            try:
                pending = native.run_resource_program_async(event_loop=asyncio.get_running_loop(),
                    port=port, dispatcher=dispatcher.port, advance=advance, invoke=dispatch,
                    close=close, generator=inspect.isgenerator(program),
                    executor=business.export_native_executor() if business_steps else None)
                await await_native(pending)
                return pending._take_result()
            finally:
                # Keep the same completion port through callback drain; closing
                # it first would allocate another port solely for finalization.
                await dispatcher.close()
    except BaseException as error:
        import traceback
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        pending = program = owners = native = business_session = business = context = None


def paired_adapter_call(target, name, /, *args, **kwargs):
    """Retain real overrides; only explicitly paired hooks may bypass sync IO."""
    from functools import partial
    from .hook_adapters import paired_async_hook
    if paired_async_hook(target, name) is not None:
        return adapter_call(target, name, *args, **kwargs)
    return business_call(partial(getattr(target, name), *args, **kwargs))


async def invoke_adapter_async(target, name, default, native, /, *args, **kwargs):
    """Invoke a verified async adapter or a real user override via one owner."""
    def program():
        return (yield overridable_adapter_call(target, name, default, *args, **kwargs))
    return await run_async(program(), native)


async def invoke_business(native, callback, args=(), *, kwargs=None, stream=False, iterator_observer=None):
    """Invoke an actual Python hook with its declared loop/worker contract.

    Sync bodies and optional synchronous iterators share a pinned session.
    This adapter is for user code, never a fallback for native IO methods.
    """
    import inspect
    from collections.abc import Iterable, Mapping
    from .asyncio import call_business
    from .iterators import BusinessIterator
    from .callbacks import is_async_callable

    value = session = invoke = None
    try:
        kwargs = {} if kwargs is None else kwargs
        if is_async_callable(callback):
            value = callback(*args, **kwargs)
        else:
            session = _active_business.get() or native.NativeBusinessSession()
            value = None
            def invoke():
                nonlocal value
                value = callback(*args, **kwargs)
                if (stream and isinstance(value, Iterable)
                        and not isinstance(value, (Mapping, str, bytes, bytearray))):
                    value = BusinessIterator(native, value, session, observer=iterator_observer)
            try:
                await call_business(session, native.NativeCompletionPort, invoke)
            except BaseException:
                try:
                    if isinstance(value, BusinessIterator):
                        await value.aclose()
                    elif inspect.iscoroutine(value):
                        value.close()
                    elif inspect.isasyncgen(value):
                        await value.aclose()
                finally:
                    value = callback = args = kwargs = invoke = session = iterator_observer = None
                raise
        if inspect.isawaitable(value):
            value = await value
        if (stream and isinstance(value, Iterable)
                and not isinstance(value, (Mapping, str, bytes, bytearray))):
            # Async hooks may return a synchronous producer. BusinessIterator
            # defers __iter__, next and close to one pinned session; no opaque
            # iterator method runs while normalizing the result on this loop.
            value = BusinessIterator(native, value, session or _active_business.get(), observer=iterator_observer)
        return value
    finally:
        value = callback = args = kwargs = invoke = session = iterator_observer = None


async def invoke_paired_async(native, target, name, args=(), *, kwargs=None):
    """Use an explicitly paired adapter; preserve actual user overrides."""
    from .hook_adapters import paired_async_hook
    asynchronous = paired_async_hook(target, name)
    if asynchronous is not None:
        return await asynchronous(*args, **(kwargs or {}))
    return await invoke_business(native, getattr(target, name), args, kwargs=kwargs)


def resolve_memory_method(target, name):
    """Resolve the declared MM async capability, including native bindings."""
    resolver = getattr(target, 'native_async_method', None)
    return resolver(name) if resolver is not None else getattr(target, name + '_async', None)


async def invoke_memory_method(native, target, name, args=(), *, kwargs=None):
    """Await the actual MM async entry; never run synchronous MM on a worker."""
    asynchronous = resolve_memory_method(target, name)
    if asynchronous is None:
        raise TypeError(f'{type(target).__name__}.{name} requires an explicit async MM adapter; synchronous IO fallback is disabled')
    return await asynchronous(*args, **(kwargs or {}))


@dataclass(frozen=True)
class NativeCallbackCall(NativeCall):
    """Native orchestration with callbacks on this chain's existing session.

    The exported C ABI retains the actual session across extension boundaries;
    accepted IO/callback work completes before the owned driver observes cancel.
    Synchronous calls keep their caller's business thread and gate ownership.
    """
    async_callbacks: bool = False

    def run(self):
        if self.async_callbacks:
            raise TypeError('async business hook requires the async adapter API')
        return super().run()

    async def run_async(self, native, business, owners):
        from .asyncio import CallbackDispatcher
        session = business or native.NativeBusinessSession()
        dispatcher = (CallbackDispatcher(asyncio.get_running_loop(), native.NativeDispatchPort,
                                        native.NativeCompletionPort) if self.async_callbacks else None)
        try:
            return await call_native(getattr(self.target, self.name + '_async'),
                native.NativeCompletionPort, executor=session.export_native_executor(),
                callback_owners=owners, dispatcher=dispatcher.port if dispatcher else None,
                callback_scope=getattr(session, "native_callback_scope", None),
                **self.kwargs)
        finally:
            if dispatcher is not None:
                await dispatcher.close()


class NativeSubmission:
    """Opaque native work plus the lifetime of its actual business callbacks.

    Submission must atomically return its owned receipt or fail before accepting
    work. The receipt exposes join_async; no Python driver task is created.
    """
    def __init__(self, receipt, native, dispatcher, business):
        self.receipt = receipt
        self.native = native
        self.dispatcher = dispatcher
        self.business = business

    async def join(self):
        from .asyncio import call_native_owned
        try:
            return await call_native_owned(self.receipt.join_async,
                                           self.native.NativeCompletionPort)
        finally:
            if self.dispatcher is not None:
                await self.dispatcher.close()


def submit_native(operation, native, *, async_callbacks=False, **kwargs):
    """Start an owned native operation; install a port only for actual hooks."""
    from .asyncio import CallbackDispatcher
    dispatcher = None
    business = None
    if async_callbacks:
        business = current_business_session() or native.NativeBusinessSession()
        dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native.NativeDispatchPort,
                                        native.NativeCompletionPort)
        kwargs.update(executor=business.export_native_executor(),
                      callback_owners=capture_business_ownership(),
                      dispatcher=dispatcher.port,
                      callback_scope=getattr(business, "native_callback_scope", None))
    try:
        receipt = operation(**kwargs)
    except BaseException:
        if dispatcher is not None:
            # The atomic submission contract guarantees no accepted callback.
            dispatcher._close()
        raise
    return NativeSubmission(receipt, native, dispatcher, business)


def native_callback_call(target, name, /, async_callbacks=False, **kwargs):
    return NativeCallbackCall(target, name, kwargs, async_callbacks)


def invoke_owned_async_in_context(context, owners, callback, args):
    """Run a native owner's serial async hook with delegated gate ownership."""
    async def invoke():
        with owned_task_scope(owners):
            return await callback(*args)
    activity = _native_dispatch_activity.get()
    if activity is not None:
        return activity.create_task(context, invoke())
    return asyncio.get_running_loop().create_task(invoke(), context=context)


def async_business_call(callback, /, *args, **kwargs):
    """Validate the async-only parsing hook before creating its adapter call."""
    from functools import partial
    from omni_flow.utils.native_runtime.callbacks import is_async_callable
    if not is_async_callable(callback):
        raise TypeError("request parsing hooks must be async functions")
    return business_call(partial(callback, *args, **kwargs))


async def invoke_iterator_close(close, started):
    """Await native admission before the actual owner-loop business finalizer."""
    await started
    return await close()
