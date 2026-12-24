"""Loop adaptation only; no Python IO executor, polling or resource authority."""
from __future__ import annotations
import asyncio
import contextvars


def wrap_future(future, *, loop=None):
    """Bind an existing native observer to its caller loop; cancellation detaches it."""
    return asyncio.wrap_future(future, loop=loop)


def submit_python(coroutine, loop, *, context=None):
    """Compatibility for caller-owned loops returning a thread-safe Future.

    Framework callbacks with an installed owner port use CallbackDispatcher.
    This entry preserves explicit external-loop and synchronous SDK contracts.
    """
    context = contextvars.copy_context() if context is None else context.copy()
    try:
        return context.run(asyncio.run_coroutine_threadsafe, coroutine, loop)
    except BaseException:
        # Submission failed before a Task took ownership (e.g. a closed loop).
        coroutine.close()
        raise


def notify_loop(loop, callback, *args, context=None):
    """Notify a Python loop without running its callback on the producer."""
    if context is None:
        return loop.call_soon_threadsafe(callback, *args)
    return loop.call_soon_threadsafe(callback, *args, context=context)


def completed_result(future):
    """Read a settled observer without hiding pending caller cancellation.

    False means the caller must retain its normal await/physical-drain path.
    This never polls, cancels, or completes the underlying operation.
    """
    if not future.done() or future.cancelled():
        return False, None
    task = asyncio.current_task()
    cancelling = getattr(task, 'cancelling', None)
    if task is not None and (cancelling is None or cancelling()):
        return False, None
    return True, future.result()


async def await_native(future):
    # asyncio cancellation cancels its waiter; the native operation retains
    # ownership until physical drain and can still settle other waiters.
    try:
        ready, result = completed_result(future)
        if ready:
            pass
        elif asyncio.isfuture(future):
            result = await future
        else:
            result = await asyncio.wrap_future(future)
    except BaseException:
        # asyncio recreates concurrent TimeoutError exceptions and loses their
        # native cause. The completed SDK Future retains the original object.
        if future.done() and not future.cancelled():
            original = future.exception()
            if original is not None:
                raise original
        raise
    return result


# Loop adapter only. Native ports own result capacity and observer state.
# Entries have weak loop keys and no strong loop reference in their values.
import weakref
from contextlib import contextmanager

_completion_bindings = weakref.WeakKeyDictionary()


@contextmanager
def _port_scope(bindings, port_factory, create):
    loop = asyncio.get_running_loop()
    ports = bindings.setdefault(loop, {})
    binding = ports.get(port_factory)
    if binding is None:
        port = create(loop)
        try:
            # A shared reader must not retain the first request's context.
            # Each observer callback already carries its own captured context.
            contextvars.Context().run(loop.add_reader, port.fileno(), port.drain)
        except BaseException:
            port.close()
            if not ports:
                bindings.pop(loop, None)
            raise
        binding = [port, 0]
        ports[port_factory] = binding
    binding[1] += 1
    try:
        yield binding[0]
    finally:
        binding[1] -= 1
        if binding[1] == 0:
            port = binding[0]
            ports.pop(port_factory)
            if not ports:
                bindings.pop(loop, None)
            try:
                loop.remove_reader(port.fileno())
            finally:
                port.close()


def completion_scope(port_factory):
    return _port_scope(_completion_bindings, port_factory, lambda _loop: port_factory())


class CallbackDispatcher:
    """Lifetime adapter for a native callback port on one explicit owner loop.

    Only registration/teardown uses thread-safe loop scheduling. Runtime calls
    and cancellation are native FD notifications. Close stops admission and
    joins the actual Python tasks, including their cancellation finalizers.
    """
    def __init__(self, loop, port_factory, completion_factory):
        self.loop = loop
        self._completion_factory = completion_factory
        self.port = port_factory(loop)
        self._closed = False
        self._installed = False
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            self._install()
        else:
            try:
                loop.call_soon_threadsafe(self._install, context=contextvars.Context())
            except BaseException:
                self.port.close()
                raise

    def _install(self):
        if self._closed:
            return
        try:
            contextvars.Context().run(self.loop.add_reader, self.port.fileno(), self.port.drain)
            self._installed = True
        except BaseException:
            self._closed = True
            self.port.close()
            raise

    def _close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._installed and not self.loop.is_closed():
                self.loop.remove_reader(self.port.fileno())
        finally:
            self.port.close()

    async def _close_on_owner(self):
        return await self.close()

    async def close(self):
        # This adapter owns only local view flags. The original native port
        # owns admission, owner-loop unregister and physical callback drain.
        closed = False
        try:
            await call_native(self.port.close_owned_async, self._completion_factory,
                              owner_loop=self.loop)
            closed = True
        finally:
            if self.port.fileno() < 0:
                self._closed = True
            if closed:
                self._installed = False


def create_python_task(coroutine, on_failure):
    """Owner-loop task with a terminal notification even before its first step.

    A coroutine's own try/finally is not entered when it is cancelled before
    starting. Native consumers must still receive failure instead of relying
    on eventual Python Task/traceback destruction to close their sender.
    """
    task = asyncio.create_task(coroutine)

    def completed(done):
        try:
            done.result()
        except BaseException as error:
            on_failure(error)

    task.add_done_callback(completed, context=contextvars.Context())
    return task


async def call_native(operation, port_factory, /, *args, **kwargs):
    """Submit a native async operation through its extension's completion port.

    The operation determines whether it is owned work or a cancellable observer;
    this adapter neither retries mutations nor changes cancellation ownership.
    Nested calls reuse the already-bound port on this owner loop.
    """
    try:
        with completion_scope(port_factory) as port:
            pending = operation(*args, event_loop=asyncio.get_running_loop(), port=port, **kwargs)
            # The native owner retained everything required for physical work.
            # An error traceback must not retain a second set of tensor views.
            args = kwargs = operation = None
            await await_native(pending)
            # This observer is private to this invocation. Transfer its result
            # before a Task wakeup can retain an otherwise consumed MM view.
            return pending._take_result()
    finally:
        args = kwargs = operation = None


async def join_owned(future, *, on_cancel=None):
    """Join the original physical body through the shared native owner observer."""
    from omni_flow.control_flow import native
    observer = None
    try:
        observer = native().native_join_owned(future, asyncio.get_running_loop(), on_cancel)
        await observer
        return observer._take_result()
    finally:
        future = observer = on_cancel = None


async def call_native_owned(operation, port_factory, /, *args, on_cancel=None, **kwargs):
    """Submit once and retain the completion port through physical completion.

    Use for mutations whose owner must finish before caller cleanup may run.
    Cancellation propagates after the original Future settles; no executor,
    Python worker, retry or second operation is created. on_cancel submits a
    nonblocking cancellation to that original owner once, then still joins it.
    """
    pending = None
    try:
        with completion_scope(port_factory) as port:
            pending = operation(*args, event_loop=asyncio.get_running_loop(), port=port, **kwargs)
            args = kwargs = operation = None
            return await join_owned(pending, on_cancel=on_cancel)
    finally:
        pending = args = kwargs = operation = on_cancel = None


async def call_business(session, port_factory, callback, *args):
    """Join actual Python business on its pinned native session, including cancel.

    A synchronous callback cannot be interrupted safely. Its registration stays
    alive until the body physically returns; this helper must never wrap IO.
    """
    future = result = None
    try:
        with completion_scope(port_factory) as port:
            future = session.call_owned_async(event_loop=asyncio.get_running_loop(), port=port,
                                              callback=callback, args=args)
            return await await_native(future)
    finally:
        # Retained cancellation tracebacks must not retain returned tensors,
        # callback captures or the native future's completed result.
        future = result = session = callback = args = None


_callback_bindings = weakref.WeakKeyDictionary()


def adaptation_scope(port_factory):
    """Share bounded object conversion callbacks inside an owned operation.

    The caller must join its native body before exiting. Async business hooks
    use CallbackDispatcher and its asynchronous close instead.
    """
    return _port_scope(_callback_bindings, port_factory, port_factory)
