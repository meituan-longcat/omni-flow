"""Ownership across real native business workers and mixed task/thread gates."""
import asyncio
import contextvars
import threading
from unittest.mock import patch

import pytest
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.calls import business_call, run_async
from omni_flow.utils.native_runtime.gates import KeyedGate


@pytest.mark.parametrize('loop_kind', ['asyncio', 'uvloop'])
def test_owned_business_cancel_joins_and_does_not_delegate_to_child_tasks(loop_kind):
    marker = contextvars.ContextVar('marker', default='absent')
    entered, release = threading.Event(), threading.Event()
    gate = KeyedGate(native)
    observed = []

    def first():
        with gate.scope('session'):
            observed.append(('first', marker.get(), threading.get_ident()))
            marker.set('business')
            entered.set()
            assert release.wait(5)
        return 1

    def second():
        with gate.scope('session'):
            observed.append(('second', marker.get(), threading.get_ident()))

    def program():
        assert (yield business_call(first)) == 1
        yield business_call(second)

    async def exercise():
        marker.set('caller')
        async with gate.scope_async('session'):
            async def other_task():
                with gate.scope('session'):
                    raise AssertionError('child task inherited serial ownership')
            with pytest.raises(RuntimeError, match='contended synchronous gate'):
                await asyncio.create_task(other_task())
            current = asyncio.current_task()
            async def cancel_when_entered():
                while not entered.is_set():
                    await asyncio.sleep(.001)
                current.cancel('observer')
                await asyncio.sleep(.02)
                assert not current.done()
                release.set()
            helper = asyncio.create_task(cancel_when_entered())
            try:
                with pytest.raises(asyncio.CancelledError):
                    await run_async(program(), native)
            finally:
                release.set()
                await helper
        assert marker.get() == 'caller'
        assert [(row[0], row[1]) for row in observed] == [('first', 'caller'), ('second', 'business')]
        assert observed[0][2] == observed[1][2] != threading.get_ident()
        async with gate.scope_async('session'):
            pass

    with patch('concurrent.futures.ThreadPoolExecutor.submit', side_effect=AssertionError('Python pool')):
        if loop_kind == 'uvloop':
            import uvloop
            with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
                runner.run(exercise())
        else:
            asyncio.run(exercise())


@pytest.mark.parametrize('adapter', ['business', 'program', 'owned'])
def test_retained_cancellation_does_not_keep_completed_business_result(adapter):
    import gc
    import weakref
    from omni_flow.utils.native_runtime.asyncio import call_business
    from omni_flow.utils.native_runtime.calls import run_owned
    entered, release = threading.Event(), threading.Event()
    references = []
    class Payload:
        pass
    def callback():
        value = Payload()
        references.append(weakref.ref(value))
        entered.set()
        assert release.wait(5)
        return value
    def program():
        return (yield business_call(callback))
    async def exercise():
        session = native.NativeBusinessSession()
        pending = asyncio.create_task(call_business(session, native.NativeCompletionPort, callback)
                                      if adapter == 'business' else (run_owned(lambda: run_async(program(), native))
                                      if adapter == 'owned' else run_async(program(), native)))
        while not entered.is_set():
            await asyncio.sleep(.001)
        pending.cancel()
        await asyncio.sleep(0)
        release.set()
        try:
            await pending
        except asyncio.CancelledError as error:
            retained = error
        else:
            raise AssertionError('cancelled observation succeeded')
        gc.collect()
        assert references[0]() is None
        assert retained is not None
    asyncio.run(exercise())


def test_native_future_removes_equal_callbacks_without_locking_python_reentry():
    from omni_flow.utils.native_runtime.asyncio import completion_scope, await_native
    release = threading.Event()
    calls = []
    async def exercise():
        with completion_scope(native.NativeCompletionPort) as port:
            session = native.NativeBusinessSession()
            pending = session.call_async(asyncio.get_running_loop(), port, lambda: release.wait(5), ())
            class Owner:
                def complete(self, future):
                    calls.append('removed')
            owner = Owner()
            pending.add_done_callback(owner.complete)
            pending.add_done_callback(owner.complete)
            assert pending.remove_done_callback(owner.complete) == 2
            class Reentrant:
                def __call__(self, future):
                    calls.append('reentrant')
                def __eq__(self, other):
                    assert not pending.done()
                    pending.add_done_callback(lambda future: calls.append('retained'))
                    return True
            pending.add_done_callback(Reentrant())
            assert pending.remove_done_callback(object()) == 1
            release.set()
            assert await await_native(pending)
            await asyncio.sleep(0)
            assert calls == ['retained']
            assert pending.remove_done_callback(owner.complete) == 0
    try:
        asyncio.run(exercise())
    finally:
        release.set()


@pytest.mark.parametrize('consume', [False, True])
def test_business_iterator_keeps_creation_step_and_close_on_one_context(consume):
    from omni_flow.utils.native_runtime.asyncio import call_business
    from omni_flow.utils.native_runtime.iterators import BusinessIterator
    marker = contextvars.ContextVar('iterator-context', default='caller')
    events = []
    class Frames:
        def __iter__(self):
            return self
        def __next__(self):
            events.append(('next', threading.get_ident(), marker.get()))
            marker.set('stepped')
            return {'frame': 1}
        def close(self):
            events.append(('close', threading.get_ident(), marker.get()))
    def create():
        events.append(('create', threading.get_ident(), marker.get()))
        marker.set('created')
        return Frames()
    async def exercise():
        session = native.NativeBusinessSession()
        source = await call_business(session, native.NativeCompletionPort, create)
        stream = BusinessIterator(native, source, session)
        if consume:
            assert await anext(stream) == {'frame': 1}
        await stream.aclose()
        await stream.aclose()
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        assert marker.get() == 'caller'
        assert len({event[1] for event in events}) == 1
        assert events[0][1] != threading.get_ident()
        assert [(event[0], event[2]) for event in events] == (
            [('create', 'caller'), ('next', 'created'), ('close', 'stepped')]
            if consume else [('create', 'caller'), ('close', 'created')])
    asyncio.run(exercise())


def test_native_future_rejects_fork_before_touching_parent_locks():
    import os
    import signal
    from omni_flow.utils.native_runtime.asyncio import completion_scope, await_native
    release = threading.Event()
    async def exercise():
        with completion_scope(native.NativeCompletionPort) as port:
            session = native.NativeBusinessSession()
            pending = session.call_async(asyncio.get_running_loop(), port, lambda: release.wait(5), ())
            child = os.fork()
            if child == 0:
                signal.alarm(3)
                try:
                    for operation in (pending.done, pending.cancelled, pending.cancel,
                                      pending.result, pending.exception, pending.get_loop,
                                      pending.__await__, lambda: pending.remove_done_callback(object()),
                                      lambda: pending.add_done_callback(lambda value: None),
                                      lambda: pending._asyncio_future_blocking):
                        try:
                            operation()
                        except RuntimeError as error:
                            assert 'fork' in str(error)
                        else:
                            os._exit(2)
                except BaseException:
                    os._exit(3)
                os._exit(0)
            try:
                _, status = os.waitpid(child, 0)
                assert os.waitstatus_to_exitcode(status) == 0
            finally:
                release.set()
            assert await await_native(pending)
    try:
        asyncio.run(exercise())
    finally:
        release.set()


def test_adapter_async_dispatch_preserves_explicit_sync_override():
    from omni_flow.utils.native_runtime.calls import overridable_adapter_call, run
    calls = []
    class Default:
        def invoke(self, *, value):
            calls.append(('sync', value))
            return value
        async def invoke_async(self, *, value):
            calls.append(('async', value))
            return value
    class Custom(Default):
        def invoke(self, *, value):
            calls.append(('custom', value))
            return value + 1
    def program(target):
        return (yield overridable_adapter_call(target, 'invoke', Default.invoke, value=3))
    assert run(program(Default())) == 3
    assert run(program(Custom())) == 4
    async def exercise():
        assert await run_async(program(Default()), native) == 3
        assert await run_async(program(Custom()), native) == 4
    asyncio.run(exercise())
    assert calls == [('sync', 3), ('custom', 3), ('async', 3), ('custom', 3)]


@pytest.mark.parametrize('loop_kind', ['asyncio', 'uvloop'])
def test_nested_adapter_uses_one_owned_task_but_child_tasks_are_independent(loop_kind):
    from omni_flow.utils.native_runtime.calls import adapter_call
    driver_tasks = []
    entered, release = threading.Event(), threading.Event()
    class Adapter:
        async def nested_async(self):
            def inner():
                driver_tasks.append(asyncio.current_task())
                yield business_call(lambda: (entered.set(), release.wait(5)))
            await run_async(inner(), native)
    async def exercise():
        def outer():
            driver_tasks.append(asyncio.current_task())
            yield adapter_call(Adapter(), 'nested')
        pending = asyncio.create_task(run_async(outer(), native))
        try:
            while not entered.is_set():
                await asyncio.sleep(.001)
            pending.cancel()
            await asyncio.sleep(.01)
            assert not pending.done()
            assert driver_tasks[0] is driver_tasks[1]
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    if loop_kind == 'uvloop':
        import uvloop
        with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


def test_async_pair_preserves_subclass_and_decorated_sync_overrides():
    from functools import wraps
    from omni_flow.utils.native_runtime.hook_adapters import async_implementation, paired_async_hook

    class Base:
        def release(self):
            return 'base'

        @async_implementation(release)
        async def release_async(self):
            return 'native'

    class Override(Base):
        def release(self):
            return 'user'

    class Decorated(Base):
        @wraps(Base.release)
        def release(self):
            return 'decorated'

    class Paired(Override):
        @async_implementation(Override.release)
        async def release_async(self):
            return 'paired'

    assert paired_async_hook(Base(), 'release') is not None
    assert paired_async_hook(Override(), 'release') is None
    assert paired_async_hook(Decorated(), 'release') is None
    assert paired_async_hook(Paired(), 'release') is not None


@pytest.mark.parametrize('loop_kind', ['asyncio', 'uvloop'])
@pytest.mark.parametrize('body_fails', [False, True])
def test_owned_operation_shares_adapter_barrier_but_not_child_ownership(loop_kind, body_fails):
    from omni_flow.utils.native_runtime.calls import run_owned
    gate = KeyedGate(native)
    entered, release = threading.Event(), threading.Event()
    tasks = []
    failure = RuntimeError('physical publication failed')
    marker = contextvars.ContextVar('owned_operation_marker', default='caller')

    def callback():
        with gate.scope('session'):
            assert marker.get() == 'body'
            entered.set()
            assert release.wait(5)
        if body_fails:
            raise failure
        return 42

    async def operation():
        owner = asyncio.current_task()
        tasks.append(owner)
        marker.set('body')
        async def child():
            child_task = asyncio.current_task()
            def isolated():
                assert asyncio.current_task() is not owner
                assert asyncio.current_task() is not child_task
                with pytest.raises(RuntimeError, match='contended synchronous gate'):
                    with gate.scope('session'):
                        pytest.fail('ordinary child borrowed gate ownership')
                yield from ()
            await run_async(isolated(), native)
        await asyncio.create_task(child())
        def program():
            tasks.append(asyncio.current_task())
            return (yield business_call(callback))
        return await run_async(program(), native)

    async def exercise():
        async with gate.scope_async('session'):
            caller = asyncio.current_task()
            async def cancel():
                while not entered.is_set():
                    await asyncio.sleep(.001)
                caller.cancel('first')
                await asyncio.sleep(.005)
                caller.cancel('second')
                await asyncio.sleep(.005)
                assert not caller.done()
                release.set()
            helper = asyncio.create_task(cancel())
            try:
                with pytest.raises(asyncio.CancelledError) as caught:
                    await run_owned(operation)
                assert caught.value.__cause__ is (failure if body_fails else None)
            finally:
                release.set()
                await helper
            assert tasks[0] is not None and tasks[0] is not caller
            # Adapter steps are now native-dispatched loop callbacks, without
            # a Python driver Task. Explicit gate delegation remains tested
            # above, including rejection of independently scheduled children.
            assert tasks[1] is None
            assert marker.get() == 'caller'
        async with gate.scope_async('session'):
            pass

    if loop_kind == 'uvloop':
        import uvloop
        with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


def test_async_business_override_reenters_owned_gate_and_physically_drains():
    from omni_flow.utils.native_runtime.calls import overridable_adapter_call
    gate = KeyedGate(native)
    async def exercise():
        owner = threading.get_ident()
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []
        class Base:
            def hook(self):
                raise AssertionError('default hook bypassed actual override')
        class AsyncOverride(Base):
            async def hook(self):
                assert threading.get_ident() == owner
                async with gate.scope_async('key'):
                    entered.set()
                    await release.wait()
                    observed.append('physical completion')
                    return 42
        async def operation():
            async with gate.scope_async('key'):
                def program():
                    value = yield overridable_adapter_call(AsyncOverride(), 'hook', Base.hook)
                    observed.append(value)
                await run_async(program(), native)
        task = asyncio.create_task(operation())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(.01)
        assert not task.done() and not observed
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert observed == ['physical completion', 42]
    asyncio.run(exercise())


def test_sync_wrapper_of_async_hook_stays_on_worker_then_awaits_on_owner():
    from functools import wraps
    owner = threading.get_ident()
    async def implementation():
        assert threading.get_ident() == owner
        return 42
    @wraps(implementation)
    def callback():
        assert threading.get_ident() != owner
        return implementation()
    def program():
        assert (yield business_call(callback)) == 42
    asyncio.run(run_async(program(), native))


def test_sync_adapter_rejects_async_business_hook_without_unawaited_coroutine():
    import warnings
    from omni_flow.utils.native_runtime.calls import run
    async def callback():
        return 42
    def program():
        yield business_call(callback)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always')
        with pytest.raises(TypeError, match='async adapter API'):
            run(program())
        import gc
        gc.collect()
    assert not [item for item in observed if 'was never awaited' in str(item.message)]


def test_async_callable_business_call_needs_no_sync_session_and_preserves_context():
    marker = contextvars.ContextVar('async-business-marker', default='missing')
    class AsyncOnly:
        # The facade exposes the native driver protocol but forbids allocating
        # a synchronous compute lane for an async-only business callback.
        def __getattr__(self, name):
            return getattr(native, name)
        def NativeBusinessSession(self):
            raise AssertionError('async business allocated a synchronous session')
    class Parent:
        async def __call__(self):
            assert marker.get() == 'owner'
            await asyncio.sleep(0)
            return 42
    class Child(Parent):
        pass
    def program():
        assert (yield business_call(Child())) == 42
    async def exercise():
        marker.set('owner')
        await run_async(program(), AsyncOnly())
    asyncio.run(exercise())


def test_business_scope_preserves_tls_across_program_and_deferred_iterator():
    from omni_flow.utils.native_runtime.calls import business_session_scope, invoke_business
    local = threading.local()
    owner = threading.get_ident()
    def program():
        local.value = object()
        yield business_call(lambda: None)
        return local.value
    def frames(expected):
        assert local.value is expected
        assert threading.get_ident() != owner
        try:
            yield expected
        finally:
            assert local.value is expected
    async def exercise():
        with business_session_scope(native):
            expected = await run_async(program(), native, business_steps=True)
            stream = await invoke_business(native, frames, (expected,), stream=True)
        try:
            assert await anext(stream) is expected
        finally:
            await stream.aclose()
    asyncio.run(exercise())


def test_exhausted_generator_finally_runs_on_business_worker_without_close_hop():
    from omni_flow.utils.native_runtime.calls import BusinessCall
    owner = threading.get_ident()
    events, submitted = [], []
    original = BusinessCall.run_async
    async def record(self, *args):
        submitted.append(self.callback)
        return await original(self, *args)
    def program():
        try:
            if False:
                yield
            return 42
        finally:
            events.append(threading.get_ident())
    with patch.object(BusinessCall, 'run_async', record):
        assert asyncio.run(run_async(program(), native, business_steps=True)) == 42
    assert submitted == []  # Rust resumes the original executor directly.
    assert len(events) == 1 and events[0] != owner


def test_exhausted_custom_program_still_closes_on_business_worker():
    owner = threading.get_ident()
    events = []
    class Program:
        def send(self, value):
            raise StopIteration(42)
        def close(self):
            events.append(threading.get_ident())
    assert asyncio.run(run_async(Program(), native, business_steps=True)) == 42
    assert len(events) == 1 and events[0] != owner


def test_mm_sync_override_is_not_offloaded_and_explicit_async_override_is_awaited():
    from omni_flow.utils.native_runtime.calls import invoke_memory_method
    calls = []
    class SyncOnly:
        def get_real_tensor(self, value):
            calls.append("sync")
            return value
    class AsyncMemory(SyncOnly):
        async def get_real_tensor_async(self, value):
            await asyncio.sleep(0)
            calls.append("async")
            return value
    async def check():
        with pytest.raises(TypeError, match="synchronous IO fallback is disabled"):
            await invoke_memory_method(None, SyncOnly(), "get_real_tensor", (3,))
        assert calls == []
        assert await invoke_memory_method(None, AsyncMemory(), "get_real_tensor", (7,)) == 7
        assert calls == ["async"]
    asyncio.run(check())


def test_mm_binding_rejects_sync_only_override_without_bypassing_async_override():
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    class SyncOnly(NativeDataFlowManager):
        def get_real_tensor(self, value, flatten=False):
            raise AssertionError('sync MM override must not run')
    class AsyncOverride(SyncOnly):
        async def get_real_tensor_async(self, value, flatten=False):
            await asyncio.sleep(0)
            return value
    sync = object.__new__(SyncOnly)
    asynchronous = object.__new__(AsyncOverride)
    assert sync.native_async_method('get_real_tensor') is None
    assert asyncio.run(asynchronous.native_async_method('get_real_tensor')(17)) == 17


@pytest.mark.parametrize('loop_kind', ['asyncio', 'uvloop'])
def test_callback_start_preserves_task_context_factory_and_cancel_finalizer(loop_kind):
    from omni_flow.utils.native_runtime.calls import invoke_on_loop_in_context, normalize_dispatch_awaitable

    async def exercise():
        marker = contextvars.ContextVar('callback_marker', default='unset')
        marker.set('parent')
        parent = asyncio.current_task()
        context = contextvars.copy_context()
        entered = []
        release = asyncio.Event()
        cleanup = asyncio.Event()

        async def callback():
            entered.append((asyncio.current_task() is not parent, marker.get()))
            marker.set('child')
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
                cleanup.set()

        task = invoke_on_loop_in_context(context, callback)
        await asyncio.sleep(0)
        assert entered == [(True, 'parent')]
        assert marker.get() == 'parent'
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not cleanup.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleanup.is_set()

        loop = asyncio.get_running_loop()
        factory_calls = []
        def factory(loop, coro, **kwargs):
            factory_calls.append(coro)
            return asyncio.Task(coro, loop=loop, **kwargs)
        loop.set_task_factory(factory)
        try:
            async def ready():
                return 17
            assert await normalize_dispatch_awaitable(ready()) == 17
            assert len(factory_calls) == 1
            future = loop.create_future()
            assert normalize_dispatch_awaitable(future) is future
            future.set_result(18)
            assert await future == 18
        finally:
            loop.set_task_factory(None)

    if loop_kind == 'uvloop':
        uvloop = pytest.importorskip('uvloop')
        with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


@pytest.mark.parametrize('loop_kind', ['asyncio', 'uvloop'])
def test_owned_result_does_not_pin_views_until_another_loop_turn(loop_kind):
    import weakref
    from omni_flow.utils.native_runtime.calls import run_owned

    class View:
        pass

    async def exercise():
        async def operation():
            return {'view': View()}
        result = await run_owned(operation)
        reference = weakref.ref(result['view'])
        del result
        # No extra sleep/GC: queued Task callbacks must not extend the physical
        # view lifetime beyond the caller's consumption of an owned result.
        assert reference() is None

    if loop_kind == 'uvloop':
        uvloop = pytest.importorskip('uvloop')
        with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
            runner.run(exercise())
    else:
        asyncio.run(exercise())


@pytest.mark.parametrize('business_steps', [False, True])
def test_failed_program_traceback_does_not_retain_borrowed_inputs(business_steps):
    import weakref
    references = []
    class View:
        pass
    def program():
        value = View()
        references.append(weakref.ref(value))
        yield business_call(lambda: None)
        raise ValueError('injected resource failure')
    async def exercise():
        with pytest.raises(ValueError, match='injected resource failure') as caught:
            await run_async(program(), native, business_steps=business_steps)
        assert caught.value.__traceback__ is not None
        assert references[0]() is None
    asyncio.run(exercise())


def test_business_submission_rejects_closed_port_before_running_callback():
    calls = []
    async def exercise():
        session = native.NativeBusinessSession()
        port = native.NativeCompletionPort()
        port.close()
        with pytest.raises(RuntimeError):
            session.call_async(asyncio.get_running_loop(), port, lambda: calls.append('ran'), ())
        await asyncio.sleep(.01)
        assert calls == []
    asyncio.run(exercise())


def test_business_failure_notifies_owner_loop_and_reentrant_submission_keeps_worker():
    from omni_flow.utils.native_runtime.asyncio import completion_scope, await_native
    async def exercise():
        owner = threading.get_ident()
        session = native.NativeBusinessSession()
        worker = []
        with completion_scope(native.NativeCompletionPort) as port:
            def fail():
                worker.append(threading.get_ident())
                raise ValueError('physical failure')
            pending = session.call_async(asyncio.get_running_loop(), port, fail, ())
            reentered = asyncio.get_running_loop().create_future()
            def complete(done):
                assert threading.get_ident() == owner
                assert isinstance(done.exception(), ValueError)
                reentered.set_result(session.call_async(asyncio.get_running_loop(), port,
                                                       threading.get_ident, ()))
            pending.add_done_callback(complete)
            with pytest.raises(ValueError, match='physical failure'):
                await await_native(pending)
            assert await await_native(await reentered) == worker[0] != owner
    asyncio.run(exercise())


def test_compute_program_reuses_completion_port_until_physical_drain():
    from omni_flow.utils.native_runtime.asyncio import _completion_bindings
    from omni_flow.utils.native_runtime.calls import adapter_call
    entered, release = threading.Event(), threading.Event()
    threads = []
    class Resource:
        async def read_async(self):
            await asyncio.sleep(0)
            return 1
    def program():
        for _ in range(8):
            threads.append(threading.get_ident())
            assert (yield adapter_call(Resource(), 'read')) == 1
        entered.set()
        assert release.wait(5)
    async def exercise():
        loop = asyncio.get_running_loop()
        with patch.object(loop, 'add_reader', wraps=loop.add_reader) as install, \
             patch.object(loop, 'remove_reader', wraps=loop.remove_reader) as remove:
            task = asyncio.create_task(run_async(program(), native, business_steps=True))
            try:
                while not entered.is_set():
                    await asyncio.sleep(.001)
                assert install.call_count == 2  # completion and callback notification ports
                assert remove.call_count == 0
                task.cancel()
                await asyncio.sleep(.01)
                assert not task.done()
                assert remove.call_count == 0
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert remove.call_count == 2
            assert loop not in _completion_bindings
            assert len(set(threads)) == 1 and threads[0] != threading.get_ident()
    asyncio.run(exercise())
    # A new loop must establish its own registration, even for the same factory.
    entered.clear()
    release.clear()
    asyncio.run(exercise())


@pytest.mark.parametrize('adapter', ['mapped', 'business'])
@pytest.mark.parametrize('fail_close', [False, True])
def test_child_close_retains_factory_resources(adapter, fail_close):
    import weakref
    from omni_flow.utils.native_runtime.iterators import BusinessIterator, MappedIterator
    refs, events = [], []
    class Child:
        def __init__(self, owner):
            self.owner = weakref.ref(owner)
            refs.append(weakref.ref(self))
        def __iter__(self): return self
        def __next__(self): return 1
        def close(self):
            events.append((self.owner() is not None, threading.get_ident()))
            if fail_close:
                raise ValueError('child close failed')
    class Factory:
        def __init__(self): refs.append(weakref.ref(self))
        def __iter__(self): return Child(self)
    async def exercise():
        stream = (BusinessIterator(native, Factory()) if adapter == 'business'
                  else MappedIterator(Factory(), lambda value: value))
        assert (await anext(stream) if adapter == 'business' else next(stream)) == 1
        async def close():
            if adapter == 'business': await stream.aclose()
            else: stream.close()
        if fail_close:
            with pytest.raises(ValueError, match='child close failed'):
                await close()
        else:
            await close()
        await close()
        assert len(events) == 1
        assert events[0][0], 'factory was destroyed before child close'
        assert (events[0][1] != threading.get_ident()) == (adapter == 'business')
        assert refs[0]() is None  # The resource owner must be gone before ACK.
        if not fail_close:
            assert all(ref() is None for ref in refs)
    asyncio.run(exercise())
    # A failed native Future can retain an exception/traceback cycle containing
    # Child.close's frame. It must not retain the factory or survive collection.
    import gc
    gc.collect()
    assert all(ref() is None for ref in refs)
