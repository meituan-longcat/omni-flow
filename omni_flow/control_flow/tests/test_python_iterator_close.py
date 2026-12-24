"""Iterator finalizers use the original loop, native fence and pinned worker."""
import asyncio
import contextvars
import gc
import threading
import weakref

import pytest
from omni_flow.control_flow import native as load_native
from omni_flow.utils.native_runtime.callbacks import close_async_iterator
from omni_flow.utils.native_runtime.asyncio import completion_scope
from omni_flow.utils.native_runtime.iterators import BusinessIterator, FinalizingAsyncIterator

native = load_native()

async def turns():
    for _ in range(3): await asyncio.sleep(0)

async def _cancel_gate(fail=False):
    entered,gate=asyncio.Event(),asyncio.Event(); events=[]; owner=threading.get_ident()
    context=contextvars.ContextVar('close-context',default=None);context.set('actual-parent')
    failure=ValueError('actual close failure')
    async def source():
        try: yield 'one'
        finally:
            assert threading.get_ident()==owner and context.get()=='actual-parent'
            events.append('entered');entered.set();await gate.wait();events.append('physical')
            if fail: raise failure
    source=source();assert await anext(source)=='one'
    pending=asyncio.create_task(close_async_iterator(source,native=native))
    await entered.wait();pending.cancel('first');await turns();pending.cancel('second');await turns()
    assert events==['entered'] and source.ag_frame is not None and not pending.done()
    gate.set()
    try: await pending
    except ValueError as error: assert fail and error is failure
    except asyncio.CancelledError as error: assert not fail and error.args==('first',)
    else: raise AssertionError('missing terminal failure/cancellation')
    assert events==['entered','physical'] and source.ag_frame is None

async def _subscription_failure():
    called=[];loop=asyncio.get_running_loop();port=native.NativeCompletionPort();port.close()
    class Source:
        async def aclose(self):called.append('body')
    try:native.close_async_iterator_async(Source(),loop,port)
    except RuntimeError as error:assert 'closed' in str(error)
    else:raise AssertionError('closed subscription accepted')
    assert not called
    # Fail the second original native subscription, after the startup gate's
    # ticket exists but before a Task/actual aclose body may be admitted.
    with completion_scope(native.NativeCompletionPort) as port:
        actual_ref=weakref.ref; subscriptions=0
        failure=ValueError('physical observation subscription rejected')
        def reject_second(value,*args,**kwargs):
            nonlocal subscriptions
            if type(value).__name__=='NativeResultWait':
                subscriptions+=1
                if subscriptions==2:raise failure
            return actual_ref(value,*args,**kwargs)
        weakref.ref=reject_second
        try:
            try:native.close_async_iterator_async(Source(),loop,port)
            except ValueError as error:assert error is failure
            else:raise AssertionError('native subscription accepted')
        finally:weakref.ref=actual_ref
        await turns();port.drain()
        assert subscriptions==2 and not called
    class RejectCallbacks(asyncio.Task):
        def add_done_callback(self,*a,**kw):raise ValueError('reject actual task callback')
    def factory(loop,coroutine,**kwargs):
        return RejectCallbacks(coroutine,loop=loop,eager_start=True,**kwargs)
    loop.set_task_factory(factory)
    try:
        try:await close_async_iterator(Source(),native=native)
        except ValueError as error:assert str(error)=='reject actual task callback'
        else:raise AssertionError('task subscription accepted')
    finally:loop.set_task_factory(None)
    await turns();assert not called

async def _actual_async_validation_and_original_worker():
    loop=asyncio.get_running_loop();owner=threading.get_ident();called=[]
    class Sync:
        def aclose(self):called.append(('sync',threading.get_ident()))
    try:await close_async_iterator(Sync(),native=native)
    except TypeError as error:assert 'async function' in str(error)
    else:raise AssertionError('blocking synchronous aclose accepted')
    assert called==[]
    class Callback:
        async def __call__(self):called.append(('old',threading.get_ident()))
    class Source:aclose=Callback()
    async_call=Callback.__call__
    def mutate(loop,coroutine,**kwargs):
        task=asyncio.Task(coroutine,loop=loop,**kwargs)
        Callback.__call__=lambda self:called.append(('new_sync',threading.get_ident()))
        return task
    loop.set_task_factory(mutate)
    try:
        try:await close_async_iterator(Source(),native=native)
        except TypeError as error:assert 'async function' in str(error)
        else:raise AssertionError('mutated synchronous aclose accepted')
    finally:loop.set_task_factory(None);Callback.__call__=async_call
    assert called==[]
    class Producer:
        def __iter__(self):return self
        def __next__(self):called.append(('next',threading.get_ident()));return 'item'
        def close(self):called.append(('close',threading.get_ident()))
    stream=BusinessIterator(native,Producer())
    assert await anext(stream)=='item'
    await close_async_iterator(stream,native=native)
    assert len(called)==2 and called[0][1]==called[1][1]!=owner and stream._session is None

async def _noops_and_membership():
    loop=asyncio.get_running_loop();called=[]
    async def closed():yield 'item'
    source=closed();await source.aclose()
    def bomb(*a,**kw):raise AssertionError('closed asyncgen created a Task')
    loop.set_task_factory(bomb)
    try:await close_async_iterator(source)
    finally:loop.set_task_factory(None)
    class Source:
        def __aiter__(self):raise ValueError('original aiter failure')
        async def aclose(self):called.append('closed')
    stream=FinalizingAsyncIterator(Source(),lambda:called.append('finalized'),native=native)
    try:await anext(stream)
    except ValueError as error:assert str(error)=='original aiter failure'
    else:raise AssertionError('missing iterator failure')
    assert called==['closed','finalized']
    class Exhausted:
        def __aiter__(self):return self
        async def __anext__(self):raise StopAsyncIteration
        async def aclose(self):called.append('exhausted_closed')
    source=Exhausted()
    async for _ in source:raise AssertionError
    await close_async_iterator(source,native=native)
    assert called[-1]=='exhausted_closed'
    stream=FinalizingAsyncIterator(Source(),lambda:called.append('unstarted_finalized'),native=native)
    await stream.aclose();assert called[-2:]==['closed','unstarted_finalized']


@pytest.mark.parametrize("failure", [False, True])
def test_finalizer_repeated_cancellation_preserves_physical_fence_and_failure(failure):
    asyncio.run(asyncio.wait_for(_cancel_gate(failure), 5))

def test_close_subscription_failure_never_starts_business_body():
    asyncio.run(asyncio.wait_for(_subscription_failure(), 5))

def test_actual_async_close_validation_and_sync_business_worker():
    asyncio.run(asyncio.wait_for(_actual_async_validation_and_original_worker(), 5))

def test_closed_exhausted_and_unstarted_iterators_keep_membership_order():
    asyncio.run(asyncio.wait_for(_noops_and_membership(), 5))

async def _gc_retains_actual_task_until_physical_return():
    entered = asyncio.Event()
    marker = contextvars.ContextVar('finalizer-owned-context', default=None)
    returned = []
    class Token:
        pass
    class Source:
        async def aclose(self):
            private = asyncio.get_running_loop().create_future()
            self.task = weakref.ref(asyncio.current_task())
            self.private = weakref.ref(private)
            token = Token()
            self.token = weakref.ref(token)
            marker.set(token)
            del token
            entered.set()
            await private
            returned.append('physical')
    source = Source()
    pending = asyncio.create_task(close_async_iterator(source, native=native))
    await entered.wait()
    gc.collect()
    assert source.task() is not None and source.private() is not None
    assert source.token() is not None and not pending.done() and returned == []
    pending.cancel('first')
    await turns()
    pending.cancel('second')
    gc.collect()
    assert source.task() is not None and source.private() is not None
    assert not pending.done() and returned == []
    source.private().set_result(None)
    try:
        await pending
    except asyncio.CancelledError as error:
        assert error.args == ('first',)
    else:
        raise AssertionError('observer cancellation was lost')
    del pending
    await turns()
    gc.collect()
    assert returned == ['physical']
    assert source.task() is None and source.private() is None and source.token() is None


def test_native_finalizer_frame_keeps_actual_task_and_releases_it_after_completion():
    asyncio.run(asyncio.wait_for(_gc_retains_actual_task_until_physical_return(), 5))

def test_original_engine_parent_close_waits_finalizer_and_reentrant_close():
    from pathlib import Path
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
    from omni_flow.control_flow.sdk.graph import GraphParser
    from omni_flow.control_flow.sdk.protocol import RequestKey

    async def scenario():
        entered, close_entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        order = []
        class Inner:
            async def aclose(self):
                order.append('nested')
        class Source:
            def __aiter__(self):
                return self
            async def __anext__(self):
                entered.set()
                await asyncio.Event().wait()
                raise StopAsyncIteration
            async def aclose(self):
                order.append('close_entered')
                close_entered.set()
                await release.wait()
                await close_async_iterator(Inner(), native=native)
                order.append('physical')
        async def worker(inputs):
            return Source()
        graph = Path(__file__).resolve().parents[3] / 'benchmark/control_flow/graph.py'
        engine = ControlFlowEngine(GraphParser(str(graph)).compile(),
            {'worker.interface.constant': worker})
        first = second = None
        try:
            handle = await engine.start_graph_call(RequestKey('iterator-close', 'physical-parent'),
                                                   'run', {'request': 1})
            await entered.wait()
            first = asyncio.create_task(engine.close())
            await close_entered.wait()
            second = asyncio.create_task(engine.close())
            await turns()
            assert not first.done() and not second.done()
            assert engine.context_count == 1 and order == ['close_entered']
            release.set()
            await first
            await second
            assert order == ['close_entered', 'nested', 'physical']
            assert engine.context_count == 0
        finally:
            release.set()
            if first is not None:
                await first
            if second is not None:
                await second
            await engine.close()
    asyncio.run(asyncio.wait_for(scenario(), 5))
