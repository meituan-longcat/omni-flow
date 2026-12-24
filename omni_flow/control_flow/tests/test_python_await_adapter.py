"""Direct graph-result waits preserve ownership and asyncio consumer contracts."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('mode', ['identity_context', 'pending_cancel', 'independent_waiters', 'allocation_ack', 'gc'])
def test_direct_native_result_wait(mode):
    run_python(BLOCK_OLD + f'\nmode={mode!r}\n' + '''
import asyncio, contextvars, gc, threading, weakref
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine, _await_native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import completion_scope
async def main():
    with completion_scope(native.NativeCompletionPort) as port:
        await exercise(port)
async def exercise(port):
    entered=asyncio.Event();produce=asyncio.Event();release=asyncio.Event();releases=[]
    payload=object()
    async def forward(inputs):
        entered.set();await produce.wait()
        yield {'value':payload}
        await release.wait()
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
        {'worker.interface.constant':forward})
    handle=await engine.start_graph_call(RequestKey('direct-wait',mode),'run',{'request':1},
        retain_results=True,idle_resource_releaser=lambda:releases.append(True))
    owner=handle._native
    try:
        await entered.wait()
        if mode=='identity_context':
            marker=contextvars.ContextVar('marker',default='unset');marker.set('consumer');thread=threading.get_ident()
            wait=owner.next_result_async(0, asyncio.get_running_loop(), port);assert isinstance(wait,native.NativeResultWait)
            context=contextvars.copy_context();context.run(marker.set,'callback');seen=[]
            wait.add_done_callback(lambda f:seen.append((f.result(),marker.get(),threading.get_ident())),context=context)
            produce.set();raw=await _await_native(wait)
            assert wait.result() is raw and wait.exception() is None
            assert seen==[(raw,'callback',thread)] and marker.get()=='consumer'
            assert handle._frame(raw).data['value'] is payload
        elif mode=='independent_waiters':
            one=owner.next_result_async(0, asyncio.get_running_loop(), port);two=owner.next_result_async(0, asyncio.get_running_loop(), port)
            async def consume(value):return await _await_native(value)
            task=asyncio.create_task(consume(one));await asyncio.sleep(0);task.cancel('observer')
            try:await task
            except asyncio.CancelledError:pass
            else:raise AssertionError('observer did not cancel')
            assert one.cancelled() and not two.done()
            produce.set();assert handle._frame(await _await_native(two)).data['value'] is payload
            assert not releases
        elif mode=='gc':
            wait=owner.next_result_async(0, asyncio.get_running_loop(), port);ref=weakref.ref(wait)
            wait.add_done_callback(lambda f,owner=wait:None)
            del wait;gc.collect();assert ref() is not None, 'pending native owner must retain observer'
            produce.set()
            async def completed():
                while not owner.results():await asyncio.sleep(0)
            await completed();await asyncio.sleep(0)
            async def released():
                while ref() is not None:
                    gc.collect();await asyncio.sleep(.001)
            await asyncio.wait_for(released(),3)
            cancelled=owner.next_result_async(1, asyncio.get_running_loop(), port)
            cancelled_ref=weakref.ref(cancelled)
            assert cancelled.cancel()
            del cancelled
            gc.collect()
            assert cancelled_ref() is None, 'cancelled driver retained Python observer'
        else:
            produce.set();first=await _await_native(owner.next_result_async(0, asyncio.get_running_loop(), port));assert first is not None
            assert owner.context.snapshot()['unconsumed_results']==1
            if mode=='pending_cancel':
                ready=owner.next_result_async(0, asyncio.get_running_loop(), port);assert ready.done()
                async def cancel_ready():
                    asyncio.current_task().cancel('pending')
                    try:await _await_native(ready)
                    except asyncio.CancelledError as e:assert e.args==('pending',)
                    else:raise AssertionError('ready result bypassed pending cancellation')
                await asyncio.create_task(cancel_ready())
                assert ready.result() is not None and not ready.cancelled()
            else:
                try:owner.next_result_async(1, None, port)
                except RuntimeError as error:assert 'event loop is required' in str(error)
                else:raise AssertionError('missing observer loop admitted an ACK')
                assert owner.context.snapshot()['unconsumed_results']==1 and not releases
                try:owner.next_result_async(10000, asyncio.get_running_loop(), port)
                except Exception as error:assert 'invalid sequential result acknowledgement' in str(error)
                else:raise AssertionError('invalid ACK deferred')
                waiter=owner.next_result_async(1, asyncio.get_running_loop(), port)
                assert owner.context.snapshot()['unconsumed_results']==0
                assert waiter.cancel()
                try:owner.next_result_async(0, asyncio.get_running_loop(), port)
                except Exception as error:assert 'invalid sequential result acknowledgement' in str(error)
                else:raise AssertionError('cancelled waiter undid ACK')
        release.set()
        await asyncio.wait_for(handle.drain(),3)
        assert releases==[True]
    finally:
        produce.set();release.set();owner.context.close_result_consumer();await engine.close()
asyncio.run(asyncio.wait_for(main(),10))
''')


def test_external_loop_submission_preserves_selected_context_and_closes_rejected_coroutine():
    run_python(BLOCK_OLD + '''
import asyncio, contextvars, threading
from omni_flow.utils.native_runtime.asyncio import submit_python
marker=contextvars.ContextVar('marker',default='empty')
loop=asyncio.new_event_loop();ready=threading.Event()
def run():
    asyncio.set_event_loop(loop);loop.call_soon(ready.set);loop.run_forever();loop.close()
thread=threading.Thread(target=run);thread.start();assert ready.wait(3)
async def business():return marker.get(),threading.get_ident()
try:
    marker.set('selected');context=contextvars.copy_context();marker.set('caller')
    assert submit_python(business(),loop,context=context).result(3)==('selected',thread.ident)
    assert marker.get()=='caller'
finally:
    loop.call_soon_threadsafe(loop.stop);thread.join(3)
coroutine=business()
try:submit_python(coroutine,loop)
except RuntimeError:pass
else:raise AssertionError('submission to closed loop succeeded')
assert coroutine.cr_frame is None
''')


@pytest.mark.parametrize('mode', ['timeout', 'completed', 'shield_cancel', 'remove', 'reentrant', 'equality_error', 'destructor'])
def test_native_wait_asyncio_composition(mode):
    run_python(BLOCK_OLD + f'\nmode={mode!r}\n' + '''
import asyncio
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow import _native as native
from omni_flow.utils.native_runtime.asyncio import completion_scope
async def main():
    with completion_scope(native.NativeCompletionPort) as port:
        await exercise(port)
async def exercise(port):
    produce=asyncio.Event();seen=[];errors=[]
    loop=asyncio.get_running_loop()
    loop.set_exception_handler(lambda loop, context:errors.append(context))
    async def forward(inputs):
        await produce.wait()
        yield {'value':42}
    engine=ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
        {'worker.interface.constant':forward})
    handle=await engine.start_graph_call(RequestKey('composition',mode),'run',{'request':1},retain_results=True)
    wait=handle._native.next_result_async(0,loop,port)
    try:
        if mode=='timeout':
            done,pending=await asyncio.wait({wait},timeout=.001)
            assert not done and pending=={wait} and not wait.cancelled()
        elif mode=='completed':
            produce.set()
            done,pending=await asyncio.wait({wait},timeout=3)
            assert done=={wait} and not pending
        elif mode=='shield_cancel':
            shield=asyncio.shield(wait);shield.cancel()
            await asyncio.sleep(0)
            assert not wait.cancelled() and not errors
        elif mode=='remove':
            class Consumer:
                def callback(self, future):seen.append('removed')
            consumer=Consumer()
            wait.add_done_callback(consumer.callback);wait.add_done_callback(consumer.callback)
            wait.add_done_callback(lambda future:seen.append('kept'))
            assert wait.remove_done_callback(consumer.callback)==2
            assert wait.remove_done_callback(consumer.callback)==0
        elif mode=='equality_error':
            class Failing:
                def __call__(self, future):seen.append('retained')
                def __eq__(self, other):raise ValueError('comparison')
            wait.add_done_callback(Failing())
            try:wait.remove_done_callback(object())
            except ValueError as error:assert str(error)=='comparison'
            else:raise AssertionError('comparison error lost')
        elif mode=='destructor':
            class Finalizing:
                def __call__(self, future):raise AssertionError('removed callback ran')
                def __eq__(self, other):return True
                def __del__(self):
                    seen.append(('deleted',wait.done()))
            wait.add_done_callback(Finalizing())
            assert wait.remove_done_callback(object())==1
            assert seen==[('deleted',False)],seen
        else:
            class Reentrant:
                def __call__(self, future):seen.append('new')
                def __eq__(self, other):
                    assert not wait.done()
                    wait.add_done_callback(self)
                    return True
            cb=Reentrant();wait.add_done_callback(cb)
            assert wait.remove_done_callback(object())==1
        produce.set()
        await asyncio.wait_for(asyncio.shield(wait),3)
        await asyncio.sleep(0)
        assert not errors, errors
        if mode=='remove':assert seen==['kept'],seen
        if mode=='reentrant':assert seen==['new'],seen
        if mode=='equality_error':assert seen==['retained'],seen
        assert handle._native.context.snapshot()['unconsumed_results']==1
        await handle.drain()
    finally:
        produce.set();handle._native.context.close_result_consumer();await engine.close()
asyncio.run(asyncio.wait_for(main(),10))
''')


@pytest.mark.parametrize('owner_kind', ['future', 'task'])
def test_owned_join_preserves_cancel_and_later_physical_failure(owner_kind):
    run_python(BLOCK_OLD + f'\nowner_kind={owner_kind!r}\n' + '''
import asyncio
from omni_flow.utils.native_runtime.asyncio import join_owned
async def main():
    source=asyncio.get_running_loop().create_future()
    async def body():return await source
    owner=asyncio.create_task(body()) if owner_kind=='task' else source
    async def consume():return await join_owned(owner)
    waiter=asyncio.create_task(consume());await asyncio.sleep(0)
    waiter.cancel('original');await asyncio.sleep(0)
    waiter.cancel('repeated');await asyncio.sleep(0)
    assert not waiter.done() and not owner.cancelled()
    failure=ValueError('physical operation failed')
    source.set_exception(failure)
    try:await waiter
    except asyncio.CancelledError as error:
        assert error.args==('original',)
        assert error.__cause__ is failure
    else:raise AssertionError('observer cancellation replaced by physical failure')
    assert owner.done() and not owner.cancelled()
asyncio.run(main())
''')


def test_cancelled_drain_observer_does_not_complete_or_cancel_physical_cleanup():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import completion_scope, await_native

async def main():
    business = asyncio.Event()
    finalizing = asyncio.Event()
    release = asyncio.Event()
    async def forward(inputs):
        await business.wait()
        return {'value': inputs['request']}
    async def cleanup():
        finalizing.set()
        await release.wait()
        raise RuntimeError('retained physical failure')
    engine = ControlFlowEngine(GraphParser('benchmark/control_flow/graph.py').compile(),
                               {'worker.interface.constant': forward})
    handle = engine.start_graph_call(RequestKey('lifecycle-port', 'drain'), 'run', {'request': 7})
    handle.register_pre_finish_finalizer(cleanup)
    try:
        assert await handle.wait_started()
        owner = handle._native
        assert not owner.finished
        owner.close_result_consumer()
        with completion_scope(native().NativeCompletionPort) as port:
            first = owner.wait_drained_async(asyncio.get_running_loop(), port)
            second = owner.wait_drained_async(asyncio.get_running_loop(), port)
            assert isinstance(first, native().NativeResultWait)
            assert first.cancel('observer only')
            business.set()
            await finalizing.wait()
            assert not second.done()
            release.set()
            try:
                await await_native(second)
            except RuntimeError as error:
                assert 'retained physical failure' in str(error)
            else:
                raise AssertionError('cleanup failure was lost')
            assert first.cancelled()
        assert owner.finished
        try:
            await handle._drain_internal()
        except RuntimeError as error:
            assert 'retained physical failure' in str(error)
        else:
            raise AssertionError('late observer lost saved cleanup failure')
    finally:
        business.set()
        release.set()
        await engine.close()
asyncio.run(asyncio.wait_for(main(), 8))
''')
