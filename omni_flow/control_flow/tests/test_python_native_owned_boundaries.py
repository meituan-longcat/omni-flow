"""Native owners close their original ports and join actual pinned business."""
import pytest
from test_python_roles import BLOCK_OLD, run_python
from test_python_engine_close_owned import BOOT


def test_dispatcher_close_uses_original_native_receipt_without_python_task():
    run_python(BLOCK_OLD+BOOT+r'''
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    dispatcher=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    original=bridge.join_owned
    async def forbidden(*args,**kwargs):raise AssertionError('Python owned close barrier')
    bridge.join_owned=forbidden
    try:
        await dispatcher.close();await dispatcher.close()
        assert dispatcher.port.fileno()==-1 and dispatcher._closed and not dispatcher._installed
        assert not hasattr(dispatcher,'_close_task')
    finally:bridge.join_owned=original
asyncio.run(asyncio.wait_for(main(),5))
''')


def test_engine_close_directly_observes_native_body_without_python_owned_barrier():
    run_python(BLOCK_OLD+BOOT+r'''
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    engine=ControlFlowEngine(GraphParser(path).compile())
    original=bridge.join_owned
    async def forbidden(*args,**kwargs):raise AssertionError('Python owned engine barrier')
    bridge.join_owned=forbidden
    try:
        await engine.close();await engine.close()
        assert engine._dispatcher_binding.port.fileno()==-1
    finally:bridge.join_owned=original
asyncio.run(asyncio.wait_for(main(),5))
''')


@pytest.mark.parametrize('failed_remove',[False,True])
def test_dispatcher_owned_cancel_waits_for_actual_finally_and_preserves_close_failure(failed_remove):
    run_python(BLOCK_OLD+BOOT+f'failed_remove={failed_remove!r}\n'+r'''
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    events=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:finalizing.set();await release.wait();events.append('physical')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    dispatcher=engine._dispatcher_binding;loop=asyncio.get_running_loop();fd=dispatcher.port.fileno()
    remove=loop.remove_reader;original=bridge.join_owned
    failures=[]
    def removed(value):
        if failed_remove and value==fd and not failures:
            failures.append(value);raise RuntimeError('original reader close receipt failed')
        return remove(value)
    async def forbidden(*args,**kwargs):raise AssertionError('Python dispatcher ownership loop')
    closing=None
    try:
        await engine.start_graph_call(RequestKey('native-close','actual-finally'),'run',{'request':1})
        await entered.wait();loop.remove_reader=removed;bridge.join_owned=forbidden
        closing=asyncio.create_task(dispatcher.close());await finalizing.wait()
        closing.cancel('first');await asyncio.sleep(0);closing.cancel('again');await asyncio.sleep(0)
        assert not closing.done() and events==[]
        release.set()
        try:await closing
        except asyncio.CancelledError as error:
            if failed_remove:assert 'original reader close receipt failed' in str(error.__cause__),repr(error.__cause__)
        else:raise AssertionError('owner cancellation was discarded')
        assert events==['physical']
        if failed_remove:
            assert dispatcher.port.fileno()==fd and fd in loop._selector.get_map()
        else:assert dispatcher.port.fileno()==-1
        await dispatcher.close()
        assert dispatcher.port.fileno()==-1 and fd not in loop._selector.get_map()
    finally:
        release.set();bridge.join_owned=original;loop.remove_reader=remove
        if closing is not None:await asyncio.gather(closing,return_exceptions=True)
        await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_foreign_loop_dispatcher_close_keeps_actual_business_on_original_loop():
    run_python(BLOCK_OLD+BOOT+r'''
import threading,concurrent.futures
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    owner=threading.get_ident();events=[];entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            events.append(threading.get_ident());finalizing.set();await release.wait();events.append(threading.get_ident())
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    dispatcher=engine._dispatcher_binding;done=concurrent.futures.Future()
    old_join,old_submit=bridge.join_owned,asyncio.run_coroutine_threadsafe
    async def forbidden(*args,**kwargs):raise AssertionError('Python owned close barrier')
    def no_submit(*args,**kwargs):raise AssertionError('Python cross-loop close coroutine')
    def another_loop():
        try:asyncio.run(dispatcher.close())
        except BaseException as error:done.set_exception(error)
        else:done.set_result(None)
    thread=threading.Thread(target=another_loop)
    try:
        await engine.start_graph_call(RequestKey('native-close','foreign-dispatch'),'run',{'request':1});await entered.wait()
        bridge.join_owned=forbidden;asyncio.run_coroutine_threadsafe=no_submit;thread.start();await finalizing.wait()
        assert not done.done();release.set();await asyncio.wait_for(asyncio.wrap_future(done),3)
        assert events==[owner,owner] and dispatcher.port.fileno()==-1
    finally:
        release.set();bridge.join_owned=old_join;asyncio.run_coroutine_threadsafe=old_submit
        if thread.ident is not None:
            await asyncio.wait_for(asyncio.wrap_future(done),3);thread.join(timeout=1);assert not thread.is_alive()
        await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


@pytest.mark.parametrize('failure',[False,True])
def test_pinned_business_owned_observer_joins_without_python_barrier_or_result_retention(failure):
    run_python(BLOCK_OLD+BOOT+f'failure={failure!r}\n'+r'''
import contextvars,gc,threading,weakref
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    entered,release=threading.Event(),threading.Event();references=[];events=[]
    owner=threading.get_ident();marker=contextvars.ContextVar('actual-business');marker.set('captured')
    session=native().NativeBusinessSession();marker.set('caller')
    class Payload:pass
    def callback():
        assert threading.get_ident()!=owner and marker.get()=='captured'
        value=Payload();references.append(weakref.ref(value));entered.set();assert release.wait(5)
        events.append('physical')
        if failure:
            del value
            raise ValueError('actual pinned business failure')
        return value
    original=bridge.join_owned
    async def forbidden(*args,**kwargs):raise AssertionError('Python business ownership loop')
    bridge.join_owned=forbidden;pending=None
    try:
        pending=asyncio.create_task(bridge.call_business(session,native().NativeCompletionPort,callback))
        while not entered.is_set():await asyncio.sleep(.001)
        pending.cancel();await asyncio.sleep(0);pending.cancel();await asyncio.sleep(0)
        assert not pending.done() and events==[];release.set()
        try:await pending
        except asyncio.CancelledError as error:
            retained=error
            if failure:assert 'actual pinned business failure' in str(error.__cause__),repr(error.__cause__)
        else:raise AssertionError('business owner cancellation was discarded')
        assert events==['physical']
        pending=None;session=None;gc.collect()
        assert references[0]() is None,'cancel traceback retained the completed business value'
        assert retained is not None
    finally:
        bridge.join_owned=original;release.set()
        if pending is not None:await asyncio.gather(pending,return_exceptions=True)
asyncio.run(asyncio.wait_for(main(),8))
''')


@pytest.mark.parametrize('child',[False,True])
@pytest.mark.parametrize('boundary',['dispatcher','engine','raw-engine','raw-port'])
def test_active_callback_and_child_finalizer_cannot_close_their_original_dispatcher(child,boundary):
    run_python(BLOCK_OLD+BOOT+f'child={child!r};boundary={boundary!r}\n'+r'''
from omni_flow.utils.native_runtime.asyncio import call_native
async def main():
    seen=[];finished=asyncio.Event();engine=None
    async def attempt():
        port=engine._dispatcher_binding.port
        try:
            if boundary=='dispatcher':await engine._dispatcher_binding.close()
            elif boundary=='engine':await engine.close()
            elif boundary=='raw-engine':engine._native.close()
            else:port.close()
        except RuntimeError as error:assert 'active callback' in str(error),error
        else:raise AssertionError('callback close entered its own physical drain')
        assert port.fileno()>=0 and engine._native.snapshot()['accepting']
        seen.append('rejected')
    async def forward(inputs):
        if child:await asyncio.create_task(attempt())
        else:await attempt()
        seen.append('business continued');finished.set();return {'value':17}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','self-close'),'run',{'request':1})
        await finished.wait();await handle.wait()
        assert seen==['rejected','business continued']
        await engine.close()
        engine._dispatcher_binding.port.ensure_external_close()
        await engine._dispatcher_binding.close()
    finally:
        if engine._dispatcher_binding.port.fileno()>=0:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_completed_callback_child_context_does_not_extend_original_activity():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    entered,release,child_done=asyncio.Event(),asyncio.Event(),asyncio.Event();children=[];errors=[]
    async def later():
        await release.wait()
        try:engine._dispatcher_binding.port.ensure_external_close()
        except BaseException as error:errors.append(error)
        finally:child_done.set()
    async def forward(inputs):
        children.append(asyncio.create_task(later()));entered.set();return {'value':23}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','expired-scope'),'run',{'request':1})
        await entered.wait();await handle.wait();release.set();await child_done.wait()
        assert errors==[],errors
        await engine.close()
    finally:
        release.set();await asyncio.gather(*children,return_exceptions=True)
        if engine._dispatcher_binding.port.fileno()>=0:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


@pytest.mark.parametrize('owned',[False,True])
def test_captured_callback_context_keeps_identity_and_restores_weak_dispatch_scope(owned):
    run_python(BLOCK_OLD+BOOT+f'owned={owned!r}\n'+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    captured=contextvars.copy_context();marker=contextvars.ContextVar('serial-callback');captured.run(marker.set,0)
    finished=asyncio.Event();seen=[]
    async def attempt():
        assert asyncio.current_task().get_context() is captured
        marker.set(marker.get()+1)
        async def child():
            try:await engine.close()
            except RuntimeError as error:assert 'active callback' in str(error),error
            else:raise AssertionError('captured child entered self close')
        await asyncio.create_task(child());seen.append(marker.get());return 29
    async def forward(inputs):
        if owned:value=await calls.invoke_owned_async_in_context(captured,{},attempt,())
        else:value=await calls.invoke_on_loop_in_context(captured,attempt)
        finished.set();return {'value':value}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','captured-context'),'run',{'request':1})
        await finished.wait();await handle.wait()
        assert seen==[1] and captured.run(marker.get)==1
        assert captured.run(calls._native_dispatch_activity.get) is None
        await engine.close()
    finally:
        if engine._dispatcher_binding.port.fileno()>=0:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


@pytest.mark.parametrize('removed_before_error',[False,True])
def test_failed_unregister_and_failed_rearm_keep_original_fd_and_allow_foreign_loop_retry(removed_before_error):
    run_python(BLOCK_OLD+BOOT+f'removed_before_error={removed_before_error!r}\n'+r'''
import threading,concurrent.futures
async def main():
    loop=asyncio.get_running_loop();dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    fd=dispatcher.port.fileno();remove,add=loop.remove_reader,loop.add_reader;failures=[]
    def bad_remove(value):
        if value==fd:
            failures.append('remove')
            if removed_before_error:remove(value)
            raise RuntimeError('actual unregister rejected')
        return remove(value)
    def bad_add(value,*args,**kwargs):
        if value==fd:failures.append('rearm');raise ValueError('actual reader restore rejected')
        return add(value,*args,**kwargs)
    loop.remove_reader,loop.add_reader=bad_remove,bad_add
    try:
        try:await dispatcher.close()
        except RuntimeError as error:
            assert 'actual unregister rejected' in str(error) and 'actual reader restore rejected' in str(error),error
        else:raise AssertionError('failed reader adaptation was discarded')
        assert failures==['remove','rearm'] and dispatcher.port.fileno()==fd
        assert (fd not in loop._selector.get_map())==removed_before_error
    finally:loop.remove_reader,loop.add_reader=remove,add
    done=concurrent.futures.Future()
    def another_loop():
        try:asyncio.run(dispatcher.close())
        except BaseException as error:done.set_exception(error)
        else:done.set_result(None)
    thread=threading.Thread(target=another_loop);thread.start()
    await asyncio.wait_for(asyncio.wrap_future(done),3);thread.join(timeout=1)
    assert not thread.is_alive() and dispatcher.port.fileno()==-1 and fd not in loop._selector.get_map()
    await dispatcher.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_callback_scope_adaptation_failure_still_joins_its_actual_task_finally():
    run_python(BLOCK_OLD+BOOT+r'''
async def main():
    from omni_flow.utils.native_runtime import asyncio as bridge
    loop=asyncio.get_running_loop();original=loop.get_task_factory();original_adapter=bridge.create_python_task;creating=[False]
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event();events=[]
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:finalizing.set();await release.wait();events.append('physical')
    class ActualTask(asyncio.Task):
        def get_context(self):raise RuntimeError('actual task context lookup rejected')
    def factory(loop,coroutine,*,context=None):
        if creating[0]:return ActualTask(coroutine,loop=loop,context=context,eager_start=True)
        return asyncio.Task(coroutine,loop=loop,context=context)
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward});waiting=None
    def actual_callback_task(coroutine,on_failure):
        creating[0]=True
        try:return original_adapter(coroutine,on_failure)
        finally:creating[0]=False
    loop.set_task_factory(factory);bridge.create_python_task=actual_callback_task
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','context-adaptation-failure'),'run',{'request':1})
        await entered.wait();await finalizing.wait();waiting=asyncio.create_task(handle.wait());await asyncio.sleep(0)
        assert not waiting.done() and events==[]
        release.set()
        result=await waiting
        errors=[frame.error for frame in result if frame.kind=='error']
        assert errors and all('actual task context lookup rejected' in error for error in errors),errors
        assert events==['physical']
    finally:
        release.set();loop.set_task_factory(original);bridge.create_python_task=original_adapter
        if waiting is not None:await asyncio.gather(waiting,return_exceptions=True)
        await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_two_calls_reusing_one_captured_context_reject_second_body_and_preserve_first():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    captured=contextvars.copy_context();entered,release=asyncio.Event(),asyncio.Event();bodies=[]
    async def callback():
        index=len(bodies);bodies.append(index)
        if index==0:entered.set();await release.wait()
        return index
    async def forward(inputs):return {'value':await calls.invoke_on_loop_in_context(captured,callback)}
    engines=[ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward}) for _ in range(2)]
    try:
        first=await engines[0].start_graph_call(RequestKey('native-close','same-context-first'),'run',{'request':1});await entered.wait()
        initial=captured.run(calls._native_dispatch_activity.get)
        second=await engines[1].start_graph_call(RequestKey('native-close','same-context-second'),'run',{'request':2})
        result=await second.wait();errors=[frame.error for frame in result if frame.kind=='error']
        assert errors and all('independent captured Context' in error for error in errors),errors
        assert bodies==[0] and captured.run(calls._native_dispatch_activity.get) is initial
        release.set();await first.wait();assert captured.run(calls._native_dispatch_activity.get) is None
        # Serial reuse remains legal and runs the second actual body.
        third=await engines[1].start_graph_call(RequestKey('native-close','same-context-serial'),'run',{'request':3})
        assert not [frame for frame in await third.wait() if frame.kind=='error'];assert bodies==[0,1]
        assert captured.run(calls._native_dispatch_activity.get) is None
    finally:
        release.set();await asyncio.gather(*(engine.close() for engine in engines))
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_same_call_repeated_context_adaptation_keeps_guard_until_original_completion():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    captured=contextvars.copy_context();first_done=asyncio.Event();seen=[]
    async def first():first_done.set();return 1
    async def second():
        await first_done.wait();await asyncio.sleep(0)
        try:await engine.close()
        except RuntimeError as error:assert 'active callback' in str(error),error
        else:raise AssertionError('first inner Task retired the original call scope')
        seen.append('guarded');return 2
    async def forward(inputs):
        values=await asyncio.gather(calls.invoke_on_loop_in_context(captured,first),calls.invoke_on_loop_in_context(captured,second))
        assert values==[1,2];return {'value':31}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','same-call-context'),'run',{'request':1})
        result=await handle.wait();assert not [frame.error for frame in result if frame.kind=='error'],result
        assert seen==['guarded'] and captured.run(calls._native_dispatch_activity.get) is None
    finally:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_independent_captures_allow_other_dispatcher_close_on_same_loop():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    contexts=[contextvars.copy_context(),contextvars.copy_context()];entered=asyncio.Event();events=[]
    async def first():
        entered.set()
        try:await asyncio.Event().wait()
        finally:events.append('first physical')
    async def second():
        await engines[0].close();events.append('independent close')
        try:await engines[1].close()
        except RuntimeError as error:assert 'active callback' in str(error),error
        else:raise AssertionError('own active callback was not rejected')
        return 43
    async def forward_a(inputs):return {'value':await calls.invoke_on_loop_in_context(contexts[0],first)}
    async def forward_b(inputs):return {'value':await calls.invoke_on_loop_in_context(contexts[1],second)}
    engines=[ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':fn}) for fn in (forward_a,forward_b)]
    try:
        await engines[0].start_graph_call(RequestKey('native-close','independent-a'),'run',{'request':1});await entered.wait()
        handle=await engines[1].start_graph_call(RequestKey('native-close','independent-b'),'run',{'request':2})
        result=await handle.wait();assert not [frame.error for frame in result if frame.kind=='error'],result
        assert events==['first physical','independent close']
        assert all(context.run(calls._native_dispatch_activity.get) is None for context in contexts)
    finally:await asyncio.gather(*(engine.close() for engine in engines))
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_copied_ancestor_context_allows_nested_call_and_restores_exact_original_scope():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    child_context=[];original_scope=[];seen=[]
    async def inner():
        for engine in engines:
            try:await engine.close()
            except RuntimeError as error:assert 'active callback' in str(error),error
            else:raise AssertionError('native nested call lost its actual ancestor scope')
        seen.append('nested guarded');return 47
    async def forward_b(inputs):return {'value':await calls.invoke_on_loop_in_context(child_context[0],inner)}
    async def forward_a(inputs):
        child_context.append(contextvars.copy_context());original_scope.append(child_context[0].run(calls._native_dispatch_activity.get))
        handle=await engines[1].start_graph_call(RequestKey('native-close','nested-b'),'run',{'request':2})
        result=await handle.wait();assert not [frame.error for frame in result if frame.kind=='error'],result
        assert child_context[0].run(calls._native_dispatch_activity.get) is original_scope[0]
        return {'value':41}
    engines=[ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':fn}) for fn in (forward_a,forward_b)]
    try:
        handle=await engines[0].start_graph_call(RequestKey('native-close','nested-a'),'run',{'request':1})
        result=await handle.wait();assert not [frame.error for frame in result if frame.kind=='error'],result
        assert seen==['nested guarded']
        # The retained original ancestor value is weak and cannot extend its
        # completed activity or reject later external shutdown.
        child_context[0].run(engines[0]._dispatcher_binding.port.ensure_external_close)
    finally:await asyncio.gather(*(engine.close() for engine in engines))
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_original_callback_terminal_receipt_reports_captured_context_restore_failure():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    captured=contextvars.copy_context();original=calls._native_dispatch_activity;events=[];failures=[]
    class Variable:
        def get(self):return original.get()
        def set(self,value):
            if value is None and not failures:
                failures.append('restore');raise RuntimeError('actual captured context restore rejected')
            return original.set(value)
        def reset(self,token):return original.reset(token)
    async def callback():events.append('body');await asyncio.sleep(0);events.append('physical');return 53
    async def forward(inputs):return {'value':await calls.invoke_on_loop_in_context(captured,callback)}
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    calls._native_dispatch_activity=Variable()
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','restore-failure'),'run',{'request':1})
        result=await handle.wait();errors=[frame.error for frame in result if frame.kind=='error']
        assert failures==['restore'] and events==['body','physical']
        assert errors and all('actual captured context restore rejected' in error for error in errors),errors
    finally:
        calls._native_dispatch_activity=original;await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_expired_scope_does_not_occupy_context_or_reject_new_sequential_call():
    run_python(BLOCK_OLD+BOOT+r'''
import contextvars
from omni_flow.utils.native_runtime import calls
async def main():
    captured=contextvars.copy_context();saved=[];bodies=[]
    async def callback():
        bodies.append(len(bodies));saved.append(calls._native_dispatch_activity.get())
        try:await engine.close()
        except RuntimeError as error:assert 'active callback' in str(error),error
        else:raise AssertionError('new live owner was hidden by expired metadata')
        return 59
    async def forward(inputs):return {'value':await calls.invoke_on_loop_in_context(captured,callback)}
    async def ordinary():
        async def body():return 'ordinary'
        return await calls.invoke_on_loop_in_context(contextvars.copy_context(),body)
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    try:
        first=await engine.start_graph_call(RequestKey('native-close','expired-first'),'run',{'request':1})
        assert not [frame for frame in await first.wait() if frame.kind=='error']
        expired=saved[0];captured.run(calls._native_dispatch_activity.set,expired)
        assert await asyncio.create_task(ordinary(),context=captured)=='ordinary'
        second=await engine.start_graph_call(RequestKey('native-close','expired-second'),'run',{'request':2})
        result=await second.wait();assert not [frame.error for frame in result if frame.kind=='error'],result
        assert bodies==[0,1] and captured.run(calls._native_dispatch_activity.get) is expired
    finally:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_canonical_actual_task_registration_joins_subclass_finally_despite_override_rejection():
    run_python(BLOCK_OLD+BOOT+r'''
from omni_flow.utils.native_runtime import asyncio as bridge
async def main():
    loop=asyncio.get_running_loop();factory=loop.get_task_factory();adapter=bridge.create_python_task
    creating=[False];tasks=[];entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event();events=[]
    class ActualTask(asyncio.Task):
        def add_done_callback(self,callback,*,context=None):
            self.registrations=getattr(self,'registrations',0)+1
            if self.registrations>1:raise RuntimeError('subclass rejected second completion registration')
            return super().add_done_callback(callback,context=context)
    def task_factory(loop,coroutine,*,context=None):
        if creating[0]:
            task=ActualTask(coroutine,loop=loop,context=context,eager_start=True);tasks.append(task);return task
        return asyncio.Task(coroutine,loop=loop,context=context)
    def actual_callback_task(coroutine,on_failure):
        creating[0]=True
        try:return adapter(coroutine,on_failure)
        finally:creating[0]=False
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:finalizing.set();await release.wait();events.append('physical')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward});closing=None
    loop.set_task_factory(task_factory);bridge.create_python_task=actual_callback_task
    try:
        await engine.start_graph_call(RequestKey('native-close','canonical-task'),'run',{'request':1});await entered.wait()
        closing=asyncio.create_task(engine.close());await finalizing.wait();await asyncio.sleep(0)
        assert not closing.done() and engine._dispatcher_binding.port.fileno()>=0 and events==[]
        release.set();await closing
        assert events==['physical'] and tasks[0].registrations==1
        assert engine._dispatcher_binding.port.fileno()==-1
    finally:
        loop.set_task_factory(factory);bridge.create_python_task=adapter;release.set()
        if closing is not None:await asyncio.gather(closing,return_exceptions=True)
        if engine._dispatcher_binding.port.fileno()>=0:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')


def test_unsupported_opaque_future_keeps_original_activity_and_blocks_engine_resource_release():
    run_python(BLOCK_OLD+BOOT+r'''
import gc,weakref
from omni_flow.utils.native_runtime import asyncio as bridge
from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
async def main():
    loop=asyncio.get_running_loop();adapter=bridge.create_python_task
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event();released=[];references=[];physical=[]
    class Opaque:
        def __init__(self,task):self.task=task
        def add_done_callback(self,*args,**kwargs):raise AssertionError('unverified callback registration was invoked')
        def cancel(self):return self.task.cancel()
    def opaque_callback_task(coroutine,on_failure):
        previous=loop.get_task_factory();loop.set_task_factory(asyncio.eager_task_factory)
        try:task=adapter(coroutine,on_failure)
        finally:loop.set_task_factory(previous)
        references.append(weakref.ref(task));return Opaque(task)
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:finalizing.set();await release.wait();physical.append('actual finally')
    async def release_resources(*args):released.append('resources released')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    bridge.create_python_task=opaque_callback_task
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','opaque-future'),'run',{'request':1})
        handle.register_pre_finish_finalizer(release_resources)
        await entered.wait();await finalizing.wait()
        fd=engine._dispatcher_binding.port.fileno()
        for operation in (engine.close,engine._dispatcher_binding.close):
            try:await operation()
            except EngineTerminalUnconfirmed:pass
            else:raise AssertionError('opaque completion was reported physically drained')
        try:engine._native.close()
        except EngineTerminalUnconfirmed:pass
        else:raise AssertionError('raw engine close bypassed original unconfirmed activity')
        assert engine._dispatcher_binding.port.fileno()==fd and released==[] and physical==[]
        gc.collect();assert references[0]() is not None
        release.set()
        while not references[0]().done():await asyncio.sleep(0)
        # A private inner Task finishing cannot certify an opaque provider's
        # rejected receipt. The same original activity/resources stay retained.
        assert physical==['actual finally'] and released==[]
        try:engine._dispatcher_binding.port.ensure_confirmed_close()
        except EngineTerminalUnconfirmed:pass
        else:raise AssertionError('opaque provider was guessed settled from its private Task')
        assert engine._dispatcher_binding.port.fileno()==fd
    finally:release.set();bridge.create_python_task=adapter
# This negative case deliberately leaves an unconfirmed original owner.
# asyncio.run would implicitly join every retained observer during shutdown.
loop=asyncio.new_event_loop();asyncio.set_event_loop(loop)
loop.run_until_complete(asyncio.wait_for(main(),8))
''')


@pytest.mark.parametrize("close_engine",[False,True])
def test_created_actual_task_scope_reset_failure_still_joins_its_physical_finally(close_engine):
    run_python(BLOCK_OLD+BOOT+f'\nclose_engine={close_engine!r}\n'+r'''
from omni_flow.utils.native_runtime import calls
async def main():
    loop=asyncio.get_running_loop();original=calls._native_dispatch_activity;failed=[];physical=[]
    entered,finalizing,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
    class Variable:
        def get(self):return original.get()
        def set(self,value):return original.set(value)
        def reset(self,token):
            original.reset(token)
            if entered.is_set() and not failed:failed.append(True);raise RuntimeError('created Task scope reset failed')
    async def forward(inputs):
        entered.set()
        try:await asyncio.Event().wait()
        finally:
            finalizing.set()
            while not release.is_set():
                try:await release.wait()
                except asyncio.CancelledError:pass
            physical.append('joined')
    engine=ControlFlowEngine(GraphParser(path).compile(),{'worker.interface.constant':forward})
    old_factory=loop.get_task_factory();closing=None
    loop.set_task_factory(asyncio.eager_task_factory);calls._native_dispatch_activity=Variable()
    try:
        handle=await engine.start_graph_call(RequestKey('native-close','created-reset-failure'),'run',{'request':1})
        await entered.wait();await finalizing.wait()
        closing=asyncio.create_task(engine.close()) if close_engine else asyncio.create_task(handle.wait())
        for _ in range(10):await asyncio.sleep(0)
        assert not closing.done() and physical==[]
        assert engine._dispatcher_binding.port.fileno()>=0
        release.set();await asyncio.wait_for(closing,2)
        frames=await handle.wait();errors=[str(frame.error) for frame in frames if frame.kind=='error']
        expected='control-flow engine shutdown' if close_engine else 'created Task scope reset failed'
        assert any(expected in error for error in errors),errors
        assert physical==['joined']
        if close_engine:assert engine._dispatcher_binding.port.fileno()==-1
    finally:
        calls._native_dispatch_activity=original;loop.set_task_factory(old_factory);release.set()
        if closing is not None:await asyncio.gather(closing,return_exceptions=True)
        if engine._dispatcher_binding.port.fileno()>=0:await engine.close()
asyncio.run(asyncio.wait_for(main(),8))
''')
