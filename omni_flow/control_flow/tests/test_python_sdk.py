"""Opaque SDK calls and sync iteration stay on fixed native workers."""
from test_python_roles import BLOCK_OLD, run_python


def test_sdk_opaque_calls_preserve_original_errors_and_captured_context():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
marker=contextvars.ContextVar('sdk-marker',default='unset')
marker.set('captured');context=contextvars.copy_context();marker.set('caller')
payload=object();seen=[];caller=threading.get_ident()
def call(value):
    seen.append((threading.get_ident(),marker.get()))
    return value
assert native.sdk_call(call,(payload,),context).result(2) is payload
assert seen==[(seen[0][0],'captured')] and seen[0][0]!=caller
assert marker.get()=='caller'
def fail(): raise LookupError('original SDK error')
try: native.sdk_call(fail,(),contextvars.copy_context()).result(2)
except LookupError as error: assert str(error)=='original SDK error'
else: raise AssertionError('SDK exception was changed')
''')


def test_sdk_stream_preserves_worker_context_opaque_values_and_one_physical_close():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
marker=contextvars.ContextVar('sdk-stream',default='unset')
marker.set('captured');context=contextvars.copy_context();marker.set('caller')
events=[];payload=object();caller=threading.get_ident()
class Frames:
    step=0
    def __next__(self):
        events.append(('next',threading.get_ident(),marker.get()))
        self.step+=1
        if self.step==1:
            marker.set('iterator-mutated')
            return payload
        raise StopIteration
    def close(self): events.append(('close',threading.get_ident(),marker.get()))
stream=native.sdk_stream(Frames(),context)
done,value=stream.next().result(2);assert not done and value is payload
assert stream.next().result(2)==(True,None)
stream.close().result(2);stream.close().result(2)
assert [event[0] for event in events]==['next','next','close']
assert [event[2] for event in events]==['captured','iterator-mutated','iterator-mutated']
assert len({event[1] for event in events})==1 and events[0][1]!=caller
assert marker.get()=='caller'
''')


def test_sdk_stream_close_joins_blocked_step_and_preserves_close_error():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
entered=threading.Event();release=threading.Event();closed=[]
class Frames:
    def __next__(self): entered.set();release.wait();return 3
    def close(self): closed.append(True);raise ValueError('original close error')
stream=native.sdk_stream(Frames(),contextvars.copy_context())
step=stream.next();assert entered.wait(2)
close=stream.close();assert not close.done() and not step.done() and closed==[]
release.set();assert step.result(2)==(False,3)
for future in [close,stream.close()]:
    try: future.result(2)
    except ValueError as error: assert str(error)=='original close error'
    else: raise AssertionError('close error was changed')
assert closed==[True]
''')


def test_sdk_pool_has_four_workers_and_queued_cancel_skips_python_call():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
entered=threading.Condition();release=threading.Event();workers=set();ran=[]
def block():
    with entered:
        workers.add(threading.get_ident());entered.notify_all()
    release.wait();return True
first=[native.sdk_call(block,(),contextvars.copy_context()) for _ in range(4)]
with entered: assert entered.wait_for(lambda:len(workers)==4,2)
queued=[native.sdk_call(lambda:ran.append(True),(),contextvars.copy_context()) for _ in range(8)]
assert all(future.cancel() for future in queued)
release.set();assert all(future.result(2) for future in first)
barriers=[native.sdk_call(lambda:True,(),contextvars.copy_context()) for _ in range(4)]
assert all(future.result(2) for future in barriers)
assert ran==[] and len(workers)==4
''')


def test_sdk_cancelled_queued_iterator_step_still_closes_physical_owner():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
entered=threading.Condition();release=threading.Event();workers=set();events=[]
def block():
    with entered:
        workers.add(threading.get_ident());entered.notify_all()
    release.wait()
calls=[native.sdk_call(block,(),contextvars.copy_context()) for _ in range(4)]
with entered: assert entered.wait_for(lambda:len(workers)==4,2)
class Frames:
    def __next__(self): events.append('next');return 1
    def close(self): events.append('close')
stream=native.sdk_stream(Frames(),contextvars.copy_context())
step=stream.next();assert step.cancel()
close=stream.close();assert not close.done()
release.set()
for call in calls: call.result(2)
close.result(2)
assert events==['close'] and step.cancelled()
''')


def test_sdk_idle_workers_take_calls_while_one_worker_is_blocked():
    run_python(BLOCK_OLD + '''
import contextvars, threading
from omni_flow.control_flow import _native as native
entered=threading.Event();release=threading.Event()
def block():
    entered.set();release.wait();return 'released'
blocked=native.sdk_call(block,(),contextvars.copy_context())
assert entered.wait(2)
try:
    calls=[native.sdk_call(lambda value:value,(i,),contextvars.copy_context()) for i in range(12)]
    assert [call.result(2) for call in calls]==list(range(12))
    assert not blocked.done()
finally:
    release.set()
    assert blocked.result(2)=='released'
''')


def test_sdk_closed_loop_closes_unscheduled_coroutine():
    run_python(BLOCK_OLD + '''
import asyncio, inspect
from omni_flow.control_flow import _native as native
async def work(): return 1
loop=asyncio.new_event_loop();loop.close();coroutine=work()
try: native.sdk_awaitable(coroutine,loop)
except RuntimeError as error: assert 'closed' in str(error)
else: raise AssertionError('closed event loop accepted a coroutine')
assert inspect.getcoroutinestate(coroutine)==inspect.CORO_CLOSED
''')


def test_cross_loop_awaitable_starts_before_shutdown_and_closes_cancelled_dispatch():
    run_python(BLOCK_OLD + '''
import asyncio, gc, warnings
from omni_flow.control_flow import native
calls=[]
loop=asyncio.new_event_loop()
async def body():
    calls.append('started')
    try:
        await asyncio.Event().wait()
    finally:
        calls.append('finished')
with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter('always',RuntimeWarning)
    discarded=body()
    cancelled=native().sdk_awaitable(discarded,loop)
    cancelled.cancel()
    loop.run_until_complete(asyncio.sleep(0))
    assert calls == [] and discarded.cr_frame is None
    result=native().sdk_awaitable(body(),loop)
    async def stop():
        assert calls == ['started']
        tasks=asyncio.all_tasks(loop)-{asyncio.current_task()}
        assert len(tasks)==1
        for task in tasks: task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
    loop.run_until_complete(stop())
    assert calls == ['started','finished'] and result.done()
    assert result.cancelled()
    loop.close()
    gc.collect()
    assert not [v for v in recorded if 'never awaited' in str(v.message)]
''')
