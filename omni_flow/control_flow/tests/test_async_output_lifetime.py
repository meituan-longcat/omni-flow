"""The real output adapter releases its local borrows before terminal ACK."""
import pytest
from test_python_roles import run_python

@pytest.mark.parametrize('membership', [False, True])
@pytest.mark.parametrize('sync_factory', [False, True])
@pytest.mark.parametrize('mode', ['complete', 'cancel', 'cancel_emit', 'error', 'value'])
@pytest.mark.parametrize('timeline', [False, True])
def test_adapter_releases_output_before_terminal_ack(mode, timeline, sync_factory, membership):
    run_python(f'membership={membership!r}\nmode={mode!r}\nwith_timeline={timeline!r}\nsync_factory={sync_factory!r}\n' + '''
import asyncio, weakref
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext
from omni_flow.control_flow.sdk import execution

async def main():
    refs, terminal, left = [], [], []
    emitted = asyncio.Event()
    ended = asyncio.Event()
    class Frame: pass
    def frame():
        item=Frame(); refs.append(weakref.ref(item)); return item
    async def stream(value):
        yield frame()
        yield frame()
        if mode == 'cancel': await asyncio.Future()
        if mode == 'error': raise ValueError('producer failed')
    async def value(inputs): return frame()
    class Emitter:
        def emit_async(self, fields, loop, port):
            emitted.set(); future=loop.create_future()
            if mode != 'cancel_emit': future.set_result(None)
            return future
        def finish(self): terminal.append(('finish', [ref() is None for ref in refs])); ended.set()
        def fail(self, *error): terminal.append(('fail', [ref() is None for ref in refs])); ended.set()
    callbacks=[]
    engine=object.__new__(execution.ControlFlowEngine)
    engine.boundary=SimpleNamespace(decode=lambda request, value, **kw:value)
    engine._callback_loop=[asyncio.get_running_loop()]
    engine._native=SimpleNamespace(register_forward=lambda node, callback, *args:callbacks.append(callback))
    engine._ensure_callback_dispatcher=lambda:None
    prepared=SimpleNamespace(encoded=lambda:({'kind':'value','value':{}}, {
        'request':None, 'node_key':'n', 'activation_id':1, 'group_id':None,
        'user_meta':{},'config':{},'base_path':[], 'timeline':{} if with_timeline else None}))
    invocation=lambda *args:SimpleNamespace(timeline=args[-1])
    with patch.object(execution,'ForwardInvocation',invocation), patch.object(execution,'_business_context',lambda _:nullcontext()):
        producer=value if mode=='value' else stream
        if membership and mode != 'value':
            from omni_flow.control_flow.sdk.role import RoleImpl as Role
            async def enter(*args,**kwargs): return (1,False)
            async def call(method,*args): return method(*args)
            role=SimpleNamespace(_resolve_cancel_hook=lambda _:None,
                _enter_cancel_interface_async=enter,
                _leave_cancel_interface=lambda *a:left.append([ref() is None for ref in refs]),
                _call_forward=call)
            current=SimpleNamespace(request=None,node_key='n',activation_id=1,user_meta={})
            execution.current_forward_invocation=lambda:current
            producer=Role._sdk_forward_window(role,'run',producer,False)
        def factory(inputs): return producer(inputs)
        engine.register_forward('n',factory if sync_factory else producer,output_capture=lambda item:{'value':1})
        task=callbacks[0](prepared,Emitter(),None)
        if sync_factory: task=asyncio.wrap_future(task)
        if mode.startswith('cancel'):
            await emitted.wait(); await asyncio.sleep(0); task.cancel()
        try: await task
        except asyncio.CancelledError:
            assert mode.startswith("cancel")
        await asyncio.wait_for(ended.wait(), 3)
    assert all(all(released) for released in left), left
    assert refs and terminal == [('fail' if mode in ('cancel','cancel_emit','error') else 'finish', [True]*len(refs))], terminal
asyncio.run(main())
''')

@pytest.mark.parametrize('cancel', [False, True])
def test_role_window_drops_borrowed_output_before_leaving_membership(cancel):
    run_python(f'cancel={cancel!r}\n' + '''
import asyncio, weakref
from types import SimpleNamespace
from unittest.mock import patch
from omni_flow.control_flow.sdk.role import RoleImpl as Role
from omni_flow.control_flow.sdk import execution
async def main():
    refs, left = [], []
    class Frame: pass
    async def producer(inputs):
        item=Frame(); refs.append(weakref.ref(item))
        try:
            yield item
            if cancel: await asyncio.Future()
        finally:
            item=None
    async def enter(*args,**kwargs): return (1,False)
    async def call(method,*args): return method(*args)
    role=SimpleNamespace(_resolve_cancel_hook=lambda _:None,
        _enter_cancel_interface_async=enter,
        _leave_cancel_interface=lambda *a:left.append([ref() is None for ref in refs]),
        _call_forward=call)
    invocation=SimpleNamespace(request=None,node_key='n',activation_id=1,user_meta={})
    with patch.object(execution,'current_forward_invocation',lambda:invocation):
        wrap=Role._sdk_forward_window(role,'run',producer,False)
        stream=wrap({})
        item=await anext(stream);item=None
        if cancel:
            task=asyncio.create_task(anext(stream));await asyncio.sleep(0);task.cancel()
            try:await task
            except asyncio.CancelledError:pass
        else:
            try:await anext(stream)
            except StopAsyncIteration:pass
        await stream.aclose()
    assert left==[[True]],left
asyncio.run(main())
''')

@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('mode', ['complete', 'factory_error', 'cancel_first'])
def test_native_membership_drains_iterator_owner_before_terminal(asynchronous, mode):
    # Covers the retired wrapper's setup failure, pre-first-pull cancellation,
    # owner/child lifetime and exactly-once close at the production boundary.
    run_python(f'asynchronous={asynchronous!r}\nmode={mode!r}\n' + '''
import asyncio, threading, weakref
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.protocol import RequestKey

async def main():
    refs, closed, pulls = [], [], []
    entered, release = threading.Event(), threading.Event()
    class Child:
        def __init__(self, owner): self.owner=weakref.ref(owner); refs.append(weakref.ref(self)); self.used=False
        def __iter__(self): return self
        def __aiter__(self): return self
        def __next__(self):
            if self.used: raise StopIteration
            self.used=True; pulls.append(1); return {'value':1}
        async def __anext__(self):
            if self.used: raise StopAsyncIteration
            self.used=True; pulls.append(1); return {'value':1}
        def close(self): closed.append(self.owner() is not None)
        async def aclose(self):
            await asyncio.sleep(0)
            closed.append(self.owner() is not None)
    class Owner:
        def __init__(self): refs.append(weakref.ref(self))
        def close(self): closed.append(True)
        async def aclose(self): closed.append(True)
    class SyncSource(Owner):
        def __iter__(self):
            if mode=='factory_error': raise ValueError('iterator setup failed')
            return Child(self)
    class AsyncSource(Owner):
        def __aiter__(self):
            if mode=='factory_error': raise ValueError('iterator setup failed')
            return Child(self)
    class Role(RoleImpl):
        async def constant(self, meta, inputs):
            source=AsyncSource() if asynchronous else SyncSource()
            entered.set()
            if mode=='cancel_first':
                while not release.is_set():
                    try: await asyncio.sleep(.001)
                    except asyncio.CancelledError: pass
            return source
        async def cancel_constant(self, context): pass
    role=Role('worker','',_test_mode=True,
        _compiled_plans={'g':GraphParser('benchmark/control_flow/graph.py').compile()},
        memory_manager=NullMemoryManager())
    role.start()
    try:
        request=RequestKey('lifetime',mode)
        handle=await role.start_graph_call('run',request.session_id,{'request':0},gc_id=request.gc_id,cancel_pre_call=False)
        async def consume(): return [frame async for frame in handle]
        consuming=asyncio.create_task(consume())
        assert await asyncio.to_thread(entered.wait,3)
        if mode=='cancel_first':
            await handle.request_cancel('before first pull')
            assert role._active_cancel_interfaces.member_count==1
            assert not consuming.done()
            release.set()
        frames=await asyncio.wait_for(consuming,3)
        await asyncio.wait_for(handle.drain(),3)
        assert role._active_cancel_interfaces.member_count==0
        assert refs and all(ref() is None for ref in refs), [ref() for ref in refs]
        assert closed==[True],closed
        assert frames[-1].success == (mode=='complete'),frames
        if mode=='cancel_first': assert not pulls,pulls
        if mode=='factory_error': assert 'iterator setup failed' in frames[-1].error
    finally:
        release.set()
        await role.stop_async()
asyncio.run(asyncio.wait_for(main(),12))
''')
