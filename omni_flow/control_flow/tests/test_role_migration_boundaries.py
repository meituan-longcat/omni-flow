"""Model-independent migration regressions at business and resource boundaries."""
import pytest
from test_python_roles import BLOCK_OLD, run_python
from test_role_resource_integration import BOOT, CAPACITY_WIRE_BOOT

@pytest.mark.parametrize('fail', [False, True, 'empty'])
@pytest.mark.parametrize('join', [False, True])
def test_sync_generator_worker_and_slb_failure_drain(fail, join):
    run_python(BLOCK_OLD + BOOT + CAPACITY_WIRE_BOOT + f'\nfail={fail!r}\njoin={join!r}\n' + '''
def capacity_plan():
    return GraphParser('omni_flow/control_flow/tests/fixtures/slb_join_graph.py' if join else
                       'omni_flow/control_flow/tests/fixtures/sync_generator_graph.py').compile()
async def main():
    threads=[]
    class Entry(RoleImpl):
        def parse_request(self,meta,inputs):
            try: asyncio.get_running_loop()
            except RuntimeError: pass
            else: raise AssertionError('generator executed on asyncio loop')
            threads.append(threading.get_ident())
            if fail == 'empty': return
            if fail is True: raise ValueError('intentional business failure')
            yield {'full_text_ids':[1], 'request_step':0,'max_new_tokens':1,
                   'sampling_params':{},'input_extra_infos':{}}
    class Worker(RoleImpl):
        def transform(self,meta,inputs):return {'derived':2}
        def generate(self,meta,inputs):
            return {'output_text':'ok','output_tokens':[2],'step':1}
    entry,worker=capacity_roles(Entry,Worker,NullMemoryManager())
    try:
        for index in range(2):
            handle=await entry.start_graph_call('run','session',{'input_request':1},
                                               gc_id=str(index),cancel_pre_call=False)
            frames=await asyncio.wait_for(handle.drain(),3)
            assert threads and all(t != threading.get_ident() for t in threads)
            if fail is True:
                assert any('intentional business failure' in (f.error or '') for f in frames),frames
            else: assert frames[-1].success,frames
            assert all(e.context_count==0 for e in entry._engines.values())
            assert all(role._resources.quarantined_count==0 for role in (entry,worker))
    finally:
        await entry.stop_async();await worker.stop_async()
asyncio.run(main())
''')

@pytest.mark.parametrize('asynchronous', [False, True])
def test_business_media_resource_callbacks_require_explicit_native_binding(asynchronous):
    run_python(BLOCK_OLD + BOOT + f'\nasynchronous={asynchronous!r}\n' + """
from omni_flow.control_flow import native
calls=[]
class Store:
    def new_scope_id(self,*args): calls.append('create')
    def stage_tree(self,*args): calls.append('stage')
    def release_scope(self,*args): calls.append('release')
if asynchronous:
    async def forbidden(*args): raise AssertionError('runtime Python MM invoked')
    Store.new_scope_id=Store.stage_tree=Store.release_scope=forbidden
try: native().RoleMediaScopes(Store())
except TypeError as error: assert 'native_scope_service' in str(error),error
else: raise AssertionError('Python MM provider admitted')
assert not calls
""")


def test_native_request_service_respects_mm_operation_overrides():
    run_python(BLOCK_OLD + BOOT + """
from omni_flow.data_flow.client.manager import NativeDataFlowManager
from types import MethodType
memory=object.__new__(NativeDataFlowManager)
sentinel=object()
memory._native_client=SimpleNamespace(export_native_service=lambda:sentinel)
assert memory.native_request_service() is sentinel
for name in ('begin_request','begin_request_async','_begin_request_steps','native_async_method'):
    original=getattr(NativeDataFlowManager,name)
    def override(*args,**kwargs): raise AssertionError('capability check invoked MM operation')
    setattr(memory,name,MethodType(override,memory))
    assert memory.native_request_service() is None
    delattr(memory,name)
    try:
        setattr(NativeDataFlowManager,name,override)
        assert memory.native_request_service() is None
    finally:
        setattr(NativeDataFlowManager,name,original)
    assert memory.native_request_service() is sentinel
""")

@pytest.mark.parametrize('mode', ['async_only', 'sync_only', 'absent'])
def test_mm_shutdown_requires_explicit_async_capability(mode):
    run_python(BLOCK_OLD + BOOT + f'\nmode={mode!r}\n' + '''
async def main():
    calls=[]
    class Memory(NullMemoryManager):
        pass
    async def stop_async(self):
        calls.append('async')
    def stop(self):
        raise AssertionError('synchronous MM stop must never execute')
    if mode == 'async_only':
        Memory.stop_async=stop_async
    elif mode == 'sync_only':
        Memory.stop=stop
    if mode in ('async_only', 'sync_only'):
        try:
            Memory()
        except TypeError as error:
            assert 'requires a native resource service' in str(error), error
            return
        raise AssertionError(f'NullMemoryManager accepted Python override in mode={mode}')
    memory=Memory()
    role=RoleImpl('entry','unused',_test_mode=True,
        _compiled_plans={'run':GraphParser(path).compile()},memory_manager=memory)
    role.start()
    await role.stop_async()
    assert calls == [], calls
asyncio.run(main())
''')
