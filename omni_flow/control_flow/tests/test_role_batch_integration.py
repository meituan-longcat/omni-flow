"""Role-selected batching retains physical inputs and runs business code in Rust workers."""
from test_python_roles import BLOCK_OLD, run_python
import pytest

BOOT = '''
import asyncio, threading
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
path = 'benchmark/control_flow/graph.py'
class Memory(NullMemoryManager):
    pass
'''


def test_role_dynamic_batch_materializes_awaited_sync_generator_on_original_native_worker():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop(); main_thread=threading.get_ident(); workers=[]; batches=[]
    memory=Memory(); plan=GraphParser(path).compile()
    role=RoleImpl('worker','unused',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory,service_registry=None)
    # None explicitly binds a local graph with no discovery service. Native
    # resources still own all holds, cancellation and physical batch drain;
    # real Redis registration is covered by resource/discovery integration.
    role._active_cancel_interfaces=native().ActiveCancelInterfaces('worker')
    role.http_server=SimpleNamespace(worker_loop=loop)
    async def business(batch):
        batches.append(len(batch))
        def frames():
            workers.append(threading.get_ident())
            for part in [1,2]: yield {key:{'value':part} for key in batch}
        return frames()
    spec={'interface_name':'constant','max_batch_size':4,'max_wait_ms':100,'max_concurrent_batches':1}
    forward,legacy=role._make_batched_forward(spec,business)
    engine=ControlFlowEngine(plan,loop=loop)
    role._engines={'g':engine}
    role._configure_native_engine(engine, 'g')
    engine.register_forward('worker.interface.constant',forward,legacy=legacy,active_interfaces=role._active_cancel_interfaces,interface='constant',has_cancel=False)
    handles=await asyncio.gather(*(engine.start_graph_call(RequestKey('s'+str(i),'g'),'run',{'request':i}) for i in range(4)))
    results=await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)),3)
    assert batches==[4], batches
    assert all(frames[0].data=={'value':[1,2]} for frames in results), [[frame.data for frame in frames] for frames in results]
    assert workers and all(worker!=main_thread for worker in workers), (workers,main_thread)
    assert role._active_cancel_interfaces.member_count==0 and role._resources.generation_count==0, (role._active_cancel_interfaces.member_count,role._resources.generation_count)
    await engine.close()
    await asyncio.gather(*(manager.close() for manager in role._batching_managers.values()))
    role._resources.close()
asyncio.run(main())
''')


def test_role_continue_batch_expands_awaited_sync_generator_on_native_worker():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    loop=asyncio.get_running_loop(); main_thread=threading.get_ident(); workers=[]; closed=[]
    memory=Memory(); plan=GraphParser(path).compile()
    role=RoleImpl('worker','unused',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory,service_registry=None)
    role._active_cancel_interfaces=native().ActiveCancelInterfaces('worker')
    async def business(meta,inputs):
        def frames():
            try:
                for part in [1,2]:
                    workers.append(threading.get_ident()); yield {'value':part}
            finally: closed.append(True)
        return frames()
    forward,legacy=role._make_continue_batched_forward({'interface_name':'constant'},business)
    engine=ControlFlowEngine(plan,loop=loop)
    role._engines={'g':engine}
    role._configure_native_engine(engine, 'g')
    engine.register_forward('worker.interface.constant',forward,legacy=legacy,active_interfaces=role._active_cancel_interfaces,interface='constant',has_cancel=False)
    handle=await engine.start_graph_call(RequestKey('s','g'),'run',{'request':0})
    frames=await asyncio.wait_for(handle.drain(),3)
    assert [frame.data for frame in frames[:-1]]==[{'value':1},{'value':2}] and closed==[True]
    assert workers and all(worker!=main_thread for worker in workers), (workers,main_thread)
    assert role._resources.generation_count==0
    await engine.close()
    await asyncio.gather(*(manager.close() for manager in role._continue_batching_managers.values()))
    role._resources.close()
asyncio.run(main())
''')


def test_dynamic_batch_rejects_unbound_python_resource_hooks_before_serving():
    run_python(BOOT + '''
async def main():
    class CustomMemory:
        async def begin_request_async(self, request): pass
        async def handoff_batch_outputs_async(self, *args): return args[-1]
    class Role:
        memory_manager=CustomMemory()
    try:
        RoleImpl._native_batch_resources(Role(), 'encode')
    except TypeError as error:
        assert 'native batch resource' in str(error)
    else:
        raise AssertionError('Python resource hooks silently bypassed')
asyncio.run(main())
''')


def test_inline_only_role_rejects_batch_request_argument_without_native_resources():
    run_python(BOOT + "\n" + '''
async def main():
    plan=GraphParser(path).compile()
    role=RoleImpl('worker','unused',_test_mode=True,_compiled_plans={'g':plan},memory_manager=Memory(),service_registry=None)
    async def business(batch,batch_rid):
        raise AssertionError('unbound batch request reached business code')
    try:
        role._make_batched_forward({'interface_name':'constant','max_batch_size':4,'max_wait_ms':10,'max_concurrent_batches':1},business)
    except ValueError as error:
        assert 'batch_request_arg requires native_resources' in str(error)
    else:
        raise AssertionError('inline role silently accepted an unbound batch request')
    role._resources.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('awaited', [False, True])
def test_role_dynamic_batch_custom_async_iterator_keeps_frames_and_close(awaited):
    source = '''
async def main():
    loop=asyncio.get_running_loop(); closed=[]
    plan=GraphParser(path).compile()
    role=RoleImpl('worker','unused',_test_mode=True,_compiled_plans={'g':plan},memory_manager=Memory(),service_registry=None)
    role._active_cancel_interfaces=native().ActiveCancelInterfaces('worker')
    role.http_server=SimpleNamespace(worker_loop=loop)
    class Frames:
        def __init__(self,batch): self.batch=batch; self.part=0
        def __aiter__(self): return self
        async def __anext__(self):
            self.part+=1
            if self.part>2: raise StopAsyncIteration
            await asyncio.sleep(0)
            return {key:{'value':self.part} for key in self.batch}
        async def aclose(self): closed.append(True)
    def business(batch): return Frames(batch)
    forward,legacy=role._make_batched_forward({'interface_name':'constant','max_batch_size':4,'max_wait_ms':100,'max_concurrent_batches':1},business)
    engine=ControlFlowEngine(plan,loop=loop);role._engines={'g':engine};role._configure_native_engine(engine,'g')
    engine.register_forward('worker.interface.constant',forward,legacy=legacy,active_interfaces=role._active_cancel_interfaces,interface='constant',has_cancel=False)
    try:
        handles=await asyncio.gather(*(engine.start_graph_call(RequestKey('s'+str(i),'g'),'run',{'request':i}) for i in range(4)))
        results=await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)),3)
        assert all(frames[0].data=={'value':[1,2]} for frames in results), [[frame.data for frame in frames] for frames in results]
        assert closed==[True],closed
        assert role._resources.generation_count==0 and role._active_cancel_interfaces.member_count==0
    finally:
        await engine.close()
        await asyncio.gather(*(manager.close() for manager in role._batching_managers.values()))
        role._resources.close()
asyncio.run(main())
'''
    if awaited:
        source = source.replace('def business(batch): return Frames(batch)',
                                'async def business(batch): return Frames(batch)')
    run_python(BLOCK_OLD + BOOT + source)
