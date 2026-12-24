"""Unknown numerical fences retain the original native batch/hold owners."""
from test_python_roles import BLOCK_OLD, run_python
import pytest


@pytest.mark.parametrize('edge', ['direct', 'cause', 'context', 'group', 'cycle', 'ordinary'])
def test_numerical_fence_is_typed_and_does_not_release_media_on_unknown(edge):
    # Each Unknown case intentionally retains memory until process exit: no
    # actual provider exists here that can later certify the numerical fence.
    source = r'''
import asyncio, gc, weakref
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.batching import DynamicBatchingManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed

async def main():
    loop=asyncio.get_running_loop()
    dispatcher=CallbackDispatcher(loop,native().NativeDispatchPort,native().NativeCompletionPort)
    resources=native().RequestResourceCoordinator()
    async def noop(*args): pass
    resources.set_async_callbacks(dispatcher.port,noop,noop,noop)
    key=RequestKey('generic-physical-fence','one')
    gate=resources.start_generation(key)
    released=[]
    async def media_release(): released.append('media')
    hold=resources.acquire_hold(key,media_release,dispatcher=dispatcher.port)
    class Input: pass
    payload=Input(); reference=weakref.ref(payload)
    unknown=EngineTerminalUnconfirmed('original numerical fence')
    if EDGE == 'ordinary': failure=ValueError('EngineTerminalUnconfirmed is merely diagnostic text')
    elif EDGE == 'direct': failure=unknown
    elif EDGE == 'group': failure=BaseExceptionGroup('business group',[ValueError('first'),unknown])
    else:
        failure=RuntimeError('business wrapper')
        if EDGE == 'context': failure.__context__=unknown; failure.__suppress_context__=True
        else: failure.__cause__=unknown
        if EDGE == 'cycle': unknown.__context__=failure
    async def forward(batch): raise failure
    manager=DynamicBatchingManager('generic-fence',forward,max_wait_ms=0,loop=loop)
    pending=manager.enqueue_request(key,None,payload,loop,input_lease=hold)
    del payload
    try: await pending
    except BaseException as error:
        if EDGE == 'ordinary': assert isinstance(error,ValueError),repr(error)
        else: assert isinstance(error,EngineTerminalUnconfirmed),repr(error)
    else: raise AssertionError('failure was lost')
    if EDGE == 'ordinary':
        await manager.close()
        assert released == ['media'] and resources.hold_count(key)==0
        await asyncio.wrap_future(gate.terminal_release())
        resources.close(); await dispatcher.close()
    else:
        for _ in range(2):
            outcomes=await asyncio.gather(*(manager.close() for _ in range(16)),return_exceptions=True)
            assert all(isinstance(error,EngineTerminalUnconfirmed) for error in outcomes),outcomes
        assert released == [] and resources.hold_count(key)==1
        del pending, manager, hold
        gc.collect()
        assert reference() is not None and released == []
asyncio.run(main())
'''
    run_python(BLOCK_OLD + 'EDGE=' + repr(edge) + '\n' + source)
