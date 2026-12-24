"""Real graph cancellation must preserve captured MM IO until physical drain."""
import pytest

from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('origin', ['endpoint', 'context', 'coordinator'])
def test_cancel_keeps_captured_mm_scope_until_forward_finally(origin):
    run_python(BLOCK_OLD + f'origin={origin!r}\n' + '''
import asyncio, gc, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'omni_flow/data_flow/tests/native_python'))
import torch
import test_native_client as harness
from test_native_resources import adapter, configure
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager

with harness.fixture(configure=configure) as (client, _):
    request = client.begin_request('g', 's')
    resources = adapter(client)
    async def main():
        entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        completed, failures = [], []
        class Memory(NullMemoryManager):
            def native_control_service(self):
                return client.export_native_service()
        class Role(RoleImpl):
            async def constant(self, meta, inputs):
                try:
                    entered.set()
                    await asyncio.Future()
                finally:
                    closing.set()
                    await release.wait()
                    try:
                        tensor = await resources.create_output_async('completed', request, (8,), torch.int64, 'cpu')
                        tensor.fill_(17)
                        completed.append(tensor.tolist())
                        del tensor
                        gc.collect()
                        await resources.release_tmp_cache_async(request)
                    except BaseException as error:
                        failures.append(repr(error))
                        raise
        plan = GraphParser('benchmark/control_flow/graph.py').compile()
        role = Role('worker', '', _test_mode=True, _compiled_plans={'g': plan}, memory_manager=Memory())
        role.start()
        role._install_cancel_coordinator(asyncio.get_running_loop())
        handle = await role.start_graph_call('run', 's', {'request': 1}, gc_id='g', cancel_pre_call=False)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            if origin == 'endpoint':
                ack = await asyncio.wait_for(role._handle_cancel_graph_call(
                    {'session_id': 's', 'gc_id': 'g', 'interface': 'constant', 'cancel_id': 'stop'}), 5)
                assert ack['success'] and ack['accepted'] and ack['drain_pending'], ack
            elif origin == 'coordinator':
                accepted = await asyncio.wait_for(asyncio.wrap_future(role._cancel_coordinator.cancel({
                    'session_id': 's', 'gc_id': 'g', 'cancel_id': 'accepted',
                    'reason': 'stop', 'timeout_s': 5., 'wait': False})), 5)
                assert accepted['state'] == 'accepted' and not accepted['failures'], accepted
            else:
                await handle.request_cancel()
            await asyncio.wait_for(closing.wait(), 5)
            confirmed = None
            if origin == 'coordinator':
                confirmed = asyncio.wrap_future(role._cancel_coordinator.cancel({
                    'session_id': 's', 'gc_id': 'g', 'cancel_id': 'confirmed',
                    'reason': 'stop', 'timeout_s': 5., 'wait': True}))
                await asyncio.sleep(0)
                assert not confirmed.done(), 'physical ACK overtook blocked forward finally'
            drain = asyncio.create_task(handle.drain())
            assert not drain.done()
            release.set()
            await asyncio.wait_for(drain, 5)
            if confirmed is not None:
                receipt = await asyncio.wait_for(confirmed, 5)
                assert receipt['state'] == 'drained' and not receipt['failures'], receipt
            assert not failures, failures
            assert completed == [[17] * 8], completed
            assert role._admission.active_request_count == 0
        finally:
            release.set()
            await role.stop_async()
    asyncio.run(asyncio.wait_for(main(), 20))
    resources.close_resources()
''')


def test_remote_failed_cancel_hook_still_joins_original_captured_mm_finally():
    run_python(BLOCK_OLD + '''
import asyncio, copy, gc, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'omni_flow/data_flow/tests/native_python'))
import torch
import test_native_client as harness
from test_native_resources import adapter, configure
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher

with harness.fixture(configure=configure) as (client, config):
    request = client.begin_request('g', 's')
    resources = adapter(client)
    async def main():
        loop = asyncio.get_running_loop()
        entered, closing, release, queried, hook_entered, hook_release = [asyncio.Event() for _ in range(6)]
        forward_calls = []
        completed, failures, responses = [], [], []
        class Memory(NullMemoryManager):
            def native_control_service(self): return client.export_native_service()
        class Role(RoleImpl):
            SERIALIZE_GRAPH_CALLS = True
            async def constant(self, meta, inputs):
                forward_calls.append(inputs['request'])
                try:
                    entered.set()
                    await asyncio.Future()
                finally:
                    closing.set()
                    await release.wait()
                    try:
                        tensor = await resources.create_output_async('after-failed-hook', request, (8,), torch.int64, 'cpu')
                        tensor.fill_(23)
                        completed.append(tensor.tolist())
                        del tensor
                        gc.collect()
                        await resources.release_tmp_cache_async(request)
                    except BaseException as error:
                        failures.append(repr(error))
                        raise
            async def cancel_constant(self, context):
                assert not closing.is_set(), 'false-policy hook lost its live forward'
                hook_entered.set()
                await hook_release.wait()
                raise RuntimeError('intentional business cancel failure')
        plan = GraphParser('benchmark/control_flow/graph.py').compile()
        role = Role('worker', '', _test_mode=True, _compiled_plans={'g': plan}, memory_manager=Memory())
        role.start()
        role._install_cancel_coordinator(loop)
        handle = await role.start_graph_call('run', 's', {'request': 1}, gc_id='g', cancel_pre_call=False)
        def dispatch(path, body, reply):
            assert path == '/cancel-original'
            if body.get('wait_for_drain'): loop.call_soon_threadsafe(queried.set)
            pending = asyncio.run_coroutine_threadsafe(role._handle_cancel_graph_call(body), loop)
            def finish(future):
                result = future.result()
                if not body.get('wait_for_drain'): responses.append(result)
                reply.complete(result)
            pending.add_done_callback(finish)
        server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, dispatch, True)
        port = int(server.endpoints[0].rsplit(':', 1)[1])
        registry = native().NativeServiceRegistry({'role_name':'worker','ip':'127.0.0.1',
            'port':port,'dp_size':1,'redis_url':harness.fixture_redis_url(config)})
        # One-time fixture registration; the coordinator performs all request
        # discovery/mark/snapshot IO through the Rust registry itself.
        registry.register_cancel_graph_call('s','g')
        registry.register_cancel_interface('s','g','constant','/cancel-original')
        async def owner(raw): return None
        async def forbidden(raw): raise AssertionError('no local business endpoint')
        admission = native().RoleAdmission(4)
        admission.open()
        dispatcher = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
        coordinator = native().CancelCoordinator('origin','127.0.0.1',0,admission,forbidden,
            owner,dispatcher.port,registry=registry)
        operation = None
        try:
            await asyncio.wait_for(entered.wait(), 5)
            # Session serialization legitimately queues a replacement. Its
            # cancellation must join only that pending start, never look up
            # and cancel/drain the predecessor under the same external name.
            # Queue it before the hook seals admission: a later new ticket
            # would correctly observe that seal and be rejected immediately.
            replacement = asyncio.create_task(role.start_graph_call('run','s',
                {'request':2},gc_id='g',cancel_pre_call=False))
            await asyncio.sleep(.02)
            assert not replacement.done() and forward_calls == [1], forward_calls
            assert role._admission.active_request_count == 1
            operation = asyncio.wrap_future(coordinator.cancel({'session_id':'s','gc_id':'g',
                'cancel_id':'failed-hook','reason':'stop','timeout_s':5.,'wait':True}))
            await asyncio.wait_for(hook_entered.wait(), 5)
            replacement.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(replacement), 2)
            except asyncio.TimeoutError as error:
                raise AssertionError('queued cancellation joined the original generation') from error
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError('queued replacement did not propagate cancellation')
            assert forward_calls == [1] and not closing.is_set(), forward_calls
            hook_release.set()
            await asyncio.wait_for(closing.wait(), 5)
            await asyncio.wait_for(queried.wait(), 5)
            assert responses and not responses[0]['success'], responses
            assert responses[0]['physical_drain']['state'] == 'pending', responses
            assert responses[0]['physical_drain']['ticket']['generations'], responses
            assert not operation.done(), 'hook failure abandoned the remote physical receipt'
            assert not completed
            body = {'session_id':'s','gc_id':'g','interface':'constant','cancel_id':'failed-hook','wait_for_drain':True}
            for field, value in [('owner','another-boot'),('generations',['another-generation'])]:
                ticket = copy.deepcopy(responses[0]['physical_drain']['ticket'])
                ticket[field] = value
                rejected = await asyncio.wait_for(role._handle_cancel_graph_call({**body,'drain_ticket':ticket}), 2)
                assert not rejected['success'] and not rejected.get('drained'), rejected
                assert not operation.done()
            missing = await role._handle_cancel_graph_call(body)
            assert not missing['success'] and 'ticket' in missing['error'], missing
            release.set()
            receipt = await asyncio.wait_for(operation, 5)
            assert receipt['state'] == 'partial', receipt
            assert any('intentional business cancel failure' in value for value in receipt['failures'].values()), receipt
            await asyncio.wait_for(handle.drain(), 5)
            assert completed == [[23] * 8] and not failures, (completed, failures)
            assert role._admission.active_request_count == role._resources.generation_count == 0
            assert role._gp_leases.active_count == 0
        finally:
            hook_release.set()
            release.set()
            if operation is not None and not operation.done():
                await asyncio.wait_for(operation, 5)
            coordinator.close()
            await dispatcher.close()
            server.close()
            native().close_native_rpc_clients()
            await role.stop_async()
    asyncio.run(asyncio.wait_for(main(), 25))
    resources.close_resources()
''')


def test_local_discovered_business_hook_acquires_physical_hold_before_callback_and_drain():
    run_python(BLOCK_OLD + '''
import asyncio
import torch
from omni_flow.data_flow.client.errors import NativeCancelled
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    import test_native_client as harness
    entered,hook_entered,hook_release,closing,release=[asyncio.Event() for _ in range(5)]
    observations=[];completed=[];failures=[];rejected=[]
    registry=native().NativeServiceRegistry({'role_name':'worker','ip':'127.0.0.1','port':123,
        'dp_size':1,'redis_url':harness.fixture_redis_url(memory.config)})
    class Role(RoleImpl):
        async def constant(self,meta,inputs):
            # Capture the original grant before cancellation. Starting a new
            # by-name allocation after the namespace is cancelled is invalid.
            tensor=await memory.create_output_async('after-local-hook',meta.request_key.gc_id,
                (4,),torch.int64,'cpu',session_id=meta.request_key.session_id)
            try:
                entered.set();await asyncio.Future()
            finally:
                closing.set();await release.wait()
                try:
                    try:
                        late=await memory.create_output_async('late-local-hook',meta.request_key.gc_id,
                            (4,),torch.int64,'cpu',session_id=meta.request_key.session_id)
                    except NativeCancelled:
                        rejected.append(True)
                    else:
                        del late
                        raise AssertionError('cancelled namespace admitted a new by-name allocation')
                    tensor.fill_(31);completed.append(tensor.tolist());del tensor
                except BaseException as error:
                    failures.append(repr(error));raise
        async def cancel_constant(self,ctx):
            snapshot=self._engines['g']._native.snapshot()
            detail=next(item for item in snapshot['context_details'] if item['request']==ctx.request.as_dict())
            observations.append(detail['activity'].get('cancel-hook',0))
            assert observations[-1]>=1, 'local business callback started before its physical owner hold'
            assert not closing.is_set(), 'business hook lost its live forward'
            hook_entered.set();await hook_release.wait()
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory,service_registry=registry)
    role.ip,role.port='127.0.0.1',123
    role.start()
    handle=await role.start_graph_call('run','local-owner',{'request':1},gc_id='local-g',cancel_pre_call=False)
    cancelling=None
    try:
        await asyncio.wait_for(entered.wait(),3)
        # Original registry publication routes this through CancelDriver.local_hook,
        # without the endpoint_hook_owned outer hold used by a remote RPC.
        cancelling=asyncio.create_task(role.cancel_graph_call('local-owner','local-g',wait=True,timeout=5))
        await asyncio.wait_for(hook_entered.wait(),3)
        assert observations and not cancelling.done(), (observations,cancelling.done())
        hook_release.set();await asyncio.wait_for(closing.wait(),3)
        assert not cancelling.done() and not completed, (cancelling.done(),completed)
        release.set();await asyncio.wait_for(cancelling,3)
        await handle.drain()
        assert completed==[[31]*4] and rejected==[True], (completed,rejected,failures)
        assert role._resources.generation_count==role._resources.physical_count==0, (role._resources.generation_count,role._resources.physical_count,role.benchmark_snapshot())
    finally:
        hook_release.set();release.set()
        if cancelling is not None: await asyncio.gather(cancelling,return_exceptions=True)
        await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory),12))
''')


@pytest.mark.parametrize('direct_native', [False, True])
def test_independent_registered_business_hook_keeps_original_mm_owner_after_observer_cancel(direct_native):
    run_python(BLOCK_OLD + f'direct_native={direct_native!r}\n' + '''
import asyncio,torch
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role_lifecycle import InterfaceCancelContext
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    entered,finish,hook_entered,hook_release,forward_done=[asyncio.Event() for _ in range(5)]
    observations=[];writes=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs):
            tensor=await memory.create_output_async('registered-hook',meta.request_key.gc_id,
                (4,),torch.int64,'cpu',session_id=meta.request_key.session_id)
            entered.set();await finish.wait();tensor.fill_(37);writes.append(tensor.tolist());del tensor
            forward_done.set();return {'value':1}
        async def cancel_constant(self,ctx):
            detail=next(row for row in self._engines['g']._native.snapshot()['context_details']
                if row['request']==ctx.request.as_dict())
            observations.append(detail['activity'].get('cancel-hook',0));hook_entered.set()
            await hook_release.wait()
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory);role.start()
    pending=draining=None
    try:
        handle=await role.start_graph_call('run','independent',{'request':1},gc_id='g',cancel_pre_call=False)
        await asyncio.wait_for(entered.wait(),3)
        ctx=InterfaceCancelContext(RequestKey('independent','g'),'standalone','stop','worker','constant')
        # There is no outer CancelDriver.hook/endpoint owner around this call.
        pending=(asyncio.wrap_future(role._cancel_coordinator.invoke_registered_hook(ctx)) if direct_native
            else asyncio.create_task(role._invoke_active_cancel_hook(ctx)))
        await asyncio.wait_for(hook_entered.wait(),3)
        assert observations and observations[0]>=1,observations
        pending.cancel('observer');finish.set();await asyncio.wait_for(forward_done.wait(),3)
        draining=asyncio.create_task(handle.drain());await asyncio.sleep(.02)
        assert pending.done() is direct_native and not draining.done()
        assert writes==[[37]*4],writes
        assert role._resources.generation_count==1 and role._admission.active_request_count==1
        hook_release.set()
        try: await asyncio.wait_for(pending,3)
        except asyncio.CancelledError: pass
        else: raise AssertionError('standalone hook observer cancellation lost')
        await asyncio.wait_for(draining,3)
        assert role._resources.generation_count==role._resources.physical_count==role._admission.active_request_count==0
        assert (await memory.request_async('health'))['tmp_used_bytes']==0
    finally:
        finish.set();hook_release.set()
        if pending is not None: await asyncio.gather(pending,return_exceptions=True)
        if draining is not None: await asyncio.gather(draining,return_exceptions=True)
        await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory),15))
''')
