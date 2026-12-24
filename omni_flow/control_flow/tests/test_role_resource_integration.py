"""Actual Role interfaces exercise native capacity, media and cancel ownership."""
from test_python_roles import BLOCK_OLD, run_python
import pytest

BOOT = '''
import asyncio, json, threading
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
path='benchmark/control_flow/graph.py'
'''


CAPACITY_WIRE_BOOT = '''
import ast, os
from dataclasses import dataclass
from pathlib import Path
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import Dependency, StructuredGraph as Graph, GraphCallNode, InterfaceNode
from omni_flow.control_flow.sdk.transport import CanonicalRouteCache, Endpoint; from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport

# Reuse the existing socket-independent RPC primitives, without importing the
# historical backend or executing any of its tests. All graph/transport and
# resource ownership exercised below belongs to the real native runtime.
fixture_path = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_zmq.py')
fixture = ast.parse(fixture_path.read_text(), filename=str(fixture_path))
helper_names = {'Request', 'Network', 'Server', 'Resolver', 'RouteInstall', 'DirectInstaller'}
helpers = [node for node in fixture.body if isinstance(node, ast.ClassDef) and node.name in helper_names]
assert len(helpers) == len(helper_names)
exec(compile(ast.Module(body=helpers, type_ignores=[]), str(fixture_path), 'exec'), globals())
os.environ['__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__'] = '600'

def capacity_plan():
    marker = 'Placeholder(name="request")'
    root = GraphCallNode(role='entry', call_name='run',
        inputs_or=[[Dependency(source=marker, local_name=marker)]])
    source = InterfaceNode(role='entry', interface_name='produce',
        inputs_or=[[Dependency(source=root.full_name, source_output='request', local_name='request')]])
    worker = InterfaceNode(role='worker', interface_name='constant',
        inputs_or=[[Dependency(source=source.full_name, source_output='value', local_name='value')]])
    root.wait_outputs_or = [[Dependency(source=worker.full_name, source_output='answer', local_name='answer')]]
    return compile_graph(Graph(roles=['entry', 'worker'],
        graph_call_nodes={root.full_name: root},
        interface_nodes={node.full_name: node for node in (source, worker)},
        all_nodes=[root, source, worker]))

def capacity_roles(entry_class, worker_class, memory, entry_memory=None):
    plan, network = capacity_plan(), Network()
    endpoints = {name: Endpoint(name, name, name + '-boot', ip='127.0.0.1', port=port)
                 for name, port in (('entry', 19801), ('worker', 19802))}
    routes = {node: endpoints[node.split('.')[0]] for node in plan.nodes}
    roles = []
    for role_class, name in ((entry_class, 'entry'), (worker_class, 'worker')):
        from omni_flow.control_flow.sdk.role_transport import _NativeMetaAdapter, _AllocationInfoAdapter
        transport = ZmqTransport(Server(network, endpoints[name].port), local_endpoint=endpoints[name],
            codec=native().TransportWireCodec(adapters=(_NativeMetaAdapter(), _AllocationInfoAdapter())),
            route_cache=CanonicalRouteCache(Resolver(routes), DirectInstaller()))
        transport.register_routes()
        role = role_class(name, '', _test_mode=True, _compiled_plans={'g': plan}, transport=transport,
            memory_manager=memory if name == 'worker' else (entry_memory or NullMemoryManager()),
            config={'max_running_requests': 2})
        role.session_request_count_limit = 2 if name == 'worker' else -1
        role._install_process_dispatcher()
        role._install_inbound_materialization_handler()
        role.start()
        roles.append(role)
    return roles

async def wait_until(predicate):
    async def waiting():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(waiting(), 3)
'''


@pytest.mark.parametrize('fail_first_mm_release', (False, True))
def test_remote_idle_capacity_supports_finite_sessions_and_same_context_data_reentry(fail_first_mm_release):
    run_python(BLOCK_OLD + BOOT + CAPACITY_WIRE_BOOT
               + f'\nfail_first_mm_release={fail_first_mm_release!r}\n' + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, tensor_values
import torch
async def main(memory, entry_memory):
    resume, second_emitted = asyncio.Event(), asyncio.Event()
    stream_request = RequestKey('stream', 'same-context')
    releases, business, holders = [], [], []
    stream_identities = []
    class Entry(RoleImpl):
        async def produce(self, meta, inputs):
            if meta.request_key == stream_request:
                yield {'value': 0}
                await resume.wait()
                second_emitted.set()
                yield {'value': 1}
            else:
                yield {'value': inputs['request']}
    class Worker(RoleImpl):
        fail_next = fail_first_mm_release
        async def _perform_request_resource_release(self, request):
            releases.append(request)
            if request == stream_request and self.fail_next:
                self.fail_next = False
                raise ValueError('physical idle MM failure')
            await super()._perform_request_resource_release(request)
        async def constant(self, meta, inputs):
            assert self.request_limiter.contains(meta.request_key)
            assert self.running_limiter.contains(meta.request_key)
            value = (await tensor_values(memory, inputs['value']))[0]
            tensor=await memory.create_output_async('owned',meta.request_key.gc_id,(1,),torch.int64,'cpu',session_id=meta.request_key.session_id)
            tensor.fill_(value); del tensor
            business.append((meta.request_key, value))
            if meta.request_key == stream_request:
                stream_identities.append(self._engines['g'].context_for_request(meta.request_key)._native.identity)
            return {'answer': value * 2}
    entry, worker = capacity_roles(Entry, Worker, memory, entry_memory)
    stream_results = None
    try:
        stream = await entry.start_graph_call('run', stream_request.session_id, {'request': -1},
            gc_id=stream_request.gc_id, cancel_pre_call=False)
        stream_results = stream.__aiter__()
        first = await anext(stream_results)
        assert first.success and set(first.wait_outputs_or) == {'answer'}, first.to_dict()
        assert await tensor_values(entry_memory, first.wait_outputs_or['answer']) == [0]
        engine = worker._engines['g']
        context = engine.context_for_request(stream_request)
        assert context is not None and context.remote
        identity = context._native.identity
        await wait_until(lambda: releases.count(stream_request) == 1)
        if fail_first_mm_release:
            try:
                await context._wait_for_idle_release()
            except RuntimeError as error:
                assert 'physical idle MM failure' in str(error)
            else:
                raise AssertionError('failed MM release was reported as idle completion')
            assert worker.request_limiter.active_session_count == worker.running_limiter.active_request_count == 1
            assert releases.count(stream_request) == 1
            assert (await memory.request_async('health'))['tmp_used_bytes'] >= 8
            await context._maybe_release_idle_resources()
            assert releases.count(stream_request) == 2
        else:
            await context._wait_for_idle_release()
        assert worker.request_limiter.active_session_count == worker.running_limiter.active_request_count == 0
        assert (await memory.request_async('health'))['tmp_used_bytes'] == 0

        async def one_request(index):
            request = RequestKey('finite-' + str(index), 'run')
            handle = await entry.start_graph_call('run', request.session_id, {'request': index + 10},
                gc_id=request.gc_id, cancel_pre_call=False)
            frames = await handle.drain()
            assert await tensor_values(entry_memory, frames[0].wait_outputs_or['answer']) == [(index + 10) * 2]
            assert frames[-1].is_system_finish and frames[-1].success
            # Terminal ACK now joins remote physical retirement. Only the
            # still-streaming request may retain its context between activations.
            assert engine.context_for_request(request) is None
            assert request in releases
        # Finite requests must retire without the configured 600s recovery TTL;
        # the live stream still releases capacity and retains its own context.
        for index in range(0, 16, 2):
            await asyncio.gather(one_request(index), one_request(index + 1))
            assert worker.request_limiter.active_session_count == worker.running_limiter.active_request_count == 0
        assert engine.context_count == worker._admission.retained_count == 1
        assert engine.context_for_request(stream_request)._native.identity == identity

        # Reenter the retained request through a new real DATA envelope. The
        # sender must wait for running capacity, then reacquire a session lease.
        holders.extend(worker.running_limiter.try_acquire(RequestKey('foreign', str(index)))
                       for index in range(2))
        assert all(holders)
        releases_before_reentry = releases.count(stream_request)
        resume.set()
        await second_emitted.wait()
        await wait_until(lambda: entry.transport._native.capacity_waiter_count() > 0)
        assert [value for request, value in business if request == stream_request] == [0]
        assert worker.request_limiter.active_session_count == 0
        for holder in holders:
            holder.release()
        frames = [first] + [frame async for frame in stream_results]
        await stream.drain()
        assert [await tensor_values(entry_memory, frame.wait_outputs_or['answer']) for frame in frames if frame.wait_outputs_or] == [[0], [2]]
        assert frames[-1].success
        assert stream_identities == [identity, identity]
        assert engine.context_for_request(stream_request) is None
        assert engine.context_count == worker._admission.retained_count == 0
        await wait_until(lambda: releases.count(stream_request) > releases_before_reentry)
        await context._wait_for_idle_release()
        assert [value for request, value in business if request == stream_request] == [0, 1]
        assert worker.request_limiter.active_session_count == worker.running_limiter.active_request_count == 0
        assert all(holder._released for holder in holders)
    finally:
        resume.set()
        for holder in holders:
            if holder is not None:
                holder.release()
        if stream_results is not None:
            await stream_results.aclose()
        await asyncio.gather(entry.stop_async(), worker.stop_async())
    assert worker._admission.retained_count == worker._resources.generation_count == 0
with tensor_memory() as memory, tensor_memory() as entry_memory:
    asyncio.run(asyncio.wait_for(main(memory, entry_memory), 15))
''')


def test_injected_native_engine_keeps_business_registration_and_role_resource_ownership():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    entered,release=asyncio.Event(),asyncio.Event()
    cleaned=[];calls=[]
    class Role(RoleImpl):
        async def _perform_request_resource_release(self,request):
            await super()._perform_request_resource_release(request)
            cleaned.append((request.session_id,request.gc_id))
    async def business(inputs):
        calls.append(inputs['request']);entered.set();await release.wait()
        return {'value':inputs['request']}
    plan=GraphParser(path).compile()
    engine=ControlFlowEngine(plan,{'worker.interface.constant':business},graph_id='g')
    transport=engine.transport
    role=Role('entry','unused',engine=engine,_test_mode=True,
                  _compiled_plans={'g':plan},memory_manager=memory)
    role.start()
    handle=await role.start_graph_call('run','injected',{'request':41},gc_id='kept',cancel_pre_call=False)
    await entered.wait()
    assert role.running_limiter.active_request_count==1
    assert role._resources.generation_count==1
    assert engine.transport is transport
    assert engine.forwards.forward('worker.interface.constant') is business
    release.set();frames=await handle.drain()
    assert frames[0].wait_outputs_or=={'value':41} and calls==[41]
    assert cleaned and all(item==('injected','kept') for item in cleaned)
    assert role._admission.retained_count==role._resources.generation_count==0
    assert role.running_limiter.active_request_count==role.request_limiter.active_request_count==0
    assert role._active_cancel_interfaces.control_count == 0
    await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')


@pytest.mark.parametrize('scope_kind', ('groups', 'session'))
def test_named_resource_python_scope_is_rejected_before_business(scope_kind):
    run_python(BLOCK_OLD + BOOT + f'\nscope_kind={scope_kind!r}\n' + '''
import contextlib,tempfile
from pathlib import Path
async def main():
    calls=[]
    @contextlib.asynccontextmanager
    async def scope(self, **kwargs):
        calls.append('scope'); yield
    class Role(RoleImpl): pass
    attribute = '_global_param_groups_lifecycle' if scope_kind == 'groups' else '_session_global_params_lifecycle'
    setattr(Role, attribute, scope)
    role=Role('entry','unused',_test_mode=True)
    with tempfile.TemporaryDirectory() as directory:
        graph=Path(directory)/'graph.py'
        graph.write_text(chr(10).join([
            'from omni_flow.control_flow.sdk.graph import Placeholder, Role, GlobalParameters',
            'cache=GlobalParameters()', 'entry=Role()', 'worker=Role()',
            'request=Placeholder()', 'value=worker.constant(inputs=[request],global_parameters=[cache])',
            'entry._graph_call(name="run",inputs=[request],wait_outputs=[value])', '']))
        parser=GraphParser(graph); role.plans={'g':parser.compile()};role.graph_parsers={'g':parser}
        try: role._ensure_engine('g')
        except TypeError as error:
            assert attribute in str(error) and 'native request-scoped' in str(error)
        else: raise AssertionError('legacy named scope was accepted at startup')
    assert not calls
    role._resources.close()
asyncio.run(main())
''')


@pytest.mark.parametrize('request_object', (False,True))
def test_role_profiler_handler_reads_actual_request_json(request_object):
    run_python(BLOCK_OLD + BOOT + f'\nrequest_object={request_object!r}\n' + '''
async def main():
    role=RoleImpl('review','unused',_test_mode=True)
    body={'action':'status'};reads=[]
    async def json_body(): reads.append(True);return body
    response=await role._handle_profiler_control(SimpleNamespace(json=json_body) if request_object else body)
    assert response.get('success'),response
    assert reads==([True] if request_object else [])
    role._resources.close()
asyncio.run(main())
''')


def test_role_session_budget_updates_the_admission_limiter_without_discarding_existing_leases():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    role=RoleImpl('worker','unused',_test_mode=True)
    role.session_request_count_limit=1
    first=await asyncio.wrap_future(role._admission.admit(RequestKey('s','one'),'g'))
    same=await asyncio.wrap_future(role._admission.admit(RequestKey('s','two'),'g'))
    assert role.request_limiter.active_session_count==1 and role.running_limiter.active_request_count==2
    try: await asyncio.wrap_future(role._admission.admit(RequestKey('other','blocked'),'g'))
    except RuntimeError: pass
    else: raise AssertionError('changed session budget was ignored')
    role.session_request_count_limit=2
    added=await asyncio.wrap_future(role._admission.admit(RequestKey('other','three'),'g'))
    assert role.request_limiter.active_session_count==2
    for grant in [first,same,added]: role._admission.release(RequestKey(**grant['request']),grant['generation'])
    assert role.running_limiter.active_request_count==0 and role.request_limiter.active_session_count==0
    role._resources.close()
asyncio.run(main())
''')


def test_role_media_scope_requires_explicit_native_service_not_python_store():
    run_python(BLOCK_OLD + BOOT + """
calls=[]
class Store:
    def new_scope_id(self,*args): calls.append('create')
    def stage_tree(self,*args): calls.append('stage')
    def release_scope(self,*args): calls.append('release')
try: native().RoleMediaScopes(Store())
except TypeError as error: assert 'native_scope_service' in str(error),error
else: raise AssertionError('Python store reached native Role media staging')
assert not calls
""")


def test_injected_native_plans_create_real_role_engine_and_share_native_session_budget():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    observed=[]
    class Role(RoleImpl):
        def constant(self,meta,inputs):
            observed.append((threading.get_ident(),meta.request_key,inputs))
            return {'value':1}
    role=Role('worker','unused',_test_mode=True,_compiled_plans={'g':GraphParser(path).compile()})
    role.session_request_count_limit=1
    owner=role.request_limiter.try_acquire(RequestKey('held-session','held-call'))
    assert owner is not None and role.request_limiter.active_session_count==1
    try: await role.start_graph_call('run','new',{'request':0},cancel_pre_call=False)
    except RuntimeError as error: assert 'limit' in str(error)
    else: raise AssertionError('native session lease bypassed admission')
    owner.release()
    handle=await role.start_graph_call('run','new',{'request':0},cancel_pre_call=False,gc_id='actual')
    frames=await asyncio.wait_for(handle.drain(),2)
    assert frames[0].wait_outputs_or=={'value':1} and frames[-1].is_system_finish
    assert observed[0][0]!=threading.get_ident() and observed[0][1]==RequestKey('new','actual')
    assert role.request_limiter.active_request_count==role._shutdown.admissions==0
    await role._engines['g'].close();role._resources.close()
asyncio.run(main())
''')


def test_native_role_fence_wakes_mm_waiter_before_joining_physical_forward():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    entered, released = threading.Event(), threading.Event()
    cancelled, cleaned = [], []
    class Role(RoleImpl):
        async def _cancel_resource_waiters(self, request):
            await super()._cancel_resource_waiters(request)
            cancelled.append((request.gc_id,request.session_id)); released.set()
        async def _perform_request_resource_release(self, request):
            await super()._perform_request_resource_release(request)
            cleaned.append((request.gc_id,request.session_id))
        def constant(self, meta, inputs):
            entered.set()
            assert released.wait(2), 'native fence did not cancel the actual MM waiter'
            return {'value': inputs['request']}
    role = Role('worker', 'unused', _test_mode=True,
                _compiled_plans={'g': GraphParser(path).compile()}, memory_manager=memory)
    handle = await role.start_graph_call('run', 'physical', {'request': 7}, gc_id='mm-wait',
                                         cancel_pre_call=False)
    assert await asyncio.to_thread(entered.wait, 1)
    # Cancel the engine itself, as a remote Work fence does. No Role cancel
    # coordinator runs first to wake the SDK resource waiter on its behalf.
    await handle._handle.request_cancel('native remote fence')
    frames = await asyncio.wait_for(handle.drain(), 2)
    assert not frames[-1].success and frames[-1].error == 'native remote fence', (frames, cancelled, cleaned)
    assert cancelled == [('mm-wait', 'physical')], (cancelled, cleaned)
    assert cleaned and all(item == ('mm-wait', 'physical') for item in cleaned)
    assert role._admission.retained_count == role._resources.generation_count == 0
    await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')


@pytest.mark.parametrize('hook_failure', [False, True])
def test_actual_role_cancel_endpoint_calls_hook_before_forward_cancel_and_drains_after_ack(hook_failure):
    run_python(BLOCK_OLD + BOOT + f'\nhook_failure={hook_failure!r}\n' + '''
async def main():
    entered=asyncio.Event(); closing=asyncio.Event(); physical=asyncio.Event(); calls=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs):
            try:
                entered.set(); await asyncio.Event().wait()
            finally:
                calls.append('finally'); closing.set(); await physical.wait(); calls.append('closed')
        async def cancel_constant(self,context):
            assert not closing.is_set(); assert context.request==RequestKey('s','g')
            assert context.node_keys==('worker.interface.constant',) and len(context.activation_ids)==1
            calls.append('hook')
            if hook_failure:
                raise RuntimeError('business cancel failed')
    plan=GraphParser(path).compile(); role=Role('worker','unused',_test_mode=True,_compiled_plans={'g':plan})
    role.http_server=SimpleNamespace(worker_loop=asyncio.get_running_loop())
    engine=ControlFlowEngine(plan); role._engines={'g':engine}
    engine._native.set_role_boundary(role._admission,role._finalize_request_resources,'g',role._resources,
                                    role._before_terminal_resources,role._gp_leases)
    engine.register_forward('worker.interface.constant',role.constant,legacy=True,active_interfaces=role._active_cancel_interfaces,interface='constant',has_cancel=True)
    handle=engine.start_graph_call(RequestKey('s','g'),'run',{'request':0}); await entered.wait()
    body={'session_id':'s','gc_id':'g','interface':'constant','cancel_id':'stop'}
    ack=await asyncio.wait_for(role._handle_cancel_graph_call(body),2)
    if hook_failure:
        assert not ack['success'] and 'business cancel failed' in ack['error'], ack
    else:
        assert ack['success'] and ack['accepted'] and ack['drain_pending']
    await asyncio.wait_for(closing.wait(),2); assert calls==['hook','finally']
    waited = asyncio.create_task(role._handle_cancel_graph_call({**body,'wait_for_drain':True,'drain_ticket':ack['physical_drain']['ticket']}))
    drain=asyncio.create_task(handle.drain())
    await asyncio.sleep(0); assert not drain.done()
    if waited is not None:
        assert not waited.done()
    physical.set()
    if waited is not None:
        result=await asyncio.wait_for(waited,2)
        assert result['success'] is (not hook_failure) and result['drained']
    frames=await asyncio.wait_for(drain,2); assert frames[-1].data['cancelled']
    assert calls==['hook','finally','closed'] and role._active_cancel_interfaces.member_count==0
    assert role._resources.generation_count==0 and role._gp_leases.active_count==0
    role._cancel_coordinator.close(); await engine.close(); role._resources.close()
asyncio.run(main())
''')


def test_actual_role_origin_registers_native_request_before_business_and_retires_before_terminal():
    run_python(BLOCK_OLD + BOOT + '''
import tempfile, socket, subprocess, time, os
import redis
from pathlib import Path
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(registry, memory):
    order=[]
    class Role(RoleImpl):
        async def _before_terminal_resources(self,request,origin):
            assert registry.get_cancel_graph_calls('s','g') == ['g']
            memory.resolve_request(request.gc_id,request.session_id)
            order.append('prepare')
            await super()._before_terminal_resources(request,origin)
        async def _finalize_request_resources(self,request,origin):
            await super()._finalize_request_resources(request,origin)
            order.append('release')
    with tempfile.TemporaryDirectory() as directory:
        graph=Path(directory)/'lease_graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Placeholder, Role, GlobalParameters\\ncache=GlobalParameters(equivalent='kv_cache')\\nentry=Role()\\nworker=Role()\\nrequest=Placeholder()\\nvalue=worker.constant(inputs=[request],global_parameters=[cache])\\nentry._graph_call(name='run',inputs=[request],wait_outputs=[value])\\n")
        parser=GraphParser(graph); plan=parser.compile()
        role=Role('entry','unused',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory,service_registry=registry)
        role.graph_parsers={'g':parser};role._name_to_gid={'run':'g'}
        role.http_server=SimpleNamespace(worker_loop=asyncio.get_running_loop())
        engine=ControlFlowEngine(plan);role._engines={'g':engine}
        engine._native.set_role_boundary(role._admission,role._finalize_request_resources,'g',role._resources,
                                        role._before_terminal_resources,role._gp_leases)
        def business(inputs):
            memory.resolve_request('g','s'); assert registry.get_cancel_graph_calls('s','g') == ['g']; assert 'release' not in order; order.append('forward'); return {'value':1}
        engine.register_forward('worker.interface.constant',business)
        handle=await role.start_graph_call('run','s',{'request':0},gc_id='g',cancel_pre_call=False)
        frames=await asyncio.wait_for(handle.drain(),2)
        assert registry.get_cancel_graph_calls('s','g') == []
        order.append('unregister')
        assert frames[0].wait_outputs_or=={'value':1},[(f.to_dict()) for f in frames]
        assert order.index('forward')<order.index('prepare')<order.index('release')<order.index('unregister'),order
        assert order.count('release')==1,order
        try: memory.resolve_request('g','s')
        except RuntimeError as error: assert 'request' in str(error).lower(), error
        else: raise AssertionError('native MM request survived terminal retirement')

        assert role._gp_leases.active_count==role._gp_leases.physical_count==0,(role._gp_leases.active_count,role._gp_leases.physical_count)
        assert role._admission.retained_count==role._resources.generation_count==0
        await engine.close();role._resources.close()
with socket.socket() as listener:
    listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
with tempfile.TemporaryDirectory(prefix='native-resource-order-') as directory:
    binary=os.environ.get('REDIS_SERVER_BIN','/opt/omni-flow/redis/usr/bin/redis-server')
    if not os.path.isfile(binary): binary='redis-server'
    process=subprocess.Popen([binary,'--bind','127.0.0.1','--port',str(port),
        '--save','','--appendonly','no','--dir',directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    registry=None; worker_registry=None; status_server=None; client=redis.Redis(host='127.0.0.1',port=port)
    try:
        deadline=time.monotonic()+5
        while True:
            try:
                if client.ping(): break
            except redis.ConnectionError:
                if time.monotonic()>deadline: raise
                time.sleep(.01)
        probes=[]
        def status(path, request):
            assert path == '/_role_status_'
            probes.append(path)
            return {'capabilities':[native().PROTOCOL_VERSION]}
        status_server=native().NativeRpcServer(['tcp://127.0.0.1:*'],2,16,status)
        rpc_port=int(status_server.endpoints[0].rsplit(':',1)[1])
        registry=native().NativeServiceRegistry.connect('entry','127.0.0.1',rpc_port,0,redis_port=port)
        worker_registry=native().NativeServiceRegistry.connect('worker','127.0.0.1',rpc_port,0,redis_port=port)
        registry.heartbeat();worker_registry.heartbeat()
        with tensor_memory() as memory:
            asyncio.run(main(registry, memory))
        assert len(probes)==2,probes
    finally:
        if registry is not None: registry.stop()
        if worker_registry is not None: worker_registry.stop()
        if status_server is not None: status_server.close()
        client.close(); process.terminate(); process.wait(timeout=5)
''')


@pytest.mark.parametrize('named_resources', (False, True))
@pytest.mark.parametrize('cancel', (False, True))
def test_native_request_resources_own_admission_and_physical_terminal_fence(named_resources, cancel):
    run_python(BLOCK_OLD + BOOT + f'\nnamed_resources={named_resources!r}\ncancel={cancel!r}\n' + '''
import tempfile, torch
from pathlib import Path
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    order=[]; entered=asyncio.Event(); business_exit=asyncio.Event()
    exiting=asyncio.Event(); release_exit=asyncio.Event()
    request=RequestKey('native-scope','actual')
    class Role(RoleImpl):
        async def _finalize_request_resources(self, key, origin):
            assert key == request
            order.append('exit-begin'); exiting.set()
            await release_exit.wait()
            await super()._finalize_request_resources(key,origin)
            order.append('exit-end')
    async def business(inputs):
        memory.resolve_request(request.gc_id,request.session_id)
        assert role.request_limiter.contains(request) and role.running_limiter.contains(request)
        tensor=await memory.create_output_async('owned',request.gc_id,(1,),torch.int64,'cpu',session_id=request.session_id)
        tensor.fill_(9); assert tensor.tolist()==[9]
        del tensor
        assert (await memory.request_async('health'))['tmp_used_bytes'] >= 8
        order.append('business'); entered.set()
        try: await business_exit.wait()
        finally: order.append('business-exit')
        return {'value':9}
    with tempfile.TemporaryDirectory() as directory:
        graph=Path(directory)/'graph.py'
        graph.write_text('from omni_flow.control_flow.sdk.graph import Placeholder, Role, GlobalParameters\\n'
            + 'cache=GlobalParameters(equivalent="kv_cache")\\nentry=Role()\\nworker=Role()\\nrequest=Placeholder()\\n'
            + ('value=worker.constant(inputs=[request],global_parameters=[cache])\\n' if named_resources else 'value=worker.constant(inputs=[request])\\n')
            + 'entry._graph_call(name="run",inputs=[request],wait_outputs=[value])\\n')
        parser=GraphParser(graph);plan=parser.compile()
        engine=ControlFlowEngine(plan,{'worker.interface.constant':business},graph_id='g')
        role=Role('entry','unused',_test_mode=True,_compiled_plans={'g':plan},engine=engine,memory_manager=memory)
        role.graph_parsers={'g':parser};role.start()
        try:
            handle=await role.start_graph_call('run',request.session_id,{'request':0},gc_id=request.gc_id,cancel_pre_call=False)
            await asyncio.wait_for(entered.wait(),3)
            if cancel: await handle._handle.request_cancel('native scope cancellation')
            else: business_exit.set()
            closing=asyncio.create_task(handle.drain())
            await asyncio.wait_for(exiting.wait(),3)
            await asyncio.sleep(.02)
            assert not closing.done() and order==['business','business-exit','exit-begin'],order
            assert role._admission.retained_count==1
            release_exit.set();frames=await asyncio.wait_for(closing,3)
            assert frames[-1].success is (not cancel)
            assert order==['business','business-exit','exit-begin','exit-end']
            assert role._gp_leases.active_count==role._gp_leases.physical_count==0
            assert role._resources.generation_count==role._admission.retained_count==0
            assert (await memory.request_async('health'))['tmp_used_bytes'] == 0
            try: memory.resolve_request(request.gc_id,request.session_id)
            except RuntimeError as error: assert 'request' in str(error).lower(),error
            else: raise AssertionError('native MM request survived physical retirement')
        finally:
            business_exit.set();release_exit.set();await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')


@pytest.mark.parametrize('phase', ['begin_request', 'finish_request'])
@pytest.mark.parametrize('resolver', [False, True])
def test_sync_only_request_mm_hook_is_rejected_at_native_binding(phase, resolver):
    run_python(BLOCK_OLD + BOOT + f'\nphase={phase!r}\nresolver={resolver!r}\n' + '''
async def main():
    calls=[]
    def forbidden(*args,**kwargs):calls.append(phase)
    memory=SimpleNamespace(**{phase:forbidden})
    if resolver:memory.native_async_method=lambda name:None
    try:
        RoleImpl('entry','unused',_test_mode=True,memory_manager=memory)
    except TypeError as error:
        assert 'native' in str(error) and ('service' in str(error) or 'binding' in str(error)), str(error)
    else:raise AssertionError('sync-only MM binding accepted')
    assert calls==[]
asyncio.run(main())
''')


def test_async_release_override_drains_before_reusing_session():
    run_python(BLOCK_OLD + BOOT + CAPACITY_WIRE_BOOT + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, tensor_values
async def main(memory, entry_memory):
    entered, allowed = asyncio.Event(), asyncio.Event()
    releases = []
    class Entry(RoleImpl):
        async def produce(self, meta, inputs):
            return {'value': inputs['request']}
    class Worker(RoleImpl):
        async def constant(self, meta, inputs):
            return {'answer': inputs['value']}
        async def _perform_request_resource_release(self, request):
            entered.set()
            await allowed.wait()
            await super()._perform_request_resource_release(request)
            releases.append(request)
    entry, worker = capacity_roles(Entry, Worker, memory, entry_memory)
    try:
        request = RequestKey('shared-session', 'first')
        first = await entry.start_graph_call('run', request.session_id, {'request': 1},
            gc_id=request.gc_id, cancel_pre_call=False)
        await asyncio.wait_for(entered.wait(), 3)
        context = worker._engines['g'].context_for_request(request)
        physical = asyncio.create_task(context._wait_for_idle_release())
        await asyncio.sleep(0.02)
        assert not physical.done() and not releases
        allowed.set()
        await asyncio.wait_for(physical, 3)
        frames = await asyncio.wait_for(first.drain(), 3)
        assert set(frames[0].wait_outputs_or) == {'answer'}
        assert await tensor_values(entry_memory, frames[0].wait_outputs_or['answer']) == [1]
        assert request in releases
        second = await entry.start_graph_call('run', request.session_id, {'request': 2},
            gc_id='second', cancel_pre_call=False)
        frames = await asyncio.wait_for(second.drain(), 3)
        assert set(frames[0].wait_outputs_or) == {'answer'}
        assert await tensor_values(entry_memory, frames[0].wait_outputs_or['answer']) == [2]
        await wait_until(lambda: RequestKey(request.session_id, 'second') in releases)
    finally:
        allowed.set()
        await entry.stop_async()
        await worker.stop_async()
with tensor_memory() as memory, tensor_memory() as entry_memory:
    asyncio.run(main(memory, entry_memory))
''')


def test_cancel_endpoint_preserves_business_state_between_activations():
    run_python(BLOCK_OLD + BOOT + '''
async def main():
    entered=asyncio.Event(); release=asyncio.Event(); calls=[]
    class Role(RoleImpl):
        async def constant(self,meta,inputs):
            return {'value':1}
        async def cancel_constant(self,context):
            assert context.activation_ids==() and context.node_keys==()
            assert context.request==RequestKey('resident','g')
            calls.append('hook'); entered.set(); await release.wait(); calls.append('cleaned')
        async def _cancel_request_local(self,request,*,cancel_id,reason):
            assert 'cleaned' in calls, 'physical fence preceded business cleanup'
            calls.append('fence')
    role=Role('worker','unused',_test_mode=True,_compiled_plans={'g':GraphParser(path).compile()})
    role.http_server=SimpleNamespace(worker_loop=asyncio.get_running_loop())
    request=RequestKey('resident','g')
    token,cancelled=role._enter_cancel_interface(request,'constant',node_key='worker.interface.constant',activation_id='old')
    assert not cancelled
    role._leave_cancel_interface(request,'constant',token)
    assert role._active_cancel_interfaces.member_count==0
    body={'session_id':'resident','gc_id':'g','interface':'constant','cancel_id':'stop'}
    pending=asyncio.create_task(role._handle_cancel_graph_call(body))
    await asyncio.wait_for(entered.wait(),2)
    assert not pending.done() and calls==['hook']
    release.set(); ack=await asyncio.wait_for(pending,2)
    assert ack['success'] and ack['accepted'] and ack['drain_pending'], ack
    drained=await asyncio.wait_for(role._handle_cancel_graph_call({**body,'wait_for_drain':True,'drain_ticket':ack['physical_drain']['ticket']}),2)
    assert drained['success'] and drained['drained'], drained
    assert calls.count('hook')==calls.count('cleaned')==1 and calls.index('cleaned')<calls.index('fence')
    role._cancel_coordinator.close(); role._resources.close()
asyncio.run(main())
''')


def test_async_graph_finalizer_is_joined_before_terminal_ack():
    run_python(BLOCK_OLD + BOOT + CAPACITY_WIRE_BOOT + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, tensor_values
async def main(memory, entry_memory):
    entered, allowed = asyncio.Event(), asyncio.Event()
    calls = []
    class Entry(RoleImpl):
        async def produce(self, meta, inputs):
            return {'value': inputs['request']}
    class Worker(RoleImpl):
        async def constant(self, meta, inputs):
            return {'answer': inputs['value']}
        async def _finalize_request_resources(self, request, origin):
            calls.append('entered')
            entered.set()
            await allowed.wait()
            await super()._finalize_request_resources(request, origin)
            calls.append('finished')
    entry, worker = capacity_roles(Entry, Worker, memory, entry_memory)
    try:
        handle = await entry.start_graph_call('run', 'terminal', {'request': 1},
            gc_id='first', cancel_pre_call=False)
        drained = asyncio.create_task(handle.drain())
        await asyncio.wait_for(entered.wait(), 3)
        await asyncio.sleep(0.02)
        assert calls == ['entered'] and not drained.done()
        allowed.set()
        frames = await asyncio.wait_for(drained, 3)
        assert calls == ['entered', 'finished']
        assert set(frames[0].wait_outputs_or) == {'answer'}
        assert await tensor_values(entry_memory, frames[0].wait_outputs_or['answer']) == [1]
    finally:
        allowed.set()
        await entry.stop_async()
        await worker.stop_async()
with tensor_memory() as memory, tensor_memory() as entry_memory:
    asyncio.run(main(memory, entry_memory))
''')


def test_media_scope_cannot_infer_native_from_async_method_names():
    run_python(BLOCK_OLD + BOOT + """
class Store:
    async def new_scope_id(self,*args): raise AssertionError('Python create invoked')
    async def stage_tree(self,*args): raise AssertionError('Python stage invoked')
    async def release_scope(self,*args): raise AssertionError('Python release invoked')
try: native().RoleMediaScopes(Store())
except TypeError as error: assert 'native_scope_service' in str(error),error
else: raise AssertionError('async Python store mistaken for native service')
""")


def test_streaming_graph_count_scope_reactivates_under_one_graph_owner():
    run_python(BLOCK_OLD + BOOT + '''
import tempfile
from pathlib import Path
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
async def main():
    with tempfile.TemporaryDirectory() as directory:
        graph_path=Path(directory)/'graph.py'
        graph_path.write_text("""from omni_flow.control_flow.sdk.graph import Role, Placeholder
worker=Role()
entry=Role()
seed=Placeholder()
turn=worker.source(inputs=[seed])
x,n=worker.split(inputs=[turn])
emb=worker.encode(inputs=[x])
answer=worker.merge(inputs_or=[[emb],[n]],activate_by_count={"emb":n},config={"count_scope":"activation"})
entry._graph_call(name="run",inputs=[seed],wait_outputs=[answer])
""")
        engine=ControlFlowEngine(GraphParser(str(graph_path)).compile())
        advance=asyncio.Event()
        async def source(meta,inputs):
            for turn in range(3):
                yield {'turn':turn}
                await advance.wait();advance.clear()
        engine.register_forward('worker.interface.source',source,legacy=True)
        engine.register_forward('worker.interface.split',lambda meta,inputs:{'x':inputs['turn'],'n':1},legacy=True)
        engine.register_forward('worker.interface.encode',lambda meta,inputs:{'emb':inputs['x']},legacy=True)
        engine.register_forward('worker.interface.merge',lambda meta,inputs:{'answer':inputs[0]['emb'][0]},legacy=True)
        handle=engine.start_graph_call(RequestKey('stream','counted'),'run',{'seed':0})
        seen=[]
        async for result in handle:
            if 'answer' in result.data:
                seen.append(result.data['answer']);advance.set()
        assert seen==[0,1,2],seen
        await engine.close()
asyncio.run(asyncio.wait_for(main(),5))
''')


@pytest.mark.parametrize('cancel_during_wait', (False, True))
def test_resource_free_external_wait_preserves_activation_and_joins_mm_fence(cancel_during_wait):
    run_python(BLOCK_OLD + BOOT + CAPACITY_WIRE_BOOT
               + f'\ncancel_during_wait={cancel_during_wait!r}\n' + '''
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, tensor_values
async def main(memory, entry_memory):
    resume, releasing, physical = asyncio.Event(), asyncio.Event(), asyncio.Event()
    continued, exited, enter_wait = asyncio.Event(), asyncio.Event(), asyncio.Event()
    armed = False
    class Entry(RoleImpl):
        async def _perform_request_resource_release(self, request):
            if armed:
                releasing.set()
                await physical.wait()
            await super()._perform_request_resource_release(request)
        async def produce(self, meta, params):
            try:
                yield {'value': 1}
                await enter_wait.wait()
                async with self.temporary_resource_idle():
                    await resume.wait()
                continued.set()
                yield {'value': 2}
            finally:
                exited.set()
    class Worker(RoleImpl):
        async def constant(self, meta, params):
            return {'answer': params['value']}
    entry, worker = capacity_roles(Entry, Worker, memory, entry_memory)
    request = RequestKey('external-wait', 'held')
    first_received = asyncio.Event()
    outputs = []
    async def on_result(result):
        if result.wait_outputs_or:
            outputs.append({'answer': await tensor_values(entry_memory,result.wait_outputs_or['answer'])})
            first_received.set()
        result.release()
    task = asyncio.create_task(entry.graph_call_with_cancel(
        'run', request.session_id, {'request': 1}, on_result,
        gc_id=request.gc_id, cancel_pre_call=False))
    try:
        await asyncio.wait_for(first_received.wait(), 3)
        assert outputs == [{'answer': [1]}]
        armed = True
        enter_wait.set()
        await asyncio.wait_for(releasing.wait(), 3)
        context = entry._engines['g'].context_for_request(request)
        state = context._snapshot()
        assert state['activity']['activation'] >= 1
        assert len(state['resource_free_waits']) == 1 and state['idle_releasing']
        assert not state['finished'] and not exited.is_set()
        if cancel_during_wait:
            pending = asyncio.create_task(entry.cancel_graph_call(
                request.session_id, request.gc_id, reason='disconnect', wait=True))
        else:
            resume.set()
            pending = task
        await asyncio.sleep(.05)
        assert not pending.done() and not continued.is_set()
        physical.set()
        await asyncio.wait_for(pending, 3)
        if not cancel_during_wait:
            assert continued.is_set() and outputs == [{'answer': [1]}, {'answer': [2]}]
        await asyncio.wait_for(exited.wait(), 3)
        assert not context._snapshot()['resource_free_waits']
    finally:
        physical.set(); resume.set(); enter_wait.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(entry.stop_async(), worker.stop_async())
with tensor_memory() as memory, tensor_memory() as entry_memory:
    asyncio.run(main(memory, entry_memory))
''')


@pytest.mark.parametrize('attribute', ('_global_param_groups_lifecycle', '_session_global_params_lifecycle', '_lease_factory'))
@pytest.mark.parametrize('binding_kind', ('inherited', 'instance'))
def test_empty_resource_python_scope_or_factory_is_rejected_at_startup(attribute, binding_kind):
    run_python(BLOCK_OLD + BOOT + f'\nattribute={attribute!r}\nbinding_kind={binding_kind!r}\n' + '''
import types
async def main():
    calls=[]
    def legacy(self,*args,**kwargs): calls.append('legacy')
    class Parent(RoleImpl): pass
    if binding_kind=='inherited': setattr(Parent, attribute, legacy)
    class Role(Parent):
        def __init__(self,*args,**kwargs):
            if binding_kind=='instance': setattr(self,attribute,types.MethodType(legacy,self))
            super().__init__(*args,**kwargs)
    plan=GraphParser(path).compile()
    role=Role('entry','unused',_test_mode=True,_compiled_plans={'g':plan})
    try: role._ensure_engine('g')
    except TypeError as error:
        assert attribute in str(error) and 'native request-scoped' in str(error)
    else: raise AssertionError('legacy empty scope was accepted at startup')
    assert not calls
    role._resources.close()
asyncio.run(main())
''')
