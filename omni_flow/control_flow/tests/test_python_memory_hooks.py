"""Memory engine hooks preserve real SDK dispatch and native physical owners."""
import pytest

from test_python_roles import BLOCK_OLD, run_python


BOOT = '''
import abc, asyncio, inspect, threading, types, weakref
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport

NAMES = ('send_data', 'send_settlement', 'send_lease', 'send_result',
         'send_work', 'begin_closing', 'mark_terminal', 'flush', 'bind_graph')
PLAN = GraphParser('benchmark/control_flow/graph.py').compile()
NODE = 'worker.interface.constant'

def pair(transport):
    async def business(inputs):
        value = inputs['request']
        return None if value is None else {'value': value}
    remote = ControlFlowEngine(PLAN, {NODE: business}, transport=transport,
        graph_id='memory-hooks', local_role='worker')
    origin = ControlFlowEngine(PLAN, {}, transport=transport,
        graph_id='memory-hooks', local_role='entry')
    return origin, remote

async def call(origin, transport, label, value):
    request = RequestKey('memory-hooks', label)
    handle = await origin.start_graph_call(request, 'run', {'request': value})
    frames = await asyncio.wait_for(handle.drain(), 5)
    if value is None:
        assert [frame.kind for frame in frames] == [ResultKind.SYSTEM_FINISH], frames
    else:
        assert frames[0].kind is ResultKind.WAIT and frames[0].data['value'] is value
    assert frames[-1].success and all(frame.error is None for frame in frames)
    assert origin.context_count == 0
    assert transport.inflight_count(request) == 0
    assert transport.handlers.is_terminal(request)
    return request

async def close(origin, remote, transport):
    await origin.close()
    await remote.close()
    assert origin.context_count == remote.context_count == 0
    assert transport.inflight_count() == 0

async def call_with_native_leases(transport, label, unexpected=None):
    # The linear minimal graph has no business lease scope. A real diamond
    # makes the compiler build a prefix join and the engine publish its seals.
    from omni_flow.control_flow.sdk.graph import compile_graph, GroupKind
    from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, GraphCallNode, InterfaceNode, Dependency
    root = 'entry.graph_call.run'
    left = 'worker.interface.left'
    right = 'worker.interface.right'
    joined = 'worker.interface.join'
    marker = 'Placeholder(name="request")'
    start = GraphCallNode(role='entry', call_name='run',
        inputs_or=[[Dependency(source=marker, local_name=marker)]],
        wait_outputs_or=[[Dependency(source=joined, source_output='value', local_name='value')]])
    left_node = InterfaceNode(role='worker', interface_name='left',
        inputs_or=[[Dependency(source=root, source_output='request', local_name='request')]])
    right_node = InterfaceNode(role='worker', interface_name='right',
        inputs_or=[[Dependency(source=root, source_output='request', local_name='request')]])
    join_node = InterfaceNode(role='worker', interface_name='join', inputs_or=[[
        Dependency(source=left, source_output='left', local_name='left'),
        Dependency(source=right, source_output='right', local_name='right'),
    ]])
    plan = compile_graph(Graph(roles=['entry', 'worker'],
        interface_nodes={left: left_node, right: right_node, joined: join_node},
        graph_call_nodes={root: start}, all_nodes=[start, left_node, right_node, join_node]))
    assert plan.group_kind(joined, 'input_0') is GroupKind.PREFIX_JOIN
    value = object()
    def merge(inputs):
        assert inputs['left'] is value and inputs['right'] is value
        return {'value': value}
    remote = ControlFlowEngine(plan, {
        left: lambda inputs: {'left': inputs['request']},
        right: lambda inputs: {'right': inputs['request']},
        joined: merge,
    }, transport=transport, graph_id='memory-hook-leases', local_role='worker')
    origin = ControlFlowEngine(plan, {}, transport=transport,
        graph_id='memory-hook-leases', local_role='entry')
    if unexpected is not None:
        for engine in (origin, remote):
            engine._native.set_memory_hooks(NAMES, unexpected, weakref.ref(transport), InMemoryTransport)
    request = RequestKey('memory-hooks', label)
    handle = await origin.start_graph_call(request, 'run', {'request': value})
    frames = await asyncio.wait_for(handle.drain(), 5)
    assert [frame.kind for frame in frames] == [ResultKind.WAIT, ResultKind.SYSTEM_FINISH], frames
    assert frames[0].data['value'] is value and frames[-1].success
    assert all(frame.error is None for frame in frames)
    assert handle._context._open_leases == {}
    assert origin.context_count == 0 and transport.inflight_count(request) == 0
    assert transport.handlers.is_terminal(request)
    await close(origin, remote, transport)
    return request, joined
'''


@pytest.mark.parametrize('inherited', [False, True])
def test_real_default_memory_methods_skip_sdk_materialization_and_tasks(inherited):
    run_python(BLOCK_OLD + BOOT + f'\ninherited = {inherited!r}\n' + '''
async def scenario():
    class DefaultInherited(InMemoryTransport):
        pass
    transport = DefaultInherited() if inherited else InMemoryTransport()
    assert type(type(transport)) is abc.ABCMeta
    origin, remote = pair(transport)
    def unexpected(name, payload, physical=None):
        raise AssertionError('default memory method reached SDK materialization: ' + name)
    # Replace the actual bridge callback, retaining the real default transport
    # and native engine. Reaching either the sync callback or an async Task
    # setup is an error, rather than a mock false-returning implementation.
    for engine in (origin, remote):
        engine._native.set_memory_hooks(NAMES, unexpected, weakref.ref(transport), InMemoryTransport)
    await call(origin, transport, 'default-value', object())
    await call(origin, transport, 'default-empty', None)
    await close(origin, remote, transport)
    await call_with_native_leases(transport, 'default-leases', unexpected)
asyncio.run(scenario())
''')


def test_all_nine_inherited_memory_overrides_execute_and_delegate():
    run_python(BLOCK_OLD + BOOT + '''
class Overrides(InMemoryTransport):
    pass
def wrap(name):
    original = getattr(InMemoryTransport, name)
    if inspect.iscoroutinefunction(original):
        async def invoke(self, *args, **kwargs):
            self.calls.append((name, threading.get_ident()))
            if name == 'send_lease':
                self.leases.append((args[0], kwargs['target_node']))
            return await original(self, *args, **kwargs)
    else:
        def invoke(self, *args, **kwargs):
            self.calls.append((name, threading.get_ident()))
            return original(self, *args, **kwargs)
    return invoke
for name in NAMES:
    setattr(Overrides, name, wrap(name))
class InheritedOverrides(Overrides):
    pass
async def scenario():
    owner = threading.get_ident()
    transport = InheritedOverrides()
    transport.calls = []
    transport.leases = []
    origin, remote = pair(transport)
    await call(origin, transport, 'overrides-value', object())
    await call(origin, transport, 'overrides-empty', None)
    await close(origin, remote, transport)
    request, sink = await call_with_native_leases(transport, 'overrides-leases')
    from omni_flow.control_flow.sdk.protocol import LeaseSeal, LeaseSealBatch
    assert transport.leases
    assert all(isinstance(event, (LeaseSeal, LeaseSealBatch))
               and event.request == request and target == sink
               for event, target in transport.leases), transport.leases
    assert {name for name, _ in transport.calls} == set(NAMES), transport.calls
    assert all((thread == owner) == inspect.iscoroutinefunction(getattr(InMemoryTransport, name))
               for name, thread in transport.calls)
asyncio.run(scenario())
''')


@pytest.mark.parametrize('placement', ['instance', 'class'])
def test_memory_method_override_installed_and_removed_after_engine_creation(placement):
    run_python(BLOCK_OLD + BOOT + f'\nplacement = {placement!r}\n' + '''
class Dynamic(InMemoryTransport):
    pass
async def scenario():
    transport = Dynamic()
    origin, remote = pair(transport)
    calls = []
    async def custom(self, event, **kwargs):
        calls.append((event.request, threading.get_ident()))
        return await InMemoryTransport.send_data(self, event, **kwargs)
    target = transport if placement == 'instance' else Dynamic
    value = types.MethodType(custom, transport) if placement == 'instance' else custom
    setattr(target, 'send_data', value)
    request = await call(origin, transport, 'installed-' + placement, object())
    assert len(calls) == 2 and {key for key, _ in calls} == {request}
    assert all(thread == threading.get_ident() for _, thread in calls)
    delattr(target, 'send_data')
    def unexpected(name, payload, physical=None):
        raise AssertionError('removed hook was retained: ' + name)
    for engine in (origin, remote):
        engine._native.set_memory_hooks(NAMES, unexpected, weakref.ref(transport), InMemoryTransport)
    await call(origin, transport, 'removed-' + placement, object())
    assert len(calls) == 2
    await close(origin, remote, transport)
asyncio.run(scenario())
''')


@pytest.mark.parametrize('attribute_kind', ['descriptor', 'metaclass', 'getattribute', 'dictionary'])
def test_custom_memory_attribute_lookup_stays_on_original_sdk_thread(attribute_kind):
    run_python(BLOCK_OLD + BOOT + f'\nattribute_kind = {attribute_kind!r}\n' + '''
import sys
lookups = []
class DefaultDescriptor:
    def __get__(self, instance, owner):
        lookups.append(('descriptor', threading.get_ident()))
        return InMemoryTransport.send_data
class DescriptorTransport(InMemoryTransport):
    send_data = DefaultDescriptor()
class Meta(abc.ABCMeta):
    def __getattribute__(cls, name):
        if name == 'send_data':
            lookups.append(('metaclass', threading.get_ident()))
        return super().__getattribute__(name)
class MetaTransport(InMemoryTransport, metaclass=Meta):
    pass
class AttributeTransport(InMemoryTransport):
    def __getattribute__(self, name):
        if name == '__dict__':
            caller = sys._getframe(1).f_code.co_name
            lookups.append((caller, threading.get_ident()))
        return super().__getattribute__(name)
class AttributeDictionary(dict):
    def __contains__(self, name):
        lookups.append((sys._getframe(1).f_code.co_name, threading.get_ident()))
        return super().__contains__(name)
async def scenario():
    owner = threading.get_ident()
    cls = {'descriptor': DescriptorTransport, 'metaclass': MetaTransport,
           'getattribute': AttributeTransport, 'dictionary': InMemoryTransport}[attribute_kind]
    transport = cls()
    origin, remote = pair(transport)
    if attribute_kind == 'dictionary':
        transport.__dict__ = AttributeDictionary(transport.__dict__)
    lookups.clear()
    await call(origin, transport, 'attributes-' + attribute_kind, object())
    await close(origin, remote, transport)
    assert lookups
    if attribute_kind in ('getattribute', 'dictionary'):
        # The preexisting synchronous bridge checks on its native worker;
        # async checks run inside execute_hook on the owner loop. The new
        # selection must neither execute user getattribute earlier nor move it.
        assert {caller for caller, _ in lookups} <= {'memory_hook', 'execute_hook'}
        asynchronous = [thread for caller, thread in lookups if caller == 'execute_hook']
        assert asynchronous and all(thread == owner for thread in asynchronous)
    else:
        assert all(thread == owner for _, thread in lookups), lookups
asyncio.run(scenario())
''')


def test_memory_handler_registration_override_keeps_actual_native_dispatch():
    run_python(BLOCK_OLD + BOOT + '''
from dataclasses import replace
class DecoratedRegistration(InMemoryTransport):
    def __init__(self):
        super().__init__()
        self.registered = []
        self.delivered = []
    def register_handlers(self, request, node, handlers, *, loop=None):
        self.registered.append((request, node))
        original = handlers.on_data
        if original is not None:
            async def decorated(event):
                self.delivered.append((event.request, node))
                result = original(event)
                return await result if inspect.isawaitable(result) else result
            handlers = replace(handlers, on_data=decorated)
        return super().register_handlers(request, node, handlers, loop=loop)
async def scenario():
    transport = DecoratedRegistration()
    origin, remote = pair(transport)
    request = await call(origin, transport, 'registered-handlers', object())
    assert NODE in {node for key, node in transport.registered if key == request}
    assert transport.delivered == [(request, NODE), (request, next(iter(PLAN.graph_call_nodes)))]
    await close(origin, remote, transport)
asyncio.run(scenario())
''')


def test_default_memory_comparison_tracks_current_base_method():
    run_python(BLOCK_OLD + BOOT + '''
async def scenario():
    transport = InMemoryTransport()
    origin, remote = pair(transport)
    original = InMemoryTransport.send_data
    async def replaced_default(self, event, **kwargs):
        raise AssertionError('base replacement became a new explicit override')
    InMemoryTransport.send_data = replaced_default
    try:
        # Existing execute_hook compares the current base method, not a cached
        # definition anchor. Preserve that same identity rule under mutation.
        await call(origin, transport, 'base-replacement', object())
        await close(origin, remote, transport)
    finally:
        InMemoryTransport.send_data = original
asyncio.run(scenario())
''')


def test_sdk_cancelled_start_joins_initialization_and_original_cleanup():
    run_python(BLOCK_OLD + BOOT + r'''
async def scenario():
    entered, release = asyncio.Event(), asyncio.Event()
    finalizing, cleaned = asyncio.Event(), asyncio.Event()
    class Transport(InMemoryTransport):
        async def bind_graph(self, *args, **kwargs):
            entered.set()
            await release.wait()
            return super().bind_graph(*args, **kwargs)
    transport = Transport()
    origin, remote = pair(transport)
    async def cleanup():
        finalizing.set()
        await cleaned.wait()
    pending = asyncio.create_task(origin.start_graph_call(
        RequestKey('sdk-native-start', 'cancel'), 'run', {'request': object()},
        pre_finish_finalizers=(cleanup,)))
    try:
        await entered.wait()
        pending.cancel('first')
        await asyncio.sleep(0)
        pending.cancel('second')
        await asyncio.sleep(.01)
        assert not pending.done()
        release.set()
        await finalizing.wait()
        assert not pending.done(), 'startup observer escaped its original cleanup'
        cleaned.set()
        try:
            await pending
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError('startup cancellation was discarded')
        assert origin.context_count == 0
    finally:
        release.set(); cleaned.set()
        await asyncio.gather(pending, return_exceptions=True)
        await close(origin, remote, transport)
asyncio.run(asyncio.wait_for(scenario(), 8))
''')


def test_sdk_start_cancelled_before_first_step_does_not_start_or_retain_payload():
    run_python(BLOCK_OLD + BOOT + r'''
async def scenario():
    calls = []
    class Transport(InMemoryTransport):
        def bind_graph(self, *args, **kwargs):
            calls.append('bind')
            return super().bind_graph(*args, **kwargs)
    transport = Transport()
    origin, remote = pair(transport)
    pending = asyncio.create_task(origin.start_graph_call(
        RequestKey('sdk-native-start', 'unaccepted'), 'run', {'request': object()}))
    pending.cancel()
    try:
        await pending
    except asyncio.CancelledError:
        pass
    assert calls == [] and origin.context_count == 0
    assert origin.boundary._arena.retained_request_count == 0
    await close(origin, remote, transport)
asyncio.run(asyncio.wait_for(scenario(), 5))
''')
