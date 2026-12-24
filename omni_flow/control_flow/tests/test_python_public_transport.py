"""Existing public transport assertions against the native SDK entry points."""
import os
import subprocess
import sys

import pytest
from test_python_roles import BLOCK_OLD, ROOT, run_python


BOOT = '''
from pathlib import Path
source=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_zmq.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(source)
exec(compile(source,'test_transport_zmq.py','exec'),globals())
'''


def test_result_owner_preserves_python_numeric_endpoint_identity():
    # The public SDK invokes the production native network owner table.  No
    # socket or callback is needed to exercise this request identity invariant.
    source = '''
from dataclasses import replace
from omni_flow.control_flow.sdk.protocol import RequestKey, ProtocolInvariantError
from omni_flow.control_flow.sdk.protocol import ResultKind, make_result
from omni_flow.control_flow.sdk.transport import TransportWireCodec
from omni_flow.control_flow.sdk.transport import Endpoint, MessageFamily
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport

local = Endpoint('entry', 'instance', 'boot', ip='127.0.0.1', port=8123, dp_idx=0)
transport = ZmqTransport(object(), local_endpoint=local, route_cache=None)
codec = TransportWireCodec()
for field in ('dp_idx', 'port'):
    for index, equivalents in enumerate(((0, 0.0, -0.0, False), (1, 1.0, True))):
        request = RequestKey('numeric-owner', f'{field}-equal-{index}')
        original = replace(local, **{field: equivalents[0]})
        for value in equivalents:
            owner = replace(local, **{field: value})
            assert owner == original and hash(owner) == hash(original)
            transport.bind_result_owner(request, owner)
            event = make_result(request=request, sequence=0, kind=ResultKind.WAIT, data={})
            wire = codec.encode(event, family=MessageFamily.RESULT, graph_id='graph',
                target_node='__result_owner__', sender_boot_id='boot',
                target_boot_id='boot', origin=owner)
            assert type(wire['origin'][field]) is type(value)
            decoded = codec.decode(wire, local_boot_id='boot')
            assert type(getattr(decoded.origin, field)) is type(value)
            assert decoded.origin == owner

    for index, (first, changed) in enumerate(((0, 1), (2**53 + 1, float(2**53 + 1)))):
        request = RequestKey('numeric-owner', f'{field}-different-{index}')
        original = replace(local, **{field: first})
        different = replace(local, **{field: changed})
        assert original != different
        transport.bind_result_owner(request, original)
        try:
            transport.bind_result_owner(request, different)
        except ProtocolInvariantError as error:
            assert str(error) == 'request result_owner changed'
        else:
            raise AssertionError(f'{field}: distinct numeric owners were accepted')
        # A rejected change must retain the established owner, including its
        # exact large integer, and accept that same owner on a later binding.
        assert transport._origins[request] == original
        transport.bind_result_owner(request, original)
'''
    run_python(BLOCK_OLD + source)


def test_handler_view_rollback_checks_real_generation_and_retirement_lease():
    run_python(BLOCK_OLD + BOOT + '''
async def scenario():
    transport, _, _, _ = local_zmq_transport()
    request=RequestKey('rollback','same-key')
    generation=transport.bind_graph(request,'graph')
    first=transport.begin_retiring(request)
    second=transport.begin_retiring(request)
    assert not transport.handlers.rollback_request_registration(request,'graph',generation,first)
    assert transport.handlers.graph_id(request)=='graph'
    transport.cancel_retiring(request,first)
    assert transport.handlers.rollback_request_registration(request,'graph',generation,second)
    assert transport.handlers.graph_id(request) is None
    current=transport.bind_graph(request,'graph')
    transport.register_handlers(request,'B',HandlerSet(on_data=lambda event: None))
    assert current != generation
    assert not transport.handlers.rollback_request_registration(request,'graph',generation,second)
    assert transport.handlers.graph_id(request)=='graph'
    assert transport.handlers.has_handler(request,'B')
    await transport.cleanup_request(request)
asyncio.run(scenario())
''')


def test_closed_callback_loop_closes_unsubmitted_coroutine():
    run_python(BLOCK_OLD + '''
import asyncio, contextvars, inspect, warnings
from omni_flow.control_flow.sdk.transport_zmq import _schedule
loop=asyncio.new_event_loop();loop.close()
started=[]
async def invoke():
    started.append(True)
coroutine=invoke()
with warnings.catch_warnings(record=True) as observed:
    warnings.simplefilter('always')
    try:
        _schedule(coroutine,(loop,contextvars.copy_context(),loop.time))
    except RuntimeError as error:
        assert 'closed' in str(error)
    else:
        raise AssertionError('closed callback loop accepted submission')
    assert inspect.getcoroutinestate(coroutine)==inspect.CORO_CLOSED
    del coroutine
assert started==[] and observed==[]
''')


def test_native_zmq_delivery_accepts_a_large_finite_timeout():
    run_python(BLOCK_OLD + BOOT + '''
async def scenario():
    transport, _, endpoint, _ = local_zmq_transport()
    transport.delivery_timeout = 1e300
    event = data()
    observed = []
    transport.bind_graph(event.request, 'large-finite-timeout')
    transport.register_handlers(event.request, 'B', HandlerSet(on_data=observed.append))
    await asyncio.wait_for(transport.send_data(event, endpoint=endpoint,
        graph_id='large-finite-timeout'), 3)
    assert observed == [event]
    await transport.flush(event.request)
    assert transport.inflight_count(event.request) == 0
    assert transport.handlers._delivery_flights == {}
    await transport.cleanup_request(event.request)
asyncio.run(scenario())
''')


@pytest.mark.parametrize('bootstrap_fails', [False, True])
def test_sdk_admission_transfers_native_lease_and_rolls_back_failed_bootstrap(bootstrap_fails):
    run_python(BLOCK_OLD + BOOT + f'\nbootstrap_fails = {bootstrap_fails!r}\n' + '''
import json
from omni_flow.control_flow import native

async def scenario():
    transport, _, endpoint, _ = local_zmq_transport()
    event = data()
    request = event.request
    admission = native().RoleAdmission(1, 1, True)
    running = admission.running_limiter
    tickets = []
    generations = []
    observed = []
    async def admit(key, node, graph):
        lease = running.try_acquire(key)
        assert lease is not None
        ticket = admission.begin_inbound_with_lease(key, graph, lease)
        tickets.append(ticket)
        generations.append(ticket.grant()['generation'])
        return ticket
    async def bootstrap(key, node, graph, origin):
        assert admission.active_request_count == admission.active_session_count == 1
        if bootstrap_fails:
            raise RuntimeError('typed-ticket-bootstrap-failed')
        transport.register_handlers(key, node, HandlerSet(on_data=observed.append))
    transport.handlers.admit_data = admit
    transport.set_bootstrap(bootstrap)
    transport.bind_graph(request, 'typed-admission')
    if bootstrap_fails:
        try:
            await transport.send_data(event, endpoint=endpoint, graph_id='typed-admission')
        except Exception as error:
            assert 'typed-ticket-bootstrap-failed' in str(error), error
        else:
            raise AssertionError('failed bootstrap accepted DATA')
        assert observed == []
        assert admission.active_request_count == admission.active_session_count == 0
        assert admission.retained_count == 0
        assert not running.contains(request)
    else:
        await transport.send_data(event, endpoint=endpoint, graph_id='typed-admission')
        assert observed == [event]
        assert admission.context_committed(request)
        assert admission.active_request_count == admission.active_session_count == 1
        assert admission.retained_count == 1
        assert admission.release(request, generations[0])
        assert admission.active_request_count == admission.active_session_count == 0
        assert admission.retained_count == 0
    await transport.flush(request)
    assert transport.inflight_count(request) == 0
    assert transport.handlers._delivery_flights == {}

asyncio.run(scenario())
''')


def test_sdk_admission_keeps_legacy_ignored_opaque_return_value():
    run_python(BLOCK_OLD + BOOT + '''
async def scenario():
    transport, _, endpoint, _ = local_zmq_transport()
    event = data()
    observed = []
    async def admit(request, node, graph):
        return object()
    transport.handlers.admit_data = admit
    transport.bind_graph(event.request, 'opaque-admission')
    transport.register_handlers(event.request, 'B', HandlerSet(on_data=observed.append))
    await transport.send_data(event, endpoint=endpoint, graph_id='opaque-admission')
    assert observed == [event]
    await transport.flush(event.request)
    assert transport.inflight_count(event.request) == 0
asyncio.run(scenario())
''')


def test_memory_override_cancellation_joins_physical_finally_before_terminal():
    run_python(BLOCK_OLD + '''
from pathlib import Path
source = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_execution_engine.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(source)
source = source.replace('from omni_flow.control_flow import ', 'from omni_flow.control_flow import ')
exec(compile(source, 'original_engine_fixture.py', 'exec'), globals())

async def scenario():
    entered, closing, release, closed = (asyncio.Event() for _ in range(4))
    released = []
    class GateResult(InMemoryTransport):
        async def send_result(self, event, **kwargs):
            if event.kind is ResultKind.WAIT:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closing.set()
                    await release.wait()
                    closed.set()
            return await super().send_result(event, **kwargs)
    left = iface('a_wait_result', [dep(ROOT, 'request', 'request')])
    right = iface('z_wait_failure', [dep(ROOT, 'request', 'request')])
    plan = make_plan(left, right, waits=([dep(n('a_wait_result'), 'answer', 'answer')],))
    async def fail(_):
        await entered.wait()
        raise RuntimeError('physical-wait-sibling')
    engine = ControlFlowEngine(plan, {
        n('a_wait_result'): lambda _: {'answer': 1}, n('z_wait_failure'): fail,
    }, transport=GateResult())
    handle = await engine.start_graph_call(RequestKey('memory', 'physical-cancel'), ROOT,
        {'request': 1}, idle_resource_releaser=lambda: released.append(True))
    observation = asyncio.create_task(handle.wait())
    try:
        await asyncio.wait_for(closing.wait(), 2)
        await asyncio.sleep(0)
        assert not observation.done()
        assert not closed.is_set()
        assert released == []
        assert handle._context._snapshot()['pending_activations'] > 0
    finally:
        release.set()
    results = await asyncio.wait_for(observation, 2)
    await asyncio.wait_for(handle.drain(), 2)
    assert closed.is_set()
    assert released == [True]
    assert [event.kind for event in results] == [ResultKind.ERROR]
    assert results[0].error == 'RuntimeError: physical-wait-sibling'
    assert handle._context._snapshot()['pending_activations'] == 0
    await engine.close()

asyncio.run(scenario())
''')


def test_capacity_waits_are_concurrent_and_cancel_releases_native_waiter():
    run_python(BLOCK_OLD + BOOT + '''
async def scenario():
    transport, _, _, _ = local_zmq_transport()
    waiters = [transport._native.wait_capacity(10.0) for _ in range(64)]
    try:
        assert transport._native.capacity_waiter_count() == 64
        assert waiters[0].cancel()
        assert transport._native.capacity_waiter_count() == 63
        transport._native.wake()
        results = await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(waiter) for waiter in waiters[1:])), 2)
        assert results == [None] * 63
        assert transport._native.capacity_waiter_count() == 0
    finally:
        for waiter in waiters: waiter.cancel()
        transport._native.wake()
asyncio.run(scenario())
''')


@pytest.mark.parametrize('name', [
    'test_zmq_bootstrap_timeout_inherits_send_timeout_by_default',
    'test_delivery_policy_selects_target_and_retries_only_connection_errors',
    'test_delivery_defaults_to_no_retry',
])
def test_original_public_transport_assertions(name):
    run_python(BLOCK_OLD + BOOT + f'\nglobals()[{name!r}]()\n')


@pytest.mark.parametrize('name', [
    'test_endpoint_cached_address_preserves_wire_identity',
    'test_transport_codec_roundtrip_uses_explicit_payload_adapter',
    'test_transport_codec_never_guesses_business_types_and_fails_unknown_values',
    'test_transport_codec_fail_fast_on_version_capability_boot_and_wrong_route',
    'test_canonical_route_snapshot_is_single_flight_and_broadcast_ordinal_isolated',
])
def test_original_codec_and_route_assertions(name):
    run_python(BLOCK_OLD + f'''
from pathlib import Path
source=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_codec_routing.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(source)
exec(compile(source,'test_transport_codec_routing.py','exec'),globals())
globals()[{name!r}]()
''')


@pytest.mark.parametrize("concurrency", [16, 512])
def test_saturated_native_memory_handlers_can_await_nested_deliveries_without_new_workers(concurrency):
    scenario_source = '''
import asyncio
from pathlib import Path
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport; from omni_flow.control_flow.sdk.transport import HandlerSet
source = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_in_memory.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(source)
exec(compile(source, 'original_test_transport_in_memory.py', 'exec'), globals())

async def scenario():
    transport = InMemoryTransport()
    entered = []
    children = []
    all_entered = asyncio.Event()
    async def receive(event):
        ordinal = event.path[-1].yield_ordinal
        if ordinal >= 100:
            children.append(ordinal)
            return
        entered.append(ordinal)
        if len(entered) == 16:
            all_entered.set()
        await all_entered.wait()
        await transport.send_data(data(ordinal + 100))
    request = data().request
    transport.register_handlers(request, 'B', HandlerSet(on_data=receive))
    await asyncio.wait_for(asyncio.gather(*(transport.send_data(data(index)) for index in range(16))), 3)
    assert sorted(entered) == list(range(16))
    assert sorted(children) == list(range(100, 116))
    assert transport.inflight_count(request) == 0
    await transport.flush(request)
    transport.handlers.cleanup_request(request)
    assert transport.handlers._delivery_flights == {}

asyncio.run(scenario())
'''
    scenario_source = scenario_source.replace('range(16)', f'range({concurrency})').replace('== 16', f'== {concurrency}').replace('ordinal >= 100', 'ordinal >= 10000').replace('ordinal + 100', 'ordinal + 10000').replace('range(100, 116)', f'range(10000, {10000 + concurrency})').replace('))), 3)', '))), 15)')
    run_python(BLOCK_OLD + scenario_source)


def test_native_memory_nested_delivery_rejects_concurrent_duplicate_owners():
    run_python(BLOCK_OLD + '''
import asyncio
from pathlib import Path
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport; from omni_flow.control_flow.sdk.transport import HandlerSet
source = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_in_memory.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(source)
exec(compile(source, 'original_test_transport_in_memory.py', 'exec'), globals())

async def scenario():
    transport = InMemoryTransport()
    calls = []
    async def receive(event):
        ordinal = event.path[-1].yield_ordinal
        calls.append(ordinal)
        if ordinal == 0:
            await transport.send_data(data(1))
    request = data().request
    transport.register_handlers(request, 'B', HandlerSet(on_data=receive))
    results = await asyncio.wait_for(asyncio.gather(*(transport.send_data(data()) for _ in range(32)), return_exceptions=True), 3)
    assert any(isinstance(result, Exception) for result in results)
    assert calls == [0, 1]
    assert transport.inflight_count(request) == 0
    assert transport.handlers._delivery_flights == {}

asyncio.run(scenario())
''')


@pytest.mark.parametrize('remote,concurrency', [(False,16),(True,16),(False,512),(True,512)])
def test_saturated_public_transport_handlers_can_await_nested_deliveries(remote, concurrency):
    run_python(BLOCK_OLD + BOOT + f'''
from pathlib import Path
memory_source = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_in_memory.py').read_text()
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
memory_source = rewrite_imports(memory_source)
exec(compile(memory_source, 'original_memory_helpers.py', 'exec'), globals())

async def scenario():
    network = Network()
    local = Endpoint('entry', 'entry', 'entry-boot', ip='127.0.0.1', port=19001)
    target = Endpoint('worker', 'worker', 'worker-boot', ip='127.0.0.1', port=19002) if {remote!r} else local
    sender = ZmqTransport(Server(network, local.port), local_endpoint=local, delivery_timeout={30.0 if concurrency == 512 else 3.0},
        route_cache=CanonicalRouteCache(Resolver({{}}), DirectInstaller()))
    receiver = ZmqTransport(Server(network, target.port), local_endpoint=target, delivery_timeout={30.0 if concurrency == 512 else 3.0},
        route_cache=CanonicalRouteCache(Resolver({{}}), DirectInstaller())) if {remote!r} else sender
    sender.register_routes()
    if receiver is not sender: receiver.register_routes()
    request = data().request
    sender.bind_graph(request, 'graph')
    sender.bind_result_owner(request, local)
    receiver.bind_graph(request, 'graph')
    entered = []
    children = []
    all_entered = asyncio.Event()
    async def consume(event):
        ordinal = event.path[-1].yield_ordinal
        if ordinal >= 10000:
            children.append(ordinal)
            return
        entered.append(ordinal)
        if len(entered) == {concurrency}: all_entered.set()
        await all_entered.wait()
        await sender.send_data(data(ordinal + 10000), endpoint=target, graph_id='graph')
    receiver.register_handlers(request, 'B', HandlerSet(on_data=consume))
    await asyncio.wait_for(asyncio.gather(*(sender.send_data(data(index), endpoint=target, graph_id='graph') for index in range({concurrency}))), 15)
    assert sorted(entered) == list(range({concurrency}))
    assert sorted(children) == list(range(10000, {10000+concurrency}))
    await sender.flush(request)
    assert sender.inflight_count(request) == 0
    assert receiver.handlers._delivery_flights == {{}}

asyncio.run(scenario())
''')


def test_engine_sources_and_yields_release_workers_while_data_admission_waits():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine

async def scenario():
    count = 16
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    root = next(iter(plan.graph_call_nodes))
    node = 'worker.interface.constant'
    network = Network()
    entry = Endpoint('entry', 'entry', 'entry-boot', ip='127.0.0.1', port=19101)
    worker = Endpoint('worker', 'worker', 'worker-boot', ip='127.0.0.1', port=19102)
    endpoints = {root: entry, node: worker}
    transports = [ZmqTransport(Server(network, endpoint.port), local_endpoint=endpoint,
        delivery_timeout=10, route_cache=CanonicalRouteCache(Resolver(endpoints), DirectInstaller()))
        for endpoint in (entry, worker)]
    for transport in transports:
        transport.register_routes()
    remote = ControlFlowEngine(plan, {node: lambda value: {'value': value['request']}},
        transport=transports[1], graph_id='async-admission', local_role='worker', worker_count=4)
    origin = ControlFlowEngine(plan, {}, transport=transports[0],
        graph_id='async-admission', local_role='entry', worker_count=4)
    arrivals = {root: set(), node: set()}
    gates = {root: asyncio.Event(), node: asyncio.Event()}
    async def admit(request, target, graph):
        arrivals[target].add(request)
        if len(arrivals[target]) == count:
            gates[target].set()
        await gates[target].wait()
    for transport in transports:
        transport.handlers.admit_data = admit
    transports[1].handlers.set_bootstrap(remote.bootstrap_remote_handler)
    handles = await asyncio.gather(*(origin.start_graph_call(
        RequestKey(f'admission-{index}', 'run'), 'run', {'request': index})
        for index in range(count)))
    results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 8)
    assert {target: len(requests) for target, requests in arrivals.items()} == {root: count, node: count}
    for index, frames in enumerate(results):
        assert frames[0].data == {'value': index}
        assert all(frame.error is None for frame in frames)
    await origin.close()
    await remote.close()
asyncio.run(scenario())
''')


def test_public_engine_c32_route_waits_do_not_occupy_callback_workers():
    run_python(BLOCK_OLD + BOOT + '''
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine

async def scenario():
    count = 32
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    root = next(iter(plan.graph_call_nodes))
    node = 'worker.interface.constant'
    network = Network()
    entry = Endpoint('entry', 'entry', 'entry-boot', ip='127.0.0.1', port=19101)
    worker = Endpoint('worker', 'worker', 'worker-boot', ip='127.0.0.1', port=19102)
    endpoints = {root: entry, node: worker}
    route_arrivals = {}
    route_gates = {}
    class GatedResolver(Resolver):
        async def resolve_candidate(self, request, node_key, ordinal):
            arrivals = route_arrivals.setdefault(node_key, set())
            gate = route_gates.setdefault(node_key, asyncio.Event())
            arrivals.add(request)
            if len(arrivals) == count:
                gate.set()
            await gate.wait()
            return await super().resolve_candidate(request, node_key, ordinal)
    resolver = GatedResolver(endpoints)
    transports = [ZmqTransport(Server(network, endpoint.port), local_endpoint=endpoint,
        delivery_timeout=10, route_cache=CanonicalRouteCache(resolver, DirectInstaller()))
        for endpoint in (entry, worker)]
    for transport in transports:
        transport.register_routes()
    remote = ControlFlowEngine(plan, {node: lambda value: {'value': value['request']}},
        transport=transports[1], graph_id='async-admission', local_role='worker', worker_count=4)
    origin = ControlFlowEngine(plan, {}, transport=transports[0],
        graph_id='async-admission', local_role='entry', worker_count=4)
    arrivals = {root: set(), node: set()}
    gates = {root: asyncio.Event(), node: asyncio.Event()}
    async def admit(request, target, graph):
        arrivals[target].add(request)
        if len(arrivals[target]) == count:
            gates[target].set()
        await gates[target].wait()
    for transport in transports:
        transport.handlers.admit_data = admit
    transports[1].handlers.set_bootstrap(remote.bootstrap_remote_handler)
    handles = await asyncio.gather(*(origin.start_graph_call(
        RequestKey(f'admission-{index}', 'run'), 'run', {'request': index})
        for index in range(count)))
    results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 8)
    assert {target: len(requests) for target, requests in arrivals.items()} == {root: count, node: count}
    assert route_arrivals and all(len(requests) == count for requests in route_arrivals.values())
    for index, frames in enumerate(results):
        assert frames[0].data == {'value': index}
        assert all(frame.error is None for frame in frames)
    await origin.close()
    await remote.close()
asyncio.run(scenario())
''')


@pytest.mark.parametrize('gate_results', [False, True])
def test_memory_engine_async_sdk_overrides_and_data_admission_release_workers(gate_results):
    run_python(BLOCK_OLD + f'\ngate_results = {gate_results!r}\n' + '''
import asyncio
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind
from omni_flow.control_flow.sdk.transport_memory import InMemoryTransport

class SharedTransport(InMemoryTransport):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.result_requests = set()
        self.result_gate = asyncio.Event()
    async def send_data(self, event, **kwargs):
        self.calls.append(event.delivery_id)
        await asyncio.sleep(0)
        return await super().send_data(event, **kwargs)
    async def send_result(self, event, **kwargs):
        if gate_results and event.kind is ResultKind.WAIT:
            self.result_requests.add(event.request)
            if len(self.result_requests) == 16:
                self.result_gate.set()
            await self.result_gate.wait()
        return await super().send_result(event, **kwargs)

async def scenario():
    count = 16
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    root = next(iter(plan.graph_call_nodes))
    node = 'worker.interface.constant'
    transport = SharedTransport()
    remote = ControlFlowEngine(plan, {node: lambda value: {'value': value['request']}},
        transport=transport, graph_id='async-memory', local_role='worker', worker_count=4)
    origin = ControlFlowEngine(plan, {}, transport=transport,
        graph_id='async-memory', local_role='entry', worker_count=4)
    arrivals = {root: set(), node: set()}
    gates = {root: asyncio.Event(), node: asyncio.Event()}
    async def admit(request, target, graph):
        arrivals[target].add(request)
        if len(arrivals[target]) == count:
            gates[target].set()
        await gates[target].wait()
    transport.handlers.admit_data = admit
    handles = await asyncio.gather(*(origin.start_graph_call(
        RequestKey(f'memory-admission-{index}', 'run'), 'run', {'request': index})
        for index in range(count)))
    results = await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 8)
    assert {target: len(requests) for target, requests in arrivals.items()} == {root: count, node: count}
    assert len(transport.calls) == 2 * count and len(set(transport.calls)) == 2 * count
    if gate_results:
        assert len(transport.result_requests) == count
    for index, frames in enumerate(results):
        assert frames[0].data == {'value': index}
        assert all(frame.error is None for frame in frames)
    await origin.close()
    await remote.close()
asyncio.run(scenario())
''')


def test_remote_allocation_projection_uses_native_graph_metadata():
    # Replace the historical converter-hook test with the unified SDK contract.
    # Keep the real remote transport, scalar normalization and immutable event.
    run_python(BLOCK_OLD + BOOT + """
async def native_projection():
    network = Network()
    endpoint_a = Endpoint('entry','a','boot-a',ip='127.0.0.1',port=7001)
    endpoint_b = Endpoint('worker','b','boot-b',ip='127.0.0.1',port=7002)
    original = allocation()
    sender = ZmqTransport(Server(network, endpoint_a.port), local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
        codec=memory_codec(), memory_manager=object())
    receiver = ZmqTransport(Server(network, endpoint_b.port), local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()), codec=memory_codec())
    event = replace(data(), payload={'alloc':original, 'plain':'unchanged'})
    received = []
    receiver.register_routes()
    receiver.bind_graph(event.request,'graph')
    receiver.register_handlers(event.request,event.target_node,HandlerSet(on_data=received.append))
    await sender.send_data(event,endpoint=endpoint_b,graph_id='graph')
    assert received[0].payload['alloc']==[original]
    assert isinstance(received[0].payload['alloc'][0],AllocationInfo)
    assert received[0].payload['plain']=='unchanged'
    wire = network.wires[0]['body']['payload']['alloc'][0]
    # This injected Python codec serializes the public AllocationInfo view.
    # Default native transport uses the internal tensor-meta graph envelope.
    assert wire['__omni_transport_adapter_v1__']=='omni.allocation-info/v1'
    assert wire['value']['source']==original.source
    assert wire['value']['shape']==original.shape
    assert event.payload['alloc'] is original
asyncio.run(native_projection())
""")


@pytest.mark.parametrize("mode", ["advance", "duplicate", "cancel", "cancel_duplicate", "close", "error", "observer_cancel", "observer_timeout"])
def test_remote_result_ack_retains_original_producer_until_consumer_exit(mode):
    # Keep a real remote activation alive while its WAIT traverses the native
    # Result handler. The consumer gate represents an unfinished tensor read;
    # cancellation intent and duplicate ingress cannot replace its completion.
    source = r'''
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
root = Path.cwd()
async def scenario(mode):
    plan=GraphParser(str(root/'benchmark/control_flow/graph.py')).compile()
    graphroot=next(iter(plan.graph_call_nodes)); node='worker.interface.constant'
    class ObservedNetwork(Network):
        def __init__(self):
            super().__init__(); self.entered=asyncio.Event();self.replied=asyncio.Event();self.first=None
        async def send(self,host,port,path,json_data,ipc_path):
            is_wait=path==ROUTE_GRAPH_CALL_CALLBACK and str(json_data.get('body',{}).get('kind')).lower()=='wait'

            if is_wait and self.first is None:
                self.first=(host,port,path,json_data,ipc_path);self.entered.set()
                response=await super().send(host,port,path,json_data,ipc_path)
                self.replied.set();return response
            return await super().send(host,port,path,json_data,ipc_path)
    network=ObservedNetwork()
    entry=Endpoint('entry','entry','entry-boot',ip='127.0.0.1',port=19101)
    worker=Endpoint('worker','worker','worker-boot',ip='127.0.0.1',port=19102)
    endpoints={graphroot:entry,node:worker}
    transports=[ZmqTransport(Server(network,e.port),local_endpoint=e,delivery_timeout=10,
        route_cache=CanonicalRouteCache(Resolver(endpoints),DirectInstaller())) for e in (entry,worker)]
    for t in transports:t.register_routes()
    remote_started=asyncio.Event();remote_gate=asyncio.Event()
    async def forward(value):
        remote_started.set();await remote_gate.wait();return {'value':value['request']}
    remote=ControlFlowEngine(plan,{node:forward},transport=transports[1],graph_id='result-ack',local_role='worker')
    origin=ControlFlowEngine(plan,{},transport=transports[0],graph_id='result-ack',local_role='entry')
    handle=await origin.start_graph_call(RequestKey('ack',mode),'run',{'request':3},retain_results=True)
    await asyncio.wait_for(remote_started.wait(),5)
    result=make_result(request=RequestKey('ack',mode),sequence=0,kind=ResultKind.WAIT,data={'value':3})
    sending=asyncio.create_task(transports[1].send_result(result,target_node='__result_owner__',endpoint=entry,graph_id='result-ack'))
    entered=asyncio.Event();gate=asyncio.Event();failed=False;duplicate=None;duplicate_accepted=False
    async def consume():
        iterator=handle.__aiter__()
        try:
            async for row in iterator:
                if row.kind==ResultKind.WAIT:
                    assert row.data=={'value':3};entered.set();await gate.wait()
                    if mode=='error':raise ValueError('consumer failed after physical read')
                    if mode!='advance':break
        finally:await iterator.aclose()
    consumer=asyncio.create_task(consume())
    try:
        await asyncio.wait_for(entered.wait(),5)
        await asyncio.wait_for(network.entered.wait(),2)
        if mode in ('cancel','cancel_duplicate'):await handle.request_cancel('cancel while physical consumer active')
        if mode in ('duplicate','cancel_duplicate'):
            duplicate=asyncio.create_task(network.send(*network.first))
            try:
                await asyncio.wait_for(duplicate,2)
                duplicate_accepted=True
            except ProtocolInvariantError as exc:
                assert 'physical delivery already active' in str(exc)
        if mode=='observer_cancel':
            sending.cancel()
            try:await sending
            except asyncio.CancelledError:pass
            else:raise AssertionError('cancelled sender observer unexpectedly completed successfully')
        if mode=='observer_timeout':
            try:await asyncio.wait_for(sending,.02)
            except TimeoutError:pass
            else:raise AssertionError('timed out sender observer unexpectedly completed successfully')
        if mode.startswith('observer_'):
            try:await network.send(*network.first)
            except ProtocolInvariantError as exc:
                assert 'physical delivery already active' in str(exc)
            else:raise AssertionError('observer loss retired original physical result handler')
        await asyncio.sleep(.05)
        failed=network.replied.is_set() or duplicate_accepted
    finally:
        gate.set()
        if mode.startswith('observer_'):
            # The disconnected RPC has no successful reply. Rejoin the same
            # registry receipt; it remains active until the callback exits.
            async def rejoin():
                while True:
                    try:return await network.send(*network.first)
                    except ProtocolInvariantError as exc:
                        assert 'physical delivery already active' in str(exc)
                        await asyncio.sleep(.001)
            await asyncio.wait_for(rejoin(),5)
        else:await asyncio.wait_for(network.replied.wait(),5)
        if not sending.cancelled():await asyncio.wait_for(sending,5)
        await handle.request_cancel('consumer closed')
        remote_gate.set()
        try:await asyncio.wait_for(consumer,5)
        except ValueError as exc:
            assert mode=='error'
        await asyncio.wait_for(handle.drain(),5)
        await origin.close();await remote.close()
    assert not failed, 'remote WAIT ACK completed while original consumer still held its physical borrow'
asyncio.run(scenario(MODE))
'''
    run_python(BLOCK_OLD + BOOT + source.replace("MODE", repr(mode)))
