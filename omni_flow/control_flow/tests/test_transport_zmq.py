from __future__ import annotations

import asyncio
import functools
from dataclasses import dataclass, replace

import pytest
import torch

from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

from omni_flow.control_flow.protocol.events import (
    DataEvent,
    DeliveryOutcome,
    DeliverySettlement,
    LeaseOutcome,
    ProtocolInvariantError,
    ResultKind,
    TerminalStatus,
    make_lease_seal,
    make_result,
    make_system_finish,
)
from omni_flow.control_flow.protocol.ids import (
    PathToken,
    RequestKey,
    delivery_id,
    event_id,
)
from omni_flow.control_flow.roles.role import (
    _AllocationInfoAdapter,
    _TensorMetaAdapter,
)
from omni_flow.control_flow.transport import (
    BootIdMismatch,
    CanonicalRouteCache,
    DeliveryFailed,
    Endpoint,
    HandlerSet,
    LateBusinessMessage,
    MessageFamily,
    ROUTE_CONTROL_FLOW_LEASE,
    ROUTE_CONTROL_FLOW_SETTLEMENT,
    ROUTE_GRAPH_CALL_CALLBACK,
    ROUTE_OMNI_FLOW,
    TransportWireCodec,
    ZmqTransport,
)


def async_test(function):
    @functools.wraps(function)
    def run(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return run


def data():
    request = RequestKey("session", "gc")
    activation = "activation"
    eid = event_id(activation, "A", 0)
    did = delivery_id(eid, "route", "B", "group", "slot", 0)
    return DataEvent(
        request=request,
        event_id=eid,
        delivery_id=did,
        activation_id=activation,
        source_node="A",
        target_node="B",
        route_id="route",
        group_id="group",
        slot_id="slot",
        path=(PathToken("A", activation, 0, eid),),
        payload={"value": 1},
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id="order",
    )


class Request:
    def __init__(self, value):
        self.value = value

    async def json(self):
        return self.value


class Network:
    def __init__(self):
        self.servers = {}
        self.calls = []
        self.wires = []
        self.mutate_ack = None

    async def send(self, host, port, path, json_data, ipc_path):
        self.calls.append((host, port, path, ipc_path))
        self.wires.append(json_data)
        response = await self.servers[port].routes[path](Request(json_data))
        return self.mutate_ack(response) if self.mutate_ack else response


class Server:
    def __init__(self, network, port):
        self.network = network
        self.port = port
        self.routes = {}
        network.servers[port] = self

    def register_route(self, path, handler, run_in_worker=False):
        self.routes[path] = handler

    async def send_request(
        self, *, host, port, path, json_data, ipc_path=None, **kwargs
    ):
        return await self.network.send(host, port, path, json_data, ipc_path)


class Resolver:
    def __init__(self, endpoints):
        self.endpoints = endpoints
        self.calls = []

    async def resolve_candidate(self, request, node_key, ordinal):
        self.calls.append((request, node_key, ordinal))
        return self.endpoints[node_key]


@dataclass(frozen=True)
class RouteInstall:
    endpoint: Endpoint
    cancelled: bool = False


class DirectInstaller:
    async def install_route(self, request, route, candidate):
        return RouteInstall(candidate)


class AckServer:
    def __init__(self):
        self.wires = []

    async def send_request(self, *, json_data, **kwargs):
        self.wires.append(json_data)
        body = json_data["body"]
        return {
            "ack_type": "delivery",
            "request": body["request"],
            "message_id": body["delivery_id"],
            "receiver_boot_id": json_data["target_boot_id"],
            "status": "delivered",
            "detail": "",
        }


def local_zmq_transport():
    endpoint = Endpoint(
        "worker", "local", "boot-local", ip="127.0.0.1", port=7003
    )
    target = Endpoint(
        "worker", "target", "boot-target", ip="127.0.0.1", port=7004
    )
    cache = CanonicalRouteCache(Resolver({"B": target}), DirectInstaller())
    transport = ZmqTransport(
        AckServer(), local_endpoint=endpoint, route_cache=cache
    )
    return transport, cache, endpoint, target


def test_zmq_bootstrap_timeout_inherits_send_timeout_by_default():
    transport, cache, endpoint, _target = local_zmq_transport()
    inherited = ZmqTransport(
        AckServer(),
        local_endpoint=endpoint,
        route_cache=cache,
        send_timeout=321.0,
    )
    overridden = ZmqTransport(
        AckServer(),
        local_endpoint=endpoint,
        route_cache=cache,
        send_timeout=321.0,
        bootstrap_timeout=17.0,
    )

    assert inherited.handlers._bootstrap_timeout_s == 321.0
    assert overridden.handlers._bootstrap_timeout_s == 17.0


@async_test
async def test_cancelled_zmq_send_releases_request_inflight():
    transport, _cache, _origin, target = local_zmq_transport()
    event = data()
    started = asyncio.Event()
    blocked = asyncio.Event()

    async def send(*args, **kwargs):
        started.set()
        await blocked.wait()

    transport._send = send
    sender = asyncio.create_task(
        transport.send_data(event, endpoint=target, graph_id="graph")
    )
    await started.wait()

    sender.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender

    assert transport.inflight_count(event.request) == 0
    await asyncio.wait_for(transport.flush(event.request), timeout=0.1)


@async_test
async def test_stale_retirement_lease_cannot_clear_new_generation_zmq_maps():
    transport, cache, origin, target = local_zmq_transport()
    request = RequestKey("session", "generation-cas")
    first_generation = transport.bind_graph(request, "graph")
    transport.bind_result_owner(request, origin)
    assert await cache.resolve(request, "B") == target
    stale = transport.begin_retiring(request)
    await transport.cleanup_remote_request(request, stale)

    # A fresh lazy bootstrap owns the next generation. Replaying the old
    # cleanup must not remove its process maps or canonical route.
    second_generation = transport.bind_graph(request, "graph")
    assert second_generation != first_generation
    transport.bind_result_owner(request, origin)
    assert await cache.resolve(request, "B") == target

    await transport.cleanup_remote_request(request, stale)

    assert transport._request_graphs[request] == "graph"
    assert transport._request_graph_generations[request] == second_generation
    assert transport._origins[request] == origin
    assert cache.peek(request, "B") == target


@async_test
async def test_remote_zmq_cleanup_drops_owner_maps_if_route_cleanup_fails():
    transport, cache, origin, _target = local_zmq_transport()
    request = RequestKey("session", "remote-cleanup-failure")
    transport.bind_graph(request, "graph")
    transport.bind_result_owner(request, origin)
    lease = transport.begin_retiring(request)

    def fail_cleanup(_request):
        raise RuntimeError("route cache unavailable")

    cache.cleanup_request = fail_cleanup
    with pytest.raises(RuntimeError, match="route cache unavailable"):
        await transport.cleanup_remote_request(request, lease)

    assert request not in transport._request_graphs
    assert request not in transport._request_graph_generations
    assert request not in transport._origins


def allocation(name="alloc"):
    return AllocationInfo(name, 4, 8, torch.float16, (2,))


def memory_codec():
    return TransportWireCodec(adapters=(
        _TensorMetaAdapter(), _AllocationInfoAdapter(),
    ))


def settlement(event):
    return DeliverySettlement(
        request=event.request,
        event_id=event.event_id,
        delivery_id=event.delivery_id,
        activation_id=event.activation_id,
        source_node=event.source_node,
        target_node=event.target_node,
        route_id=event.route_id,
        group_id=event.group_id,
        slot_id=event.slot_id,
        path=event.path,
        outcome=DeliveryOutcome.SKIPPED,
        order_lane_id=event.order_lane_id,
        predecessor_delivery_id=None,
        order_event_id=event.order_event_id,
    )


@async_test
async def test_remote_allocation_info_uses_memory_manager_and_wires_tensor_meta():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7001)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7002)
    original = allocation()

    class MemoryManager:
        def __init__(self):
            self.calls = []

        def alloc_info_list_to_tensor_meta(self, values):
            self.calls.append(values)
            return {
                "alloc": [TensorMeta([2], "float16", "cuda:0", value=None)]
            }

    manager = MemoryManager()
    codec = memory_codec()
    sender = ZmqTransport(
        Server(network, endpoint_a.port),
        local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
        codec=codec,
        memory_manager=manager,
    )
    receiver = ZmqTransport(
        Server(network, endpoint_b.port),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
        codec=codec,
    )
    event = replace(data(), payload={"alloc": original, "plain": "unchanged"})
    received = []
    receiver.register_routes()
    receiver.bind_graph(event.request, "graph")
    receiver.register_handlers(
        event.request, event.target_node, HandlerSet(on_data=received.append)
    )

    await sender.send_data(event, endpoint=endpoint_b, graph_id="graph")

    assert manager.calls == [{"alloc": [original]}]
    assert isinstance(received[0].payload["alloc"][0], TensorMeta)
    assert received[0].payload["plain"] == "unchanged"
    wire_alloc = network.wires[0]["body"]["payload"]["alloc"][0]
    assert wire_alloc["__omni_transport_adapter_v1__"] == "omni.tensor-meta/v1"
    # The immutable protocol event remains process-local state; only its remote
    # encoding copy is normalized to List[TensorMeta].
    assert event.payload["alloc"] is original


@async_test
async def test_remote_non_allocation_no_mm_and_conversion_failure_keep_raw_values():
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7011)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7012)

    class FailingMemoryManager:
        def __init__(self):
            self.calls = []

        def alloc_info_list_to_tensor_meta(self, values):
            self.calls.append(values)
            raise RuntimeError("legacy conversion failure")

    cases = (
        ({"plain": [1, 2, 3]}, FailingMemoryManager()),
        ({"alloc": allocation("without-mm")}, None),
        ({"alloc": allocation("failed-mm")}, FailingMemoryManager()),
    )
    decoded_payloads = []
    for payload, manager in cases:
        server = AckServer()
        codec = memory_codec()
        transport = ZmqTransport(
            server,
            local_endpoint=endpoint_a,
            route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
            codec=codec,
            memory_manager=manager,
        )
        await transport.send_data(
            replace(data(), payload=payload), endpoint=endpoint_b, graph_id="graph"
        )
        decoded_payloads.append(codec.decode(
            server.wires[0],
            local_boot_id=endpoint_b.boot_id,
            expected_family=MessageFamily.DATA,
        ).message.payload)

    assert decoded_payloads[0] == {"plain": [1, 2, 3]}
    assert cases[0][1].calls == []
    assert isinstance(decoded_payloads[1]["alloc"], AllocationInfo)
    assert isinstance(decoded_payloads[2]["alloc"], AllocationInfo)
    assert cases[2][1].calls == [{"alloc": [cases[2][0]["alloc"]]}]


@async_test
async def test_zmq_routes_are_distinct_origin_returns_and_ipc_address_is_used():
    network = Network()
    endpoint_a = Endpoint(
        "entry", "a", "boot-a", ip="127.0.0.1", port=7001,
        ipc_path="/tmp/a.sock",
    )
    endpoint_b = Endpoint(
        "worker", "b", "boot-b", ip="127.0.0.1", port=7002,
        ipc_path="/tmp/b.sock",
    )
    installer = DirectInstaller()
    event = data()
    resolver_a = Resolver({"B": endpoint_b})
    resolver_b = Resolver({})
    transport_a = ZmqTransport(
        Server(network, 7001),
        local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(resolver_a, installer),
    )
    transport_b = ZmqTransport(
        Server(network, 7002),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(resolver_b, installer),
    )
    transport_a.register_routes()
    transport_b.register_routes()
    transport_a.bind_graph(event.request, "graph")
    transport_b.bind_graph(event.request, "graph")

    seen = []

    transport_b.register_handlers(
        event.request,
        "B",
        HandlerSet(
            on_data=lambda item: seen.append(("data", item.message_id)),
            on_settlement=lambda item: seen.append(("settlement", item.message_id)),
            on_lease=lambda item: seen.append(("lease", item.message_id)),
        ),
    )
    transport_a.register_handlers(
        event.request,
        "__graph_call_origin__",
        HandlerSet(on_result=lambda item: seen.append(("result", item.message_id))),
    )

    await transport_a.send_data(event)
    await transport_a.send_settlement(settlement(event))
    declaration = make_lease_seal(
        request=event.request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="slot",
        lease_id="parent",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    await transport_a.send_lease(declaration, target_node="B")

    result = make_result(
        request=event.request,
        sequence=0,
        kind=ResultKind.WAIT,
        data={"value": 1},
    )
    # B learned the original A endpoint from the first cross-process envelope.
    await transport_b.send_result(result)

    paths = [call[2] for call in network.calls]
    assert paths == [
        ROUTE_OMNI_FLOW,
        ROUTE_CONTROL_FLOW_SETTLEMENT,
        ROUTE_CONTROL_FLOW_LEASE,
        ROUTE_GRAPH_CALL_CALLBACK,
    ]
    assert all(call[3] in {"/tmp/a.sock", "/tmp/b.sock"} for call in network.calls)
    assert [kind for kind, _ in seen] == [
        "data", "settlement", "lease", "result"
    ]
    assert len(resolver_a.calls) == 1  # B snapshot reused for data/settlement/lease


@async_test
async def test_zmq_ack_from_restarted_boot_fails_fast_and_inflight_drains():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7101)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7102)
    installer = DirectInstaller()
    event = data()
    a = ZmqTransport(
        Server(network, 7101),
        local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(
            Resolver({"B": endpoint_b}), installer
        ),
    )
    b = ZmqTransport(
        Server(network, 7102),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    a.register_routes()
    b.register_routes()
    a.bind_graph(event.request, "graph")
    b.bind_graph(event.request, "graph")
    b.register_handlers(event.request, "B", HandlerSet(on_data=lambda _: None))

    network.mutate_ack = lambda ack: dict(ack, receiver_boot_id="new-boot")
    with pytest.raises(BootIdMismatch):
        await a.send_data(event)
    await a.flush(event.request)
    assert a.inflight_count(event.request) == 0


@async_test
async def test_terminal_wire_replay_after_cleanup_does_not_resurrect_request_maps():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7151)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7152)
    installer = DirectInstaller()
    request = RequestKey("terminal-wire", "gc")
    b = ZmqTransport(
        Server(network, 7152),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    b.bind_graph(request, "graph-a")
    b.register_handlers(request, "B", HandlerSet(on_result=lambda _: None))
    finish = make_system_finish(
        request=request,
        sequence=0,
        terminal_status=TerminalStatus.SUCCEEDED,
    )
    wire = b.codec.encode(
        finish,
        family=MessageFamily.RESULT,
        graph_id="graph-a",
        target_node="B",
        sender_boot_id=endpoint_a.boot_id,
        target_boot_id=endpoint_b.boot_id,
        origin=endpoint_a,
    )

    await b._receive_wire(wire, MessageFamily.RESULT)
    assert request in b._origins
    assert request in b._request_graphs
    await b.cleanup_request(request)
    assert request not in b._origins
    assert request not in b._request_graphs

    await b._receive_wire(wire, MessageFamily.RESULT)
    assert request not in b._origins
    assert request not in b._request_graphs

    forged = dict(wire, graph_id="graph-b")
    with pytest.raises(Exception, match="conflict"):
        await b._receive_wire(forged, MessageFamily.RESULT)
    assert request not in b._origins
    assert request not in b._request_graphs


@async_test
async def test_zmq_cancelled_terminal_acks_late_data_after_cleanup():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7156)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7157)
    installer = DirectInstaller()
    sender = ZmqTransport(
        Server(network, endpoint_a.port),
        local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    receiver = ZmqTransport(
        Server(network, endpoint_b.port),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    receiver.register_routes()
    event = data()
    received_data = []
    received_results = []
    receiver.bind_graph(event.request, "graph")
    receiver.register_handlers(
        event.request,
        event.target_node,
        HandlerSet(
            on_data=received_data.append,
            on_result=received_results.append,
        ),
    )
    finish = make_system_finish(
        request=event.request,
        sequence=0,
        terminal_status=TerminalStatus.CANCELLED,
        error="user_cancel",
    )

    # Model the real remote-participant topology: worker B fixes cancellation
    # locally but never receives the owner's SYSTEM_FINISH.  The status hint
    # must therefore survive until process-local retirement promotes it to a
    # bounded tombstone; it must not forge final-message identity beforehand.
    receiver.mark_terminal_status(
        event.request,
        finish.terminal_status,
    )
    assert not receiver.handlers.is_terminal(event.request)
    retirement = receiver.begin_retiring(event.request)
    await receiver.cleanup_remote_request(event.request, retirement)
    assert receiver.handlers.is_terminal(event.request)
    first_ack = await sender.send_data(
        event, endpoint=endpoint_b, graph_id="graph",
    )
    replay_ack = await sender.send_data(
        event, endpoint=endpoint_b, graph_id="graph",
    )

    assert first_ack.message_id == replay_ack.message_id == event.message_id
    assert received_data == []
    assert received_results == []
    assert not receiver.handlers._replay_flights
    assert not receiver.handlers._replay_keys.get(event.request)

    late_result = make_result(
        request=event.request,
        sequence=1,
        kind=ResultKind.WAIT,
        data={"late": True},
    )
    with pytest.raises(DeliveryFailed, match="after terminal state"):
        await sender.send_result(
            late_result,
            target_node=event.target_node,
            endpoint=endpoint_b,
            graph_id="graph",
        )
    assert receiver.handlers._replay_flights == {}


@async_test
async def test_remote_cleanup_drops_live_maps_but_exact_auth_replay_still_acks():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7154)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7155)
    installer = DirectInstaller()
    request = RequestKey("remote-cleanup", "auth-replay")
    transport = ZmqTransport(
        Server(network, 7155),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    transport.bind_graph(request, "graph-a")
    calls = []
    transport.register_handlers(
        request, "worker.interface.run",
        HandlerSet(on_lease=lambda event: calls.append(event)),
    )
    bootstrap_calls = []

    async def bootstrap(request_, node_key, graph_id, _origin):
        bootstrap_calls.append((request_, node_key, graph_id))
        transport.bind_graph(request_, graph_id)
        transport.register_handlers(
            request_, node_key,
            HandlerSet(on_lease=lambda event: calls.append(event)),
        )

    transport.set_bootstrap(bootstrap)
    authorization = make_lease_seal(
        request=request,
        scope_id="business-prefix",
        occurrence_key="occurrence",
        slot_id="slot",
        lease_id="a" * 32,
        child_ids=(),
        outcome=LeaseOutcome.SUCCESS,
    )
    wire = transport.codec.encode(
        authorization,
        family=MessageFamily.LEASE,
        graph_id="graph-a",
        target_node="worker.interface.run",
        sender_boot_id=endpoint_a.boot_id,
        target_boot_id=endpoint_b.boot_id,
        origin=endpoint_a,
    )

    first = await transport._receive_wire(wire, MessageFamily.LEASE)
    assert len(calls) == 1
    assert request in transport._request_graphs
    assert request in transport._origins

    retirement = transport.begin_retiring(request)
    await transport.cleanup_remote_request(request, retirement)
    assert request not in transport._request_graphs
    assert request not in transport._origins

    replay = await transport._receive_wire(wire, MessageFamily.LEASE)
    assert replay == first
    assert len(calls) == 1
    assert request not in transport._request_graphs
    assert request not in transport._origins
    assert bootstrap_calls == []

    # A different frame for the same GC is not a replay. The local participant
    # must be allowed to lazy-bootstrap again because another process may have
    # spent longer than the idle TTL producing it.
    later = make_lease_seal(
        request=request,
        scope_id="business-prefix",
        occurrence_key="occurrence",
        slot_id="slot",
        lease_id="b" * 32,
        child_ids=(),
        outcome=LeaseOutcome.SUCCESS,
    )
    later_wire = transport.codec.encode(
        later,
        family=MessageFamily.LEASE,
        graph_id="graph-a",
        target_node="worker.interface.run",
        sender_boot_id=endpoint_a.boot_id,
        target_boot_id=endpoint_b.boot_id,
        origin=endpoint_a,
    )
    await transport._receive_wire(later_wire, MessageFamily.LEASE)
    assert bootstrap_calls == [
        (request, "worker.interface.run", "graph-a")
    ]
    assert calls == [authorization, later]
    assert request in transport._request_graphs
    assert request in transport._origins


@async_test
async def test_ipc_inner_route_error_is_not_misreported_as_missing_ack():
    class InnerErrorServer:
        async def send_request(self, **_kwargs):
            return {
                "result": {"success": False, "error": "remote handler exploded"},
                "error": None,
            }

    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7156)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7157)
    transport = ZmqTransport(
        InnerErrorServer(),
        local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()),
    )

    with pytest.raises(DeliveryFailed, match="remote handler exploded"):
        await transport.send_data(data(), endpoint=endpoint_b, graph_id="graph-a")


@async_test
async def test_zmq_cleanup_removes_request_maps_even_when_route_cleanup_fails():
    network = Network()
    endpoint = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7153)
    installer = DirectInstaller()
    request = RequestKey("cleanup-failure", "gc")
    transport = ZmqTransport(
        Server(network, 7153),
        local_endpoint=endpoint,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    transport.bind_graph(request, "graph-a")
    transport.bind_result_owner(request, endpoint)

    class BrokenRoutes:
        def cleanup_request(self, current):
            assert current == request
            raise RuntimeError("zmq-route-cleanup-boom")

    transport.route_cache = BrokenRoutes()
    with pytest.raises(RuntimeError, match="zmq-route-cleanup-boom"):
        await transport.cleanup_request(request)
    assert request not in transport._origins
    assert request not in transport._request_graphs
    assert request not in transport._request_graph_generations

@async_test
async def test_zmq_local_result_owner_never_uses_business_resolver_and_closes():
    network = Network()
    endpoint = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7161)
    installer = DirectInstaller()
    request = RequestKey("result-owner", "local")
    resolver = Resolver({})
    transport = ZmqTransport(
        Server(network, 7161),
        local_endpoint=endpoint,
        route_cache=CanonicalRouteCache(resolver, installer),
    )
    transport.bind_graph(request, "graph")
    transport.bind_result_owner(request, endpoint)
    seen = []
    transport.register_handlers(
        request,
        "__result_owner__",
        HandlerSet(on_result=lambda event: seen.append(event)),
    )
    first = make_result(
        request=request,
        sequence=17,
        kind=ResultKind.WAIT,
        data={"value": 1},
    )
    await transport.send_result(first, target_node="__result_owner__")
    transport.begin_closing(request)
    await transport.send_result(first, target_node="__result_owner__")
    late = make_result(
        request=request,
        sequence=18,
        kind=ResultKind.WAIT,
        data={"value": 2},
    )
    with pytest.raises(LateBusinessMessage, match="closing"):
        await transport.send_result(late, target_node="__result_owner__")
    assert seen == [first]
    assert resolver.calls == []


@async_test
async def test_zmq_second_wire_origin_conflict_precedes_business_handler():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7171)
    endpoint_c = Endpoint("entry", "c", "boot-c", ip="127.0.0.1", port=7173)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7172)
    installer = DirectInstaller()
    request = RequestKey("origin-cas", "gc")
    receiver = ZmqTransport(
        Server(network, 7172),
        local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), installer),
    )
    receiver.bind_graph(request, "graph")
    seen = []
    receiver.register_handlers(
        request,
        "B",
        HandlerSet(on_result=lambda event: seen.append(event.result_id)),
    )

    def wire(event, origin):
        return receiver.codec.encode(
            event,
            family=MessageFamily.RESULT,
            graph_id="graph",
            target_node="B",
            sender_boot_id=origin.boot_id,
            target_boot_id=endpoint_b.boot_id,
            origin=origin,
        )

    first = make_result(
        request=request, sequence=0, kind=ResultKind.WAIT, data={"value": 1}
    )
    second = make_result(
        request=request, sequence=1, kind=ResultKind.WAIT, data={"value": 2}
    )
    await receiver._receive_wire(wire(first, endpoint_a), MessageFamily.RESULT)
    with pytest.raises(ProtocolInvariantError, match="result_owner changed"):
        await receiver._receive_wire(wire(second, endpoint_c), MessageFamily.RESULT)
    assert seen == [first.result_id]
    assert receiver._origins[request] == endpoint_a


def test_real_zmq_server_local_ipc_socket_smoke(tmp_path, monkeypatch):
    pytest.importorskip("zmq")
    monkeypatch.setenv("__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__", "0")
    monkeypatch.setenv("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", "0")
    from omni_flow.utils.zmq_server import ZmqServer

    async def scenario():
        path_a = str(tmp_path / "a.ipc")
        path_b = str(tmp_path / "b.ipc")
        server_a = ZmqServer(
            "127.0.0.1", 0, role_name="transport-a", ipc_path=path_a,
            ipc_max_workers=2,
        )
        server_b = ZmqServer(
            "127.0.0.1", 0, role_name="transport-b", ipc_path=path_b,
            ipc_max_workers=2,
        )
        server_a.start()
        server_b.start()
        try:
            endpoint_a = Endpoint(
                "entry", "a", "boot-a", ip="127.0.0.1",
                port=server_a.actual_port, ipc_path=path_a,
            )
            endpoint_b = Endpoint(
                "worker", "b", "boot-b", ip="127.0.0.1",
                port=server_b.actual_port, ipc_path=path_b,
            )
            event = data()
            installer = DirectInstaller()
            a = ZmqTransport(
                server_a,
                local_endpoint=endpoint_a,
                route_cache=CanonicalRouteCache(
                    Resolver({"B": endpoint_b}), installer
                ),
                send_timeout=2,
            )
            b = ZmqTransport(
                server_b,
                local_endpoint=endpoint_b,
                route_cache=CanonicalRouteCache(Resolver({}), installer),
                send_timeout=2,
            )
            received = []
            a.bind_graph(event.request, "graph")
            b.bind_graph(event.request, "graph")
            b.register_handlers(
                event.request, "B",
                HandlerSet(on_data=lambda item: received.append(item.delivery_id)),
            )
            b.register_routes(run_in_worker=True)
            ack = await a.send_data(event)
            assert ack.receiver_boot_id == endpoint_b.boot_id
            assert received == [event.delivery_id]
        finally:
            server_a.stop()
            server_b.stop()

    asyncio.run(scenario())
