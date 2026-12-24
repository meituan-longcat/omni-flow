from __future__ import annotations

import asyncio
import functools
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.client.types import TensorMeta
from omni_flow.data_flow.client.types import AllocationInfo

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
        self.mutate_reply = None

    async def send(self, host, port, path, json_data, ipc_path):
        self.calls.append((host, port, path, ipc_path))
        self.wires.append(json_data)
        response = await self.servers[port].routes[path](Request(json_data))
        return self.mutate_reply(response) if self.mutate_reply else response


class Server:
    def __init__(self, network, port):
        self.network = network
        self.port = port
        self.routes = {}
        network.servers[port] = self

    def register_route(self, path, handler, run_in_worker=False, **kwargs):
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


class ReplyServer:
    def __init__(self):
        self.wires = []

    async def send_request(self, *, json_data, **kwargs):
        self.wires.append(json_data)
        return {}


def local_zmq_transport():
    endpoint = Endpoint(
        "worker", "local", "boot-local", ip="127.0.0.1", port=7003
    )
    target = Endpoint(
        "worker", "target", "boot-target", ip="127.0.0.1", port=7004
    )
    cache = CanonicalRouteCache(Resolver({"B": target}), DirectInstaller())
    transport = ZmqTransport(
        ReplyServer(), local_endpoint=endpoint, route_cache=cache
    )
    return transport, cache, endpoint, target


def test_zmq_bootstrap_timeout_inherits_send_timeout_by_default():
    transport, cache, endpoint, _target = local_zmq_transport()
    inherited = ZmqTransport(
        ReplyServer(),
        local_endpoint=endpoint,
        route_cache=cache,
        send_timeout=321.0,
    )
    overridden = ZmqTransport(
        ReplyServer(),
        local_endpoint=endpoint,
        route_cache=cache,
        send_timeout=321.0,
        bootstrap_timeout=17.0,
    )

    assert inherited.handlers._bootstrap_timeout_s == 321.0
    assert overridden.handlers._bootstrap_timeout_s == 17.0


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("retire_completely", [False, True])
@async_test
async def test_participant_retirement_retries_same_message_without_duplicate_execution(wrapped, retire_completely, local):
    network = Network()
    origin = Endpoint("entry", "retry-a", "boot-a", ip="127.0.0.1", port=7191)
    target = Endpoint("worker", "retry-b", "boot-b", ip="127.0.0.1", port=7192)
    sender = ZmqTransport(Server(network, 7191), local_endpoint=origin,
                          route_cache=CanonicalRouteCache(Resolver({"B": target}), DirectInstaller()),
                          send_timeout=1.0)
    receiver = ZmqTransport(
        Server(network, 7192), local_endpoint=target,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    receiver.register_routes()
    if local:
        sender = receiver
    event = data()
    sender.bind_graph(event.request, "graph")
    receiver.bind_graph(event.request, "graph")
    sender.bind_result_owner(event.request, origin)
    seen = []
    receiver.register_handlers(event.request, "B", HandlerSet(on_data=seen.append))
    lease = receiver.begin_retiring(event.request)
    if wrapped:
        network.mutate_reply = lambda result: {"result": result, "error": None}

    task = asyncio.create_task(sender.send_data(event, endpoint=target))
    await asyncio.sleep(0.035)
    assert not task.done()
    assert seen == []
    if retire_completely:
        async def bootstrap(request, node_key, graph_id, result_owner):
            receiver.bind_graph(request, graph_id)
            receiver.register_handlers(request, "B", HandlerSet(on_data=seen.append))
        receiver.handlers.set_bootstrap(bootstrap)
        await receiver.cleanup_remote_request(event.request, lease)
    else:
        receiver.cancel_retiring(event.request, lease)
    await asyncio.wait_for(task, 1.0)
    assert len(seen) == 1
    assert len(network.wires) == (0 if local else 1)
    await sender.send_data(event, endpoint=target)
    assert len(seen) == 2
    assert len(network.wires) == (0 if local else 2)
    assert all(wire == network.wires[0] for wire in network.wires)








@async_test
async def test_outer_transport_failure_is_not_retried_as_retirement():
    transport, _cache, origin, target = local_zmq_transport()
    calls = []

    async def failed_reply(**kwargs):
        calls.append(kwargs)
        return {"result": {"error_code": "participant_retiring"},
                "error": "transport disconnected"}

    transport._server.send_request = failed_reply
    with pytest.raises(DeliveryFailed, match="transport disconnected"):
        await transport._send(make_system_finish(request=data().request, sequence=0,
            terminal_status=TerminalStatus.SUCCEEDED), MessageFamily.RESULT, "B", target,
                                            origin=origin, graph_id="graph")
    assert len(calls) == 1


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
    return AllocationInfo([2], 'float16', 'cpu', source={'name': name})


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
async def test_remote_allocation_projection_preserves_wire_metadata():
    network = Network()
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7001)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7002)
    original = allocation()
    codec = memory_codec()
    sender = ZmqTransport(Server(network, endpoint_a.port), local_endpoint=endpoint_a,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()), codec=codec)
    receiver = ZmqTransport(Server(network, endpoint_b.port), local_endpoint=endpoint_b,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()), codec=codec)
    event = replace(data(), payload={"alloc": original, "plain": "unchanged"})
    received = []
    receiver.register_routes()
    receiver.bind_graph(event.request, "graph")
    receiver.register_handlers(event.request, event.target_node, HandlerSet(on_data=received.append))
    await sender.send_data(event, endpoint=endpoint_b, graph_id="graph")
    assert received[0].payload["alloc"] == [original]
    assert isinstance(received[0].payload["alloc"][0], AllocationInfo)
    assert received[0].payload["plain"] == "unchanged"
    wire_alloc = network.wires[0]["body"]["payload"]["alloc"][0]
    # The explicitly injected codec encodes the public record. Default native
    # transport uses the internal metadata envelope; neither calls an MM converter.
    assert wire_alloc["__omni_transport_adapter_v1__"] == "omni.allocation-info/v1"
    assert wire_alloc["value"]["source"] == original.source
    assert wire_alloc["value"]["shape"] == original.shape
    assert event.payload["alloc"] is original


@async_test
async def test_remote_projection_needs_no_mm_but_rejects_opaque_values():
    endpoint_a = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7011)
    endpoint_b = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7012)
    for payload in ({"plain": [1, 2, 3]}, {"alloc": allocation()}, {"opaque": object()}):
        server = ReplyServer()
        codec = memory_codec()
        transport = ZmqTransport(server, local_endpoint=endpoint_a,
            route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()), codec=codec)
        event = replace(data(), payload=payload)
        if "opaque" in payload:
            with pytest.raises(TypeError, match="explicit wire adapter"):
                await transport.send_data(event, endpoint=endpoint_b, graph_id="graph")
            assert server.wires == []
        else:
            await transport.send_data(event, endpoint=endpoint_b, graph_id="graph")
            decoded = codec.decode(server.wires[0], local_boot_id=endpoint_b.boot_id,
                expected_family=MessageFamily.DATA).message.payload
            assert decoded == ({"alloc": [payload["alloc"]]} if "alloc" in payload else payload)
        assert transport.inflight_count(event.request) == 0


@pytest.mark.parametrize("layout", ["scalar", "list", "mixed"])
@async_test
async def test_invalid_resource_control_never_reaches_wire(layout):
    invalid = AllocationInfo([], "object", "cpu", source={"name": "physical"},
                             value=None, is_tensor=False)
    value = invalid if layout == "scalar" else [invalid] if layout == "list" else [allocation(), invalid]
    server = ReplyServer()
    transport = ZmqTransport(server, local_endpoint=Endpoint("entry", "a", "a", ip="127.0.0.1", port=7011),
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()), codec=memory_codec())
    event = replace(data(), payload={"alloc": value})
    with pytest.raises(DeliveryFailed, match="inline controls cannot carry physical tensor authority"):
        await transport.send_data(event,
            endpoint=Endpoint("worker", "b", "b", ip="127.0.0.1", port=7012), graph_id="graph")
    assert server.wires == []
    assert transport.inflight_count(event.request) == 0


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
async def test_zmq_reply_from_restarted_boot_fails_fast_and_inflight_drains():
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

    b.local_endpoint = Endpoint("worker", "b", "new-boot", ip="127.0.0.1", port=7102)
    with pytest.raises(BootIdMismatch):
        await a.send_data(event)
    await a.flush(event.request)
    assert a.inflight_count(event.request) == 0




@async_test
async def test_zmq_cancelled_terminal_replys_late_data_after_cleanup():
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
    first_reply = await sender.send_data(
        event, endpoint=endpoint_b, graph_id="graph",
    )
    replay_reply = await sender.send_data(
        event, endpoint=endpoint_b, graph_id="graph",
    )

    assert first_reply is replay_reply is None
    assert received_data == []
    assert received_results == []
    assert not receiver.handlers._delivery_flights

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
    assert receiver.handlers._delivery_flights == {}




@async_test
async def test_ipc_inner_route_error_is_not_misreported_as_missing_reply():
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
    with pytest.raises(LateBusinessMessage, match="closing"):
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


@pytest.mark.parametrize("ipc", [False, True], ids=["tcp", "ipc"])
@pytest.mark.parametrize("scenario_name", ["success", "retry", "fence"])
def test_real_zmq_server_delivery_lifecycle(tmp_path, monkeypatch, ipc, scenario_name):
    pytest.importorskip("zmq")
    monkeypatch.setenv("__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__", "0")
    monkeypatch.setenv("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", "0")
    from omni_flow.control_flow_rust.sdk.transport_zmq import ZmqServer
    from omni_flow.control_flow.protocol.events import WorkBatch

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
                port=server_a.actual_port, ipc_path=path_a if ipc else "",
            )
            endpoint_b = Endpoint(
                "worker", "b", "boot-b", ip="127.0.0.1",
                port=server_b.actual_port, ipc_path=path_b if ipc else "",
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
                delivery_timeout=.1 if scenario_name == "retry" else 2,
            )
            b = ZmqTransport(
                server_b,
                local_endpoint=endpoint_b,
                route_cache=CanonicalRouteCache(Resolver({}), installer),
                send_timeout=2,
            )
            received = []
            entered = asyncio.Event()
            release = asyncio.Event()
            fence_entered = asyncio.Event()
            attempts = 0
            original_send = server_a.send_request

            async def send_request(**kwargs):
                nonlocal attempts
                if kwargs["path"] == ROUTE_OMNI_FLOW:
                    attempts += 1
                return await original_send(**kwargs)

            monkeypatch.setattr(server_a, "send_request", send_request)

            async def receive(item):
                received.append(item.delivery_id)
                entered.set()
                await release.wait()

            async def receive_work(_batch):
                fence_entered.set()

            a.bind_graph(event.request, "graph")
            b.bind_graph(event.request, "graph")
            b.register_handlers(
                event.request, "B",
                HandlerSet(on_data=receive, on_work=receive_work),
            )
            b.register_routes(run_in_worker=True)
            sending = asyncio.create_task(a.send_data(event))
            await asyncio.wait_for(entered.wait(), 1)
            assert not sending.done()
            if scenario_name == "retry":
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(sending, 1)
                assert attempts == 1
                assert received == [event.delivery_id]
                assert b._pending_receives
            elif scenario_name == "fence":
                fence = asyncio.create_task(a.send_work(
                    WorkBatch(event.request, "socket-fence", terminal_status=TerminalStatus.CANCELLED,
                              reason="cancel"),
                    target_node="B", endpoint=endpoint_b,
                ))
                await asyncio.wait_for(fence_entered.wait(), 1)
                done, _ = await asyncio.wait({fence}, timeout=.02)
                assert not done, "fence returned while the DATA reader was still active"
            release.set()
            if scenario_name != "retry":
                assert await asyncio.wait_for(sending, 1) is None
            else:
                await asyncio.gather(*(item[0] for item in b._pending_receives.values()))
            if scenario_name == "fence":
                assert await asyncio.wait_for(fence, 1) is None
            assert received == [event.delivery_id]
            assert attempts == 1
        finally:
            server_a.stop()
            server_b.stop()

    asyncio.run(scenario())




@pytest.mark.parametrize("field", ["graph_id", "target_node", "origin", "work_id"])
@async_test
async def test_pending_data_rejects_conflicting_identity_without_consuming_receipt(field):
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceBusy

    endpoint = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7892)
    origin = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7891)
    receiver = ZmqTransport(Server(Network(), 7892), local_endpoint=endpoint,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    event = data()
    finish = asyncio.Event()
    calls = []

    async def on_data(message):
        calls.append(message.message_id)
        await finish.wait()

    receiver.register_handlers(event.request, "B", HandlerSet(on_data=on_data))
    wire = receiver.codec.encode(event, family=MessageFamily.DATA,
        graph_id="graph-a", target_node="B", sender_boot_id=origin.boot_id,
        target_boot_id=endpoint.boot_id, origin=origin, work_id="work-a")
    conflict = dict(wire)
    conflict[field] = ({**wire[field], "instance_id": "other-entry"}
                       if field == "origin" else "conflicting-identity")
    try:
        observer = asyncio.create_task(receiver._receive_wire(wire, MessageFamily.DATA))
        await asyncio.sleep(.01)
        assert not observer.done()
        observer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await observer
        with pytest.raises(ProtocolInvariantError, match="conflict|already active"):
            await receiver._receive_wire(conflict, MessageFamily.DATA)
        assert len(receiver._pending_receives) == 1
        finish.set()
        await asyncio.gather(*(task for task, _ in receiver._pending_receives.values()))
        # Reject conflicting replays even after dispatch completes, without
        # consuming the original sender's response.
        with pytest.raises(ProtocolInvariantError, match="conflict|already active"):
            await receiver._receive_wire(conflict, MessageFamily.DATA)
        with pytest.raises(ProtocolInvariantError, match="already active"):
            await receiver._receive_wire(wire, MessageFamily.DATA)
        assert calls == [event.message_id]
        assert len(receiver._pending_receives) == 1
    finally:
        finish.set()
        await asyncio.gather(*(task for task, _ in receiver._pending_receives.values()),
                             return_exceptions=True)


@async_test
async def test_duplicate_data_precedes_role_and_receive_capacity_admission():
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceBusy

    endpoint = Endpoint('worker', 'b', 'boot-b', port=7892)
    origin = Endpoint('entry', 'a', 'boot-a', port=7891)
    receiver = ZmqTransport(Server(Network(), endpoint.port), local_endpoint=endpoint,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    event = data()
    entered, finish = asyncio.Event(), asyncio.Event()
    calls, admissions = [], []
    full = False

    def admit(*args):
        admissions.append(args)
        if full:
            raise ResourceBusy('role_busy')

    async def receive(message):
        calls.append(message.message_id)
        entered.set()
        await finish.wait()

    receiver.handlers.admit_data = admit
    receiver.register_handlers(event.request, 'B', HandlerSet(on_data=receive))
    wire = receiver.codec.encode(event, family=MessageFamily.DATA, graph_id='graph',
        target_node='B', sender_boot_id=origin.boot_id, target_boot_id=endpoint.boot_id,
        origin=origin)
    first = asyncio.create_task(receiver._receive_wire(wire, MessageFamily.DATA))
    duplicate = None
    try:
        await asyncio.wait_for(entered.wait(), .5)
        full = True
        occupied = [(event.request, MessageFamily.DATA, f'occupied-{i}') for i in range(4096)]
        receiver._pending_receives.update(dict.fromkeys(occupied[:-1], (None, None)))
        admitted_count = len(admissions)
        duplicate = asyncio.create_task(receiver._receive_wire(wire, MessageFamily.DATA))
        await asyncio.sleep(.01)
        with pytest.raises(ProtocolInvariantError, match='already active'):
            await duplicate
        assert len(admissions) == admitted_count
        finish.set()
        await asyncio.wait_for(first, .5)
        receiver._pending_receives[occupied[-1]] = (None, None)
        with pytest.raises(ResourceBusy, match='receive_capacity_full'):
            await receiver._receive_wire(wire, MessageFamily.DATA)
        assert len(admissions) == admitted_count
        assert calls == [event.message_id]
        new_wire = {**wire, 'body': {**wire['body'],
            'request': {**wire['body']['request'], 'gc_id': 'other-request'}}}
        with pytest.raises(ResourceBusy, match='receive_capacity_full'):
            await receiver._receive_wire(new_wire, MessageFamily.DATA)
        with pytest.raises(ProtocolInvariantError, match='conflict'):
            await receiver._receive_wire({**wire, 'graph_id': 'other'}, MessageFamily.DATA)
    finally:
        finish.set()
        await asyncio.gather(first, *([duplicate] if duplicate else []), return_exceptions=True)
        receiver._pending_receives.clear()


@pytest.mark.parametrize('field', ['request', 'message_id'])
@async_test
async def test_success_reply_must_match_outbound_identity(field):
    transport, _, _, target = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    original = transport._server.send_request

    async def wrong_reply(**kwargs):
        reply = await original(**kwargs)
        reply[field] = ({'session_id': 'other', 'gc_id': 'other'}
                      if field == 'request' else 'other-message')
        return reply

    transport._server.send_request = wrong_reply
    with pytest.raises(DeliveryFailed, match='malformed delivery response'):
        await transport.send_data(event, endpoint=target)
    assert transport.inflight_count(event.request) == 0


@pytest.mark.parametrize('failure', ['business', 'busy', 'cancelled', 'unknown_drain', 'cancel_fence'])
@async_test
async def test_terminal_fence_settles_only_drained_pending_data(failure):
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceBusy, ResourceDrainError

    target = Endpoint('worker', 'b', 'boot-b', ip='127.0.0.1', port=7992)
    origin = Endpoint('entry', 'a', 'boot-a', ip='127.0.0.1', port=7991)
    receiver = ZmqTransport(Server(Network(), 7992), local_endpoint=target,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    event = data()
    finish = asyncio.Event()
    settlements = []

    async def on_data(_):
        await finish.wait()
        if failure == 'unknown_drain':
            try:
                raise ResourceDrainError('physical completion unknown')
            except ResourceDrainError as exc:
                raise RuntimeError('input acquisition failed') from exc
        if failure == 'busy':
            raise ResourceBusy('role_busy')
        if failure == 'cancelled':
            raise asyncio.CancelledError()
        raise ValueError('business failed after copy drained')

    async def settle(batch, **kwargs):
        settlements.append(batch)

    receiver.send_work = settle
    receiver.register_handlers(event.request, 'B', HandlerSet(on_data=on_data, on_result=lambda _: None))

    def wire(message, family):
        return receiver.codec.encode(message, family=family, graph_id='graph',
            target_node='B', sender_boot_id=origin.boot_id, target_boot_id=target.boot_id,
            origin=origin, work_id='work' if family is MessageFamily.DATA else None)

    observer = asyncio.create_task(receiver._receive_wire(wire(event, MessageFamily.DATA), MessageFamily.DATA))
    await asyncio.sleep(.01)
    observer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await observer
    reader = next(iter(receiver._pending_receives.values()))[0]
    terminal = make_system_finish(request=event.request, sequence=0,
        terminal_status=TerminalStatus.CANCELLED, error='cancel')
    terminal_wire = wire(terminal, MessageFamily.RESULT)
    fence = None
    try:
        if failure == 'cancel_fence':
            fence = asyncio.create_task(receiver._receive_wire(terminal_wire, MessageFamily.RESULT))
            await asyncio.sleep(.01)
            fence.cancel()
            with pytest.raises(asyncio.CancelledError):
                await fence
            assert not reader.done() and not settlements
            assert len(receiver._pending_receives) == 1
        finish.set()
        await asyncio.gather(reader, return_exceptions=True)
        if failure == 'unknown_drain':
            with pytest.raises(RuntimeError, match='input acquisition failed'):
                await receiver._receive_wire(terminal_wire, MessageFamily.RESULT)
            with pytest.raises(ProtocolInvariantError, match='terminal'):
                await receiver._receive_wire(terminal_wire, MessageFamily.RESULT)
            assert len(receiver._pending_receives) == 1 and not settlements
        else:
            if failure == 'cancel_fence':
                # Observer cancellation leaves the accepted fence physically owned.
                async def drained():
                    while receiver._pending_receives:
                        await asyncio.sleep(.001)
                await asyncio.wait_for(drained(), 1)
            else:
                reply = await receiver._receive_wire(terminal_wire, MessageFamily.RESULT)
                assert reply == {}
            assert not receiver._pending_receives
            assert len(settlements) == 1 and settlements[0].closed == ('work',)
            with pytest.raises(ProtocolInvariantError, match='terminal'):
                await receiver._receive_wire(terminal_wire, MessageFamily.RESULT)
            assert len(settlements) == 1
    finally:
        finish.set()
        await asyncio.gather(reader, return_exceptions=True)
        if fence is not None:
            await asyncio.gather(fence, return_exceptions=True)


@async_test
async def test_slow_ownership_transfer_waits_once_and_returns_reply_immediately():
    network = Network()
    origin = Endpoint('entry', 'a', 'a', port=8101)
    target = Endpoint('worker', 'b', 'b', port=8102)
    sender = ZmqTransport(Server(network, origin.port), local_endpoint=origin,
        route_cache=CanonicalRouteCache(Resolver({'B': target}), DirectInstaller()))
    receiver = ZmqTransport(Server(network, target.port), local_endpoint=target,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    receiver.register_routes()
    event = data()
    sender.bind_graph(event.request, 'graph')
    calls = []

    async def copy(message):
        calls.append(message.message_id)
        await asyncio.sleep(.1)

    receiver.register_handlers(event.request, 'B', HandlerSet(on_data=copy))
    started = asyncio.get_running_loop().time()
    await asyncio.wait_for(sender.send_data(event), .8)
    assert asyncio.get_running_loop().time() - started < .8
    assert len(network.calls) == 1 and calls == [event.message_id]
    assert not receiver._pending_receives
    assert not sender.handlers.capacity_waiters._waiters












@async_test
async def test_cancel_during_reply_wait_drains_success_or_reports_uncertain_ownership():
    from omni_flow.control_flow_rust.sdk.backpressure import CapacityRetryCancelled
    for completes in (True, False):
        transport, _, origin, target = local_zmq_transport()
        event = data()
        transport.bind_graph(event.request, 'graph')
        transport.delivery_timeout = .05
        entered = asyncio.Event()
        cancelled = False
        transport.retry_cancelled = lambda request: cancelled
        original = transport._server.send_request

        async def reply(**kwargs):
            entered.set()
            if completes:
                await asyncio.sleep(.02)
                return await original(**kwargs)
            await asyncio.Future()

        transport._server.send_request = reply
        sending = asyncio.create_task(transport.send_data(event, endpoint=target))
        await entered.wait()
        cancelled = True
        transport.handlers.capacity_waiters.wake(event.request)
        if completes:
            assert (await sending) is None
        else:
            with pytest.raises(TimeoutError, match='timed out'):
                await sending
        assert not transport.handlers.capacity_waiters._waiters


@async_test
async def test_rejected_reply_is_not_success_or_retry():
    transport, _, origin, target = local_zmq_transport()
    transport.bind_graph(data().request, 'graph')
    original = transport._server.send_request
    calls = []

    async def reject(**kwargs):
        calls.append(1)
        reply = await original(**kwargs)
        return {'success': False, 'error': 'admission refused'}

    transport._server.send_request = reject
    with pytest.raises(DeliveryFailed, match='admission refused'):
        await transport.send_data(data(), endpoint=target)
    assert len(calls) == 1


@pytest.mark.parametrize('name,value', [('delivery_timeout', 0), ('delivery_timeout', float('nan')),
    ('delivery_timeout', -.1), ('send_timeout', float('inf')), ('delivery_timeout', True)])
def test_reply_timing_configuration_rejects_invalid_values(name, value):
    with pytest.raises(ValueError, match=name):
        ZmqTransport(None, local_endpoint=None, route_cache=None, **{name: value})


@async_test
async def test_cancelled_reader_with_unknown_physical_drain_never_responds():
    from omni_flow.control_flow_rust.sdk.backpressure import ResourceDrainError
    target = Endpoint('worker', 'b', 'b', port=8302)
    origin = Endpoint('entry', 'a', 'a', port=8301)
    receiver = ZmqTransport(Server(Network(), target.port), local_endpoint=target,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    event = data()

    async def copy(_):
        receiver.mark_terminal_status(event.request, terminal_status=TerminalStatus.CANCELLED)
        raise asyncio.CancelledError() from ResourceDrainError('physical copy still unknown')

    receiver.register_handlers(event.request, 'B', HandlerSet(on_data=copy, on_result=lambda _: None))
    wire = receiver.codec.encode(event, family=MessageFamily.DATA, graph_id='graph',
        target_node='B', sender_boot_id=origin.boot_id, target_boot_id=target.boot_id, origin=origin)
    with pytest.raises(DeliveryFailed, match='did not drain'):
        await receiver._receive_wire(wire, MessageFamily.DATA)
    with pytest.raises(ProtocolInvariantError, match='already active'):
        await receiver._receive_wire(wire, MessageFamily.DATA)
    assert len(receiver._pending_receives) == 1
    terminal = make_system_finish(request=event.request, sequence=0,
        terminal_status=TerminalStatus.CANCELLED, error="cancel")
    fence = receiver.codec.encode(terminal, family=MessageFamily.RESULT, graph_id='graph',
        target_node='B', sender_boot_id=origin.boot_id, target_boot_id=target.boot_id, origin=origin)
    with pytest.raises(DeliveryFailed, match='did not drain'):
        await receiver._receive_wire(fence, MessageFamily.RESULT)
    with pytest.raises(ProtocolInvariantError, match='terminal'):
        await receiver._receive_wire(fence, MessageFamily.RESULT)
    assert len(receiver._pending_receives) == 1


@pytest.mark.parametrize('field,value', [('status', 'unknown'), ('request', {}), ('reply_type', 'unknown')])
@async_test
async def test_malformed_reply_is_a_delivery_failure(field, value):
    transport, _, origin, target = local_zmq_transport()
    transport.bind_graph(data().request, 'graph')
    original = transport._server.send_request

    async def malformed(**kwargs):
        return {**await original(**kwargs), field: value}

    transport._server.send_request = malformed
    with pytest.raises(DeliveryFailed):
        await transport.send_data(data(), endpoint=target)


@async_test
async def test_capacity_wakeup_does_not_retransmit_an_unexpired_data_attempt():
    transport, _, _, target = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    original = transport._server.send_request
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = []

    async def reply(**kwargs):
        calls.append(kwargs)
        entered.set()
        await finish.wait()
        return await original(**kwargs)

    transport._server.send_request = reply
    sending = asyncio.create_task(transport.send_data(event, endpoint=target))
    try:
        await entered.wait()
        transport.handlers.capacity_waiters.wake(event.request)
        await asyncio.sleep(.02)
        assert len(calls) == 1 and not sending.done()
        finish.set()
        assert (await sending) is None
    finally:
        finish.set()
        await asyncio.gather(sending, return_exceptions=True)


@async_test
async def test_local_delivery_timeout_reuses_reader_until_ownership_completes():
    transport, _, endpoint, _ = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    transport.delivery_policy = lambda node: .02
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = []

    async def receive(message):
        calls.append(message.message_id)
        entered.set()
        await finish.wait()

    transport.register_handlers(event.request, 'B', HandlerSet(on_data=receive))
    sending = asyncio.create_task(transport.send_data(event, endpoint=endpoint))
    try:
        await entered.wait()
        await asyncio.sleep(.025)
        assert calls == [event.message_id]
        with pytest.raises(TimeoutError):
            await sending
        with pytest.raises(ProtocolInvariantError, match='already active'):
            await transport.send_data(event, endpoint=endpoint)
        assert len(transport._pending_receives) == 1
        finish.set()
        await asyncio.gather(*(item[0] for item in transport._pending_receives.values()))
        assert calls == [event.message_id]
    finally:
        finish.set()
        await asyncio.gather(sending, return_exceptions=True)




@async_test
async def test_delivery_policy_selects_target_and_retries_only_connection_errors():
    from omni_flow.control_flow_rust.sdk.transport import RpcConnectionError
    transport, _, _, target = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    selected, attempts = [], []

    def policy(node):
        selected.append(node)
        return .123

    async def reply(**kwargs):
        attempts.append(kwargs['http_timeout'])
        if len(attempts) < 3:
            raise RpcConnectionError('connection reset')
        return {}

    transport.delivery_policy = policy
    transport._server.send_request = reply
    with pytest.raises(DeliveryFailed, match='connection reset'):
        await transport.send_data(event, endpoint=target)
    assert selected == ['B']
    assert attempts == [.123]


@async_test
async def test_local_terminal_fence_waits_for_timed_out_reader_after_handler_returns():
    from omni_flow.control_flow.protocol.events import WorkBatch

    transport, _, endpoint, _ = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    transport.delivery_policy = lambda node: .01
    finish, fence_handled = asyncio.Event(), asyncio.Event()

    async def receive(message):
        await finish.wait()

    def receive_work(message):
        # The transport must join outstanding readers even if this handler
        # itself performs no resource drain.
        fence_handled.set()

    transport.register_handlers(event.request, 'B', HandlerSet(
        on_data=receive, on_work=receive_work,
    ))
    fencing = None
    try:
        with pytest.raises(TimeoutError):
            await transport.send_data(event, endpoint=endpoint)
        fence = WorkBatch(event.request, 'local-fence',
                          terminal_status=TerminalStatus.CANCELLED, reason='cancel')
        fencing = asyncio.create_task(transport.send_work(
            fence, endpoint=endpoint, target_node='B',
        ))
        await asyncio.wait_for(fence_handled.wait(), .5)
        await asyncio.sleep(0)
        assert not fencing.done()
        assert len(transport._pending_receives) == 1
        finish.set()
        assert await asyncio.wait_for(fencing, .5) is None
        assert not transport._pending_receives
    finally:
        finish.set()
        if fencing is not None:
            await asyncio.gather(fencing, return_exceptions=True)
        await asyncio.gather(*(entry[0] for entry in transport._pending_receives.values()), return_exceptions=True)


@async_test
async def test_delivery_defaults_to_no_retry():
    from omni_flow.control_flow_rust.sdk.transport import RpcTimeout

    transport, _, _, target = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    attempts = []

    async def timeout(**kwargs):
        attempts.append(kwargs['http_timeout'])
        raise RpcTimeout('no response')

    transport._server.send_request = timeout
    with pytest.raises(TimeoutError, match='no response'):
        await transport.send_data(event, endpoint=target)
    assert attempts == [3.0]
    assert transport.inflight_count(event.request) == 0


@pytest.mark.parametrize('error', [ValueError('malformed reply'), OSError('unclassified socket failure')])
@async_test
async def test_rpc_failure_outside_retry_categories_is_delivery_failure_without_retry(error):
    transport, _, _, target = local_zmq_transport()
    event = data()
    transport.bind_graph(event.request, 'graph')
    calls = []

    async def reply(**kwargs):
        calls.append(kwargs)
        assert kwargs['return_error'] is False
        raise error

    transport._server.send_request = reply
    with pytest.raises(DeliveryFailed, match=str(error)) as failure:
        await transport.send_data(event, endpoint=target)
    assert failure.value.__cause__ is error
    assert len(calls) == 1
    assert transport.inflight_count(event.request) == 0


@pytest.mark.parametrize("blocked_admission", [1, 2])
@async_test
async def test_async_admission_waits_without_retransmitting_data(blocked_admission):
    network = Network()
    origin = Endpoint("entry", "a", "boot-a", ip="127.0.0.1", port=7291)
    target = Endpoint("worker", "b", "boot-b", ip="127.0.0.1", port=7292)
    sender = ZmqTransport(Server(network, 7291), local_endpoint=origin,
        route_cache=CanonicalRouteCache(Resolver({"B": target}), DirectInstaller()))
    receiver = ZmqTransport(Server(network, 7292), local_endpoint=target,
        route_cache=CanonicalRouteCache(Resolver({}), DirectInstaller()))
    receiver.register_routes()
    event = data()
    sender.bind_graph(event.request, "graph")
    receiver.bind_graph(event.request, "graph")
    entered, released = asyncio.Event(), asyncio.Event()
    seen = []
    admissions = 0

    async def admit(*_):
        nonlocal admissions
        admissions += 1
        if admissions == blocked_admission:
            entered.set()
            await released.wait()

    receiver.handlers.admit_data = admit
    receiver.register_handlers(event.request, "B", HandlerSet(on_data=seen.append))
    sending = asyncio.create_task(sender.send_data(event))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert not sending.done() and not seen
        assert len(network.calls) == 1
        released.set()
        await asyncio.wait_for(sending, 1)
        assert seen == [event]
        assert admissions == 2
        assert len(network.calls) == 1
    finally:
        released.set()
        await asyncio.gather(sending, return_exceptions=True)
