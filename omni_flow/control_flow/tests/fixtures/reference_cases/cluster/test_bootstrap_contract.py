from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.protocol import (
    DataEvent,
    PathToken,
    RequestKey,
    make_delivery_id,
    make_event_id,
)
from omni_flow.control_flow.transport import (
    Endpoint,
    HandlerSet,
    MessageFamily,
    TransportWireCodec,
)
from omni_flow.control_flow.transport.base import HandlerRegistry


pytestmark = pytest.mark.control_flow_cluster


def event(ordinal: int = 0) -> DataEvent:
    request = RequestKey("cluster", "bootstrap")
    activation = "a"
    event_id = make_event_id(activation, "entry.graph_call.run", ordinal)
    delivery_id = make_delivery_id(
        event_id, "route", "worker.interface.work", "input_0", "slot", 0
    )
    return DataEvent(
        request=request,
        event_id=event_id,
        delivery_id=delivery_id,
        activation_id=activation,
        source_node="entry.graph_call.run",
        target_node="worker.interface.work",
        route_id="route",
        group_id="input_0",
        slot_id="slot",
        path=(PathToken("entry.graph_call.run", activation, ordinal, event_id),),
        payload={"value": ordinal},
        order_lane_id="entry->worker",
        predecessor_delivery_id=None,
        order_event_id=event_id,
    )


def test_wire_requires_immutable_graph_id_for_remote_bootstrap():
    codec = TransportWireCodec()
    value = event()
    wire = codec.encode(
        value,
        family=MessageFamily.DATA,
        graph_id="graph-v1",
        target_node=value.target_node,
        sender_boot_id="entry-boot",
        target_boot_id="worker-boot",
    )
    decoded = codec.decode(
        wire,
        local_boot_id="worker-boot",
        expected_family=MessageFamily.DATA,
    )
    assert decoded.graph_id == "graph-v1"
    assert wire["graph_id"] == "graph-v1"

    missing = dict(wire)
    del missing["graph_id"]
    with pytest.raises(ValueError, match="graph_id"):
        codec.decode(missing, local_boot_id="worker-boot")

    forged = dict(wire, graph_id="")
    with pytest.raises(ValueError, match="graph_id"):
        codec.decode(forged, local_boot_id="worker-boot")


def test_unknown_request_bootstrap_is_single_flight_and_retries_dispatch_once():
    async def scenario():
        registry = HandlerRegistry()
        value = event()
        calls = []
        received = []

        async def bootstrap(request, node_key, graph_id, origin):
            calls.append((request, node_key, graph_id, origin))
            await asyncio.sleep(0.02)
            registry.register(
                request,
                node_key,
                HandlerSet(on_data=lambda item: received.append(item.delivery_id)),
            )

        registry.set_bootstrap(bootstrap)
        await asyncio.gather(*(
            registry.dispatch(
                value.request,
                value.target_node,
                MessageFamily.DATA,
                value,
                graph_id="graph-v1",
                origin=None,
            )
            for value in [event(index) for index in range(8)]
        ))
        assert len(calls) == 1
        assert len(received) == 8
        assert set(received) == {event(index).delivery_id for index in range(8)}

        registry.mark_terminal(value.request)
        registry.unregister(value.request, value.target_node)
        with pytest.raises(Exception, match="terminal"):
            late = event(1)
            await registry.dispatch(
                late.request,
                late.target_node,
                MessageFamily.DATA,
                late,
                graph_id="graph-v1",
                origin=None,
            )

    asyncio.run(asyncio.wait_for(scenario(), 2.0))
