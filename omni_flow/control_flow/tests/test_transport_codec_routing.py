from __future__ import annotations

import asyncio
import functools
from dataclasses import dataclass

import pytest

from omni_flow.control_flow.protocol.events import DataEvent
from omni_flow.control_flow.protocol.ids import (
    PathToken,
    RequestKey,
    delivery_id,
    event_id,
)
from omni_flow.control_flow.transport import (
    BootIdMismatch,
    CanonicalRouteCache,
    CapabilityMismatch,
    Endpoint,
    MessageFamily,
    TransportWireCodec,
)


def async_test(function):
    @functools.wraps(function)
    def run():
        return asyncio.run(function())

    return run


def data(payload=None, ordinal=0, broadcast=0):
    request = RequestKey("session", "gc")
    activation = "activation"
    eid = event_id(activation, "A", ordinal)
    did = delivery_id(eid, "route", "B", "group", "slot", broadcast)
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
        path=(PathToken("A", activation, ordinal, eid),),
        payload={"value": ordinal} if payload is None else payload,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=f"order-{ordinal}",
        broadcast_ordinal=broadcast,
    )


@dataclass(frozen=True)
class Box:
    value: int


class BoxAdapter:
    tag = "test.box"

    def can_encode(self, value):
        return isinstance(value, Box)

    def encode(self, value):
        return {"value": value.value}

    def decode(self, value):
        return Box(value["value"])


def test_transport_codec_roundtrip_uses_explicit_payload_adapter():
    codec = TransportWireCodec(adapters=(BoxAdapter(),))
    event = data({"box": Box(7), "nested": [Box(8)]})
    wire = codec.encode(
        event,
        family=MessageFamily.DATA,
        graph_id="graph",
        target_node="B",
        sender_boot_id="sender",
        target_boot_id="receiver",
    )
    assert wire["body"]["payload"]["box"]["__omni_transport_adapter_v1__"] == "test.box"
    decoded = codec.decode(
        wire, local_boot_id="receiver", expected_family=MessageFamily.DATA
    )
    assert decoded.message == event


def test_transport_codec_never_guesses_business_types_and_fails_unknown_values():
    with pytest.raises(TypeError, match="no explicit wire adapter"):
        TransportWireCodec().encode(
            data({"box": Box(1)}),
            family=MessageFamily.DATA,
            graph_id="graph",
            target_node="B",
            sender_boot_id="sender",
            target_boot_id="receiver",
        )


def test_transport_codec_fail_fast_on_version_capability_boot_and_wrong_route():
    codec = TransportWireCodec()
    wire = codec.encode(
        data(),
        family=MessageFamily.DATA,
        graph_id="graph",
        target_node="B",
        sender_boot_id="sender",
        target_boot_id="receiver",
    )
    changed = dict(wire, protocol_version="legacy")
    with pytest.raises(CapabilityMismatch):
        codec.decode(changed, local_boot_id="receiver")
    changed = dict(wire, capabilities=["legacy"])
    with pytest.raises(CapabilityMismatch):
        codec.decode(changed, local_boot_id="receiver")
    with pytest.raises(BootIdMismatch):
        codec.decode(wire, local_boot_id="restarted")
    with pytest.raises(ValueError, match="reached"):
        codec.decode(
            wire,
            local_boot_id="receiver",
            expected_family=MessageFamily.LEASE,
        )
    with pytest.raises(ValueError, match="must use data family"):
        codec.encode(
            data(),
            family=MessageFamily.LEASE,
            graph_id="graph",
            target_node="B",
            sender_boot_id="sender",
            target_boot_id="receiver",
        )


class CountingResolver:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.calls = []

    async def resolve_candidate(self, request, node_key, ordinal):
        self.calls.append((request, node_key, ordinal))
        await asyncio.sleep(0)
        return self.endpoint


class CountingInstaller:
    def __init__(self):
        self.calls = []

    async def install_route(self, request, route, candidate):
        self.calls.append((request, route, candidate))
        await asyncio.sleep(0)
        return SimpleRouteInstall(candidate)


@dataclass(frozen=True)
class SimpleRouteInstall:
    endpoint: Endpoint
    cancelled: bool = False


@async_test
async def test_canonical_route_snapshot_is_single_flight_and_broadcast_ordinal_isolated():
    request = RequestKey("s", "g")
    endpoint = Endpoint("worker", "i", "boot", ip="127.0.0.1", port=7000)
    resolver = CountingResolver(endpoint)
    installer = CountingInstaller()
    cache = CanonicalRouteCache(resolver, installer)

    resolved = await asyncio.gather(
        *(cache.resolve(request, "B", 0) for _ in range(20))
    )
    assert resolved == [endpoint] * 20
    assert len(resolver.calls) == 1
    assert len(installer.calls) == 1

    assert await cache.resolve(request, "B", 0) == endpoint
    assert len(installer.calls) == 1  # every later frame performs zero route writes
    assert await cache.resolve(request, "B", 1) == endpoint
    assert len(installer.calls) == 2  # Broadcast ordinal has its own snapshot
    assert cache.cleanup_request(request) == 2
