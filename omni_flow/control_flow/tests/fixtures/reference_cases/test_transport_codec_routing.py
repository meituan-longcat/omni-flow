from __future__ import annotations

import asyncio
import functools
import gc
import json
from dataclasses import asdict, dataclass, replace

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


def test_endpoint_cached_address_preserves_wire_identity():
    endpoint = Endpoint("worker", "instance", "boot", port=7000)
    address = endpoint.address_json
    assert endpoint.address_json is address
    assert address == json.dumps(asdict(endpoint), sort_keys=True)
    assert Endpoint(**json.loads(address)) == endpoint
    successor = replace(endpoint, boot_id="next-boot", port=7001)
    assert successor.address_json != address
    assert Endpoint(**json.loads(successor.address_json)) == successor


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
    assert wire["transport_version"] == "token-path-transport/v3"
    changed = dict(wire, transport_version="token-path-transport/v2")
    with pytest.raises(CapabilityMismatch, match="unsupported transport version"):
        codec.decode(changed, local_boot_id="receiver")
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


@async_test
async def test_route_retirement_is_request_local_and_allows_reinstall():
    class NoIteration(dict):
        def __iter__(self):
            raise AssertionError("retirement scanned unrelated routes")

        def items(self):
            raise AssertionError("retirement scanned unrelated routes")

    endpoint = Endpoint("worker", "i", "boot", port=7000)
    cache = CanonicalRouteCache(CountingResolver(endpoint), CountingInstaller())
    left, right = RequestKey("s", "left"), RequestKey("s", "right")
    await cache.resolve(left, "B", 0)
    await cache.resolve(left, "B", 1)
    await cache.resolve(right, "B", 0)
    cache._routes = NoIteration(cache._routes)

    assert cache.cleanup_request(left) == 2
    assert cache.cleanup_request(left) == 0
    assert cache.peek(left, "B") is None
    assert cache.peek(right, "B") == endpoint
    assert await cache.resolve(left, "C") == endpoint
    assert cache.cleanup_request(left) == 1
    assert cache.cleanup_request(right) == 1
    assert not cache._routes


@async_test
async def test_route_install_finishing_after_cleanup_is_still_retirable():
    entered, release = asyncio.Event(), asyncio.Event()
    endpoint = Endpoint("worker", "i", "boot", port=7000)

    class DelayedInstaller:
        async def install_route(self, request, route, candidate):
            entered.set()
            await release.wait()
            return SimpleRouteInstall(candidate)

    cache = CanonicalRouteCache(CountingResolver(endpoint), DelayedInstaller())
    request = RequestKey("s", "g")
    owner = asyncio.create_task(cache.resolve(request, "B"))
    await entered.wait()
    # Cleanup retains the existing contract: it removes installed snapshots,
    # while the caller's transport fence owns admission of in-flight installs.
    assert cache.cleanup_request(request) == 0
    release.set()
    assert await owner == endpoint
    assert cache.cleanup_request(request) == 1
    assert not cache._routes


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_cancelled_route_waiter_does_not_abandon_future_or_poison_peers(outcome):
    async def run():
        loop = asyncio.get_running_loop()
        errors = []
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: errors.append(context))
        try:
            async def scenario():
                entered, release = asyncio.Event(), asyncio.Event()
                endpoint = Endpoint("worker", "i", "boot", ip="127.0.0.1", port=7000)

                class Resolver:
                    async def resolve_candidate(self, *args):
                        entered.set()
                        await release.wait()
                        if outcome == "failure":
                            raise RuntimeError("route lookup failed")
                        return endpoint

                cache = CanonicalRouteCache(Resolver(), CountingInstaller())
                request = RequestKey("s", "g")
                owner = asyncio.create_task(cache.resolve(request, "B"))
                await entered.wait()
                waiter = asyncio.create_task(cache.resolve(request, "B"))
                peer = asyncio.create_task(cache.resolve(request, "B"))
                await asyncio.sleep(0)
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
                assert not owner.done() and not peer.done()
                if outcome == "cancel":
                    owner.cancel()
                else:
                    release.set()
                results = await asyncio.gather(owner, peer, return_exceptions=True)
                if outcome == "success":
                    assert results == [endpoint, endpoint]
                else:
                    expected = asyncio.CancelledError if outcome == "cancel" else RuntimeError
                    assert all(isinstance(result, expected) for result in results)
                assert not cache._pending
                cache._resolver = CountingResolver(endpoint)
                assert await cache.resolve(request, "B") == endpoint

            await scenario()
            for _ in range(3):
                await asyncio.sleep(0)
            gc.collect()
            assert errors == []
        finally:
            loop.set_exception_handler(previous)

    asyncio.run(run())
