from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.control_flow.graph.compiler import ABC_MERGE_GROUP, compile_graph
from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
    LoadBalanceInfo,
)
from omni_flow.control_flow.protocol import (
    ActivationOutcome,
    DataEvent,
    DeliveryOutcome,
    DeliverySettlement,
    PathToken,
    RequestKey,
    make_delivery_id,
    make_event_id,
    make_lease_seal,
    make_activation_terminal_settlement,
    make_lease_id,
    make_occurrence_id,
    LeaseOutcome,
    ProtocolInvariantError,
    TerminalOutcome,
)
from omni_flow.control_flow.runtime import (
    ActivationRequest,
    GroupSkipped,
    NodeRuntime,
    RuntimeInvariantError,
)
import omni_flow.control_flow.runtime.buckets as buckets_module
from omni_flow.control_flow.runtime.buckets import _decode_dynamic_threshold
from omni_flow.control_flow.runtime.buckets import PrefixBucketRegistry
from omni_flow.control_flow.graph.compiler import GroupKind, RouteMatcher
from omni_flow.control_flow.roles.role import _AllocationInfoAdapter
from omni_flow.control_flow.transport import InMemoryTransport


def dep(source: str, source_field: str, target: str) -> Dependency:
    return Dependency(source=source, source_output=source_field, local_name=target)


def external(name: str) -> Dependency:
    return Dependency(source=f'Placeholder(name="{name}")', local_name=f'Placeholder(name="{name}")')


def gc() -> GraphCallNode:
    return GraphCallNode(role="entry", call_name="start", inputs_or=[[external("request")]])


def interface(name: str, *groups, abc=None, slb=False) -> InterfaceNode:
    return InterfaceNode(
        role="worker",
        interface_name=name,
        inputs_or=[list(group) for group in groups],
        activate_by_count=dict(abc or {}),
        load_balance=(
            LoadBalanceInfo("SessionLoadBalance", {"keep_sequential_order": True})
            if slb else None
        ),
    )


def graph(*nodes) -> Graph:
    return Graph(
        roles=["entry", "worker"],
        interface_nodes={node.full_name: node for node in nodes if isinstance(node, InterfaceNode)},
        graph_call_nodes={node.full_name: node for node in nodes if isinstance(node, GraphCallNode)},
        all_nodes=list(nodes),
    )


def n(name: str) -> str:
    return f"worker.interface.{name}"


ROOT = "entry.graph_call.start"
REQUEST = RequestKey("session", "gc")


def test_abc_dynamic_threshold_decodes_only_legacy_inline_scalar_wrapper():
    wrapped = AllocationInfo(
        tensor_name="", offset=0, size=None, dtype=torch.int64,
        shape=(), value=1,
    )
    assert _decode_dynamic_threshold([wrapped]) == 1
    assert _decode_dynamic_threshold([1]) == [1]
    assert _decode_dynamic_threshold([wrapped, wrapped]) == [wrapped, wrapped]


def test_prefix_terminal_from_zero_yield_anchor_uses_inherited_occurrence_path():
    anchor = n("producer")
    matcher = RouteMatcher(anchor, anchor, frozenset({anchor, ROOT}))
    plan = SimpleNamespace(
        kind=GroupKind.PREFIX_JOIN,
        join_scope=SimpleNamespace(
            sink_port=SimpleNamespace(key=f"{ROOT}#wait"),
            matcher_for=lambda _slot: matcher,
        ),
        port=SimpleNamespace(node_key=ROOT, group_id="wait"),
    )
    inherited = (token(ROOT, "root", 0),)
    terminal = make_activation_terminal_settlement(
        request=REQUEST,
        activation_id="producer-activation",
        source_node=anchor,
        target_node=ROOT,
        route_id="producer-to-root",
        group_id="wait",
        slot_id="slot",
        path=inherited,
        outcome=TerminalOutcome.FAILED,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=None,
        reason="business failure",
    )

    _key, occurrence_prefix = PrefixBucketRegistry().key_for(plan, terminal)
    assert occurrence_prefix == inherited


def token(node: str, activation: str, ordinal: int) -> PathToken:
    return PathToken(node, activation, ordinal, make_event_id(activation, node, ordinal))


def event(
    *,
    source: str,
    target: str,
    group: str,
    slot: str,
    payload: dict,
    path_prefix=(),
    activation="upstream",
    ordinal=0,
    predecessor=None,
    lane="lane",
    order_event=None,
) -> DataEvent:
    event_id = make_event_id(activation, source, ordinal)
    path = tuple(path_prefix) + (PathToken(source, activation, ordinal, event_id),)
    route = f"{source}->{target}/{group}/{slot}"
    delivery = make_delivery_id(event_id, route, target, group, slot, 0)
    return DataEvent(
        request=REQUEST,
        event_id=event_id,
        delivery_id=delivery,
        activation_id=activation,
        source_node=source,
        target_node=target,
        route_id=route,
        group_id=group,
        slot_id=slot,
        path=path,
        payload=payload,
        order_lane_id=lane,
        predecessor_delivery_id=predecessor,
        order_event_id=order_event or event_id,
    )


def test_shared_runtime_fence_is_request_scoped():
    asyncio.run(_shared_runtime_fence_is_request_scoped())


async def _shared_runtime_fence_is_request_scoped():
    """Cancelling A must not settle B's pending predecessor chain."""

    start = gc()
    source = interface("shared_source", [dep(ROOT, "request", "request")])
    target = interface(
        "shared_target", [dep(n("shared_source"), "x", "x")], slb=True
    )
    plan = compile_graph(graph(start, source, target))
    group = plan.group_plan(n("shared_target"), "input_0")
    slot = group.slots[0].slot_id
    request_a = RequestKey("session", "shared-a")
    request_b = RequestKey("session", "shared-b")

    predecessor = dataclasses.replace(
        event(
            source=n("shared_source"),
            target=n("shared_target"),
            group="input_0",
            slot=slot,
            payload={"x": "first"},
            activation="b-first",
        ),
        request=request_b,
    )
    successor = dataclasses.replace(
        event(
            source=n("shared_source"),
            target=n("shared_target"),
            group="input_0",
            slot=slot,
            payload={"x": "second"},
            activation="b-second",
            predecessor=predecessor.delivery_id,
        ),
        request=request_b,
    )
    runtime = NodeRuntime(plan, n("shared_target"))
    try:
        assert await runtime.handle(successor) == ()
        assert runtime.predecessors.pending_values() == (successor,)

        await runtime.fence_request(
            request_a, ActivationOutcome.CANCELLED, "cancel A"
        )
        assert runtime.predecessors.pending_values() == (successor,)

        actions = await runtime.handle(predecessor)
        assert len(actions) == 1
        released = await runtime.complete_activation(
            actions[0].activation_id, ActivationOutcome.DONE
        )
        assert len(released) == 1
        assert released[0].request == request_b
    finally:
        await runtime.close()


def test_shared_runtime_fence_tombstone_can_be_released():
    asyncio.run(_shared_runtime_fence_tombstone_can_be_released())


async def _shared_runtime_fence_tombstone_can_be_released():
    start = gc()
    target = interface("reusable", [dep(ROOT, "request", "request")])
    plan = compile_graph(graph(start, target))
    runtime = NodeRuntime(plan, n("reusable"))
    request = RequestKey("session", "reusable")
    try:
        group = plan.group_plan(n("reusable"), "input_0")
        incoming = dataclasses.replace(
            event(
                source=ROOT,
                target=n("reusable"),
                group="input_0",
                slot=group.slots[0].slot_id,
                payload={"request": "value"},
            ),
            request=request,
        )
        actions = await runtime.handle(incoming)
        assert len(actions) == 1
        assert len(runtime.inbox) == 1
        await runtime.fence_request(
            request, ActivationOutcome.CANCELLED, "old generation"
        )
        assert request in runtime._fenced
        assert len(runtime.inbox) == 0
        await runtime.release_request_tombstone(request)
        assert request not in runtime._fenced
    finally:
        await runtime.close()


def test_fenced_activation_completion_is_idempotent_for_its_request():
    async def scenario():
        start = gc()
        target = interface("fenced-completion", [dep(ROOT, "request", "request")])
        plan = compile_graph(graph(start, target))
        runtime = NodeRuntime(plan, n("fenced-completion"))
        request = RequestKey("session", "fenced-completion")
        other_request = RequestKey("session", "other")
        try:
            group = plan.group_plan(n("fenced-completion"), "input_0")
            incoming = dataclasses.replace(
                event(
                    source=ROOT,
                    target=n("fenced-completion"),
                    group="input_0",
                    slot=group.slots[0].slot_id,
                    payload={"request": "value"},
                ),
                request=request,
            )
            actions = await runtime.handle(incoming)
            assert len(actions) == 1
            activation_id = actions[0].activation_id

            await runtime.fence_request(
                request, ActivationOutcome.CANCELLED, "cancelled while running"
            )
            assert await runtime.complete_activation(
                activation_id,
                expected_request=request,
            ) == ()

            with pytest.raises(RuntimeInvariantError, match="unknown running activation"):
                await runtime.complete_activation(
                    activation_id,
                    expected_request=other_request,
                )
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_activation_request_mismatch_does_not_remove_running_activation():
    async def scenario():
        start = gc()
        target = interface("completion-owner", [dep(ROOT, "request", "request")])
        plan = compile_graph(graph(start, target))
        runtime = NodeRuntime(plan, n("completion-owner"))
        request = RequestKey("session", "owner")
        other_request = RequestKey("session", "other")
        try:
            group = plan.group_plan(n("completion-owner"), "input_0")
            incoming = dataclasses.replace(
                event(
                    source=ROOT,
                    target=n("completion-owner"),
                    group="input_0",
                    slot=group.slots[0].slot_id,
                    payload={"request": "value"},
                ),
                request=request,
            )
            actions = await runtime.handle(incoming)
            activation_id = actions[0].activation_id

            with pytest.raises(RuntimeInvariantError, match="belongs to request"):
                await runtime.complete_activation(
                    activation_id,
                    expected_request=other_request,
                )
            assert runtime.running_activations == actions
            await runtime.complete_activation(
                activation_id,
                expected_request=request,
            )
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_shared_runtime_prefix_fan_in_never_stitches_requests():
    asyncio.run(_shared_runtime_prefix_fan_in_never_stitches_requests())


async def _shared_runtime_prefix_fan_in_never_stitches_requests():
    start = gc()
    left = interface("iso_left", [dep(ROOT, "request", "request")])
    right = interface("iso_right", [dep(ROOT, "request", "request")])
    join = interface(
        "iso_join",
        [dep(n("iso_left"), "x", "x"), dep(n("iso_right"), "y", "y")],
    )
    plan = compile_graph(graph(start, left, right, join))
    group = plan.group_plan(n("iso_join"), "input_0")
    slots = {slot.source_node: slot.slot_id for slot in group.slots}
    request_a = RequestKey("fan-in", "a")
    request_b = RequestKey("fan-in", "b")
    root = token(ROOT, "fan-in-root", 0)

    def contribution(request, source, field, value, activation):
        return dataclasses.replace(
            event(
                source=source,
                target=n("iso_join"),
                group="input_0",
                slot=slots[source],
                payload={field: value},
                path_prefix=(root,),
                activation=activation,
            ),
            request=request,
        )

    events = {
        (request_a, "left"): contribution(
            request_a, n("iso_left"), "x", "a-left", "a-left"
        ),
        (request_a, "right"): contribution(
            request_a, n("iso_right"), "y", "a-right", "a-right"
        ),
        (request_b, "left"): contribution(
            request_b, n("iso_left"), "x", "b-left", "b-left"
        ),
        (request_b, "right"): contribution(
            request_b, n("iso_right"), "y", "b-right", "b-right"
        ),
    }
    runtime = NodeRuntime(plan, n("iso_join"))
    try:
        # Deliberately interleave opposite halves. Neither request may borrow
        # the other request's contribution to become ready.
        assert await runtime.handle(events[(request_a, "left")]) == ()
        assert await runtime.handle(events[(request_b, "right")]) == ()
        assert await runtime.handle(events[(request_b, "left")]) == ()
        assert await runtime.handle(events[(request_a, "right")]) == ()

        # Lease closure is intentionally outside this test. Inspect the
        # collecting buckets directly so the assertion is only about the
        # invariant under test: a shared runtime must partition fan-in state
        # by RequestKey even when arrivals are maximally interleaved.
        fields_by_request = {}
        for key, bucket in runtime.prefix_buckets.buckets.items():
            merged = {}
            for record in bucket.store.records():
                merged.update(record.fields)
            fields_by_request[key.request] = merged
        assert fields_by_request == {
            request_a: {"x": "a-left", "y": "a-right"},
            request_b: {"x": "b-left", "y": "b-right"},
        }
    finally:
        await runtime.close()


def test_direct_partial_frames_never_stitch():
    asyncio.run(_direct_partial_frames_never_stitch())


async def _direct_partial_frames_never_stitch():
    start = gc()
    source = interface("source", [dep(ROOT, "request", "request")])
    target = interface(
        "target",
        [dep(n("source"), "x", "x"), dep(n("source"), "y", "y")],
    )
    plan = compile_graph(graph(start, source, target))
    group = plan.group_plan(n("target"), "input_0")
    slot = group.slots[0].slot_id
    runtime = NodeRuntime(plan, n("target"))
    try:
        first = await runtime.handle(event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 1}, ordinal=0))
        second = await runtime.handle(event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"y": 2}, ordinal=1))
        assert len(first) == len(second) == 1
        assert all(isinstance(item, GroupSkipped) for item in first + second)
        assert runtime.running_activations == ()
    finally:
        await runtime.close()


def test_prefix_bucket_waits_all_root_leases_and_preserves_repeated_values():
    asyncio.run(_prefix_bucket_waits_all_root_leases_and_preserves_repeated_values())


async def _prefix_bucket_waits_all_root_leases_and_preserves_repeated_values():
    start = gc()
    left = interface("left", [dep(ROOT, "request", "request")])
    right = interface("right", [dep(ROOT, "request", "request")])
    join = interface("join", [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")])
    plan = compile_graph(graph(start, left, right, join))
    group = plan.group_plan(n("join"), "input_0")
    slots = {slot.source_node: slot.slot_id for slot in group.slots}
    root = token(ROOT, "root-activation", 0)
    left0 = event(source=n("left"), target=n("join"), group="input_0", slot=slots[n("left")], payload={"x": 1}, path_prefix=(root,), activation="left-activation", ordinal=0)
    left1 = event(source=n("left"), target=n("join"), group="input_0", slot=slots[n("left")], payload={"x": 2}, path_prefix=(root,), activation="left-activation", ordinal=1, predecessor=left0.delivery_id)
    right0 = event(source=n("right"), target=n("join"), group="input_0", slot=slots[n("right")], payload={"y": 3}, path_prefix=(root,), activation="right-activation", ordinal=0, lane="right-lane")
    runtime = NodeRuntime(plan, n("join"))
    try:
        # Network reverses left1/left0; explicit predecessor restores commit order.
        assert await runtime.handle(left1) == ()
        assert runtime.retains_request_data(REQUEST)
        assert await runtime.handle(left0) == ()
        assert await runtime.handle(right0) == ()
        scope = group.join_scope.sink_port.key
        occurrence = make_occurrence_id(scope, (root,))
        left_slot = slots[n("left")]
        right_slot = slots[n("right")]
        left_seal = make_lease_seal(request=REQUEST, scope_id=scope, occurrence_key=occurrence, slot_id=left_slot, lease_id=make_lease_id(REQUEST, scope, occurrence, left_slot, "root"), child_ids=(), outcome=LeaseOutcome.SUCCESS)
        right_seal = make_lease_seal(request=REQUEST, scope_id=scope, occurrence_key=occurrence, slot_id=right_slot, lease_id=make_lease_id(REQUEST, scope, occurrence, right_slot, "root"), child_ids=(), outcome=LeaseOutcome.SUCCESS)
        assert await runtime.handle(right_seal) == ()
        actions = await runtime.handle(left_seal)
        assert len(actions) == 1 and isinstance(actions[0], ActivationRequest)
        action = actions[0]
        assert action.payload == {"x": [1, 2], "y": 3}
        assert action.base_path == (root,)
        await runtime.complete_activation(action.activation_id)
        assert not runtime.retains_request_data(REQUEST)
    finally:
        await runtime.close()


def test_slb_waits_for_activation_settlement_not_network_arrival():
    asyncio.run(_slb_waits_for_activation_settlement_not_network_arrival())


async def _slb_waits_for_activation_settlement_not_network_arrival():
    start = gc()
    source = interface("source", [dep(ROOT, "request", "request")])
    target = interface("target", [dep(n("source"), "x", "x")], slb=True)
    plan = compile_graph(graph(start, source, target))
    slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
    first = event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 0}, ordinal=0)
    second = event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 1}, ordinal=1, predecessor=first.delivery_id)
    runtime = NodeRuntime(plan, n("target"))
    try:
        assert await runtime.handle(second) == ()
        actions = await runtime.handle(first)
        assert len(actions) == 1 and actions[0].payload == {"x": 0}
        released = await runtime.complete_activation(actions[0].activation_id)
        assert len(released) == 1 and released[0].payload == {"x": 1}
        await runtime.complete_activation(released[0].activation_id)
    finally:
        await runtime.close()


def test_abc_is_cross_occurrence_one_shot_and_lcp_can_be_empty():
    asyncio.run(_abc_is_cross_occurrence_one_shot_and_lcp_can_be_empty())


async def _abc_is_cross_occurrence_one_shot_and_lcp_can_be_empty():
    start = gc()
    left = interface("left", [dep(ROOT, "request", "request")])
    right = interface("right", [dep(ROOT, "request", "request")])
    merge = interface(
        "merge",
        [dep(n("left"), "x", "x")],
        [dep(n("right"), "y", "y")],
        abc={"x": 2, "y": 1},
        slb=True,
    )
    plan = compile_graph(graph(start, left, right, merge))
    abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
    slots = {(slot.source_node, slot.source_group): slot.slot_id for slot in abc.slots}
    runtime = NodeRuntime(plan, n("merge"))
    try:
        x0 = event(source=n("left"), target=n("merge"), group=ABC_MERGE_GROUP, slot=slots[(n("left"), "input_0")], payload={"x": 0}, path_prefix=(token("root-a", "ra", 0),), activation="lx0", lane="x0-lane", order_event="x0-order", predecessor="x0-predecessor")
        x1 = event(source=n("left"), target=n("merge"), group=ABC_MERGE_GROUP, slot=slots[(n("left"), "input_0")], payload={"x": 1}, path_prefix=(token("root-a", "ra", 1),), activation="lx1", lane="x1-lane", order_event="x1-order", predecessor="x1-predecessor")
        y0 = event(source=n("right"), target=n("merge"), group=ABC_MERGE_GROUP, slot=slots[(n("right"), "input_1")], payload={"y": 2}, path_prefix=(token("root-b", "rb", 0),), activation="ry0", lane="y0-lane", order_event="y0-order", predecessor="y0-predecessor")
        assert await runtime.handle(x0) == ()
        assert runtime.retains_request_data(REQUEST)
        assert await runtime.handle(y0) == ()
        actions = await runtime.handle(x1)
        assert len(actions) == 1
        assert actions[0].payload["x"] == [0, 1]
        assert actions[0].payload["y"] == 2
        assert actions[0].base_path == ()
        assert actions[0].order_lane_id is None
        assert actions[0].order_event_id is None
        assert actions[0].predecessor_delivery_id is None
        assert len(runtime.activation_gates) == 0
        extra = event(source=n("right"), target=n("merge"), group=ABC_MERGE_GROUP, slot=slots[(n("right"), "input_1")], payload={"y": 99}, path_prefix=(token("root-c", "rc", 0),), activation="ry1", lane="r2")
        assert await runtime.handle(extra) == ()
        await runtime.complete_activation(actions[0].activation_id)
        assert not runtime.retains_request_data(REQUEST)
    finally:
        await runtime.close()


def test_abc_descendant_trigger_waits_for_selected_ancestor_companions():
    async def scenario():
        start = gc()
        parse = interface("parse", [dep(ROOT, "request", "request")])
        encode = interface("encode", [dep(n("parse"), "audio", "audio")])
        merge = interface(
            "merge",
            [dep(n("encode"), "emb", "emb"), dep(n("parse"), "meta", "meta")],
            abc={"emb": 2},
        )
        plan = compile_graph(graph(start, parse, encode, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_node: slot.slot_id for slot in abc.slots}
        root = token(ROOT, "root", 0)
        parse0 = token(n("parse"), "parse", 0)
        parse1 = token(n("parse"), "parse", 1)
        unrelated_parse = token(n("parse"), "parse", 2)
        emb0 = event(
            source=n("encode"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("encode")], payload={"emb": "e0"},
            path_prefix=(root, parse0), activation="encode-0",
        )
        emb1 = event(
            source=n("encode"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("encode")], payload={"emb": "e1"},
            path_prefix=(root, parse1), activation="encode-1",
        )
        emb2 = event(
            source=n("encode"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("encode")], payload={"emb": "not-selected"},
            path_prefix=(root, unrelated_parse), activation="encode-2",
        )
        meta0 = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"meta": "m0"},
            path_prefix=(root,), activation="parse", ordinal=0,
        )
        meta1 = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"meta": "m1"},
            path_prefix=(root,), activation="parse", ordinal=1,
        )
        unrelated = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"meta": "wrong"},
            path_prefix=(root,), activation="parse", ordinal=2,
        )
        assert unrelated.path[-1] == unrelated_parse
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(emb1) == ()
            assert await runtime.handle(emb0) == ()
            assert await runtime.handle(emb2) == ()
            assert await runtime.handle(unrelated) == ()
            assert await runtime.handle(meta1) == ()
            actions = await runtime.handle(meta0)
            assert len(actions) == 1
            assert actions[0].payload == [
                {"emb": ["e0", "e1"], "meta": ["m0", "m1"]}
            ]
            assert emb2 not in actions[0].contributing_events
            assert unrelated not in actions[0].contributing_events
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_companion_before_trigger_fires_and_folds_to_ancestor_path():
    async def scenario():
        start = gc()
        parse = interface("parse", [dep(ROOT, "request", "request")])
        encode = interface("encode", [dep(n("parse"), "audio", "audio")])
        merge = interface(
            "merge",
            [dep(n("encode"), "emb", "emb"), dep(n("parse"), "meta", "meta")],
            abc={"emb": 1},
        )
        plan = compile_graph(graph(start, parse, encode, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_node: slot.slot_id for slot in abc.slots}
        root = token(ROOT, "root", 0)
        parse_token = token(n("parse"), "parse", 0)
        companion = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"meta": "m0"},
            path_prefix=(root,), activation="parse",
        )
        trigger = event(
            source=n("encode"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("encode")], payload={"emb": "e0"},
            path_prefix=(root, parse_token), activation="encode",
        )
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(companion) == ()
            actions = await runtime.handle(trigger)
            assert len(actions) == 1
            assert actions[0].payload == [{"emb": ["e0"], "meta": ["m0"]}]
            assert actions[0].base_path == (root, parse_token)
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_incomparable_companion_does_not_complete_selected_trigger():
    async def scenario():
        start = gc()
        parse = interface("parse", [dep(ROOT, "request", "request")])
        embedding = interface("embedding", [dep(n("parse"), "ids", "ids")])
        merge = interface(
            "merge",
            [dep(n("parse"), "ids", "ids"), dep(n("embedding"), "emb", "emb")],
            abc={"ids": 1},
        )
        plan = compile_graph(graph(start, parse, embedding, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_node: slot.slot_id for slot in abc.slots}
        root0 = token(ROOT, "root-0", 0)
        root1 = token(ROOT, "root-1", 0)
        parse0 = token(n("parse"), "parse-0", 0)
        parse1 = token(n("parse"), "parse-1", 0)
        trigger = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"ids": [1]},
            path_prefix=(root0,), activation="parse-0",
        )
        incomparable = event(
            source=n("embedding"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("embedding")], payload={"emb": "wrong"},
            path_prefix=(root1, parse1), activation="embedding-1",
        )
        assert trigger.path[-1] == parse0
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(trigger) == ()
            assert await runtime.handle(incomparable) == ()
            assert runtime.running_activations == ()
            assert runtime.abc_buckets._buckets
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_ancestor_trigger_waits_for_related_descendant_companion():
    async def scenario():
        start = gc()
        parse = interface("parse", [dep(ROOT, "request", "request")])
        embedding = interface("embedding", [dep(n("parse"), "ids", "ids")])
        merge = interface(
            "merge",
            [dep(n("parse"), "ids", "ids"), dep(n("embedding"), "emb", "emb")],
            abc={"ids": 1},
        )
        plan = compile_graph(graph(start, parse, embedding, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_node: slot.slot_id for slot in abc.slots}
        root = token(ROOT, "root", 0)
        parse0 = token(n("parse"), "parse", 0)
        parse1 = token(n("parse"), "parse", 1)
        trigger = event(
            source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("parse")], payload={"ids": [1, 2]},
            path_prefix=(root,), activation="parse", ordinal=0,
        )
        unrelated = event(
            source=n("embedding"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("embedding")], payload={"emb": "wrong"},
            path_prefix=(root, parse1), activation="embedding-1",
        )
        related = event(
            source=n("embedding"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots[n("embedding")], payload={"emb": "right"},
            path_prefix=(root, parse0), activation="embedding-0",
        )
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(trigger) == ()
            assert await runtime.handle(unrelated) == ()
            actions = await runtime.handle(related)
            assert len(actions) == 1
            assert actions[0].payload == [{"ids": [[1, 2]], "emb": ["right"]}]
            assert unrelated not in actions[0].contributing_events
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_zero_threshold_facet_does_not_wait_for_trigger_or_companion():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        merge = interface(
            "merge",
            [dep(n("source"), "optional", "optional"), dep(n("source"), "meta", "meta")],
            [dep(n("source"), "ready", "ready")],
            abc={"optional": 0, "ready": 1},
        )
        plan = compile_graph(graph(start, source, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_group: slot.slot_id for slot in abc.slots}
        runtime = NodeRuntime(plan, n("merge"))
        try:
            actions = await runtime.handle(event(
                source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots["input_1"], payload={"ready": True},
            ))
            assert len(actions) == 1
            assert actions[0].payload == [{"ready": [True]}]
            late = event(
                source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots["input_0"], payload={"optional": "late", "meta": "late"},
                activation="late",
            )
            assert await runtime.handle(late) == ()
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_facet_without_trigger_adds_no_readiness_check():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        merge = interface(
            "merge",
            [dep(n("source"), "ready", "ready")],
            [dep(n("source"), "unmarked", "unmarked")],
            abc={"ready": 1},
        )
        plan = compile_graph(graph(start, source, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        assert abc.count_thresholds == {"ready": 1}
        facets = {facet.group_id: facet for facet in abc.abc_facets}
        assert facets["input_1"].trigger_fields == frozenset()
        slots = {slot.source_group: slot.slot_id for slot in abc.slots}
        runtime = NodeRuntime(plan, n("merge"))
        try:
            actions = await runtime.handle(event(
                source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots["input_0"], payload={"ready": True},
            ))
            assert len(actions) == 1
            assert actions[0].payload == [{"ready": [True]}]
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_sums_dynamic_threshold_list_and_keeps_duplicate_trigger_facets():
    async def scenario():
        start = gc()
        parse = interface("parse", [dep(ROOT, "request", "request")])
        audio = interface("audio", [dep(ROOT, "request", "request")])
        image = interface("image", [dep(ROOT, "request", "request")])
        audio_count = dep(n("parse"), "audio_count", "audio_count")
        image_count = dep(n("parse"), "image_count", "image_count")
        merge = interface(
            "merge",
            [
                dep(n("audio"), "emb", "modality_emb"),
                dep(n("audio"), "offset", "modality_offset"),
            ],
            [
                dep(n("image"), "emb", "modality_emb"),
                dep(n("image"), "offset", "modality_offset"),
            ],
            [dep(n("parse"), "full", "full"), audio_count, image_count],
            abc={"modality_emb": [audio_count, image_count], "full": 1},
        )
        plan = compile_graph(graph(start, parse, audio, image, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        assert abc.count_thresholds == {
            "modality_emb": ("audio_count", "image_count"),
            "full": 1,
        }
        slots = {
            (slot.source_node, slot.source_group): slot.slot_id
            for slot in abc.slots
        }
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(event(
                source=n("parse"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots[(n("parse"), "input_2")],
                payload={"full": [1, 2], "audio_count": 1, "image_count": 1},
            )) == ()
            assert await runtime.handle(event(
                source=n("image"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots[(n("image"), "input_1")],
                payload={"modality_emb": "image", "modality_offset": 20},
            )) == ()
            actions = await runtime.handle(event(
                source=n("audio"), target=n("merge"), group=ABC_MERGE_GROUP,
                slot=slots[(n("audio"), "input_0")],
                payload={"modality_emb": "audio", "modality_offset": 10},
            ))
            assert len(actions) == 1
            assert actions[0].payload == [
                {"modality_emb": ["audio"], "modality_offset": [10]},
                {"modality_emb": ["image"], "modality_offset": [20]},
                {"full": [[1, 2]], "audio_count": [1], "image_count": [1]},
            ]
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_slb_prefix_join_uses_anchor_order_not_mixed_physical_metadata():
    async def scenario():
        start = gc()
        left = interface("left", [dep(ROOT, "request", "request")])
        right = interface("right", [dep(ROOT, "request", "request")])
        join = interface(
            "join",
            [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")],
            slb=True,
        )
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("join"), "input_0")
        slots = {slot.source_node: slot.slot_id for slot in group.slots}
        root = token(ROOT, "root-activation", 0)
        runtime = NodeRuntime(plan, n("join"))
        try:
            def logical(item):
                slot = group.slot(item.slot_id)
                return dataclasses.replace(item, framework_meta={
                    "order_memberships": ({
                        "scope_id": group.port.key,
                        "slot_id": item.slot_id,
                        "sink_node": group.port.node_key,
                        "target_slice": tuple(sorted(slot.target_slice)),
                        "lane_id": group.order_lane_id,
                        "order_event_id": root.event_id,
                        "predecessor_order_event_id": None,
                        "expected_groups": group.order_expected_groups,
                    },),
                })

            await runtime.handle(logical(event(
                source=n("left"), target=n("join"), group="input_0",
                slot=slots[n("left")], payload={"x": 1}, path_prefix=(root,),
                activation="left", lane="left-lane", order_event="left-order",
            )))
            await runtime.handle(logical(event(
                source=n("right"), target=n("join"), group="input_0",
                slot=slots[n("right")], payload={"y": 2}, path_prefix=(root,),
                activation="right", lane="right-lane", order_event="right-order",
            )))
            scope = group.join_scope.sink_port.key
            occurrence = make_occurrence_id(scope, (root,))
            seals = []
            for source in (n("left"), n("right")):
                slot = slots[source]
                seals.append(make_lease_seal(
                    request=REQUEST,
                    scope_id=scope,
                    occurrence_key=occurrence,
                    slot_id=slot,
                    lease_id=make_lease_id(REQUEST, scope, occurrence, slot, "root"),
                    child_ids=(),
                    outcome=LeaseOutcome.SUCCESS,
                ))
            assert await runtime.handle(seals[0]) == ()
            actions = await runtime.handle(seals[1])
            assert len(actions) == 1
            assert actions[0].payload == {"x": 1, "y": 2}
            assert actions[0].order_lane_id == group.order_lane_id
            assert actions[0].order_event_id == root.event_id
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_slb_prefix_later_anchor_waits_for_prior_logical_occurrence_settlement():
    async def scenario():
        start = gc()
        left = interface("left", [dep(ROOT, "request", "request")])
        right = interface("right", [dep(ROOT, "request", "request")])
        join = interface(
            "join",
            [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")],
            slb=True,
        )
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("join"), "input_0")
        slots = {slot.source_node: slot.slot_id for slot in group.slots}
        roots = [token(ROOT, "root", ordinal) for ordinal in (0, 1)]
        runtime = NodeRuntime(plan, n("join"))

        def contribution(root, source, field, value, predecessor):
            item = event(
                source=source,
                target=n("join"),
                group="input_0",
                slot=slots[source],
                payload={field: value},
                path_prefix=(root,),
                activation=f"{source}-{root.yield_ordinal}",
                lane=f"physical-{source}",
            )
            slot = group.slot(item.slot_id)
            return dataclasses.replace(item, framework_meta={
                "order_memberships": ({
                    "scope_id": group.port.key,
                    "slot_id": item.slot_id,
                    "sink_node": group.port.node_key,
                    "target_slice": tuple(sorted(slot.target_slice)),
                    "lane_id": group.order_lane_id,
                    "order_event_id": root.event_id,
                    "predecessor_order_event_id": predecessor,
                    "expected_groups": group.order_expected_groups,
                },),
            })

        async def close_occurrence(root):
            scope = group.join_scope.sink_port.key
            occurrence = make_occurrence_id(scope, (root,))
            actions = []
            for source in (n("left"), n("right")):
                slot = slots[source]
                actions.extend(await runtime.handle(make_lease_seal(
                    request=REQUEST,
                    scope_id=scope,
                    occurrence_key=occurrence,
                    slot_id=slot,
                    lease_id=make_lease_id(REQUEST, scope, occurrence, slot, "root"),
                    child_ids=(),
                    outcome=LeaseOutcome.SUCCESS,
                )))
            return actions

        try:
            for item in (
                contribution(roots[1], n("left"), "x", 1, roots[0].event_id),
                contribution(roots[1], n("right"), "y", 11, roots[0].event_id),
            ):
                assert await runtime.handle(item) == ()
            assert await close_occurrence(roots[1]) == []

            for item in (
                contribution(roots[0], n("left"), "x", 0, None),
                contribution(roots[0], n("right"), "y", 10, None),
            ):
                assert await runtime.handle(item) == ()
            first = await close_occurrence(roots[0])
            assert len(first) == 1 and first[0].payload == {"x": 0, "y": 10}
            released = await runtime.complete_activation(first[0].activation_id)
            assert len(released) == 1
            assert released[0].payload == {"x": 1, "y": 11}
            await runtime.complete_activation(released[0].activation_id)
            assert len(runtime.activation_gates) == 0
            assert len(runtime.order_barrier) == 0
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_nested_child_lease_prevents_early_outer_bucket_close():
    asyncio.run(_nested_child_lease_prevents_early_outer_bucket_close())


def test_prefix_delivery_derives_occurrence_only_once(monkeypatch):
    async def scenario():
        start = gc()
        left = interface("single_key_left", [dep(ROOT, "request", "request")])
        right = interface("single_key_right", [dep(ROOT, "request", "request")])
        join = interface(
            "single_key_join",
            [
                dep(n("single_key_left"), "x", "x"),
                dep(n("single_key_right"), "y", "y"),
            ],
        )
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("single_key_join"), "input_0")
        slots = {slot.source_node: slot.slot_id for slot in group.slots}
        root_token = token(ROOT, "single-key-root", 0)
        item = event(
            source=n("single_key_left"),
            target=n("single_key_join"),
            group="input_0",
            slot=slots[n("single_key_left")],
            payload={"x": 1},
            path_prefix=(root_token,),
            activation="single-key-left",
        )

        calls = 0
        original = buckets_module.make_occurrence_id

        def counted(*parts):
            nonlocal calls
            calls += 1
            return original(*parts)

        monkeypatch.setattr(buckets_module, "make_occurrence_id", counted)
        runtime = NodeRuntime(plan, n("single_key_join"))
        try:
            assert await runtime.handle(item) == ()
            assert calls == 1
        finally:
            await runtime.close()

    asyncio.run(scenario())


async def _nested_child_lease_prevents_early_outer_bucket_close():
    start = gc()
    left = interface("left", [dep(ROOT, "request", "request")])
    right = interface("right", [dep(ROOT, "request", "request")])
    join = interface("join", [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")])
    plan = compile_graph(graph(start, left, right, join))
    group = plan.group_plan(n("join"), "input_0")
    slots = {slot.source_node: slot.slot_id for slot in group.slots}
    root_token = token(ROOT, "root", 0)
    left_event = event(source=n("left"), target=n("join"), group="input_0", slot=slots[n("left")], payload={"x": 1}, path_prefix=(root_token,), activation="left")
    right_event = event(source=n("right"), target=n("join"), group="input_0", slot=slots[n("right")], payload={"y": 2}, path_prefix=(root_token,), activation="right", lane="right")
    scope = group.join_scope.sink_port.key
    occurrence = make_occurrence_id(scope, (root_token,))
    left_root = make_lease_id(REQUEST, scope, occurrence, slots[n("left")], "root")
    right_root = make_lease_id(REQUEST, scope, occurrence, slots[n("right")], "root")
    runtime = NodeRuntime(plan, n("join"))
    try:
        await runtime.handle(left_event)
        await runtime.handle(right_event)
        await runtime.handle(make_lease_seal(request=REQUEST, scope_id=scope, occurrence_key=occurrence, slot_id=slots[n("left")], lease_id=left_root, child_ids=("inner-h",), outcome=LeaseOutcome.SUCCESS))
        await runtime.handle(make_lease_seal(request=REQUEST, scope_id=scope, occurrence_key=occurrence, slot_id=slots[n("right")], lease_id=right_root, child_ids=(), outcome=LeaseOutcome.SUCCESS))
        # The parent seal is self-contained, so a child seal can complete the
        # exact causal subtree without a separate DECLARE transport message.
        actions = await runtime.handle(make_lease_seal(request=REQUEST, scope_id=scope, occurrence_key=occurrence, slot_id=slots[n("left")], lease_id="inner-h", child_ids=(), outcome=LeaseOutcome.SUCCESS))
        assert len(actions) == 1 and actions[0].payload == {"x": 1, "y": 2}
        await runtime.complete_activation(actions[0].activation_id)
    finally:
        await runtime.close()


def test_dedup_exact_retry_is_noop_and_conflicting_payload_fails():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        target = interface("target", [dep(n("source"), "x", "x")])
        plan = compile_graph(graph(start, source, target))
        slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
        item = event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 1})
        runtime = NodeRuntime(plan, n("target"))
        try:
            actions = await runtime.handle(item)
            assert len(actions) == 1
            assert await runtime.handle(item) == ()
            with pytest.raises(ProtocolInvariantError, match="conflicting content"):
                await runtime.handle(dataclasses.replace(item, payload={"x": 999}))
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_identity_dedup_keeps_allocation_object_without_content_scan():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        target = interface("target", [dep(n("source"), "x", "x")])
        plan = compile_graph(graph(start, source, target))
        slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
        transport = InMemoryTransport(adapters=(_AllocationInfoAdapter(),))
        runtime = NodeRuntime(
            plan,
            n("target"),
            fingerprint=transport.semantic_fingerprint,
        )
        allocation = AllocationInfo("first", 0, 4, torch.float16, (2,))
        item = event(
            source=n("source"),
            target=n("target"),
            group="input_0",
            slot=slot,
            payload={"x": allocation},
        )
        try:
            actions = await runtime.handle(item)
            assert len(actions) == 1
            assert isinstance(actions[0], ActivationRequest)
            assert actions[0].payload["x"] is allocation

            assert await runtime.handle(item) == ()

            conflicting = dataclasses.replace(
                item,
                payload={
                    "x": AllocationInfo(
                        "conflicting",
                        0,
                        4,
                        torch.float16,
                        (2,),
                    )
                },
            )
            assert await runtime.handle(conflicting) == ()
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_same_logical_event_across_group_facets_keeps_all_selected_fields():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        merge = interface(
            "merge",
            [dep(n("source"), "x", "x")],
            [dep(n("source"), "y", "y")],
            abc={"x": 1, "y": 1},
        )
        plan = compile_graph(graph(start, source, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_group: slot.slot_id for slot in abc.slots}
        first = event(
            source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots["input_0"], payload={"x": 1}, activation="same-event",
        )
        second = event(
            source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots["input_1"], payload={"y": 2}, activation="same-event",
        )
        assert first.event_id == second.event_id
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(first) == ()
            actions = await runtime.handle(second)
            assert len(actions) == 1
            assert actions[0].payload == [{"x": [1]}, {"y": [2]}]
            assert len(actions[0].contributing_events) == 1
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_abc_ignored_business_lease_facets_emit_exact_closure_actions():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        merge = interface(
            "merge",
            [dep(n("source"), "x", "x")],
            [dep(n("source"), "y", "y")],
            abc={"x": 1, "y": 1},
        )
        plan = compile_graph(graph(start, source, merge))
        abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
        slots = {slot.source_group: slot.slot_id for slot in abc.slots}
        membership = ({"lease_id": "child"},)
        first = event(
            source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots["input_0"], payload={"x": 1}, activation="same-event",
        )
        trigger_ignored = dataclasses.replace(event(
            source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots["input_1"], payload={"y": 2}, activation="same-event",
        ), framework_meta={"lease_memberships": membership})
        late = dataclasses.replace(event(
            source=n("source"), target=n("merge"), group=ABC_MERGE_GROUP,
            slot=slots["input_1"], payload={"y": 3}, activation="late",
        ), framework_meta={"lease_memberships": membership})
        runtime = NodeRuntime(plan, n("merge"))
        try:
            assert await runtime.handle(first) == ()
            actions = await runtime.handle(trigger_ignored)
            assert len(actions) == 2
            assert isinstance(actions[0], ActivationRequest)
            assert isinstance(actions[1], GroupSkipped)
            assert actions[1].source_events == (trigger_ignored,)
            late_actions = await runtime.handle(late)
            assert len(late_actions) == 1
            assert isinstance(late_actions[0], GroupSkipped)
            assert late_actions[0].source_events == (late,)
            assert await runtime.handle(late) == ()
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_direct_failed_settlement_emits_business_lease_closure_exactly_once():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        target = interface("target", [dep(n("source"), "x", "x")])
        plan = compile_graph(graph(start, source, target))
        slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
        item = event(
            source=n("source"), target=n("target"), group="input_0",
            slot=slot, payload={"x": 1},
        )
        settlement = DeliverySettlement(
            request=item.request,
            event_id=item.event_id,
            delivery_id=item.delivery_id,
            activation_id=item.activation_id,
            source_node=item.source_node,
            target_node=item.target_node,
            route_id=item.route_id,
            group_id=item.group_id,
            slot_id=item.slot_id,
            path=item.path,
            outcome=DeliveryOutcome.FAILED,
            order_lane_id=item.order_lane_id,
            predecessor_delivery_id=item.predecessor_delivery_id,
            order_event_id=item.order_event_id,
            lease_id="child",
            reason="upstream failed",
        )
        runtime = NodeRuntime(plan, n("target"))
        try:
            actions = await runtime.handle(settlement)
            assert len(actions) == 1
            assert isinstance(actions[0], GroupSkipped)
            assert actions[0].source_events == (settlement,)
            assert actions[0].lease_ids == ("child",)
            assert await runtime.handle(settlement) == ()
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_owner_loop_threadsafe_inbox_never_mutates_reducer_from_foreign_thread():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        target = interface("target", [dep(n("source"), "x", "x")])
        plan = compile_graph(graph(start, source, target))
        slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
        item = event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 1})
        runtime = NodeRuntime(plan, n("target"))
        await runtime.start()
        try:
            future = await asyncio.to_thread(runtime.submit_threadsafe, item)
            actions = await asyncio.to_thread(future.result, 1.0)
            assert len(actions) == 1 and actions[0].payload == {"x": 1}
            await runtime.complete_activation(actions[0].activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_two_root_occurrences_never_share_prefix_bucket_contributions():
    async def scenario():
        start = gc()
        left = interface("left", [dep(ROOT, "request", "request")])
        right = interface("right", [dep(ROOT, "request", "request")])
        join = interface("join", [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")])
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("join"), "input_0")
        slots = {slot.source_node: slot.slot_id for slot in group.slots}
        roots = [token(ROOT, "root", ordinal) for ordinal in (0, 1)]
        runtime = NodeRuntime(plan, n("join"))
        try:
            # Deliberately interleave occurrences and providers.
            for root, source, field, value, lane in (
                (roots[1], n("right"), "y", 11, "r1"),
                (roots[0], n("left"), "x", 0, "l0"),
                (roots[1], n("left"), "x", 1, "l1"),
                (roots[0], n("right"), "y", 10, "r0"),
            ):
                await runtime.handle(event(
                    source=source, target=n("join"), group="input_0",
                    slot=slots[source], payload={field: value}, path_prefix=(root,),
                    activation=f"{source}-{value}", lane=lane,
                ))
            actions = []
            scope = group.join_scope.sink_port.key
            for root in reversed(roots):
                occurrence = make_occurrence_id(scope, (root,))
                for source in (n("left"), n("right")):
                    slot = slots[source]
                    actions.extend(await runtime.handle(make_lease_seal(
                        request=REQUEST, scope_id=scope, occurrence_key=occurrence,
                        slot_id=slot,
                        lease_id=make_lease_id(REQUEST, scope, occurrence, slot, "root"),
                        child_ids=(), outcome=LeaseOutcome.SUCCESS,
                    )))
            assert {tuple(sorted(action.payload.items())) for action in actions} == {
                (("x", 0), ("y", 10)),
                (("x", 1), ("y", 11)),
            }
            for action in actions:
                await runtime.complete_activation(action.activation_id)
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_no_payload_settlement_cannot_jump_over_prefix_predecessor():
    async def scenario():
        start = gc()
        left = interface("left", [dep(ROOT, "request", "request")])
        right = interface("right", [dep(ROOT, "request", "request")])
        join = interface("join", [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")])
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("join"), "input_0")
        slot = next(slot.slot_id for slot in group.slots if slot.source_node == n("left"))
        root = token(ROOT, "root", 0)
        first = event(
            source=n("left"), target=n("join"), group="input_0", slot=slot,
            payload={"x": 1}, path_prefix=(root,), activation="left", ordinal=0,
        )
        second_data = event(
            source=n("left"), target=n("join"), group="input_0", slot=slot,
            payload={"ignored": 2}, path_prefix=(root,), activation="left", ordinal=1,
            predecessor=first.delivery_id,
        )
        skipped = DeliverySettlement(
            request=second_data.request,
            event_id=second_data.event_id,
            delivery_id=second_data.delivery_id,
            activation_id=second_data.activation_id,
            source_node=second_data.source_node,
            target_node=second_data.target_node,
            route_id=second_data.route_id,
            group_id=second_data.group_id,
            slot_id=second_data.slot_id,
            path=second_data.path,
            outcome=DeliveryOutcome.SKIPPED,
            order_lane_id=second_data.order_lane_id,
            predecessor_delivery_id=second_data.predecessor_delivery_id,
            order_event_id=second_data.order_event_id,
            reason="field missing",
        )
        runtime = NodeRuntime(plan, n("join"))
        try:
            assert await runtime.handle(skipped) == ()
            assert len(runtime.prefix_buckets.buckets) == 0
            assert await runtime.handle(first) == ()
            assert len(runtime.prefix_buckets.buckets) == 1
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_slb_prefix_settlement_waits_for_contribution_not_activation():
    async def scenario():
        start = gc()
        left = interface("left", [dep(ROOT, "request", "request")])
        right = interface("right", [dep(ROOT, "request", "request")])
        join = interface(
            "join",
            [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")],
            slb=True,
        )
        plan = compile_graph(graph(start, left, right, join))
        group = plan.group_plan(n("join"), "input_0")
        slot = next(
            item.slot_id for item in group.slots if item.source_node == n("left")
        )
        root = token(ROOT, "root", 0)
        first = event(
            source=n("left"), target=n("join"), group="input_0", slot=slot,
            payload={"x": 1}, path_prefix=(root,), activation="left", ordinal=0,
        )
        slot_plan = group.slot(slot)
        membership = {
            "scope_id": group.port.key,
            "slot_id": slot,
            "sink_node": group.port.node_key,
            "target_slice": tuple(sorted(slot_plan.target_slice)),
            "lane_id": group.order_lane_id,
            "order_event_id": root.event_id,
            "predecessor_order_event_id": None,
            "expected_groups": group.order_expected_groups,
        }
        first = dataclasses.replace(
            first, framework_meta={"order_memberships": (membership,)}
        )
        second_data = event(
            source=n("left"), target=n("join"), group="input_0", slot=slot,
            payload={"ignored": 2}, path_prefix=(root,), activation="left", ordinal=1,
            predecessor=first.delivery_id,
        )
        skipped = DeliverySettlement(
            request=second_data.request,
            event_id=second_data.event_id,
            delivery_id=second_data.delivery_id,
            activation_id=second_data.activation_id,
            source_node=second_data.source_node,
            target_node=second_data.target_node,
            route_id=second_data.route_id,
            group_id=second_data.group_id,
            slot_id=second_data.slot_id,
            path=second_data.path,
            outcome=DeliveryOutcome.SKIPPED,
            order_lane_id=second_data.order_lane_id,
            predecessor_delivery_id=second_data.predecessor_delivery_id,
            order_event_id=second_data.order_event_id,
            reason="field missing",
            detail={"order_memberships": (membership,)},
        )
        runtime = NodeRuntime(plan, n("join"))
        try:
            assert await runtime.handle(skipped) == ()
            assert len(runtime.predecessors) == 1

            # A PREFIX_JOIN contribution commits before the bucket can fire.
            # That commit must admit the no-payload successor even on SLB.
            assert await runtime.handle(first) == ()
            assert len(runtime.predecessors) == 0
            assert runtime.predecessors.milestone(skipped.delivery_id).name == "ACTIVATION_SETTLED"
        finally:
            await runtime.close()

    asyncio.run(scenario())


def test_completed_request_cleanup_removes_dedup_and_tombstone_state():
    async def scenario():
        start = gc()
        source = interface("source", [dep(ROOT, "request", "request")])
        target = interface("target", [dep(n("source"), "x", "x")])
        plan = compile_graph(graph(start, source, target))
        slot = plan.group_plan(n("target"), "input_0").slots[0].slot_id
        item = event(source=n("source"), target=n("target"), group="input_0", slot=slot, payload={"x": 1})
        runtime = NodeRuntime(plan, n("target"))
        try:
            actions = await runtime.handle(item)
            await runtime.complete_activation(actions[0].activation_id)
            assert len(runtime.inbox) == 1
            await runtime.discard_request(REQUEST)
            assert len(runtime.inbox) == 0
            assert runtime.running_activations == ()
        finally:
            await runtime.close()

    asyncio.run(scenario())
