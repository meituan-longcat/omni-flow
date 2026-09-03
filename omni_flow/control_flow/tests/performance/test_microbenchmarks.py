from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import tracemalloc
from dataclasses import dataclass

import pytest

from omni_flow.control_flow.graph.compiler import ABC_MERGE_GROUP, compile_graph
from omni_flow.control_flow.protocol import (
    DataEvent,
    DedupInbox,
    PathToken,
    RequestKey,
    longest_common_prefix,
    make_delivery_id,
    make_event_id,
    stable_topological_sort,
)
from omni_flow.control_flow.runtime.buckets import ABCBucketRegistry, PrefixBucketRegistry
from omni_flow.control_flow.transport import Endpoint
from omni_flow.control_flow.runtime import Milestone, PredecessorLedger
from omni_flow.control_flow.transport import MessageFamily, TransportWireCodec
from omni_flow.control_flow.tests.test_runtime_groups import (
    ROOT,
    dep,
    event as group_event,
    gc,
    graph,
    interface,
    n,
    token,
)


def _percentile(values, percentile):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * percentile))]


def _measure(name, operation, iterations):
    samples = []
    tracemalloc.start()
    tracemalloc.reset_peak()
    start_current, _ = tracemalloc.get_traced_memory()
    for _ in range(iterations):
        started = time.perf_counter_ns()
        operation()
        samples.append(time.perf_counter_ns() - started)
    end_current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    metric = {
        "name": name,
        "iterations": iterations,
        "p50_us": statistics.median(samples) / 1_000,
        "p95_us": _percentile(samples, 0.95) / 1_000,
        "peak_bytes": peak,
        "retained_delta_bytes": end_current - start_current,
    }
    print("PERF " + json.dumps(metric, sort_keys=True))
    return metric


def _path(depth, *, offset=0, shape="node"):
    values = []
    for index in range(depth):
        activation = f"activation-{index}"
        node = f"{shape}-{index}"
        ordinal = index + offset
        values.append(PathToken(
            node, activation, ordinal,
            make_event_id(activation, node, ordinal),
        ))
    return tuple(values)


@dataclass(frozen=True)
class _Ordered:
    path: tuple[PathToken, ...]
    arrival_index: int


@pytest.mark.performance_fast
def test_token_path_lcp_and_stable_order_benchmark():
    shared = _path(31)
    paths = [shared + _path(1, offset=index, shape=f"leaf-{index}") for index in range(16)]
    metric = _measure(
        "token_path_lcp_depth32_fan16",
        lambda: longest_common_prefix(paths),
        2_000,
    )
    assert longest_common_prefix(paths) == shared
    assert metric["p50_us"] > 0

    items = [
        _Ordered(_path(4, offset=ordinal), arrival)
        for arrival, ordinal in enumerate(reversed(range(128)))
    ]
    order_metric = _measure(
        "stable_topological_sort_n128_depth4",
        lambda: stable_topological_sort(
            items, path_of=lambda item: item.path,
            arrival_index_of=lambda item: item.arrival_index,
        ),
        8,
    )
    ordered = stable_topological_sort(
        items, path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.path[0].yield_ordinal for item in ordered] == list(range(128))
    assert order_metric["p95_us"] > 0

    def release_order_lane():
        ledger = PredecessorLedger[int]()
        for index in range(2_000):
            assert not ledger.admit(
                delivery_id=f"successor-{index}",
                predecessor_delivery_id="lane-head",
                required=Milestone.ACTIVATION_SETTLED,
                value=index,
            )
        released = ledger.mark("lane-head", Milestone.ACTIVATION_SETTLED)
        assert released == list(range(2_000))
        assert len(ledger) == 0

    lane_metric = _measure(
        "predecessor_order_lane_release_n2000",
        release_order_lane,
        20,
    )
    assert lane_metric["p95_us"] > 0


def _wire_event(index=0, request=None):
    request = request or RequestKey("session", f"gc-{index}")
    source, target = "worker.source", "worker.target"
    activation = f"activation-{index}"
    event_id = make_event_id(activation, source, index)
    route = f"{source}->{target}"
    delivery = make_delivery_id(event_id, route, target, "input_0", "slot", 0)
    return DataEvent(
        request=request,
        event_id=event_id,
        delivery_id=delivery,
        activation_id=activation,
        source_node=source,
        target_node=target,
        route_id=route,
        group_id="input_0",
        slot_id="slot",
        path=(PathToken(source, activation, index, event_id),),
        payload={"value": index, "text": "x" * 64},
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=event_id,
    )


@pytest.mark.performance_fast
def test_dedup_inbox_and_transport_codec_benchmark():
    events = [_wire_event(index) for index in range(2_000)]
    inbox = DedupInbox()
    cursor = iter(events)
    metric = _measure("dedup_inbox_unique", lambda: inbox.accept(next(cursor)), len(events))
    assert len(inbox) == len(events)
    assert all(inbox.accept(item) is False for item in events)
    assert inbox.discard_request(events[0].request) == 1
    assert metric["p95_us"] > 0

    codec = TransportWireCodec()
    sample = events[0]

    def round_trip():
        wire = codec.encode(
            sample,
            family=MessageFamily.DATA,
            graph_id="graph",
            target_node=sample.target_node,
            sender_boot_id="sender",
            target_boot_id="receiver",
        )
        restored = codec.decode(
            wire, local_boot_id="receiver", expected_family=MessageFamily.DATA
        )
        assert restored.message == sample

    codec_metric = _measure("transport_codec_data_event", round_trip, 2_000)
    assert codec_metric["p50_us"] > 0


@pytest.mark.performance_fast
def test_prefix_and_abc_contribution_match_benchmark():
    start = gc()
    left = interface("perf_left", [dep(ROOT, "request", "request")])
    right = interface("perf_right", [dep(ROOT, "request", "request")])
    join = interface(
        "perf_join",
        [dep(n("perf_left"), "x", "x"), dep(n("perf_right"), "y", "y")],
    )
    prefix_plan = compile_graph(graph(start, left, right, join)).group_plan(
        n("perf_join"), "input_0"
    )
    slots = {slot.source_node: slot.slot_id for slot in prefix_plan.slots}
    root = token(ROOT, "perf-root", 0)
    prefix_events = [
        group_event(
            source=n("perf_left"), target=n("perf_join"), group="input_0",
            slot=slots[n("perf_left")], payload={"x": index},
            path_prefix=(root,), activation=f"left-{index}",
        )
        for index in range(2_000)
    ]
    prefix_registry = PrefixBucketRegistry()
    cursor = iter(prefix_events)
    prefix_metric = _measure(
        "prefix_match_and_contribution_n2000",
        lambda: prefix_registry.accept(prefix_plan, next(cursor)),
        len(prefix_events),
    )
    assert len(prefix_registry.buckets) == 1
    only_bucket = next(iter(prefix_registry.buckets.values()))
    assert len(only_bucket.store) == len(prefix_events)
    prefix_registry.discard_request(prefix_events[0].request)
    assert not prefix_registry.buckets

    abc_node = interface(
        "perf_abc",
        [dep(n("perf_left"), "x", "x")],
        abc={"x": 256},
    )
    abc_plan = compile_graph(graph(start, left, abc_node)).group_plan(
        n("perf_abc"), ABC_MERGE_GROUP
    )
    abc_slot = abc_plan.slots[0].slot_id
    abc_events = [
        group_event(
            source=n("perf_left"), target=n("perf_abc"), group=ABC_MERGE_GROUP,
            slot=abc_slot, payload={"x": index}, activation=f"abc-{index}",
        )
        for index in range(256)
    ]
    abc_registry = ABCBucketRegistry()
    cursor = iter(abc_events)
    fired = []

    def accept_abc():
        action = abc_registry.accept(abc_plan, next(cursor))
        if action is not None:
            fired.append(action)

    abc_metric = _measure("abc_match_threshold256", accept_abc, len(abc_events))
    assert len(fired) == 1 and len(fired[0].payload["x"]) == 256
    assert prefix_metric["p95_us"] > 0 and abc_metric["p95_us"] > 0


@pytest.mark.performance_slow
def test_slow_lcp_and_codec_soak():
    iterations = int(os.environ.get("OMNI_FLOW_SLOW_PERF_ITERATIONS", "100000"))
    paths = [_path(32), _path(31) + _path(1, offset=1, shape="different")]
    lcp_metric = _measure("slow_lcp", lambda: longest_common_prefix(paths), iterations)
    codec = TransportWireCodec()
    sample = _wire_event()
    codec_metric = _measure(
        "slow_codec_encode",
        lambda: codec.encode(
            sample, family=MessageFamily.DATA, graph_id="g",
            target_node=sample.target_node, sender_boot_id="a", target_boot_id="b",
        ),
        iterations,
    )
    assert lcp_metric["iterations"] == codec_metric["iterations"] == iterations
