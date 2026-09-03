"""Read-only/test-only prototypes for the deterministic identity hotspot."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import math
import statistics
import time
import tracemalloc
from collections import Counter, defaultdict
from collections.abc import Mapping
from enum import Enum
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import pytest
import orjson

import omni_flow.control_flow.execution.engine as engine_module
import omni_flow.control_flow.protocol.events as events_module
import omni_flow.control_flow.protocol.ids as ids_module
from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol import PROTOCOL_VERSION, RequestKey
from omni_flow.control_flow.runtime import NodeRuntime


SOURCE = "entry.graph_call.send_request"
PAYLOAD = {"text": "x"}
FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "control_flow/tests/fixtures/legacy_graphs/gc_sink_multi_producer.py"
)
V2_OUTPUTS = {
    SOURCE: ("text",),
    "entry.interface.preprocess": ("a", "b"),
    "llm.interface.branch_x": ("x", "x_done"),
    "llm.interface.branch_y": ("y", "y_done"),
}


class _Scenario:
    """Current-stack scenario shared by performance prototypes.

    Keeping it independent of the deleted legacy runtime prevents current-only
    identity/resource gates from being skipped with the relative baseline.
    """

    def __init__(self):
        self.v2_plan = compile_graph(
            GraphParser(str(FIXTURE), cur_role=None).structured_graph
        )
        forwards = {}
        for node, outputs in V2_OUTPUTS.items():
            async def forward(value, _outputs=outputs):
                yield {field: value.get(field, field) for field in _outputs}

            forwards[node] = forward
        self.v2_forwards = forwards
        self.v2_engine = ControlFlowEngine(self.v2_plan, forwards)

    async def v2(self, index, *, steady):
        engine = self.v2_engine if steady else ControlFlowEngine(
            self.v2_plan, self.v2_forwards
        )
        request = RequestKey("identity-performance", f"gc-{steady}-{index}")
        handle = await engine.start_graph_call(
            request, SOURCE, PAYLOAD, cancel_pre_call=False
        )
        await handle.wait()


@lru_cache(maxsize=None)
def _qualified_type(cls: type) -> str:
    module = cls.__module__.replace(
        "omni_flow.control_flow" + "_v2.", "omni_flow.control_flow."
    )
    return f"{module}.{cls.__qualname__}"


@lru_cache(maxsize=None)
def _dataclass_fields(cls: type):
    return dataclasses.fields(cls)


def _fast_value(value):
    """Build the exact tree while caching immutable type metadata.

    This deliberately remains test-only.  It mirrors the ordering and type
    precedence of ``ids._canonical_value`` so string-valued enums retain their
    current golden representation.
    """

    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite floats are not canonical")
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, bytes):
        encoded = base64.b64encode(value).decode("ascii")
        return ["bytes", encoded]
    if isinstance(value, Enum):
        return ["enum", _qualified_type(type(value)), value.name]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            "dataclass",
            _qualified_type(type(value)),
            [
                [field.name, _fast_value(getattr(value, field.name))]
                for field in _dataclass_fields(type(value))
            ],
        ]
    if isinstance(value, Mapping):
        pairs = [(_fast_value(key), _fast_value(item)) for key, item in value.items()]
        pairs.sort(key=lambda pair: orjson.dumps(pair[0]))
        return ["mapping", [[key, item] for key, item in pairs]]
    if isinstance(value, tuple):
        return ["tuple", [_fast_value(item) for item in value]]
    if isinstance(value, list):
        return ["list", [_fast_value(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        items = [_fast_value(item) for item in value]
        items.sort(key=orjson.dumps)
        return ["set", items]
    raise TypeError(type(value).__name__)


def _fast_serialize(value) -> bytes:
    return orjson.dumps(_fast_value(value))


def _fast_id(namespace, *parts, version=PROTOCOL_VERSION):
    material = _fast_serialize((version, namespace, parts))
    return hashlib.blake2b(material, digest_size=16).hexdigest()


async def _capture_one_gc():
    original = ids_module.deterministic_id
    calls = []

    def capture(namespace, *parts, version=PROTOCOL_VERSION):
        started = time.perf_counter_ns()
        value = original(namespace, *parts, version=version)
        calls.append({
            "namespace": namespace,
            "parts": parts,
            "version": version,
            "bytes": len(ids_module.canonical_serialize((version, namespace, parts))),
            "elapsed_ns": time.perf_counter_ns() - started,
        })
        return value

    with (
        patch.object(ids_module, "deterministic_id", capture),
        patch.object(events_module, "deterministic_id", capture),
        patch.object(engine_module, "deterministic_id", capture),
    ):
        scenario = _Scenario()
        handle = await scenario.v2_engine.start_graph_call(
            RequestKey("identity-profile", "gc"),
            SOURCE,
            PAYLOAD,
            cancel_pre_call=False,
        )
        await handle.wait()
    return calls


def _measure(operation, iterations):
    samples = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        operation()
        samples.append(time.perf_counter_ns() - started)
    return {
        "p50_ms": statistics.median(samples) / 1_000_000,
        "p95_ms": sorted(samples)[int((len(samples) - 1) * 0.95)] / 1_000_000,
    }


def _type_profile(value, counts: Counter) -> None:
    if value is None:
        counts["none"] += 1
        return
    if isinstance(value, bool):
        counts["bool"] += 1
        return
    if isinstance(value, int):
        counts["int"] += 1
        return
    if isinstance(value, float):
        counts["float"] += 1
        return
    if isinstance(value, str):
        counts["str"] += 1
        if not value.isascii():
            counts["unicode_str"] += 1
            counts["unicode_codepoints"] += len(value)
            counts["unicode_utf8_bytes"] += len(value.encode("utf-8"))
        return
    if isinstance(value, bytes):
        counts["bytes"] += 1
        return
    if isinstance(value, Enum):
        counts["enum"] += 1
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        counts["dataclass"] += 1
        for field in dataclasses.fields(value):
            _type_profile(getattr(value, field.name), counts)
        return
    if isinstance(value, Mapping):
        counts["mapping"] += 1
        counts["mapping_items"] += len(value)
        for key, item in value.items():
            _type_profile(key, counts)
            _type_profile(item, counts)
        return
    if isinstance(value, tuple):
        counts["tuple"] += 1
    elif isinstance(value, list):
        counts["list"] += 1
    elif isinstance(value, (set, frozenset)):
        counts["set"] += 1
        counts["set_items"] += len(value)
    else:
        counts["unsupported"] += 1
        return
    for item in value:
        _type_profile(item, counts)


@pytest.mark.performance_gate
def test_identity_canonical_tree_fastpath_is_integrated_and_preserves_every_golden():
    calls = asyncio.run(_capture_one_gc())
    by_namespace = defaultdict(lambda: {"calls": 0, "bytes": 0})
    type_counts = Counter()
    for call in calls:
        namespace = call["namespace"]
        by_namespace[namespace]["calls"] += 1
        by_namespace[namespace]["bytes"] += call["bytes"]
        material = (call["version"], namespace, call["parts"])
        _type_profile(material, type_counts)
        assert _fast_serialize(material) == ids_module.canonical_serialize(material)
        assert _fast_id(namespace, *call["parts"], version=call["version"]) == (
            ids_module.deterministic_id(
                namespace, *call["parts"], version=call["version"]
            )
        )

    # Exercise ordering, escaping, Unicode, dataclasses, bytes, sets and floats
    # beyond the representative graph call before claiming golden equivalence.
    edge_values = (
        {"b": {3, 1, 2}, "a": ["引号\"", "反斜线\\", "\n", b"\x00\xff"]},
        RequestKey("会话/α", "图调用"),
        (None, False, -7, 0.125, frozenset({"β", "a"})),
    )
    for value in edge_values:
        assert _fast_serialize(value) == ids_module.canonical_serialize(value)

    materials = [(c["version"], c["namespace"], c["parts"]) for c in calls]
    canonical_trees = [ids_module._canonical_value(value) for value in materials]
    canonical_texts = [
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        for value in canonical_trees
    ]
    canonical_bytes = [value.encode("utf-8") for value in canonical_texts]

    cost_breakdown = {
        "tree_build": _measure(
            lambda: [ids_module._canonical_value(value) for value in materials], 50
        ),
        "json_dump": _measure(
            lambda: [
                json.dumps(
                    value,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                for value in canonical_trees
            ],
            50,
        ),
        "utf8_encode": _measure(
            lambda: [value.encode("utf-8") for value in canonical_texts], 50
        ),
        "blake2b": _measure(
            lambda: [
                hashlib.blake2b(value, digest_size=16).hexdigest()
                for value in canonical_bytes
            ],
            50,
        ),
        "prototype_tree_build": _measure(
            lambda: [_fast_value(value) for value in materials], 50
        ),
        "orjson_dump": _measure(
            lambda: [orjson.dumps(value) for value in canonical_trees], 50
        ),
    }

    def current_round():
        for call in calls:
            ids_module.deterministic_id(
                call["namespace"], *call["parts"], version=call["version"]
            )

    def prototype_round():
        for call in calls:
            _fast_id(call["namespace"], *call["parts"], version=call["version"])

    current = _measure(current_round, 30)
    prototype = _measure(prototype_round, 30)
    for namespace, stats in by_namespace.items():
        namespace_calls = [c for c in calls if c["namespace"] == namespace]

        def namespace_round(namespace_calls=namespace_calls):
            for call in namespace_calls:
                ids_module.deterministic_id(
                    call["namespace"], *call["parts"], version=call["version"]
                )

        stats["current_p50_ms_per_gc"] = _measure(namespace_round, 30)["p50_ms"]
    production_to_prototype = current["p50_ms"] / prototype["p50_ms"]
    report = {
        "total_calls": len(calls),
        "total_bytes": sum(call["bytes"] for call in calls),
        "namespaces": dict(sorted(by_namespace.items())),
        "current": current,
        "prototype": prototype,
        "production_to_prototype": production_to_prototype,
        "cost_breakdown": cost_breakdown,
        "type_counts": dict(sorted(type_counts.items())),
    }
    print("IDENTITY_PROTOTYPE " + json.dumps(report, sort_keys=True))
    # The former test-only fast path is now the production implementation.
    # Bounded production metadata caches may differ slightly from the
    # prototype's unbounded caches, but neither side should be materially
    # slower on this fixed protocol-type corpus.
    assert 0.75 <= production_to_prototype <= 1.35, report


@pytest.mark.performance_gate
def test_lazy_node_runtime_start_prototype_reports_peak_delta_without_code_change():
    async def run(lazy):
        scenario = _Scenario()
        original_start = engine_module.NodeExecutionCoordinator.start
        original_runtime_start = NodeRuntime.start
        starts = 0

        async def no_eager_start(_coordinator):
            return None

        async def counted_runtime_start(runtime):
            nonlocal starts
            if runtime._task is None:
                starts += 1
            await original_runtime_start(runtime)

        with (
            patch.object(
                engine_module.NodeExecutionCoordinator,
                "start",
                no_eager_start if lazy else original_start,
            ),
            patch.object(NodeRuntime, "start", counted_runtime_start),
        ):
            for index in range(10):
                await scenario.v2(index, steady=True)
        return starts

    def peak(lazy):
        tracemalloc.start()
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        starts = asyncio.run(run(lazy))
        current, maximum = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {
            "peak": maximum - baseline,
            "retained": current - baseline,
            "runtime_starts": starts,
        }

    async def reducer_start_cost():
        scenario = _Scenario()
        runtimes = [NodeRuntime(scenario.v2_engine.plan, f"unused-{i}") for i in range(100)]
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        for runtime in runtimes:
            await runtime.start()
        await asyncio.sleep(0)
        started, maximum = tracemalloc.get_traced_memory()
        for runtime in runtimes:
            await runtime.close()
        return {
            "count": len(runtimes),
            "retained_bytes_per_started_reducer": (started - baseline) / len(runtimes),
            "peak_bytes_per_started_reducer": (maximum - baseline) / len(runtimes),
        }

    def measure_reducer_start_cost():
        tracemalloc.start()
        result = asyncio.run(reducer_start_cost())
        tracemalloc.stop()
        return result

    eager = peak(False)
    lazy = peak(True)
    reduction = 1 - (lazy["peak"] / eager["peak"])
    reducer_cost = measure_reducer_start_cost()
    print("LAZY_RUNTIME_PROTOTYPE " + json.dumps(
        {
            "eager": eager,
            "lazy": lazy,
            "peak_reduction": reduction,
            "reducer_start_cost": reducer_cost,
        },
        sort_keys=True,
    ))
    # The experiment reports acceptance rather than disguising a negligible
    # delta as a production recommendation.
    assert eager["peak"] > 0 and lazy["peak"] > 0
