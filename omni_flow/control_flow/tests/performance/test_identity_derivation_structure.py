"""Read-only structural audit of deterministic identity derivations.

The prototypes in this module classify redundant work by ownership boundary;
they do not install a production cache or change protocol semantics.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

import omni_flow.control_flow.execution.engine as engine_module
import omni_flow.control_flow.protocol.events as events_module
import omni_flow.control_flow.protocol.ids as ids_module
from omni_flow.control_flow.protocol import (
    PROTOCOL_VERSION,
    RequestKey,
    ResultEnvelope,
)
from omni_flow.control_flow.runtime.leases import LeaseRegistry
from omni_flow.control_flow.transport.base import transport_message_fingerprint
from omni_flow.control_flow.transport.in_memory import InMemoryTransport
from omni_flow.control_flow.tests.performance.test_identity_fastpath_prototype import (
    PAYLOAD,
    SOURCE,
    _Scenario,
    _fast_id,
    orjson,
)


@dataclass(frozen=True)
class _IdentityCall:
    namespace: str
    parts: tuple
    version: str
    material: bytes
    stack: tuple[str, ...]


async def _capture_one_gc_structure():
    original_id = ids_module.deterministic_id
    original_send = InMemoryTransport._send
    original_can_resolve = LeaseRegistry._can_resolve
    calls: list[_IdentityCall] = []
    messages = []
    resolution_checks = []

    def capture(namespace, *parts, version=PROTOCOL_VERSION):
        stack = []
        for frame in traceback.extract_stack()[:-1]:
            if "/control_flow/" not in frame.filename:
                continue
            relative = frame.filename.split("/control_flow/", 1)[1]
            if "/tests/" in f"/{relative}" or relative.startswith("tests/"):
                continue
            if relative == "protocol/ids.py" and frame.name == "deterministic_id":
                continue
            stack.append(f"{relative}:{frame.lineno}:{frame.name}")
        material = ids_module.canonical_serialize((version, namespace, parts))
        calls.append(
            _IdentityCall(namespace, parts, version, material, tuple(stack[-4:]))
        )
        return original_id(namespace, *parts, version=version)

    async def capture_send(transport, message, family, node_key):
        messages.append(message)
        return await original_send(transport, message, family, node_key)

    def capture_can_resolve(registry, record):
        seal = record.seal
        resolution_checks.append(
            (
                record.lease_id,
                tuple(sorted(record.children)),
                seal is not None,
            )
        )
        return original_can_resolve(registry, record)

    with (
        patch.object(ids_module, "deterministic_id", capture),
        patch.object(events_module, "deterministic_id", capture),
        patch.object(engine_module, "deterministic_id", capture),
        patch.object(InMemoryTransport, "_send", capture_send),
        patch.object(LeaseRegistry, "_can_resolve", capture_can_resolve),
    ):
        scenario = _Scenario()
        handle = await scenario.v2_engine.start_graph_call(
            RequestKey("identity-structure", "gc"),
            SOURCE,
            PAYLOAD,
            cancel_pre_call=False,
        )
        await handle.wait()
    return calls, messages, resolution_checks


def _has(call: _IdentityCall, fragment: str) -> bool:
    return any(fragment in frame for frame in call.stack)


def _classify_eliminable(calls: list[_IdentityCall]):
    # Scheme 1: trusted local factories have already derived the supplied ID;
    # direct public/wire construction retains the current full validation.
    trusted_factory_revalidation = {
        index
        for index, call in enumerate(calls)
        if _has(call, "protocol/events.py") and _has(call, ":__post_init__")
    }

    # Scheme 2: LeaseRegistry already owns records indexed by semantic root
    # metadata, so readiness queries need not re-derive a root ID each scan.
    root_lookup_rederivation = {
        index
        for index, call in enumerate(calls)
        if call.namespace == "lease" and _has(call, ":scope_slot_resolved")
    }

    # Scheme 3a: key_for was called immediately before PrefixBucket.accept.
    local_repeat = {
        index
        for index, call in enumerate(calls)
        if call.namespace == "occurrence"
        and _has(call, "runtime/buckets.py:168:accept")
    }
    # Report disjoint incremental sets so their counts can be added safely.
    root_lookup_rederivation -= trusted_factory_revalidation
    local_repeat -= trusted_factory_revalidation | root_lookup_rederivation
    return trusted_factory_revalidation, root_lookup_rederivation, local_repeat


def _measure(operation, iterations=50):
    samples = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        operation()
        samples.append(time.perf_counter_ns() - started)
    return {
        "p50_ms": statistics.median(samples) / 1_000_000,
        "p95_ms": sorted(samples)[int((len(samples) - 1) * 0.95)] / 1_000_000,
    }


@pytest.mark.performance_gate
def test_identity_derivation_call_stacks_and_structural_floor():
    calls, messages, resolution_checks = asyncio.run(_capture_one_gc_structure())
    runtime_calls = [call for call in calls if call.namespace != "compiled-route"]

    expected = {
        "activation/direct": (3, 3),
        "activation/graph-call": (1, 1),
        "activation/prefix": (2, 2),
        "delivery": (7, 7),
        "event": (4, 4),
        "lease": (16, 12),
        "lease-seal": (12, 12),
        "lease-seal-batch": (3, 3),
        "occurrence": (6, 2),
        "result": (5, 5),
        "result-event": (2, 2),
    }
    namespace_table = {}
    call_sites = {}
    for namespace, (expected_calls, expected_unique) in expected.items():
        selected = [call for call in runtime_calls if call.namespace == namespace]
        namespace_table[namespace] = {
            "generated": len(selected),
            "unique_materials": len({call.material for call in selected}),
            "redundant": len(selected) - len({call.material for call in selected}),
        }
        assert (len(selected), len({call.material for call in selected})) == (
            expected_calls,
            expected_unique,
        )
        stacks = collections.Counter(" -> ".join(call.stack) for call in selected)
        call_sites[namespace] = dict(stacks.most_common())

    message_counts = collections.Counter(type(message).__name__ for message in messages)
    assert message_counts == {
        "DataEvent": 7,
        "LeaseSeal": 4,
        "LeaseSealBatch": 3,
        "ResultEnvelope": 3,
    }
    assert all(
        len({id(message) for message in messages if type(message).__name__ == name})
        == count
        for name, count in message_counts.items()
    )
    eligible_checks = [
        item
        for item in resolution_checks
        if item[2]
    ]
    assert len(eligible_checks) == 12
    assert len({(item[0], item[1]) for item in eligible_checks}) == 12

    # All three formerly modeled structural schemes are now integrated in
    # production: trusted event factories, the lease-root semantic index, and
    # local occurrence reuse.  Their classifier must find no remaining
    # call site matching the old redundant stacks.
    scheme1, scheme2, scheme3 = _classify_eliminable(runtime_calls)
    assert (len(scheme1), len(scheme2), len(scheme3)) == (0, 0, 0)
    assert len(runtime_calls) == 61

    def derive(selected):
        for call in selected:
            result = ids_module.deterministic_id(
                call.namespace, *call.parts, version=call.version
            )
            assert result == hashlib.blake2b(
                call.material, digest_size=16
            ).hexdigest()

    timings = {"production_61_orjson": _measure(lambda: derive(runtime_calls))}

    # Replay is identity-only now.  No business payload is recursively walked
    # for either transport admission or NodeRuntime de-duplication.
    assert all(transport_message_fingerprint(message) == b"" for message in messages)

    async def gc_cpu_samples():
        scenario = _Scenario()
        samples = []
        for index in range(20):
            started = time.process_time_ns()
            await scenario.v2(30_000 + index, steady=True)
            samples.append(time.process_time_ns() - started)
        values = [sample / 1_000_000 for sample in samples]
        return {
            "first_ms": values[0],
            "last_ms": values[-1],
            "p50_ms": statistics.median(values),
            "samples_ms": values,
        }

    gc_cpu = asyncio.run(gc_cpu_samples())
    report = {
        "namespace_table": namespace_table,
        "call_sites": call_sites,
        "protocol_messages": dict(message_counts),
        "remaining_runtime_id_calls": len(runtime_calls),
        "timings": timings,
        "measured_gc_cpu": gc_cpu,
        "orjson_direct_dependency": True,
    }
    print("IDENTITY_DERIVATION_STRUCTURE " + json.dumps(report, sort_keys=True))

    setup_text = Path(__file__).resolve().parents[4].joinpath("setup.py").read_text()
    assert "'orjson" in setup_text or '"orjson' in setup_text
    assert timings["production_61_orjson"]["p50_ms"] > 0
