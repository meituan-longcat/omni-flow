"""Independent immutable canonical-envelope prototype; no production hooks."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pytest

from omni_flow.control_flow.protocol import (
    ProtocolEvent,
    ResultEnvelope,
    canonical_serialize,
    event_from_wire,
    event_to_wire,
)
from omni_flow.control_flow.tests.performance.test_identity_derivation_structure import (
    _capture_one_gc_structure,
    _measure,
)


class _FrozenList(list):
    """A list-compatible immutable JSON array for existing event invariants."""

    def _immutable(self, *_args, **_kwargs):
        raise TypeError("canonical envelope values are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable


def _deep_freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _deep_freeze(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return _FrozenList(_deep_freeze(item) for item in value)
    return value


_MAPPING_FIELDS = ("payload", "user_meta", "framework_meta", "detail", "data")


@dataclass(frozen=True, slots=True)
class _CanonicalEnvelope:
    event: ProtocolEvent
    canonical_bytes: bytes


def _snapshot_from_detached_wire(event: ProtocolEvent, wire) -> ProtocolEvent:
    """Prototype the internal trusted constructor needed by production.

    Scalar/path/identity fields are already immutable and were validated when
    ``event`` was constructed.  Every mutable JSON field comes from the newly
    detached wire tree and is recursively frozen before handler exposure.
    """

    snapshot = copy.copy(event)
    for field_name in _MAPPING_FIELDS:
        if hasattr(event, field_name):
            object.__setattr__(snapshot, field_name, _deep_freeze(wire[field_name]))
    return snapshot


def _local_envelope(event: ProtocolEvent) -> _CanonicalEnvelope:
    wire = event_to_wire(event)
    canonical = canonical_serialize(wire)
    snapshot = _snapshot_from_detached_wire(event, wire)
    return _CanonicalEnvelope(snapshot, canonical)


def _remote_envelope(wire, _sender_claimed_bytes: bytes) -> _CanonicalEnvelope:
    # Strict local decode validates fields and deterministic IDs.  Sender bytes
    # are intentionally ignored; the receiver canonicalizes its own detached
    # representation.
    decoded = event_from_wire(wire)
    detached = event_to_wire(decoded)
    canonical = canonical_serialize(detached)
    snapshot = _snapshot_from_detached_wire(decoded, detached)
    return _CanonicalEnvelope(snapshot, canonical)


_CURRENT_ENVELOPE: contextvars.ContextVar[_CanonicalEnvelope | None] = (
    contextvars.ContextVar("canonical_envelope_prototype", default=None)
)


async def _dispatch(envelope: _CanonicalEnvelope, handler):
    token = _CURRENT_ENVELOPE.set(envelope)
    try:
        return await handler(envelope.event)
    finally:
        _CURRENT_ENVELOPE.reset(token)


@pytest.mark.performance_gate
def test_canonical_envelope_is_detached_immutable_local_and_recomputed_remote():
    _calls, messages, _checks = asyncio.run(_capture_one_gc_structure())
    original = next(message for message in messages if hasattr(message, "payload"))
    original_value = dict(original.payload)
    envelope = _local_envelope(original)

    original.payload["text"] = "mutated-after-send"
    assert dict(envelope.event.payload) == original_value
    assert envelope.canonical_bytes == canonical_serialize(
        event_to_wire(envelope.event)
    )
    with pytest.raises(TypeError):
        envelope.event.payload["text"] = "cannot-mutate-snapshot"

    remote_wire = event_to_wire(envelope.event)
    remote = _remote_envelope(remote_wire, b"sender-controlled-wrong-bytes")
    assert remote.canonical_bytes != b"sender-controlled-wrong-bytes"
    assert remote.canonical_bytes == canonical_serialize(remote_wire)
    remote_wire["payload"]["text"] = "mutated-after-decode"
    assert dict(remote.event.payload) == original_value


@pytest.mark.performance_gate
def test_canonical_envelope_context_is_concurrent_and_exception_safe():
    _calls, messages, _checks = asyncio.run(_capture_one_gc_structure())
    envelopes = [_local_envelope(message) for message in messages[:2]]

    async def exercise():
        entered = 0
        release = asyncio.Event()

        async def handler(event):
            nonlocal entered
            current = _CURRENT_ENVELOPE.get()
            assert current is not None and current.event is event
            entered += 1
            if entered == 2:
                release.set()
            await release.wait()
            assert _CURRENT_ENVELOPE.get() is current
            if current is envelopes[0]:
                raise RuntimeError("prototype handler failure")
            return current.canonical_bytes

        results = await asyncio.gather(
            *(_dispatch(envelope, handler) for envelope in envelopes),
            return_exceptions=True,
        )
        assert isinstance(results[0], RuntimeError)
        assert results[1] == envelopes[1].canonical_bytes
        assert _CURRENT_ENVELOPE.get() is None

    asyncio.run(exercise())


@pytest.mark.performance_gate
def test_historical_deep_detach_envelope_measurement_is_non_gating():
    _calls, messages, _checks = asyncio.run(_capture_one_gc_structure())
    dedup_messages = [
        message for message in messages if not isinstance(message, ResultEnvelope)
    ]

    def current_round():
        values = [canonical_serialize(event_to_wire(message)) for message in messages]
        values.extend(
            canonical_serialize(event_to_wire(message))
            for message in dedup_messages
        )
        return values

    def envelope_round():
        envelopes = [_local_envelope(message) for message in messages]
        for value in envelopes:
            token = _CURRENT_ENVELOPE.set(value)
            assert _CURRENT_ENVELOPE.get() is value
            _CURRENT_ENVELOPE.reset(token)
        return envelopes

    current = _measure(current_round, 50)
    envelope = _measure(envelope_round, 50)
    envelope_saving_ms = current["p50_ms"] - envelope["p50_ms"]

    # Independent ID replay measured for the same captured workload: trusted
    # factory + LeaseRegistry root index retain 91 of 178 stdlib derivations.
    # Keep both paths canonical/hash-identical; this is not a cache model.
    from omni_flow.control_flow.protocol import deterministic_id

    runtime_calls = [call for call in _calls if call.namespace != "compiled-route"]
    from omni_flow.control_flow.tests.performance.test_identity_derivation_structure import (
        _classify_eliminable,
    )

    scheme1, scheme2, _scheme3 = _classify_eliminable(runtime_calls)
    after_two = [
        call
        for index, call in enumerate(runtime_calls)
        if index not in scheme1 | scheme2
    ]

    def derive(selected):
        return [
            deterministic_id(call.namespace, *call.parts, version=call.version)
            for call in selected
        ]

    ids_current = _measure(lambda: derive(runtime_calls), 50)
    ids_after_two = _measure(lambda: derive(after_two), 50)
    id_saving_ms = ids_current["p50_ms"] - ids_after_two["p50_ms"]

    async def gc_cpu():
        from omni_flow.control_flow.tests.performance.test_identity_fastpath_prototype import (
            _Scenario,
        )

        scenario = _Scenario()
        values = []
        for index in range(20):
            started = __import__("time").process_time_ns()
            await scenario.v2(60_000 + index, steady=True)
            values.append((__import__("time").process_time_ns() - started) / 1_000_000)
        return sorted(values)[len(values) // 2]

    gc_cpu_ms = asyncio.run(gc_cpu())
    combined_saving_ms = envelope_saving_ms + id_saving_ms
    ratio = combined_saving_ms / gc_cpu_ms
    report = {
        "current_double_fingerprint": current,
        "deep_detached_envelope": envelope,
        "envelope_saving_ms": envelope_saving_ms,
        "id_saving_ms": id_saving_ms,
        "gc_cpu_ms": gc_cpu_ms,
        "combined_saving_ms": combined_saving_ms,
        "combined_total_cpu_saving": ratio,
    }
    print("CANONICAL_ENVELOPE_PROTOTYPE " + json.dumps(report, sort_keys=True))
    # This models the retired double-payload-fingerprint design.  Production
    # replay is identity-only now, so the historical 20% acceptance threshold
    # is no longer meaningful.  Keep the measurement reproducible without
    # turning an obsolete alternative into a production performance gate.
    assert current["p50_ms"] > 0 and envelope["p50_ms"] > 0
