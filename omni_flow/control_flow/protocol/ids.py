"""Deterministic identities used by the token-path control-flow protocol.

The wire protocol deliberately keeps request, activation, event, and delivery
identities separate.  Every derived identity is a domain-separated BLAKE2b-128
digest over a canonical, versioned representation of its inputs.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import math
import orjson
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any, Mapping, Sequence, Tuple


PROTOCOL_VERSION = "token-path/v1"
_DIGEST_SIZE = 16


class ProtocolIdentityError(ValueError):
    """Raised when an identity input cannot be represented canonically."""


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ProtocolIdentityError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class RequestKey:
    """Globally unambiguous graph-call identity.

    ``gc_id`` is only unique within a session; runtime state must therefore use
    this complete value as its key.
    """

    session_id: str
    gc_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.session_id, "session_id")
        _require_non_empty(self.gc_id, "gc_id")


@dataclass(frozen=True, slots=True)
class PathToken:
    """One node yield in a structured causal path."""

    node_key: str
    activation_id: str
    yield_ordinal: int
    event_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.node_key, "node_key")
        _require_non_empty(self.activation_id, "activation_id")
        if isinstance(self.yield_ordinal, bool) or not isinstance(self.yield_ordinal, int):
            raise ProtocolIdentityError("yield_ordinal must be an integer")
        if self.yield_ordinal < 0:
            raise ProtocolIdentityError("yield_ordinal must be non-negative")
        _require_non_empty(self.event_id, "event_id")


TokenPath = Tuple[PathToken, ...]


def as_token_path(path: Sequence[PathToken]) -> TokenPath:
    """Validate and freeze a token path."""

    if isinstance(path, (str, bytes, bytearray)):
        raise ProtocolIdentityError("token path must be a sequence of PathToken")
    frozen = tuple(path)
    if not all(isinstance(token, PathToken) for token in frozen):
        raise ProtocolIdentityError("token path contains a non-PathToken value")
    return frozen


@lru_cache(maxsize=128)
def _qualified_type_for_class(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _qualified_type(value: Any) -> str:
    return _qualified_type_for_class(type(value))


@lru_cache(maxsize=128)
def _dataclass_field_names(cls: type) -> tuple[str, ...]:
    return tuple(field.name for field in dataclasses.fields(cls))


def _canonical_value(value: Any) -> Any:
    """Return a type-aware JSON value with deterministic ordering.

    This function is intentionally strict.  Falling back to ``repr`` would
    make IDs depend on process addresses or implementation details.
    """

    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolIdentityError("non-finite floats are not canonical")
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, bytes):
        return ["bytes", base64.b64encode(value).decode("ascii")]
    if isinstance(value, Enum):
        return ["enum", _qualified_type(value), value.name]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            "dataclass",
            _qualified_type(value),
            [[field_name, _canonical_value(getattr(value, field_name))]
             for field_name in _dataclass_field_names(type(value))],
        ]
    if isinstance(value, Mapping):
        encoded_items = [
            (_canonical_value(key), _canonical_value(item))
            for key, item in value.items()
        ]
        encoded_items.sort(key=lambda pair: orjson.dumps(pair[0]))
        return ["mapping", [[key, item] for key, item in encoded_items]]
    if isinstance(value, tuple):
        return ["tuple", [_canonical_value(item) for item in value]]
    if isinstance(value, list):
        return ["list", [_canonical_value(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        items = [_canonical_value(item) for item in value]
        items.sort(key=orjson.dumps)
        return ["set", items]
    raise ProtocolIdentityError(
        f"value of type {_qualified_type(value)!r} has no canonical representation"
    )


def canonical_serialize(value: Any) -> bytes:
    """Serialize ``value`` to deterministic, type-aware UTF-8 JSON bytes."""

    # ``_canonical_value`` has already converted every supported input into a
    # JSON-only tree, normalized floats to hexadecimal strings and sorted all
    # unordered containers.  orjson therefore emits the same compact UTF-8
    # bytes as the historical stdlib call without repeating its comparatively
    # expensive Python encoder walk.
    return orjson.dumps(_canonical_value(value))


def deterministic_id(namespace: str, *parts: Any, version: str = PROTOCOL_VERSION) -> str:
    """Build a domain-separated BLAKE2b-128 hexadecimal identifier."""

    _require_non_empty(namespace, "namespace")
    _require_non_empty(version, "version")
    material = canonical_serialize((version, namespace, parts))
    return hashlib.blake2b(material, digest_size=_DIGEST_SIZE).hexdigest()


def direct_activation_id(
    request: RequestKey,
    sink: str,
    group: str,
    trigger_delivery_id: str,
) -> str:
    return deterministic_id("activation/direct", request, sink, group, trigger_delivery_id)


def prefix_activation_id(request: RequestKey, bucket_key: Any) -> str:
    return deterministic_id("activation/prefix", request, bucket_key)


def abc_activation_id(request: RequestKey, node: str) -> str:
    return deterministic_id("activation/abc", request, node, "ABC")


def event_id(
    activation_id: str,
    node: str,
    yield_ordinal: int,
) -> str:
    return deterministic_id("event", activation_id, node, yield_ordinal)


def terminal_event_id(activation_id: str, node: str) -> str:
    """Identity of an activation's no-yield terminal event.

    Terminal events do not create :class:`PathToken` objects and therefore use
    their own domain rather than borrowing a yield ordinal.
    """

    return deterministic_id("event/terminal", activation_id, node)


def delivery_id(
    event_id_value: str,
    route_id: str,
    target: str,
    group: str,
    slot: str,
    broadcast_ordinal: int = 0,
) -> str:
    return deterministic_id(
        "delivery",
        event_id_value,
        route_id,
        target,
        group,
        slot,
        broadcast_ordinal,
    )


def terminal_delivery_id(
    terminal_event_id_value: str,
    route_id: str,
    target: str,
    group: str,
    slot: str,
    broadcast_ordinal: int = 0,
) -> str:
    """Identity of one route facet of an activation-terminal event."""

    return deterministic_id(
        "delivery/terminal",
        terminal_event_id_value,
        route_id,
        target,
        group,
        slot,
        broadcast_ordinal,
    )


def occurrence_id(scope_id: str, occurrence_prefix: TokenPath) -> str:
    return deterministic_id("occurrence", scope_id, as_token_path(occurrence_prefix))


def lease_id(*parts: Any) -> str:
    return deterministic_id("lease", *parts)


# Verbose aliases make call sites read naturally and ease integration with
# compiler/runtime code without weakening the canonical APIs above.
make_direct_activation_id = direct_activation_id
make_prefix_activation_id = prefix_activation_id
make_abc_activation_id = abc_activation_id
make_event_id = event_id
make_delivery_id = delivery_id
make_terminal_event_id = terminal_event_id
make_terminal_delivery_id = terminal_delivery_id
make_occurrence_id = occurrence_id
make_lease_id = lease_id


__all__ = [
    "PROTOCOL_VERSION",
    "ProtocolIdentityError",
    "RequestKey",
    "PathToken",
    "TokenPath",
    "as_token_path",
    "canonical_serialize",
    "deterministic_id",
    "direct_activation_id",
    "prefix_activation_id",
    "abc_activation_id",
    "event_id",
    "delivery_id",
    "terminal_event_id",
    "terminal_delivery_id",
    "occurrence_id",
    "lease_id",
    "make_direct_activation_id",
    "make_prefix_activation_id",
    "make_abc_activation_id",
    "make_event_id",
    "make_delivery_id",
    "make_terminal_event_id",
    "make_terminal_delivery_id",
    "make_occurrence_id",
    "make_lease_id",
]
