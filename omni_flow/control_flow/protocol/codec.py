"""Strict, versioned JSON codec for token-path protocol events."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping as MappingABC
from typing import Any, Dict, Mapping, Set

from .events import (
    ActivationOutcome,
    ActivationSettlement,
    ActivationTerminalSettlement,
    DataEvent,
    DeliveryOutcome,
    DeliverySettlement,
    LeaseOutcome,
    LeaseSeal,
    LeaseSealBatch,
    ProtocolEvent,
    ProtocolInvariantError,
    ResultEnvelope,
    ResultKind,
    TerminalStatus,
    TerminalOutcome,
)
from .ids import PROTOCOL_VERSION, PathToken, RequestKey, TokenPath


class ProtocolCodecError(ValueError):
    """The wire value is malformed, ambiguous, or from an unknown version."""


_BASE_FIELDS = {"version", "message_type"}


def _wire_value(value: Any, location: str) -> Any:
    """Validate and detach a JSON-compatible protocol value."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolCodecError(f"{location} contains a non-finite float")
        return value
    if isinstance(value, MappingABC):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolCodecError(f"{location} contains a non-string mapping key")
            result[key] = _wire_value(item, f"{location}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_wire_value(item, f"{location}[]") for item in value]
    raise ProtocolCodecError(
        f"{location} contains unsupported value type {type(value).__name__}"
    )


def _request_to_wire(request: RequestKey) -> Dict[str, str]:
    return {"session_id": request.session_id, "gc_id": request.gc_id}


def _path_to_wire(path: TokenPath) -> list[dict[str, Any]]:
    return [
        {
            "node_key": token.node_key,
            "activation_id": token.activation_id,
            "yield_ordinal": token.yield_ordinal,
            "event_id": token.event_id,
        }
        for token in path
    ]


def event_to_wire(event: ProtocolEvent) -> Dict[str, Any]:
    """Encode an event to a detached, JSON-compatible dictionary."""

    common: dict[str, Any] = {"version": PROTOCOL_VERSION}
    if isinstance(event, DataEvent):
        common.update(
            message_type="data_event",
            request=_request_to_wire(event.request),
            event_id=event.event_id,
            delivery_id=event.delivery_id,
            activation_id=event.activation_id,
            source_node=event.source_node,
            target_node=event.target_node,
            route_id=event.route_id,
            group_id=event.group_id,
            slot_id=event.slot_id,
            path=_path_to_wire(event.path),
            payload=_wire_value(event.payload, "payload"),
            order_lane_id=event.order_lane_id,
            predecessor_delivery_id=event.predecessor_delivery_id,
            order_event_id=event.order_event_id,
            broadcast_ordinal=event.broadcast_ordinal,
            lease_id=event.lease_id,
            user_meta=_wire_value(event.user_meta, "user_meta"),
            framework_meta=_wire_value(event.framework_meta, "framework_meta"),
        )
    elif isinstance(event, DeliverySettlement):
        common.update(
            message_type="delivery_settlement",
            request=_request_to_wire(event.request),
            event_id=event.event_id,
            delivery_id=event.delivery_id,
            activation_id=event.activation_id,
            source_node=event.source_node,
            target_node=event.target_node,
            route_id=event.route_id,
            group_id=event.group_id,
            slot_id=event.slot_id,
            path=_path_to_wire(event.path),
            outcome=event.outcome.value,
            order_lane_id=event.order_lane_id,
            predecessor_delivery_id=event.predecessor_delivery_id,
            order_event_id=event.order_event_id,
            broadcast_ordinal=event.broadcast_ordinal,
            lease_id=event.lease_id,
            reason=event.reason,
            detail=_wire_value(event.detail, "detail"),
        )
    elif isinstance(event, ActivationTerminalSettlement):
        common.update(
            message_type="activation_terminal_settlement",
            request=_request_to_wire(event.request),
            event_id=event.event_id,
            delivery_id=event.delivery_id,
            activation_id=event.activation_id,
            source_node=event.source_node,
            target_node=event.target_node,
            route_id=event.route_id,
            group_id=event.group_id,
            slot_id=event.slot_id,
            path=_path_to_wire(event.path),
            outcome=event.outcome.value,
            order_lane_id=event.order_lane_id,
            predecessor_delivery_id=event.predecessor_delivery_id,
            order_event_id=event.order_event_id,
            broadcast_ordinal=event.broadcast_ordinal,
            lease_id=event.lease_id,
            reason=event.reason,
            detail=_wire_value(event.detail, "detail"),
        )
    elif isinstance(event, ActivationSettlement):
        common.update(
            message_type="activation_settlement",
            request=_request_to_wire(event.request),
            settlement_id=event.settlement_id,
            node_key=event.node_key,
            order_lane_id=event.order_lane_id,
            order_event_id=event.order_event_id,
            outcome=event.outcome.value,
            activation_ids=list(event.activation_ids),
            reason=event.reason,
        )
    elif isinstance(event, LeaseSeal):
        common.update(
            message_type="lease_seal",
            request=_request_to_wire(event.request),
            seal_id=event.seal_id,
            scope_id=event.scope_id,
            occurrence_key=event.occurrence_key,
            slot_id=event.slot_id,
            lease_id=event.lease_id,
            child_ids=list(event.child_ids),
            outcome=event.outcome.value,
            reason=event.reason,
        )
    elif isinstance(event, LeaseSealBatch):
        common.update(
            message_type="lease_seal_batch",
            request=_request_to_wire(event.request),
            batch_id=event.batch_id,
            seals=[event_to_wire(seal) for seal in event.seals],
        )
    elif isinstance(event, ResultEnvelope):
        common.update(
            message_type="result_envelope",
            request=_request_to_wire(event.request),
            result_id=event.result_id,
            sequence=event.sequence,
            kind=event.kind.value,
            data=_wire_value(event.data, "data"),
            success=event.success,
            terminal_status=(
                event.terminal_status.value if event.terminal_status is not None else None
            ),
            error=event.error,
        )
    else:
        raise ProtocolCodecError(f"unsupported protocol event {type(event).__name__}")
    return common


def _strict_fields(value: Mapping[str, Any], expected: Set[str], location: str) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={sorted(missing)!r}")
        if extra:
            details.append(f"unknown={sorted(extra)!r}")
        raise ProtocolCodecError(f"{location} fields conflict: {', '.join(details)}")


def _mapping_value(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, MappingABC):
        raise ProtocolCodecError(f"{location} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ProtocolCodecError(f"{location} keys must be strings")
    return value


def _request_from_wire(value: Any) -> RequestKey:
    obj = _mapping_value(value, "request")
    _strict_fields(obj, {"session_id", "gc_id"}, "request")
    return RequestKey(session_id=obj["session_id"], gc_id=obj["gc_id"])


def _path_from_wire(value: Any) -> TokenPath:
    if not isinstance(value, list):
        raise ProtocolCodecError("path must be an array")
    tokens = []
    for index, raw_token in enumerate(value):
        token = _mapping_value(raw_token, f"path[{index}]")
        _strict_fields(
            token,
            {"node_key", "activation_id", "yield_ordinal", "event_id"},
            f"path[{index}]",
        )
        tokens.append(
            PathToken(
                node_key=token["node_key"],
                activation_id=token["activation_id"],
                yield_ordinal=token["yield_ordinal"],
                event_id=token["event_id"],
            )
        )
    return tuple(tokens)


_FIELDS = {
    "data_event": _BASE_FIELDS | {
        "request", "event_id", "delivery_id", "activation_id", "source_node",
        "target_node", "route_id", "group_id", "slot_id", "path", "payload",
        "order_lane_id", "predecessor_delivery_id", "order_event_id",
        "broadcast_ordinal", "lease_id", "user_meta", "framework_meta",
    },
    "delivery_settlement": _BASE_FIELDS | {
        "request", "event_id", "delivery_id", "activation_id", "source_node",
        "target_node", "route_id", "group_id", "slot_id", "path", "outcome",
        "order_lane_id", "predecessor_delivery_id", "order_event_id",
        "broadcast_ordinal", "lease_id", "reason", "detail",
    },
    "activation_terminal_settlement": _BASE_FIELDS | {
        "request", "event_id", "delivery_id", "activation_id", "source_node",
        "target_node", "route_id", "group_id", "slot_id", "path", "outcome",
        "order_lane_id", "predecessor_delivery_id", "order_event_id",
        "broadcast_ordinal", "lease_id", "reason", "detail",
    },
    "activation_settlement": _BASE_FIELDS | {
        "request", "settlement_id", "node_key", "order_lane_id",
        "order_event_id", "outcome", "activation_ids", "reason",
    },
    "lease_seal": _BASE_FIELDS | {
        "request", "seal_id", "scope_id", "occurrence_key", "slot_id",
        "lease_id", "child_ids", "outcome", "reason",
    },
    "lease_seal_batch": _BASE_FIELDS | {
        "request", "batch_id", "seals",
    },
    "result_envelope": _BASE_FIELDS | {
        "request", "result_id", "sequence", "kind", "data", "success",
        "terminal_status", "error",
    },
}


def event_from_wire(value: Mapping[str, Any]) -> ProtocolEvent:
    """Decode a strict wire dictionary and re-run all model invariants."""

    obj = _mapping_value(value, "event")
    version = obj.get("version")
    if version != PROTOCOL_VERSION:
        raise ProtocolCodecError(
            f"unsupported protocol version {version!r}; expected {PROTOCOL_VERSION!r}"
        )
    message_type = obj.get("message_type")
    if message_type not in _FIELDS:
        raise ProtocolCodecError(f"unknown message_type {message_type!r}")
    _strict_fields(obj, _FIELDS[message_type], message_type)

    try:
        request = _request_from_wire(obj["request"])
        if message_type == "data_event":
            return DataEvent(
                request=request,
                event_id=obj["event_id"],
                delivery_id=obj["delivery_id"],
                activation_id=obj["activation_id"],
                source_node=obj["source_node"],
                target_node=obj["target_node"],
                route_id=obj["route_id"],
                group_id=obj["group_id"],
                slot_id=obj["slot_id"],
                path=_path_from_wire(obj["path"]),
                payload=_mapping_value(obj["payload"], "payload"),
                order_lane_id=obj["order_lane_id"],
                predecessor_delivery_id=obj["predecessor_delivery_id"],
                order_event_id=obj["order_event_id"],
                broadcast_ordinal=obj["broadcast_ordinal"],
                lease_id=obj["lease_id"],
                user_meta=_mapping_value(obj["user_meta"], "user_meta"),
                framework_meta=_mapping_value(obj["framework_meta"], "framework_meta"),
            )
        if message_type == "delivery_settlement":
            return DeliverySettlement(
                request=request,
                event_id=obj["event_id"],
                delivery_id=obj["delivery_id"],
                activation_id=obj["activation_id"],
                source_node=obj["source_node"],
                target_node=obj["target_node"],
                route_id=obj["route_id"],
                group_id=obj["group_id"],
                slot_id=obj["slot_id"],
                path=_path_from_wire(obj["path"]),
                outcome=DeliveryOutcome(obj["outcome"]),
                order_lane_id=obj["order_lane_id"],
                predecessor_delivery_id=obj["predecessor_delivery_id"],
                order_event_id=obj["order_event_id"],
                broadcast_ordinal=obj["broadcast_ordinal"],
                lease_id=obj["lease_id"],
                reason=obj["reason"],
                detail=_mapping_value(obj["detail"], "detail"),
            )
        if message_type == "activation_terminal_settlement":
            return ActivationTerminalSettlement(
                request=request,
                event_id=obj["event_id"],
                delivery_id=obj["delivery_id"],
                activation_id=obj["activation_id"],
                source_node=obj["source_node"],
                target_node=obj["target_node"],
                route_id=obj["route_id"],
                group_id=obj["group_id"],
                slot_id=obj["slot_id"],
                path=_path_from_wire(obj["path"]),
                outcome=TerminalOutcome(obj["outcome"]),
                order_lane_id=obj["order_lane_id"],
                predecessor_delivery_id=obj["predecessor_delivery_id"],
                order_event_id=obj["order_event_id"],
                broadcast_ordinal=obj["broadcast_ordinal"],
                lease_id=obj["lease_id"],
                reason=obj["reason"],
                detail=_mapping_value(obj["detail"], "detail"),
            )
        if message_type == "activation_settlement":
            if not isinstance(obj["activation_ids"], list):
                raise ProtocolCodecError("activation_ids must be an array")
            return ActivationSettlement(
                request=request,
                settlement_id=obj["settlement_id"],
                node_key=obj["node_key"],
                order_lane_id=obj["order_lane_id"],
                order_event_id=obj["order_event_id"],
                outcome=ActivationOutcome(obj["outcome"]),
                activation_ids=tuple(obj["activation_ids"]),
                reason=obj["reason"],
            )
        if message_type == "lease_seal":
            if not isinstance(obj["child_ids"], list):
                raise ProtocolCodecError("child_ids must be an array")
            return LeaseSeal(
                request=request,
                seal_id=obj["seal_id"],
                scope_id=obj["scope_id"],
                occurrence_key=obj["occurrence_key"],
                slot_id=obj["slot_id"],
                lease_id=obj["lease_id"],
                child_ids=tuple(obj["child_ids"]),
                outcome=LeaseOutcome(obj["outcome"]),
                reason=obj["reason"],
            )
        if message_type == "lease_seal_batch":
            if not isinstance(obj["seals"], list):
                raise ProtocolCodecError("seals must be an array")
            seals = tuple(event_from_wire(item) for item in obj["seals"])
            if not all(isinstance(seal, LeaseSeal) for seal in seals):
                raise ProtocolCodecError("lease seal batch contains a non-seal event")
            return LeaseSealBatch(
                request=request,
                batch_id=obj["batch_id"],
                seals=seals,
            )
        if message_type == "result_envelope":
            terminal = obj["terminal_status"]
            return ResultEnvelope(
                request=request,
                result_id=obj["result_id"],
                sequence=obj["sequence"],
                kind=ResultKind(obj["kind"]),
                data=_mapping_value(obj["data"], "data"),
                success=obj["success"],
                terminal_status=(TerminalStatus(terminal) if terminal is not None else None),
                error=obj["error"],
            )
    except ProtocolCodecError:
        raise
    except (KeyError, TypeError, ValueError, ProtocolInvariantError) as exc:
        raise ProtocolCodecError(f"invalid {message_type}: {exc}") from exc
    raise AssertionError("unreachable message type")


def encode_json(event: ProtocolEvent) -> str:
    return json.dumps(
        event_to_wire(event),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def decode_json(value: str | bytes | bytearray) -> ProtocolEvent:
    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
        raise ProtocolCodecError(f"invalid JSON: {exc}") from exc
    return event_from_wire(_mapping_value(decoded, "event"))


# Public codec API.
__all__ = [
    "ProtocolCodecError",
    "event_to_wire",
    "event_from_wire",
    "encode_json",
    "decode_json",
]
