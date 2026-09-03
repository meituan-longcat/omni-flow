"""Sealed protocol event model.

Each event class has exactly one semantic responsibility.  In particular,
payload delivery, contribution closure, activation ordering, and graph result
completion are never overloaded onto the same signal.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Tuple, TypeVar, Union

from .ids import (
    RequestKey,
    TokenPath,
    as_token_path,
    deterministic_id,
    make_delivery_id,
    make_event_id,
    make_terminal_delivery_id,
    make_terminal_event_id,
)


SYSTEM_FINISH = "__system_finish__"


class ProtocolInvariantError(ValueError):
    """An internally inconsistent or conflicting protocol value was observed."""


_DERIVED_ID_CAPABILITY = object()
_DERIVED_ID_CONTEXT: ContextVar[object | None] = ContextVar(
    "control_flow_derived_id_context", default=None
)
_EventT = TypeVar("_EventT")


def _construct_with_derived_ids(factory, /, **kwargs: Any) -> _EventT:
    token = _DERIVED_ID_CONTEXT.set(_DERIVED_ID_CAPABILITY)
    try:
        return factory(**kwargs)
    finally:
        _DERIVED_ID_CONTEXT.reset(token)


def _has_derived_ids() -> bool:
    return _DERIVED_ID_CONTEXT.get() is _DERIVED_ID_CAPABILITY


class DeliveryOutcome(str, Enum):
    SKIPPED = "SKIPPED"
    UNREACHABLE = "UNREACHABLE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TerminalOutcome(str, Enum):
    """Outcome of an activation terminal that produced no yield token."""

    SUCCESS = "SUCCESS"
    EMPTY = "EMPTY"
    SKIPPED = "SKIPPED"
    UNREACHABLE = "UNREACHABLE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ActivationOutcome(str, Enum):
    DONE = "DONE"
    SKIPPED = "SKIPPED"
    IMPOSSIBLE = "IMPOSSIBLE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class LeaseOutcome(str, Enum):
    SUCCESS = "SUCCESS"
    EMPTY = "EMPTY"
    SKIPPED = "SKIPPED"
    UNREACHABLE = "UNREACHABLE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ResultKind(str, Enum):
    WAIT = "wait"
    BUSINESS_FINISH = "finish"
    ERROR = "error"
    SYSTEM_FINISH = "system_finish"


class TerminalStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ProtocolInvariantError(f"{name} must be a non-empty string")


def _optional_text(value: Optional[str], name: str) -> None:
    if value is not None:
        _text(value, name)


def _non_negative(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolInvariantError(f"{name} must be a non-negative integer")


def _mapping(value: Mapping[str, Any], name: str) -> None:
    if not isinstance(value, Mapping):
        raise ProtocolInvariantError(f"{name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ProtocolInvariantError(f"{name} keys must be strings")


@dataclass(frozen=True, slots=True)
class DataEvent:
    """A successful business payload delivery to one group/slot facet."""

    request: RequestKey
    event_id: str
    delivery_id: str
    activation_id: str
    source_node: str
    target_node: str
    route_id: str
    group_id: str
    slot_id: str
    path: TokenPath
    payload: Mapping[str, Any]
    order_lane_id: str
    predecessor_delivery_id: Optional[str]
    order_event_id: Optional[str]
    broadcast_ordinal: int = 0
    lease_id: Optional[str] = None
    user_meta: Mapping[str, Any] = field(default_factory=dict)
    framework_meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        for name in (
            "event_id", "delivery_id", "activation_id", "source_node",
            "target_node", "route_id", "group_id", "slot_id", "order_lane_id",
        ):
            _text(getattr(self, name), name)
        _optional_text(self.predecessor_delivery_id, "predecessor_delivery_id")
        _optional_text(self.order_event_id, "order_event_id")
        _optional_text(self.lease_id, "lease_id")
        _non_negative(self.broadcast_ordinal, "broadcast_ordinal")
        path = as_token_path(self.path)
        object.__setattr__(self, "path", path)
        if not path:
            raise ProtocolInvariantError("DataEvent path cannot be empty")
        tail = path[-1]
        if tail.node_key != self.source_node:
            raise ProtocolInvariantError("path tail node does not match source_node")
        if tail.activation_id != self.activation_id:
            raise ProtocolInvariantError("path tail activation does not match activation_id")
        if tail.event_id != self.event_id:
            raise ProtocolInvariantError("path tail event does not match event_id")
        if not _has_derived_ids():
            expected_event = make_event_id(
                self.activation_id, self.source_node, tail.yield_ordinal
            )
            if self.event_id != expected_event:
                raise ProtocolInvariantError("event_id is not canonical for the path tail")
            expected_delivery = make_delivery_id(
                self.event_id,
                self.route_id,
                self.target_node,
                self.group_id,
                self.slot_id,
                self.broadcast_ordinal,
            )
            if self.delivery_id != expected_delivery:
                raise ProtocolInvariantError("delivery_id is not canonical for this route facet")
        if self.predecessor_delivery_id == self.delivery_id:
            raise ProtocolInvariantError("a delivery cannot be its own predecessor")
        _mapping(self.payload, "payload")
        _mapping(self.user_meta, "user_meta")
        _mapping(self.framework_meta, "framework_meta")

    @property
    def message_id(self) -> str:
        return self.delivery_id

    @property
    def dedup_key(self) -> str:
        return f"delivery:{self.delivery_id}"


@dataclass(frozen=True, slots=True)
class DeliverySettlement:
    """Settlement of one route facet belonging to an actual yield event.

    The path therefore ends in the source yield's token.  Zero-yield
    activations must use :class:`ActivationTerminalSettlement` instead.
    """

    request: RequestKey
    event_id: str
    delivery_id: str
    activation_id: str
    source_node: str
    target_node: str
    route_id: str
    group_id: str
    slot_id: str
    path: TokenPath
    outcome: DeliveryOutcome
    order_lane_id: str
    predecessor_delivery_id: Optional[str]
    order_event_id: Optional[str]
    broadcast_ordinal: int = 0
    lease_id: Optional[str] = None
    reason: Optional[str] = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        if not isinstance(self.outcome, DeliveryOutcome):
            raise ProtocolInvariantError("outcome must be a DeliveryOutcome")
        for name in (
            "event_id", "delivery_id", "activation_id", "source_node",
            "target_node", "route_id", "group_id", "slot_id", "order_lane_id",
        ):
            _text(getattr(self, name), name)
        _optional_text(self.predecessor_delivery_id, "predecessor_delivery_id")
        _optional_text(self.order_event_id, "order_event_id")
        _optional_text(self.lease_id, "lease_id")
        _optional_text(self.reason, "reason")
        _non_negative(self.broadcast_ordinal, "broadcast_ordinal")
        path = as_token_path(self.path)
        object.__setattr__(self, "path", path)
        if not path:
            raise ProtocolInvariantError("DeliverySettlement path cannot be empty")
        tail = path[-1]
        if (
            tail.node_key != self.source_node
            or tail.activation_id != self.activation_id
            or tail.event_id != self.event_id
        ):
            raise ProtocolInvariantError("settlement identity does not match path tail")
        if self.event_id != make_event_id(
            self.activation_id, self.source_node, tail.yield_ordinal
        ):
            raise ProtocolInvariantError("event_id is not canonical for the path tail")
        if self.delivery_id != make_delivery_id(
            self.event_id,
            self.route_id,
            self.target_node,
            self.group_id,
            self.slot_id,
            self.broadcast_ordinal,
        ):
            raise ProtocolInvariantError("delivery_id is not canonical for this route facet")
        if self.predecessor_delivery_id == self.delivery_id:
            raise ProtocolInvariantError("a delivery cannot be its own predecessor")
        if self.outcome is DeliveryOutcome.FAILED and not self.reason:
            raise ProtocolInvariantError("FAILED settlement requires a reason")
        _mapping(self.detail, "detail")

    @property
    def message_id(self) -> str:
        return self.delivery_id

    @property
    def dedup_key(self) -> str:
        return f"delivery:{self.delivery_id}"


@dataclass(frozen=True, slots=True)
class ActivationTerminalSettlement:
    """A no-payload terminal facet for an activation that yielded no event.

    Its path is the inherited inbound/base path and may be empty.  No token is
    appended.  The terminal event and delivery identities use independent
    canonical domains, so ordinal 0 can never be confused with zero yields.
    """

    request: RequestKey
    event_id: str
    delivery_id: str
    activation_id: str
    source_node: str
    target_node: str
    route_id: str
    group_id: str
    slot_id: str
    path: TokenPath
    outcome: TerminalOutcome
    order_lane_id: str
    predecessor_delivery_id: Optional[str]
    order_event_id: Optional[str]
    broadcast_ordinal: int = 0
    lease_id: Optional[str] = None
    reason: Optional[str] = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        if not isinstance(self.outcome, TerminalOutcome):
            raise ProtocolInvariantError("outcome must be a TerminalOutcome")
        for name in (
            "event_id", "delivery_id", "activation_id", "source_node",
            "target_node", "route_id", "group_id", "slot_id", "order_lane_id",
        ):
            _text(getattr(self, name), name)
        _optional_text(self.predecessor_delivery_id, "predecessor_delivery_id")
        _optional_text(self.order_event_id, "order_event_id")
        _optional_text(self.lease_id, "lease_id")
        _optional_text(self.reason, "reason")
        _non_negative(self.broadcast_ordinal, "broadcast_ordinal")
        object.__setattr__(self, "path", as_token_path(self.path))
        expected_event = make_terminal_event_id(self.activation_id, self.source_node)
        if self.event_id != expected_event:
            raise ProtocolInvariantError("terminal event_id is not canonical")
        expected_delivery = make_terminal_delivery_id(
            self.event_id,
            self.route_id,
            self.target_node,
            self.group_id,
            self.slot_id,
            self.broadcast_ordinal,
        )
        if self.delivery_id != expected_delivery:
            raise ProtocolInvariantError("terminal delivery_id is not canonical")
        if self.predecessor_delivery_id == self.delivery_id:
            raise ProtocolInvariantError("a delivery cannot be its own predecessor")
        if self.outcome in (TerminalOutcome.FAILED, TerminalOutcome.CANCELLED) and not self.reason:
            raise ProtocolInvariantError(
                f"{self.outcome.value} terminal settlement requires a reason"
            )
        _mapping(self.detail, "detail")

    @property
    def message_id(self) -> str:
        return self.delivery_id

    @property
    def dedup_key(self) -> str:
        return f"delivery:{self.delivery_id}"


@dataclass(frozen=True, slots=True)
class ActivationSettlement:
    """Settlement of one SLB order-event barrier."""

    request: RequestKey
    settlement_id: str
    node_key: str
    order_lane_id: str
    order_event_id: str
    outcome: ActivationOutcome
    activation_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        if not isinstance(self.outcome, ActivationOutcome):
            raise ProtocolInvariantError("outcome must be an ActivationOutcome")
        for name in ("settlement_id", "node_key", "order_lane_id", "order_event_id"):
            _text(getattr(self, name), name)
        _optional_text(self.reason, "reason")
        activations = tuple(self.activation_ids)
        if not all(isinstance(item, str) and item for item in activations):
            raise ProtocolInvariantError("activation_ids must contain non-empty strings")
        if len(activations) != len(set(activations)):
            raise ProtocolInvariantError("activation_ids contains duplicates")
        object.__setattr__(self, "activation_ids", activations)
        expected = deterministic_id(
            "activation-settlement",
            self.request,
            self.node_key,
            self.order_lane_id,
            self.order_event_id,
        )
        if self.settlement_id != expected:
            raise ProtocolInvariantError("settlement_id is not canonical")
        if self.outcome is ActivationOutcome.FAILED and not self.reason:
            raise ProtocolInvariantError("FAILED activation settlement requires a reason")

    @property
    def message_id(self) -> str:
        return self.settlement_id

    @property
    def dedup_key(self) -> str:
        return f"activation-settlement:{self.settlement_id}"


@dataclass(frozen=True, slots=True)
class LeaseSeal:
    """Self-contained declaration that a holder will create no further children."""

    request: RequestKey
    seal_id: str
    scope_id: str
    occurrence_key: str
    slot_id: str
    lease_id: str
    child_ids: Tuple[str, ...]
    outcome: LeaseOutcome
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        if not isinstance(self.outcome, LeaseOutcome):
            raise ProtocolInvariantError("outcome must be a LeaseOutcome")
        for name in (
            "seal_id", "scope_id", "occurrence_key", "slot_id", "lease_id",
        ):
            _text(getattr(self, name), name)
        _optional_text(self.reason, "reason")
        if not isinstance(self.child_ids, tuple):
            raise ProtocolInvariantError("child_ids must be a tuple")
        for child_id in self.child_ids:
            _text(child_id, "child_id")
            if child_id == self.lease_id:
                raise ProtocolInvariantError("a lease cannot contain itself as a child")
        if len(self.child_ids) != len(set(self.child_ids)):
            raise ProtocolInvariantError("child_ids contains duplicates")
        if self.child_ids != tuple(sorted(self.child_ids)):
            raise ProtocolInvariantError("child_ids must use canonical sorted order")
        if not _has_derived_ids():
            expected = deterministic_id("lease-seal", self.request, self.lease_id)
            if self.seal_id != expected:
                raise ProtocolInvariantError("seal_id is not canonical")
        if self.outcome is LeaseOutcome.FAILED and not self.reason:
            raise ProtocolInvariantError("FAILED lease seal requires a reason")

    @property
    def message_id(self) -> str:
        return self.seal_id

    @property
    def dedup_key(self) -> str:
        return f"lease-seal:{self.seal_id}"


@dataclass(frozen=True, slots=True)
class LeaseSealBatch:
    """One transport/replay unit containing independent canonical seals."""

    request: RequestKey
    batch_id: str
    seals: Tuple[LeaseSeal, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        _text(self.batch_id, "batch_id")
        if not isinstance(self.seals, tuple) or not self.seals:
            raise ProtocolInvariantError("lease seal batch must be a non-empty tuple")
        if not all(isinstance(seal, LeaseSeal) for seal in self.seals):
            raise ProtocolInvariantError("lease seal batch contains a non-seal value")
        if any(seal.request != self.request for seal in self.seals):
            raise ProtocolInvariantError("lease seal batch crosses RequestKey boundaries")
        lease_ids = tuple(seal.lease_id for seal in self.seals)
        if len(lease_ids) != len(set(lease_ids)):
            raise ProtocolInvariantError("lease seal batch contains duplicate leases")
        if not _has_derived_ids():
            expected = deterministic_id(
                "lease-seal-batch",
                self.request,
                tuple(seal.seal_id for seal in self.seals),
            )
            if self.batch_id != expected:
                raise ProtocolInvariantError("batch_id is not canonical")

    @property
    def message_id(self) -> str:
        return self.batch_id

    @property
    def dedup_key(self) -> str:
        return f"lease-seal-batch:{self.batch_id}"


@dataclass(frozen=True, slots=True)
class ResultEnvelope:
    """One ordered graph-call result; it never participates in token paths."""

    request: RequestKey
    result_id: str
    sequence: int
    kind: ResultKind
    data: Mapping[str, Any] = field(default_factory=dict)
    success: Optional[bool] = None
    terminal_status: Optional[TerminalStatus] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, RequestKey):
            raise ProtocolInvariantError("request must be a RequestKey")
        if not isinstance(self.kind, ResultKind):
            raise ProtocolInvariantError("kind must be a ResultKind")
        if self.terminal_status is not None and not isinstance(
            self.terminal_status, TerminalStatus
        ):
            raise ProtocolInvariantError("terminal_status must be a TerminalStatus")
        if self.success is not None and not isinstance(self.success, bool):
            raise ProtocolInvariantError("success must be a bool or None")
        _text(self.result_id, "result_id")
        _non_negative(self.sequence, "sequence")
        _mapping(self.data, "data")
        _optional_text(self.error, "error")
        if not _has_derived_ids():
            expected = deterministic_id("result", self.request, self.sequence, self.kind)
            if self.result_id != expected:
                raise ProtocolInvariantError("result_id is not canonical")
        if self.kind is ResultKind.SYSTEM_FINISH:
            if dict(self.data) != {SYSTEM_FINISH: []}:
                raise ProtocolInvariantError("SYSTEM_FINISH has an invalid data payload")
            if self.terminal_status is None or self.success is None:
                raise ProtocolInvariantError(
                    "SYSTEM_FINISH requires terminal_status and success"
                )
            expected_success = self.terminal_status is TerminalStatus.SUCCEEDED
            if self.success is not expected_success:
                raise ProtocolInvariantError(
                    "SYSTEM_FINISH success conflicts with terminal_status"
                )
            if self.terminal_status is not TerminalStatus.SUCCEEDED and not self.error:
                raise ProtocolInvariantError(
                    "failed/cancelled SYSTEM_FINISH requires an error or reason"
                )
        else:
            if self.terminal_status is not None:
                raise ProtocolInvariantError(
                    "only SYSTEM_FINISH may carry terminal_status"
                )
            if self.kind is ResultKind.ERROR and not self.error:
                raise ProtocolInvariantError("error result requires error")

    @property
    def message_id(self) -> str:
        return self.result_id

    @property
    def dedup_key(self) -> str:
        return f"result:{self.result_id}"


ProtocolEvent = Union[
    DataEvent,
    DeliverySettlement,
    ActivationTerminalSettlement,
    ActivationSettlement,
    LeaseSeal,
    LeaseSealBatch,
    ResultEnvelope,
]


def _make_derived_data_event(**kwargs: Any) -> DataEvent:
    """Construct a locally derived DataEvent without re-hashing its IDs."""

    return _construct_with_derived_ids(DataEvent, **kwargs)


def make_activation_terminal_settlement(
    *,
    request: RequestKey,
    activation_id: str,
    source_node: str,
    target_node: str,
    route_id: str,
    group_id: str,
    slot_id: str,
    path: TokenPath,
    outcome: TerminalOutcome,
    order_lane_id: str,
    predecessor_delivery_id: Optional[str],
    order_event_id: Optional[str],
    broadcast_ordinal: int = 0,
    lease_id: Optional[str] = None,
    reason: Optional[str] = None,
    detail: Mapping[str, Any] | None = None,
) -> ActivationTerminalSettlement:
    event_identity = make_terminal_event_id(activation_id, source_node)
    delivery_identity = make_terminal_delivery_id(
        event_identity,
        route_id,
        target_node,
        group_id,
        slot_id,
        broadcast_ordinal,
    )
    return ActivationTerminalSettlement(
        request=request,
        event_id=event_identity,
        delivery_id=delivery_identity,
        activation_id=activation_id,
        source_node=source_node,
        target_node=target_node,
        route_id=route_id,
        group_id=group_id,
        slot_id=slot_id,
        path=path,
        outcome=outcome,
        order_lane_id=order_lane_id,
        predecessor_delivery_id=predecessor_delivery_id,
        order_event_id=order_event_id,
        broadcast_ordinal=broadcast_ordinal,
        lease_id=lease_id,
        reason=reason,
        detail={} if detail is None else detail,
    )


def make_activation_settlement(
    *,
    request: RequestKey,
    node_key: str,
    order_lane_id: str,
    order_event_id: str,
    outcome: ActivationOutcome,
    activation_ids: Tuple[str, ...] = (),
    reason: Optional[str] = None,
) -> ActivationSettlement:
    settlement_id = deterministic_id(
        "activation-settlement", request, node_key, order_lane_id, order_event_id
    )
    return ActivationSettlement(
        request=request,
        settlement_id=settlement_id,
        node_key=node_key,
        order_lane_id=order_lane_id,
        order_event_id=order_event_id,
        outcome=outcome,
        activation_ids=activation_ids,
        reason=reason,
    )


def make_lease_seal(
    *,
    request: RequestKey,
    scope_id: str,
    occurrence_key: str,
    slot_id: str,
    lease_id: str,
    child_ids: Tuple[str, ...],
    outcome: LeaseOutcome,
    reason: Optional[str] = None,
) -> LeaseSeal:
    canonical_children = tuple(sorted(child_ids))
    return _construct_with_derived_ids(
        LeaseSeal,
        request=request,
        seal_id=deterministic_id("lease-seal", request, lease_id),
        scope_id=scope_id,
        occurrence_key=occurrence_key,
        slot_id=slot_id,
        lease_id=lease_id,
        child_ids=canonical_children,
        outcome=outcome,
        reason=reason,
    )


def make_lease_seal_batch(
    *,
    request: RequestKey,
    seals: Tuple[LeaseSeal, ...],
) -> LeaseSealBatch:
    return _construct_with_derived_ids(
        LeaseSealBatch,
        request=request,
        batch_id=deterministic_id(
            "lease-seal-batch",
            request,
            tuple(seal.seal_id for seal in seals),
        ),
        seals=seals,
    )


def make_result(
    *,
    request: RequestKey,
    sequence: int,
    kind: ResultKind,
    data: Mapping[str, Any],
    error: Optional[str] = None,
) -> ResultEnvelope:
    if kind is ResultKind.SYSTEM_FINISH:
        raise ProtocolInvariantError("use make_system_finish for SYSTEM_FINISH")
    return _construct_with_derived_ids(
        ResultEnvelope,
        request=request,
        result_id=deterministic_id("result", request, sequence, kind),
        sequence=sequence,
        kind=kind,
        data=data,
        error=error,
    )


def make_system_finish(
    *,
    request: RequestKey,
    sequence: int,
    terminal_status: TerminalStatus,
    error: Optional[str] = None,
) -> ResultEnvelope:
    return _construct_with_derived_ids(
        ResultEnvelope,
        request=request,
        result_id=deterministic_id(
            "result", request, sequence, ResultKind.SYSTEM_FINISH
        ),
        sequence=sequence,
        kind=ResultKind.SYSTEM_FINISH,
        data={SYSTEM_FINISH: []},
        success=terminal_status is TerminalStatus.SUCCEEDED,
        terminal_status=terminal_status,
        error=error,
    )


__all__ = [
    "SYSTEM_FINISH",
    "ProtocolInvariantError",
    "DeliveryOutcome",
    "TerminalOutcome",
    "ActivationOutcome",
    "LeaseOutcome",
    "ResultKind",
    "TerminalStatus",
    "DataEvent",
    "DeliverySettlement",
    "ActivationTerminalSettlement",
    "ActivationSettlement",
    "LeaseSeal",
    "LeaseSealBatch",
    "ResultEnvelope",
    "ProtocolEvent",
    "make_activation_terminal_settlement",
    "make_activation_settlement",
    "make_lease_seal",
    "make_lease_seal_batch",
    "make_result",
    "make_system_finish",
]
