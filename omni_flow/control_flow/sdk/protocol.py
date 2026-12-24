"""Protocol enums and explicit Python serialization boundaries."""
from __future__ import annotations

from typing import Any, Tuple
from omni_flow.control_flow import native
PROTOCOL_VERSION = 'token-path/v1'

# Canonical control-plane route paths (single Python source mirroring
# control_flow/src/protocol/constants.rs) and SDK scope limits.
ROUTE_OMNI_FLOW = '/_omni_flow_'
ROUTE_CONTROL_FLOW_SETTLEMENT = '/_control_flow_settlement_'
ROUTE_CONTROL_FLOW_LEASE = '/_control_flow_lease_'
ROUTE_CONTROL_FLOW_WORK = '/_control_flow_work_'
ROUTE_GRAPH_CALL_CALLBACK = '/_graph_call_callback_'
ROUTE_CANCEL_GRAPH_CALL = '/_cancel_graph_call_'
ROUTE_STATUS = '/_role_status_'
ROUTE_DRAIN = '/_role_drain_'
ROUTE_NATIVE_SNAPSHOT = '/_native_snapshot_'
ROUTE_TIMELINE_CTRL = '/_timeline_ctrl_'
ROUTE_TIMELINE_DUMP = '/_timeline_dump_'
ROUTE_TIMELINE_REQUEST_TRACE = '/_timeline_request_trace_'
MAX_QUARANTINED_RESOURCE_SCOPES = 1024
ProtocolIdentityError = ValueError
RequestKey = native().RequestKey
TokenPath = Tuple['PathToken', ...]

def as_token_path(path):
    return native().protocol_path(path)

canonical_serialize = native().protocol_canonical
_canonical_value = native().protocol_canonical_value

def deterministic_id(namespace, *parts, version=PROTOCOL_VERSION):
    return native().protocol_identity(namespace, parts, version)



PathToken = native().PathToken

def direct_activation_id(request: RequestKey, sink: str, group: str, trigger_delivery_id: str) -> str:
    return native().protocol_identity('activation/direct', (request, sink, group, trigger_delivery_id))

def prefix_activation_id(request: RequestKey, bucket_key: Any) -> str:
    return native().protocol_identity('activation/prefix', (request, bucket_key))

def abc_activation_id(request: RequestKey, node: str) -> str:
    return native().protocol_identity('activation/abc', (request, node, 'ABC'))

def event_id(activation_id: str, node: str, yield_ordinal: int) -> str:
    return native().protocol_identity('event', (activation_id, node, yield_ordinal))

def terminal_event_id(activation_id: str, node: str) -> str:
    return native().protocol_identity('event/terminal', (activation_id, node))

def delivery_id(event_id_value: str, route_id: str, target: str, group: str, slot: str, broadcast_ordinal: int=0) -> str:
    return native().protocol_identity('delivery', (event_id_value, route_id, target, group, slot, broadcast_ordinal))

def terminal_delivery_id(terminal_event_id_value: str, route_id: str, target: str, group: str, slot: str, broadcast_ordinal: int=0) -> str:
    return native().protocol_identity('delivery/terminal', (terminal_event_id_value, route_id, target, group, slot, broadcast_ordinal))

occurrence_id = native().protocol_occurrence_id

def lease_id(*parts: Any) -> str:
    return native().protocol_identity('lease', parts)

make_direct_activation_id = direct_activation_id

make_prefix_activation_id = prefix_activation_id

make_abc_activation_id = abc_activation_id

make_event_id = event_id

make_delivery_id = delivery_id

make_terminal_event_id = terminal_event_id

make_terminal_delivery_id = terminal_delivery_id

make_occurrence_id = occurrence_id

make_lease_id = lease_id


from enum import Enum

class PathOrder(str, Enum):
    BEFORE = 'BEFORE'
    AFTER = 'AFTER'
    EQUIVALENT = 'EQUIVALENT'
    INCOMPARABLE = 'INCOMPARABLE'

PathOrderingError = native().ProtocolInvariantError

def compare_paths(left, right):
    return PathOrder(native().protocol_compare_paths(left, right))

longest_common_prefix = native().protocol_lcp

def path_precedes(left, right):
    return compare_paths(left, right) is PathOrder.BEFORE

def stable_topological_sort(items, *, path_of=None, arrival_index_of=None):
    return native().protocol_sort(items, path_of, arrival_index_of)


import json
from typing import Union
SYSTEM_FINISH = '__system_finish__'
ProtocolInvariantError = native().ProtocolInvariantError


class DeliveryOutcome(str, Enum):
    SKIPPED = 'SKIPPED'
    UNREACHABLE = 'UNREACHABLE'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'

class TerminalOutcome(str, Enum):
    """Outcome of an activation terminal that produced no yield token."""
    SUCCESS = 'SUCCESS'
    EMPTY = 'EMPTY'
    SKIPPED = 'SKIPPED'
    UNREACHABLE = 'UNREACHABLE'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'

class ActivationOutcome(str, Enum):
    DONE = 'DONE'
    SKIPPED = 'SKIPPED'
    IMPOSSIBLE = 'IMPOSSIBLE'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'

class LeaseOutcome(str, Enum):
    SUCCESS = 'SUCCESS'
    EMPTY = 'EMPTY'
    SKIPPED = 'SKIPPED'
    UNREACHABLE = 'UNREACHABLE'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'

class ResultKind(str, Enum):
    WAIT = 'wait'
    BUSINESS_FINISH = 'finish'
    ERROR = 'error'
    SYSTEM_FINISH = 'system_finish'

class TerminalStatus(str, Enum):
    SUCCEEDED = 'SUCCEEDED'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'

from omni_flow.control_flow._native import DataEvent, DeliverySettlement, ActivationTerminalSettlement, ActivationSettlement, LeaseSeal, LeaseSealBatch, WorkBatch, ResultEnvelope

ProtocolEvent = Union[WorkBatch, DataEvent, DeliverySettlement, ActivationTerminalSettlement, ActivationSettlement, LeaseSeal, LeaseSealBatch, ResultEnvelope]

from omni_flow.control_flow._native import make_activation_terminal_settlement, make_activation_settlement, make_lease_seal, make_lease_seal_batch, make_result, make_system_finish


from omni_flow.control_flow._native import ProtocolCodecError

def event_to_wire(event):
    try:
        return native().protocol_to_wire(event)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProtocolCodecError(str(exc)) from exc

def event_from_wire(wire):
    try:
        return native().protocol_from_wire(wire)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProtocolCodecError(str(exc)) from exc

def encode_json(event):
    return json.dumps(event_to_wire(event), ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'), sort_keys=True)

def decode_json(value):
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError, UnicodeDecodeError) as exc:
        raise ProtocolCodecError(f'invalid JSON: {exc}') from exc
    return event_from_wire(decoded)



__all__ = [
    "PROTOCOL_VERSION",
    "PathToken",
    "ProtocolIdentityError",
    "RequestKey",
    "TokenPath",
    "abc_activation_id",
    "as_token_path",
    "canonical_serialize",
    "delivery_id",
    "deterministic_id",
    "direct_activation_id",
    "event_id",
    "lease_id",
    "occurrence_id",
    "prefix_activation_id",
    "make_abc_activation_id",
    "make_delivery_id",
    "make_direct_activation_id",
    "make_event_id",
    "make_lease_id",
    "make_occurrence_id",
    "make_prefix_activation_id",
    "terminal_delivery_id",
    "terminal_event_id",
    "make_terminal_delivery_id",
    "make_terminal_event_id",
    "PathOrder",
    "PathOrderingError",
    "compare_paths",
    "longest_common_prefix",
    "path_precedes",
    "stable_topological_sort",
    "SYSTEM_FINISH",
    "ActivationOutcome",
    "ActivationSettlement",
    "ActivationTerminalSettlement",
    "DataEvent",
    "DeliveryOutcome",
    "DeliverySettlement",
    "LeaseOutcome",
    "LeaseSeal",
    "LeaseSealBatch",
    "ProtocolEvent",
    "WorkBatch",
    "ProtocolInvariantError",
    "ResultEnvelope",
    "ResultKind",
    "TerminalStatus",
    "TerminalOutcome",
    "make_activation_terminal_settlement",
    "make_activation_settlement",
    "make_lease_seal",
    "make_lease_seal_batch",
    "make_result",
    "make_system_finish",
    "ProtocolCodecError",
    "decode_json",
    "encode_json",
    "event_from_wire",
    "event_to_wire",
]
