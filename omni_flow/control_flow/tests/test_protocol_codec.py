from __future__ import annotations

from dataclasses import replace

import pytest

from omni_flow.control_flow.protocol import codec as protocol_codec
from omni_flow.control_flow.transport import models as transport_models
from omni_flow.control_flow.protocol.codec import (
    ProtocolCodecError,
    decode_json,
    encode_json,
    event_from_wire,
    event_to_wire,
)
from omni_flow.control_flow.protocol.events import (
    ActivationOutcome,
    ActivationTerminalSettlement,
    DataEvent,
    DeliveryOutcome,
    DeliverySettlement,
    LeaseOutcome,
    ProtocolInvariantError,
    ResultKind,
    TerminalStatus,
    TerminalOutcome,
    make_activation_terminal_settlement,
    make_activation_settlement,
    make_lease_seal,
    make_lease_seal_batch,
    make_result,
    make_system_finish,
)
from omni_flow.control_flow.protocol.ids import (
    PROTOCOL_VERSION,
    PathToken,
    RequestKey,
    delivery_id,
    event_id,
)
from omni_flow.control_flow.protocol.inbox import DedupInbox
from omni_flow.control_flow.execution.models import OrderMembership


def test_removed_zero_reference_aliases_are_not_public_module_symbols():
    for name in ("to_wire", "from_wire", "dumps", "loads"):
        assert not hasattr(protocol_codec, name)
    assert not hasattr(transport_models, "CancelHandlerResult")


def _data() -> DataEvent:
    request = RequestKey("会话", "gc-1")
    activation = "activation"
    eid = event_id(activation, "A", 2)
    did = delivery_id(eid, "route", "B", "group", "slot", 1)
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
        path=(PathToken("A", activation, 2, eid),),
        payload={"文本": "你好", "values": [1, 2.5, None]},
        order_lane_id="lane",
        predecessor_delivery_id="prior-delivery",
        order_event_id="order-event",
        broadcast_ordinal=1,
        lease_id="lease",
        user_meta={"user": True},
        framework_meta={
            "attempt": 1,
            "order_memberships": [
                OrderMembership(
                    scope_id="B#group",
                    slot_id="slot",
                    sink_node="B",
                    target_slice=("A", "B"),
                    lane_id="PREFIX::A->B",
                    order_event_id=eid,
                    predecessor_order_event_id="prior-order-event",
                    expected_groups=("group", "parallel-group"),
                ).to_wire(),
            ],
        },
    )


def _all_events():
    data = _data()
    request = data.request
    yield data
    yield DeliverySettlement(
        request=request,
        event_id=data.event_id,
        delivery_id=data.delivery_id,
        activation_id=data.activation_id,
        source_node=data.source_node,
        target_node=data.target_node,
        route_id=data.route_id,
        group_id=data.group_id,
        slot_id=data.slot_id,
        path=data.path,
        outcome=DeliveryOutcome.UNREACHABLE,
        order_lane_id=data.order_lane_id,
        predecessor_delivery_id=data.predecessor_delivery_id,
        order_event_id=data.order_event_id,
        broadcast_ordinal=data.broadcast_ordinal,
        lease_id=data.lease_id,
        reason="branch absent",
        detail={"node": "A"},
    )
    yield make_activation_terminal_settlement(
        request=request,
        activation_id="zero-yield-activation",
        source_node="ZeroYield",
        target_node="Sink",
        route_id="zero-sink",
        group_id="group",
        slot_id="slot",
        path=(),
        outcome=TerminalOutcome.CANCELLED,
        order_lane_id="zero-lane",
        predecessor_delivery_id=None,
        order_event_id="zero-terminal",
        reason="cancelled",
    )
    yield make_activation_settlement(
        request=request,
        node_key="SLB",
        order_lane_id="lane",
        order_event_id="order-event",
        outcome=ActivationOutcome.DONE,
        activation_ids=("one",),
    )
    parent_seal = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occurrence",
        slot_id="slot",
        lease_id="parent",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    yield parent_seal
    yield make_lease_seal_batch(
        request=request,
        seals=(
            parent_seal,
            make_lease_seal(
                request=request,
                scope_id="scope",
                occurrence_key="occurrence",
                slot_id="slot",
                lease_id="sibling",
                child_ids=(),
                outcome=LeaseOutcome.SUCCESS,
            ),
        ),
    )
    yield make_result(
        request=request,
        sequence=0,
        kind=ResultKind.BUSINESS_FINISH,
        data={"image": "ready"},
    )
    yield make_system_finish(
        request=request,
        sequence=1,
        terminal_status=TerminalStatus.FAILED,
        error="boom",
    )


@pytest.mark.parametrize("event", list(_all_events()))
def test_wire_dict_and_json_roundtrip_every_signal(event) -> None:
    wire = event_to_wire(event)
    assert wire["version"] == PROTOCOL_VERSION
    assert event_from_wire(wire) == event
    assert decode_json(encode_json(event)) == event


def test_codec_rejects_unknown_version_type_extra_and_missing_fields() -> None:
    wire = event_to_wire(_data())
    for key, value, match in (
        ("version", "token-path/v999", "unsupported protocol version"),
        ("message_type", "arrived", "unknown message_type"),
    ):
        changed = dict(wire)
        changed[key] = value
        with pytest.raises(ProtocolCodecError, match=match):
            event_from_wire(changed)

    extra = dict(wire)
    extra["ctrl_kind"] = "ARRIVED"
    with pytest.raises(ProtocolCodecError, match="unknown"):
        event_from_wire(extra)

    missing = dict(wire)
    del missing["path"]
    with pytest.raises(ProtocolCodecError, match="missing"):
        event_from_wire(missing)


def test_codec_rejects_conflicting_discriminator_fields() -> None:
    wire = event_to_wire(_data())
    wire["message_type"] = "lease_seal"
    with pytest.raises(ProtocolCodecError, match="fields conflict"):
        event_from_wire(wire)


def test_codec_rejects_removed_lease_wire_shape() -> None:
    request = RequestKey("lease-wire", "gc")
    seal = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occurrence",
        slot_id="slot",
        lease_id="root",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    old_seal = event_to_wire(seal)
    old_seal.update(
        holder_id="root",
        child_count=1,
        children_digest="0" * 32,
    )
    with pytest.raises(ProtocolCodecError, match="unknown"):
        event_from_wire(old_seal)

    with pytest.raises(ProtocolCodecError, match="unknown message_type"):
        event_from_wire(
            {"version": PROTOCOL_VERSION, "message_type": "lease_declare"}
        )


def test_codec_rejects_non_json_payload_and_invalid_json() -> None:
    data = replace(_data(), payload={"bad": object()})
    with pytest.raises(ProtocolCodecError, match="unsupported value type"):
        encode_json(data)
    with pytest.raises(ProtocolCodecError, match="invalid JSON"):
        decode_json("not json")
    with pytest.raises(ProtocolCodecError, match="must be an object"):
        decode_json("[]")


def test_codec_reruns_event_identity_invariants() -> None:
    wire = event_to_wire(_data())
    wire["delivery_id"] = "forged"
    with pytest.raises(ProtocolCodecError, match="delivery_id"):
        event_from_wire(wire)


def test_dedup_inbox_accepts_retry_and_rejects_content_conflict() -> None:
    inbox = DedupInbox()
    data = _data()
    assert inbox.accept(data) is True
    assert inbox.accept(decode_json(encode_json(data))) is False
    assert len(inbox) == 1

    with pytest.raises(ProtocolInvariantError, match="conflicting content"):
        inbox.accept(replace(data, payload={"文本": "different"}))
    assert inbox.discard_request(data.request) == 1
    assert len(inbox) == 0


def test_terminal_retry_is_idempotent_but_conflicting_outcome_fails() -> None:
    terminal = make_activation_terminal_settlement(
        request=RequestKey("s", "g"),
        activation_id="zero",
        source_node="A",
        target_node="B",
        route_id="a-b",
        group_id="group",
        slot_id="slot",
        path=(),
        outcome=TerminalOutcome.SUCCESS,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id="terminal",
    )
    inbox = DedupInbox()
    assert inbox.accept(terminal) is True
    assert inbox.accept(decode_json(encode_json(terminal))) is False
    with pytest.raises(ProtocolInvariantError, match="conflicting content"):
        inbox.accept(replace(terminal, outcome=TerminalOutcome.SKIPPED))


def test_successor_arriving_first_explicitly_references_terminal_predecessor() -> None:
    request = RequestKey("s", "g")
    terminal = make_activation_terminal_settlement(
        request=request,
        activation_id="zero",
        source_node="Producer",
        target_node="Consumer",
        route_id="producer-consumer",
        group_id="group",
        slot_id="slot",
        path=(),
        outcome=TerminalOutcome.SUCCESS,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id="zero-terminal",
    )
    successor_activation = "next-activation"
    successor_event_id = event_id(successor_activation, "Producer", 0)
    successor_delivery_id = delivery_id(
        successor_event_id,
        "producer-consumer",
        "Consumer",
        "group",
        "slot",
    )
    successor = DataEvent(
        request=request,
        event_id=successor_event_id,
        delivery_id=successor_delivery_id,
        activation_id=successor_activation,
        source_node="Producer",
        target_node="Consumer",
        route_id="producer-consumer",
        group_id="group",
        slot_id="slot",
        path=(
            PathToken("Producer", successor_activation, 0, successor_event_id),
        ),
        payload={"value": "next"},
        order_lane_id="lane",
        predecessor_delivery_id=terminal.delivery_id,
        order_event_id="next",
    )

    # The wire metadata is sufficient for the runtime ledger to park the first
    # arrival until the terminal settlement arrives; no ordinal inference is
    # needed and the empty terminal path survives the roundtrip.
    first_arrival = decode_json(encode_json(successor))
    second_arrival = decode_json(encode_json(terminal))
    assert first_arrival.predecessor_delivery_id == second_arrival.delivery_id
    assert isinstance(second_arrival, ActivationTerminalSettlement)
    assert second_arrival.path == ()


def test_payload_and_meta_wire_dict_are_detached() -> None:
    data = _data()
    wire = event_to_wire(data)
    wire["payload"]["文本"] = "mutated"
    wire["user_meta"]["user"] = False
    assert data.payload["文本"] == "你好"
    assert data.user_meta["user"] is True
