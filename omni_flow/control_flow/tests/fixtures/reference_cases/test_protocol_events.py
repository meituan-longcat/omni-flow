from __future__ import annotations

from dataclasses import replace

import pytest

import omni_flow.control_flow.protocol.events as events_module
from omni_flow.control_flow.protocol.events import (
    SYSTEM_FINISH,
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
    PathToken,
    RequestKey,
    delivery_id,
    event_id,
)


def _data_event(
    *,
    payload: dict | None = None,
    target: str = "B",
    group: str = "group",
    slot: str = "slot",
    broadcast_ordinal: int = 0,
    predecessor: str | None = None,
) -> DataEvent:
    request = RequestKey("session", "gc")
    activation = "activation-a"
    logical_event = event_id(activation, "A", 0)
    delivery = delivery_id(
        logical_event, "route-a-b", target, group, slot, broadcast_ordinal
    )
    path = (PathToken("A", activation, 0, logical_event),)
    return DataEvent(
        request=request,
        event_id=logical_event,
        delivery_id=delivery,
        activation_id=activation,
        source_node="A",
        target_node=target,
        route_id="route-a-b",
        group_id=group,
        slot_id=slot,
        path=path,
        payload={"value": 1} if payload is None else payload,
        order_lane_id="lane-a-b",
        predecessor_delivery_id=predecessor,
        order_event_id="order-a0",
        broadcast_ordinal=broadcast_ordinal,
        lease_id="lease-a",
    )


def test_parallel_facets_share_event_but_have_distinct_deliveries() -> None:
    first = _data_event(group="g1", slot="s1")
    second = _data_event(group="g2", slot="s2")
    assert first.event_id == second.event_id
    assert first.path == second.path
    assert first.delivery_id != second.delivery_id
    assert first.predecessor_delivery_id is None
    assert second.predecessor_delivery_id is None


def test_data_event_rejects_noncanonical_event_or_delivery_identity() -> None:
    event = _data_event()
    with pytest.raises(ProtocolInvariantError, match="event_id"):
        replace(event, event_id="not-canonical")
    with pytest.raises(ProtocolInvariantError, match="delivery_id"):
        replace(event, delivery_id="not-canonical")
    with pytest.raises(ProtocolInvariantError, match="own predecessor"):
        replace(event, predecessor_delivery_id=event.delivery_id)


def test_delivery_settlement_has_no_payload_and_failed_requires_reason() -> None:
    event = _data_event()
    settlement = DeliverySettlement(
        request=event.request,
        event_id=event.event_id,
        delivery_id=event.delivery_id,
        activation_id=event.activation_id,
        source_node=event.source_node,
        target_node=event.target_node,
        route_id=event.route_id,
        group_id=event.group_id,
        slot_id=event.slot_id,
        path=event.path,
        outcome=DeliveryOutcome.SKIPPED,
        order_lane_id=event.order_lane_id,
        predecessor_delivery_id=None,
        order_event_id=event.order_event_id,
        lease_id=event.lease_id,
        reason="partial group",
    )
    assert not hasattr(settlement, "payload")
    with pytest.raises(ProtocolInvariantError, match="requires a reason"):
        replace(settlement, outcome=DeliveryOutcome.FAILED, reason=None)


def test_entry_zero_yield_terminal_has_empty_inherited_path_and_no_token() -> None:
    terminal = make_activation_terminal_settlement(
        request=RequestKey("session", "gc"),
        activation_id="entry-activation",
        source_node="Entry",
        target_node="Sink",
        route_id="entry-sink",
        group_id="group",
        slot_id="slot",
        path=(),
        outcome=TerminalOutcome.SUCCESS,
        order_lane_id="entry-lane",
        predecessor_delivery_id=None,
        order_event_id="entry-terminal",
    )
    assert isinstance(terminal, ActivationTerminalSettlement)
    assert terminal.path == ()
    assert terminal.predecessor_delivery_id is None
    assert not hasattr(terminal, "payload")


def test_nested_zero_yield_terminal_inherits_path_without_appending_token() -> None:
    upstream_activation = "activation-a"
    upstream_event = event_id(upstream_activation, "A", 0)
    inherited_path = (
        PathToken("A", upstream_activation, 0, upstream_event),
    )
    terminal = make_activation_terminal_settlement(
        request=RequestKey("session", "gc"),
        activation_id="activation-b",
        source_node="B",
        target_node="C",
        route_id="b-c",
        group_id="group",
        slot_id="slot",
        path=inherited_path,
        outcome=TerminalOutcome.EMPTY,
        order_lane_id="b-c-lane",
        predecessor_delivery_id="prior-delivery",
        order_event_id="b-terminal",
    )
    assert terminal.path == inherited_path
    assert terminal.path[-1].node_key == "A"
    assert all(token.node_key != "B" for token in terminal.path)


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (TerminalOutcome.SUCCESS, None),
        (TerminalOutcome.EMPTY, None),
        (TerminalOutcome.SKIPPED, None),
        (TerminalOutcome.UNREACHABLE, None),
        (TerminalOutcome.FAILED, "forward failed"),
        (TerminalOutcome.CANCELLED, "request cancelled"),
    ],
)
def test_terminal_supports_every_predecessor_releasing_outcome(
    outcome: TerminalOutcome, reason: str | None
) -> None:
    terminal = make_activation_terminal_settlement(
        request=RequestKey("session", "gc"),
        activation_id="activation",
        source_node="A",
        target_node="B",
        route_id="a-b",
        group_id="group",
        slot_id="slot",
        path=(),
        outcome=outcome,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id="terminal",
        reason=reason,
    )
    assert terminal.outcome is outcome


@pytest.mark.parametrize("outcome", [TerminalOutcome.FAILED, TerminalOutcome.CANCELLED])
def test_failed_and_cancelled_terminal_require_reason(outcome: TerminalOutcome) -> None:
    with pytest.raises(ProtocolInvariantError, match="requires a reason"):
        make_activation_terminal_settlement(
            request=RequestKey("session", "gc"),
            activation_id="activation",
            source_node="A",
            target_node="B",
            route_id="a-b",
            group_id="group",
            slot_id="slot",
            path=(),
            outcome=outcome,
            order_lane_id="lane",
            predecessor_delivery_id=None,
            order_event_id="terminal",
        )


def test_local_factories_derive_each_identity_once_and_restore_strict_context(monkeypatch) -> None:
    original = events_module.deterministic_id
    calls: list[str] = []

    def counted(namespace, *parts, **kwargs):
        calls.append(namespace)
        return original(namespace, *parts, **kwargs)

    monkeypatch.setattr(events_module, "deterministic_id", counted)
    request = RequestKey("factory", "single-derivation")
    make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occ",
        slot_id="slot",
        lease_id="lease",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    make_result(request=request, sequence=0, kind=ResultKind.WAIT, data={})
    make_system_finish(
        request=request, sequence=1, terminal_status=TerminalStatus.SUCCEEDED
    )
    assert calls == ["lease-seal", "result", "result"]

    with pytest.raises(ProtocolInvariantError, match="result_id"):
        events_module.ResultEnvelope(
            request=request,
            result_id="forged",
            sequence=2,
            kind=ResultKind.WAIT,
        )


def test_activation_and_lease_signals_are_separate_and_canonical() -> None:
    request = RequestKey("session", "gc")
    activation = make_activation_settlement(
        request=request,
        node_key="SLB",
        order_lane_id="lane",
        order_event_id="C0",
        outcome=ActivationOutcome.DONE,
        activation_ids=("activation-1", "activation-2"),
    )
    seal = make_lease_seal(
        request=request,
        scope_id="scope",
        occurrence_key="occurrence",
        slot_id="slot",
        lease_id="parent",
        child_ids=("child",),
        outcome=LeaseOutcome.SUCCESS,
    )
    assert activation.message_id == activation.settlement_id
    assert seal.child_ids == ("child",)
    assert not hasattr(seal, "payload")


def test_lease_invariants_reject_self_child() -> None:
    request = RequestKey("s", "g")
    with pytest.raises(ProtocolInvariantError, match="itself"):
        make_lease_seal(
            request=request,
            scope_id="scope",
            occurrence_key="occ",
            slot_id="slot",
            lease_id="same",
            child_ids=("same",),
            outcome=LeaseOutcome.SUCCESS,
        )


def test_lease_seal_batch_preserves_semantic_order_and_rejects_duplicates() -> None:
    request = RequestKey("batch", "gc")
    seals = tuple(
        make_lease_seal(
            request=request,
            scope_id="scope",
            occurrence_key="occ",
            slot_id="slot",
            lease_id=lease_id,
            child_ids=(),
            outcome=LeaseOutcome.SUCCESS,
        )
        for lease_id in ("second", "first")
    )
    batch = make_lease_seal_batch(request=request, seals=seals)
    assert batch.seals == seals
    assert batch.message_id == batch.batch_id
    with pytest.raises(ProtocolInvariantError, match="duplicate"):
        make_lease_seal_batch(request=request, seals=(seals[0], seals[0]))


def test_system_finish_is_unique_shape_and_terminal_status_consistent() -> None:
    request = RequestKey("session", "gc")
    normal = make_result(
        request=request,
        sequence=0,
        kind=ResultKind.WAIT,
        data={"token": "hello"},
    )
    finish = make_system_finish(
        request=request,
        sequence=1,
        terminal_status=TerminalStatus.SUCCEEDED,
    )
    assert normal.kind is ResultKind.WAIT
    assert finish.data == {SYSTEM_FINISH: []}
    assert finish.success is True
    with pytest.raises(ProtocolInvariantError, match="success conflicts"):
        replace(finish, success=False)
    with pytest.raises(ProtocolInvariantError, match="invalid data payload"):
        replace(finish, data={SYSTEM_FINISH: ["not-empty"]})
    with pytest.raises(ProtocolInvariantError, match="error or reason"):
        make_system_finish(
            request=request,
            sequence=2,
            terminal_status=TerminalStatus.CANCELLED,
        )
