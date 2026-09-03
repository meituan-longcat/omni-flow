"""SessionLoadBalance order-event barriers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional

from ..protocol import ActivationOutcome, ActivationSettlement, RequestKey, make_activation_settlement
from .errors import RuntimeInvariantError


@dataclass
class BarrierRecord:
    request: RequestKey
    node_key: str
    lane_id: str
    order_event_id: str
    expected_groups: set[str]
    delivery_ids: set[str] = field(default_factory=set)
    settled_groups: Dict[str, ActivationOutcome] = field(default_factory=dict)
    activation_ids: set[str] = field(default_factory=set)


class OrderBarrier:
    def __init__(self) -> None:
        self._records: Dict[tuple[RequestKey, str, str, str], BarrierRecord] = {}

    def register(
        self,
        *,
        request: RequestKey,
        node_key: str,
        lane_id: str,
        order_event_id: str,
        group_id: str,
        delivery_id: str,
        expected_groups: Iterable[str] = (),
    ) -> None:
        key = (request, node_key, lane_id, order_event_id)
        expected = set(expected_groups) or {group_id}
        record = self._records.get(key)
        if record is None:
            record = BarrierRecord(request, node_key, lane_id, order_event_id, expected)
            self._records[key] = record
        else:
            record.expected_groups.update(expected)
        record.expected_groups.add(group_id)
        record.delivery_ids.add(delivery_id)

    def settle_group(
        self,
        *,
        request: RequestKey,
        node_key: str,
        lane_id: str,
        order_event_id: str,
        group_id: str,
        outcome: ActivationOutcome,
        activation_id: str | None = None,
        reason: str | None = None,
    ) -> tuple[ActivationSettlement | None, tuple[str, ...]]:
        key = (request, node_key, lane_id, order_event_id)
        record = self._records.get(key)
        if record is None:
            raise RuntimeInvariantError(f"unknown order barrier {key}")
        old = record.settled_groups.get(group_id)
        if old is not None and old is not outcome:
            raise RuntimeInvariantError(f"group {group_id!r} settled twice with different outcomes")
        record.settled_groups[group_id] = outcome
        if activation_id:
            record.activation_ids.add(activation_id)
        if not record.expected_groups <= record.settled_groups.keys():
            return None, ()
        outcomes = set(record.settled_groups.values())
        final = (
            ActivationOutcome.FAILED if ActivationOutcome.FAILED in outcomes
            else ActivationOutcome.CANCELLED if ActivationOutcome.CANCELLED in outcomes
            else ActivationOutcome.DONE
        )
        settlement = make_activation_settlement(
            request=request,
            node_key=node_key,
            order_lane_id=lane_id,
            order_event_id=order_event_id,
            outcome=final,
            activation_ids=tuple(sorted(record.activation_ids)),
            reason=reason if final is ActivationOutcome.FAILED else None,
        )
        delivery_ids = tuple(record.delivery_ids)
        del self._records[key]
        return settlement, delivery_ids

    def __len__(self) -> int:
        return len(self._records)

    def discard_request(self, request: RequestKey) -> int:
        keys = [key for key in self._records if key[0] == request]
        for key in keys:
            del self._records[key]
        return len(keys)


__all__ = ["BarrierRecord", "OrderBarrier"]
