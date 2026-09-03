"""Small immutable values shared by the runtime state machines."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Iterable, Mapping, Optional, Tuple

from ..graph.compiler import GroupKind
from ..protocol import DataEvent, RequestKey, TokenPath


class Milestone(IntEnum):
    OBSERVED = 0
    CONTRIBUTION_COMMITTED = 1
    ACTIVATION_SETTLED = 2


class BucketState(str, Enum):
    COLLECTING = "COLLECTING"
    READY = "READY"
    ORDER_WAIT = "ORDER_WAIT"
    RUNNING = "RUNNING"
    IMPOSSIBLE = "IMPOSSIBLE"
    DONE = "DONE"


class GroupedInputs(list):
    """ABC input preserving the original ``inputs_or`` facets.

    Each item is one active facet and every field stays a list of the frames
    selected for that facet. The mapping-like view keeps older forwards
    compatible; iterating the list is the canonical grouped representation.
    """

    def __init__(
        self,
        groups: Iterable[Mapping[str, Any]] = (),
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(dict(group) for group in groups)
        self._extras = dict(extras or {})

    def _flat(self) -> dict[str, Any]:
        collected: dict[str, list[Any]] = {}
        for group in list.__iter__(self):
            for key, raw_values in group.items():
                values = (
                    raw_values if isinstance(raw_values, list) else [raw_values]
                )
                collected.setdefault(key, []).extend(values)
        flattened = {
            key: values[0] if len(values) == 1 else values
            for key, values in collected.items()
        }
        flattened.update(self._extras)
        return flattened

    def with_extras(self, values: Mapping[str, Any]) -> "GroupedInputs":
        extras = dict(self._extras)
        for key, value in values.items():
            extras.setdefault(key, value)
        return GroupedInputs(self, extras=extras)

    def keys(self):
        return self._flat().keys()

    def items(self):
        return self._flat().items()

    def values(self):
        return self._flat().values()

    def get(self, key: str, default: Any = None) -> Any:
        return self._flat().get(key, default)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return item in self._flat()
        return list.__contains__(self, item)

    def __getitem__(self, item):
        if isinstance(item, str):
            return self._flat()[item]
        return list.__getitem__(self, item)


@dataclass(frozen=True)
class BucketKey:
    request: RequestKey
    owner_node: str
    group_id: str
    occurrence_key: str


@dataclass(frozen=True)
class ContributionRecord:
    event: DataEvent
    fields: Mapping[str, Any]
    arrival_index: int


@dataclass(frozen=True)
class ActivationRequest:
    request: RequestKey
    activation_id: str
    node_key: str
    group_id: str
    kind: GroupKind
    payload: Mapping[str, Any] | GroupedInputs
    base_path: TokenPath
    contributing_events: Tuple[DataEvent, ...]
    order_lane_id: Optional[str] = None
    order_event_id: Optional[str] = None
    predecessor_delivery_id: Optional[str] = None
    bucket_key: Optional[BucketKey] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GroupSkipped:
    request: RequestKey
    node_key: str
    group_id: str
    delivery_id: str
    reason: str
    # The execution coordinator uses the source event to close causal leases
    # when a direct group rejects a partial frame.  It is optional so the
    # original public construction shape remains valid.
    source_event: DataEvent | None = None
    source_events: Tuple[object, ...] = ()
    bucket_id: str | None = None
    lease_ids: Tuple[str, ...] = ()
    def __post_init__(self) -> None:
        if self.source_event is not None and not self.source_events:
            object.__setattr__(self, "source_events", (self.source_event,))


RuntimeAction = ActivationRequest | GroupSkipped


__all__ = [
    "ActivationRequest",
    "BucketKey",
    "BucketState",
    "ContributionRecord",
    "GroupedInputs",
    "GroupSkipped",
    "Milestone",
    "RuntimeAction",
]
