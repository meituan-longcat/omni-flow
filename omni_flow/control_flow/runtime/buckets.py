"""Direct, prefix-occurrence and activate-by-count group state machines."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from ..graph.compiler import ABC_MERGE_GROUP, GroupKind, GroupPlan
from ..protocol import (
    DataEvent,
    RequestKey,
    abc_activation_id,
    direct_activation_id,
    longest_common_prefix,
    make_occurrence_id,
    prefix_activation_id,
    stable_topological_sort,
)
from .contributions import ContributionStore
from .diagnostics import bounded, runtime_diagnostic, runtime_diagnostics_enabled
from .errors import DynamicCountConflictError, RuntimeInvariantError
from .leases import LeaseRegistry
from .models import (
    ActivationRequest,
    BucketKey,
    BucketState,
    ContributionRecord,
    GroupSkipped,
    GroupedInputs,
)


def _matching_fields(event: DataEvent, required: Iterable[str]) -> dict[str, Any]:
    return {field: event.payload[field] for field in required if field in event.payload}


class DirectGroup:
    def __init__(self, plan: GroupPlan) -> None:
        if plan.kind is not GroupKind.DIRECT:
            raise ValueError("DirectGroup requires a DIRECT plan")
        self.plan = plan

    def accept(self, event: DataEvent) -> ActivationRequest | GroupSkipped:
        fields = _matching_fields(event, self.plan.required_fields)
        if not self.plan.required_fields <= fields.keys():
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "runtime bucket direct request=%r node=%s group=%s slot=%s "
                    "delivery=%s transition=COLLECTING->SKIP arrived_fields=%s "
                    "missing_fields=%s",
                    event.request,
                    self.plan.port.node_key,
                    self.plan.port.group_id,
                    event.slot_id,
                    event.delivery_id,
                    bounded(sorted(fields)),
                    bounded(sorted(self.plan.required_fields - fields.keys())),
                )
            return GroupSkipped(
                event.request,
                self.plan.port.node_key,
                self.plan.port.group_id,
                event.delivery_id,
                "one direct frame did not cover the complete input group",
            )
        action = ActivationRequest(
            request=event.request,
            activation_id=direct_activation_id(
                event.request,
                self.plan.port.node_key,
                self.plan.port.group_id,
                event.delivery_id,
            ),
            node_key=self.plan.port.node_key,
            group_id=self.plan.port.group_id,
            kind=GroupKind.DIRECT,
            payload=fields,
            base_path=event.path,
            contributing_events=(event,),
            order_lane_id=event.order_lane_id,
            order_event_id=event.order_event_id or event.delivery_id,
            predecessor_delivery_id=event.predecessor_delivery_id,
        )
        if runtime_diagnostics_enabled():
            runtime_diagnostic(
                "runtime bucket direct request=%r node=%s group=%s slot=%s "
                "delivery=%s transition=COLLECTING->FIRE fields=%s "
                "contributing=%s",
                event.request,
                self.plan.port.node_key,
                self.plan.port.group_id,
                event.slot_id,
                event.delivery_id,
                bounded(sorted(fields)),
                (event.event_id,),
            )
        return action


@dataclass
class PrefixBucket:
    key: BucketKey
    plan: GroupPlan
    occurrence_prefix: tuple
    store: ContributionStore = field(default_factory=ContributionStore)
    state: BucketState = BucketState.COLLECTING
    order_lane_id: str | None = None
    order_event_id: str | None = None
    predecessor_delivery_id: str | None = None

    @property
    def scope_id(self) -> str:
        assert self.plan.join_scope is not None
        return self.plan.join_scope.sink_port.key

    def append(self, event: DataEvent) -> None:
        if self.state is not BucketState.COLLECTING:
            raise RuntimeInvariantError(
                f"late contribution for {self.key} after state {self.state.value}"
            )
        if tuple(event.path[: len(self.occurrence_prefix)]) != self.occurrence_prefix:
            raise RuntimeInvariantError("occurrence prefix is not a prefix of contribution path")
        slot = self.plan.slot(event.slot_id)
        fields = _matching_fields(event, slot.required_fields)
        if fields:
            self.store.append(event.slot_id, event, fields)
        self._observe_logical_order(event)
        if runtime_diagnostics_enabled():
            arrived_slots = sorted({
                record.event.slot_id for record in self.store.records()
            })
            missing_slots = sorted(
                slot.slot_id for slot in self.plan.slots
                if slot.slot_id not in arrived_slots
            )
            runtime_diagnostic(
                "runtime bucket prefix request=%r node=%s group=%s "
                "bucket=%s slot=%s delivery=%s state=%s fields=%s "
                "arrived_slots=%s missing_slots=%s contributing=%s",
                self.key.request,
                self.key.owner_node,
                self.key.group_id,
                self.key.occurrence_key,
                event.slot_id,
                event.delivery_id,
                self.state.value,
                bounded(sorted(fields)),
                bounded(arrived_slots),
                bounded(missing_slots),
                bounded(record.event.event_id for record in self.store.records()),
            )

    def _observe_logical_order(self, event: object) -> None:
        if self.plan.order_lane_id is None:
            return
        meta = getattr(event, "framework_meta", None)
        if not isinstance(meta, Mapping):
            meta = getattr(event, "detail", {})
        raw = meta.get("order_memberships", ()) if isinstance(meta, Mapping) else ()
        candidates = [
            item for item in raw
            if isinstance(item, Mapping)
            and str(item.get("scope_id")) == self.scope_id
            and str(item.get("slot_id")) == getattr(event, "slot_id", None)
        ]
        if len(candidates) != 1:
            raise RuntimeInvariantError(
                f"SLB prefix contribution requires one logical order membership; "
                f"scope={self.scope_id!r} slot={getattr(event, 'slot_id', None)!r}"
            )
        item = candidates[0]
        lane = str(item.get("lane_id"))
        order_event = str(item.get("order_event_id"))
        predecessor_raw = item.get("predecessor_order_event_id")
        predecessor = None if predecessor_raw is None else str(predecessor_raw)
        if lane != self.plan.order_lane_id:
            raise RuntimeInvariantError("logical order membership lane disagrees with static plan")
        assert self.plan.join_scope is not None
        anchor = next(
            (
                token for token in reversed(self.occurrence_prefix)
                if token.node_key == self.plan.join_scope.anchor_port.node_key
            ),
            None,
        )
        if anchor is None or anchor.event_id != order_event:
            raise RuntimeInvariantError(
                "logical order event does not identify the matched anchor occurrence"
            )
        expected = tuple(str(value) for value in item.get("expected_groups", ()))
        if expected != self.plan.order_expected_groups:
            raise RuntimeInvariantError(
                "logical order membership expected groups disagree with static plan"
            )
        logical = (lane, order_event, predecessor)
        current = (
            self.order_lane_id,
            self.order_event_id,
            self.predecessor_delivery_id,
        )
        if self.order_lane_id is None:
            (
                self.order_lane_id,
                self.order_event_id,
                self.predecessor_delivery_id,
            ) = logical
        elif current != logical:
            raise RuntimeInvariantError(
                "prefix contributions disagree on logical anchor order membership"
            )

    def all_slots_closed(self, leases: LeaseRegistry) -> bool:
        return all(
            leases.scope_slot_resolved(
                self.scope_id,
                self.key.occurrence_key,
                slot.slot_id,
                self.key.request,
            )
            for slot in self.plan.slots
        )

    def finalize(self, leases: LeaseRegistry) -> ActivationRequest | None:
        if self.state is not BucketState.COLLECTING or not self.all_slots_closed(leases):
            return None
        if not self.plan.required_fields <= self.store.fields():
            self.state = BucketState.IMPOSSIBLE
            if runtime_diagnostics_enabled():
                records = self.store.records()
                arrived_slots = {item.event.slot_id for item in records}
                runtime_diagnostic(
                    "runtime bucket prefix request=%r node=%s group=%s "
                    "bucket=%s transition=COLLECTING->IMPOSSIBLE "
                    "arrived_slots=%s missing_slots=%s arrived_fields=%s "
                    "missing_fields=%s contributing=%s",
                    self.key.request,
                    self.key.owner_node,
                    self.key.group_id,
                    self.key.occurrence_key,
                    bounded(sorted(arrived_slots)),
                    bounded(sorted(
                        slot.slot_id for slot in self.plan.slots
                        if slot.slot_id not in arrived_slots
                    )),
                    bounded(sorted(self.store.fields())),
                    bounded(sorted(self.plan.required_fields - self.store.fields())),
                    bounded(item.event.event_id for item in records),
                )
            return None
        records = self.store.records()
        self.state = BucketState.READY
        base_path = longest_common_prefix(record.event.path for record in records)
        action = ActivationRequest(
            request=self.key.request,
            activation_id=prefix_activation_id(self.key.request, self.key),
            node_key=self.key.owner_node,
            group_id=self.key.group_id,
            kind=GroupKind.PREFIX_JOIN,
            payload=self.store.merged(records),
            base_path=base_path,
            contributing_events=tuple(record.event for record in records),
            order_lane_id=self.order_lane_id,
            order_event_id=self.order_event_id or self.key.occurrence_key,
            predecessor_delivery_id=self.predecessor_delivery_id,
            bucket_key=self.key,
            metadata={"order_expected_groups": self.plan.order_expected_groups},
        )
        if runtime_diagnostics_enabled():
            arrived_slots = {item.event.slot_id for item in records}
            runtime_diagnostic(
                "runtime bucket prefix request=%r node=%s group=%s "
                "bucket=%s transition=COLLECTING->FIRE arrived_slots=%s "
                "missing_slots=%s fields=%s contributing=%s",
                self.key.request,
                self.key.owner_node,
                self.key.group_id,
                self.key.occurrence_key,
                bounded(sorted(arrived_slots)),
                bounded(sorted(
                    slot.slot_id for slot in self.plan.slots
                    if slot.slot_id not in arrived_slots
                )),
                bounded(sorted(action.payload)),
                bounded(item.event.event_id for item in records),
            )
        return action


class PrefixBucketRegistry:
    def __init__(self) -> None:
        self._buckets: Dict[BucketKey, PrefixBucket] = {}
        self._tombstones: set[BucketKey] = set()
        self._impossible: list[PrefixBucket] = []

    @property
    def buckets(self) -> Mapping[BucketKey, PrefixBucket]:
        return self._buckets

    def key_for(self, plan: GroupPlan, event: DataEvent) -> tuple[BucketKey, tuple]:
        if plan.kind is not GroupKind.PREFIX_JOIN or plan.join_scope is None:
            raise ValueError("prefix bucket requires a PREFIX_JOIN plan")
        matcher = plan.join_scope.matcher_for(event.slot_id)
        try:
            occurrence_prefix = matcher.occurrence_prefix(
                event.path, event.source_node
            )
        except ValueError:
            # A zero-yield activation deliberately emits a terminal
            # settlement with its inherited path and no synthetic provider
            # token.  When that provider is itself the occurrence anchor,
            # there is therefore no anchor token to locate.  The inherited
            # prefix is the complete occurrence identity for this terminal
            # branch.  DataEvents and non-anchor providers must still satisfy
            # normal token-path matching.
            if (
                isinstance(event, DataEvent)
                or matcher.anchor_node != matcher.provider_node
                or event.source_node != matcher.provider_node
            ):
                raise
            occurrence_prefix = tuple(event.path)
        scope_id = plan.join_scope.sink_port.key
        occurrence_key = make_occurrence_id(scope_id, occurrence_prefix)
        return (
            BucketKey(
                event.request,
                plan.port.node_key,
                plan.port.group_id,
                occurrence_key,
            ),
            occurrence_prefix,
        )

    def accept(
        self,
        plan: GroupPlan,
        event: DataEvent,
        *,
        resolved_key: tuple[BucketKey, tuple] | None = None,
    ) -> PrefixBucket:
        """Accept one contribution using an optionally pre-resolved occurrence.

        ``NodeRuntime`` must inspect the same bucket key before insertion to
        reject data for an already-resolved root lease.  Passing that trusted,
        request-local result here avoids repeating token-prefix matching and
        canonical occurrence hashing.  Standalone callers retain the original
        behavior by omitting ``resolved_key``.
        """

        key, prefix = resolved_key or self.key_for(plan, event)
        if key in self._tombstones:
            raise RuntimeInvariantError(f"late contribution after bucket {key} completed")
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = PrefixBucket(key, plan, prefix)
            self._buckets[key] = bucket
        elif bucket.occurrence_prefix != prefix:
            raise RuntimeInvariantError("occurrence hash collision with different token prefix")
        bucket.append(event)
        return bucket

    def observe_settlement(self, plan: GroupPlan, event: object) -> PrefixBucket:
        """Materialize an occurrence even when one provider delivered no fields."""
        key, prefix = self.key_for(plan, event)  # type: ignore[arg-type]
        if key in self._tombstones:
            raise RuntimeInvariantError(f"late settlement after bucket {key} completed")
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = PrefixBucket(key, plan, prefix)
            self._buckets[key] = bucket
        bucket._observe_logical_order(event)
        if runtime_diagnostics_enabled():
            arrived_slots = sorted({
                record.event.slot_id for record in bucket.store.records()
            })
            current_slot = str(getattr(event, "slot_id", "unknown"))
            observed_slots = sorted(set(arrived_slots) | {current_slot})
            missing_slots = sorted(
                slot.slot_id for slot in plan.slots
                if slot.slot_id not in observed_slots
            )
            runtime_diagnostic(
                "runtime bucket prefix settlement request=%r node=%s group=%s "
                "bucket=%s slot=%s delivery=%s outcome=%s state=%s "
                "data_slots=%s missing_slots=%s",
                key.request,
                key.owner_node,
                key.group_id,
                key.occurrence_key,
                current_slot,
                getattr(event, "delivery_id", "unknown"),
                getattr(getattr(event, "outcome", None), "value", "unknown"),
                bucket.state.value,
                bounded(arrived_slots),
                bounded(missing_slots),
            )
        return bucket

    def finalize_ready(self, leases: LeaseRegistry) -> tuple[ActivationRequest, ...]:
        ready: list[ActivationRequest] = []
        for bucket in tuple(self._buckets.values()):
            action = bucket.finalize(leases)
            if action is not None:
                ready.append(action)
            elif bucket.state is BucketState.IMPOSSIBLE:
                self._impossible.append(bucket)
                bucket.state = BucketState.DONE
                self._tombstones.add(bucket.key)
                del self._buckets[bucket.key]
        return tuple(ready)

    def drain_impossible(self) -> tuple[PrefixBucket, ...]:
        values = tuple(self._impossible)
        self._impossible.clear()
        return values

    def mark_running(self, key: BucketKey) -> None:
        bucket = self._buckets[key]
        if bucket.state not in (BucketState.READY, BucketState.ORDER_WAIT):
            raise RuntimeInvariantError(f"bucket {key} is not ready")
        bucket.state = BucketState.RUNNING

    def mark_done(self, key: BucketKey) -> None:
        bucket = self._buckets.pop(key)
        bucket.state = BucketState.DONE
        self._tombstones.add(key)

    def state(self, key: BucketKey) -> BucketState:
        if key in self._tombstones:
            return BucketState.DONE
        return self._buckets[key].state

    def discard_request(self, request: RequestKey) -> None:
        for key in [key for key in self._buckets if key.request == request]:
            del self._buckets[key]
        self._tombstones = {key for key in self._tombstones if key.request != request}


@dataclass
class ABCEntry:
    event: DataEvent
    facet_id: str
    fields: Mapping[str, Any]
    arrival_index: int


def _decode_dynamic_threshold(value: Any) -> Any:
    """Expose a legacy MemoryManager inline scalar for ABC bookkeeping.

    Remote role delivery represents every legacy output as a singleton list
    of AllocationInfo-like objects.  Business forwards intentionally keep
    that public shape, but ABC consumes count metadata before the forward
    compatibility wrapper runs.  Decode only this narrow scalar case; all
    other payload values remain untouched and are validated below.
    """
    if isinstance(value, (list, tuple)) and len(value) == 1:
        item = value[0]
        if hasattr(item, "dtype") and hasattr(item, "value"):
            return item.value
    return value


@dataclass
class ABCBucket:
    request: RequestKey
    plan: GroupPlan
    thresholds: Dict[str, int | None]
    dynamic_sources: Mapping[str, tuple[str, ...]]
    static_counts: Mapping[str, int]
    dynamic_values: Dict[str, int] = field(default_factory=dict)
    entries: list[ABCEntry] = field(default_factory=list)
    selected: Dict[str, list[ABCEntry]] = field(default_factory=lambda: defaultdict(list))
    selected_event_ids: Dict[str, set[str]] = field(
        default_factory=lambda: defaultdict(set)
    )
    selection_cursors: Dict[str, int] = field(default_factory=dict)
    frozen_fields: set[str] = field(default_factory=set)
    fired: bool = False

    def _learn_dynamic(self, fields: Mapping[str, Any]) -> None:
        for trigger, count_fields in self.dynamic_sources.items():
            for count_field in count_fields:
                if count_field not in fields:
                    continue
                value = _decode_dynamic_threshold(fields[count_field])
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise DynamicCountConflictError(
                        f"ABC dynamic threshold {count_field!r} must be a non-negative int"
                    )
                existing = self.dynamic_values.get(count_field)
                if existing is not None and existing != value:
                    raise DynamicCountConflictError(
                        f"ABC dynamic threshold {count_field!r} changed from {existing} to {value}"
                    )
                self.dynamic_values[count_field] = value
            if all(name in self.dynamic_values for name in count_fields):
                self.thresholds[trigger] = self.static_counts[trigger] + sum(
                    self.dynamic_values[name] for name in count_fields
                )

    def accept(self, event: DataEvent, arrival_index: int) -> ActivationRequest | None:
        if self.fired:
            return None
        slot = self.plan.slot(event.slot_id)
        facet_id = slot.source_group
        fields = {
            field: event.payload[field]
            for field in slot.required_fields
            if field in event.payload
        }
        self._learn_dynamic(fields)
        entry = ABCEntry(event, facet_id, fields, arrival_index)
        self.entries.append(entry)
        self._refresh_selected()
        return self.try_fire()

    def _refresh_selected(self) -> None:
        end = len(self.entries)
        for field, threshold in self.thresholds.items():
            if threshold is None or field in self.frozen_fields:
                continue
            selected = self.selected[field]
            seen_events = self.selected_event_ids[field]
            start = self.selection_cursors.get(field, 0)
            for entry in self.entries[start:end]:
                if field not in entry.fields or entry.event.event_id in seen_events:
                    continue
                seen_events.add(entry.event.event_id)
                if len(selected) < threshold:
                    selected.append(entry)
            self.selection_cursors[field] = end
            if len(selected) == threshold:
                self.frozen_fields.add(field)
                # A frozen trigger never scans contributions again.  Drop the
                # transient membership index before constructing the action so
                # it does not overlap with the result payload at peak memory.
                self.selected_event_ids.pop(field, None)
                self.selection_cursors.pop(field, None)

    @staticmethod
    def _paths_related(left: Sequence[Any], right: Sequence[Any]) -> bool:
        lhs = tuple(left)
        rhs = tuple(right)
        return lhs == rhs[: len(lhs)] or rhs == lhs[: len(rhs)]

    def _ordered_facet_anchors(self, facet) -> list[ABCEntry]:
        unique: dict[str, ABCEntry] = {}
        for trigger in facet.trigger_fields:
            threshold = self.thresholds.get(trigger)
            if threshold is None or threshold <= 0:
                continue
            for entry in self.selected[trigger]:
                if entry.facet_id == facet.group_id:
                    unique.setdefault(entry.event.event_id, entry)
        return stable_topological_sort(
            unique.values(),
            path_of=lambda entry: entry.event.path,
            arrival_index_of=lambda entry: entry.arrival_index,
        )

    def _companion_for(
        self, facet, anchor: ABCEntry, field: str
    ) -> ABCEntry | None:
        candidates = [
            entry
            for entry in self.entries
            if entry.facet_id == facet.group_id
            and field in entry.fields
            and self._paths_related(anchor.event.path, entry.event.path)
        ]
        if not candidates:
            return None
        distance = min(
            abs(len(entry.event.path) - len(anchor.event.path))
            for entry in candidates
        )
        nearest = [
            entry
            for entry in candidates
            if abs(len(entry.event.path) - len(anchor.event.path)) == distance
        ]
        by_delivery = {entry.event.delivery_id: entry for entry in nearest}
        if len(by_delivery) != 1:
            raise RuntimeInvariantError(
                f"ABC companion {field!r} for trigger path has multiple equally "
                "near ancestor/descendant candidates"
            )
        return next(iter(by_delivery.values()))

    def try_fire(self) -> ActivationRequest | None:
        if self.fired or any(value is None for value in self.thresholds.values()):
            return None
        if set(self.thresholds) != self.frozen_fields:
            return None

        selected_triggers: dict[str, ABCEntry] = {}
        for field in self.plan.count_thresholds:
            for entry in self.selected[field]:
                selected_triggers.setdefault(entry.event.event_id, entry)

        contributing = dict(selected_triggers)
        grouped_payload: list[dict[str, list[Any]]] = []
        for facet in self.plan.abc_facets:
            anchors = self._ordered_facet_anchors(facet)
            if not anchors:
                # Every trigger in this facet resolved to zero, or the facet
                # has no count trigger. It is inactive and waits for nothing.
                continue
            facet_payload: dict[str, list[Any]] = {}
            for field in sorted(facet.trigger_fields):
                field_entries = stable_topological_sort(
                    (
                        entry for entry in self.selected[field]
                        if entry.facet_id == facet.group_id
                    ),
                    path_of=lambda entry: entry.event.path,
                    arrival_index_of=lambda entry: entry.arrival_index,
                )
                values = [entry.fields[field] for entry in field_entries]
                if values:
                    facet_payload[field] = values
            for field in sorted(facet.required_fields - facet.trigger_fields):
                values: list[Any] = []
                matched: list[ABCEntry] = []
                for anchor in anchors:
                    companion = self._companion_for(facet, anchor, field)
                    if companion is None:
                        return None
                    values.append(companion.fields[field])
                    matched.append(companion)
                facet_payload[field] = values
                for companion in matched:
                    contributing.setdefault(companion.event.event_id, companion)
            grouped_payload.append(facet_payload)

        contributing_ordered = stable_topological_sort(
            contributing.values(),
            path_of=lambda entry: entry.event.path,
            arrival_index_of=lambda entry: entry.arrival_index,
        )
        self.fired = True
        return ActivationRequest(
            request=self.request,
            activation_id=abc_activation_id(self.request, self.plan.port.node_key),
            node_key=self.plan.port.node_key,
            group_id=ABC_MERGE_GROUP,
            kind=GroupKind.ABC,
            payload=GroupedInputs(grouped_payload),
            base_path=longest_common_prefix(
                entry.event.path for entry in contributing_ordered
            ),
            contributing_events=tuple(
                entry.event for entry in contributing_ordered
            ),
            metadata={"thresholds": dict(self.thresholds)},
        )


class ABCBucketRegistry:
    def __init__(self) -> None:
        self._buckets: Dict[tuple[RequestKey, str], ABCBucket] = {}
        self._tombstones: set[tuple[RequestKey, str]] = set()
        self._arrival = 0

    def accept(self, plan: GroupPlan, event: DataEvent) -> ActivationRequest | None:
        if plan.kind is not GroupKind.ABC:
            raise ValueError("ABC registry requires an ABC plan")
        key = (event.request, plan.port.node_key)
        if key in self._tombstones:
            return None
        bucket = self._buckets.get(key)
        if bucket is None:
            static: dict[str, int | None] = {}
            dynamic: dict[str, tuple[str, ...]] = {}
            static_counts: dict[str, int] = {}
            for field, threshold in plan.count_thresholds.items():
                terms = threshold if isinstance(threshold, tuple) else (threshold,)
                static_count = sum(
                    term for term in terms
                    if isinstance(term, int) and not isinstance(term, bool)
                )
                dynamic_fields = tuple(
                    str(term) for term in terms
                    if not isinstance(term, int) or isinstance(term, bool)
                )
                static_counts[field] = static_count
                static[field] = None if dynamic_fields else static_count
                if dynamic_fields:
                    dynamic[field] = dynamic_fields
            bucket = ABCBucket(
                event.request, plan, static, dynamic, static_counts
            )
            self._buckets[key] = bucket
        action = bucket.accept(event, self._arrival)
        self._arrival += 1
        if runtime_diagnostics_enabled():
            selected_counts = {
                field: len(values) for field, values in sorted(bucket.selected.items())
            }
            missing_thresholds = sorted(
                field for field, value in bucket.thresholds.items()
                if value is None
            )
            runtime_diagnostic(
                "runtime bucket abc request=%r node=%s group=%s slot=%s "
                "delivery=%s transition=%s fields=%s thresholds=%s "
                "selected=%s missing_thresholds=%s contributing=%s",
                event.request,
                plan.port.node_key,
                plan.port.group_id,
                event.slot_id,
                event.delivery_id,
                "COLLECTING->FIRE" if action is not None else "NO_CHANGE",
                bounded(sorted(event.payload)),
                dict(sorted(bucket.thresholds.items())),
                selected_counts,
                bounded(missing_thresholds),
                bounded(
                    item.event_id
                    for item in (
                        action.contributing_events if action is not None
                        else tuple(entry.event for entry in bucket.entries)
                    )
                ),
            )
        if action is not None:
            self._tombstones.add(key)
            del self._buckets[key]
        return action

    def fired(self, request: RequestKey, node: str) -> bool:
        return (request, node) in self._tombstones

    def discard_request(self, request: RequestKey) -> None:
        for key in [key for key in self._buckets if key[0] == request]:
            del self._buckets[key]
        self._tombstones = {key for key in self._tombstones if key[0] != request}


__all__ = [
    "ABCBucket",
    "ABCBucketRegistry",
    "ABCEntry",
    "DirectGroup",
    "PrefixBucket",
    "PrefixBucketRegistry",
]
