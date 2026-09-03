"""Single-owner-loop deterministic node reducer."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict

from ..graph.compiler import ABC_MERGE_GROUP, CompiledGraph, GroupKind
from ..protocol import (
    ActivationOutcome,
    ActivationSettlement,
    ActivationTerminalSettlement,
    DataEvent,
    DedupInbox,
    DeliverySettlement,
    LeaseSeal,
    ProtocolEvent,
    ResultEnvelope,
)
from .buckets import ABCBucketRegistry, DirectGroup, PrefixBucketRegistry
from .diagnostics import bounded, runtime_diagnostic, runtime_diagnostics_enabled
from .errors import RuntimeInvariantError
from .leases import LeaseRegistry
from .models import ActivationRequest, BucketState, GroupSkipped, Milestone, RuntimeAction
from .order import OrderBarrier
from .predecessor import PredecessorLedger


@dataclass
class _Command:
    kind: str
    value: object
    future: asyncio.Future


class NodeRuntime:
    """Mutates all semantic state on exactly one asyncio event loop.

    ``submit_threadsafe`` is the transport-facing entry point for foreign
    threads/loops.  It only enqueues; the reducer task remains the sole writer
    of de-duplication, predecessor, lease, bucket and barrier state.
    """

    def __init__(
        self,
        plan: CompiledGraph,
        node_key: str | None = None,
        fingerprint: Callable[[ProtocolEvent], bytes] | None = None,
    ) -> None:
        self.plan = plan
        self.node_key = node_key
        self.inbox = DedupInbox(fingerprint=fingerprint)
        self.predecessors: PredecessorLedger[ProtocolEvent] = PredecessorLedger()
        self.activation_gates: PredecessorLedger[ActivationRequest] = PredecessorLedger()
        self.leases = LeaseRegistry()
        self.prefix_buckets = PrefixBucketRegistry()
        self.abc_buckets = ABCBucketRegistry()
        self.order_barrier = OrderBarrier()
        self._order_deliveries: Dict[tuple, set[str]] = defaultdict(set)
        self._settled_orders: set[tuple] = set()
        self._running: Dict[str, ActivationRequest] = {}
        self._delivery_requests: Dict[str, object] = {}
        self._activation_requests: Dict[str, object] = {}
        self._prefix_events: Dict[object, list[object]] = defaultdict(list)
        self._abc_events: Dict[tuple, list[DataEvent]] = defaultdict(list)
        self._queue: asyncio.Queue[_Command] | None = None
        self._task: asyncio.Task | None = None
        self._owner_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._fenced: Dict[object, tuple[ActivationOutcome, str | None]] = {}

    async def start(self) -> None:
        if self._task is not None:
            return
        self._owner_loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._run(), name=f"token-path-reducer:{self.node_key or '*'}")

    async def close(self) -> None:
        if self._task is None:
            return
        await self._ask("stop", None)
        await self._task
        self._closed = True

    async def close_threadsafe(self) -> None:
        """Close from either the reducer owner loop or a foreign loop."""

        owner_loop = self._owner_loop
        if owner_loop is None or asyncio.get_running_loop() is owner_loop:
            await self.close()
            return
        if owner_loop.is_closed() or not owner_loop.is_running():
            if self._task is not None and not self._task.done():
                raise RuntimeError(
                    "node runtime owner loop stopped before reducer shutdown"
                )
            return
        future = asyncio.run_coroutine_threadsafe(self.close(), owner_loop)
        await asyncio.wrap_future(future)

    async def handle(self, event: ProtocolEvent) -> tuple[RuntimeAction, ...]:
        return await self._ask("event", event)

    async def complete_activation(
        self,
        activation_id: str,
        outcome: ActivationOutcome = ActivationOutcome.DONE,
        reason: str | None = None,
        expected_request: object | None = None,
    ) -> tuple[RuntimeAction, ...]:
        return await self._ask(
            "complete", (activation_id, outcome, reason, expected_request)
        )

    async def discard_request(self, request: object) -> None:
        await self._ask("discard-request", request)

    async def release_request_tombstone(self, request: object) -> None:
        """Forget a request fence after transport ingress is terminal.

        A shared runtime must retain the fence while late business can still
        arrive, but it must not retain one tombstone per completed request for
        the lifetime of the process.  The execution layer calls this only
        after request handlers have been removed behind the transport fence.
        """

        await self._ask("release-request-tombstone", request)

    async def fence_request(
        self,
        request: object,
        outcome: ActivationOutcome = ActivationOutcome.CANCELLED,
        reason: str | None = None,
    ) -> None:
        """Permanently fence and drain one request on the owner reducer loop.

        The fence tombstone is installed before semantic state is released, so
        a concurrent or late delivery cannot recreate buckets after cleanup.
        Repeated fences are idempotent and preserve the first terminal result.
        """

        await self._ask("fence-request", (request, outcome, reason))

    def submit_threadsafe(self, event: ProtocolEvent) -> concurrent.futures.Future:
        if self._owner_loop is None or self._queue is None:
            raise RuntimeError("NodeRuntime.start() has not been called")
        result: concurrent.futures.Future = concurrent.futures.Future()

        def enqueue() -> None:
            assert self._queue is not None
            future = self._owner_loop.create_future()
            future.add_done_callback(
                lambda item: result.set_exception(item.exception())
                if item.exception() is not None
                else result.set_result(item.result())
            )
            self._queue.put_nowait(_Command("event", event, future))

        self._owner_loop.call_soon_threadsafe(enqueue)
        return result

    async def _ask(self, kind: str, value: object):
        if self._task is None:
            await self.start()
        if self._closed or self._queue is None:
            raise RuntimeError("NodeRuntime is closed")
        if asyncio.get_running_loop() is not self._owner_loop:
            raise RuntimeError("use submit_threadsafe from a non-owner event loop")
        future = self._owner_loop.create_future()
        await self._queue.put(_Command(kind, value, future))
        return await future

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            command = await self._queue.get()
            try:
                if command.kind == "stop":
                    command.future.set_result(None)
                    break
                if command.kind == "event":
                    result = self._reduce_event(command.value)  # type: ignore[arg-type]
                elif command.kind == "complete":
                    result = self._complete(*command.value)  # type: ignore[arg-type]
                elif command.kind == "discard-request":
                    self._discard_request(command.value)
                    result = ()
                elif command.kind == "fence-request":
                    self._fence_request(*command.value)  # type: ignore[arg-type]
                    result = ()
                elif command.kind == "release-request-tombstone":
                    self._fenced.pop(command.value, None)
                    result = ()
                else:
                    raise RuntimeInvariantError(f"unknown reducer command {command.kind!r}")
                if not command.future.done():
                    command.future.set_result(tuple(result))
            except BaseException as exc:
                if not command.future.done():
                    command.future.set_exception(exc)

    def _reduce_event(self, event: ProtocolEvent) -> list[RuntimeAction]:
        if getattr(event, "request", None) in self._fenced:
            return []
        if isinstance(event, ResultEnvelope):
            raise RuntimeInvariantError("ResultEnvelope belongs to the graph result plane")
        if self.node_key is not None and hasattr(event, "target_node"):
            if event.target_node != self.node_key:
                raise RuntimeInvariantError(
                    f"runtime for {self.node_key!r} received target {event.target_node!r}"
                )
        if not self.inbox.accept(event):
            return []
        if runtime_diagnostics_enabled() and isinstance(
            event, (DataEvent, DeliverySettlement, ActivationTerminalSettlement)
        ):
            fields = (
                bounded(sorted(event.payload)) if isinstance(event, DataEvent) else ()
            )
            runtime_diagnostic(
                "runtime node receive request=%r node=%s event_type=%s "
                "source=%s group=%s slot=%s delivery=%s lane=%s "
                "predecessor=%s order_event=%s payload_fields=%s",
                event.request,
                self.node_key or event.target_node,
                type(event).__name__,
                event.source_node,
                event.group_id,
                event.slot_id,
                event.delivery_id,
                event.order_lane_id,
                event.predecessor_delivery_id,
                event.order_event_id,
                fields,
            )
        if isinstance(event, (DataEvent, DeliverySettlement, ActivationTerminalSettlement)):
            return self._reduce_delivery(event)
        if isinstance(event, LeaseSeal):
            self.leases.seal(event)
            return self._after_lease_change()
        if isinstance(event, ActivationSettlement):
            key = (event.request, event.node_key, event.order_lane_id, event.order_event_id)
            self._settled_orders.add(key)
            actions: list[RuntimeAction] = []
            for delivery_id in self._order_deliveries.pop(key, ()):
                actions.extend(self._mark(delivery_id, Milestone.ACTIVATION_SETTLED))
            return actions
        raise RuntimeInvariantError(f"unsupported event {type(event).__name__}")

    def _reduce_delivery(
        self, event: DataEvent | DeliverySettlement | ActivationTerminalSettlement
    ) -> list[RuntimeAction]:
        key = (
            event.request,
            event.target_node,
            event.order_lane_id,
            event.order_event_id or event.delivery_id,
        )
        self._order_deliveries[key].add(event.delivery_id)
        self._delivery_requests[event.delivery_id] = event.request
        if key in self._settled_orders:
            self._mark(event.delivery_id, Milestone.ACTIVATION_SETTLED)
        if not isinstance(event, DataEvent):
            plan = self._group_plan(event)  # type: ignore[arg-type]
            if plan.kind is GroupKind.ABC:
                required = Milestone.OBSERVED
            elif plan.kind is GroupKind.PREFIX_JOIN:
                required = Milestone.CONTRIBUTION_COMMITTED
            elif self.plan.is_slb(event.target_node):
                required = Milestone.ACTIVATION_SETTLED
            else:
                required = Milestone.OBSERVED
            admitted = self.predecessors.admit(
                delivery_id=event.delivery_id,
                predecessor_delivery_id=event.predecessor_delivery_id,
                required=required,
                value=event,
            )
            self._diagnose_delivery_order(event, required, admitted)
            if not admitted:
                return []
            return self._process_settlement(event, plan)

        plan = self._group_plan(event)
        if plan.kind is GroupKind.ABC:
            required = Milestone.OBSERVED
        elif plan.kind is GroupKind.PREFIX_JOIN:
            required = Milestone.CONTRIBUTION_COMMITTED
        elif self.plan.is_slb(event.target_node):
            required = Milestone.ACTIVATION_SETTLED
        else:
            required = Milestone.OBSERVED
        admitted = self.predecessors.admit(
            delivery_id=event.delivery_id,
            predecessor_delivery_id=event.predecessor_delivery_id,
            required=required,
            value=event,
        )
        self._diagnose_delivery_order(event, required, admitted)
        if not admitted:
            return []
        return self._process_data(event, plan)

    def _diagnose_delivery_order(
        self,
        event: DataEvent | DeliverySettlement | ActivationTerminalSettlement,
        required: Milestone,
        admitted: bool,
    ) -> None:
        if not runtime_diagnostics_enabled():
            return
        predecessor = event.predecessor_delivery_id
        current = None if predecessor is None else self.predecessors.milestone(predecessor)
        runtime_diagnostic(
            "runtime order delivery request=%r node=%s lane=%s delivery=%s "
            "predecessor=%s required=%s predecessor_milestone=%s decision=%s",
            event.request,
            event.target_node,
            event.order_lane_id,
            event.delivery_id,
            predecessor,
            required.name,
            None if current is None else current.name,
            "WAIT_START" if not admitted else "ADMIT",
        )

    def _process_settlement(
        self,
        event: DeliverySettlement | ActivationTerminalSettlement,
        plan,
    ) -> list[RuntimeAction]:
        if plan.kind is GroupKind.PREFIX_JOIN:
            bucket = self.prefix_buckets.observe_settlement(plan, event)
            self._prefix_events[bucket.key].append(event)
        if runtime_diagnostics_enabled():
            runtime_diagnostic(
                "runtime group no-payload request=%r node=%s group=%s slot=%s "
                "delivery=%s kind=%s outcome=%s transition=%s",
                event.request,
                plan.port.node_key,
                plan.port.group_id,
                event.slot_id,
                event.delivery_id,
                plan.kind.value,
                event.outcome.value,
                "NO_CHANGE"
                if plan.kind is GroupKind.PREFIX_JOIN
                else "COLLECTING->SKIP",
            )
        # Once admitted, a no-payload event has no business activation of its
        # own and may settle both milestones. FAILED/CANCELLED GC fencing is
        # performed by the request coordinator.
        actions = self._mark(event.delivery_id, Milestone.ACTIVATION_SETTLED)
        # A no-payload facet never creates an ActivationRequest, but its direct
        # business-prefix lease still has to be closed by the executor.
        if event.lease_id:
            actions.append(GroupSkipped(
                event.request,
                plan.port.node_key,
                plan.port.group_id,
                event.delivery_id,
                event.reason or f"no-payload contribution {event.outcome.value}",
                source_events=(event,),
                bucket_id=event.delivery_id,
                lease_ids=tuple(filter(None, (event.lease_id,))),
            ))
        actions.extend(self._after_lease_change())
        return actions

    def _group_plan(self, event: DataEvent):
        group_id = event.group_id
        if (event.target_node, group_id) not in self.plan.groups:
            if self.plan.is_abc_merge_node(event.target_node):
                group_id = ABC_MERGE_GROUP
            else:
                raise RuntimeInvariantError(
                    f"unknown target group {event.target_node}#{event.group_id}"
                )
        return self.plan.group_plan(event.target_node, group_id)

    def _process_data(self, event: DataEvent, plan) -> list[RuntimeAction]:
        actions: list[RuntimeAction] = []
        if plan.kind is GroupKind.DIRECT:
            action = DirectGroup(plan).accept(event)
            actions.extend(self._mark(event.delivery_id, Milestone.CONTRIBUTION_COMMITTED))
            if isinstance(action, GroupSkipped):
                action = GroupSkipped(
                    action.request,
                    action.node_key,
                    action.group_id,
                    action.delivery_id,
                    action.reason,
                    event,
                    bucket_id=action.bucket_id,
                    lease_ids=tuple(filter(None, (event.lease_id,))),
                )
                if self.plan.is_slb(event.target_node):
                    self._register_barrier(event, plan.port.group_id)
                    actions.extend(self._settle_barrier_for_skip(event, plan.port.group_id))
                else:
                    actions.extend(self._mark(event.delivery_id, Milestone.ACTIVATION_SETTLED))
                actions.append(action)
            else:
                actions.extend(self._emit_or_gate(action))
        elif plan.kind is GroupKind.PREFIX_JOIN:
            resolved_key = self.prefix_buckets.key_for(plan, event)
            key, _ = resolved_key
            scope_id = plan.join_scope.sink_port.key
            if self.leases.scope_slot_resolved(
                scope_id, key.occurrence_key, event.slot_id, event.request
            ):
                raise RuntimeInvariantError(
                    f"data {event.delivery_id!r} arrived after its root lease resolved"
                )
            bucket = self.prefix_buckets.accept(
                plan, event, resolved_key=resolved_key
            )
            self._prefix_events[bucket.key].append(event)
            actions.extend(self._mark(event.delivery_id, Milestone.CONTRIBUTION_COMMITTED))
            actions.extend(self._after_lease_change())
        else:
            abc_key = (event.request, plan.port.node_key)
            already_fired = self.abc_buckets.fired(*abc_key)
            if already_fired:
                actions.extend(self._mark(event.delivery_id, Milestone.ACTIVATION_SETTLED))
                if (
                    event.lease_id
                    or event.framework_meta.get("lease_memberships")
                ):
                    actions.append(GroupSkipped(
                        event.request,
                        plan.port.node_key,
                        plan.port.group_id,
                        event.delivery_id,
                        "ABC already fired for this graph call",
                        event,
                        bucket_id=f"{plan.port.node_key}#ABC",
                        lease_ids=tuple(filter(None, (event.lease_id,))),
                    ))
                return actions
            self._abc_events[abc_key].append(event)
            action = self.abc_buckets.accept(plan, event)
            actions.extend(self._mark(event.delivery_id, Milestone.CONTRIBUTION_COMMITTED))
            if action is not None:
                actions.extend(self._emit_or_gate(action))
                selected = {item.delivery_id for item in action.contributing_events}
                for ignored in self._abc_events.pop(abc_key, ()):
                    if (
                        ignored.delivery_id not in selected
                        and (
                            ignored.lease_id
                            or ignored.framework_meta.get("lease_memberships")
                        )
                    ):
                        actions.append(GroupSkipped(
                            ignored.request,
                            plan.port.node_key,
                            plan.port.group_id,
                            ignored.delivery_id,
                            "ABC contribution was not selected by the first-N trigger",
                            ignored,
                            bucket_id=f"{plan.port.node_key}#ABC",
                            lease_ids=tuple(filter(None, (ignored.lease_id,))),
                        ))
        return actions

    def _mark(self, delivery_id: str, milestone: Milestone) -> list[RuntimeAction]:
        ready_events = self.predecessors.mark(delivery_id, milestone)
        ready_actions = self.activation_gates.mark(delivery_id, milestone)
        if runtime_diagnostics_enabled() and (ready_events or ready_actions):
            runtime_diagnostic(
                "runtime order release request=%r node=%s predecessor=%s milestone=%s "
                "deliveries=%s activations=%s",
                self._delivery_requests.get(delivery_id),
                self.node_key,
                delivery_id,
                milestone.name,
                bounded(getattr(item, "delivery_id", "unknown") for item in ready_events),
                bounded(item.activation_id for item in ready_actions),
            )
        actions: list[RuntimeAction] = []
        for event in ready_events:
            if isinstance(event, DataEvent):
                actions.extend(self._process_data(event, self._group_plan(event)))
            elif isinstance(event, (DeliverySettlement, ActivationTerminalSettlement)):
                actions.extend(self._process_settlement(event, self._group_plan(event)))
        for action in ready_actions:
            actions.extend(self._emit(action))
        return actions

    def _after_lease_change(self) -> list[RuntimeAction]:
        actions: list[RuntimeAction] = []
        for action in self.prefix_buckets.finalize_ready(self.leases):
            actions.extend(self._emit_or_gate(action))
        for bucket in self.prefix_buckets.drain_impossible():
            observed = tuple(self._prefix_events.pop(bucket.key, ()))
            lease_ids = tuple(dict.fromkeys(
                str(event.lease_id)
                for event in observed
                if getattr(event, "lease_id", None)
            ))
            actions.append(GroupSkipped(
                bucket.key.request,
                bucket.key.owner_node,
                bucket.key.group_id,
                bucket.key.occurrence_key,
                "all causal input slots closed before the group became complete",
                next((event for event in observed if isinstance(event, DataEvent)), None),
                source_events=observed,
                bucket_id=bucket.key.occurrence_key,
                lease_ids=lease_ids,
            ))
            if bucket.order_lane_id and self.plan.is_slb(bucket.key.owner_node):
                actions.extend(self._settle_prefix_bucket_skip(bucket, observed))
        return actions

    def _settle_prefix_bucket_skip(
        self, bucket, observed: tuple[object, ...]
    ) -> list[RuntimeAction]:
        assert bucket.order_lane_id is not None
        assert bucket.order_event_id is not None
        delivery_ids = {
            str(event.delivery_id)
            for event in observed
            if getattr(event, "delivery_id", None)
        }
        delivery_ids.add(bucket.order_event_id)
        for delivery_id in delivery_ids:
            self.order_barrier.register(
                request=bucket.key.request,
                node_key=bucket.key.owner_node,
                lane_id=bucket.order_lane_id,
                order_event_id=bucket.order_event_id,
                group_id=bucket.key.group_id,
                delivery_id=delivery_id,
                expected_groups=bucket.plan.order_expected_groups,
            )
        _settlement, released = self.order_barrier.settle_group(
            request=bucket.key.request,
            node_key=bucket.key.owner_node,
            lane_id=bucket.order_lane_id,
            order_event_id=bucket.order_event_id,
            group_id=bucket.key.group_id,
            outcome=ActivationOutcome.SKIPPED,
        )
        actions: list[RuntimeAction] = []
        for delivery_id in released:
            actions.extend(self._mark(delivery_id, Milestone.ACTIVATION_SETTLED))
        return actions

    def _emit_or_gate(self, action: ActivationRequest) -> list[RuntimeAction]:
        if (
            self.plan.is_slb(action.node_key)
            and action.kind is not GroupKind.ABC
            and action.contributing_events
        ):
            if action.kind is GroupKind.PREFIX_JOIN:
                group = self.plan.group_plan(action.node_key, action.group_id)
                valid = (
                    action.order_lane_id == group.order_lane_id
                    and action.order_event_id is not None
                )
            else:
                lanes = {event.order_lane_id for event in action.contributing_events}
                order_events = {
                    event.order_event_id or event.delivery_id
                    for event in action.contributing_events
                }
                predecessors = {
                    event.predecessor_delivery_id
                    for event in action.contributing_events
                }
                valid = len(lanes) == len(order_events) == len(predecessors) == 1
            if not valid:
                raise RuntimeInvariantError(
                    "an SLB activation must carry one static logical lane and order event"
                )
        if self.plan.is_slb(action.node_key) and action.predecessor_delivery_id:
            admitted = self.activation_gates.admit(
                delivery_id=action.activation_id,
                predecessor_delivery_id=action.predecessor_delivery_id,
                required=Milestone.ACTIVATION_SETTLED,
                value=action,
            )
            if runtime_diagnostics_enabled():
                current = self.activation_gates.milestone(
                    action.predecessor_delivery_id
                )
                runtime_diagnostic(
                    "runtime order activation request=%r node=%s group=%s "
                    "activation=%s lane=%s predecessor=%s required=%s "
                    "predecessor_milestone=%s decision=%s",
                    action.request,
                    action.node_key,
                    action.group_id,
                    action.activation_id,
                    action.order_lane_id,
                    action.predecessor_delivery_id,
                    Milestone.ACTIVATION_SETTLED.name,
                    None if current is None else current.name,
                    "ADMIT" if admitted else "WAIT_START",
                )
            if not admitted:
                if action.bucket_key is not None:
                    self.prefix_buckets._buckets[action.bucket_key].state = BucketState.ORDER_WAIT
                return []
        return self._emit(action)

    def _emit(self, action: ActivationRequest) -> list[RuntimeAction]:
        if action.activation_id in self._running:
            raise RuntimeInvariantError(f"activation {action.activation_id!r} emitted twice")
        self._running[action.activation_id] = action
        self._activation_requests[action.activation_id] = action.request
        if action.bucket_key is not None:
            self.prefix_buckets.mark_running(action.bucket_key)
        if self.plan.is_slb(action.node_key) and action.order_lane_id and action.order_event_id:
            if action.kind is GroupKind.PREFIX_JOIN:
                self._register_action_barrier(action)
            else:
                first = action.contributing_events[0] if action.contributing_events else None
                if first is not None:
                    self._register_barrier(first, action.group_id)
        if runtime_diagnostics_enabled():
            runtime_diagnostic(
                "runtime activation start request=%r node=%s group=%s kind=%s "
                "activation=%s bucket=%s payload_fields=%s contributing=%s",
                action.request,
                action.node_key,
                action.group_id,
                action.kind.value,
                action.activation_id,
                None if action.bucket_key is None else action.bucket_key.occurrence_key,
                bounded(sorted(action.payload.keys())),
                bounded(event.event_id for event in action.contributing_events),
            )
        return [action]

    def _register_action_barrier(self, action: ActivationRequest) -> None:
        assert action.order_lane_id is not None
        assert action.order_event_id is not None
        expected = tuple(action.metadata.get("order_expected_groups", ()))
        delivery_ids = {
            event.delivery_id for event in action.contributing_events
        }
        delivery_ids.add(action.order_event_id)
        for delivery_id in delivery_ids:
            self.order_barrier.register(
                request=action.request,
                node_key=action.node_key,
                lane_id=action.order_lane_id,
                order_event_id=action.order_event_id,
                group_id=action.group_id,
                delivery_id=delivery_id,
                expected_groups=expected,
            )

    def _register_barrier(self, event: DataEvent, group_id: str) -> None:
        raw = event.framework_meta.get("parallel_group_ids", ())
        expected = tuple(str(item) for item in raw) if isinstance(raw, (tuple, list)) else ()
        self.order_barrier.register(
            request=event.request,
            node_key=event.target_node,
            lane_id=event.order_lane_id,
            order_event_id=event.order_event_id or event.delivery_id,
            group_id=group_id,
            delivery_id=event.delivery_id,
            expected_groups=expected,
        )

    def _settle_barrier_for_skip(self, event: DataEvent, group_id: str) -> list[RuntimeAction]:
        settlement, delivery_ids = self.order_barrier.settle_group(
            request=event.request,
            node_key=event.target_node,
            lane_id=event.order_lane_id,
            order_event_id=event.order_event_id or event.delivery_id,
            group_id=group_id,
            outcome=ActivationOutcome.SKIPPED,
        )
        actions: list[RuntimeAction] = []
        if settlement is not None:
            for delivery_id in delivery_ids:
                actions.extend(self._mark(delivery_id, Milestone.ACTIVATION_SETTLED))
        return actions

    def _complete(
        self,
        activation_id: str,
        outcome: ActivationOutcome,
        reason: str | None,
        expected_request: object | None,
    ) -> list[RuntimeAction]:
        action = self._running.get(activation_id)
        if action is None:
            if expected_request is not None and expected_request in self._fenced:
                return []
            raise RuntimeInvariantError(f"unknown running activation {activation_id!r}")
        if expected_request is not None and action.request != expected_request:
            raise RuntimeInvariantError(
                f"activation {activation_id!r} belongs to request "
                f"{action.request!r}, not {expected_request!r}"
            )
        self._running.pop(activation_id)
        if action.bucket_key is not None:
            self.prefix_buckets.mark_done(action.bucket_key)
            self._prefix_events.pop(action.bucket_key, None)
        if runtime_diagnostics_enabled():
            runtime_diagnostic(
                "runtime activation end request=%r node=%s group=%s "
                "activation=%s outcome=%s reason=%s",
                action.request,
                action.node_key,
                action.group_id,
                activation_id,
                outcome.value,
                None if reason is None else reason[:256],
            )
        released: list[RuntimeAction] = []
        if self.plan.is_slb(action.node_key) and action.order_lane_id and action.order_event_id:
            settlement, delivery_ids = self.order_barrier.settle_group(
                request=action.request,
                node_key=action.node_key,
                lane_id=action.order_lane_id,
                order_event_id=action.order_event_id,
                group_id=action.group_id,
                outcome=outcome,
                activation_id=activation_id,
                reason=reason,
            )
            if settlement is not None:
                for delivery_id in delivery_ids:
                    released.extend(self._mark(delivery_id, Milestone.ACTIVATION_SETTLED))
        else:
            for event in action.contributing_events:
                released.extend(self._mark(event.delivery_id, Milestone.ACTIVATION_SETTLED))
        return released

    def _discard_request(self, request: object) -> None:
        running = [
            action.activation_id for action in self._running.values()
            if action.request == request
        ]
        pending_events = [
            event for event in self.predecessors.pending_values()
            if getattr(event, "request", None) == request
        ]
        pending_actions = [
            action for action in self.activation_gates.pending_values()
            if action.request == request
        ]
        if running or pending_events or pending_actions:
            raise RuntimeInvariantError(
                f"cannot discard active request; running={running}, "
                f"pending_events={len(pending_events)}, pending_actions={len(pending_actions)}"
            )
        self._purge_request_state(request, force=False)

    def _fence_request(
        self,
        request: object,
        outcome: ActivationOutcome,
        reason: str | None,
    ) -> None:
        if request in self._fenced:
            return
        self._fenced[request] = (outcome, reason)
        self._purge_request_state(request, force=True)

    def _purge_request_state(self, request: object, *, force: bool) -> None:
        """Remove every reducer-owned value for one request.

        Normal completion reaches this method only after activity is drained.
        A fence additionally removes running and gated activations because no
        work for that request may be scheduled after its tombstone is set.
        """

        delivery_ids = {
            delivery_id
            for delivery_id, item_request in self._delivery_requests.items()
            if item_request == request
        }
        activation_ids = {
            activation_id
            for activation_id, item_request in self._activation_requests.items()
            if item_request == request
        }
        if force:
            activation_ids.update(
                action.activation_id
                for action in self.activation_gates.pending_values()
                if action.request == request
            )
        self.predecessors.forget(delivery_ids)
        self.activation_gates.forget(delivery_ids | activation_ids)
        for delivery_id in delivery_ids:
            self._delivery_requests.pop(delivery_id, None)
        for activation_id in activation_ids:
            self._activation_requests.pop(activation_id, None)
            if force:
                self._running.pop(activation_id, None)

        self.inbox.discard_request(request)  # type: ignore[arg-type]
        self.leases.discard_request(request)
        self.prefix_buckets.discard_request(request)  # type: ignore[arg-type]
        self.abc_buckets.discard_request(request)  # type: ignore[arg-type]
        self.order_barrier.discard_request(request)  # type: ignore[arg-type]
        self._order_deliveries = defaultdict(
            set,
            {key: value for key, value in self._order_deliveries.items() if key[0] != request},
        )
        self._settled_orders = {key for key in self._settled_orders if key[0] != request}
        self._prefix_events = defaultdict(
            list,
            {key: value for key, value in self._prefix_events.items() if key.request != request},
        )
        self._abc_events = defaultdict(
            list,
            {key: value for key, value in self._abc_events.items() if key[0] != request},
        )

    @property
    def running_activations(self) -> tuple[ActivationRequest, ...]:
        return tuple(self._running.values())

    @property
    def owner_loop(self) -> asyncio.AbstractEventLoop | None:
        """Event loop that owns the reducer task, once lazily started."""

        return self._owner_loop

    def retains_request_data(self, request: object) -> bool:
        """Return whether a reducer still owns values for ``request``."""

        if any(
            getattr(event, "request", None) == request
            for event in self.predecessors.pending_values()
        ):
            return True
        if any(
            action.request == request
            for action in self.activation_gates.pending_values()
        ):
            return True
        if any(key.request == request for key in self.prefix_buckets.buckets):
            return True
        return any(key[0] == request for key in self._abc_events)


__all__ = ["NodeRuntime"]
