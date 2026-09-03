"""Compiled-graph execution orchestration.

This is intentionally the only layer that knows about the compiler, runtime,
transport and cancellation packages at once.  Applications register forwards
and submit a graph call; token paths, route facets, predecessor lanes and
causal leases are framework-owned details.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import os
import threading
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Mapping

from omni_flow.utils import logging

from .. import timeline as _timeline
from ..roles.cancellation import (
    CancelReceipt,
    CancelReceiptState,
)
from ..graph import ABC_MERGE_GROUP, CompiledGraph, GroupKind, GroupPlan
from ..protocol import (
    ActivationOutcome,
    DataEvent,
    DeliveryOutcome,
    DeliverySettlement,
    LeaseOutcome,
    LeaseSeal,
    LeaseSealBatch,
    PathToken,
    ProtocolInvariantError,
    RequestKey,
    ResultEnvelope,
    ResultKind,
    TerminalOutcome,
    TerminalStatus,
    deterministic_id,
    make_activation_terminal_settlement,
    make_delivery_id,
    make_event_id,
    make_lease_id,
    make_lease_seal,
    make_lease_seal_batch,
    make_occurrence_id,
    make_result,
)
from ..protocol.events import _make_derived_data_event
from ..runtime import (
    ActivationRequest,
    GCScheduler,
    GraphLifecycle,
    GroupSkipped,
    GroupedInputs,
    NodeRuntime,
)
from ..runtime.errors import RuntimeInvariantError
from ..runtime.diagnostics import runtime_diagnostic, runtime_diagnostics_enabled
from ..support.async_iterator import close_async_iterator
from ..transport import (
    CanonicalRouteCache,
    DeliveryFailed,
    HandlerSet,
    InMemoryTransport,
    RetirementLease,
    Transport,
)
from .coordinator import NodeExecutionCoordinator
from .invocation import ForwardInvocation, _CURRENT
from .models import (
    GraphCallHandle,
    LeaseMembership,
    OrderMembership,
)
from .registry import ForwardRegistry


logger = logging.getLogger(__name__)


# Delivery tasks inherit this context variable from the activation that
# created them.  When an in-process delivery schedules another activation we
# can therefore retain the logical await tree even though asyncio exposes no
# public parent-task API.  The tree is used only to choose cancellation roots;
# request state and business payloads never depend on it.
_ACTIVATION_TASK: contextvars.ContextVar[asyncio.Task | None] = (
    contextvars.ContextVar("omni_flow_activation_task", default=None)
)


@dataclass(frozen=True)
class _Route:
    route_id: str
    source_node: str
    target_node: str
    group_id: str
    slot_id: str
    field_mapping: Mapping[str, str]
    order_lane_id: str
    broadcast_ordinal: int = 0


@dataclass(slots=True)
class _ContextCreationFlight:
    """Cross-loop, request-scoped context creation single-flight."""

    mode: str
    graph_call: str
    graph_id: str
    owner_loop: asyncio.AbstractEventLoop
    future: concurrent.futures.Future
    target_role: str | None = None
    owner_task: asyncio.Task | None = None
    context: "GraphCallContext | None" = None
    waiters: int = 0


@dataclass(slots=True)
class _SharedNodeRuntime:
    """One reducer task shared by request bindings on one owner loop."""

    runtime: NodeRuntime
    users: int = 0


async def _drain_critical_task(
    task: asyncio.Task,
) -> tuple[Any, asyncio.CancelledError | None]:
    """Drain a shielded commit task despite repeated parent cancellation.

    This deliberately avoids ``Task.uncancel`` so the transaction contract is
    identical on every supported Python version.  The caller decides when to
    restore the first observed cancellation after inspecting the commit
    result and completing rollback.
    """

    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
    return task.result(), cancellation


def _validate_idle_resource_releaser(
    releaser: Callable[[], object] | None,
) -> None:
    if releaser is None:
        return
    if not callable(releaser):
        raise TypeError("idle resource releaser must be callable")


def _lease_memberships(event: object) -> tuple[LeaseMembership, ...]:
    meta = getattr(event, "framework_meta", {})
    raw = meta.get("lease_memberships", ()) if isinstance(meta, Mapping) else ()
    return tuple(LeaseMembership.from_wire(item) for item in raw)


def _order_memberships(event: object) -> tuple[OrderMembership, ...]:
    meta = getattr(event, "framework_meta", None)
    if not isinstance(meta, Mapping):
        meta = getattr(event, "detail", {})
    raw = meta.get("order_memberships", ()) if isinstance(meta, Mapping) else ()
    return tuple(OrderMembership.from_wire(item) for item in raw)


class GraphCallContext:
    """All live state for one ``(session_id, gc_id)`` request."""

    def __init__(
        self,
        engine: "ControlFlowEngine",
        request: RequestKey,
        graph_call: str,
        inputs: Any,
        user_meta: Mapping[str, Any],
        *,
        remote: bool = False,
        idle_resource_releaser: Callable[[], object] | None = None,
    ) -> None:
        self.engine = engine
        self.plan = engine.plan
        self.transport = engine.transport
        self.request = request
        self.graph_call = graph_call
        self.inputs = inputs
        self.user_meta = dict(user_meta)
        self.remote = remote
        self._idle_resource_releaser = idle_resource_releaser
        self.lifecycle = GraphLifecycle(request)
        owned = {
            node for node in self.plan.nodes
            if engine.local_role is None or node.split(".", 1)[0] == engine.local_role
        }
        # The process that originates the graph call always owns its source
        # and sink reducer even when Role.local_role names another role (the
        # single-process Role facade is one such valid topology).
        if not remote:
            owned.add(graph_call)
        self._owned_nodes = owned
        # Handlers remain request scoped, but their reducers are acquired from
        # the engine's per-loop node pool in ``start``.  This preserves dynamic
        # graph paths: registering a lightweight binding does not create any
        # request reducer state, and the shared runtime starts only when that
        # request actually receives DATA, SETTLEMENT, or LEASE for the node.
        self.coordinators: dict[str, NodeExecutionCoordinator] = {}
        self._runtime_owner_loop: asyncio.AbstractEventLoop | None = None
        self._shared_runtimes_released = False
        self._tasks: set[asyncio.Task] = set()
        self._task_parents: dict[asyncio.Task, asyncio.Task | None] = {}
        self._started_coordinators: set[str] = set()
        self._registered_handler_nodes: set[str] = set()
        self._registration_generation: int | None = None
        self._source_task: asyncio.Task | None = None
        self._finish_task: asyncio.Task | None = None
        self._close_lock = threading.Lock()
        self._close_future: concurrent.futures.Future | None = None
        self._finished = asyncio.Event()
        self._lane_lock = asyncio.Lock()
        self._terminal_lock = asyncio.Lock()
        self._lane_tails: dict[str, str] = {}
        self._logical_order_tails: dict[str, str] = {}
        self._scheduler_admitted = False
        self._remote_idle_cleanup_handle: asyncio.TimerHandle | None = None
        self._remote_hard_orphan_handle: asyncio.TimerHandle | None = None
        self._hard_orphan_retiring = False
        self._remote_retiring = False
        self._remote_retirement_lease: RetirementLease | None = None
        self._inbound_delivery_depth = 0
        self._idle_release_pending = False
        self._idle_release_epoch = 0
        self._idle_release_task: asyncio.Task | None = None
        self._timeline_arrivals: dict[
            str, tuple[float, float, float | None]
        ] = {}
        self._fenced = False
        self._cancel_reason = ""
        self._open_leases: dict[str, LeaseMembership] = {}
        self._sealed_leases: set[str] = set()
        self._children: dict[str, set[str]] = defaultdict(set)
        self._lease_commit_lock = asyncio.Lock()
        self._lease_sealing: dict[str, LeaseSeal] = {}
        self._closing = False
        self._pre_finish_finalizers: list[Callable[[], object]] = []
        self._pre_finish_task: asyncio.Task | None = None
        self._heavy_drain_task: asyncio.Task | None = None
        self._heavy_state_drained = False
        self._route_cache_cleanup_attempted = False
        self._internal_results: dict[str, ResultEnvelope] = {}

    @property
    def allows_business(self) -> bool:
        return not self._fenced and not self._closing

    def register_pre_finish_finalizer(self, finalizer: Callable[[], object]) -> None:
        """Register stable request cleanup which must finish before final."""

        if not callable(finalizer):
            raise TypeError("pre-finish finalizer must be callable")
        if self._closing:
            raise RuntimeError("pre-finish finalizers are closed")
        self._pre_finish_finalizers.append(finalizer)

    async def _release_activity(self, kind: str) -> None:
        """Release activity and clean resources once all local owners are idle."""

        self.lifecycle.activity.release(kind)
        await self._maybe_release_idle_resources()
        self._maybe_schedule_remote_idle()
        self._maybe_schedule_remote_hard_orphan()

    def _acquire_activity(self, kind: str) -> None:
        self._idle_release_pending = True
        self._idle_release_epoch += 1
        self._cancel_remote_retire_timers()
        self.lifecycle.activity.acquire(kind)

    def _mark_resource_activity(self) -> None:
        """Record that this idle epoch may now own MemoryManager resources."""

        self._idle_release_pending = True
        self._idle_release_epoch += 1

    def _nodes_retaining_request_data(self) -> set[str]:
        return {
            node
            for node, coordinator in self.coordinators.items()
            if coordinator.runtime.retains_request_data(self.request)
        }

    def _active_runtime_nodes(self) -> set[str]:
        """Nodes that observed traffic or still report request-owned state."""

        return set(self._started_coordinators) | self._nodes_retaining_request_data()

    def _locally_quiescent(self) -> bool:
        return (
            self._inbound_delivery_depth == 0
            and not self.lifecycle.activity.counts
            and not self._nodes_retaining_request_data()
        )

    async def _run_idle_resource_releaser(self, epoch: int) -> None:
        """Run and settle one release epoch independently of its waiters."""

        task = asyncio.current_task()
        succeeded = False
        try:
            assert self._idle_resource_releaser is not None
            result = self._idle_resource_releaser()
            if inspect.isawaitable(result):
                await result
            succeeded = True
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("idle resource releaser failed for %r", self.request)
        finally:
            if self._idle_release_task is task:
                self._idle_release_task = None
                if succeeded and self._idle_release_epoch == epoch:
                    self._idle_release_pending = False
                self._maybe_schedule_remote_idle()
                self._maybe_schedule_remote_hard_orphan()

    async def _wait_for_idle_release(self) -> None:
        task = self._idle_release_task
        if task is None:
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # The release task owns its own state transition and keeps running.
            raise

    async def _maybe_release_idle_resources(self) -> None:
        releaser = self._idle_resource_releaser
        if (
            releaser is None
            or not self._idle_release_pending
            or not self._locally_quiescent()
        ):
            return
        if self._idle_release_task is None:
            epoch = self._idle_release_epoch
            self._idle_release_task = asyncio.create_task(
                self._run_idle_resource_releaser(epoch),
                name=f"token-path-idle-release:{self.request.gc_id}",
            )
        await self._wait_for_idle_release()

    def _fenced_activation_outcome(self) -> tuple[ActivationOutcome, str]:
        """Return the already-fixed graph outcome for interrupted work."""

        if self.lifecycle.activity.terminal is TerminalStatus.FAILED:
            return (
                ActivationOutcome.FAILED,
                self._cancel_reason or "failed sibling cancelled",
            )
        return ActivationOutcome.CANCELLED, self._cancel_reason or "cancelled"

    def _publish_local_terminal_status(
        self,
        terminal_status: TerminalStatus,
    ) -> None:
        """Expose the local outcome before transport tombstone installation.

        The owner installs its full tombstone only after SYSTEM_FINISH receives
        an ACK.  Remote contexts never receive that result at all.  Publishing
        this status-only fence lets either process ACK-and-drop DATA after a
        confirmed cancellation without pretending that the unique final frame
        has already been accepted.  Lightweight/custom transports may omit the
        optional hook and retain their historical fail-closed behavior.
        """

        mark_status = getattr(self.transport, "mark_terminal_status", None)
        if mark_status is not None:
            mark_status(self.request, terminal_status)

    async def start(self) -> None:
        if not self.coordinators:
            owner_loop = asyncio.get_running_loop()
            self._runtime_owner_loop = owner_loop
            runtimes = self.engine.acquire_node_runtimes(self._owned_nodes)
            try:
                coordinators = {
                    node: NodeExecutionCoordinator(self, node, runtimes[node])
                    for node in self._owned_nodes
                }
            except BaseException:
                self.engine.release_node_runtimes(
                    runtimes, owner_loop=owner_loop
                )
                self._runtime_owner_loop = None
                raise
            self.coordinators = coordinators
        bind_graph = getattr(self.transport, "bind_graph", None)
        if bind_graph is not None:
            self._registration_generation = bind_graph(
                self.request, self.engine.graph_id
            )
        local_endpoint = getattr(self.transport, "local_endpoint", None)
        bind_result_owner = getattr(self.transport, "bind_result_owner", None)
        if (
            not self.remote
            and bind_result_owner is not None
            and local_endpoint is not None
        ):
            bind_result_owner(self.request, local_endpoint)
        # Register only lightweight request bindings. The shared reducer and
        # request-specific state are both created lazily on protocol traffic.
        for node, coordinator in self.coordinators.items():
            handlers = HandlerSet(
                on_data=lambda event, coordinator=coordinator: self._receive_data(
                    coordinator, event
                ),
                on_settlement=coordinator.receive,
                on_lease=coordinator.receive,
                on_result=self._receive_public_result,
                on_delivery_begin=self._inbound_delivery_started,
                on_delivery_end=self._inbound_delivery_finished,
                on_resource_activity=self._mark_resource_activity,
            )
            register = getattr(self.transport, "register_handlers", None)
            if register is None:
                raise TypeError("execution transport must support request-scoped handlers")
            register(self.request, node, handlers)
            self._registered_handler_nodes.add(node)
        if not self.remote:
            register = getattr(self.transport, "register_handlers", None)
            assert register is not None
            register(
                self.request,
                "__result_owner__",
                HandlerSet(on_result=self._receive_result),
            )
            self._registered_handler_nodes.add("__result_owner__")
        if self.remote:
            return
        # Do not acquire source activity before the task has entered its
        # coroutine.  ``Task.cancel()`` may retire a newly-created task before
        # its first event-loop turn; in that case the coroutine's ``finally``
        # block never runs and a pre-acquired activity count would permanently
        # fence the session scheduler.  The handshake also keeps
        # ``start_graph_call`` from publishing a usable handle until the source
        # owns the activity it will release.
        source_started = asyncio.get_running_loop().create_future()

        async def run_source() -> None:
            self._acquire_activity("activation")
            if not source_started.done():
                source_started.set_result(True)
            await self._run_source()

        self._source_task = asyncio.create_task(
            run_source(), name=f"token-path-source:{self.request.gc_id}"
        )
        self._tasks.add(self._source_task)

        def source_done(task: asyncio.Task) -> None:
            # A task cancelled before its coroutine starts never executes
            # ``run_source``.  Wake the start handshake without manufacturing
            # activity that nobody owns.
            if not source_started.done():
                source_started.set_result(False)
            self._task_done(task)

        self._source_task.add_done_callback(source_done)
        self._finish_task = asyncio.create_task(
            self._finish_when_idle(), name=f"token-path-finish:{self.request.gc_id}"
        )
        if not await asyncio.shield(source_started):
            # Preserve the source task's original cancellation/failure so the
            # context-creation transaction rolls back its scheduler admission.
            await self._source_task

    async def _receive_data(
        self,
        coordinator: NodeExecutionCoordinator,
        event: DataEvent,
    ) -> None:
        """Attach request tracing and receive timestamps before reduction.

        The target activation id is only known after the reducer has accepted
        all contributions, so the immutable event carries process-local
        arrival anchors until ``_execute`` can open the canonical activation
        span.  These private values are never sent back over the wire.
        """
        if _timeline.timeline_enabled():
            recorder = _timeline.get_recorder()
            if recorder is not None:
                trace_id = str(event.user_meta.get("_tl_request_trace_id") or "")
                if trace_id:
                    recorder.enable_request_trace(
                        trace_id,
                        event.request.gc_id,
                        session_id=event.request.session_id,
                        request_id=str(event.user_meta.get("_tl_request_id") or ""),
                    )
                self._timeline_arrivals[event.delivery_id] = (
                    _timeline.clock.now(),
                    _timeline.clock.wall_now(),
                    event.framework_meta.get("_tl_send_wall"),
                )
        await coordinator.receive(event)

    async def _receive_public_result(self, _: object) -> None:
        # The graph-call binding is the transport endpoint for the one final
        # public envelope.  ResultStream was already committed atomically by
        # the immutable result-owner handler before that ACK is returned.
        return None

    async def _receive_result(self, event: ResultEnvelope) -> ResultEnvelope:
        if self.remote:
            raise RuntimeError("remote context cannot own graph results")
        if event.kind is ResultKind.SYSTEM_FINISH:
            return self.lifecycle.results.commit_finish(event)
        reserved_internal = self._internal_results.get(event.result_id)
        if event.kind is ResultKind.ERROR:
            if reserved_internal is not None:
                if reserved_internal != event:
                    raise RuntimeInvariantError("ERROR reservation conflicts")
                return self.lifecycle.results.commit_terminal_error(event)
            # Remote workers report structured failure candidates directly to
            # the immutable result owner.  They are deliberately not exposed
            # yet: cancellation may still win before the cleanup barrier.
            self.lifecycle.fail(
                event.error or "graph failed",
                payload=event.data,
            )
            return event
        elif self._fenced or self._closing:
            raise RuntimeInvariantError("business result rejected by owner fence")
        return self.lifecycle.results.accept(
            event, internal=reserved_internal is not None
        )

    def _make_result_event(
        self,
        kind: ResultKind,
        data: Mapping[str, Any],
        *,
        identity: tuple[object, ...],
        error: str | None = None,
    ) -> ResultEnvelope:
        # A producer's wire sequence is deterministic identity material, not a
        # public ordering claim.  Only ResultStream.accept assigns public
        # contiguous sequence numbers at the immutable owner.
        # ``sequence`` is carried by msgpack and therefore must fit its uint64
        # domain.  The full BLAKE2b-128 value used here previously overflowed
        # msgpack precisely while trying to report a remote failure, masking
        # the original error with "Object of type int is not msgpack
        # serializable".  Result identity remains deterministic; the owner
        # replaces this producer-local value with its contiguous public
        # sequence when accepting the frame.
        identity_sequence = int(
            deterministic_id(
                "result-event", self.request, kind.value, *identity
            )[:16],
            16,
        )
        return make_result(
            request=self.request,
            sequence=identity_sequence,
            kind=kind,
            data=data,
            error=error,
        )

    async def _publish_result(
        self,
        kind: ResultKind,
        data: Mapping[str, Any],
        *,
        identity: tuple[object, ...],
        error: str | None = None,
    ) -> ResultEnvelope:
        event = self._make_result_event(
            kind, data, identity=identity, error=error
        )
        await self._send_result_exact(event)
        return event

    async def _send_result_exact(
        self,
        event: ResultEnvelope,
        *,
        critical: bool = False,
    ) -> None:
        error: BaseException | None = None
        timeout = float(getattr(self.transport, "send_timeout", 60.0))
        for _attempt in range(3):
            send = self.transport.send_result(
                event, target_node="__result_owner__"
            )
            send_task = asyncio.create_task(
                asyncio.wait_for(send, timeout) if critical else send
            )
            try:
                if critical:
                    _ack, cancellation = await _drain_critical_task(send_task)
                else:
                    await send_task
                    cancellation = None
            except asyncio.CancelledError:
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)
                raise
            except (DeliveryFailed, TimeoutError) as exc:
                error = exc
                if self._fenced and not critical:
                    raise
                continue
            if cancellation is not None:
                # Cancellation is never an ACK-loss retry signal.  The one
                # already-started send was drained to a definite outcome; now
                # restore cancellation without fabricating a late result.
                raise cancellation
            return
        assert error is not None
        raise error

    async def _publish_error_candidate(
        self,
        error: str,
        *,
        payload: Mapping[str, Any],
        identity: tuple[object, ...],
    ) -> ResultEnvelope:
        event = self._make_result_event(
            ResultKind.ERROR,
            payload,
            identity=identity,
            error=error,
        )
        await self._send_result_exact(event, critical=True)
        return event

    @staticmethod
    def _error_payload(error: BaseException) -> dict[str, Any]:
        """Return the baseline-compatible structured first-error payload."""

        exception_type = type(error).__name__
        message = str(error)
        error_msg = f"{exception_type}: {message}" if message else exception_type
        return {
            "exception_type": exception_type,
            "message": message,
            "error_msg": error_msg,
            "traceback": "".join(traceback.format_exception(
                type(error), error, error.__traceback__
            )),
        }

    async def _run_source(self) -> None:
        # ``start_graph_call`` may be invoked from inside another forward.  A
        # newly-created source task inherits contextvars from that parent, but
        # graph-call source dispatch is not part of the parent's activation
        # span.  Clear it for this task and restore on exit so child source
        # yield/send hooks cannot pollute the parent span.
        source_task_token = _ACTIVATION_TASK.set(asyncio.current_task())
        inherited_timeline = None
        if _timeline.get_current_span() is not None:
            inherited_timeline = _timeline.set_current_span(None)  # type: ignore[arg-type]
        try:
            activation_id = deterministic_id(
                "activation/graph-call", self.request, self.graph_call
            )
            await self._run_forward(
                activation_id=activation_id,
                node_key=self.graph_call,
                base_path=(),
                forward_result=(
                    self._rename(self.inputs, self.plan.input_name_map(self.graph_call))
                    if isinstance(self.inputs, Mapping) else self.inputs
                ),
                incoming=(),
            )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            await self.fail(exc)
        finally:
            try:
                if inherited_timeline is not None:
                    try:
                        _timeline.reset_current_span(inherited_timeline)
                    except Exception:
                        pass
                await self._release_activity("activation")
                self.lifecycle.close_source()
            finally:
                _ACTIVATION_TASK.reset(source_task_token)

    async def _inbound_delivery_started(self) -> None:
        # Never let a new tensor copy overtake the previous idle epoch's MM
        # release.  Waiting is asynchronous, so unrelated event-loop work can
        # continue while the blocking IPC runs in Role's worker thread.
        await self._wait_for_idle_release()
        self._inbound_delivery_depth += 1
        self._cancel_remote_retire_timers()

    async def _inbound_delivery_finished(self) -> None:
        if self._inbound_delivery_depth <= 0:
            raise RuntimeInvariantError("inbound delivery depth underflow")
        self._inbound_delivery_depth -= 1
        await self._maybe_release_idle_resources()
        self._maybe_schedule_remote_idle()
        self._maybe_schedule_remote_hard_orphan()

    def _cancel_remote_retire_timers(self) -> None:
        for attribute in (
            "_remote_idle_cleanup_handle",
            "_remote_hard_orphan_handle",
        ):
            handle = getattr(self, attribute)
            if handle is not None:
                handle.cancel()
                setattr(self, attribute, None)

    def _begin_remote_retirement(self) -> bool:
        """Fence new transport business at the retirement linearization point."""

        if self._remote_retiring:
            return False
        self._remote_retiring = True
        self._cancel_remote_retire_timers()
        try:
            lease = self.transport.begin_retiring(self.request)
            if not isinstance(lease, RetirementLease):
                raise TypeError(
                    "begin_retiring() must return RetirementLease"
                )
            self._remote_retirement_lease = lease
        except BaseException:
            self._remote_retiring = False
            raise
        return True

    def _abort_remote_retirement(self) -> None:
        lease = self._remote_retirement_lease
        if lease is None:
            raise RuntimeInvariantError("remote retirement has no lease")
        self.transport.cancel_retiring(self.request, lease)
        self._remote_retirement_lease = None
        self._closing = False
        self._remote_retiring = False
        self._hard_orphan_retiring = False
        self._maybe_schedule_remote_idle()
        self._maybe_schedule_remote_hard_orphan()

    async def _drain_remote_ingress(self) -> None:
        """Wait for business admitted before begin_closing to finish."""

        await self.transport.flush(self.request)

    def _maybe_schedule_remote_idle(self) -> None:
        if not self.remote or self._remote_retiring:
            return
        if self._idle_release_task is not None or not self._locally_quiescent():
            return
        if self._remote_idle_cleanup_handle is not None:
            return
        ttl = max(0.0, float(os.environ.get(
            "__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__", "30"
        )))
        loop = asyncio.get_running_loop()
        self._remote_idle_cleanup_handle = loop.call_later(
            ttl, self._schedule_remote_idle_retire
        )

    def _schedule_remote_idle_retire(self) -> None:
        self._remote_idle_cleanup_handle = None
        if self._idle_release_task is not None or not self._locally_quiescent():
            return
        asyncio.create_task(
            self._retire_remote_idle(),
            name=f"token-path-remote-idle:{self.request.gc_id}",
        )

    def _maybe_schedule_remote_hard_orphan(self) -> None:
        """Arm force-retire after prolonged local inactivity, buckets included."""

        if not self.remote or self._hard_orphan_retiring or self._remote_retiring:
            return
        if (
            self._inbound_delivery_depth
            or self.lifecycle.activity.counts
            or self._idle_release_task is not None
        ):
            return
        if self._remote_hard_orphan_handle is not None:
            return
        ttl = max(0.0, float(os.environ.get(
            "__OMNI_FLOW_REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC__", "1800"
        )))
        if ttl <= 0:
            return
        loop = asyncio.get_running_loop()
        self._remote_hard_orphan_handle = loop.call_later(
            ttl, self._schedule_remote_hard_orphan_retire
        )

    def _schedule_remote_hard_orphan_retire(self) -> None:
        self._remote_hard_orphan_handle = None
        if (
            self._inbound_delivery_depth
            or self.lifecycle.activity.counts
            or self._idle_release_task is not None
        ):
            self._maybe_schedule_remote_hard_orphan()
            return
        asyncio.create_task(
            self._retire_remote_hard_orphan(),
            name=f"token-path-remote-hard-orphan:{self.request.gc_id}",
        )

    async def _retire_remote_hard_orphan(self) -> None:
        if (
            not self.remote
            or self._hard_orphan_retiring
            or self._inbound_delivery_depth
            or self.lifecycle.activity.counts
            or self._idle_release_task is not None
        ):
            return
        try:
            if not self._begin_remote_retirement():
                return
            self._hard_orphan_retiring = True
            await self._drain_remote_ingress()
        except BaseException:
            logger.exception(
                "remote hard-orphan ingress fence failed for %r", self.request
            )
            self._abort_remote_retirement()
            return
        # All previously admitted business has finished and new business is
        # rejected by transport, so local teardown can no longer ACK a drop.
        self._closing = True
        reason = "remote context hard-orphan TTL expired"
        try:
            active_nodes = self._active_runtime_nodes()
            self._started_coordinators.update(active_nodes)
            await asyncio.gather(*(
                self.coordinators[node].fence(
                    ActivationOutcome.CANCELLED, reason
                )
                for node in active_nodes
            ))
        except BaseException:
            logger.exception("remote hard-orphan fence failed for %r", self.request)
        try:
            await self._drain_heavy_state(flush_transport=False)
        except BaseException:
            logger.exception("remote hard-orphan drain failed for %r", self.request)
        self._idle_release_pending = True
        await self._maybe_release_idle_resources()
        try:
            await self.run_pre_finish_finalizers()
        except BaseException:
            logger.exception("remote hard-orphan finalizer failed for %r", self.request)
        await self.engine._retire(self)

    async def _retire_remote_idle(self) -> None:
        if not self._locally_quiescent():
            return
        try:
            if not self._begin_remote_retirement():
                return
            await self._drain_remote_ingress()
        except BaseException:
            logger.exception("remote idle ingress fence failed for %r", self.request)
            self._abort_remote_retirement()
            return
        # A delivery reserved just before begin_closing was allowed to finish.
        # If it retained data, retirement is no longer valid; reopen admission.
        if not self._locally_quiescent():
            self._abort_remote_retirement()
            return
        self._closing = True
        try:
            await self._drain_heavy_state(flush_transport=False)
            await self.run_pre_finish_finalizers()
        except BaseException:
            # Baseline worker TTL cleanup is resource hygiene and does not
            # retroactively change the result already published by the owner.
            logger.exception("remote idle finalizer failed for %r", self.request)
        await self.engine._retire(self)

    def schedule(
        self,
        action: ActivationRequest,
        coordinator: NodeExecutionCoordinator,
    ) -> asyncio.Task | None:
        if self._fenced:
            return None
        self._acquire_activity("activation")
        task = asyncio.create_task(
            self._execute(action, coordinator),
            name=f"token-path-activation:{action.node_key}:{action.activation_id}",
        )
        parent = _ACTIVATION_TASK.get()
        if parent not in self._tasks or parent.done():
            parent = None
        self._task_parents[task] = parent
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        self._task_parents.pop(task, None)
        self._maybe_schedule_remote_idle()
        self._maybe_schedule_remote_hard_orphan()
        # Request semantics are fixed inside the runner.  Retrieve any
        # secondary cleanup exception so it cannot escape as an unobserved
        # asyncio task failure after SYSTEM_FINISH.
        if task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError:
            pass

    async def _execute(
        self,
        action: ActivationRequest,
        coordinator: NodeExecutionCoordinator,
    ) -> None:
        activation_task = asyncio.current_task()
        activation_task_token = _ACTIVATION_TASK.set(activation_task)
        outcome = ActivationOutcome.DONE
        reason: str | None = None
        timeline_recorder = None
        timeline_key = None
        timeline_token = None
        if _timeline.timeline_enabled():
            timeline_recorder = _timeline.get_recorder()
            if timeline_recorder is not None:
                timeline_key = _timeline.SpanKey.for_request(
                    action.request,
                    action.node_key.split(".", 1)[0],
                    action.node_key,
                    action.activation_id,
                    action.group_id,
                )
                try:
                    inbound = max(
                        (
                            (event, self._timeline_arrivals.get(event.delivery_id))
                            for event in action.contributing_events
                            if isinstance(event, DataEvent)
                            and event.delivery_id in self._timeline_arrivals
                        ),
                        key=lambda item: item[1][0],
                        default=None,
                    )
                    if inbound is not None:
                        _event, (arrive_mono, arrive_wall, send_wall) = inbound
                        timeline_recorder.open_span(
                            timeline_key,
                            remote_send_wall=send_wall,
                            arrive_wall=arrive_wall,
                        )
                        timeline_recorder.record(
                            timeline_key,
                            "_start",
                            ts=arrive_mono,
                        )
                    timeline_recorder.record(timeline_key, "_dep_ready")
                    timeline_recorder.record_activate(timeline_key)
                    timeline_token = _timeline.set_current_span(timeline_key)
                except Exception:
                    # Observability must never change scheduling or business
                    # outcomes.  A partially opened span is closed below.
                    timeline_token = None
        try:
            if not self.allows_business:
                outcome, reason = self._fenced_activation_outcome()
                return
            sink_kind = self.plan.gc_sink_kind(action.node_key, action.group_id)
            if sink_kind is not None:
                node = self.plan.graph_call_nodes[action.node_key]
                mapping = (
                    getattr(node, "wait_output_name_map", {})
                    if sink_kind == "wait"
                    else getattr(node, "finish_flag_name_map", {})
                ) or {}
                payload = self._rename(action.payload, mapping)
                kind = ResultKind.WAIT if sink_kind == "wait" else ResultKind.BUSINESS_FINISH
                await self._publish_result(
                    kind,
                    payload,
                    identity=(
                        "sink",
                        action.activation_id,
                        action.node_key,
                        action.group_id,
                    ),
                )
                return

            forward = self.engine.forwards.forward(action.node_key)
            (
                call_payload,
                triggered_output_renames,
                passthrough_inputs,
            ) = self._prepare_forward_input(action.node_key, action.payload)
            token = _CURRENT.set(ForwardInvocation(
                request=self.request,
                node_key=action.node_key,
                activation_id=action.activation_id,
                group_id=action.group_id,
                user_meta=self.user_meta,
                config=self.plan.config_for(action.node_key),
                base_path=action.base_path,
            ))
            try:
                self._timeline_record("_iface_begin")
                try:
                    forward_result = forward(call_payload)
                    await self._run_forward(
                        activation_id=action.activation_id,
                        node_key=action.node_key,
                        base_path=action.base_path,
                        forward_result=forward_result,
                        incoming=self._memberships_for_action(action),
                        order_incoming=self._order_memberships_for_action(action),
                        triggered_output_renames=triggered_output_renames,
                        passthrough_inputs=passthrough_inputs,
                    )
                finally:
                    self._timeline_record("_iface_end")
            finally:
                _CURRENT.reset(token)
        except asyncio.CancelledError:
            if not self._fenced:
                # Only a control-flow fence turns task cancellation into the
                # baseline GC-cancel outcome.  An unrelated caller/runtime
                # cancellation must retain normal asyncio propagation.
                raise
            # A task cancelled by a hard-failure fence is not a user-cancelled
            # activation.  Every sibling must publish the same FAILED outcome.
            outcome, reason = self._fenced_activation_outcome()
            # Cancellation is an in-graph terminal outcome, not a transport
            # handler failure.  This matches the baseline controller, which
            # cancels the blocked generator step, emits CANCEL propagation and
            # returns normally after unregistering the activity.  Re-raising
            # here leaks the internal task cancellation through ZMQ as
            # concurrent.futures.CancelledError even though cancel succeeded.
            return
        except BaseException as exc:
            outcome = ActivationOutcome.FAILED
            reason = str(exc) or type(exc).__name__
            # Remote failures must stop independent sibling branches before
            # their handler can ACK.  Awaiting ancestors are deliberately not
            # cancellation targets: the exception unwinds those naturally.
            await self.fail(exc, cancel_tasks=self.remote)
            raise
        finally:
            try:
                await coordinator.complete(action.activation_id, outcome, reason)
            finally:
                try:
                    if timeline_recorder is not None and timeline_key is not None:
                        try:
                            timeline_recorder.record(timeline_key, "_end")
                            timeline_recorder.close_span(timeline_key)
                        except Exception:
                            pass
                finally:
                    if timeline_token is not None:
                        try:
                            _timeline.reset_current_span(timeline_token)
                        except Exception:
                            pass
                    try:
                        await self._release_activity("activation")
                    finally:
                        _ACTIVATION_TASK.reset(activation_task_token)

    async def admit_activation(self, action: ActivationRequest) -> bool:
        """Check the distributed cancel fence before scheduling business work."""

        del action  # The cancel state is scoped by RequestKey, not node name.
        if not self.allows_business:
            return False
        probe = self.engine.cancel_probe_fn
        if probe is None:
            return True
        try:
            result = probe(self.request)
            if inspect.isawaitable(result):
                result = await result
        except BaseException as exc:
            error = RuntimeError(
                f"cancel tombstone lookup failed for {self.request!r}: {exc}"
            )
            await self.fail(error, cancel_tasks=self.remote)
            return False
        if not result:
            return True
        reason = "cancelled before node activation"
        # A remote participant has no source-task ancestor and can cancel all
        # sibling work immediately.  At the origin, the source task is the
        # current caller; excluding it avoids an asyncio cancellation cycle.
        await self._install_fence(
            reason,
            exclude=asyncio.current_task(),
            cancel_tasks=self.remote,
        )
        return False

    def _memberships_for_action(
        self, action: ActivationRequest
    ) -> tuple[LeaseMembership, ...]:
        memberships: dict[str, LeaseMembership] = {}
        for event in action.contributing_events:
            for membership in _lease_memberships(event):
                if membership.sink_node != action.node_key:
                    memberships[membership.lease_id] = membership
        return tuple(memberships.values())

    def _order_memberships_for_action(
        self, action: ActivationRequest
    ) -> tuple[OrderMembership, ...]:
        memberships: dict[tuple[str, str], OrderMembership] = {}
        for event in action.contributing_events:
            for membership in _order_memberships(event):
                if membership.sink_node != action.node_key:
                    memberships[(membership.scope_id, membership.slot_id)] = membership
        return tuple(memberships.values())

    async def close_skipped(self, action: GroupSkipped) -> None:
        memberships: dict[str, LeaseMembership] = {}
        for event in action.source_events:
            for membership in _lease_memberships(event):
                memberships[membership.lease_id] = membership
        # Terminal settlements do not carry framework_meta, but their direct
        # lease_id still identifies a holder known to this coordinator.
        for lease_id in action.lease_ids:
            membership = self._open_leases.get(lease_id)
            if membership is not None:
                memberships[lease_id] = membership
        await self._seal_many(memberships.values(), LeaseOutcome.SKIPPED)

    async def _run_forward(
        self,
        *,
        activation_id: str,
        node_key: str,
        base_path: tuple,
        forward_result: Any,
        incoming: tuple[LeaseMembership, ...],
        order_incoming: tuple[OrderMembership, ...] = (),
        triggered_output_renames: Mapping[str, str] | None = None,
        passthrough_inputs: Mapping[str, Any] | None = None,
    ) -> None:
        routes = self.engine.routes_from(node_key)
        yielded = 0
        outcome = LeaseOutcome.SUCCESS
        error: BaseException | None = None
        iterator = self._iterate(forward_result).__aiter__()
        try:
            try:
                async for raw_payload in iterator:
                    if not self.allows_business:
                        raise asyncio.CancelledError()
                    if not isinstance(raw_payload, Mapping):
                        raise TypeError("forward yields must be mappings")
                    payload = self._inject_passthrough(
                        raw_payload,
                        passthrough_inputs or {},
                        self.plan.passthrough_keys(node_key),
                    )
                    payload = self._rename(payload, triggered_output_renames or {})
                    payload = self._rename(payload, self.plan.output_name_map(node_key))
                    event_id = make_event_id(activation_id, node_key, yielded)
                    token = PathToken(node_key, activation_id, yielded, event_id)
                    path = tuple(base_path) + (token,)
                    yielded += 1
                    self._timeline_record("_yield", {"yield_idx": yielded - 1})
                    await self._emit_yield(
                        activation_id,
                        node_key,
                        event_id,
                        path,
                        payload,
                        routes,
                        incoming,
                        order_incoming,
                    )
            finally:
                await close_async_iterator(iterator)
        except asyncio.CancelledError as exc:
            outcome = (
                LeaseOutcome.FAILED
                if self.lifecycle.activity.terminal is TerminalStatus.FAILED
                else LeaseOutcome.CANCELLED
            )
            error = exc
            if yielded == 0:
                await self._emit_terminal(
                    activation_id, node_key, base_path, routes,
                    (
                        TerminalOutcome.FAILED
                        if outcome is LeaseOutcome.FAILED
                        else TerminalOutcome.CANCELLED
                    ),
                    (
                        self._cancel_reason or "failed sibling cancelled"
                        if outcome is LeaseOutcome.FAILED
                        else self._cancel_reason or "cancelled"
                    ),
                    order_incoming=order_incoming,
                )
            raise
        except BaseException as exc:
            outcome = LeaseOutcome.FAILED
            error = exc
            if yielded == 0:
                await self._emit_terminal(
                    activation_id, node_key, base_path, routes, TerminalOutcome.FAILED,
                    str(exc) or type(exc).__name__,
                    order_incoming=order_incoming,
                )
            raise
        else:
            if yielded == 0:
                outcome = LeaseOutcome.EMPTY
                await self._emit_terminal(
                    activation_id, node_key, base_path, routes, TerminalOutcome.EMPTY,
                    order_incoming=order_incoming,
                )
        finally:
            seal_reason = None
            if error is not None and outcome is LeaseOutcome.FAILED:
                seal_reason = (
                    self._cancel_reason or "failed sibling cancelled"
                    if isinstance(error, asyncio.CancelledError)
                    and self.lifecycle.activity.terminal is TerminalStatus.FAILED
                    else str(error) or type(error).__name__
                )
            await self._seal_many(
                incoming,
                outcome,
                seal_reason or (
                    self._cancel_reason or "cancelled"
                    if outcome is LeaseOutcome.CANCELLED
                    else None
                ),
            )

    async def _emit_yield(
        self,
        activation_id: str,
        node_key: str,
        event_id: str,
        path: tuple,
        payload: Mapping[str, Any],
        routes: tuple[_Route, ...],
        incoming: tuple[LeaseMembership, ...],
        order_incoming: tuple[OrderMembership, ...],
    ) -> None:
        roots: dict[str, LeaseMembership] = {}
        order_roots: dict[tuple[str, str], OrderMembership] = {}
        anchored_order_groups = tuple(
            group
            for group in self.engine.prefix_groups
            if group.order_lane_id is not None
            and group.join_scope is not None
            and group.join_scope.anchor_port.node_key == node_key
        )
        if anchored_order_groups:
            async with self._lane_lock:
                predecessors = {
                    group.order_lane_id: self._logical_order_tails.get(group.order_lane_id)
                    for group in anchored_order_groups
                }
                for group in anchored_order_groups:
                    self._logical_order_tails[group.order_lane_id] = event_id
            for group in anchored_order_groups:
                assert group.join_scope is not None
                assert group.order_lane_id is not None
                for slot in group.slots:
                    order_roots[(group.port.key, slot.slot_id)] = OrderMembership(
                        scope_id=group.port.key,
                        slot_id=slot.slot_id,
                        sink_node=group.port.node_key,
                        target_slice=tuple(sorted(slot.target_slice)),
                        lane_id=group.order_lane_id,
                        order_event_id=event_id,
                        predecessor_order_event_id=predecessors[group.order_lane_id],
                        expected_groups=group.order_expected_groups,
                    )
        for group in self.engine.prefix_groups:
            assert group.join_scope is not None
            if group.join_scope.anchor_port.node_key != node_key:
                continue
            occurrence_key = make_occurrence_id(group.join_scope.sink_port.key, path)
            for slot in group.slots:
                lease_id = make_lease_id(
                    self.request,
                    group.join_scope.sink_port.key,
                    occurrence_key,
                    slot.slot_id,
                    "root",
                )
                membership = LeaseMembership(
                    group.join_scope.sink_port.key,
                    occurrence_key,
                    slot.slot_id,
                    lease_id,
                    group.port.node_key,
                    tuple(sorted(slot.target_slice)),
                )
                roots[lease_id] = membership
                self._open(membership)

        delivery_specs = []
        parallel_groups: dict[tuple[str, str], set[str]] = defaultdict(set)
        for route in routes:
            delivery_id = make_delivery_id(
                event_id, route.route_id, route.target_node,
                route.group_id, route.slot_id, route.broadcast_ordinal,
            )
            parallel_groups[(route.target_node, route.order_lane_id)].add(route.group_id)
            delivery_specs.append((route, delivery_id))

        async with self._lane_lock:
            prior = {
                route.order_lane_id: self._lane_tails.get(route.order_lane_id)
                for route, _ in delivery_specs
            }
            current: dict[str, list[str]] = defaultdict(list)
            for route, delivery_id in delivery_specs:
                current[route.order_lane_id].append(delivery_id)
            for lane, values in current.items():
                self._lane_tails[lane] = min(values)

        async def deliver(
            route: _Route,
            delivery_id: str,
        ) -> None:
            memberships = self._route_memberships(
                activation_id, event_id, route, roots.values(), incoming
            )
            for parent, child in memberships:
                await self._register_child(parent, child)
            child_memberships = tuple(child for _, child in memberships)
            route_order_memberships = tuple(
                membership
                for membership in (*order_roots.values(), *order_incoming)
                if self._continues_order(route, membership)
            )
            mapped = {
                target: payload[source]
                for source, target in route.field_mapping.items()
                if source in payload
            }
            common = dict(
                request=self.request,
                event_id=event_id,
                delivery_id=delivery_id,
                activation_id=activation_id,
                source_node=node_key,
                target_node=route.target_node,
                route_id=route.route_id,
                group_id=route.group_id,
                slot_id=route.slot_id,
                path=path,
                order_lane_id=route.order_lane_id,
                predecessor_delivery_id=prior[route.order_lane_id],
                order_event_id=event_id,
                broadcast_ordinal=route.broadcast_ordinal,
                lease_id=child_memberships[0].lease_id if child_memberships else None,
            )
            if mapped:
                framework_meta = {
                    "parallel_group_ids": tuple(sorted(
                        parallel_groups[(route.target_node, route.order_lane_id)]
                    )),
                    "lease_memberships": tuple(
                        membership.to_wire() for membership in child_memberships
                    ),
                    "order_memberships": tuple(
                        membership.to_wire() for membership in route_order_memberships
                    ),
                }
                if _timeline.timeline_enabled():
                    framework_meta["_tl_send_wall"] = _timeline.clock.wall_now()
                event = _make_derived_data_event(
                    **common,
                    payload=mapped,
                    user_meta=self.user_meta,
                    framework_meta=framework_meta,
                )
                await self.transport.send_data(
                    event, target_node=route.target_node
                )
            else:
                event = DeliverySettlement(
                    **common,
                    outcome=DeliveryOutcome.SKIPPED,
                    reason="yield did not contain fields visible to this route",
                    detail={
                        "order_memberships": tuple(
                            membership.to_wire() for membership in route_order_memberships
                        ),
                    },
                )
                await self.transport.send_settlement(
                    event, target_node=route.target_node
                )
            completed_children = tuple(
                child
                for child in child_memberships
                if not mapped or self._is_leaf(route, child)
            )
            await self._seal_many(
                completed_children,
                LeaseOutcome.SUCCESS if mapped else LeaseOutcome.SKIPPED,
            )

        deliveries = [
            asyncio.create_task(
                deliver(route, delivery_id),
                name=f"token-path-delivery:{delivery_id}",
            )
            for route, delivery_id in delivery_specs
        ]
        timeline_on = _timeline.timeline_enabled()
        send_attrs = {"yield_idx": path[-1].yield_ordinal}
        send_started = _timeline.clock.now() if timeline_on else 0.0
        if timeline_on:
            self._timeline_record("_send_begin", send_attrs)
        try:
            if deliveries:
                await asyncio.gather(*deliveries)
        except BaseException:
            for task in deliveries:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*deliveries, return_exceptions=True)
            raise
        finally:
            if timeline_on:
                self._timeline_record("_send_done", send_attrs)
            if timeline_on and path[-1].yield_ordinal == 0:
                self._timeline_value(
                    "first_frame_transport_round_trip_ms",
                    (_timeline.clock.now() - send_started) * 1000.0,
                )

        await self._seal_many(roots.values(), LeaseOutcome.SUCCESS)

    def _route_memberships(
        self,
        activation_id: str,
        event_id: str,
        route: _Route,
        roots: Iterable[LeaseMembership],
        incoming: Iterable[LeaseMembership],
    ) -> tuple[tuple[LeaseMembership, LeaseMembership], ...]:
        values = []
        for parent in (*tuple(roots), *tuple(incoming)):
            if not self._continues(route, parent):
                continue
            child_id = make_lease_id(
                self.request,
                parent.lease_id,
                activation_id,
                event_id,
                route.route_id,
                route.broadcast_ordinal,
            )
            child = LeaseMembership(
                parent.scope_id,
                parent.occurrence_key,
                parent.slot_id,
                child_id,
                parent.sink_node,
                parent.target_slice,
            )
            values.append((parent, child))
        return tuple(values)

    @staticmethod
    def _continues(route: _Route, membership: LeaseMembership) -> bool:
        # A target slice includes its sink/anchor node.  Once a route reaches
        # that sink, however, it may close only the exact slot represented by
        # the membership.  Treating ``sink_node in target_slice`` as enough
        # caused a producer visible to two graph-call sink groups to declare a
        # cross-group child lease which no matching route could ever seal.
        if route.target_node == membership.sink_node:
            return route.slot_id == membership.slot_id
        return route.target_node in membership.target_slice

    @staticmethod
    def _is_leaf(route: _Route, membership: LeaseMembership) -> bool:
        return (
            route.target_node == membership.sink_node
            and route.slot_id == membership.slot_id
        )

    @staticmethod
    def _continues_order(route: _Route, membership: OrderMembership) -> bool:
        if route.target_node == membership.sink_node:
            return route.slot_id == membership.slot_id
        return route.target_node in membership.target_slice

    def _open(self, membership: LeaseMembership) -> None:
        if membership.lease_id in self._open_leases or membership.lease_id in self._sealed_leases:
            return
        self._open_leases[membership.lease_id] = membership
        # Business prefix leases are reducer inputs, not GraphLifecycle
        # ownership.  Their only job is to prove contribution closure before
        # a prefix bucket can fire.

    async def _register_child(
        self,
        parent: LeaseMembership,
        child: LeaseMembership,
    ) -> None:
        """Record the unchanged lease tree without a DECLARE round trip.

        The parent's self-contained seal carries this canonical child set to
        the receiver.  Registration still happens before delivery, under the
        same lock and with the same late-child invariant as the old declare.
        """

        async with self._lease_commit_lock:
            if child.lease_id in self._children[parent.lease_id]:
                return
            if (
                parent.lease_id in self._sealed_leases
                or parent.lease_id in self._lease_sealing
            ):
                raise RuntimeInvariantError(
                    f"cannot register child {child.lease_id!r} after business "
                    f"lease {parent.lease_id!r} started sealing"
                )
            self._children[parent.lease_id].add(child.lease_id)
            self._open(child)

    async def _seal_many(
        self,
        memberships: Iterable[LeaseMembership],
        outcome: LeaseOutcome,
        reason: str | None = None,
    ) -> None:
        unique = {membership.lease_id: membership for membership in memberships}
        if not unique:
            return
        pending: dict[str, list[tuple[LeaseMembership, LeaseSeal]]] = defaultdict(list)
        async with self._lease_commit_lock:
            for membership in unique.values():
                if membership.lease_id in self._sealed_leases:
                    continue
                event = self._lease_sealing.get(membership.lease_id)
                if event is None:
                    # The factory owns canonical sorting/duplicate validation;
                    # avoid sorting the same child set once here and again in
                    # ``make_lease_seal``.
                    children = tuple(self._children[membership.lease_id])
                    event = make_lease_seal(
                        request=self.request,
                        scope_id=membership.scope_id,
                        occurrence_key=membership.occurrence_key,
                        slot_id=membership.slot_id,
                        lease_id=membership.lease_id,
                        child_ids=children,
                        outcome=outcome,
                        reason=reason,
                    )
                    self._lease_sealing[membership.lease_id] = event
                pending[membership.sink_node].append((membership, event))

        for target_node, values in pending.items():
            seals = tuple(event for _, event in values)
            message: LeaseSeal | LeaseSealBatch = (
                seals[0]
                if len(seals) == 1
                else make_lease_seal_batch(request=self.request, seals=seals)
            )
            await self.transport.send_lease(message, target_node=target_node)
            async with self._lease_commit_lock:
                for membership, _ in values:
                    self._sealed_leases.add(membership.lease_id)
                    self._children.pop(membership.lease_id, None)
                    self._lease_sealing.pop(membership.lease_id, None)
                    self._open_leases.pop(membership.lease_id, None)

    async def _emit_terminal(
        self,
        activation_id: str,
        node_key: str,
        base_path: tuple,
        routes: tuple[_Route, ...],
        outcome: TerminalOutcome,
        reason: str | None = None,
        order_incoming: tuple[OrderMembership, ...] = (),
    ) -> None:
        async def deliver(route: _Route) -> None:
            if self._fenced and outcome is not TerminalOutcome.CANCELLED:
                return
            event = make_activation_terminal_settlement(
                request=self.request,
                activation_id=activation_id,
                source_node=node_key,
                target_node=route.target_node,
                route_id=route.route_id,
                group_id=route.group_id,
                slot_id=route.slot_id,
                path=base_path,
                outcome=outcome,
                order_lane_id=route.order_lane_id,
                predecessor_delivery_id=self._lane_tails.get(route.order_lane_id),
                order_event_id=None,
                broadcast_ordinal=route.broadcast_ordinal,
                reason=reason,
                detail={
                    "order_memberships": tuple(
                        membership.to_wire()
                        for membership in order_incoming
                        if self._continues_order(route, membership)
                    ),
                },
            )
            await self.transport.send_settlement(
                event, target_node=route.target_node
            )

        deliveries = [
            asyncio.create_task(
                deliver(route),
                name=f"token-path-terminal:{activation_id}:{route.route_id}",
            )
            for route in routes
        ]
        try:
            if deliveries:
                await asyncio.gather(*deliveries)
        except BaseException:
            for task in deliveries:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*deliveries, return_exceptions=True)
            raise

    async def fail(
        self, error: BaseException, *, cancel_tasks: bool = True
    ) -> None:
        if self._fenced:
            return
        payload = self._error_payload(error)
        text = str(payload["error_msg"])
        logger.error(
            "control-flow request failed request=%r graph_id=%s remote=%s: %s",
            self.request,
            self.engine.graph_id,
            self.remote,
            text,
            exc_info=(type(error), error, error.__traceback__),
        )
        won = self.lifecycle.fail(text, payload=payload)
        if won and self.remote:
            await self._publish_error_candidate(
                text,
                payload=payload,
                identity=("failure-candidate", text, payload["traceback"]),
            )
        if self.lifecycle.activity.terminal is TerminalStatus.CANCELLED:
            await self._install_fence(
                self._cancel_reason or "cancelled",
                exclude=asyncio.current_task(),
                cancel_tasks=cancel_tasks,
            )
            return
        await self._install_fence(
            text,
            failed=True,
            exclude=asyncio.current_task(),
            cancel_tasks=cancel_tasks,
        )

    async def cancel(self, reason: str = "user_cancel") -> None:
        if self._finished.is_set():
            return
        reason = str(reason or "cancelled")
        async with self._terminal_lock:
            self._cancel_reason = reason
            self.lifecycle.cancel(reason)
            if self._closing:
                # The critical finalizer is never interrupted.  Its terminal
                # freeze shares this lock, so cancel wins until that freeze.
                return
        if self._closing:
            return
        await self._install_fence(reason)

    async def _install_fence(
        self,
        reason: str,
        *,
        failed: bool = False,
        exclude: asyncio.Task | None = None,
        cancel_tasks: bool = True,
    ) -> None:
        # Fencing is itself live graph work so business-prefix SEALs are sent
        # before the owner is allowed to enter CLOSING.
        self._acquire_activity("fence")
        try:
            async with self._terminal_lock:
                await self._install_fence_locked(
                    reason,
                    failed=failed,
                    exclude=exclude,
                    cancel_tasks=cancel_tasks,
                )
        finally:
            await self._release_activity("fence")
            self._maybe_schedule_remote_idle()
            self._maybe_schedule_remote_hard_orphan()

    async def _install_fence_locked(
        self,
        reason: str,
        *,
        failed: bool = False,
        exclude: asyncio.Task | None = None,
        cancel_tasks: bool = True,
    ) -> None:
        if self._fenced:
            if not failed:
                # A user cancellation outranks an already-installed failure
                # fence until the final result has been frozen.
                self._cancel_reason = reason or "cancelled"
                self.lifecycle.cancel(self._cancel_reason)
                terminal_status = self.lifecycle.activity.terminal
                if terminal_status is None:
                    raise RuntimeInvariantError(
                        "request fence has no terminal outcome"
                    )
                # Keep the transport hint in the same precedence state as the
                # lifecycle when FAILED is promoted to CANCELLED.
                self._publish_local_terminal_status(terminal_status)
            return
        self._fenced = True
        if failed:
            self.lifecycle.fail(reason)
            if self.lifecycle.activity.terminal is TerminalStatus.CANCELLED:
                activation_outcome = ActivationOutcome.CANCELLED
                lease_outcome = LeaseOutcome.CANCELLED
                reason = self._cancel_reason or "cancelled"
            else:
                self._cancel_reason = reason
                activation_outcome = ActivationOutcome.FAILED
                lease_outcome = LeaseOutcome.FAILED
        else:
            self._cancel_reason = reason or "cancelled"
            reason = self._cancel_reason
            self.lifecycle.cancel(reason)
            activation_outcome = ActivationOutcome.CANCELLED
            lease_outcome = LeaseOutcome.CANCELLED
        terminal_status = self.lifecycle.activity.terminal
        if terminal_status is None:
            raise RuntimeInvariantError("request fence has no terminal outcome")
        self._publish_local_terminal_status(terminal_status)
        active_nodes = self._active_runtime_nodes()
        self._started_coordinators.update(active_nodes)
        await asyncio.gather(*(
            self.coordinators[node].fence(activation_outcome, reason)
            for node in active_nodes
        ))
        current = exclude or asyncio.current_task()
        if not cancel_tasks:
            victims: list[asyncio.Task] = []
        else:
            victims = self._cancellation_roots(current)
        for task in victims:
            task.cancel()
        if victims:
            await asyncio.gather(*victims, return_exceptions=True)
        await self._seal_many(
            tuple(self._open_leases.values()),
            lease_outcome,
            reason if failed else None,
        )
        if self._source_task is None or self._source_task.done():
            self.lifecycle.close_source()

    def _cancellation_roots(
        self, current: asyncio.Task | None
    ) -> list[asyncio.Task]:
        """Return independent task roots without cancelling current ancestors.

        Activations form a synchronous delivery tree: an upstream activation
        awaits its delivery task, which in turn awaits a downstream
        activation.  A downstream failure must not cancel that awaiting
        ancestor from inside itself.  Doing so makes ``Task.cancel`` walk back
        to the current task; once the failure task awaits the victim gather,
        asyncio has a cancellation cycle and recursively calls ``cancel``
        until ``RecursionError``.

        Ancestors unwind naturally when the current exception is re-raised.
        Independent sibling roots are cancelled once, and asyncio propagates
        that cancellation through each root's descendants.
        """

        active = {
            task for task in self._tasks
            if task is not current and not task.done()
        }
        ancestors: set[asyncio.Task] = set()
        cursor = current
        while cursor is not None:
            parent = self._task_parents.get(cursor)
            if parent is None or parent in ancestors:
                break
            ancestors.add(parent)
            cursor = parent
        candidates = active - ancestors
        return [
            task for task in candidates
            if self._task_parents.get(task) not in candidates
        ]

    async def _finish_when_idle(self) -> None:
        try:
            await self._finish_when_idle_body()
        finally:
            await self._release_scheduler_admission()
            self._finished.set()

    async def _release_scheduler_admission(self) -> None:
        """Release the session FIFO exactly once.

        Baseline graph_call releases its scheduler slot after publishing the
        terminal result, before Role/global-parameter resource cleanup.  Keep
        the same boundary here so cleanup from one completed chunk cannot
        delay admission of the next chunk in the same session.
        """

        if not self._scheduler_admitted:
            return
        self._scheduler_admitted = False
        await self.engine.gc_scheduler.on_gc_finished(
            self.request.session_id, self.request.gc_id
        )

    async def _finish_when_idle_body(self) -> None:
        await self.lifecycle.wait_ready()
        self._closing = True
        self.lifecycle.results.begin_closing()

        # Only the transport delivery barrier belongs before the public
        # terminal.  Reducer teardown, handler/route eviction and resource
        # finalizers are request-tail hygiene.  Putting that heavy teardown
        # here made every small streaming GC wait for cleanup before receiving
        # SYSTEM_FINISH (unlike the baseline lifecycle).
        try:
            await self.transport.flush(self.request)
        except BaseException as exc:
            diagnostic = (
                "pre-finish transport flush failed: "
                f"{str(exc) or type(exc).__name__}"
            )
            payload = self._error_payload(exc)
            payload["error_msg"] = diagnostic
            self.lifecycle.fail(
                diagnostic,
                payload=payload,
            )

        # Keep inbound settlement handlers open throughout remote drain.  A
        # cancelled activation must be allowed to return its FAILED/CANCELLED
        # terminal settlement before the owner installs the transport
        # tombstone.  The result stream is already CLOSING, so no new public
        # business result can be accepted in this interval.
        begin_closing = getattr(self.transport, "begin_closing", None)
        if begin_closing is not None:
            begin_closing(self.request)

        async with self._terminal_lock:
            self.lifecycle.fix_terminal()
            # Final sequence and terminal status are frozen only after every
            # pre-finish operation and its diagnostic result has completed.
            settled = await self.lifecycle.freeze_settled()
        terminal = settled.terminal_result
        # Close the final-delivery ACK window before starting the send.  This is
        # status-only: SYSTEM_FINISH still owns terminal message identity and
        # remains the sole operation which commits the transport tombstone.
        # FAILED/CANCELLED settle with an ERROR envelope, whose protocol shape
        # intentionally carries no terminal_status.  The authoritative outcome
        # is GraphSettled.terminal_status; reading it from the envelope would
        # silently publish None on every non-success path.
        self._publish_local_terminal_status(settled.terminal_status)
        if terminal.kind is ResultKind.ERROR:
            existing = self._internal_results.setdefault(
                terminal.result_id, terminal
            )
            if existing != terminal:
                raise RuntimeInvariantError("terminal ERROR reservation conflicts")
        await self._send_result_exact(terminal, critical=True)
        mark_terminal = getattr(self.transport, "mark_terminal", None)
        if mark_terminal is not None:
            # Preserve the historical optional-hook contract. Built-in
            # transports already received the authoritative status through
            # mark_terminal_status() above and fold that hint into the final
            # tombstone; legacy custom transports may only accept request.
            mark_terminal(self.request)

        # Match the baseline boundary: terminal publication completes the GC
        # for session scheduling.  Role/MM/global-parameter cleanup is tail
        # work and must not serialize the next chunk in this session.
        await self._release_scheduler_admission()

        try:
            await self._drain_heavy_state(
                flush_transport=False,
                cancellation_resilient=False,
            )
        except asyncio.CancelledError:
            raise
        except BaseException:
            logger.exception(
                "post-terminal execution-state cleanup failed for %r", self.request
            )
        try:
            await self.run_pre_finish_finalizers()
        except asyncio.CancelledError:
            raise
        except BaseException:
            # The public terminal result is already committed, exactly as in
            # the baseline.  Tail-cleanup failures are observable but cannot
            # retroactively turn a successful graph call into ERROR.
            logger.exception(
                "post-terminal resource finalizer failed for %r", self.request
            )
        async with self._terminal_lock:
            await self.engine._retire(self)

    async def run_pre_finish_finalizers(self) -> None:
        """Run registered finalizers in stable order, exactly once."""

        if self._pre_finish_task is None:
            self._pre_finish_task = asyncio.create_task(
                self._run_pre_finish_finalizers_body(),
                name=f"token-path-pre-finish:{self.request.gc_id}",
            )
        _result, cancellation = await _drain_critical_task(self._pre_finish_task)
        if cancellation is not None:
            raise cancellation

    async def _run_pre_finish_finalizers_body(self) -> None:
        errors: list[BaseException] = []
        try:
            await self._wait_for_idle_release()
        except BaseException as exc:
            errors.append(exc)
        for finalizer in tuple(self._pre_finish_finalizers):
            try:
                value = finalizer()
                if inspect.isawaitable(value):
                    await value
            except BaseException as exc:
                errors.append(exc)
        self._pre_finish_finalizers.clear()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise RuntimeError("; ".join(
                str(item) or type(item).__name__ for item in errors
            ))

    async def _drain_heavy_state(
        self,
        *,
        flush_transport: bool = True,
        cancellation_resilient: bool = True,
    ) -> None:
        """Release request-heavy execution state.

        Pre-terminal callers must finish the teardown transaction despite
        parent cancellation.  Post-terminal cleanup is best effort and must
        remain cancellable so an application can close its event loop as soon
        as it consumes the terminal result.
        """

        if self._heavy_state_drained:
            return
        if self._heavy_drain_task is None:
            self._heavy_drain_task = asyncio.create_task(
                self._drain_heavy_state_body(flush_transport=flush_transport),
                name=f"token-path-heavy-drain:{self.request.gc_id}",
            )
        if not cancellation_resilient:
            await self._heavy_drain_task
            return
        _result, cancellation = await _drain_critical_task(self._heavy_drain_task)
        if cancellation is not None:
            raise cancellation

    async def _drain_heavy_state_body(
        self, *, flush_transport: bool
    ) -> None:
        errors: list[BaseException] = []
        if flush_transport:
            try:
                await self.transport.flush(self.request)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                errors.append(exc)
        current = asyncio.current_task()
        tasks = tuple(
            task for task in self._tasks
            if task is not current and task is not self._source_task
        )
        if tasks:
            task_results = await asyncio.gather(*tasks, return_exceptions=True)
            errors.extend(
                item for item in task_results if isinstance(item, BaseException)
            )
        # Seal ingress before touching a shared reducer.  Request handlers are
        # still installed so already-admitted settlement tails can drain, but
        # no new business can recreate state after discard.
        if self.remote:
            if not self._remote_retiring:
                self._begin_remote_retirement()
        else:
            begin_closing = getattr(self.transport, "begin_closing", None)
            if begin_closing is not None:
                begin_closing(self.request)
        active_nodes = tuple(sorted(self._started_coordinators))
        for node in active_nodes:
            coordinator = self.coordinators[node]
            try:
                await coordinator.runtime.discard_request(self.request)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                errors.append(exc)
                # Shared runtimes cannot be destroyed to recover from a bad
                # request.  Fence and drain only that request, leaving peers
                # intact, while preserving the original diagnostic.
                try:
                    outcome, reason = self._fenced_activation_outcome()
                    await coordinator.runtime.fence_request(
                        self.request, outcome, reason
                    )
                    await coordinator.runtime.discard_request(self.request)
                except asyncio.CancelledError:
                    raise
                except BaseException as cleanup_exc:
                    errors.append(cleanup_exc)
        self._started_coordinators.clear()
        self._open_leases.clear()
        self._sealed_leases.clear()
        self._children.clear()
        self._lease_sealing.clear()
        self._timeline_arrivals.clear()

        unregister = getattr(self.transport, "unregister_handlers", None)
        registry = getattr(self.transport, "handlers", None)
        # Once request handlers start disappearing, a remote cancellation may
        # still race us with its final settlement.  Publish the closing fence
        # before the first unregister so transport can idempotently ACK that
        # teardown tail instead of trying to bootstrap this origin request as
        # a new remote context.
        for node in sorted(self._registered_handler_nodes):
            if node == "__result_owner__":
                continue
            try:
                if unregister is not None:
                    unregister(self.request, node)
                elif registry is not None:
                    registry.unregister(self.request, node)
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._registered_handler_nodes.discard(node)

        # The transport fence and handler removal now own late-message
        # rejection, so request tombstones need not accumulate forever inside
        # the process-lifetime shared reducer.
        for node in active_nodes:
            coordinator = self.coordinators[node]
            try:
                await coordinator.runtime.release_request_tombstone(self.request)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                errors.append(exc)

        # The business route cache is request-heavy state.  It must be
        # drained before the terminal envelope is frozen, so a failed cleanup
        # contributes an ERROR and turns the final status into FAILED.  Keep
        # the result-owner transport route alive separately until final ACK.
        route_cache = self.engine.route_cache
        if route_cache is not None:
            self._route_cache_cleanup_attempted = True
            try:
                cleanup = route_cache.cleanup_request(self.request)
                if inspect.isawaitable(cleanup):
                    await cleanup
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                errors.append(exc)

        try:
            await self._release_shared_runtimes()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            errors.append(exc)

        self._heavy_state_drained = True
        if errors:
            raise RuntimeError("; ".join(
                str(item) or type(item).__name__ for item in errors
            ))

    async def _release_shared_runtimes(self) -> None:
        if self._shared_runtimes_released or not self.coordinators:
            return
        owner_loop = self._runtime_owner_loop
        if owner_loop is None:
            raise RuntimeInvariantError("runtime bindings have no owner loop")
        self.engine.release_node_runtimes(
            {
                node: coordinator.runtime
                for node, coordinator in self.coordinators.items()
            },
            owner_loop=owner_loop,
        )
        self._shared_runtimes_released = True

    async def wait(self) -> None:
        await self._finished.wait()

    async def close(self) -> None:
        """Tear down the request once; concurrent retirees share the flight."""

        owner_loop = self._runtime_owner_loop
        current_loop = asyncio.get_running_loop()
        if (
            owner_loop is not None
            and owner_loop is not current_loop
            and owner_loop.is_running()
            and not owner_loop.is_closed()
        ):
            future = asyncio.run_coroutine_threadsafe(
                self._close_on_owner_loop(), owner_loop
            )
            await asyncio.shield(asyncio.wrap_future(future))
            return
        if owner_loop is not None and owner_loop is not current_loop:
            if any(
                coordinator.runtime.owner_loop is owner_loop
                for coordinator in self.coordinators.values()
            ):
                raise RuntimeError(
                    "graph-call owner event loop stopped before context cleanup"
                )
        await self._close_on_owner_loop()

    async def _close_on_owner_loop(self) -> None:
        """Run every request-local teardown primitive on its owner loop."""

        with self._close_lock:
            flight = self._close_future
            if flight is None:
                flight = concurrent.futures.Future()
                self._close_future = flight
                owner = True
            else:
                owner = False
        if not owner:
            await asyncio.shield(asyncio.wrap_future(flight))
            return
        try:
            await self._close_body()
        except BaseException as exc:
            if not flight.done():
                flight.set_exception(exc)
            raise
        else:
            if not flight.done():
                flight.set_result(None)

    async def _close_body(self) -> None:
        idle_handle = self._remote_idle_cleanup_handle
        if idle_handle is not None:
            idle_handle.cancel()
            self._remote_idle_cleanup_handle = None
        hard_orphan_handle = self._remote_hard_orphan_handle
        if hard_orphan_handle is not None:
            hard_orphan_handle.cancel()
            self._remote_hard_orphan_handle = None
        current = asyncio.current_task()
        for task in tuple(self._tasks):
            if task is current:
                continue
            if not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in self._tasks if task is not current),
            return_exceptions=True,
        )
        try:
            await self._wait_for_idle_release()
        except asyncio.CancelledError:
            raise
        except BaseException:
            # _wait_for_idle_release already records ordinary release errors;
            # close remains best-effort resource teardown.
            pass
        if (
            self._finish_task is not None
            and self._finish_task is not current
            and not self._finish_task.done()
        ):
            self._finish_task.cancel()
            await asyncio.gather(self._finish_task, return_exceptions=True)
        if not self._heavy_state_drained:
            try:
                await self._drain_heavy_state()
            except BaseException:
                pass
        await self._release_shared_runtimes()
        self._started_coordinators.clear()
        # These dictionaries are only sender-side business-prefix bookkeeping.
        self._open_leases.clear()
        self._sealed_leases.clear()
        self._children.clear()
        self._lease_sealing.clear()
        try:
            self._unregister_request_handlers()
        except Exception:
            pass
        if not self.remote:
            try:
                await self.transport.cleanup_request(self.request)
            except Exception:
                pass
        else:
            # A creation failure with no accepted packet can be rolled back
            # generation-safely and must remain retryable.  Once replay was
            # accepted rollback deliberately fails; only a process-isolated
            # transport may then install its local tombstone and drop maps.
            rolled_back = self.rollback_registration()
            if not rolled_back:
                lease = self._remote_retirement_lease
                if lease is not None:
                    try:
                        await self.transport.cleanup_remote_request(
                            self.request, lease
                        )
                    except Exception:
                        pass
            self._remote_retirement_lease = None
        self._finished.set()

    def rollback_registration(self) -> bool:
        generation = self._registration_generation
        lease = self._remote_retirement_lease
        if generation is not None and lease is not None:
            return bool(self.transport.rollback_request_registration(
                self.request,
                self.engine.graph_id,
                generation,
                lease,
            ))
        return False

    def _unregister_request_handlers(self) -> None:
        unregister = getattr(self.transport, "unregister_handlers", None)
        registry = getattr(self.transport, "handlers", None)
        for node in tuple(self._registered_handler_nodes):
            if unregister is not None:
                unregister(self.request, node)
            elif registry is not None:
                registry.unregister(self.request, node)
        self._registered_handler_nodes.clear()

    def _prepare_forward_input(
        self,
        node_key: str,
        payload: Mapping[str, Any] | GroupedInputs,
    ) -> tuple[Mapping[str, Any] | GroupedInputs, dict[str, str], dict[str, Any]]:
        """Apply legacy-compatible input mappings and capture output policy.

        Pair rules are selected against the original input and run before the
        unconditional input map.  Passthrough captures that final business
        namespace before graph config is injected into the forward call.
        """

        pair_input: dict[str, str] = {}
        pair_output: dict[str, str] = {}
        for raw_rule in self.plan.name_map_pairs(node_key):
            parsed = self._parse_name_map_pair(raw_rule)
            if parsed is None:
                continue
            input_source, input_target, output_mapping = parsed
            if input_source in payload:
                pair_input[input_source] = input_target
                pair_output.update(output_mapping)
        value = self._rename(payload, pair_input)
        value = self._rename(value, self.plan.input_name_map(node_key))
        passthrough_inputs = dict(value)
        config = self.plan.config_for(node_key)
        if isinstance(value, GroupedInputs):
            value = value.with_extras(config)
        else:
            for key, item in config.items():
                value.setdefault(key, item)
        return value, pair_output, passthrough_inputs

    @staticmethod
    def _parse_name_map_pair(
        raw_rule: str,
    ) -> tuple[str, str, dict[str, str]] | None:
        if not isinstance(raw_rule, str):
            return None
        input_rule, separator, output_rule = raw_rule.partition(":")
        input_source, arrow, input_target = input_rule.partition("->")
        if arrow != "->" or not input_source or not input_target:
            return None
        output_mapping: dict[str, str] = {}
        if separator:
            output_source, output_arrow, output_target = output_rule.partition("->")
            if output_arrow != "->" or not output_source or not output_target:
                return None
            output_mapping[output_source] = output_target
        return input_source, input_target, output_mapping

    @staticmethod
    def _inject_passthrough(
        output: Mapping[str, Any],
        input_payload: Mapping[str, Any],
        specification: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        result = dict(output)
        for key, raw_attributes in specification.items():
            attributes = raw_attributes or {}
            if key not in input_payload and not attributes.get(
                "return_none_if_missing", False
            ):
                continue
            if key in result:
                raise ValueError(
                    f"passthrough key {key!r} conflict with forward output"
                )
            result[key] = input_payload.get(key)
        return result

    @staticmethod
    def _timeline_record(tag: str, attrs: Mapping[str, Any] | None = None) -> None:
        if not _timeline.timeline_enabled():
            return
        recorder = _timeline.get_recorder()
        key = _timeline.get_current_span()
        if recorder is None or key is None:
            return
        try:
            recorder.record(key, tag, attrs=dict(attrs or {}))
        except Exception:
            pass

    @staticmethod
    def _timeline_value(name: str, value: float) -> None:
        if not _timeline.timeline_enabled():
            return
        recorder = _timeline.get_recorder()
        key = _timeline.get_current_span()
        if recorder is None or key is None:
            return
        try:
            recorder.record_value(key, name, value)
        except Exception:
            pass

    @staticmethod
    def _rename(
        payload: Mapping[str, Any] | GroupedInputs, mapping: Mapping[str, str]
    ) -> dict[str, Any] | GroupedInputs:
        if isinstance(payload, GroupedInputs):
            groups = (
                {mapping.get(key, key): value for key, value in group.items()}
                for group in payload
            )
            extras = {
                mapping.get(key, key): value
                for key, value in payload._extras.items()
            }
            return GroupedInputs(groups, extras=extras)
        return {mapping.get(key, key): value for key, value in payload.items()}

    async def _iterate(self, value: Any):
        if inspect.isawaitable(value):
            value = await value
        if value is None:
            return
        if isinstance(value, Mapping):
            yield value
            return
        if hasattr(value, "__aiter__"):
            iterator = value.__aiter__()
            try:
                if _timeline.timeline_enabled():
                    created_at = _timeline.clock.now()

                    async def first_step():
                        self._timeline_value(
                            "first_generator_ready_queue_wait_ms",
                            (_timeline.clock.now() - created_at) * 1000.0,
                        )
                        return await iterator.__anext__()

                    try:
                        first = await asyncio.create_task(first_step())
                    except StopAsyncIteration:
                        return
                    yield first
                async for item in iterator:
                    yield item
            finally:
                await close_async_iterator(iterator)
            return
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
            for item in value:
                yield item
            return
        raise TypeError("forward result must be mapping, iterable, async iterable, awaitable, or None")


class ControlFlowEngine:
    """Execute a :class:`CompiledGraph` through the token-path protocol."""

    def __init__(
        self,
        plan: CompiledGraph,
        forwards: ForwardRegistry | Mapping[str, Any],
        *,
        transport: Transport | None = None,
        route_cache: CanonicalRouteCache | None = None,
        gc_scheduler: GCScheduler | None = None,
        graph_id: str = "default",
        local_role: str | None = None,
        transport_adapters: Iterable[Any] = (),
        cancel_prior_fn: Callable[[RequestKey], object] | None = None,
        cancel_probe_fn: Callable[[RequestKey], object] | None = None,
    ) -> None:
        self.plan = plan
        self.forwards = forwards if isinstance(forwards, ForwardRegistry) else ForwardRegistry(forwards)
        self.transport = transport or InMemoryTransport(adapters=transport_adapters)
        self.route_cache = route_cache
        self.gc_scheduler = gc_scheduler or GCScheduler()
        if not graph_id:
            raise ValueError("graph_id must not be empty")
        self.graph_id = graph_id
        self.local_role = local_role
        self.cancel_prior_fn = cancel_prior_fn
        self.cancel_probe_fn = cancel_probe_fn
        self._contexts: dict[RequestKey, GraphCallContext] = {}
        self._context_lock = threading.RLock()
        self._context_flights: dict[RequestKey, _ContextCreationFlight] = {}
        self.prefix_groups = tuple(
            group for group in plan.groups.values()
            if group.kind is GroupKind.PREFIX_JOIN
        )
        self._routes = self._compile_routes()
        self._runtime_pool_lock = threading.RLock()
        self._runtime_pool: dict[
            tuple[asyncio.AbstractEventLoop, str], _SharedNodeRuntime
        ] = {}
        self._accepting = True
        self._shutdown_in_progress = False
        self._shutdown = False

    def context_for_request(self, request: RequestKey) -> GraphCallContext | None:
        """Return the active request context used to execute reducer actions."""

        with self._context_lock:
            return self._contexts.get(request)

    def acquire_node_runtimes(
        self, nodes: Iterable[str]
    ) -> dict[str, NodeRuntime]:
        """Acquire lightweight bindings to per-loop, per-node reducers."""

        loop = asyncio.get_running_loop()
        acquired: dict[str, NodeRuntime] = {}
        with self._runtime_pool_lock:
            if not self._accepting:
                state = "shut down" if self._shutdown else "shutting down"
                raise RuntimeError(f"control-flow engine is {state}")
            for node in nodes:
                key = (loop, node)
                entry = self._runtime_pool.get(key)
                if entry is None:
                    entry = _SharedNodeRuntime(NodeRuntime(
                        self.plan,
                        node_key=node,
                        fingerprint=getattr(
                            self.transport, "semantic_fingerprint", None
                        ),
                    ))
                    self._runtime_pool[key] = entry
                entry.users += 1
                acquired[node] = entry.runtime
        return acquired

    def release_node_runtimes(
        self,
        runtimes: Mapping[str, NodeRuntime],
        *,
        owner_loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Release request bindings while keeping node executors warm."""

        with self._runtime_pool_lock:
            entries: list[tuple[str, _SharedNodeRuntime]] = []
            for node, runtime in runtimes.items():
                key = (owner_loop, node)
                entry = self._runtime_pool.get(key)
                if entry is None or entry.runtime is not runtime:
                    raise RuntimeInvariantError(
                        f"shared runtime binding mismatch for {node!r}"
                    )
                if entry.users <= 0:
                    raise RuntimeInvariantError(
                        f"shared runtime refcount underflow for {node!r}"
                    )
                entries.append((node, entry))
            # Validate the complete binding set before mutating any refcount,
            # so a partial mismatch cannot leave an unretryable half-release.
            for node, entry in entries:
                entry.users -= 1

    async def shutdown(self) -> None:
        """Stop process-lifetime node executors after requests have drained."""

        with self._context_lock:
            if self._contexts or self._context_flights:
                raise RuntimeError("cannot shut down engine with active graph calls")
        with self._runtime_pool_lock:
            if self._shutdown:
                return
            if self._shutdown_in_progress:
                raise RuntimeError("control-flow engine shutdown is already in progress")
            entries = tuple(self._runtime_pool.values())
            if any(entry.users for entry in entries):
                raise RuntimeError("cannot shut down engine with active runtime bindings")
            self._accepting = False
            self._shutdown_in_progress = True
        try:
            await asyncio.gather(*(
                entry.runtime.close_threadsafe() for entry in entries
            ))
        except BaseException:
            with self._runtime_pool_lock:
                self._shutdown_in_progress = False
            raise
        with self._runtime_pool_lock:
            self._runtime_pool.clear()
            self._shutdown_in_progress = False
            self._shutdown = True

    async def close(self) -> None:
        """Stop admission, cancel/drain graph calls, then stop shared reducers."""

        with self._runtime_pool_lock:
            if self._shutdown:
                return
            self._accepting = False
        with self._context_lock:
            requests = tuple(set(self._contexts) | set(self._context_flights))
        errors: list[BaseException] = []
        if requests:
            cancel_results = await asyncio.gather(*(
                self.cancel_gc(request, "control-flow engine shutdown")
                for request in requests
            ), return_exceptions=True)
            errors.extend(
                result for result in cancel_results
                if isinstance(result, BaseException)
            )
            close_results = await asyncio.gather(*(
                self.close_graph_call(request) for request in requests
            ), return_exceptions=True)
            errors.extend(
                result for result in close_results
                if isinstance(result, BaseException)
            )
        await self.shutdown()
        if errors:
            raise RuntimeError("; ".join(
                str(item) or type(item).__name__ for item in errors
            ))

    async def start_graph_call(
        self,
        request: RequestKey,
        graph_call: str,
        inputs: Any,
        *,
        user_meta: Mapping[str, Any] | None = None,
        cancel_pre_call: bool = True,
        admission_timeout: float | None = None,
        idle_resource_releaser: Callable[[], object] | None = None,
        pre_finish_finalizers: Iterable[Callable[[], object]] = (),
    ) -> GraphCallHandle:
        graph_call = self._resolve_graph_call(graph_call)
        _validate_idle_resource_releaser(idle_resource_releaser)
        initial_finalizers = tuple(pre_finish_finalizers)
        if any(not callable(item) for item in initial_finalizers):
            raise TypeError("pre-finish finalizers must be callable")
        # Match the baseline ownership contract: RequestKey identifies the
        # graph call.  Do not copy or fingerprint arbitrary business payloads;
        # Role rejects duplicate active RequestKeys and the engine single-flight
        # below collapses concurrent creation attempts.
        call_inputs = inputs
        call_meta = dict(user_meta or {})
        context = await self._get_or_start_context_flight(
            request,
            mode="origin",
            graph_call=graph_call,
            graph_id=self.graph_id,
            target_role=None,
            factory=lambda flight: self._create_origin_context(
                flight,
                request,
                graph_call,
                call_inputs,
                user_meta=call_meta,
                cancel_pre_call=cancel_pre_call,
                admission_timeout=admission_timeout,
                idle_resource_releaser=idle_resource_releaser,
                pre_finish_finalizers=initial_finalizers,
            ),
        )
        return GraphCallHandle(context)

    async def _create_origin_context(
        self,
        flight: _ContextCreationFlight,
        request: RequestKey,
        graph_call: str,
        inputs: Any,
        *,
        user_meta: Mapping[str, Any] | None,
        cancel_pre_call: bool,
        admission_timeout: float | None,
        idle_resource_releaser: Callable[[], object] | None,
        pre_finish_finalizers: tuple[Callable[[], object], ...],
    ) -> GraphCallContext:
        context: GraphCallContext | None = None
        admitted = False
        try:
            if cancel_pre_call:
                prior_ids = await self.gc_scheduler.prior_gc_ids(
                    request.session_id, request.gc_id
                )
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "engine.start.stage request=%r stage=prior_snapshot "
                        "state=done prior_ids=%r",
                        request,
                        tuple(prior_ids),
                    )
                for prior_gc_id in prior_ids:
                    prior = RequestKey(request.session_id, prior_gc_id)
                    if runtime_diagnostics_enabled():
                        runtime_diagnostic(
                            "engine.start.stage request=%r stage=cancel_prior "
                            "state=enter prior=%r",
                            request,
                            prior,
                        )
                    if self.cancel_prior_fn is None:
                        await self.cancel_gc(prior, "cancel_pre_call")
                    else:
                        cancelled = self.cancel_prior_fn(prior)
                        if inspect.isawaitable(cancelled):
                            await cancelled
                    if runtime_diagnostics_enabled():
                        runtime_diagnostic(
                            "engine.start.stage request=%r stage=cancel_prior "
                            "state=done prior=%r",
                            request,
                            prior,
                        )
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=scheduler_admit "
                    "state=enter depth=%d head=%r",
                    request,
                    self.gc_scheduler.queue_depth(request.session_id),
                    self.gc_scheduler.head_of(request.session_id),
                )
            admission = self.gc_scheduler.admit(
                request.session_id, request.gc_id
            )
            if admission_timeout is None:
                admitted = await admission
            else:
                admitted = await asyncio.wait_for(
                    admission, timeout=admission_timeout
                )
            if not admitted:
                raise RuntimeError(
                    f"graph call {request!r} was cancelled before start"
                )
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=scheduler_admit "
                    "state=done depth=%d head=%r",
                    request,
                    self.gc_scheduler.queue_depth(request.session_id),
                    self.gc_scheduler.head_of(request.session_id),
                )
            context = GraphCallContext(
                self,
                request,
                graph_call,
                inputs,
                user_meta or {},
                idle_resource_releaser=idle_resource_releaser,
            )
            context._scheduler_admitted = True
            # Registration must precede publication/start: a zero-work graph
            # is allowed to enter CLOSING in its very first event-loop turn.
            for finalizer in pre_finish_finalizers:
                context.register_pre_finish_finalizer(finalizer)
            self._publish_creating_context(request, flight, context)
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=context_start state=enter",
                    request,
                )
            await context.start()
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=context_start state=done",
                    request,
                )
        except BaseException as original:
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=rollback state=enter "
                    "error_type=%s admitted=%s context=%s",
                    request,
                    type(original).__name__,
                    admitted,
                    context is not None,
                )
            cleanup_errors: list[BaseException] = []
            if context is not None:
                self._discard_context(request, context)
                try:
                    await context.close()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if self.route_cache is not None:
                try:
                    self.route_cache.cleanup_request(request)
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if admitted and (
                context is None or context._scheduler_admitted
            ):
                if context is not None:
                    context._scheduler_admitted = False
                try:
                    await self.gc_scheduler.on_gc_finished(
                        request.session_id, request.gc_id
                    )
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "engine.start.stage request=%r stage=rollback state=done "
                    "depth=%d head=%r",
                    request,
                    self.gc_scheduler.queue_depth(request.session_id),
                    self.gc_scheduler.head_of(request.session_id),
                )
            for cleanup_error in cleanup_errors:
                note = (
                    "origin start rollback failed: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
                add_note = getattr(original, "add_note", None)
                if add_note is not None:
                    add_note(note)
                else:  # Python 3.10 compatibility.
                    original.args = (*original.args, note)
            raise
        assert context is not None
        return context

    async def attach_remote_graph_call(
        self,
        request: RequestKey,
        target_node: str,
        graph_id: str,
        origin: object | None = None,
        *,
        graph_call: str | None = None,
        user_meta: Mapping[str, Any] | None = None,
        idle_resource_releaser: Callable[[], object] | None = None,
        pre_finish_finalizers: Iterable[Callable[[], object]] = (),
    ) -> GraphCallContext:
        """Attach one lazily discovered remote participant without a source.

        This method is the HandlerRegistry bootstrap surface.  It is
        request-single-flight at the engine level as well as at the transport
        level and never creates GC ownership, a source task, or a finish task.
        """

        del origin  # reserved for endpoint validation in the process adapter
        _validate_idle_resource_releaser(idle_resource_releaser)
        initial_finalizers = tuple(pre_finish_finalizers)
        if any(not callable(item) for item in initial_finalizers):
            raise TypeError("pre-finish finalizers must be callable")
        if graph_id != self.graph_id:
            raise ValueError(
                f"request graph_id {graph_id!r} does not match engine {self.graph_id!r}"
            )
        if target_node not in self.plan.nodes:
            raise KeyError(f"target node {target_node!r} is not in graph {graph_id!r}")
        if self.local_role is None:
            raise ValueError("remote attach requires an explicit local_role")
        if target_node.split(".", 1)[0] != self.local_role:
            raise ValueError(
                f"target node {target_node!r} is not owned by role {self.local_role!r}"
            )
        call_node = graph_call or self._single_graph_call_node()
        call_meta = dict(user_meta or {})

        return await self._get_or_start_context_flight(
            request,
            mode="remote",
            graph_call=call_node,
            graph_id=graph_id,
            target_role=target_node.split(".", 1)[0],
            factory=lambda flight: self._create_remote_context(
                flight,
                request,
                target_node,
                graph_id,
                call_node,
                call_meta,
                idle_resource_releaser,
                initial_finalizers,
            ),
            target_node=target_node,
        )

    async def _create_remote_context(
        self,
        flight: _ContextCreationFlight,
        request: RequestKey,
        target_node: str,
        graph_id: str,
        graph_call: str,
        user_meta: Mapping[str, Any],
        idle_resource_releaser: Callable[[], object] | None,
        pre_finish_finalizers: tuple[Callable[[], object], ...],
    ) -> GraphCallContext:
        del graph_id, target_node
        context = GraphCallContext(
            self,
            request,
            graph_call,
            None,
            user_meta,
            remote=True,
            idle_resource_releaser=idle_resource_releaser,
        )
        for finalizer in pre_finish_finalizers:
            context.register_pre_finish_finalizer(finalizer)
        self._publish_creating_context(request, flight, context)
        try:
            await context.start()
        except BaseException:
            self._discard_context(request, context)
            await context.close()
            context.rollback_registration()
            raise
        return context

    async def _get_or_start_context_flight(
        self,
        request: RequestKey,
        *,
        mode: str,
        graph_call: str,
        graph_id: str,
        target_role: str | None,
        factory: Callable[[_ContextCreationFlight], Awaitable[GraphCallContext]],
        target_node: str | None = None,
    ) -> GraphCallContext:
        """Join or create one request context without binding event loops.

        The process lock protects only dictionary publication.  All slow I/O
        runs in the elected owner's loop and waiters on any other loop bridge
        through a ``concurrent.futures.Future``.
        """

        with self._context_lock:
            flight = self._context_flights.get(request)
            if flight is not None:
                self._validate_context_spec(
                    request,
                    mode,
                    graph_call,
                    graph_id,
                    target_role,
                    flight.mode,
                    flight.graph_call,
                    flight.graph_id,
                    flight.target_role,
                )
                flight.waiters += 1
                shared = flight.future
            else:
                existing = self._contexts.get(request)
                if existing is not None:
                    self._validate_context_spec(
                        request,
                        mode,
                        graph_call,
                        graph_id,
                        target_role,
                        "remote" if existing.remote else "origin",
                        existing.graph_call,
                        self.graph_id,
                        self.local_role if existing.remote else None,
                    )
                    if target_node is not None and target_node not in existing.coordinators:
                        raise ValueError(
                            f"target node {target_node!r} is not owned by attached context"
                        )
                    return existing
                owner_loop = asyncio.get_running_loop()
                shared = concurrent.futures.Future()
                flight = _ContextCreationFlight(
                    mode=mode,
                    graph_call=graph_call,
                    graph_id=graph_id,
                    owner_loop=owner_loop,
                    future=shared,
                    target_role=target_role,
                    waiters=1,
                )
                self._context_flights[request] = flight
                task = owner_loop.create_task(
                    factory(flight),
                    name=f"token-path-context:{mode}:{request.session_id}:{request.gc_id}",
                )
                flight.owner_task = task
                task.add_done_callback(
                    lambda completed, key=request, item=flight:
                    self._complete_context_flight(key, item, completed)
                )
        return await self._await_context_flight(request, flight)

    async def _await_context_flight(
        self, request: RequestKey, flight: _ContextCreationFlight
    ) -> GraphCallContext:
        wrapped = asyncio.wrap_future(flight.future)
        try:
            result = await asyncio.shield(wrapped)
        except asyncio.CancelledError as first_cancellation:
            cancellation = first_cancellation
            with self._context_lock:
                flight.waiters -= 1
                cancel_owner = (
                    flight.waiters == 0
                    and self._context_flights.get(request) is flight
                    and flight.owner_task is not None
                    and not flight.owner_task.done()
                )
                owner_task = flight.owner_task
            if cancel_owner and owner_task is not None:
                owner_task.get_loop().call_soon_threadsafe(owner_task.cancel)
                # The last waiter owns transactional cancellation: do not
                # return until the owner has durably rolled back its GC.
                while not wrapped.done():
                    try:
                        await asyncio.shield(wrapped)
                    except asyncio.CancelledError as repeated:
                        cancellation = repeated
                try:
                    wrapped.result()
                except BaseException:
                    pass
            else:
                wrapped.add_done_callback(self._consume_waiter_exception)
            raise cancellation
        else:
            with self._context_lock:
                flight.waiters -= 1
            return result

    @staticmethod
    def _consume_waiter_exception(future: asyncio.Future) -> None:
        if future.cancelled():
            return
        try:
            future.exception()
        except BaseException:
            pass

    @staticmethod
    def _validate_context_spec(
        request: RequestKey,
        wanted_mode: str,
        wanted_call: str,
        wanted_graph: str,
        wanted_role: str | None,
        actual_mode: str,
        actual_call: str,
        actual_graph: str,
        actual_role: str | None,
    ) -> None:
        if wanted_mode != actual_mode:
            raise ValueError(
                f"request {request!r} ownership conflicts: "
                f"{actual_mode} vs {wanted_mode}"
            )
        if wanted_call != actual_call or wanted_graph != actual_graph:
            raise ValueError(f"request {request!r} context specification conflicts")
        if wanted_mode == "remote" and wanted_role != actual_role:
            raise ValueError(f"request {request!r} remote role conflicts")
    def _publish_creating_context(
        self,
        request: RequestKey,
        flight: _ContextCreationFlight,
        context: GraphCallContext,
    ) -> None:
        with self._context_lock:
            if self._context_flights.get(request) is not flight:
                raise RuntimeError(f"request {request!r} creation was retired")
            flight.context = context
            self._contexts[request] = context

    def _discard_context(
        self, request: RequestKey, context: GraphCallContext
    ) -> None:
        with self._context_lock:
            if self._contexts.get(request) is context:
                self._contexts.pop(request, None)

    def _complete_context_flight(
        self,
        request: RequestKey,
        flight: _ContextCreationFlight,
        task: asyncio.Task,
    ) -> None:
        try:
            result = task.result()
        except BaseException as exc:
            self._discard_context_for_flight(request, flight)
            if not flight.future.done():
                flight.future.set_exception(exc)
        else:
            if not flight.future.done():
                flight.future.set_result(result)
        finally:
            with self._context_lock:
                if self._context_flights.get(request) is flight:
                    self._context_flights.pop(request, None)

    def _discard_context_for_flight(
        self, request: RequestKey, flight: _ContextCreationFlight
    ) -> None:
        context = flight.context
        if context is not None:
            self._discard_context(request, context)

    async def bootstrap_remote_handler(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        origin: object | None,
        *,
        idle_resource_releaser: Callable[[], object] | None = None,
        pre_finish_finalizers: Iterable[Callable[[], object]] = (),
    ) -> None:
        await self.attach_remote_graph_call(
            request,
            node_key,
            graph_id,
            origin,
            idle_resource_releaser=idle_resource_releaser,
            pre_finish_finalizers=pre_finish_finalizers,
        )

    def _single_graph_call_node(self) -> str:
        nodes = tuple(self.plan.graph_call_nodes)
        if len(nodes) != 1:
            raise ValueError(
                "remote attach requires an explicit graph_call for multi-call graphs"
            )
        return nodes[0]

    async def cancel_gc(
        self,
        request: RequestKey,
        reason: str = "user_cancel",
        *,
        cancel_id: str | None = None,
    ) -> CancelReceipt:
        cancel_id = cancel_id or uuid.uuid4().hex
        with self._context_lock:
            context = self._contexts.get(request)
            flight = self._context_flights.get(request)
        queued = await self.gc_scheduler.cancel(
            request.session_id, request.gc_id
        )
        if context is not None:
            await context.cancel(reason)
        elif flight is not None and flight.owner_task is not None:
            task = flight.owner_task
            if not task.done():
                task.get_loop().call_soon_threadsafe(task.cancel)
            await asyncio.gather(
                asyncio.wrap_future(flight.future),
                return_exceptions=True,
            )
        elif request.gc_id in queued:
            # ``GCScheduler.cancel`` deliberately leaves an admitted head in
            # place because its live context normally owns the terminal
            # ``on_gc_finished`` transition.  If neither a context nor a
            # creation flight exists, however, there is no owner left that
            # can perform that transition.  Retaining the admitted entry here
            # would permanently block every later graph call in the session
            # even though cancellation reports DRAINED.
            await self.gc_scheduler.on_gc_finished(
                request.session_id, request.gc_id
            )
        found = context is not None or flight is not None or bool(queued)
        return CancelReceipt(
            cancel_id=cancel_id,
            state=(
                CancelReceiptState.DRAINED
                if found else CancelReceiptState.NOT_FOUND
            ),
            target_gc_ids=(request.gc_id,) if found else (),
            expected_instances=(),
        )

    async def cancel_gc_threadsafe(
        self,
        request: RequestKey,
        reason: str = "user_cancel",
        *,
        cancel_id: str | None = None,
    ) -> CancelReceipt:
        """Cancel a local GC from any event loop without exposing internals."""

        with self._context_lock:
            flight = self._context_flights.get(request)
            context = self._contexts.get(request)
        owner_loop = flight.owner_loop if flight is not None else None
        if owner_loop is None and context is not None:
            for coordinator in context.coordinators.values():
                owner_loop = getattr(coordinator.runtime, "_owner_loop", None)
                if owner_loop is not None:
                    break
            if owner_loop is None:
                for task in (context._source_task, context._finish_task):
                    if task is not None:
                        owner_loop = task.get_loop()
                        break
        current_loop = asyncio.get_running_loop()
        if owner_loop is None or owner_loop is current_loop:
            return await self.cancel_gc(request, reason, cancel_id=cancel_id)
        if owner_loop.is_closed() or not owner_loop.is_running():
            raise RuntimeError("engine owner event loop is not running")
        future = asyncio.run_coroutine_threadsafe(
            self.cancel_gc(request, reason, cancel_id=cancel_id), owner_loop
        )
        return await asyncio.wrap_future(future)

    async def cancel_session(
        self,
        session_id: str,
        reason: str = "user_cancel",
        *,
        cancel_id: str | None = None,
    ) -> CancelReceipt:
        cancel_id = cancel_id or uuid.uuid4().hex
        with self._context_lock:
            contexts = {
                request: context
                for request, context in self._contexts.items()
                if request.session_id == session_id
            }
            flights = {
                request: flight
                for request, flight in self._context_flights.items()
                if request.session_id == session_id
            }
        queued = await self.gc_scheduler.cancel(session_id)
        for request, flight in flights.items():
            if request in contexts or flight.owner_task is None:
                continue
            task = flight.owner_task
            if not task.done():
                task.get_loop().call_soon_threadsafe(task.cancel)
        await asyncio.gather(*(
            context.cancel(reason) for context in contexts.values()
        ))
        pending_futures = [
            asyncio.wrap_future(flight.future)
            for request, flight in flights.items()
            if request not in contexts
        ]
        if pending_futures:
            await asyncio.gather(*pending_futures, return_exceptions=True)
        owned_ids = {
            request.gc_id for request in (*contexts, *flights)
        }
        # As in ``cancel_gc``, scheduler-only matches have no context/flight
        # left to release an admitted head.  Session cancellation is the last
        # authority that can retire those orphaned entries.
        await asyncio.gather(*(
            self.gc_scheduler.on_gc_finished(session_id, gc_id)
            for gc_id in queued
            if gc_id not in owned_ids
        ))
        target_ids = tuple(dict.fromkeys(
            [*queued, *(request.gc_id for request in contexts),
             *(request.gc_id for request in flights)]
        ))
        return CancelReceipt(
            cancel_id=cancel_id,
            state=(
                CancelReceiptState.DRAINED
                if target_ids else CancelReceiptState.NOT_FOUND
            ),
            target_gc_ids=target_ids,
            expected_instances=(),
        )

    async def close_graph_call(self, request: RequestKey) -> None:
        with self._context_lock:
            context = self._contexts.get(request)
            flight = self._context_flights.pop(request, None)
        if flight is not None and flight.owner_task is not None:
            task = flight.owner_task
            if not task.done():
                task.get_loop().call_soon_threadsafe(task.cancel)
            if not flight.future.done():
                flight.future.set_exception(
                    RuntimeError(f"request {request!r} was closed during creation")
                )
        if context is not None:
            if not context.remote:
                await context.wait()
            elif not context._remote_retiring:
                # Linearize ingress retirement before making the context
                # undiscoverable or unable to consume business. Otherwise a
                # packet can be ACKed by still-installed handlers while the
                # detached context silently ignores it as closing.
                context._begin_remote_retirement()
            context._closing = True
            # Detach the incarnation before transport cleanup can reopen the
            # next ingress generation. A racing bootstrap must never discover
            # and reuse a context whose handlers/runtimes are being removed.
            self._discard_context(request, context)
            await context.close()
        if (
            self.route_cache is not None
            and (context is None or not context._route_cache_cleanup_attempted)
        ):
            self.route_cache.cleanup_request(request)

    async def _retire(self, context: GraphCallContext) -> None:
        # See close_graph_call(): transport retirement commits near the end of
        # context.close(), so the old incarnation must leave the engine map
        # first. The transport lease keeps new ingress fenced until cleanup is
        # complete.
        self._discard_context(context.request, context)
        await context.close()
        if (
            self.route_cache is not None
            and not context._route_cache_cleanup_attempted
        ):
            try:
                self.route_cache.cleanup_request(context.request)
            except Exception:
                pass

    def routes_from(self, source_node: str) -> tuple[_Route, ...]:
        return self._routes.get(source_node, ())

    def _compile_routes(self) -> dict[str, tuple[_Route, ...]]:
        routes: dict[str, list[_Route]] = defaultdict(list)
        for group in self.plan.groups.values():
            for slot in group.slots:
                group_id = slot.source_group if group.kind is GroupKind.ABC else group.port.group_id
                route_id = deterministic_id(
                    "compiled-route", slot.source_node, group.port.node_key,
                    group_id, slot.slot_id,
                    tuple((item.source_field, item.target_field) for item in slot.fields),
                )
                routes[slot.source_node].append(_Route(
                    route_id=route_id,
                    source_node=slot.source_node,
                    target_node=group.port.node_key,
                    group_id=group_id,
                    slot_id=slot.slot_id,
                    field_mapping={
                        item.source_field: item.target_field for item in slot.fields
                    },
                    # A consumption lane is group-scoped.  One producer frame
                    # may feed an accumulating PREFIX_JOIN group and an
                    # independent DIRECT group on the same target; ordering
                    # either group behind the other's prior activation would
                    # violate their independent activation semantics.  Facets
                    # inside one group still share this lane and remain
                    # parallel siblings for one visibility event.
                    order_lane_id=(
                        f"{slot.source_node}->{group.port.node_key}#{group_id}"
                    ),
                ))
        return {
            node: tuple(sorted(values, key=lambda item: (
                item.target_node, item.group_id, item.slot_id, item.route_id
            )))
            for node, values in routes.items()
        }

    def _resolve_graph_call(self, value: str) -> str:
        if value in self.plan.graph_call_nodes:
            return value
        candidates = [
            node for node, model in self.plan.graph_call_nodes.items()
            if getattr(model, "call_name", None) == value or node.endswith(f".{value}")
        ]
        if len(candidates) != 1:
            raise KeyError(f"graph call {value!r} is not uniquely defined: {candidates}")
        return candidates[0]


__all__ = ["ControlFlowEngine", "GraphCallContext"]
