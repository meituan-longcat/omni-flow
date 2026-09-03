# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral request orchestration for compiled diffusion programs."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Mapping
from dataclasses import dataclass, field
from time import monotonic_ns, perf_counter
from typing import Protocol

from ..artifacts import TensorHandle
from ..backbone.protocol import (
    BackboneExecutor,
    BackboneForwardPlan,
    BackboneForwardResult,
    BatchedBackboneForwardPlan,
    BatchedBackboneForwardResult,
    ForwardRowPlan,
)
from ..components import ComponentHandle, require_component_bindings
from ..contracts import DiffusionRequest
from ..domains import ExecutionDomainSpec
from ..events import ErrorCode, StructuredError, TerminalEvent
from ..identity import FrozenParams, RequestGeneration
from ..program.compiler import BoundProgram
from ..program.interpreter import (
    OperationContext,
    OperationHandlerRegistry,
    OperationInvocation,
    OperationResult,
)
from ..runtime.abort import AbortReason
from ..runtime.admission import ResourceDemand
from ..runtime.batch import BatchRowSpec, CompatibilityKey, InvocationCandidate
from ..runtime.cursor import CursorStatus
from ..runtime.engine import DiffusionLifecycleEngine, ManagedRequest
from ..runtime.lifecycle import CleanupOutcome, RequestPhase, ResourceKind
from ..runtime.output import OutputFrame, OutputStreamBuffer, PublishStatus
from ..runtime.scheduler import DiffusionScheduler
from ..runtime.state import DiffusionRequestState
from ..transport import OutputReleaseSink, OutputTransport


logger = logging.getLogger(__name__)


# A zero-duration asyncio yield is insufficient when the resident model call
# held the event-loop thread for seconds: the current stream can regain the GIL
# and enter the next synchronous forward before cross-thread / cross-process
# ingress callbacks have been enqueued.  This tiny real-time window lets those
# callbacks submit peer requests without adding material diffusion latency.
_INGRESS_COOPERATIVE_WINDOW_SECONDS = 0.01


class OrchestratorError(RuntimeError):
    """Raised when adapter, scheduler, executor, and cursor state diverge."""


@dataclass(frozen=True, slots=True)
class LeafInvocationPlan:
    """Adapter-produced physical rows and exact resource estimate for one leaf."""

    scheduler_rows: tuple[BatchRowSpec, ...]
    forward_rows: tuple[ForwardRowPlan, ...]
    demand: ResourceDemand
    compatibility_fields: FrozenParams = field(default_factory=FrozenParams)
    chunk_index: int | None = None

    def __post_init__(self) -> None:
        scheduler_rows = tuple(self.scheduler_rows)
        forward_rows = tuple(self.forward_rows)
        if not scheduler_rows or not forward_rows:
            raise OrchestratorError("leaf plan requires scheduler and forward rows")
        if not all(isinstance(item, BatchRowSpec) for item in scheduler_rows):
            raise OrchestratorError("scheduler_rows contains an invalid row")
        if not all(isinstance(item, ForwardRowPlan) for item in forward_rows):
            raise OrchestratorError("forward_rows contains an invalid row")
        if tuple(item.row_key for item in scheduler_rows) != tuple(
            item.row_key for item in forward_rows
        ):
            raise OrchestratorError(
                "scheduler and forward rows must have identical stable identities"
            )
        if not isinstance(self.demand, ResourceDemand):
            raise OrchestratorError("leaf plan requires ResourceDemand")
        if self.demand.current_tokens != sum(
            item.executed_current_tokens for item in scheduler_rows if item.active
        ):
            raise OrchestratorError("leaf plan current-token estimate is inconsistent")
        if self.demand.physical_rows != sum(item.active for item in scheduler_rows):
            raise OrchestratorError("leaf plan physical-row estimate is inconsistent")
        if self.demand.attention_work < sum(
            item.attention_work for item in scheduler_rows
        ):
            raise OrchestratorError("leaf plan undercounts attention work")
        if not isinstance(self.compatibility_fields, FrozenParams):
            object.__setattr__(
                self,
                "compatibility_fields",
                FrozenParams(self.compatibility_fields),
            )
        if self.chunk_index is not None and (
            isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
        ):
            raise OrchestratorError("chunk_index must be non-negative")
        object.__setattr__(self, "scheduler_rows", scheduler_rows)
        object.__setattr__(self, "forward_rows", forward_rows)


class DiffusionRuntimeAdapter(Protocol):
    """Small model/runtime seam consumed by :class:`DiffusionOrchestrator`."""

    def validate_request(self, request: DiffusionRequest) -> None: ...

    def resolve_program(self, request: DiffusionRequest) -> BoundProgram: ...

    def create_state(
        self,
        request: DiffusionRequest,
        program: BoundProgram,
    ) -> DiffusionRequestState: ...

    def execute_local(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult: ...

    def plan_leaf(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
    ) -> LeafInvocationPlan: ...

    def consume_leaf_result(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: BackboneForwardResult,
    ) -> OperationResult: ...

    def output_frames(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: OperationResult,
        *,
        next_sequence: int,
        observed_ns: int,
    ) -> tuple[OutputFrame, ...]: ...

    def final_frame(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        *,
        sequence: int,
        observed_ns: int,
    ) -> OutputFrame: ...


class DeferredLocalRuntimeAdapter(Protocol):
    """Optional extension for local operations that wait on external state."""

    def execute_local_deferred(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> Awaitable[OperationResult] | None:
        """Return an awaitable for a blocking operation, otherwise ``None``."""
        ...


@dataclass(slots=True)
class _PendingCompletion:
    invocation: OperationInvocation
    result: OperationResult
    frames: tuple[OutputFrame, ...]
    next_frame: int = 0


@dataclass(slots=True)
class OrchestratedRequest:
    request: DiffusionRequest
    program: BoundProgram
    managed: ManagedRequest
    transport: OutputTransport
    queued_invocation_id: str | None = None
    queued_leaf_plan: LeafInvocationPlan | None = None
    pending_completion: _PendingCompletion | None = None
    pending_local_invocation: OperationInvocation | None = None
    pending_local_task: asyncio.Task[OperationResult] | None = None
    # Deadline expiry during deferred local prepare is a two-phase operation.
    # This task fences the model-owned allocator/executors without blocking the
    # shared tick; only the tick which observes its completion may transition
    # lifecycle to DEADLINE-aborted.
    pending_deadline_drain_task: asyncio.Task[None] | None = None
    pending_final: OutputFrame | None = None
    output_sequence: int = 0
    terminal_published: bool = False
    admitted: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionBinding:
    """One ready execution domain, its components, and its sole executor."""

    domain: ExecutionDomainSpec
    component_handles: tuple[ComponentHandle, ...]
    executor: BackboneExecutor

    def __post_init__(self) -> None:
        if not isinstance(self.domain, ExecutionDomainSpec):
            raise OrchestratorError("execution binding requires ExecutionDomainSpec")
        handles = require_component_bindings(
            self.domain.component_refs, self.component_handles
        )
        if getattr(self.executor, "execution_domain", None) != self.domain:
            raise OrchestratorError("executor and execution domain binding differ")
        for name in ("start", "execute_batch", "abort", "stop"):
            if not callable(getattr(self.executor, name, None)):
                raise OrchestratorError(f"executor does not implement {name}")
        object.__setattr__(self, "component_handles", handles)


class DiffusionOrchestrator:
    """Coordinates cursors, leaf batches, abort, and output ownership.

    It intentionally knows no model phases or tensor framework.  Model code
    supplies typed leaf rows and local operations through one adapter; the
    scheduler remains the sole admission owner and the executor remains the
    sole backend-forward owner.
    """

    def __init__(
        self,
        *,
        adapter: DiffusionRuntimeAdapter,
        scheduler: DiffusionScheduler,
        bindings: Mapping[str, ExecutionBinding],
        output_release_sink: OutputReleaseSink,
        max_inflight_requests: int,
        max_output_frames: int,
        max_output_bytes: int,
        cooperative_window_seconds: float = _INGRESS_COOPERATIVE_WINDOW_SECONDS,
        max_singleton_step_burst: int = 1,
        max_active_requests: int | None = None,
    ) -> None:
        if not isinstance(scheduler, DiffusionScheduler):
            raise OrchestratorError("scheduler must be DiffusionScheduler")
        for name in (
            "max_inflight_requests",
            "max_output_frames",
            "max_output_bytes",
        ):
            value = locals()[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise OrchestratorError(f"{name} must be positive")
        if max_active_requests is not None and (
            isinstance(max_active_requests, bool)
            or not isinstance(max_active_requests, int)
            or max_active_requests <= 0
            or max_active_requests > max_inflight_requests
        ):
            raise OrchestratorError(
                "max_active_requests must be positive and no greater than "
                "max_inflight_requests"
            )
        if (
            isinstance(cooperative_window_seconds, bool)
            or not isinstance(cooperative_window_seconds, (int, float))
            or cooperative_window_seconds < 0
        ):
            raise OrchestratorError(
                "cooperative_window_seconds must be a non-negative number"
            )
        if (
            isinstance(max_singleton_step_burst, bool)
            or not isinstance(max_singleton_step_burst, int)
            or max_singleton_step_burst <= 0
        ):
            raise OrchestratorError("max_singleton_step_burst must be positive")
        required_adapter = (
            "validate_request",
            "resolve_program",
            "create_state",
            "execute_local",
            "plan_leaf",
            "consume_leaf_result",
            "output_frames",
            "final_frame",
        )
        if any(not callable(getattr(adapter, name, None)) for name in required_adapter):
            raise OrchestratorError("adapter does not implement runtime operations")
        if not callable(getattr(output_release_sink, "release", None)):
            raise OrchestratorError("output_release_sink must implement release")
        if not isinstance(bindings, Mapping) or not bindings:
            raise OrchestratorError("orchestrator requires execution bindings")
        normalized_bindings: dict[str, ExecutionBinding] = {}
        for domain_id, binding in bindings.items():
            if (
                not isinstance(domain_id, str)
                or not isinstance(binding, ExecutionBinding)
                or binding.domain.domain_id != domain_id
            ):
                raise OrchestratorError("execution binding key/domain mismatch")
            normalized_bindings[domain_id] = binding
        self.adapter = adapter
        self.scheduler = scheduler
        self.bindings = normalized_bindings
        self.output_release_sink = output_release_sink
        self.max_inflight_requests = max_inflight_requests
        self.max_active_requests = max_active_requests
        self.max_output_frames = max_output_frames
        self.max_output_bytes = max_output_bytes
        self.cooperative_window_seconds = float(cooperative_window_seconds)
        self.max_singleton_step_burst = max_singleton_step_burst
        self._engine = DiffusionLifecycleEngine()
        self._requests: dict[str, OrchestratedRequest] = {}
        self._producer_handles: dict[str, TensorHandle] = {}
        self._empty_handlers = OperationHandlerRegistry({})
        self._started = False
        self._closed = False
        self._tick_lock = asyncio.Lock()

    @property
    def request_count(self) -> int:
        return len(self._requests)

    def request(self, generation: RequestGeneration) -> OrchestratedRequest:
        try:
            return self._requests[generation.digest]
        except KeyError as exc:
            raise OrchestratorError("request generation is not registered") from exc

    async def start(self) -> None:
        if self._closed:
            raise OrchestratorError("orchestrator is closed")
        if not self._started:
            for binding in self.bindings.values():
                await binding.executor.start()
            self._started = True

    async def submit(self, request: DiffusionRequest) -> RequestGeneration:
        await self.start()
        if not isinstance(request, DiffusionRequest):
            raise OrchestratorError("submit requires DiffusionRequest")
        self.adapter.validate_request(request)
        generation = request.request_generation
        if generation.digest in self._requests:
            raise OrchestratorError("request generation is already registered")
        active = sum(
            not item.managed.lifecycle.terminal for item in self._requests.values()
        )
        if active >= self.max_inflight_requests:
            raise OrchestratorError("max_inflight_requests exceeded")
        program = self.adapter.resolve_program(request)
        if not isinstance(program, BoundProgram):
            raise OrchestratorError("adapter resolve_program must return BoundProgram")
        self._validate_program_bindings(program)
        self._validate_domain_inflight(program)
        state = self.adapter.create_state(request, program)
        if state.request_generation != generation:
            raise OrchestratorError("adapter state belongs to another request")
        managed = self._engine.submit(
            bound_program=program,
            handlers=self._empty_handlers,
            state=state,
            deadline_ns=request.deadline_ns,
            releaser=self._release_lifecycle_resource,
        )
        buffer = OutputStreamBuffer(
            generation,
            max_frames=self.max_output_frames,
            max_bytes=self.max_output_bytes,
        )
        entry = OrchestratedRequest(
            request,
            program,
            managed,
            OutputTransport(
                buffer,
                self.output_release_sink,
                self._abort_synchronously,
            ),
        )
        self._requests[generation.digest] = entry
        return generation

    def _validate_program_bindings(self, program: BoundProgram) -> None:
        program_domains = {item.domain_id: item for item in program.execution_domains}
        missing = set(program_domains) - set(self.bindings)
        if missing:
            raise OrchestratorError(
                f"program references unavailable execution domains: {sorted(missing)!r}"
            )
        mismatched = tuple(
            domain_id
            for domain_id, domain in program_domains.items()
            if self.bindings[domain_id].domain != domain
        )
        if mismatched:
            raise OrchestratorError(
                "program execution domain differs from ready binding: "
                f"{sorted(mismatched)!r}"
            )

    def _validate_domain_inflight(self, program: BoundProgram) -> None:
        active_domains = [
            {domain.domain_id for domain in item.program.execution_domains}
            for item in self._requests.values()
            if not item.managed.lifecycle.terminal
        ]
        for domain in program.execution_domains:
            active = sum(
                domain.domain_id in domain_ids for domain_ids in active_domains
            )
            if active >= domain.batch.max_inflight_requests:
                raise OrchestratorError(
                    f"execution domain {domain.domain_id!r} max_inflight_requests exceeded"
                )

    async def tick(self) -> tuple[TerminalEvent, ...]:
        await self.start()
        async with self._tick_lock:
            profile = (
                os.environ.get("OMNI_FLOW_DIFFUSION_ORCHESTRATOR_PROFILE") == "1"
            )
            profile_started = perf_counter()
            now = monotonic_ns()
            # Requests waiting behind the pre-prepare admission gate are not
            # visible to DiffusionScheduler yet, so its normal expiry pass
            # cannot retire them.  Enforce their request deadline here before
            # counting/admitting active work; otherwise one deferred prepare
            # can keep every queued peer alive past its contract indefinitely.
            #
            # This direct transition is intentionally limited to *unadmitted*
            # entries: they cannot own a deferred allocator task or executor
            # work. An admitted request may already own private pages, so its
            # abort path must first drain/cancel that model-owned operation;
            # marking it terminal here would permit cleanup to race the worker.
            for entry in self._requests.values():
                deadline_ns = entry.request.deadline_ns
                if (
                    not entry.admitted
                    and not entry.managed.lifecycle.terminal
                    and deadline_ns is not None
                    and deadline_ns <= now
                ):
                    self._engine.abort(
                        entry.request.request_generation,
                        reason=AbortReason.DEADLINE,
                        detail="request expired before active admission",
                        observed_ns=now,
                    )
            # A request which already crossed whole-request admission can be
            # invisible to DiffusionScheduler while a deferred local prepare
            # owns private pages. Expire it in two phases: the background task
            # drains that ownership, then this serialized tick performs the
            # lifecycle transition. Never await the drain here; one blocked
            # allocator must not freeze batching/cancellation for every peer.
            for entry in self._requests.values():
                drain = entry.pending_deadline_drain_task
                if drain is not None and drain.done():
                    entry.pending_deadline_drain_task = None
                    try:
                        drain.result()
                    except Exception as exc:  # noqa: BLE001 - adapter boundary
                        self._record_failure(entry, exc, now)
                    else:
                        if not entry.managed.lifecycle.terminal:
                            self._engine.abort(
                                entry.request.request_generation,
                                reason=AbortReason.DEADLINE,
                                detail=(
                                    "request expired during deferred local prepare"
                                ),
                                observed_ns=now,
                            )

            for entry in self._requests.values():
                deadline_ns = entry.request.deadline_ns
                if (
                    entry.admitted
                    and not entry.managed.lifecycle.terminal
                    and entry.queued_invocation_id is None
                    and entry.pending_deadline_drain_task is None
                    and deadline_ns is not None
                    and deadline_ns <= now
                ):
                    entry.pending_deadline_drain_task = asyncio.create_task(
                        self._drain_for_deadline(entry),
                        name=(
                            "diffusion-deadline-drain:"
                            f"{entry.request.request_generation.digest}"
                        ),
                    )
            # Admission is monotonic for one OrchestratedRequest: the slot is
            # released only when ``remove`` drops that generation. A terminal
            # request may still retain unacknowledged output handles, so
            # recycling its slot merely because lifecycle is terminal would let
            # model/output ownership exceed the configured whole-request cap.
            active = sum(entry.admitted for entry in self._requests.values())
            available = (
                len(self._requests)
                if self.max_active_requests is None
                else max(0, self.max_active_requests - active)
            )
            preparable: list[OrchestratedRequest] = []
            for entry in self._requests.values():
                lifecycle = entry.managed.lifecycle
                if lifecycle.terminal:
                    preparable.append(entry)
                    continue
                if entry.pending_deadline_drain_task is not None:
                    # The request owns no new work after deadline. Its private
                    # drain runs independently and a later tick finalizes abort.
                    continue
                if not entry.admitted:
                    if (
                        self.max_active_requests is not None
                        and available == 0
                    ):
                        continue
                    # Admission must survive across ticks while local prepare
                    # is incomplete. Lifecycle remains QUEUED until a leaf is
                    # enqueued, but prepare may already own scarce KV pages.
                    # Setting this once, before calling the adapter, prevents a
                    # deferred prepare from consuming another active slot on
                    # every later tick.
                    entry.admitted = True
                    if self.max_active_requests is not None:
                        available -= 1
                preparable.append(entry)
            for entry in preparable:
                try:
                    await self._prepare_candidate(entry, now)
                except Exception as exc:  # noqa: BLE001 - adapter boundary
                    self._record_failure(entry, exc, now)
            # Let newly-created deferred local operations enter their first
            # await (normally an executor/thread handoff) before dispatching a
            # ready peer.  This is a fairness yield, not a resource wait.
            if any(
                entry.pending_local_task is not None
                for entry in self._requests.values()
            ):
                await asyncio.sleep(0)
            prepared_at = perf_counter()
            tick = self.scheduler.schedule(now_ns=now)
            scheduled_at = perf_counter()
            for candidate in tick.expired:
                entry = self.request(candidate.request_generation)
                entry.queued_invocation_id = None
                entry.queued_leaf_plan = None
                await self._abort_executors(candidate.request_generation)
                self._engine.abort(
                    candidate.request_generation,
                    reason=AbortReason.DEADLINE,
                    detail="request expired before leaf dispatch",
                    observed_ns=now,
                )
            terminals = list(self._publish_ready_terminals(now))
            if tick.plan is None:
                if profile:
                    logger.info(
                        "[orchestrator.tick_profile] batch=none prepare_ms=%.3f "
                        "schedule_ms=%.3f total_ms=%.3f",
                        (prepared_at - profile_started) * 1000,
                        (scheduled_at - prepared_at) * 1000,
                        (perf_counter() - profile_started) * 1000,
                    )
                return tuple(terminals)
            batch_plan = tick.plan
            selected = tuple(
                self.request(item.request_generation) for item in batch_plan.candidates
            )
            try:
                invocations = tuple(self._pending_invocation(item) for item in selected)
                leaf_plans = tuple(self._pending_leaf_plan(item) for item in selected)
                forward_plans = tuple(
                    self._forward_plan(entry, invocation, leaf)
                    for entry, invocation, leaf in zip(
                        selected, invocations, leaf_plans, strict=True
                    )
                )
                physical_batch = BatchedBackboneForwardPlan(
                    f"diffusion-batch:{batch_plan.digest}", forward_plans
                )
                planned_at = perf_counter()
            except Exception as exc:  # noqa: BLE001 - adapter/plan boundary
                self.scheduler.complete(batch_plan.digest)
                for entry in selected:
                    entry.queued_invocation_id = None
                    entry.queued_leaf_plan = None
                    self._record_failure(entry, exc, monotonic_ns())
                terminals.extend(self._publish_ready_terminals(monotonic_ns()))
                return tuple(terminals)
            for entry in selected:
                entry.managed.lifecycle.abort_token.enter_unsafe_section(
                    physical_batch.batch_id
                )
            try:
                executor = self.bindings[forward_plans[0].execution_domain_id].executor
                result = await executor.execute_batch(
                    physical_batch,
                    tuple(entry.managed.lifecycle.abort_token for entry in selected),
                )
                executed_at = perf_counter()
            except Exception as exc:  # noqa: BLE001 - normalize backend boundary
                executed_at = perf_counter()
                error = StructuredError(
                    ErrorCode.HANDLER_ERROR, f"{type(exc).__name__}: {exc}"
                )
                for entry in selected:
                    entry.managed.lifecycle.fail(error, observed_ns=monotonic_ns())
                result = None
            finally:
                for entry in selected:
                    entry.managed.lifecycle.abort_token.leave_unsafe_section(
                        physical_batch.batch_id
                    )
                    entry.queued_invocation_id = None
                    entry.queued_leaf_plan = None
                self.scheduler.complete(batch_plan.digest)
            if result is not None:
                self._apply_batch_result(
                    selected, invocations, forward_plans, result, monotonic_ns()
                )
            applied_at = perf_counter()
            terminals.extend(self._publish_ready_terminals(monotonic_ns()))
            if profile:
                logger.info(
                    "[orchestrator.tick_profile] batch=%s requests=%d "
                    "prepare_ms=%.3f schedule_ms=%.3f plan_ms=%.3f "
                    "execute_ms=%.3f apply_ms=%.3f publish_ms=%.3f total_ms=%.3f",
                    physical_batch.batch_id,
                    len(selected),
                    (prepared_at - profile_started) * 1000,
                    (scheduled_at - prepared_at) * 1000,
                    (planned_at - scheduled_at) * 1000,
                    (executed_at - planned_at) * 1000,
                    (applied_at - executed_at) * 1000,
                    (perf_counter() - applied_at) * 1000,
                    (perf_counter() - profile_started) * 1000,
                )
            return tuple(terminals)

    async def run_until_idle(
        self, *, max_ticks: int = 4096
    ) -> tuple[TerminalEvent, ...]:
        terminals: list[TerminalEvent] = []
        for _ in range(max_ticks):
            observed = await self.tick()
            terminals.extend(observed)
            if all(item.managed.lifecycle.terminal for item in self._requests.values()):
                return tuple(terminals)
            # A configured scheduler coalescing window intentionally returns
            # no plan before its deadline. Avoid exhausting max_ticks in a
            # tight loop while monotonic time has barely advanced.
            if (
                not observed
                and self.scheduler.metrics.waiting
                and (
                    self.scheduler.config.batch_wait_ns
                    or self.scheduler.config.initial_batch_wait_ns
                )
            ):
                await asyncio.sleep(
                    min(
                        self.cooperative_window_seconds,
                        max(
                            self.scheduler.config.batch_wait_ns,
                            self.scheduler.config.initial_batch_wait_ns,
                        )
                        / 1_000_000_000,
                    )
                )
        raise OrchestratorError(
            "orchestrator exceeded max_ticks (usually output backpressure)"
        )

    async def generate(self, request: DiffusionRequest) -> AsyncIterator[OutputFrame]:
        generation = await self.submit(request)
        iterator = self.stream(generation)
        try:
            async for frame in iterator:
                yield frame
        finally:
            await iterator.aclose()

    async def stream(
        self, generation: RequestGeneration
    ) -> AsyncIterator[OutputFrame]:
        """Stream a request already submitted by a graph-facing Role."""

        entry = self.request(generation)
        profile = os.environ.get("OMNI_FLOW_DIFFUSION_ORCHESTRATOR_PROFILE") == "1"
        profile_started = perf_counter()
        sleep_seconds = 0.0
        tick_seconds = 0.0
        poll_seconds = 0.0
        tick_count = 0
        frame_count = 0
        try:
            while True:
                # A resident backend may execute its model forward
                # synchronously inside an async endpoint.  Leave a tiny real
                # scheduling window before every tick so cross-process graph
                # handlers can submit peers and become eligible for the same
                # physical batch.  A sleep(0) yield is not enough here: after
                # a long CUDA call the current task can regain the GIL before
                # the IPC ingress thread has queued its ready callbacks.
                # A real sleep only helps after another live logical request
                # has actually entered this orchestrator.  Capacity greater
                # than one is not evidence of a peer: paying the rendezvous
                # window for a singleton adds one fixed delay per denoise step.
                # Once a peer arrives, both streams observe it and retain the
                # cooperative batching opportunity. Keep a zero-duration yield
                # for normal cancellation and event-loop fairness.
                has_live_peer = any(
                    other_generation != generation.digest
                    and not other.managed.lifecycle.terminal
                    for other_generation, other in self._requests.items()
                )
                phase_started = perf_counter()
                await asyncio.sleep(
                    self.cooperative_window_seconds
                    if has_live_peer
                    else 0
                )
                sleep_seconds += perf_counter() - phase_started
                # Low-latency resident models can advance several singleton
                # denoise leaves before returning through the async-generator
                # stack.  Stop as soon as a peer exists (so the scheduler can
                # form a physical batch), an output frame needs handoff, or the
                # request becomes terminal.  The default burst of one preserves
                # the historical preview/cancellation cadence for every model.
                for _ in range(self.max_singleton_step_burst):
                    phase_started = perf_counter()
                    await self.tick()
                    tick_seconds += perf_counter() - phase_started
                    tick_count += 1
                    if (
                        entry.managed.lifecycle.terminal
                        or entry.transport.buffer.retained_frames
                        or any(
                            other_generation != generation.digest
                            and not other.managed.lifecycle.terminal
                            for other_generation, other in self._requests.items()
                        )
                    ):
                        break
                phase_started = perf_counter()
                while True:
                    frame = self.poll(generation)
                    if frame is None:
                        break
                    self.acknowledge(generation, frame.frame_id)
                    frame_count += 1
                    yield frame
                poll_seconds += perf_counter() - phase_started
                if entry.managed.lifecycle.terminal:
                    return
        finally:
            if profile:
                logger.info(
                    "[orchestrator.profile] request=%s ticks=%d frames=%d "
                    "sleep_ms=%.3f tick_ms=%.3f poll_ms=%.3f total_ms=%.3f "
                    "batch_wait_ms=%.3f initial_batch_wait_ms=%.3f "
                    "cooperative_window_ms=%.3f",
                    generation.digest,
                    tick_count,
                    frame_count,
                    sleep_seconds * 1000,
                    tick_seconds * 1000,
                    poll_seconds * 1000,
                    (perf_counter() - profile_started) * 1000,
                    self.scheduler.config.batch_wait_ns / 1_000_000,
                    self.scheduler.config.initial_batch_wait_ns / 1_000_000,
                    self.cooperative_window_seconds * 1000,
                )
            if not entry.managed.lifecycle.terminal:
                await self.abort(generation, reason=AbortReason.ITERATOR_CLOSED)

    async def abort(
        self,
        generation: RequestGeneration,
        *,
        reason: AbortReason = AbortReason.CLIENT,
    ) -> TerminalEvent | None:
        entry = self.request(generation)
        deadline_drain = entry.pending_deadline_drain_task
        if deadline_drain is not None:
            # A client/shutdown abort racing deadline expiry joins the same
            # ownership fence. Shield it so cancelling this waiter cannot
            # abandon the allocator and allow cleanup to race its worker.
            await asyncio.shield(deadline_drain)
            entry.pending_deadline_drain_task = None
        if self.scheduler.abort_queued(generation):
            entry.queued_invocation_id = None
            entry.queued_leaf_plan = None
        await self._drain_pending_local(entry)
        await self._abort_executors(generation)
        event = self._engine.abort(
            generation, reason=reason, observed_ns=monotonic_ns()
        )
        if event is not None:
            self._publish_terminal(entry, event)
        return event

    def poll(self, generation: RequestGeneration) -> OutputFrame | None:
        return self.request(generation).transport.poll()

    def acknowledge(self, generation: RequestGeneration, frame_id: str) -> OutputFrame:
        return self.request(generation).transport.acknowledge(frame_id)

    def terminal(self, generation: RequestGeneration) -> TerminalEvent | None:
        return self.request(generation).managed.lifecycle.mailbox.event

    def remove(self, generation: RequestGeneration) -> TerminalEvent:
        entry = self.request(generation)
        if entry.transport.buffer.retained_frames:
            raise OrchestratorError(
                "cannot remove request with unacknowledged output frames"
            )
        event = self._engine.remove(generation)
        del self._requests[generation.digest]
        return event

    async def close(self) -> None:
        if self._closed:
            return
        for entry in tuple(self._requests.values()):
            if not entry.managed.lifecycle.terminal:
                await self.abort(
                    entry.request.request_generation, reason=AbortReason.SHUTDOWN
                )
            entry.transport.disconnect()
        if self._started:
            for binding in reversed(tuple(self.bindings.values())):
                await binding.executor.stop()
        self._closed = True

    async def _prepare_candidate(
        self, entry: OrchestratedRequest, observed_ns: int
    ) -> None:
        profile = os.environ.get("OMNI_FLOW_DIFFUSION_ORCHESTRATOR_PROFILE") == "1"
        lifecycle = entry.managed.lifecycle
        if lifecycle.terminal or entry.queued_invocation_id is not None:
            return
        if entry.pending_local_task is not None:
            task = entry.pending_local_task
            if not task.done():
                return
            invocation = entry.pending_local_invocation
            entry.pending_local_task = None
            entry.pending_local_invocation = None
            if invocation is None:
                raise OrchestratorError(
                    "deferred local task has no retained invocation"
                )
            result = task.result()
            if not isinstance(result, OperationResult):
                raise OrchestratorError(
                    "adapter returned an invalid deferred local result"
                )
            if not self._complete_or_defer(
                entry, invocation, result, observed_ns=observed_ns
            ):
                return
        if entry.pending_completion is not None and not self._flush_pending_completion(
            entry
        ):
            return
        if lifecycle.phase is RequestPhase.QUEUED:
            self._engine.prepare(
                entry.request.request_generation, observed_ns=observed_ns
            )
        if lifecycle.phase is RequestPhase.READY:
            lifecycle.advance(RequestPhase.RUNNING, observed_ns=observed_ns)
        while not entry.managed.cursor.terminal:
            phase_started = perf_counter()
            invocation = entry.managed.interpreter.next_invocation(
                entry.managed.state, entry.managed.cursor
            )
            invocation_ready_at = perf_counter()
            if invocation is None:
                break
            operation = invocation.context.operation
            if operation.kind.startswith("system."):
                result = OperationResult((), operation.effects)
                executed_at = perf_counter()
            elif operation.execution_domain_id is None:
                defer = getattr(self.adapter, "execute_local_deferred", None)
                deferred = (
                    defer(entry.request, entry.managed.state, invocation.context)
                    if callable(defer)
                    else None
                )
                if deferred is not None:
                    if not inspect.isawaitable(deferred):
                        raise OrchestratorError(
                            "adapter deferred local execution is not awaitable"
                        )
                    entry.pending_local_invocation = invocation
                    entry.pending_local_task = asyncio.create_task(deferred)
                    return
                result = self.adapter.execute_local(
                    entry.request, entry.managed.state, invocation.context
                )
                executed_at = perf_counter()
            else:
                if entry.transport.buffer.backpressured:
                    return
                binding = self.bindings[operation.execution_domain_id]
                leaf = self.adapter.plan_leaf(
                    entry.request, entry.managed.state, invocation
                )
                planned_at = perf_counter()
                candidate = InvocationCandidate(
                    entry.request.request_generation,
                    invocation.invocation_id,
                    CompatibilityKey(
                        operation.kind,
                        operation.version,
                        binding.domain.digest,
                        leaf.compatibility_fields,
                    ),
                    leaf.scheduler_rows,
                    leaf.demand,
                    collective_signature=operation.parallel.collective_signature,
                    chunk_index=leaf.chunk_index,
                    priority=entry.request.priority,
                    deadline_ns=entry.request.deadline_ns,
                    enqueued_ns=observed_ns,
                    fusible=operation.batch.fusible,
                    max_fused_requests=(
                        binding.domain.batch.max_request_batch_size
                        if operation.batch.fusible
                        else 1
                    ),
                    max_fused_rows=min(
                        operation.batch.max_rows,
                        binding.domain.batch.max_model_batch_rows,
                    ),
                    max_fused_tokens=binding.domain.batch.max_total_tokens,
                )
                self.scheduler.submit(candidate)
                entry.queued_invocation_id = invocation.invocation_id
                entry.queued_leaf_plan = leaf
                if profile:
                    logger.info(
                        "[orchestrator.prepare_profile] op=%s kind=leaf "
                        "interpreter_ms=%.3f plan_leaf_ms=%.3f submit_ms=%.3f "
                        "total_ms=%.3f",
                        operation.kind,
                        (invocation_ready_at - phase_started) * 1000,
                        (planned_at - invocation_ready_at) * 1000,
                        (perf_counter() - planned_at) * 1000,
                        (perf_counter() - phase_started) * 1000,
                    )
                return
            complete_started = perf_counter()
            if not self._complete_or_defer(
                entry, invocation, result, observed_ns=observed_ns
            ):
                return
            if profile:
                logger.info(
                    "[orchestrator.prepare_profile] op=%s kind=local "
                    "interpreter_ms=%.3f execute_ms=%.3f complete_ms=%.3f "
                    "total_ms=%.3f",
                    operation.kind,
                    (invocation_ready_at - phase_started) * 1000,
                    (executed_at - invocation_ready_at) * 1000,
                    (perf_counter() - complete_started) * 1000,
                    (perf_counter() - phase_started) * 1000,
                )

    def _complete_or_defer(
        self,
        entry: OrchestratedRequest,
        invocation: OperationInvocation,
        result: OperationResult,
        *,
        observed_ns: int,
    ) -> bool:
        frames = tuple(
            self.adapter.output_frames(
                entry.request,
                entry.managed.state,
                invocation,
                result,
                next_sequence=entry.output_sequence,
                observed_ns=observed_ns,
            )
        )
        if frames:
            expected = tuple(
                range(entry.output_sequence, entry.output_sequence + len(frames))
            )
            if tuple(item.sequence for item in frames) != expected or any(
                item.request_generation != entry.request.request_generation
                for item in frames
            ):
                raise OrchestratorError(
                    "adapter output frames violate request/sequence ownership"
                )
            for frame in frames:
                self._acquire_frame_handles(entry, frame)
            entry.pending_completion = _PendingCompletion(invocation, result, frames)
            return self._flush_pending_completion(entry)
        entry.managed.interpreter.complete_invocation(
            entry.managed.state, entry.managed.cursor, invocation, result
        )
        return True

    def _flush_pending_completion(self, entry: OrchestratedRequest) -> bool:
        pending = entry.pending_completion
        if pending is None:
            return True
        while pending.next_frame < len(pending.frames):
            frame = pending.frames[pending.next_frame]
            result = entry.transport.publish(frame)
            if result.status is PublishStatus.BACKPRESSURED:
                return False
            self._finish_frame_handoff(entry, frame, result.status)
            pending.next_frame += 1
            entry.output_sequence += 1
        entry.managed.interpreter.complete_invocation(
            entry.managed.state,
            entry.managed.cursor,
            pending.invocation,
            pending.result,
        )
        entry.pending_completion = None
        return True

    def _pending_invocation(self, entry: OrchestratedRequest) -> OperationInvocation:
        invocation = entry.managed.interpreter.next_invocation(
            entry.managed.state, entry.managed.cursor
        )
        if invocation is None or invocation.invocation_id != entry.queued_invocation_id:
            raise OrchestratorError("scheduler and interpreter cursor diverged")
        return invocation

    @staticmethod
    def _pending_leaf_plan(entry: OrchestratedRequest) -> LeafInvocationPlan:
        leaf = entry.queued_leaf_plan
        if leaf is None:
            raise OrchestratorError("scheduler candidate has no retained leaf plan")
        return leaf

    def _forward_plan(
        self,
        entry: OrchestratedRequest,
        invocation: OperationInvocation,
        leaf: LeafInvocationPlan,
    ) -> BackboneForwardPlan:
        operation = invocation.context.operation
        if operation.execution_domain_id is None:
            raise OrchestratorError("local operation cannot produce a forward plan")
        binding = self.bindings[operation.execution_domain_id]
        handles = {item.component_id: item for item in binding.component_handles}
        try:
            selected_handles = tuple(handles[item] for item in operation.component_ids)
        except KeyError as exc:
            raise OrchestratorError(
                "operation references an unbound component"
            ) from exc
        return BackboneForwardPlan(
            f"diffusion-plan:{invocation.invocation_id}",
            entry.request.request_generation,
            operation,
            binding.domain.domain_id,
            binding.domain.digest,
            selected_handles,
            leaf.forward_rows,
            operation.parallel.collective_signature,
        )

    def _apply_batch_result(
        self,
        entries: tuple[OrchestratedRequest, ...],
        invocations: tuple[OperationInvocation, ...],
        plans: tuple[BackboneForwardPlan, ...],
        result: BatchedBackboneForwardResult,
        observed_ns: int,
    ) -> None:
        results_by_plan = {item.plan_id: item for item in result.results}
        aborted = {item.digest for item in result.aborted}
        for entry, invocation, plan in zip(entries, invocations, plans, strict=True):
            generation = entry.request.request_generation
            if generation.digest in aborted:
                self._engine.abort(
                    generation,
                    reason=AbortReason.CLIENT,
                    detail="request aborted during batched leaf execution",
                    observed_ns=observed_ns,
                )
                continue
            forward_result: BackboneForwardResult = results_by_plan[plan.plan_id]
            try:
                operation_result = self.adapter.consume_leaf_result(
                    entry.request,
                    entry.managed.state,
                    invocation,
                    forward_result,
                )
                if not isinstance(operation_result, OperationResult):
                    raise OrchestratorError("adapter returned an invalid leaf result")
                self._complete_or_defer(
                    entry,
                    invocation,
                    operation_result,
                    observed_ns=observed_ns,
                )
            except Exception as exc:  # noqa: BLE001 - adapter boundary
                self._record_failure(entry, exc, observed_ns)

    def _publish_ready_terminals(self, observed_ns: int) -> tuple[TerminalEvent, ...]:
        terminals: list[TerminalEvent] = []
        for entry in self._requests.values():
            lifecycle = entry.managed.lifecycle
            if lifecycle.terminal:
                event = lifecycle.mailbox.event
                if event is not None and not entry.terminal_published:
                    self._publish_terminal(entry, event)
                    terminals.append(event)
                continue
            if lifecycle.phase in {
                RequestPhase.ABORTING,
                RequestPhase.FAILING,
                RequestPhase.QUARANTINED,
            }:
                event = self._engine.progress_terminal(
                    entry.request.request_generation, observed_ns=observed_ns
                )
                if event is not None:
                    self._publish_terminal(entry, event)
                    terminals.append(event)
                continue
            if entry.managed.cursor.status is CursorStatus.COMPLETED:
                try:
                    event = self._finalize(entry, observed_ns)
                except Exception as exc:  # noqa: BLE001 - adapter boundary
                    self._record_failure(entry, exc, observed_ns)
                    event = self._engine.progress_terminal(
                        entry.request.request_generation,
                        observed_ns=observed_ns,
                    )
                    if event is not None:
                        self._publish_terminal(entry, event)
                if event is not None:
                    terminals.append(event)
        return tuple(terminals)

    def _finalize(
        self, entry: OrchestratedRequest, observed_ns: int
    ) -> TerminalEvent | None:
        if entry.pending_final is None:
            frame = self.adapter.final_frame(
                entry.request,
                entry.managed.state,
                sequence=entry.output_sequence,
                observed_ns=observed_ns,
            )
            if (
                frame.request_generation != entry.request.request_generation
                or frame.sequence != entry.output_sequence
            ):
                raise OrchestratorError("final frame identity/sequence is invalid")
            self._acquire_frame_handles(entry, frame)
            entry.pending_final = frame
        result = entry.transport.publish(entry.pending_final)
        if result.status is PublishStatus.BACKPRESSURED:
            return None
        self._finish_frame_handoff(entry, entry.pending_final, result.status)
        entry.output_sequence += 1
        entry.pending_final = None
        event = self._engine.run_quantum(
            entry.request.request_generation, observed_ns=observed_ns
        )
        if event is None:
            raise OrchestratorError("completed cursor did not produce terminal")
        self._publish_terminal(entry, event)
        return event

    def _publish_terminal(
        self, entry: OrchestratedRequest, event: TerminalEvent
    ) -> None:
        if not entry.terminal_published:
            entry.transport.publish_terminal(event)
            entry.terminal_published = True

    @staticmethod
    def _frame_handles(frame: OutputFrame) -> tuple[TensorHandle, ...]:
        handles = list(frame.handles)
        if frame.trajectory is not None:
            handles.extend(
                handle
                for record in frame.trajectory.records
                for handle in record.handles
            )
        return tuple(handles)

    def _acquire_frame_handles(
        self, entry: OrchestratedRequest, frame: OutputFrame
    ) -> None:
        for handle in self._frame_handles(frame):
            entry.managed.lifecycle.resources.acquire(
                handle.handle_id, ResourceKind.PRODUCER_OUTPUT
            )
            self._producer_handles[handle.handle_id] = handle

    def _finish_frame_handoff(
        self,
        entry: OrchestratedRequest,
        frame: OutputFrame,
        status: PublishStatus,
    ) -> None:
        for handle in self._frame_handles(frame):
            if status is PublishStatus.DROPPED:
                entry.managed.lifecycle.resources.release(handle.handle_id)
            else:
                entry.managed.lifecycle.resources.transfer_output(handle.handle_id)
            self._producer_handles.pop(handle.handle_id, None)

    def _release_lifecycle_resource(self, record) -> CleanupOutcome:
        handle = self._producer_handles.pop(record.resource_id, None)
        if handle is not None:
            self.output_release_sink.release(handle, reason="lifecycle_cleanup")
        return CleanupOutcome.RELEASED

    def _record_failure(
        self,
        entry: OrchestratedRequest,
        error: Exception,
        observed_ns: int,
    ) -> None:
        if entry.managed.lifecycle.terminal:
            return
        logger.error(
            "diffusion request handler failed request=%s",
            entry.request.request_generation.digest,
            exc_info=(type(error), error, error.__traceback__),
        )
        if self.scheduler.abort_queued(entry.request.request_generation):
            entry.queued_invocation_id = None
            entry.queued_leaf_plan = None
        entry.managed.lifecycle.fail(
            StructuredError(
                ErrorCode.HANDLER_ERROR,
                f"{type(error).__name__}: {error}",
            ),
            observed_ns=observed_ns,
        )

    def _abort_synchronously(self, generation: RequestGeneration) -> None:
        entry = self.request(generation)
        self.scheduler.abort_queued(generation)
        entry.queued_invocation_id = None
        entry.queued_leaf_plan = None
        event = self._engine.disconnected(generation, observed_ns=monotonic_ns())
        if event is not None:
            self._publish_terminal(entry, event)

    async def _abort_executors(self, generation: RequestGeneration) -> None:
        for binding in self.bindings.values():
            await binding.executor.abort(generation)

    async def _drain_for_deadline(self, entry: OrchestratedRequest) -> None:
        """Fence admitted pre-scheduler ownership without blocking ``tick``.

        Deferred local operations may wrap a blocking allocator in
        ``asyncio.to_thread``. Cancelling its asyncio Task does not stop that
        worker, so deadline handling must await normal allocator rollback before
        request-private state can become terminal. Executor abort is included as
        a conservative fence for adapters which handed work off immediately
        before retaining their local awaitable.
        """

        await self._drain_pending_local(entry)
        await self._abort_executors(entry.request.request_generation)

    @staticmethod
    async def _drain_pending_local(entry: OrchestratedRequest) -> None:
        """Fence a deferred allocator before request-private cleanup runs."""

        task = entry.pending_local_task
        if task is None:
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # ``shield`` raises for both caller cancellation and a child which
            # cancelled itself. Propagate only the former; an already-cancelled
            # deferred operation is drained and safe to clear below.
            if not task.cancelled():
                raise
        except Exception:  # noqa: BLE001 - abort preserves the abort reason
            pass
        finally:
            if task.done():
                entry.pending_local_task = None
                entry.pending_local_invocation = None


__all__ = (
    "DeferredLocalRuntimeAdapter",
    "DiffusionOrchestrator",
    "DiffusionRuntimeAdapter",
    "ExecutionBinding",
    "LeafInvocationPlan",
    "OrchestratedRequest",
    "OrchestratorError",
)
