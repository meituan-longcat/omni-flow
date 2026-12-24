# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral request orchestration for compiled diffusion programs."""

from __future__ import annotations

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from time import monotonic_ns, perf_counter
from typing import Protocol
from omni_flow_data_flow_v2_native import NativeOwnedValues, NativeWorkGroup, NativeCompletionPort
from omni_flow_data_flow_v2_native import (
    has_pending_local_work,
    stream_has_live_peer,
    stream_should_handoff,
)
from omni_flow_data_flow_v2_native import validate_orchestrator_capacity, validate_domain_inflight
from omni_flow_data_flow_v2_native import validate_program_bindings
from omni_flow_data_flow_v2_native import NativeLifecycleError
from omni_flow_data_flow_v2_native import NativeOrchestrationError
from omni_flow_data_flow_v2_native import apply_forward_batch_results, progress_orchestrator_terminals
from omni_flow_data_flow_v2_native import (
    prepare_orchestrator_tick, expire_orchestrator_requests_async,
    begin_orchestrator_dispatch, finish_orchestrator_dispatch,
    orchestrator_all_terminal, NativeOrchestratorService, rollback_orchestrator_dispatch,
    orchestrator_work_wait, remove_orchestrator_request, NativeOutputResourceReleaser,
)
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.hook_adapters import require_async_override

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
from ..events import StructuredError, TerminalEvent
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
from ..runtime.engine import ManagedRequest
from ..runtime.lifecycle import (
    CleanupOutcome, CompletionUnknownError, LifecycleInvariantError, ResourceRecord,
)
from ..runtime.output import OutputFrame, OutputStreamBuffer
from ..runtime.scheduler import DiffusionScheduler
from ..runtime.state import DiffusionRequestState
from ..transport import OutputReleaseSink, OutputTransport


logger = logging.getLogger(__name__)


from omni_flow.compute_flow.defaults import (
    DIFFUSION_INGRESS_COOPERATIVE_WINDOW_S as _INGRESS_COOPERATIVE_WINDOW_SECONDS,
)
_EMPTY_RESOURCE_METADATA = FrozenParams()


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

    async def execute_local_async(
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


# Request-local progression and receipt retention are owned by Rust.
from omni_flow_data_flow_v2_native import NativeOrchestratedRequest as OrchestratedRequest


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
            "execute_local_async",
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
        self._requests = NativeOwnedValues()
        self._empty_handlers = OperationHandlerRegistry({})
        self._service = NativeOrchestratorService()
        from omni_flow.utils.native_runtime.gates import KeyedGate
        import omni_flow_data_flow_v2_native as native
        self._tick_gate = KeyedGate(native)
        self._work_changed = NativeWorkGroup()
        self._profile = os.environ.get("OMNI_FLOW_DIFFUSION_ORCHESTRATOR_PROFILE") == "1"
        self._submit_epoch = 0
        self._last_tick_submit_epoch = 0
        self.completed_batch_count = 0

    @property
    def request_count(self) -> int:
        return len(self._requests)

    def request(self, generation: RequestGeneration) -> OrchestratedRequest:
        try:
            return self._requests[generation.digest]
        except KeyError as exc:
            raise OrchestratorError("request generation is not registered") from exc

    @property
    def _started(self) -> bool:
        return self._service.started

    @property
    def _closed(self) -> bool:
        return self._service.closed

    async def start(self) -> None:
        try:
            task = self._service.begin_start(
                self._work_changed, self.bindings, asyncio.get_running_loop())
            if task is not None:
                try:
                    await call_native(task.join_async, NativeCompletionPort)
                finally:
                    self._service.finish_start()
            self._service.ensure_open()
        except NativeOrchestrationError as error:
            raise OrchestratorError(str(error)) from error

    async def submit(self, request: DiffusionRequest) -> RequestGeneration:
        await self.start()
        if not isinstance(request, DiffusionRequest):
            raise OrchestratorError("submit requires DiffusionRequest")
        self.adapter.validate_request(request)
        generation = request.request_generation
        if generation.digest in self._requests:
            raise OrchestratorError("request generation is already registered")
        try:
            validate_orchestrator_capacity(self._requests, self.max_inflight_requests)
        except NativeOrchestrationError as exc:
            raise OrchestratorError(str(exc)) from exc
        program = self.adapter.resolve_program(request)
        if not isinstance(program, BoundProgram):
            raise OrchestratorError("adapter resolve_program must return BoundProgram")
        self._validate_program_bindings(program)
        self._validate_domain_inflight(program)
        state = self.adapter.create_state(request, program)
        if state.request_generation != generation:
            raise OrchestratorError("adapter state belongs to another request")
        managed = ManagedRequest.create(
            bound_program=program,
            handlers=self._empty_handlers,
            state=state,
            deadline_ns=request.deadline_ns,
        )
        resources = managed.lifecycle.resources
        release = self._release_lifecycle_resource
        business_release = None if getattr(release, "__func__", None) is (
            DiffusionOrchestrator._release_lifecycle_resource
        ) else (release, resources)
        managed.releaser = NativeOutputResourceReleaser(
            resources._native, self.output_release_sink, CleanupOutcome.RELEASED,
            business_release,
        )
        buffer = OutputStreamBuffer(
            generation,
            max_frames=self.max_output_frames,
            max_bytes=self.max_output_bytes,
            terminal_mailbox=managed.lifecycle.mailbox,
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
        if _compute_obs.enabled():
            entry.observation_links = _compute_obs.capture(generation.request_key)
        self._requests[generation.digest] = entry
        self._submit_epoch += 1
        self._work_changed.set()
        return generation

    def _validate_program_bindings(self, program: BoundProgram) -> None:
        try:
            validate_program_bindings(program, self.bindings)
        except NativeOrchestrationError as exc:
            raise OrchestratorError(str(exc)) from exc

    def _validate_domain_inflight(self, program: BoundProgram) -> None:
        try:
            validate_domain_inflight(self._requests, program)
        except NativeOrchestrationError as exc:
            raise OrchestratorError(str(exc)) from exc

    async def tick(self) -> tuple[TerminalEvent, ...]:
        await self.start()
        async with self._tick_gate.exclusive_async("tick"):
            profile = self._profile
            profile_started = perf_counter() if profile else 0.0
            now = monotonic_ns()
            binding_failure = None
            local_sync = None
            try:
                async_local = require_async_override(self.adapter, "execute_local")
                callbacks = (async_local,
                             self.adapter.plan_leaf, self.adapter.output_frames)
                sync_candidate = getattr(self.adapter, "execute_local_sync", None)
                if callable(sync_candidate):
                    local_sync = sync_candidate
            except Exception as error:
                callbacks = (None, None, None)
                binding_failure = error
            failures, timings, pending = prepare_orchestrator_tick(
                self._requests, self.max_active_requests, now, self.bindings,
                self.scheduler._native, self._work_changed, asyncio.get_running_loop(),
                callbacks,
                (OperationResult, CompatibilityKey, InvocationCandidate),
                _EMPTY_RESOURCE_METADATA,
                (ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
                profile, (_compute_obs.await_observed, _compute_obs.scope)
                if _compute_obs.enabled() else (None, None),
                binding_failure,
                local_sync,
            )
            for entry, error in failures:
                self._log_failure(entry, error)
            self._log_prepare_timings(timings)
            # This is a fairness yield, never a synchronous resource wait.
            if pending:
                await asyncio.sleep(0)
            prepared_at = perf_counter() if profile else 0.0
            tick = self.scheduler.schedule(now_ns=now)
            scheduled_at = perf_counter() if profile else 0.0
            if tick.expired:
                try:
                    await call_native(
                        expire_orchestrator_requests_async, NativeCompletionPort,
                        entries=self._requests, expired=tick.expired, bindings=self.bindings,
                        group=self._work_changed, now=now,
                        terminal_types=(ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
                    )
                except BaseException:
                    if tick.plan is not None:
                        rollback_orchestrator_dispatch(self._requests, tick.plan, self.scheduler._native)
                    raise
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
            dispatch, failures = begin_orchestrator_dispatch(
                self._requests, batch_plan, self.bindings, self.scheduler._native,
                monotonic_ns(), BackboneForwardPlan, BatchedBackboneForwardPlan,
            )
            for entry, error in failures:
                self._log_failure(entry, error)
            if dispatch is None:
                terminals.extend(self._publish_ready_terminals(monotonic_ns()))
                return tuple(terminals)
            selected, invocations, physical_batch, executor, abort_tokens = dispatch
            forward_plans = physical_batch.plans
            planned_at = perf_counter() if profile else 0.0
            observation = None
            observation_entered = False
            failure = None
            try:
                if _compute_obs.enabled():
                    observation = _compute_obs.scope(
                        _compute_obs.merge(entry.observation_links for entry in selected),
                        "diffusion/backbone_batch",
                    )
                    observation.__enter__()
                    observation_entered = True
                result = await executor.execute_batch(physical_batch, abort_tokens)
                executed_at = perf_counter() if profile else 0.0
            except Exception as exc:  # noqa: BLE001 - business boundary
                executed_at = perf_counter() if profile else 0.0
                failure = exc
                result = None
            finally:
                try:
                    if observation_entered:
                        observation.__exit__(None, None, None)
                except Exception as exc:
                    if failure is None:
                        failure = exc
                        result = None
                finally:
                    failures = finish_orchestrator_dispatch(
                        selected, physical_batch.batch_id, batch_plan.digest,
                        self.scheduler._native, monotonic_ns(), failure,
                    )
                    for entry, error in failures:
                        self._log_failure(entry, error)
            if result is not None:
                self._apply_batch_result(
                    selected, invocations, forward_plans, result, monotonic_ns()
                )
                self.completed_batch_count += 1
            applied_at = perf_counter() if profile else 0.0
            terminals.extend(self._publish_ready_terminals(monotonic_ns()))
            self._last_tick_submit_epoch = self._submit_epoch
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
            if orchestrator_all_terminal(self._requests):
                return tuple(terminals)
            if not observed and not self.scheduler.metrics.waiting:
                revision = self._work_changed.revision
                if has_pending_local_work(self._requests):
                    await call_native(
                        self._work_changed.wait_change_async,
                        NativeCompletionPort,
                        revision=revision,
                        timeout=max(self.cooperative_window_seconds, 0.05),
                    )
                    continue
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
        profile = self._profile
        profile_started = perf_counter() if profile else 0.0
        sleep_seconds = 0.0
        tick_seconds = 0.0
        poll_seconds = 0.0
        tick_count = 0
        frame_count = 0
        can_batch_peers = self.scheduler.admission.budget.max_request_batch_size != 1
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
                phase_started = perf_counter() if profile else 0.0
                await self._wait_for_pending_local_work(entry)
                has_live_peer = stream_has_live_peer(self._requests, generation.digest)
                has_unbatched_peer = (
                    self.scheduler.metrics.waiting > 0
                    or self._submit_epoch != self._last_tick_submit_epoch
                    or has_pending_local_work(self._requests)
                )
                await asyncio.sleep(
                    self.cooperative_window_seconds
                    if (has_live_peer and can_batch_peers and has_unbatched_peer)
                    else 0
                )
                if profile:
                    sleep_seconds += perf_counter() - phase_started
                # Low-latency resident models can advance several singleton
                # denoise leaves before returning through the async-generator
                # stack.  Stop as soon as a peer exists (so the scheduler can
                # form a physical batch), an output frame needs handoff, or the
                # request becomes terminal.  The default burst of one preserves
                # the historical preview/cancellation cadence for every model.
                for _ in range(self.max_singleton_step_burst):
                    phase_started = perf_counter() if profile else 0.0
                    await self.tick()
                    if profile:
                        tick_seconds += perf_counter() - phase_started
                    tick_count += 1
                    if stream_should_handoff(entry, self._requests, generation.digest):
                        break
                while True:
                    phase_started = perf_counter() if profile else 0.0
                    frame = entry.transport.take_for_projection()
                    if frame is None:
                        if profile:
                            poll_seconds += perf_counter() - phase_started
                        break
                    frame_count += 1
                    # Finish this local window before yielding: consumer
                    # backpressure belongs to total stream time, not polling.
                    if profile:
                        poll_seconds += perf_counter() - phase_started
                    yield frame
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
            # Shared batches may have produced peer frames while this consumer
            # was suspended. Drain them through the original release ledger,
            # after the same physical fence used by shutdown.
            entry.transport.drain_outputs()

    async def _wait_for_pending_local_work(self, target: OrchestratedRequest) -> None:
        """Wait on existing owners when no request has runnable local work.

        A new submission wakes this waiter even if it has no stream consumer
        yet. Waiting never cancels an allocator or a physical drain; tick/abort
        remain their sole lifecycle owners.
        """
        pending = orchestrator_work_wait(
            target, self._requests, self._work_changed, monotonic_ns())
        if pending is not None:
            revision, timeout = pending
            await call_native(self._work_changed.wait_change_async, NativeCompletionPort,
                              revision=revision, timeout=timeout)

    async def abort(
        self,
        generation: RequestGeneration,
        *,
        reason: AbortReason = AbortReason.CLIENT,
    ) -> TerminalEvent | None:
        entry = self.request(generation)
        try:
            return await call_native(
                entry.abort_async, NativeCompletionPort, group=self._work_changed,
                scheduler=self.scheduler._native,
                bindings=self.bindings, callback_generation=generation,
                reason=AbortReason(reason).value,
                terminal_types=(ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError))
        except NativeLifecycleError as error:
            raise LifecycleInvariantError(str(error)) from error

    def poll(self, generation: RequestGeneration) -> OutputFrame | None:
        return self.request(generation).transport.poll()

    def acknowledge(self, generation: RequestGeneration, frame_id: str) -> OutputFrame:
        return self.request(generation).transport.acknowledge(frame_id)

    def terminal(self, generation: RequestGeneration) -> TerminalEvent | None:
        return self.request(generation).managed.lifecycle.mailbox.event

    def remove(self, generation: RequestGeneration) -> TerminalEvent:
        try:
            return remove_orchestrator_request(
                self._requests, generation.digest, self._work_changed)
        except NativeOrchestrationError as error:
            raise OrchestratorError(str(error)) from error

    async def close(self) -> None:
        self._work_changed.ensure_external_close()
        import omni_flow_data_flow_v2_native as native
        task = self._service.begin_close(
            self._work_changed, self._requests, self.bindings,
            self.abort, AbortReason.SHUTDOWN,
            (native.NativeRpcUnconfirmed, native.NativeQuarantined),
            (native.NativeCancelled, native.NativeOperationFailed),
            asyncio.get_running_loop(),
        )
        try:
            if task is not None:
                await call_native(task.join_async, NativeCompletionPort)
                self._service.finish_close(task, True)
        finally:
            if task is not None:
                self._service.finish_close(task, False)
            if self._closed:
                await call_native(self._work_changed.close_async, NativeCompletionPort)

    @staticmethod
    def _log_prepare_timings(timings) -> None:
        for operation, action, native_ms, projection_ms, settle_ms, total_ms in timings:
            logger.info(
                "[orchestrator.prepare_profile] op=%s kind=%s "
                "native_candidate_ms=%.3f business_projection_ms=%.3f "
                "native_settle_ms=%.3f total_ms=%.3f",
                operation, action, native_ms, projection_ms, settle_ms, total_ms,
            )

    def _apply_batch_result(
        self,
        entries: tuple[OrchestratedRequest, ...],
        invocations: tuple[OperationInvocation, ...],
        plans: tuple[BackboneForwardPlan, ...],
        result: BatchedBackboneForwardResult,
        observed_ns: int,
    ) -> None:
        failures = apply_forward_batch_results(
            entries, invocations, plans, result, observed_ns,
            self.adapter.consume_leaf_result, self.adapter.output_frames,
            OperationResult, _EMPTY_RESOURCE_METADATA, self.scheduler._native,
            (ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
        )
        for entry, error in failures:
            self._log_failure(entry, error)

    def _publish_ready_terminals(self, observed_ns: int) -> tuple[TerminalEvent, ...]:
        events, failures = progress_orchestrator_terminals(
            self._requests, observed_ns, self.adapter.final_frame,
            _EMPTY_RESOURCE_METADATA, self.scheduler._native, self._work_changed,
            (ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
        )
        for entry, error in failures:
            self._log_failure(entry, error)
        return tuple(events)

    def _release_lifecycle_resource(self, resources, record) -> CleanupOutcome:
        handle = resources.retained(record.resource_id)
        if handle is not None:
            self.output_release_sink.release(handle, reason="lifecycle_cleanup")
        return CleanupOutcome.RELEASED

    def _log_failure(self, entry: OrchestratedRequest, error: Exception) -> None:
        logger.error(
            "diffusion request handler failed request=%s",
            entry.request.request_generation.digest,
            exc_info=(type(error), error, error.__traceback__),
        )
        # A completed local/leaf operation no longer owns borrowed input views.
        # Diagnostic handlers may retain the exception after request removal;
        # retain stack locations without retaining finished computation frames.
        # Running frames are left intact; actual IO owners remain in leases.
        import traceback
        traceback.clear_frames(error.__traceback__)

    def _abort_synchronously(self, generation: RequestGeneration) -> None:
        self.request(generation).disconnect_local(
            monotonic_ns(), self.scheduler._native, self._work_changed,
            (ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
        )

__all__ = (
    "DiffusionOrchestrator",
    "DiffusionRuntimeAdapter",
    "ExecutionBinding",
    "LeafInvocationPlan",
    "OrchestratedRequest",
    "OrchestratorError",
)
