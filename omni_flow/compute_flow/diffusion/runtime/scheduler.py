# SPDX-License-Identifier: Apache-2.0
"""Compatible leaf scheduler with bounded HOL bypass and multi-budget packing."""

from __future__ import annotations

from dataclasses import dataclass

from ..identity import RequestGeneration
from .admission import (
    AdmissionController,
    ResourceDemand,
    _lease_from_wire, _demand_from_wire,
    _NATIVE_POLICY_METHODS as _ADMISSION_POLICY_METHODS,
)
from .batch import BatchPlan, InvocationCandidate
from .fairness import FairQueueState, _NATIVE_POLICY_METHODS as _FAIRNESS_POLICY_METHODS


from omni_flow_data_flow_v2_native import (
    NativeDiffusionScheduler, NativeSchedulerError as SchedulerError,
    NativeQueueFullError as QueueFullError,
    NativeDuplicateInvocationError as DuplicateInvocationError,
    NativeUnschedulableCandidateError as UnschedulableCandidateError,
    NativeSessionOrderError as SessionOrderError,
)


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    max_queue_size: int = 256
    hol_scan_limit: int = 32
    batch_wait_ns: int = 0
    initial_batch_wait_ns: int = 0

    def __post_init__(self) -> None:
        for name in (
            "max_queue_size",
            "hol_scan_limit",
            "batch_wait_ns",
            "initial_batch_wait_ns",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SchedulerError(f"{name} must be a non-negative integer")
        if self.max_queue_size == 0 or self.hol_scan_limit == 0:
            raise SchedulerError("queue size and HOL scan limit must be positive")


@dataclass(frozen=True, slots=True)
class SchedulerTick:
    plan: BatchPlan | None
    expired: tuple[InvocationCandidate, ...] = ()
    hol_skips: int = 0


@dataclass(frozen=True, slots=True)
class SchedulerMetrics:
    waiting: int
    inflight_plans: int
    dispatched_plans: int
    dispatched_requests: int
    hol_skips: int
    expired: int


class DiffusionScheduler:
    """DTO adapter for the native queue, fairness and admission owner."""

    def __init__(self, admission: AdmissionController, *,
                 config: SchedulerConfig | None = None,
                 fairness: FairQueueState | None = None) -> None:
        config = config or SchedulerConfig()
        if not isinstance(admission, AdmissionController):
            raise SchedulerError("scheduler requires AdmissionController")
        if not isinstance(config, SchedulerConfig):
            raise SchedulerError("scheduler requires SchedulerConfig")
        self.admission = admission
        self.config = config
        self.fairness = fairness or FairQueueState()
        # Startup binding must not bypass an actual Python strategy override.
        # Native scheduling accepts the built-in native policies; custom
        # resource declaration remains available through the versioned Rust hook.
        for owner, methods in (
            (admission, _ADMISSION_POLICY_METHODS),
            (self.fairness, _FAIRNESS_POLICY_METHODS),
        ):
            for name, implementation in methods:
                bound = getattr(owner, name)
                if getattr(bound, "__func__", None) is not implementation:
                    raise SchedulerError(f"{name}: native scheduler cannot ignore a Python strategy override")
        self._native = NativeDiffusionScheduler(admission._native, self.fairness._native,
            (config.max_queue_size, config.hol_scan_limit,
             config.batch_wait_ns, config.initial_batch_wait_ns),
            BatchPlan, _lease_from_wire, _demand_from_wire)

    @property
    def waiting(self) -> tuple[InvocationCandidate, ...]:
        return tuple(self._native.waiting)

    @property
    def metrics(self) -> SchedulerMetrics:
        return SchedulerMetrics(*self._native.metrics)

    def submit(self, candidate: InvocationCandidate) -> None:
        if not isinstance(candidate, InvocationCandidate):
            raise SchedulerError("submit requires InvocationCandidate")
        self._native.submit(candidate)

    def abort_queued(self, request_generation: RequestGeneration) -> tuple[InvocationCandidate, ...]:
        return tuple(self._native.abort_queued(request_generation.digest))

    def schedule(self, *, now_ns: int) -> SchedulerTick:
        if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
            raise SchedulerError("now_ns must be a non-negative integer")
        plan, expired, skips = self._native.schedule(now_ns)
        return SchedulerTick(plan, tuple(expired), skips)

    def complete(self, plan_digest: str, *, actual: ResourceDemand | None = None) -> BatchPlan:
        return self._native.complete(plan_digest, actual)


__all__ = (
    "DiffusionScheduler",
    "DuplicateInvocationError",
    "QueueFullError",
    "SchedulerConfig",
    "SchedulerError",
    "SchedulerMetrics",
    "SchedulerTick",
    "SessionOrderError",
    "UnschedulableCandidateError",
)
