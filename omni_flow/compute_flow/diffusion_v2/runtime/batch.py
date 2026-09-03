# SPDX-License-Identifier: Apache-2.0
"""Stable row identities and deterministic distributed batch plans."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock

from ..identity import BatchRowKey, FrozenParams, RequestGeneration, stable_digest
from .admission import AdmissionLease, ResourceDemand


class BatchPlanError(ValueError):
    """Raised when a candidate or plan violates stable batching contracts."""


def _non_negative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BatchPlanError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class CompatibilityKey:
    """Canonical fields that must match for leaf invocations to fuse."""

    operation_kind: str
    operation_version: str
    execution_domain_digest: str
    fields: FrozenParams = field(default_factory=FrozenParams)
    _digest: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in (
            "operation_kind",
            "operation_version",
            "execution_domain_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise BatchPlanError(f"{name} must be non-empty")
        if not isinstance(self.fields, FrozenParams):
            object.__setattr__(self, "fields", FrozenParams(self.fields))
        object.__setattr__(
            self,
            "_digest",
            stable_digest(
                "diffusion-v2/batch-compatibility",
                self.operation_kind,
                self.operation_version,
                self.execution_domain_digest,
                self.fields,
            ),
        )

    @property
    def digest(self) -> str:
        return self._digest


@dataclass(frozen=True, slots=True)
class BatchRowSpec:
    row_key: BatchRowKey
    current_tokens: int
    visible_tokens: int
    padding_tokens: int = 0
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise BatchPlanError("row_key must be BatchRowKey")
        for name in ("current_tokens", "visible_tokens", "padding_tokens"):
            _non_negative(getattr(self, name), name)
        if self.visible_tokens < self.current_tokens:
            raise BatchPlanError("visible_tokens cannot be smaller than current_tokens")
        if not isinstance(self.active, bool):
            raise BatchPlanError("active must be a bool")

    @property
    def executed_current_tokens(self) -> int:
        return self.current_tokens + self.padding_tokens

    @property
    def attention_work(self) -> int:
        if not self.active:
            return 0
        return self.executed_current_tokens * self.visible_tokens


@dataclass(frozen=True, slots=True)
class InvocationCandidate:
    """One request's next compatible leaf invocation."""

    request_generation: RequestGeneration
    invocation_id: str
    compatibility: CompatibilityKey
    rows: tuple[BatchRowSpec, ...]
    demand: ResourceDemand
    collective_signature: tuple[str, ...] = ()
    chunk_index: int | None = None
    priority: int = 0
    deadline_ns: int | None = None
    enqueued_ns: int = 0
    ready_after_ns: int = 0
    output_backpressured: bool = False
    fusible: bool = True
    max_fused_requests: int = 1
    max_fused_rows: int = 1
    max_fused_tokens: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise BatchPlanError("candidate requires RequestGeneration")
        if not isinstance(self.invocation_id, str) or not self.invocation_id:
            raise BatchPlanError("invocation_id must be non-empty")
        if not isinstance(self.compatibility, CompatibilityKey):
            raise BatchPlanError("candidate requires CompatibilityKey")
        rows = tuple(self.rows)
        if not rows:
            raise BatchPlanError("candidate must contain at least one physical row")
        if len({row.row_key for row in rows}) != len(rows):
            raise BatchPlanError("candidate row keys must be unique")
        if any(
            row.row_key.request_generation != self.request_generation for row in rows
        ):
            raise BatchPlanError("every row must belong to the candidate request")
        object.__setattr__(self, "rows", rows)
        if not isinstance(self.demand, ResourceDemand):
            raise BatchPlanError("candidate demand must be ResourceDemand")
        physical_tokens = sum(row.executed_current_tokens for row in rows if row.active)
        active_rows = sum(row.active for row in rows)
        if self.demand.current_tokens != physical_tokens:
            raise BatchPlanError(
                "demand.current_tokens must equal expanded physical-row current tokens"
            )
        if self.demand.physical_rows != active_rows:
            raise BatchPlanError(
                "demand.physical_rows must equal expanded active physical rows"
            )
        minimum_attention_work = sum(row.attention_work for row in rows)
        if self.demand.attention_work < minimum_attention_work:
            raise BatchPlanError(
                "demand.attention_work cannot undercount Q x visible-K row work"
            )
        signatures = tuple(self.collective_signature)
        if not all(isinstance(item, str) and item for item in signatures):
            raise BatchPlanError("collective_signature must contain non-empty strings")
        object.__setattr__(self, "collective_signature", signatures)
        for name in ("priority", "enqueued_ns", "ready_after_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise BatchPlanError(f"{name} must be an integer")
            if name != "priority" and value < 0:
                raise BatchPlanError(f"{name} must be non-negative")
        if self.deadline_ns is not None:
            _non_negative(self.deadline_ns, "deadline_ns")
        if self.chunk_index is not None:
            _non_negative(self.chunk_index, "chunk_index")
        if not isinstance(self.output_backpressured, bool):
            raise BatchPlanError("output_backpressured must be a bool")
        if not isinstance(self.fusible, bool):
            raise BatchPlanError("fusible must be a bool")
        for name in (
            "max_fused_requests",
            "max_fused_rows",
            "max_fused_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise BatchPlanError(f"{name} must be a positive integer")
        if len(rows) > self.max_fused_rows:
            raise BatchPlanError("candidate rows exceed operation max_fused_rows")
        if self.demand.current_tokens > self.max_fused_tokens:
            raise BatchPlanError("candidate tokens exceed domain max_fused_tokens")

    @property
    def session_id(self) -> str:
        return self.request_generation.request_key.session_id

    @property
    def ready(self) -> bool:
        return not self.output_backpressured


@dataclass(frozen=True, slots=True)
class BatchPlan:
    generation: int
    compatibility: CompatibilityKey
    candidates: tuple[InvocationCandidate, ...]
    rows: tuple[BatchRowSpec, ...]
    demand: ResourceDemand
    collective_signature: tuple[str, ...]
    admission_lease: AdmissionLease
    _digest: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _non_negative(self.generation, "generation")
        if not self.candidates:
            raise BatchPlanError("batch plan requires candidates")
        if any(
            item.compatibility.digest != self.compatibility.digest
            for item in self.candidates
        ):
            raise BatchPlanError("batch candidates are not compatible")
        expected_rows = tuple(row for item in self.candidates for row in item.rows)
        if self.rows != expected_rows:
            raise BatchPlanError("batch rows must preserve candidate and row order")
        if len({row.row_key for row in self.rows}) != len(self.rows):
            raise BatchPlanError("batch plan row keys must be globally unique")
        expected_demand = ResourceDemand.combine(
            tuple(item.demand for item in self.candidates)
        )
        if self.demand != expected_demand:
            raise BatchPlanError("batch demand does not match candidates")
        if any(
            item.collective_signature != self.collective_signature
            for item in self.candidates
        ):
            raise BatchPlanError("collective signatures must match within a batch")
        if self.admission_lease.demand != self.demand:
            raise BatchPlanError("admission lease does not cover batch demand")
        if self.admission_lease.request_count != len(self.candidates):
            raise BatchPlanError("admission lease request count does not match batch")
        if len(self.candidates) > min(
            item.max_fused_requests for item in self.candidates
        ):
            raise BatchPlanError("batch exceeds candidate max_fused_requests")
        if self.demand.physical_rows > min(
            item.max_fused_rows for item in self.candidates
        ):
            raise BatchPlanError("batch exceeds candidate max_fused_rows")
        if self.demand.current_tokens > min(
            item.max_fused_tokens for item in self.candidates
        ):
            raise BatchPlanError("batch exceeds candidate max_fused_tokens")
        object.__setattr__(
            self,
            "_digest",
            stable_digest(
                "diffusion-v2/batch-plan",
                self.generation,
                self.compatibility.digest,
                tuple(item.invocation_id for item in self.candidates),
                tuple(row.row_key.digest for row in self.rows),
                self.demand,
                self.collective_signature,
                self.admission_lease.lease_id,
            ),
        )

    @property
    def digest(self) -> str:
        return self._digest


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    batch_plan_digest: str
    retained_rows: tuple[BatchRowSpec, ...]
    removed_rows: tuple[BatchRowSpec, ...]

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/batch-compaction",
            self.batch_plan_digest,
            tuple(row.row_key.digest for row in self.retained_rows),
            tuple(row.row_key.digest for row in self.removed_rows),
        )


class BatchExecutionState:
    """Rank-convergent inactive-row mask for one dispatched batch.

    An abort never changes row count while a collective is active. Executors
    consume ``active_mask`` and pad inactive rows until ``compact`` is legal at
    the next collective-safe boundary.
    """

    def __init__(self, plan: BatchPlan) -> None:
        if not isinstance(plan, BatchPlan):
            raise BatchPlanError("batch execution state requires BatchPlan")
        self.plan = plan
        self._inactive: set[BatchRowKey] = {
            row.row_key for row in plan.rows if not row.active
        }
        self._active_collective: tuple[str, ...] | None = None
        self._lock = RLock()

    @property
    def active_mask(self) -> tuple[bool, ...]:
        with self._lock:
            return tuple(row.row_key not in self._inactive for row in self.plan.rows)

    @property
    def collective_active(self) -> bool:
        with self._lock:
            return self._active_collective is not None

    def begin_collective(self, signature: tuple[str, ...]) -> None:
        signature = tuple(signature)
        if signature != self.plan.collective_signature:
            raise BatchPlanError("collective signature does not match batch plan")
        with self._lock:
            if self._active_collective is not None:
                raise BatchPlanError("another batch collective is already active")
            self._active_collective = signature

    def end_collective(self, signature: tuple[str, ...]) -> None:
        signature = tuple(signature)
        with self._lock:
            if self._active_collective != signature:
                raise BatchPlanError("collective completion signature mismatch")
            self._active_collective = None

    def mark_request_inactive(
        self, request_generation: RequestGeneration
    ) -> tuple[BatchRowKey, ...]:
        with self._lock:
            affected = tuple(
                row.row_key
                for row in self.plan.rows
                if row.row_key.request_generation == request_generation
            )
            if not affected:
                raise BatchPlanError("request is not present in batch plan")
            self._inactive.update(affected)
            return affected

    def compact(self) -> CompactionPlan:
        with self._lock:
            if self._active_collective is not None:
                raise BatchPlanError("cannot compact rows while a collective is active")
            retained = tuple(
                row for row in self.plan.rows if row.row_key not in self._inactive
            )
            removed = tuple(
                row for row in self.plan.rows if row.row_key in self._inactive
            )
            return CompactionPlan(self.plan.digest, retained, removed)


__all__ = (
    "BatchExecutionState",
    "BatchPlan",
    "BatchPlanError",
    "BatchRowSpec",
    "CompactionPlan",
    "CompatibilityKey",
    "InvocationCandidate",
)
