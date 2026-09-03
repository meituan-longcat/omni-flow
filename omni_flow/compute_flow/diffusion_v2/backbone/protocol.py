# SPDX-License-Identifier: Apache-2.0
"""Typed ABI between the diffusion runtime and one leaf executor."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from ..artifacts import ArtifactSpec, FenceRef, PagedKVViewRef
from ..components import ComponentHandle
from ..domains import BackendRef, ExecutionDomainSpec
from ..identity import BatchRowKey, FrozenParams, RequestGeneration, stable_digest
from ..program.ops import OperationSpec
from ..runtime.abort import RequestAbortToken
from ..runtime.state import ArtifactValue, artifact_specs_compatible


class BackboneContractError(ValueError):
    """Raised when a forward plan/result violates the public leaf ABI."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise BackboneContractError(f"{name} must be a non-empty token")
    return value


def _artifact_map(
    values: Sequence[ArtifactValue], name: str
) -> dict[str, ArtifactValue]:
    values = tuple(values)
    if not all(isinstance(item, ArtifactValue) for item in values):
        raise BackboneContractError(f"{name} must contain ArtifactValue")
    result = {item.spec.name: item for item in values}
    if len(result) != len(values):
        raise BackboneContractError(f"{name} contains duplicate artifact names")
    return result


def _validate_ports(
    declared: Sequence[ArtifactSpec],
    actual: Sequence[ArtifactValue],
    *,
    name: str,
) -> None:
    actual_by_name = _artifact_map(actual, name)
    declared_by_name = {item.name: item for item in declared}
    required = {item.name for item in declared if not item.optional}
    if missing := required - set(actual_by_name):
        raise BackboneContractError(f"{name} missing ports: {sorted(missing)!r}")
    if unknown := set(actual_by_name) - set(declared_by_name):
        raise BackboneContractError(f"{name} has unknown ports: {sorted(unknown)!r}")
    for port, value in actual_by_name.items():
        if not artifact_specs_compatible(declared_by_name[port], value.spec):
            raise BackboneContractError(f"{name} port {port!r} has incompatible ABI")


@dataclass(frozen=True, slots=True)
class ForwardRowPlan:
    row_key: BatchRowKey
    inputs: tuple[ArtifactValue, ...]
    kv_views: tuple[PagedKVViewRef, ...] = ()
    metadata: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise BackboneContractError("forward row requires BatchRowKey")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        _artifact_map(self.inputs, "row inputs")
        views = tuple(self.kv_views)
        if not all(isinstance(item, PagedKVViewRef) for item in views):
            raise BackboneContractError("kv_views must contain PagedKVViewRef")
        if len({item.view_id for item in views}) != len(views):
            raise BackboneContractError("kv_views contains duplicate view_id")
        object.__setattr__(self, "kv_views", views)
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))


@dataclass(frozen=True, slots=True)
class BackboneForwardPlan:
    plan_id: str
    request_generation: RequestGeneration
    operation: OperationSpec
    execution_domain_id: str
    execution_domain_digest: str
    component_handles: tuple[ComponentHandle, ...]
    rows: tuple[ForwardRowPlan, ...]
    collective_signature: tuple[str, ...] = ()
    metadata: FrozenParams = field(default_factory=FrozenParams)
    _digest: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _token(self.plan_id, "plan_id")
        if not isinstance(self.request_generation, RequestGeneration):
            raise BackboneContractError("forward plan requires RequestGeneration")
        if not isinstance(self.operation, OperationSpec):
            raise BackboneContractError("forward plan requires OperationSpec")
        _token(self.execution_domain_id, "execution_domain_id")
        if not _DIGEST_RE.fullmatch(self.execution_domain_digest):
            raise BackboneContractError("execution_domain_digest is invalid")
        if self.operation.execution_domain_id != self.execution_domain_id:
            raise BackboneContractError("operation and plan execution domains differ")
        handles = tuple(self.component_handles)
        if not all(isinstance(item, ComponentHandle) for item in handles):
            raise BackboneContractError("component_handles are invalid")
        if len({item.component_id for item in handles}) != len(handles):
            raise BackboneContractError("component_handles contain duplicate IDs")
        if set(self.operation.component_ids) != {item.component_id for item in handles}:
            raise BackboneContractError("operation component IDs do not match handles")
        object.__setattr__(self, "component_handles", handles)
        rows = tuple(self.rows)
        if not rows or not all(isinstance(item, ForwardRowPlan) for item in rows):
            raise BackboneContractError("forward plan requires rows")
        if len(rows) > self.operation.batch.max_rows:
            raise BackboneContractError("forward plan exceeds operation max_rows")
        if len({item.row_key for item in rows}) != len(rows):
            raise BackboneContractError("forward plan contains duplicate row identity")
        for row in rows:
            if row.row_key.request_generation != self.request_generation:
                raise BackboneContractError("forward row belongs to another request")
            _validate_ports(self.operation.inputs, row.inputs, name="row inputs")
        object.__setattr__(self, "rows", rows)
        signature = tuple(self.collective_signature)
        if signature != self.operation.parallel.collective_signature:
            raise BackboneContractError("collective signature does not match operation")
        object.__setattr__(self, "collective_signature", signature)
        if not isinstance(self.metadata, FrozenParams):
            object.__setattr__(self, "metadata", FrozenParams(self.metadata))
        object.__setattr__(
            self,
            "_digest",
            stable_digest(
                "diffusion-v2/backbone-forward-plan",
                self.plan_id,
                self.request_generation,
                self.operation.digest,
                self.execution_domain_digest,
                tuple(item.digest for item in self.component_handles),
                tuple(item.row_key.digest for item in self.rows),
                self.collective_signature,
                self.metadata,
            ),
        )

    @property
    def digest(self) -> str:
        return self._digest


@dataclass(frozen=True, slots=True)
class ForwardRowResult:
    row_key: BatchRowKey
    outputs: tuple[ArtifactValue, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.row_key, BatchRowKey):
            raise BackboneContractError("forward result row requires BatchRowKey")
        object.__setattr__(self, "outputs", tuple(self.outputs))
        _artifact_map(self.outputs, "row outputs")


@dataclass(frozen=True, slots=True)
class BackboneForwardResult:
    plan_id: str
    rows: tuple[ForwardRowResult, ...]
    ready_fence: FenceRef
    metrics: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.plan_id, "plan_id")
        rows = tuple(self.rows)
        if not all(isinstance(item, ForwardRowResult) for item in rows):
            raise BackboneContractError("result rows are invalid")
        if len({item.row_key for item in rows}) != len(rows):
            raise BackboneContractError("result rows contain duplicate identity")
        object.__setattr__(self, "rows", rows)
        if not isinstance(self.ready_fence, FenceRef):
            raise BackboneContractError("forward result requires ready_fence")
        if not isinstance(self.metrics, FrozenParams):
            object.__setattr__(self, "metrics", FrozenParams(self.metrics))


def validate_forward_result(
    plan: BackboneForwardPlan, result: BackboneForwardResult
) -> BackboneForwardResult:
    if result.plan_id != plan.plan_id:
        raise BackboneContractError("forward result plan_id mismatch")
    expected_rows = {item.row_key for item in plan.rows}
    if {item.row_key for item in result.rows} != expected_rows:
        raise BackboneContractError("forward result row set mismatch")
    for row in result.rows:
        _validate_ports(plan.operation.outputs, row.outputs, name="row outputs")
    return result


@dataclass(frozen=True, slots=True)
class BatchedBackboneForwardPlan:
    """A physical leaf batch containing one logical plan per request.

    Keeping the request plans separate preserves request-scoped abort and row
    identity while still allowing a backend to flatten all physical rows into
    one kernel launch.  A batch is deliberately stricter than scheduler
    compatibility: every plan must carry the exact same operation ABI,
    execution-domain binding, component handles, and collective sequence.
    """

    batch_id: str
    plans: tuple[BackboneForwardPlan, ...]
    _digest: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _token(self.batch_id, "batch_id")
        plans = tuple(self.plans)
        if not plans or not all(
            isinstance(item, BackboneForwardPlan) for item in plans
        ):
            raise BackboneContractError(
                "batched forward plan requires BackboneForwardPlan entries"
            )
        if len({item.plan_id for item in plans}) != len(plans):
            raise BackboneContractError("batched forward plan IDs must be unique")
        if len({item.request_generation.digest for item in plans}) != len(plans):
            raise BackboneContractError(
                "batched forward may contain each request generation only once"
            )
        anchor = plans[0]
        for plan in plans[1:]:
            if plan.operation.digest != anchor.operation.digest:
                raise BackboneContractError(
                    "batched forward operations must have the same ABI"
                )
            if (
                plan.execution_domain_id != anchor.execution_domain_id
                or plan.execution_domain_digest != anchor.execution_domain_digest
            ):
                raise BackboneContractError(
                    "batched forward plans must target the same execution domain"
                )
            if tuple(item.digest for item in plan.component_handles) != tuple(
                item.digest for item in anchor.component_handles
            ):
                raise BackboneContractError(
                    "batched forward plans must bind the same components"
                )
            if plan.collective_signature != anchor.collective_signature:
                raise BackboneContractError(
                    "batched forward plans must share a collective signature"
                )
        row_keys = tuple(row.row_key for plan in plans for row in plan.rows)
        if len(set(row_keys)) != len(row_keys):
            raise BackboneContractError(
                "batched forward contains duplicate physical row identities"
            )
        if len(row_keys) > anchor.operation.batch.max_rows:
            raise BackboneContractError("batched forward exceeds operation max_rows")
        object.__setattr__(self, "plans", plans)
        object.__setattr__(
            self,
            "_digest",
            stable_digest(
                "diffusion-v2/batched-backbone-forward-plan",
                self.batch_id,
                tuple(item.digest for item in self.plans),
            ),
        )

    @property
    def rows(self) -> tuple[ForwardRowPlan, ...]:
        return tuple(row for plan in self.plans for row in plan.rows)

    @property
    def digest(self) -> str:
        return self._digest


@dataclass(frozen=True, slots=True)
class BatchedBackboneForwardResult:
    """Per-request results plus request-scoped aborts from one physical batch."""

    batch_id: str
    results: tuple[BackboneForwardResult, ...]
    aborted: tuple[RequestGeneration, ...]
    ready_fence: FenceRef
    metrics: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.batch_id, "batch_id")
        results = tuple(self.results)
        aborted = tuple(self.aborted)
        if not all(isinstance(item, BackboneForwardResult) for item in results):
            raise BackboneContractError(
                "batched result contains invalid forward results"
            )
        if len({item.plan_id for item in results}) != len(results):
            raise BackboneContractError("batched result plan IDs must be unique")
        if not all(isinstance(item, RequestGeneration) for item in aborted):
            raise BackboneContractError(
                "batched result aborted entries must be RequestGeneration"
            )
        if len({item.digest for item in aborted}) != len(aborted):
            raise BackboneContractError(
                "batched result aborted request generations must be unique"
            )
        if not isinstance(self.ready_fence, FenceRef):
            raise BackboneContractError("batched result requires ready_fence")
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "aborted", aborted)
        if not isinstance(self.metrics, FrozenParams):
            object.__setattr__(self, "metrics", FrozenParams(self.metrics))


def validate_batched_forward_result(
    plan: BatchedBackboneForwardPlan,
    result: BatchedBackboneForwardResult,
) -> BatchedBackboneForwardResult:
    if result.batch_id != plan.batch_id:
        raise BackboneContractError("batched forward result batch_id mismatch")
    plans_by_id = {item.plan_id: item for item in plan.plans}
    result_ids = {item.plan_id for item in result.results}
    aborted_ids = {item.digest for item in result.aborted}
    planned_by_request = {
        item.request_generation.digest: item.plan_id for item in plan.plans
    }
    unknown_results = result_ids - set(plans_by_id)
    unknown_aborts = aborted_ids - set(planned_by_request)
    if unknown_results or unknown_aborts:
        raise BackboneContractError("batched result contains unknown request work")
    completed_request_ids = {
        plans_by_id[result_id].request_generation.digest for result_id in result_ids
    }
    if completed_request_ids.intersection(aborted_ids):
        raise BackboneContractError(
            "batched request cannot be both completed and aborted"
        )
    if completed_request_ids | aborted_ids != set(planned_by_request):
        raise BackboneContractError("batched result must resolve every planned request")
    for item in result.results:
        validate_forward_result(plans_by_id[item.plan_id], item)
    return result


class BackendHealth(str, Enum):
    NEW = "new"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class BackendStatus:
    health: BackendHealth
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.health, BackendHealth):
            object.__setattr__(self, "health", BackendHealth(self.health))
        if not isinstance(self.detail, str):
            raise BackboneContractError("backend status detail must be a string")


class BackboneExecutor(Protocol):
    @property
    def backend_ref(self) -> BackendRef: ...

    @property
    def execution_domain(self) -> ExecutionDomainSpec: ...

    async def start(self) -> None: ...

    async def execute(
        self, plan: BackboneForwardPlan, abort_token: RequestAbortToken
    ) -> BackboneForwardResult: ...

    async def execute_batch(
        self,
        plan: BatchedBackboneForwardPlan,
        abort_tokens: tuple[RequestAbortToken, ...],
    ) -> BatchedBackboneForwardResult: ...

    async def abort(self, request_generation: RequestGeneration) -> bool: ...

    async def stop(self) -> None: ...

    def status(self) -> BackendStatus: ...


__all__ = (
    "BackboneContractError",
    "BackboneExecutor",
    "BackboneForwardPlan",
    "BackboneForwardResult",
    "BackendHealth",
    "BackendStatus",
    "BatchedBackboneForwardPlan",
    "BatchedBackboneForwardResult",
    "ForwardRowPlan",
    "ForwardRowResult",
    "validate_batched_forward_result",
    "validate_forward_result",
)
