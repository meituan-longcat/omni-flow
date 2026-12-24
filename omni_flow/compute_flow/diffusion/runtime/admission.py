# SPDX-License-Identifier: Apache-2.0
"""Process-local multi-resource admission for diffusion V2 scheduler ticks.

The controller is deliberately independent from GlobalParameter allocation.
It grants bounded process-local permits; the authoritative page allocation and
ownership transaction remains with the existing memory manager.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import omni_flow_data_flow_v2_native as _native

from ..config import RuntimeConfig


AdmissionError = _native.NativeAdmissionError
AdmissionPoisonedError = _native.NativeAdmissionPoisonedError


def _non_negative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AdmissionError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class ResourceDemand:
    """Estimated resources for one request leaf invocation.

    ``current_tokens`` is the sum over expanded physical rows. It counts only
    positions producing query activations in this tick. Cached prefix and
    committed chunk history are excluded, while their page residency and
    visible-key cost are represented independently.
    """

    current_tokens: int
    physical_rows: int
    shared_page_ids: tuple[str, ...] = ()
    private_kv_pages: int = 0
    cow_kv_pages: int = 0
    attention_work: int = 0
    latent_bytes: int = 0
    cache_bytes: int = 0
    workspace_bytes: int = 0
    output_bytes: int = 0
    materializations: int = 0
    estimator: str = "static"
    uncertainty_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
            "current_tokens",
            "physical_rows",
            "private_kv_pages",
            "cow_kv_pages",
            "attention_work",
            "latent_bytes",
            "cache_bytes",
            "workspace_bytes",
            "output_bytes",
            "materializations",
            "uncertainty_bytes",
        ):
            _non_negative(getattr(self, name), name)
        if self.current_tokens and not self.physical_rows:
            raise AdmissionError("current_tokens require at least one physical row")
        pages = tuple(self.shared_page_ids)
        if not all(isinstance(page_id, str) and page_id for page_id in pages):
            raise AdmissionError("shared_page_ids must contain non-empty strings")
        if len(set(pages)) != len(pages):
            raise AdmissionError("shared_page_ids must be unique within a demand")
        object.__setattr__(self, "shared_page_ids", tuple(sorted(pages)))
        if not isinstance(self.estimator, str) or not self.estimator:
            raise AdmissionError("estimator must be non-empty")

    @property
    def total_kv_pages(self) -> int:
        return _native.resource_demand_totals(_demand_wire(self))[0]

    @property
    def protected_device_bytes(self) -> int:
        return _native.resource_demand_totals(_demand_wire(self))[1]

    @classmethod
    def combine(cls, demands: tuple[ResourceDemand, ...]) -> ResourceDemand:
        return _demand_from_wire(_native.combine_resource_demands(
            [_demand_wire(item) for item in demands], False))


@dataclass(frozen=True, slots=True)
class RankResourceEstimate:
    rank: int
    demand: ResourceDemand

    def __post_init__(self) -> None:
        _non_negative(self.rank, "rank")
        if not isinstance(self.demand, ResourceDemand):
            raise AdmissionError("rank estimate requires ResourceDemand")


@dataclass(frozen=True, slots=True)
class DistributedResourceEstimate:
    """Rank-converged capacity envelope for TP/SP/CFG planning.

    Scalars use the largest local demand instead of summing replicated work.
    Shared semantic page IDs are unioned conservatively so every rank can use
    the same deterministic envelope. The logical sum remains a metric only.
    """

    estimates: tuple[RankResourceEstimate, ...]

    def __post_init__(self) -> None:
        estimates = tuple(self.estimates)
        if not estimates:
            raise AdmissionError("distributed estimate requires at least one rank")
        if not all(isinstance(item, RankResourceEstimate) for item in estimates):
            raise AdmissionError("estimates must contain RankResourceEstimate")
        if len({item.rank for item in estimates}) != len(estimates):
            raise AdmissionError("distributed estimate ranks must be unique")
        object.__setattr__(
            self, "estimates", tuple(sorted(estimates, key=lambda item: item.rank))
        )

    @property
    def global_logical_tokens(self) -> int:
        return sum(item.demand.current_tokens for item in self.estimates)

    @property
    def capacity_demand(self) -> ResourceDemand:
        return _demand_from_wire(_native.combine_resource_demands(
            [_demand_wire(item.demand) for item in self.estimates], True))


@dataclass(frozen=True, slots=True)
class AdmissionBudget:
    max_running_requests: int
    max_total_tokens: int
    max_request_batch_size: int = 0
    max_model_batch_rows: int = 0
    max_attention_work: int = 0
    max_batched_kv_pages: int = 0
    max_private_pages_per_request: int = 0
    max_latent_bytes: int = 0
    max_cache_bytes: int = 0
    max_workspace_bytes: int = 0
    max_output_bytes: int = 0
    max_inflight_materializations: int = 1

    def __post_init__(self) -> None:
        for name in (
            "max_running_requests",
            "max_total_tokens",
            "max_request_batch_size",
            "max_model_batch_rows",
            "max_attention_work",
            "max_batched_kv_pages",
            "max_private_pages_per_request",
            "max_latent_bytes",
            "max_cache_bytes",
            "max_workspace_bytes",
            "max_output_bytes",
            "max_inflight_materializations",
        ):
            _non_negative(getattr(self, name), name)
        if self.max_running_requests == 0 or self.max_total_tokens == 0:
            raise AdmissionError(
                "max_running_requests and max_total_tokens must be positive"
            )
        if self.max_inflight_materializations == 0:
            raise AdmissionError("max_inflight_materializations must be positive")

    @classmethod
    def from_runtime_config(cls, config: RuntimeConfig) -> AdmissionBudget:
        if not isinstance(config, RuntimeConfig):
            raise AdmissionError("admission budget requires RuntimeConfig")
        return cls(
            max_running_requests=config.max_running_requests,
            max_total_tokens=config.max_total_tokens,
            max_request_batch_size=config.max_batch_size,
            max_model_batch_rows=config.max_model_batch_rows,
            max_attention_work=config.max_attention_work,
            max_batched_kv_pages=config.max_batched_kv_pages,
            max_private_pages_per_request=config.max_private_pages_per_request,
            max_latent_bytes=config.max_latent_bytes,
            max_cache_bytes=config.max_cache_bytes,
            max_workspace_bytes=config.max_workspace_bytes,
            max_output_bytes=config.max_output_bytes,
            max_inflight_materializations=config.max_inflight_materializations,
        )


@dataclass(frozen=True, slots=True)
class AdmissionViolation:
    resource: str
    requested: int
    limit: int


def check_budget(
    budget: AdmissionBudget,
    demand: ResourceDemand,
    *,
    request_count: int,
    running_request_count: int | None = None,
    per_request_demands: tuple[ResourceDemand, ...] = (),
    require_private_breakdown: bool = True,
) -> tuple[AdmissionViolation, ...]:
    """Return every violated hard cap; zero-valued optional caps are disabled."""

    _non_negative(request_count, "request_count")
    if running_request_count is None:
        running_request_count = request_count
    _non_negative(running_request_count, "running_request_count")
    return tuple(AdmissionViolation(*item) for item in _native.check_admission_budget(
        _budget_wire(budget), _demand_wire(demand), request_count,
        running_request_count, [_demand_wire(item) for item in per_request_demands],
        require_private_breakdown))


class LeaseStatus(str, Enum):
    ACTIVE = "active"
    RELEASED = "released"


@dataclass(frozen=True, slots=True)
class AdmissionLease:
    lease_id: str
    generation: int
    request_count: int
    demand: ResourceDemand
    per_request_demands: tuple[ResourceDemand, ...] = ()
    status: LeaseStatus = LeaseStatus.ACTIVE

    def __post_init__(self) -> None:
        if not isinstance(self.lease_id, str) or not self.lease_id:
            raise AdmissionError("lease_id must be non-empty")
        _non_negative(self.generation, "generation")
        _non_negative(self.request_count, "request_count")
        if not isinstance(self.demand, ResourceDemand):
            raise AdmissionError("lease demand must be ResourceDemand")
        demands = tuple(self.per_request_demands)
        if demands and len(demands) != self.request_count:
            raise AdmissionError("lease per_request_demands must match request_count")
        if not all(isinstance(item, ResourceDemand) for item in demands):
            raise AdmissionError(
                "lease per_request_demands must contain ResourceDemand"
            )
        object.__setattr__(self, "per_request_demands", demands)
        if not isinstance(self.status, LeaseStatus):
            object.__setattr__(self, "status", LeaseStatus(self.status))


_DEMAND_FIELDS = (
    "current_tokens", "physical_rows", "private_kv_pages", "cow_kv_pages",
    "attention_work", "latent_bytes", "cache_bytes", "workspace_bytes",
    "output_bytes", "materializations", "uncertainty_bytes",
)
_BUDGET_FIELDS = (
    "max_running_requests", "max_total_tokens", "max_request_batch_size",
    "max_model_batch_rows", "max_attention_work", "max_batched_kv_pages",
    "max_private_pages_per_request", "max_latent_bytes", "max_cache_bytes",
    "max_workspace_bytes", "max_output_bytes", "max_inflight_materializations",
)


def _demand_wire(value):
    if not isinstance(value, ResourceDemand):
        raise AdmissionError("resource estimate requires ResourceDemand")
    return (tuple(getattr(value, field) for field in _DEMAND_FIELDS),
            value.shared_page_ids, value.estimator, f"{type(value).__module__}.{type(value).__qualname__}")


def _demand_from_wire(value):
    numbers, pages, estimator, _identity_type = value
    return ResourceDemand(*numbers[:2], tuple(pages), *numbers[2:10], estimator, numbers[10])


def _budget_wire(value):
    if not isinstance(value, AdmissionBudget):
        raise AdmissionError("controller requires AdmissionBudget")
    return tuple(getattr(value, field) for field in _BUDGET_FIELDS)


def _lease_from_wire(value):
    identity, generation, count, demand, individual, released = value
    return AdmissionLease(identity, generation, count, _demand_from_wire(demand),
        tuple(_demand_from_wire(item) for item in individual),
        LeaseStatus.RELEASED if released else LeaseStatus.ACTIVE)


class AdmissionController:
    """Thin DTO facade over the single native permit and estimator owner."""

    def __init__(self, budget: AdmissionBudget) -> None:
        self._native = _native.NativeAdmissionController(_budget_wire(budget))

    @property
    def budget(self) -> AdmissionBudget:
        return AdmissionBudget(*self._native.budget)

    @property
    def poison_reason(self) -> str | None:
        return self._native.poison_reason

    @property
    def active_leases(self) -> tuple[AdmissionLease, ...]:
        return tuple(_lease_from_wire(item) for item in self._native.active_leases)

    @property
    def active_demand(self) -> ResourceDemand:
        return _demand_from_wire(self._native.active_demand)

    def check(self, demand, *, request_count, per_request_demands=()):
        _non_negative(request_count, "request_count")
        return tuple(AdmissionViolation(*item) for item in self._native.check(
            _demand_wire(demand), request_count,
            [_demand_wire(item) for item in per_request_demands]))

    def acquire(self, demand, *, request_count, per_request_demands=()):
        _non_negative(request_count, "request_count")
        return _lease_from_wire(self._native.acquire(_demand_wire(demand), request_count,
            [_demand_wire(item) for item in per_request_demands]))

    def release(self, lease_id):
        return _lease_from_wire(self._native.release(lease_id))

    def report_actual(self, lease_id, actual):
        return tuple(AdmissionViolation(*item) for item in
            self._native.report_actual(lease_id, _demand_wire(actual)))


# Capture the supported implementation when defined. Comparing against the
# mutable class at scheduler startup would silently accept a class monkeypatch.
_NATIVE_POLICY_METHODS = tuple(
    (name, getattr(AdmissionController, name))
    for name in ("check", "acquire", "release", "report_actual")
)


__all__ = (
    "AdmissionBudget",
    "AdmissionController",
    "AdmissionError",
    "AdmissionLease",
    "AdmissionPoisonedError",
    "AdmissionViolation",
    "DistributedResourceEstimate",
    "LeaseStatus",
    "RankResourceEstimate",
    "ResourceDemand",
    "check_budget",
)
