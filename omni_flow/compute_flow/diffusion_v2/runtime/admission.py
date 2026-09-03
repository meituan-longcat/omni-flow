# SPDX-License-Identifier: Apache-2.0
"""Process-local multi-resource admission for diffusion V2 scheduler ticks.

The controller is deliberately independent from GlobalParameter allocation.
It grants bounded process-local permits; the authoritative page allocation and
ownership transaction remains with the existing memory manager.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import RLock

from ..config import RuntimeConfig
from ..identity import stable_digest


class AdmissionError(RuntimeError):
    """Raised when admission state or a resource estimate is invalid."""


class AdmissionPoisonedError(AdmissionError):
    """Raised after an estimator or resource completion becomes untrustworthy."""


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
        return len(self.shared_page_ids) + self.private_kv_pages + self.cow_kv_pages

    @property
    def protected_device_bytes(self) -> int:
        return (
            self.latent_bytes
            + self.cache_bytes
            + self.workspace_bytes
            + self.output_bytes
            + self.uncertainty_bytes
        )

    @classmethod
    def combine(cls, demands: tuple[ResourceDemand, ...]) -> ResourceDemand:
        if not demands:
            return cls(0, 0, estimator="empty")
        shared_pages = tuple(
            sorted({page for demand in demands for page in demand.shared_page_ids})
        )
        return cls(
            current_tokens=sum(item.current_tokens for item in demands),
            physical_rows=sum(item.physical_rows for item in demands),
            shared_page_ids=shared_pages,
            private_kv_pages=sum(item.private_kv_pages for item in demands),
            cow_kv_pages=sum(item.cow_kv_pages for item in demands),
            attention_work=sum(item.attention_work for item in demands),
            latent_bytes=sum(item.latent_bytes for item in demands),
            cache_bytes=sum(item.cache_bytes for item in demands),
            workspace_bytes=sum(item.workspace_bytes for item in demands),
            output_bytes=sum(item.output_bytes for item in demands),
            materializations=sum(item.materializations for item in demands),
            estimator="combined",
            uncertainty_bytes=sum(item.uncertainty_bytes for item in demands),
        )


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
        demands = tuple(item.demand for item in self.estimates)
        shared_pages = tuple(
            sorted({page for demand in demands for page in demand.shared_page_ids})
        )

        def maximum(name: str) -> int:
            return max(getattr(item, name) for item in demands)

        return ResourceDemand(
            current_tokens=maximum("current_tokens"),
            physical_rows=maximum("physical_rows"),
            shared_page_ids=shared_pages,
            private_kv_pages=maximum("private_kv_pages"),
            cow_kv_pages=maximum("cow_kv_pages"),
            attention_work=maximum("attention_work"),
            latent_bytes=maximum("latent_bytes"),
            cache_bytes=maximum("cache_bytes"),
            workspace_bytes=maximum("workspace_bytes"),
            output_bytes=maximum("output_bytes"),
            materializations=maximum("materializations"),
            estimator="distributed_capacity_envelope",
            uncertainty_bytes=maximum("uncertainty_bytes"),
        )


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
    if per_request_demands and len(per_request_demands) != request_count:
        raise AdmissionError("per_request_demands must match request_count")
    if (
        budget.max_private_pages_per_request
        and request_count
        and demand.private_kv_pages + demand.cow_kv_pages
        and not per_request_demands
        and require_private_breakdown
    ):
        raise AdmissionError("private page admission requires per_request_demands")
    checks = (
        (
            "running_requests",
            running_request_count,
            budget.max_running_requests,
        ),
        ("request_batch_size", request_count, budget.max_request_batch_size),
        ("total_tokens", demand.current_tokens, budget.max_total_tokens),
        ("model_batch_rows", demand.physical_rows, budget.max_model_batch_rows),
        ("attention_work", demand.attention_work, budget.max_attention_work),
        ("batched_kv_pages", demand.total_kv_pages, budget.max_batched_kv_pages),
        ("latent_bytes", demand.latent_bytes, budget.max_latent_bytes),
        ("cache_bytes", demand.cache_bytes, budget.max_cache_bytes),
        (
            "workspace_bytes",
            demand.workspace_bytes + demand.uncertainty_bytes,
            budget.max_workspace_bytes,
        ),
        ("output_bytes", demand.output_bytes, budget.max_output_bytes),
        (
            "inflight_materializations",
            demand.materializations,
            budget.max_inflight_materializations,
        ),
    )
    violations = [
        AdmissionViolation(name, requested, limit)
        for name, requested, limit in checks
        if limit and requested > limit
    ]
    if budget.max_private_pages_per_request:
        for index, item in enumerate(per_request_demands):
            private_pages = item.private_kv_pages + item.cow_kv_pages
            if private_pages > budget.max_private_pages_per_request:
                violations.append(
                    AdmissionViolation(
                        f"private_pages[{index}]",
                        private_pages,
                        budget.max_private_pages_per_request,
                    )
                )
        if not per_request_demands and not require_private_breakdown:
            private_pages = demand.private_kv_pages + demand.cow_kv_pages
            aggregate_limit = budget.max_private_pages_per_request * request_count
            if private_pages > aggregate_limit:
                violations.append(
                    AdmissionViolation(
                        "private_pages",
                        private_pages,
                        aggregate_limit,
                    )
                )
    return tuple(violations)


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


class AdmissionController:
    """Owns permits for in-flight scheduler plans and estimator poisoning."""

    def __init__(self, budget: AdmissionBudget) -> None:
        if not isinstance(budget, AdmissionBudget):
            raise AdmissionError("controller requires AdmissionBudget")
        self.budget = budget
        self._leases: dict[str, AdmissionLease] = {}
        self._generation = 0
        self._poison_reason: str | None = None
        self._lock = RLock()

    @property
    def poison_reason(self) -> str | None:
        with self._lock:
            return self._poison_reason

    @property
    def active_leases(self) -> tuple[AdmissionLease, ...]:
        with self._lock:
            return tuple(
                lease
                for _, lease in sorted(self._leases.items())
                if lease.status is LeaseStatus.ACTIVE
            )

    @property
    def active_demand(self) -> ResourceDemand:
        return ResourceDemand.combine(
            tuple(lease.demand for lease in self.active_leases)
        )

    def check(
        self,
        demand: ResourceDemand,
        *,
        request_count: int,
        per_request_demands: tuple[ResourceDemand, ...] = (),
    ) -> tuple[AdmissionViolation, ...]:
        with self._lock:
            if self._poison_reason is not None:
                raise AdmissionPoisonedError(self._poison_reason)
            combined = ResourceDemand.combine((self.active_demand, demand))
            active_requests = sum(lease.request_count for lease in self.active_leases)
            return check_budget(
                self.budget,
                combined,
                request_count=request_count,
                running_request_count=active_requests + request_count,
                per_request_demands=per_request_demands,
            )

    def acquire(
        self,
        demand: ResourceDemand,
        *,
        request_count: int,
        per_request_demands: tuple[ResourceDemand, ...] = (),
    ) -> AdmissionLease:
        with self._lock:
            violations = self.check(
                demand,
                request_count=request_count,
                per_request_demands=per_request_demands,
            )
            if violations:
                detail = ", ".join(
                    f"{item.resource}={item.requested}>{item.limit}"
                    for item in violations
                )
                raise AdmissionError(f"resource budget exceeded: {detail}")
            self._generation += 1
            lease_id = stable_digest(
                "diffusion-v2/admission-lease",
                self._generation,
                request_count,
                demand,
            )
            lease = AdmissionLease(
                lease_id,
                self._generation,
                request_count,
                demand,
                per_request_demands,
            )
            self._leases[lease_id] = lease
            return lease

    def release(self, lease_id: str) -> AdmissionLease:
        with self._lock:
            try:
                lease = self._leases[lease_id]
            except KeyError as exc:
                raise AdmissionError("unknown admission lease") from exc
            if lease.status is not LeaseStatus.ACTIVE:
                raise AdmissionError("admission lease is already released")
            released = AdmissionLease(
                lease.lease_id,
                lease.generation,
                lease.request_count,
                lease.demand,
                lease.per_request_demands,
                LeaseStatus.RELEASED,
            )
            self._leases[lease_id] = released
            return released

    def report_actual(
        self,
        lease_id: str,
        actual: ResourceDemand,
    ) -> tuple[AdmissionViolation, ...]:
        """Record actual usage and poison on hard-cap or estimate overflow."""

        with self._lock:
            try:
                lease = self._leases[lease_id]
            except KeyError as exc:
                raise AdmissionError("unknown admission lease") from exc
            if lease.status is not LeaseStatus.ACTIVE:
                raise AdmissionError("cannot report usage for a released lease")
            violations = check_budget(
                self.budget,
                actual,
                request_count=lease.request_count,
                require_private_breakdown=False,
            )
            underestimated = _underestimated_resources(lease.demand, actual)
            if violations or underestimated:
                fragments = [
                    *(f"{item.resource}>{item.limit}" for item in violations),
                    *(f"underestimated:{name}" for name in underestimated),
                ]
                self._poison_reason = "admission estimator is unsafe: " + ",".join(
                    fragments
                )
            return violations


def _underestimated_resources(
    estimate: ResourceDemand,
    actual: ResourceDemand,
) -> tuple[str, ...]:
    names = (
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
    )
    underestimated = [
        name
        for name in names
        if getattr(actual, name)
        > getattr(estimate, name)
        + (estimate.uncertainty_bytes if name.endswith("_bytes") else 0)
    ]
    if not set(actual.shared_page_ids).issubset(estimate.shared_page_ids):
        underestimated.append("shared_page_ids")
    return tuple(underestimated)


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
