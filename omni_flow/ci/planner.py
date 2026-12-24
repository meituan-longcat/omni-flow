"""Pure planning logic for suites, repeated runs, and distributed deployments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .manifest import (
    AssertionSpec,
    ConcurrencySpec,
    DeploymentSpec,
    EnvironmentRequirementSpec,
    Manifest,
    NodeSpec,
    PerformanceSpec,
    RunSpec,
    SuiteSpec,
)


@dataclass(frozen=True)
class NodeWave:
    index: int
    nodes: tuple[NodeSpec, ...]


@dataclass(frozen=True)
class RunInstance:
    suite_id: str
    run_id: str
    iteration: int
    dataset: str | None
    command: str | None
    request_template: str | None
    env: dict[str, str]
    required_environment: tuple[EnvironmentRequirementSpec, ...]
    timeout_s: int | None
    assertions: AssertionSpec
    concurrency: ConcurrencySpec | None
    performance: PerformanceSpec | None
    retries: int
    node: str | None
    input_modalities: tuple[str, ...]
    output_modalities: tuple[str, ...]
    output_cardinality: dict[str, int] | None
    output_shapes: dict[str, tuple[int, ...]]
    case_type: str
    synthetic: bool
    # Baseline eligibility is a coverage decision, not a property inferred
    # from case_type.  Planned candidate runs still execute and emit raw
    # evidence, but cannot compare, capture, or update authoritative state.
    output_evidence_metrics: dict[str, str] = field(default_factory=dict)
    accuracy_baseline_eligible: bool = False
    accuracy_baseline_exclusion_reason: str | None = None
    performance_baseline_eligible: bool = False
    performance_baseline_exclusion_reason: str | None = None

    @property
    def id(self) -> str:
        return f"{self.suite_id}.{self.run_id}.{self.iteration:03d}"


@dataclass(frozen=True)
class SuitePlan:
    suite: SuiteSpec
    deployment: DeploymentSpec
    startup_waves: tuple[NodeWave, ...]
    shutdown_waves: tuple[NodeWave, ...]
    run_instances: tuple[RunInstance, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    model: str
    level: str
    suites: tuple[SuitePlan, ...]


def _node_waves(deployment: DeploymentSpec) -> tuple[NodeWave, ...]:
    remaining = {node.id: node for node in deployment.nodes}
    completed: set[str] = set()
    waves: list[NodeWave] = []

    while remaining:
        ready = [
            node
            for node in remaining.values()
            if set(node.depends_on).issubset(completed)
        ]
        if not ready:
            cycle = ", ".join(sorted(remaining))
            raise ValueError(f"deployment dependency cycle detected among: {cycle}")
        minimum_order = min(node.order for node in ready)
        wave_nodes = tuple(
            sorted(
                (node for node in ready if node.order == minimum_order),
                key=lambda node: node.id,
            )
        )
        waves.append(NodeWave(index=len(waves), nodes=wave_nodes))
        for node in wave_nodes:
            completed.add(node.id)
            remaining.pop(node.id)
    return tuple(waves)


def _run_instances(
    suite: SuiteSpec,
    eligibility: dict[tuple[str, str], tuple[bool, str | None]],
) -> tuple[RunInstance, ...]:
    instances: list[RunInstance] = []
    for run in suite.runs:
        reference = f"{suite.id}/{run.id}"
        instances.extend(
            _instances_for_run(
                suite,
                run,
                accuracy_eligibility=eligibility[(reference, "accuracy")],
                performance_eligibility=eligibility[(reference, "performance")],
            )
        )
    return tuple(instances)


def _instances_for_run(
    suite: SuiteSpec,
    run: RunSpec,
    *,
    accuracy_eligibility: tuple[bool, str | None],
    performance_eligibility: tuple[bool, str | None],
) -> list[RunInstance]:
    return [
        RunInstance(
            suite_id=suite.id,
            run_id=run.id,
            iteration=iteration,
            dataset=run.dataset,
            command=run.command,
            request_template=run.request_template,
            env=dict(run.env),
            required_environment=tuple(run.required_environment),
            timeout_s=run.timeout_s,
            assertions=run.assertions,
            concurrency=run.concurrency,
            performance=run.performance,
            retries=run.retries,
            node=run.node,
            input_modalities=tuple(run.input_modalities),
            output_modalities=tuple(run.output_modalities),
            output_cardinality=(
                dict(run.output_cardinality)
                if run.output_cardinality is not None
                else None
            ),
            output_shapes={
                modality: tuple(shape) for modality, shape in run.output_shapes.items()
            },
            output_evidence_metrics=dict(run.output_evidence_metrics),
            case_type=run.case_type,
            synthetic=run.synthetic,
            accuracy_baseline_eligible=accuracy_eligibility[0],
            accuracy_baseline_exclusion_reason=accuracy_eligibility[1],
            performance_baseline_eligible=performance_eligibility[0],
            performance_baseline_exclusion_reason=performance_eligibility[1],
        )
        for iteration in range(1, run.repeat + 1)
    ]


def _baseline_eligibility(
    manifest: Manifest,
) -> dict[tuple[str, str], tuple[bool, str | None]]:
    """Resolve authoritative baseline rights from v1.1 covered tiers.

    The map is deliberately fail-closed for missing and legacy coverage.  A
    run may be executable without being certified for baseline state changes.
    """

    references = {
        f"{suite.id}/{run.id}" for suite in manifest.suites for run in suite.runs
    }
    result: dict[tuple[str, str], tuple[bool, str | None]] = {}
    for reference in references:
        for kind in ("accuracy", "performance"):
            result[(reference, kind)] = (
                False,
                "coverage declaration is missing",
            )
    if manifest.coverage is None:
        return result

    covered: dict[str, dict[str, set[str]]] = {
        kind: {reference: set() for reference in references}
        for kind in ("accuracy", "performance")
    }
    candidates: dict[str, dict[str, set[str]]] = {
        kind: {reference: set() for reference in references}
        for kind in ("accuracy", "performance")
    }
    legacy_references: set[str] = set()
    for task in manifest.coverage.tasks:
        if not task.is_v11:
            legacy_references.update(task.runs)
            continue
        assert task.tiers is not None
        for kind in ("accuracy", "performance"):
            tier = getattr(task.tiers, kind)
            for reference in tier.runs:
                covered[kind][reference].add(task.id)
            for reference in tier.candidate_runs:
                candidates[kind][reference].add(task.id)

    for reference in references:
        for kind in ("accuracy", "performance"):
            covered_by = covered[kind][reference]
            candidate_for = candidates[kind][reference]
            if covered_by and candidate_for:
                result[(reference, kind)] = (
                    False,
                    f"run is ambiguously assigned to covered and planned {kind} "
                    "tiers",
                )
            elif covered_by:
                result[(reference, kind)] = (True, None)
            elif candidate_for:
                result[(reference, kind)] = (
                    False,
                    f"run is a planned {kind} tier candidate",
                )
            elif reference in legacy_references:
                result[(reference, kind)] = (
                    False,
                    "legacy coverage cannot authorize baseline promotion",
                )
            else:
                result[(reference, kind)] = (
                    False,
                    f"run is not referenced by a covered {kind} tier",
                )
    return result


def build_execution_plan(
    manifest: Manifest,
    level: str,
    *,
    trigger: str | None = None,
    variant: str | None = None,
    suite_ids: Iterable[str] | None = None,
    allow_mixed_levels: bool = False,
) -> ExecutionPlan:
    requested_suites = set(suite_ids or ())
    if requested_suites:
        known_suites = {suite.id for suite in manifest.suites}
        unknown = requested_suites - known_suites
        if unknown:
            raise ValueError(f"unknown suites requested: {sorted(unknown)}")
    selected_variant = None if variant in (None, "", "default", "all") else variant
    if selected_variant and selected_variant not in manifest.deployments:
        raise ValueError(
            f"manifest {manifest.name!r} has no deployment variant {selected_variant!r}"
        )
    selected = [
        suite
        for suite in manifest.suites
        if (allow_mixed_levels or suite.level == level)
        and (allow_mixed_levels or trigger is None or suite.trigger == trigger)
        and (selected_variant is None or suite.deployment == selected_variant)
        and (not requested_suites or suite.id in requested_suites)
    ]
    if not selected:
        filters = []
        if trigger:
            filters.append(f"trigger {trigger!r}")
        if selected_variant:
            filters.append(f"variant {selected_variant!r}")
        if requested_suites:
            filters.append(f"suites {sorted(requested_suites)!r}")
        suffix = f" and {' and '.join(filters)}" if filters else ""
        raise ValueError(
            f"manifest {manifest.name!r} has no suites for level {level!r}{suffix}"
        )
    plans: list[SuitePlan] = []
    baseline_eligibility = _baseline_eligibility(manifest)
    for suite in selected:
        deployment = manifest.deployments[suite.deployment]
        startup = _node_waves(deployment)
        shutdown = tuple(
            NodeWave(index=index, nodes=wave.nodes)
            for index, wave in enumerate(reversed(startup))
        )
        plans.append(
            SuitePlan(
                suite=suite,
                deployment=deployment,
                startup_waves=startup,
                shutdown_waves=shutdown,
                run_instances=_run_instances(suite, baseline_eligibility),
            )
        )
    return ExecutionPlan(model=manifest.name, level=level, suites=tuple(plans))
