"""Aggregate example-owned CI task coverage without model-specific core code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable

import yaml

from .baseline import baseline_key, validate_baseline_catalog
from .manifest import Manifest, load_manifest
from .planner import build_execution_plan


def build_coverage_report(
    repository_root: Path,
    stages: Iterable[dict[str, Any]],
    *,
    require_declared: bool = True,
    fail_on_status: Iterable[str] = (),
    strict: bool = False,
    minimum_benchmarks_per_task: int = 2,
    minimum_accuracy_cases: int = 16,
    minimum_performance_concurrency: int = 4,
    require_benchmark_readiness: bool = False,
) -> dict[str, Any]:
    root = repository_root.resolve()
    manifest_labels = sorted({str(stage["manifest"]) for stage in stages})
    models: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    strict_issues: list[str] = []
    blocking_statuses = set(fail_on_status)
    allowed_statuses = {"covered", "planned", "unsupported", "expected_failure"}
    unknown = blocking_statuses - allowed_statuses
    if unknown:
        raise ValueError(f"unknown coverage fail_on_status values: {sorted(unknown)}")
    provenance_catalogs = _load_provenance_catalogs(root)
    # Strict coverage hashes complete pinned content. Normal model CI validates
    # receipt identity, file set, and sizes without rereading multi-hundred-GB
    # benchmark archives before an unrelated selected model can start.
    # A dataset may be referenced by many tasks and manifests, so reuse the
    # verified state within one report only.
    source_state_cache: dict[str, dict[str, Any]] = {}
    if minimum_benchmarks_per_task < 1:
        raise ValueError("minimum_benchmarks_per_task must be at least 1")
    if minimum_accuracy_cases < 1:
        raise ValueError("minimum_accuracy_cases must be at least 1")
    if minimum_performance_concurrency < 1:
        raise ValueError("minimum_performance_concurrency must be at least 1")

    for label in manifest_labels:
        candidate = Path(label)
        path = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root / candidate).resolve()
        )
        if not candidate.is_absolute():
            try:
                path.relative_to(root)
            except ValueError as error:
                raise ValueError(
                    f"coverage manifest escapes repository root: {label}"
                ) from error
        manifest = load_manifest(path)
        baseline_readiness = _manifest_baseline_readiness(
            root,
            manifest_path=path,
            manifest=manifest,
        )
        if manifest.coverage is None:
            message = f"{manifest.name}: coverage declaration is missing"
            if require_declared:
                errors.append(message)
            models.append(
                {
                    "name": manifest.name,
                    "manifest": label,
                    "declared": False,
                    "tasks": [],
                    "counts": {},
                    "baseline_readiness": baseline_readiness,
                }
            )
            continue
        tasks = [_task_report(manifest, task) for task in manifest.coverage.tasks]
        benchmark_readiness = _manifest_benchmark_readiness(
            manifest,
            minimum_benchmarks_per_task=minimum_benchmarks_per_task,
            minimum_accuracy_cases=minimum_accuracy_cases,
            minimum_performance_concurrency=minimum_performance_concurrency,
        )
        model_warnings = [
            f"{manifest.name}/{task.id}: legacy coverage contract is deprecated"
            for task in manifest.coverage.tasks
            if not task.is_v11
        ]
        warnings.extend(model_warnings)
        model_strict_issues = _strict_manifest_issues(
            manifest,
            repository_root=root,
            provenance_catalogs=provenance_catalogs,
            source_state_cache=source_state_cache,
            hash_receipt_content=strict,
        )
        strict_issues.extend(model_strict_issues)
        counts = {
            status: sum(task["status"] == status for task in tasks)
            for status in sorted(allowed_statuses)
        }
        blocked = [task for task in tasks if task["status"] in blocking_statuses]
        if blocked:
            errors.append(
                f"{manifest.name}: blocking coverage statuses: "
                + ", ".join(f"{task['id']}={task['status']}" for task in blocked)
            )
        models.append(
            {
                "name": manifest.name,
                "manifest": label,
                "declared": True,
                "require_all_runs": manifest.coverage.require_all_runs,
                "counts": counts,
                "warnings": model_warnings,
                "strict_issues": model_strict_issues,
                "tasks": tasks,
                "baseline_readiness": baseline_readiness,
                "benchmark_readiness": benchmark_readiness,
            }
        )

    totals = {
        status: sum(model.get("counts", {}).get(status, 0) for model in models)
        for status in sorted(allowed_statuses)
    }
    gaps: list[dict[str, Any]] = []
    for model in models:
        for task in model["tasks"]:
            if task["contract"] == "legacy":
                if task["status"] != "covered":
                    gaps.append(
                        {
                            "model": model["name"],
                            "task": task["id"],
                            "status": task["status"],
                            "reason": task.get("reason"),
                        }
                    )
                continue
            if task["support_status"] == "unsupported":
                gaps.append(
                    {
                        "model": model["name"],
                        "task": task["id"],
                        "status": "unsupported",
                        "reason": task.get("reason"),
                    }
                )
            for tier_name, tier in task["tiers"].items():
                if tier["status"] == "planned":
                    gaps.append(
                        {
                            "model": model["name"],
                            "task": task["id"],
                            "tier": tier_name,
                            "status": "planned",
                            "reason": tier.get("reason"),
                            "blocked_by": tier.get("blocked_by"),
                        }
                    )
    if strict:
        errors.extend(strict_issues)
    support_totals = {
        status: sum(
            task.get("support_status") == status
            for model in models
            for task in model["tasks"]
        )
        for status in ("supported", "experimental", "unsupported", "unknown")
    }
    tier_totals = {
        tier_name: {
            status: sum(
                task["tiers"][tier_name]["status"] == status
                for model in models
                for task in model["tasks"]
            )
            for status in ("covered", "planned", "not_applicable", "undeclared")
        }
        for tier_name in ("accuracy", "functional", "performance")
    }
    baseline_runs = [
        run for model in models for run in model["baseline_readiness"]["runs"]
    ]
    baseline_catalog_errors = [
        error
        for model in models
        for error in model["baseline_readiness"]["catalog"]["errors"]
    ]
    baseline_status_totals = {
        status: sum(run["status"] == status for run in baseline_runs)
        for status in ("active", "provisional", "planned", "missing", "catalog_invalid")
    }
    baseline_ready_count = sum(run["ready"] for run in baseline_runs)
    baseline_readiness = {
        "ready": (
            baseline_ready_count == len(baseline_runs) and not baseline_catalog_errors
        ),
        "required_run_count": len(baseline_runs),
        "ready_run_count": baseline_ready_count,
        "missing_run_count": len(baseline_runs) - baseline_ready_count,
        "status_totals": baseline_status_totals,
        "catalog_error_count": len(baseline_catalog_errors),
        "catalog_errors": baseline_catalog_errors,
        "runs": baseline_runs,
    }
    benchmark_tasks = [
        task
        for model in models
        for task in model.get("benchmark_readiness", {}).get("tasks", [])
    ]
    benchmark_issues = [issue for task in benchmark_tasks for issue in task["issues"]]
    benchmark_readiness = {
        "ready": not benchmark_issues,
        "policy": {
            "minimum_benchmarks_per_task": minimum_benchmarks_per_task,
            "minimum_accuracy_cases": minimum_accuracy_cases,
            "minimum_performance_concurrency": minimum_performance_concurrency,
        },
        "task_count": len(benchmark_tasks),
        "ready_task_count": sum(task["ready"] for task in benchmark_tasks),
        "missing_task_count": sum(not task["ready"] for task in benchmark_tasks),
        "issue_count": len(benchmark_issues),
        "issues": benchmark_issues,
    }
    if require_benchmark_readiness:
        errors.extend(issue["message"] for issue in benchmark_issues)
    return {
        "contract_version": 2,
        "coverage_schema_version": "1.1",
        "strict": strict,
        "valid": not errors,
        "complete": (
            not gaps
            and all(model["declared"] for model in models)
            and (not strict or not strict_issues)
            and baseline_readiness["ready"]
            and benchmark_readiness["ready"]
        ),
        "model_count": len(models),
        "task_count": sum(sum(model.get("counts", {}).values()) for model in models),
        "deprecated_task_count": sum(
            task.get("deprecated", False) for model in models for task in model["tasks"]
        ),
        "totals": totals,
        "support_totals": support_totals,
        "tier_totals": tier_totals,
        "baseline_readiness": baseline_readiness,
        "benchmark_readiness": benchmark_readiness,
        "gaps": gaps,
        "models": models,
        "warnings": warnings,
        "strict_issues": strict_issues,
        "errors": errors,
    }


_NUMERIC_FLAG = re.compile(
    r"(?:^|\s)--(?P<name>[a-z0-9-]+)(?:=|\s+)[\"']?(?P<value>[0-9]+)",
    re.MULTILINE,
)


def _command_integer(run: Any, names: set[str]) -> int | None:
    """Read a literal benchmark dimension without guessing shell state.

    Explicit ``RunSpec.concurrency`` remains authoritative.  This fallback is
    intentionally limited to literal integer CLI flags after manifest default
    expansion; unresolved variables and computed shell values are reported as
    unverifiable instead of being accepted as coverage.
    """

    command = run.command or ""
    values = [
        int(match.group("value"))
        for match in _NUMERIC_FLAG.finditer(command)
        if match.group("name") in names
    ]
    return values[-1] if values else None


def _accuracy_case_count(manifest: Manifest, run: Any) -> int | None:
    if run.concurrency is not None:
        return int(run.concurrency.requests)
    if run.dataset is not None:
        limit = manifest.datasets[run.dataset].limit
        if limit is not None:
            return int(limit)
    return _command_integer(run, {"limit", "num-requests", "requests"})


def _performance_concurrency(run: Any) -> int | None:
    if run.concurrency is not None:
        return int(run.concurrency.concurrency)
    return _command_integer(run, {"concurrency"})


def _manifest_benchmark_readiness(
    manifest: Manifest,
    *,
    minimum_benchmarks_per_task: int,
    minimum_accuracy_cases: int,
    minimum_performance_concurrency: int,
) -> dict[str, Any]:
    """Audit whether declared coverage is substantial enough for regression CI."""

    if manifest.coverage is None:
        return {"ready": False, "tasks": []}
    run_index = {
        f"{suite.id}/{run.id}": run for suite in manifest.suites for run in suite.runs
    }
    tasks: list[dict[str, Any]] = []
    for task in manifest.coverage.tasks:
        if not task.is_v11 or task.support_status == "unsupported":
            continue
        assert task.tiers is not None
        covered_sources = sorted(
            {
                source
                for _, tier in task.tiers.items()
                if tier.status == "covered"
                for source in tier.data_sources
            }
        )
        declared_sources = sorted(
            {
                source
                for _, tier in task.tiers.items()
                if tier.status in {"covered", "planned"}
                for source in tier.data_sources
            }
        )
        issues: list[dict[str, Any]] = []

        def add_issue(
            code: str, tier: str | None, run: str | None, detail: str
        ) -> None:
            context = f"{manifest.name}/{task.id}"
            if tier:
                context += f" {tier}"
            if run:
                context += f" run {run}"
            issues.append(
                {
                    "model": manifest.name,
                    "task": task.id,
                    "tier": tier,
                    "run": run,
                    "code": code,
                    "message": f"{context}: {detail}",
                }
            )

        if len(covered_sources) < minimum_benchmarks_per_task:
            add_issue(
                "insufficient_benchmark_sources",
                None,
                None,
                f"covered benchmark sources {len(covered_sources)} are below "
                f"the required {minimum_benchmarks_per_task}",
            )
        accuracy_runs: list[dict[str, Any]] = []
        if task.tiers.accuracy.status == "covered":
            for reference in task.tiers.accuracy.runs:
                count = _accuracy_case_count(manifest, run_index[reference])
                accuracy_runs.append({"run": reference, "case_count": count})
                if count is None or count < minimum_accuracy_cases:
                    observed = "unverifiable" if count is None else str(count)
                    add_issue(
                        "insufficient_accuracy_cases",
                        "accuracy",
                        reference,
                        f"case count {observed} is below the required "
                        f"{minimum_accuracy_cases}",
                    )
        performance_runs: list[dict[str, Any]] = []
        if task.tiers.performance.status == "covered":
            for reference in task.tiers.performance.runs:
                concurrency = _performance_concurrency(run_index[reference])
                performance_runs.append(
                    {
                        "run": reference,
                        "concurrency": concurrency,
                    }
                )
                if concurrency is None or concurrency < minimum_performance_concurrency:
                    observed = (
                        "unverifiable" if concurrency is None else str(concurrency)
                    )
                    add_issue(
                        "insufficient_performance_concurrency",
                        "performance",
                        reference,
                        f"concurrency {observed} is below the required "
                        f"{minimum_performance_concurrency}",
                    )
        tasks.append(
            {
                "model": manifest.name,
                "task": task.id,
                "support_status": task.support_status,
                "ready": not issues,
                "covered_benchmark_sources": covered_sources,
                "declared_benchmark_sources": declared_sources,
                "accuracy_runs": accuracy_runs,
                "performance_runs": performance_runs,
                "issues": issues,
            }
        )
    return {
        "ready": all(task["ready"] for task in tasks),
        "tasks": tasks,
    }


def _manifest_baseline_readiness(
    repository_root: Path,
    *,
    manifest_path: Path,
    manifest: Manifest,
) -> dict[str, Any]:
    """Resolve covered baseline rights against one example-owned catalog.

    Hardware is intentionally not guessed.  Every promoted payload's stable
    key is recomputed from its recorded runtime dimensions and matched by
    model, topology, suite, and run.  Content fingerprints stay available as
    provenance, but routine config or workload edits do not hide an otherwise
    compatible authoritative baseline.
    """

    baseline_root = manifest_path.parent / "baselines"
    catalog_path = baseline_root / "index.json"
    catalog, active_records, catalog_report = _load_baseline_catalog(
        repository_root,
        baseline_root=baseline_root,
        catalog_path=catalog_path,
    )
    required: list[dict[str, Any]] = []
    if manifest.coverage is not None:
        suite_index = {suite.id: suite for suite in manifest.suites}
        plan_cache: dict[str, Any] = {}
        for task in manifest.coverage.tasks:
            if not task.is_v11:
                continue
            assert task.tiers is not None
            for kind in ("accuracy", "performance"):
                tier = getattr(task.tiers, kind)
                if tier.status != "covered":
                    continue
                for reference in tier.runs:
                    suite_id, run_id = reference.split("/", 1)
                    suite = suite_index[suite_id]
                    plan = plan_cache.get(suite_id)
                    if plan is None:
                        plan = build_execution_plan(
                            manifest,
                            suite.level,
                            suite_ids=[suite_id],
                        ).suites[0]
                        plan_cache[suite_id] = plan
                    matching_active = [
                        {
                            key: record[key]
                            for key in ("key", "path", "git_sha", "sha256")
                        }
                        for record in active_records
                        if record["kind"] == kind
                        and record["dimensions"].get("model") == manifest.name
                        and record["dimensions"].get("topology") == suite.deployment
                        and record["dimensions"].get("suite") == suite_id
                        and (
                            kind == "accuracy"
                            or run_id in record["dimensions"].get("run_ids", ())
                        )
                    ]
                    provisional = _catalog_evidence(
                        catalog.get("provisional", []),
                        kind=kind,
                        suite_id=suite_id,
                    )
                    planned = _catalog_evidence(
                        catalog.get("planned", []),
                        kind=kind,
                        suite_id=suite_id,
                    )
                    if catalog_report["errors"]:
                        status = "catalog_invalid"
                    elif matching_active:
                        status = "active"
                    elif provisional:
                        status = "provisional"
                    elif planned:
                        status = "planned"
                    else:
                        status = "missing"
                    required.append(
                        {
                            "model": manifest.name,
                            "task": task.id,
                            "tier": kind,
                            "run": reference,
                            "suite": suite_id,
                            "run_id": run_id,
                            "catalog": catalog_report["path"],
                            "expected_promoted_path": (
                                f"promoted/{kind}/<baseline-key>.json"
                            ),
                            "status": status,
                            "ready": status == "active",
                            "active": matching_active,
                            "provisional": provisional,
                            "planned": planned,
                        }
                    )
    return {
        "ready": (
            all(run["ready"] for run in required) and not catalog_report["errors"]
        ),
        "required_run_count": len(required),
        "ready_run_count": sum(run["ready"] for run in required),
        "missing_run_count": sum(not run["ready"] for run in required),
        "catalog": catalog_report,
        "runs": required,
    }


def _load_baseline_catalog(
    repository_root: Path,
    *,
    baseline_root: Path,
    catalog_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    label = _display_path(repository_root, catalog_path)
    empty = {"active": [], "provisional": [], "planned": []}
    if not catalog_path.is_file():
        return (
            empty,
            [],
            {
                "path": label,
                "status": "missing",
                "active_count": 0,
                "provisional_count": 0,
                "planned_count": 0,
                "errors": [],
            },
        )
    if catalog_path.is_symlink():
        error = f"{label}: baseline catalog must not be a symlink"
        return (
            empty,
            [],
            {
                "path": label,
                "status": "invalid",
                "active_count": 0,
                "provisional_count": 0,
                "planned_count": 0,
                "errors": [error],
            },
        )
    errors: list[str] = []
    try:
        loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("catalog root must be an object")
        catalog = loaded
        validate_baseline_catalog(baseline_root, catalog)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append(f"{label}: {error}")
        return (
            empty,
            [],
            {
                "path": label,
                "status": "invalid",
                "active_count": 0,
                "provisional_count": 0,
                "planned_count": 0,
                "errors": errors,
            },
        )

    active_records: list[dict[str, Any]] = []
    for entry in catalog["active"]:
        unresolved = baseline_root / str(entry["path"])
        path = unresolved.resolve()
        try:
            if unresolved.is_symlink():
                raise ValueError("active baseline payload must not be a symlink")
            payload = json.loads(path.read_text(encoding="utf-8"))
            dimensions = payload.get("dimensions")
            if not isinstance(dimensions, dict):
                raise ValueError("active payload dimensions must be an object")
            exact_key = baseline_key(dimensions)
            if payload.get("schema_version") != "2.0":
                raise ValueError("active payload schema_version must be '2.0'")
            if payload.get("kind") != entry["kind"]:
                raise ValueError("active payload kind does not match catalog")
            if payload.get("baseline_key") != entry["key"]:
                raise ValueError("active payload key does not match catalog")
            if exact_key != entry["key"]:
                raise ValueError(
                    "active payload key does not match its exact dimensions"
                )
            if payload.get("git_sha") != entry["git_sha"]:
                raise ValueError("active payload git_sha does not match catalog")
            active_records.append(
                {
                    "kind": entry["kind"],
                    "key": entry["key"],
                    "path": _display_path(repository_root, path),
                    "git_sha": entry["git_sha"],
                    "sha256": entry["sha256"],
                    "dimensions": dimensions,
                }
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"{_display_path(repository_root, path)}: {error}")
    return (
        catalog,
        active_records,
        {
            "path": label,
            "status": "invalid" if errors else "active" if active_records else "empty",
            "active_count": len(catalog["active"]),
            "provisional_count": len(catalog["provisional"]),
            "planned_count": len(catalog["planned"]),
            "errors": errors,
        },
    )


def _catalog_evidence(
    values: Any,
    *,
    kind: str,
    suite_id: str,
) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    matched = [
        value
        for value in values
        if isinstance(value, dict)
        and value.get("kind") == kind
        and value.get("suite") == suite_id
    ]
    return [
        {
            key: value[key]
            for key in (
                "kind",
                "suite",
                "run_id",
                "artifact_root",
                "source_git_sha",
                "reason",
            )
            if key in value
        }
        for value in matched
    ]


def _display_path(repository_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root).as_posix()
    except ValueError:
        return str(path.resolve())


def _task_report(manifest: Manifest, task) -> dict[str, Any]:
    run_index = {
        f"{suite.id}/{run.id}": run for suite in manifest.suites for run in suite.runs
    }
    references = task.referenced_runs()
    selected = [run_index[reference] for reference in references]
    observed_metrics = sorted(
        {
            metric
            for run in selected
            if run.performance is not None
            for metric in (
                set(run.performance.field_map) | set(run.performance.metrics)
            )
        }
    )
    runs = []
    for reference in references:
        run = run_index[reference]
        inferred_outputs = _asserted_output_modalities(run)
        declared_outputs = list(run.output_modalities)
        runs.append(
            {
                "id": reference,
                "case_type": run.case_type,
                "input_modalities": list(run.input_modalities),
                "input_cardinality": (
                    dict(run.input_cardinality)
                    if run.input_cardinality is not None
                    else None
                ),
                "input_shapes": {
                    modality: list(shape)
                    for modality, shape in run.input_shapes.items()
                },
                "input_transport": run.input_transport,
                "output_modalities": declared_outputs or inferred_outputs,
                "output_cardinality": (
                    dict(run.output_cardinality)
                    if run.output_cardinality is not None
                    else None
                ),
                "output_shapes": {
                    modality: list(shape)
                    for modality, shape in run.output_shapes.items()
                },
                "output_evidence_metrics": dict(run.output_evidence_metrics),
                "output_source": (
                    "declared"
                    if declared_outputs
                    else "legacy_inferred" if inferred_outputs else "missing"
                ),
                "asserted_output_modalities": inferred_outputs,
                "synthetic": run.synthetic,
                "dataset": run.dataset,
                "evaluators": [
                    {
                        "id": evaluator.id,
                        "kind": evaluator.kind,
                        "blocking": evaluator.blocking,
                        "all_media": evaluator.all_media,
                        "quality_dimensions": list(evaluator.quality_dimensions),
                        "conditioning_media": [
                            {
                                "path": path,
                                "scope": _conditioning_media_scope(path),
                            }
                            for path in evaluator.conditioning_media
                        ],
                    }
                    for evaluator in run.assertions.evaluators
                ],
            }
        )
    if task.is_v11:
        assert task.input_signature is not None
        assert task.tiers is not None
        tiers = {
            tier_name: {
                "status": tier.status,
                "runs": list(tier.runs),
                "candidate_runs": list(tier.candidate_runs),
                "evidence": tier.evidence,
                "data_sources": list(tier.data_sources),
                "reason": tier.reason,
                "blocked_by": tier.blocked_by,
            }
            for tier_name, tier in task.tiers.items()
        }
        status = _v11_task_status(task)
        input_signature = {
            "modalities": list(task.input_signature.modalities),
            "cardinality": {
                modality: task.input_signature.cardinality_for(modality).model_dump(
                    mode="json"
                )
                for modality in task.input_signature.modalities
            },
            "shapes": {
                modality: shape.model_dump(mode="json")
                for modality, shape in task.input_signature.shapes.items()
            },
            "transport": task.input_signature.transport,
        }
        support_status = task.support_status
        task_runs = references
        input_modalities = list(task.input_signature.modalities)
        case_types = [
            tier_name
            for tier_name, tier in task.tiers.items()
            if tier.status == "covered"
        ]
    else:
        tiers = {
            tier_name: {
                "status": (
                    "covered"
                    if task.status == "covered" and tier_name in task.case_types
                    else "undeclared"
                ),
                "runs": [
                    reference
                    for reference in task.runs
                    if run_index[reference].case_type == tier_name
                ],
                "candidate_runs": [],
                "evidence": None,
                "data_sources": [],
                "reason": None,
                "blocked_by": None,
                "inferred": True,
            }
            for tier_name in ("accuracy", "functional", "performance")
        }
        status = task.status
        input_signature = {
            "modalities": list(task.input_modalities),
            "cardinality": None,
            "shapes": None,
            "transport": None,
            "inferred": True,
        }
        support_status = "unknown"
        task_runs = list(task.runs)
        input_modalities = list(task.input_modalities)
        case_types = list(task.case_types)
    return {
        "id": task.id,
        "contract": "v1.1" if task.is_v11 else "legacy",
        "deprecated": not task.is_v11,
        "status": status,
        "support_status": support_status,
        "support_status_source": "declared" if task.is_v11 else "legacy_unknown",
        "runs": task_runs,
        "run_evidence": runs,
        "input_signature": input_signature,
        "input_modalities": input_modalities,
        "output_modalities": list(task.output_modalities),
        "output_cardinality": dict(task.output_cardinality),
        "output_shapes": {
            modality: shape.model_dump(mode="json")
            for modality, shape in task.output_shapes.items()
        },
        "audio_generation_profile": task.audio_generation_profile,
        "case_types": case_types,
        "tiers": tiers,
        "required_metrics": list(task.required_metrics),
        "observed_metrics": observed_metrics,
        "synthetic_allowed": task.synthetic_allowed,
        "reason": task.reason,
    }


def _asserted_output_modalities(run) -> list[str]:
    outputs = set(run.assertions.output_modalities)
    if run.assertions.text_nonempty:
        outputs.add("text")
    return sorted(outputs)


def _v11_task_status(task) -> str:
    assert task.tiers is not None
    if task.support_status == "unsupported":
        return "unsupported"
    if any(tier.status == "planned" for _, tier in task.tiers.items()):
        return "planned"
    return "covered"


def _has_blocking_tolerance(evaluator) -> bool:
    return evaluator.blocking and any(
        (
            evaluator.tolerance.absolute_floor is not None,
            evaluator.tolerance.max_absolute_drop_pp is not None,
            evaluator.tolerance.max_relative_regression is not None,
        )
    )


def _conditioning_media_scope(path: str) -> str:
    parts = Path(path).parts
    return "run_owned" if parts[:2] == ("outputs", "inputs") else "repository_owned"


def _conditioning_media_available(repository_root: Path, path: str) -> bool:
    if _conditioning_media_scope(path) == "run_owned":
        # Runtime generation is allowed only under the canonical case-owned
        # input subtree.  The evaluator resolves and validates it fail-closed
        # after the request command has materialized the file.
        return True
    return (repository_root / path).is_file()


def _load_provenance_catalogs(repository_root: Path) -> dict[str, Any]:
    asset_root = repository_root / "omni_flow/ci/assets"
    asset_manifest_path = asset_root / "manifest.yaml"
    ground_truth_path = asset_root / "labels/ground_truth.jsonl"
    source_registry_path = repository_root / "omni_flow/ci/benchmark/sources.yaml"
    if not source_registry_path.exists():
        source_registry_path = repository_root / "omni_flow/ci/benchmark/sources.yaml"
    assets: dict[str, dict[str, Any]] = {}
    ground_truth: list[dict[str, Any]] = []
    source_registry: dict[str, Any] | None = None
    if asset_manifest_path.is_file():
        payload = yaml.safe_load(asset_manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            assets = {
                str(item.get("id")): item
                for item in payload.get("assets") or []
                if isinstance(item, dict) and item.get("id")
            }
    if ground_truth_path.is_file():
        for line in ground_truth_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                ground_truth.append(item)
    if source_registry_path.is_file():
        payload = yaml.safe_load(source_registry_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            source_registry = payload
    tracked_files: set[str] | None = None
    if (repository_root / ".git").exists():
        completed = subprocess.run(
            ["git", "-C", str(repository_root), "ls-files", "-z"],
            check=False,
            capture_output=True,
        )
        if completed.returncode == 0:
            tracked_files = {
                value.decode("utf-8")
                for value in completed.stdout.split(b"\0")
                if value
            }
    return {
        "asset_root": asset_root,
        "assets": assets,
        "ground_truth": ground_truth,
        "source_registry": source_registry,
        "tracked_files": tracked_files,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset_provenance_issues(
    repository_root: Path,
    catalogs: dict[str, Any],
    *,
    context: str,
    asset_id: str,
    require_ground_truth: bool,
) -> list[str]:
    asset = catalogs["assets"].get(asset_id)
    if asset is None:
        return [f"{context}: unknown asset data source {asset_id!r}"]
    issues: list[str] = []
    asset_root: Path = catalogs["asset_root"]
    tracked_files: set[str] | None = catalogs["tracked_files"]
    source = asset.get("source") or {}
    if source.get("redistribution_review") != "not-required":
        issues.append(
            f"{context}: asset {asset_id!r} redistribution review is unresolved"
        )
    if source.get("license") in {None, "", "unknown"}:
        issues.append(f"{context}: asset {asset_id!r} license is unknown")
    metadata = asset.get("metadata") or {}
    if require_ground_truth and metadata.get("transcript_status") == "unverified":
        issues.append(f"{context}: asset {asset_id!r} transcript is not human verified")
    relative_path: str | None = asset.get("path")
    if relative_path:
        path = asset_root / relative_path
        repo_label = path.relative_to(repository_root).as_posix()
        if not path.is_file():
            issues.append(f"{context}: asset {asset_id!r} file is missing")
        else:
            expected_bytes = asset.get("bytes")
            if expected_bytes is not None and path.stat().st_size != expected_bytes:
                issues.append(f"{context}: asset {asset_id!r} byte size mismatches")
            expected_sha = asset.get("sha256")
            if expected_sha and _sha256(path) != expected_sha:
                issues.append(f"{context}: asset {asset_id!r} sha256 mismatches")
        if tracked_files is not None and repo_label not in tracked_files:
            issues.append(
                f"{context}: asset {asset_id!r} file is not tracked/reproducible"
            )
    else:
        generated = asset.get("generated") or {}
        script_label = generated.get("script")
        if not script_label:
            issues.append(
                f"{context}: asset {asset_id!r} has neither a file nor generator"
            )
        else:
            script = asset_root / str(script_label)
            repo_label = script.relative_to(repository_root).as_posix()
            if not script.is_file():
                issues.append(f"{context}: asset {asset_id!r} generator is missing")
            elif generated.get("script_sha256") != _sha256(script):
                issues.append(
                    f"{context}: asset {asset_id!r} generator sha256 mismatches"
                )
            if tracked_files is not None and repo_label not in tracked_files:
                issues.append(f"{context}: asset {asset_id!r} generator is not tracked")
    if require_ground_truth and not any(
        item.get("accuracy_eligible") is True
        and asset_id in (item.get("asset_ids") or [])
        for item in catalogs["ground_truth"]
    ):
        issues.append(
            f"{context}: asset {asset_id!r} has no accuracy-eligible ground truth"
        )
    return issues


def _dataset_provenance_issues(
    manifest: Manifest,
    catalogs: dict[str, Any],
    *,
    context: str,
    dataset_id: str,
    planned_blocked_by: str | None = None,
    source_state_cache: dict[str, dict[str, Any]] | None = None,
    hash_receipt_content: bool = True,
) -> list[str]:
    findings: list[tuple[str, str]] = []
    registry = catalogs.get("source_registry")
    if registry is None:
        findings.append(
            (
                "missing_provenance",
                f"{context}: pinned dataset source registry is missing; "
                f"cannot verify {dataset_id!r} provenance",
            )
        )
        return _planned_dataset_findings(
            context,
            dataset_id,
            findings,
            blocked_by=planned_blocked_by,
        )
    source = (registry.get("sources") or {}).get(dataset_id)
    if source is None:
        findings.append(
            (
                "missing_dataset",
                f"{context}: dataset {dataset_id!r} is absent from the pinned source registry",
            )
        )
        return _planned_dataset_findings(
            context,
            dataset_id,
            findings,
            blocked_by=planned_blocked_by,
        )
    dataset = manifest.datasets[dataset_id]
    revision = (source.get("download") or {}).get("revision")
    if not dataset.revision or dataset.revision != revision:
        findings.append(
            (
                "missing_provenance",
                f"{context}: dataset {dataset_id!r} revision does not match sources.yaml",
            )
        )
    if not dataset.checksum and not dataset.content_files and not dataset.receipt:
        findings.append(
            (
                "missing_provenance",
                f"{context}: dataset {dataset_id!r} has no content checksum contract",
            )
        )
    if (source.get("evaluation") or {}).get("status") != "ready":
        findings.append(
            (
                "missing_evaluator",
                f"{context}: dataset {dataset_id!r} evaluator is not ready",
            )
        )
    if (source.get("license") or {}).get("review_required"):
        findings.append(
            (
                "license_review",
                f"{context}: dataset {dataset_id!r} license/use review is unresolved",
            )
        )
    data_root_config = registry.get("data_root") or {}
    environment = data_root_config.get("environment")
    default_root = data_root_config.get("local_default")
    data_root = Path(os.environ.get(str(environment), str(default_root)))
    receipt_status = "invalid"
    receipt_errors: list[str] = []
    try:
        from omni_flow.ci.benchmark.dataset_manager import verify_source

        source_state = (
            source_state_cache.get(dataset_id)
            if source_state_cache is not None
            else None
        )
        if source_state is None:
            source_state = verify_source(
                dataset_id,
                source,
                data_root,
                hash_receipt_content=hash_receipt_content,
            )
            if source_state_cache is not None:
                source_state_cache[dataset_id] = source_state
        receipt_status = str(source_state.get("receipt_status"))
        receipt_errors = [
            str(value) for value in source_state.get("receipt_integrity_errors") or []
        ]
    except Exception as error:  # Malformed source/receipt state is provenance debt.
        receipt_errors = [f"{type(error).__name__}: {error}"]
    if receipt_status != "valid":
        detail = f"status={receipt_status}"
        if receipt_errors:
            detail += f" errors={receipt_errors}"
        findings.append(
            (
                "missing_provenance",
                f"{context}: dataset {dataset_id!r} has no valid content-hashed "
                f"pinned-source receipt ({detail})",
            )
        )
    return _planned_dataset_findings(
        context,
        dataset_id,
        findings,
        blocked_by=planned_blocked_by,
    )


def _planned_dataset_findings(
    context: str,
    dataset_id: str,
    findings: list[tuple[str, str]],
    *,
    blocked_by: str | None,
) -> list[str]:
    if blocked_by is None:
        return [message for _, message in findings]
    categories = {category for category, _ in findings}
    if not categories:
        return []
    # One primary blocker is declared per tier.  Prefer immutable provenance,
    # then legal clearance, then evaluator availability.  This permits a
    # downloaded/checksummed source with a planned adapter to remain visible,
    # while rejecting a misleading missing_dataset declaration.
    if "missing_provenance" in categories:
        expected = {"missing_provenance"}
    elif "license_review" in categories:
        expected = {"license_review", "missing_provenance"}
    elif "missing_dataset" in categories:
        expected = {"missing_dataset"}
    else:
        expected = {"missing_evaluator", "missing_judge"}
    if blocked_by in expected:
        return []
    return [
        f"{context}: planned dataset {dataset_id!r} declares "
        f"blocked_by={blocked_by!r}, but source state requires one of "
        f"{sorted(expected)}"
    ]


def _strict_manifest_issues(
    manifest: Manifest,
    *,
    repository_root: Path,
    provenance_catalogs: dict[str, Any],
    source_state_cache: dict[str, dict[str, Any]] | None = None,
    hash_receipt_content: bool = True,
) -> list[str]:
    if manifest.coverage is None:
        return [f"{manifest.name}: coverage declaration is missing"]
    run_index = {
        f"{suite.id}/{run.id}": run for suite in manifest.suites for run in suite.runs
    }
    issues: list[str] = []
    registered_audio_quality_kinds: set[str] = set()
    if manifest.runtime.evaluator_plugins:
        try:
            from .evaluators import evaluator_module, load_evaluator_plugins

            load_evaluator_plugins(manifest.runtime.evaluator_plugins)
            for run in run_index.values():
                for evaluator in run.assertions.evaluators:
                    implementation = evaluator_module(evaluator.kind)
                    if implementation and any(
                        implementation == plugin
                        or implementation.startswith(plugin + ".")
                        for plugin in manifest.runtime.evaluator_plugins
                    ):
                        registered_audio_quality_kinds.add(evaluator.kind)
        except Exception as error:
            issues.append(
                f"{manifest.name}: evaluator plugin registration failed: {error}"
            )
    for task in manifest.coverage.tasks:
        context = f"{manifest.name}/{task.id}"
        if not task.is_v11:
            issues.append(
                f"{context}: legacy coverage contract cannot prove support_status, "
                "exact input_signature, tier states, evidence, or data_sources"
            )
            if task.status != "covered" and task.runs:
                issues.append(
                    f"{context}: legacy status {task.status!r} references "
                    "executable runs without declaring a covered tier"
                )
            for reference in task.runs:
                run = run_index[reference]
                if run.input_cardinality is None:
                    issues.append(
                        f"{context} run {reference}: input_cardinality is not declared"
                    )
                if run.input_transport is None:
                    issues.append(
                        f"{context} run {reference}: input_transport is not declared"
                    )
                if not run.output_modalities:
                    inferred = _asserted_output_modalities(run)
                    suffix = f" (legacy inference: {inferred})" if inferred else ""
                    issues.append(
                        f"{context} run {reference}: output_modalities is not "
                        f"declared{suffix}"
                    )
                if run.output_cardinality is None:
                    issues.append(
                        f"{context} run {reference}: output_cardinality is not "
                        "declared"
                    )
            continue
        assert task.tiers is not None
        assert task.input_signature is not None
        for tier_name, tier in task.tiers.items():
            if tier.status not in {"covered", "planned"}:
                continue
            dataset_sources = {
                source.removeprefix("dataset:")
                for source in tier.data_sources
                if source.startswith("dataset:")
            }
            if tier.status == "planned":
                for dataset_id in sorted(dataset_sources):
                    issues.extend(
                        _dataset_provenance_issues(
                            manifest,
                            provenance_catalogs,
                            context=f"{context} {tier_name}",
                            dataset_id=dataset_id,
                            planned_blocked_by=tier.blocked_by,
                            source_state_cache=source_state_cache,
                            hash_receipt_content=hash_receipt_content,
                        )
                    )
                continue
            tier_runs = [run_index[reference] for reference in tier.runs]
            if tier.evidence == "dataset":
                if not dataset_sources:
                    issues.append(
                        f"{context} {tier_name}: dataset evidence requires a "
                        "dataset: source"
                    )
                for reference in tier.runs:
                    if run_index[reference].dataset not in dataset_sources:
                        issues.append(
                            f"{context} {tier_name} run {reference}: run.dataset "
                            "must bind one of the declared dataset data sources"
                        )
            evidence_prefix = {
                "curated_fixture": "asset:",
                "reference_parity": "reference:",
            }.get(tier.evidence)
            if evidence_prefix and not any(
                source.startswith(evidence_prefix) for source in tier.data_sources
            ):
                issues.append(
                    f"{context} {tier_name}: {tier.evidence} evidence requires "
                    f"an {evidence_prefix} data source"
                )
            for source in tier.data_sources:
                if source.startswith("dataset:"):
                    issues.extend(
                        _dataset_provenance_issues(
                            manifest,
                            provenance_catalogs,
                            context=f"{context} {tier_name}",
                            dataset_id=source.removeprefix("dataset:"),
                            source_state_cache=source_state_cache,
                            hash_receipt_content=hash_receipt_content,
                        )
                    )
                elif source.startswith("asset:"):
                    issues.extend(
                        _asset_provenance_issues(
                            repository_root,
                            provenance_catalogs,
                            context=f"{context} {tier_name}",
                            asset_id=source.removeprefix("asset:"),
                            require_ground_truth=(
                                tier_name == "accuracy"
                                and tier.evidence == "curated_fixture"
                            ),
                        )
                    )
                elif source.startswith("external:"):
                    issues.append(
                        f"{context} {tier_name}: external data source "
                        f"{source!r} has no immutable revision, checksum, or "
                        "acquisition receipt; keep the tier planned until it "
                        "is registered"
                    )
            for modality in task.input_signature.modalities:
                cardinality = task.input_signature.cardinality_for(modality)
                observed = {
                    run.input_cardinality[modality]
                    for run in tier_runs
                    if run.input_cardinality is not None
                }
                if cardinality.maximum is None:
                    issues.append(
                        f"{context} {tier_name}: unbounded cardinality for "
                        f"{modality!r} has no finite boundary coverage policy"
                    )
                    continue
                missing_boundaries = sorted(
                    {cardinality.minimum, cardinality.maximum} - observed
                )
                if missing_boundaries:
                    issues.append(
                        f"{context} {tier_name}: input cardinality for "
                        f"{modality!r} does not cover declared boundaries "
                        f"{missing_boundaries}"
                    )
        accuracy = task.tiers.accuracy
        if accuracy.status != "covered":
            continue
        expected_media_outputs = set(task.output_modalities) & {"image", "video"}
        for reference in accuracy.runs:
            run = run_index[reference]
            has_blocking_score = any(
                metric.blocking for metric in run.assertions.quality
            ) or any(
                _has_blocking_tolerance(evaluator)
                for evaluator in run.assertions.evaluators
            )
            if not has_blocking_score:
                issues.append(
                    f"{context} accuracy run {reference}: no blocking quality "
                    "metric or evaluator"
                )
            if accuracy.evidence == "model_judge" and not any(
                evaluator.blocking and evaluator.kind in {"vision_judge", "asr_judge"}
                for evaluator in run.assertions.evaluators
            ):
                issues.append(
                    f"{context} accuracy run {reference}: model_judge evidence "
                    "requires a blocking model judge"
                )
            if "audio" in task.output_modalities:
                profile = task.audio_generation_profile
                if profile is None:
                    issues.append(
                        f"{context} accuracy run {reference}: generated audio "
                        "requires audio_generation_profile"
                    )
                intelligibility = any(
                    evaluator.kind == "asr_judge"
                    and evaluator.all_media
                    and evaluator.metric in {"wer", "cer", "bilingual_wer_cer"}
                    and (
                        evaluator.reference_mode == "per_media"
                        or bool(evaluator.reference and evaluator.reference.strip())
                    )
                    and _has_blocking_tolerance(evaluator)
                    for evaluator in run.assertions.evaluators
                )
                if not intelligibility:
                    issues.append(
                        f"{context} accuracy run {reference}: generated audio "
                        "requires a blocking all_media ASR WER/CER intelligibility "
                        "gate with reference and tolerance"
                    )
                for evaluator in run.assertions.evaluators:
                    if (
                        evaluator.kind == "asr_judge"
                        and evaluator.all_media
                        and evaluator.reference_mode == "static"
                    ):
                        request_match = re.search(
                            r"--requests\s+(?:\"[^\"]*:-)?(\d+)", run.command
                        )
                        if request_match and int(request_match.group(1)) > 1:
                            issues.append(
                                f"{context} accuracy run {reference}: multi-sample "
                                "ASR must use reference_mode=per_media"
                            )
                naturalness = any(
                    evaluator.kind in registered_audio_quality_kinds
                    and evaluator.all_media
                    and "naturalness" in evaluator.quality_dimensions
                    and _has_blocking_tolerance(evaluator)
                    for evaluator in run.assertions.evaluators
                )
                if not naturalness:
                    issues.append(
                        f"{context} accuracy run {reference}: generated audio "
                        "requires an independent blocking naturalness evaluator"
                    )
                if profile == "voice_clone":
                    speaker_similarity = any(
                        metric.name == "speaker_sim" and metric.blocking
                        for metric in run.assertions.quality
                    ) or any(
                        evaluator.kind in registered_audio_quality_kinds
                        and evaluator.all_media
                        and "speaker_similarity" in evaluator.quality_dimensions
                        and _has_blocking_tolerance(evaluator)
                        for evaluator in run.assertions.evaluators
                    )
                    if not speaker_similarity:
                        issues.append(
                            f"{context} accuracy run {reference}: voice_clone "
                            "requires a blocking speaker_similarity evaluator"
                        )
            if not expected_media_outputs:
                continue
            input_media = set(task.input_signature.modalities) & {"image", "video"}
            required_dimensions = (
                {"edit_fidelity", "content_preservation", "visual_quality"}
                if input_media
                else {"prompt_alignment", "visual_quality"}
            )
            if "video" in expected_media_outputs:
                required_dimensions.add("temporal_consistency")
            judges = [
                evaluator
                for evaluator in run.assertions.evaluators
                if evaluator.kind == "vision_judge"
                and evaluator.blocking
                and evaluator.all_media
            ]
            compliant = [
                evaluator
                for evaluator in judges
                if required_dimensions <= set(evaluator.quality_dimensions)
                and (not input_media or bool(evaluator.conditioning_media))
                and _has_blocking_tolerance(evaluator)
                and (
                    "temporal_consistency" not in required_dimensions
                    or evaluator.sample_size >= 2
                )
                and all(
                    _conditioning_media_available(repository_root, path)
                    for path in evaluator.conditioning_media
                )
                and (
                    "prompt_alignment" not in required_dimensions
                    or bool(evaluator.reference and evaluator.reference.strip())
                )
                and len(evaluator.conditioning_media)
                >= sum(
                    (run.input_cardinality or {}).get(modality, 0)
                    for modality in input_media
                )
            ]
            if not compliant:
                missing = ", ".join(sorted(required_dimensions))
                conditioning = " plus conditioning_media" if input_media else ""
                issues.append(
                    f"{context} accuracy run {reference}: generated "
                    f"{sorted(expected_media_outputs)} requires one blocking "
                    "all_media vision_judge with a blocking tolerance, "
                    f"quality_dimensions [{missing}]{conditioning}; declared "
                    "conditioning files must exist"
                )
    return issues


def render_coverage_markdown(report: dict[str, Any]) -> str:
    """Render the capability matrix without expanding every strict issue."""

    def cell(value: Any) -> str:
        return (
            str(value if value not in {None, ""} else "-")
            .replace("|", "\\|")
            .replace("\n", " ")
        )

    def signature(task: dict[str, Any]) -> str:
        value = task["input_signature"]
        cardinality = value.get("cardinality")
        shapes = value.get("shapes") or {}
        parts = []
        for modality in value.get("modalities") or []:
            spec = (cardinality or {}).get(modality)
            if not isinstance(spec, dict):
                count = "?"
            elif spec.get("minimum") == spec.get("maximum"):
                count = str(spec.get("minimum"))
            else:
                maximum = spec.get("maximum")
                count = f"{spec.get('minimum')}..{maximum or '*'}"
            shape = _shape_label(shapes.get(modality))
            parts.append(f"{modality}×{count}{shape}")
        transport = value.get("transport") or "?"
        return "+".join(parts) + f" ({transport})"

    def outputs(task: dict[str, Any]) -> str:
        cardinality = task.get("output_cardinality") or {}
        shapes = task.get("output_shapes") or {}
        return "+".join(
            f"{modality}×{cardinality.get(modality, '?')}"
            f"{_shape_label(shapes.get(modality))}"
            for modality in task.get("output_modalities") or []
        )

    def _shape_label(value: Any) -> str:
        if not isinstance(value, dict):
            return ""
        dimensions = value.get("dimensions")
        if not isinstance(dimensions, list):
            return ""
        labels = []
        for dimension in dimensions:
            if not isinstance(dimension, dict):
                return ""
            minimum = dimension.get("minimum")
            maximum = dimension.get("maximum")
            label = dimension.get("label")
            if minimum == maximum:
                rendered = str(minimum)
            else:
                rendered = f"{minimum}..{maximum or '*'}"
            labels.append(f"{label}={rendered}" if label else rendered)
        return "[" + ",".join(labels) + "]"

    def tier_label(tier: dict[str, Any]) -> str:
        evidence = tier.get("evidence")
        return tier["status"] + (f" ({evidence})" if evidence else "")

    rows = []
    for model in report["models"]:
        for task in model["tasks"]:
            sources = sorted(
                {
                    source
                    for tier in task["tiers"].values()
                    for source in tier.get("data_sources") or []
                }
            )
            blockers = []
            for tier_name, tier in task["tiers"].items():
                if tier["status"] in {"planned", "undeclared"}:
                    detail = (
                        tier.get("blocked_by") or tier.get("reason") or "undeclared"
                    )
                    blockers.append(f"{tier_name}:{detail}")
            rows.append(
                [
                    model["name"],
                    task["id"],
                    signature(task),
                    outputs(task),
                    tier_label(task["tiers"]["accuracy"]),
                    tier_label(task["tiers"]["functional"]),
                    tier_label(task["tiers"]["performance"]),
                    ", ".join(sources) or "-",
                    "; ".join(blockers) or "-",
                ]
            )
    lines = [
        "# CI capability coverage",
        "",
        (
            f"Valid: `{report['valid']}` · Complete: `{report['complete']}` · "
            f"Models: `{report['model_count']}` · Tasks: `{report['task_count']}` · "
            f"Strict issues: `{len(report.get('strict_issues') or [])}`"
        ),
        "",
        (
            "Baseline ready: "
            f"`{report['baseline_readiness']['ready']}` · Active: "
            f"`{report['baseline_readiness']['ready_run_count']}/"
            f"{report['baseline_readiness']['required_run_count']}` · Missing: "
            f"`{report['baseline_readiness']['missing_run_count']}` · "
            f"Catalog errors: "
            f"`{report['baseline_readiness']['catalog_error_count']}`"
        ),
        "",
        (
            "Benchmark ready: "
            f"`{report['benchmark_readiness']['ready']}` · Tasks: "
            f"`{report['benchmark_readiness']['ready_task_count']}/"
            f"{report['benchmark_readiness']['task_count']}` · Issues: "
            f"`{report['benchmark_readiness']['issue_count']}` · Policy: "
            f"sources≥{report['benchmark_readiness']['policy']['minimum_benchmarks_per_task']}, "
            f"accuracy cases≥{report['benchmark_readiness']['policy']['minimum_accuracy_cases']}, "
            f"performance concurrency≥"
            f"{report['benchmark_readiness']['policy']['minimum_performance_concurrency']}"
        ),
        "",
        "| Model | Task | Input signature | Output | Accuracy | Functional | Performance | Data sources | Blocker |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    lines.extend(["", "## Baseline readiness", ""])
    readiness = report["baseline_readiness"]
    if readiness["runs"]:
        lines.extend(
            [
                "| Model | Tier | Covered run | Status | Catalog | Active key |",
                "|---|---|---|---|---|---|",
            ]
        )
        for run in readiness["runs"]:
            keys = ", ".join(item["key"] for item in run["active"]) or "-"
            lines.append(
                "| "
                + " | ".join(
                    cell(value)
                    for value in (
                        run["model"],
                        run["tier"],
                        run["run"],
                        run["status"],
                        run["catalog"],
                        keys,
                    )
                )
                + " |"
            )
    else:
        lines.append("No covered accuracy or performance run requires a baseline.")
    if readiness["catalog_errors"]:
        lines.extend(["", "Catalog errors:", ""])
        lines.extend(f"- {error}" for error in readiness["catalog_errors"])
    lines.extend(["", "## Benchmark readiness", ""])
    benchmark = report["benchmark_readiness"]
    if benchmark["issues"]:
        lines.extend(
            [
                "| Model | Task | Tier | Run | Code | Detail |",
                "|---|---|---|---|---|---|",
            ]
        )
        for issue in benchmark["issues"]:
            lines.append(
                "| "
                + " | ".join(
                    cell(value)
                    for value in (
                        issue["model"],
                        issue["task"],
                        issue.get("tier"),
                        issue.get("run"),
                        issue["code"],
                        issue["message"],
                    )
                )
                + " |"
            )
    else:
        lines.append("Every supported task satisfies the benchmark readiness policy.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--examples-root",
        default="omni_flow/examples",
        help="repository-relative root recursively scanned for ci.yaml",
    )
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--fail-on-status", action="append", default=[])
    parser.add_argument(
        "--strict",
        action="store_true",
        help="reject deprecated/inferred coverage and incomplete accuracy evidence",
    )
    parser.add_argument("--minimum-benchmarks-per-task", type=int, default=2)
    parser.add_argument("--minimum-accuracy-cases", type=int, default=16)
    parser.add_argument("--minimum-performance-concurrency", type=int, default=4)
    parser.add_argument(
        "--require-benchmark-readiness",
        action="store_true",
        help="make benchmark depth/readiness gaps fail the coverage command",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args(argv)
    root = args.repository_root.resolve()
    manifests = sorted((root / args.examples_root).rglob("ci.yaml"))
    stages = [
        {"manifest": path.resolve().relative_to(root).as_posix()} for path in manifests
    ]
    report = build_coverage_report(
        root,
        stages,
        require_declared=not args.allow_missing,
        fail_on_status=args.fail_on_status,
        strict=args.strict,
        minimum_benchmarks_per_task=args.minimum_benchmarks_per_task,
        minimum_accuracy_cases=args.minimum_accuracy_cases,
        minimum_performance_concurrency=args.minimum_performance_concurrency,
        require_benchmark_readiness=args.require_benchmark_readiness,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(
            render_coverage_markdown(report), encoding="utf-8"
        )
    print(rendered)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
