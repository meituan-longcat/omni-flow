"""Suite runner that combines planning, deployment lifecycle, and artifacts."""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import socket
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from omni_flow.compute_flow.llm.vla.contracts import (
    ActionResponse,
    VLAContractError,
)

from .artifacts import ArtifactStore
from .comparisons.artifacts import write_retained_case_manifest
from .comparisons.consistency import evaluate_accuracy_consistency
from .baseline import (
    BaselineStore,
    baseline_key,
    current_git_sha,
    finalize_prepared_updates,
)
from .cases import load_benchmark_cases, render_case_request, split_case_metadata
from .cleanup import cleanup_runtime, wait_for_local_ports_released
from .context import RunContext
from .executor import (
    BindingExecutor,
    CommandExecutionError,
    Executor,
    NodeBinding,
    render_node_variables,
)
from .lifecycle import DeploymentLifecycle
from .log_analysis import LogAnalysisConfig, LogRule, analyze_logs
from .concurrent import run_concurrent
from .manifest import (
    LogAnalysisSpec,
    Manifest,
    validate_deployment_environment,
    validate_run_environment,
)
from .managed_redis import FORBIDDEN_REDIS_PORTS, ManagedRedis
from .mixed_schedule import build_schedule
from .manual_review import write_manual_review
from .owned_ray_tmp import OwnedRayTempDirectory
from .owned_shm import OwnedSharedMemory
from .media import (
    canonicalize_audio,
    canonicalize_images,
    canonicalize_videos,
    changed_media,
    discover_media,
    materialize_response_media,
    snapshot_media,
)
from .metrics import (
    LOWER_IS_BETTER,
    aggregate_performance,
    compare_performance_baseline,
    evaluate_metric_contracts,
    statistics,
)
from .protocol import (
    NDJSONClient,
    ProtocolError,
    canonical_text,
    validate_command_stdout,
    write_response_artifacts,
)
from .progress import DatasetProgress
from .quality import evaluate_quality
from .request_queue import CIRequestQueue
from .evaluators import (
    EvaluationContext,
    evaluate,
    evaluate_accuracy_tolerance,
    load_evaluator_plugins,
)
from .planner import ExecutionPlan, RunInstance, SuitePlan, build_execution_plan
from .workload_profile import profile_parallelism


def _xml_safe_text(value: Any) -> str:
    """Return XML 1.0-safe diagnostic text without losing printable logs."""

    text = str(value)
    return "".join(
        (
            character
            if (
                character in "\t\n\r"
                or "\u0020" <= character <= "\ud7ff"
                or "\ue000" <= character <= "\ufffd"
                or "\U00010000" <= character <= "\U0010ffff"
            )
            else "\ufffd"
        )
        for character in text
    )


from .resources import ResourceAllocator, ResourceInventory


class LogAnalysisFailure(RuntimeError):
    """A run-owned log exceeded its configured blocking allowance."""


def _command_stress_report(case_dir: Path) -> tuple[Path, dict] | None:
    """Return the unique structured command-stress report owned by a case."""

    resolved_case = case_dir.resolve()
    fixed_candidates = (
        case_dir / "outputs/performance.json",
        case_dir / "metrics/performance-source.json",
        case_dir / "metrics/benchmark.json",
    )
    candidates = list(fixed_candidates)
    outputs = case_dir / "outputs"
    if outputs.is_dir():
        candidates.extend(sorted(outputs.glob("*.json")))
    sources: list[tuple[Path, dict]] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate.is_symlink():
            raise ValueError(
                f"structured command report must not be a symlink: {candidate}"
            )
        source = candidate.resolve()
        try:
            source.relative_to(resolved_case)
        except ValueError as error:
            raise ValueError(
                f"structured command report escapes its case: {source}"
            ) from error
        if source in seen or not source.is_file():
            continue
        seen.add(source)
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"structured command report is unreadable: {source}"
            ) from error
        if (
            isinstance(report, dict)
            and report.get("tool") == "omni_flow_command_stress"
        ):
            sources.append((source, report))
    if not sources:
        return None
    if any(report != sources[0][1] for _, report in sources[1:]):
        raise ValueError(
            "conflicting command-stress reports found for one case: "
            + ", ".join(str(path) for path, _ in sources)
        )
    return sources[0]


def _command_stress_media_request_count(case_dir: Path) -> int | None:
    """Return the closed command-stress measurement cardinality for a case.

    Output cardinality in the manifest is a per-request API contract.  The
    command-stress driver stores every measured request below one case, so its
    structured report is the only authority allowed to scale that contract.
    The stress driver is used by both accuracy and performance cases. Other
    clients retain the historical single-response behavior.
    """

    located = _command_stress_report(case_dir)
    if located is None:
        return None
    source, report = located

    requests = report.get("requests")
    policy = report.get("measurement_policy")
    valid = (
        type(requests) is int
        and requests > 0
        and report.get("passed") is True
        and report.get("count") == requests
        and report.get("success_count") == requests
        and report.get("measured_failure_count") == 0
        and isinstance(policy, dict)
        and policy.get("warmup_excluded_from_samples") is True
        and policy.get("warmup_excluded_from_wall_time") is True
        and policy.get("measured_request_count") == requests
    )
    if not valid:
        raise ValueError(
            "command-stress media cardinality requires a complete, successful "
            "measured-request report"
        )
    return requests


def _measured_media_request_count(case_dir: Path) -> int:
    """Compatibility wrapper for aggregate media-cardinality calculation."""

    stress_count = _command_stress_media_request_count(case_dir)
    if stress_count is not None:
        return stress_count
    generated_batch = _generated_media_batch(case_dir)
    return generated_batch[0] if generated_batch is not None else 1


def _generated_media_batch(
    case_dir: Path,
) -> tuple[int, list[Path], dict[Path, dict[str, Any]]] | None:
    """Return measured outputs from a structured generation benchmark.

    Dataset benchmarks retain one client copy and one service-owned source for
    every response, plus warmup media. Their generated-samples manifest is the
    authority for the measured set; filesystem discovery alone would count all
    of those files as independent API outputs.
    """

    resolved_case = case_dir.resolve()
    outputs = case_dir / "outputs"
    if not outputs.is_dir():
        return None
    candidates: list[tuple[Path, dict]] = []
    for path in sorted(outputs.rglob("summary.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"structured generation summary is unreadable: {path}"
            ) from error
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("measurement_policy"), dict) and isinstance(
            payload.get("generated_samples"), str
        ):
            candidates.append((path, payload))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError(
            "multiple structured generation summaries found for one case: "
            + ", ".join(str(path) for path, _ in candidates)
        )

    summary_path, summary = candidates[0]
    policy = summary["measurement_policy"]
    count = policy.get("measured_request_count")
    valid = (
        type(count) is int
        and count > 0
        and policy.get("warmup_excluded_from_samples") is True
        and policy.get("warmup_excluded_from_wall_time") is True
        and summary.get("measured_request_count") == count
        and summary.get("sample_count") == count
        and summary.get("success_count") == count
        and summary.get("failure_count") == 0
    )
    if not valid:
        raise ValueError(
            "generated-media cardinality requires a complete, successful "
            f"measured benchmark summary: {summary_path}"
        )

    manifest_path = Path(summary["generated_samples"])
    if not manifest_path.is_absolute():
        manifest_path = summary_path.parent / manifest_path
    manifest_path = manifest_path.resolve(strict=True)
    try:
        manifest_path.relative_to(resolved_case)
    except ValueError as error:
        raise ValueError(
            f"generated-samples manifest escapes its case: {manifest_path}"
        ) from error
    if manifest_path.is_symlink():
        raise ValueError(
            f"generated-samples manifest must not be a symlink: {manifest_path}"
        )

    rows: list[dict] = []
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid generated-samples JSONL at {manifest_path}:{line_number}"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(
                f"generated-samples row is not an object at {manifest_path}:{line_number}"
            )
        rows.append(row)
    if len(rows) != count:
        raise ValueError(
            "generated-samples row count differs from measured_request_count: "
            f"expected {count}, observed {len(rows)}"
        )

    selected: list[Path] = []
    metadata_by_path: dict[Path, dict[str, Any]] = {}
    identities: set[str] = set()
    for row in rows:
        identity = str(row.get("sample_id") or "").strip()
        raw_path = row.get("path")
        if not identity or identity in identities or not isinstance(raw_path, str):
            raise ValueError(
                "generated-samples rows require unique sample_id and string path"
            )
        media_path = Path(raw_path)
        if not media_path.is_absolute():
            media_path = manifest_path.parent / media_path
        media_path = media_path.resolve(strict=True)
        try:
            media_path.relative_to(resolved_case)
        except ValueError as error:
            raise ValueError(
                f"generated sample escapes its case: {media_path}"
            ) from error
        if media_path.is_symlink() or not media_path.is_file():
            raise ValueError(f"generated sample is not a regular file: {media_path}")
        identities.add(identity)
        selected.append(media_path)
        metadata = dict(row)
        conditioning_media = []
        raw_inputs = row.get("input_paths", [])
        if not isinstance(raw_inputs, list) or any(
            not isinstance(item, str) for item in raw_inputs
        ):
            raise ValueError("generated-samples input_paths must be a string list")
        for raw_input in raw_inputs:
            input_path = Path(raw_input)
            if input_path.is_absolute():
                raise ValueError(
                    f"generated sample conditioning media must be relative: {raw_input}"
                )
            resolved_input = (manifest_path.parent / input_path).resolve(strict=True)
            try:
                resolved_input.relative_to(resolved_case)
            except ValueError as error:
                raise ValueError(
                    "generated sample conditioning media escapes its case: "
                    f"{resolved_input}"
                ) from error
            if resolved_input.is_symlink() or not resolved_input.is_file():
                raise ValueError(
                    "generated sample conditioning media is not a regular file: "
                    f"{resolved_input}"
                )
            conditioning_media.append(
                {
                    "path": resolved_input.relative_to(resolved_case).as_posix(),
                    "sha256": _streaming_file_sha256(resolved_input),
                    "size_bytes": resolved_input.stat().st_size,
                }
            )
        metadata["conditioning_media"] = conditioning_media
        metadata_by_path[media_path] = metadata
    if len(set(selected)) != count:
        raise ValueError("generated-samples paths must be unique")
    return count, selected, metadata_by_path


def _select_generated_batch_media_sources(
    case_dir: Path, media_sources: list[Path]
) -> list[Path] | None:
    """Select only measured benchmark outputs from the command media delta."""

    batch = _generated_media_batch(case_dir)
    if batch is None:
        return None
    _, expected, _ = batch
    changed = {Path(path).resolve(): Path(path) for path in media_sources}
    missing = [path for path in expected if path.resolve() not in changed]
    if missing:
        raise ValueError(
            "generated benchmark manifest references media outside the command "
            "delta: " + ", ".join(str(path) for path in missing)
        )
    return [changed[path.resolve()] for path in expected]


def _attach_generated_sample_metadata(
    case_dir: Path,
    run_root: Path,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach dataset prompt/reference/edit inputs to canonical media records."""

    batch = _generated_media_batch(case_dir)
    if batch is None:
        return records
    _, _, metadata_by_path = batch
    enriched = []
    for record in records:
        source = (run_root / str(record.get("source_path", ""))).resolve()
        metadata = metadata_by_path.get(source)
        if metadata is None:
            raise ValueError(
                "canonical generated media has no structured sample metadata: "
                f"{source}"
            )
        prompt = metadata.get("prompt")
        reference = metadata.get("reference")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("generated sample prompt must be a nonempty string")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("generated sample reference must be a nonempty string")
        enriched.append(
            {
                **record,
                "prompt": prompt,
                "reference": reference,
                "conditioning_media": metadata["conditioning_media"],
            }
        )
    return enriched


def _command_stress_action_values(case_dir: Path) -> list[Mapping[str, Any]]:
    """Load one validated action payload for every measured stress request."""

    located = _command_stress_report(case_dir)
    if located is None:
        return []
    request_count = _command_stress_media_request_count(case_dir)
    assert request_count is not None
    report = located[1]
    results = sorted(
        report.get("results") or [], key=lambda item: int(item.get("request_id", -1))
    )
    if len(results) != request_count or [
        int(item.get("request_id", -1)) for item in results
    ] != list(range(request_count)):
        raise ValueError(
            "command-stress action extraction requires dense measured request IDs"
        )
    resolved_case = case_dir.resolve()
    values = []
    for result in results:
        request_dir = Path(str(result.get("request_dir", ""))).resolve(strict=True)
        request_dir.relative_to(resolved_case)
        source = request_dir / "actions.json"
        if source.is_symlink():
            raise ValueError(f"command action payload must not be a symlink: {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"command action payload is not an object: {source}")
        values.append(payload)
    return values


class SuiteRunner:
    def __init__(
        self,
        manifest: Manifest,
        context: RunContext,
        *,
        executor: Executor | None = None,
        inventory: Mapping[str, NodeBinding] | None = None,
        resource_inventory: ResourceInventory | None = None,
        baseline_root: str | Path | None = None,
        record_baselines: bool = False,
        baseline_mode: str | None = None,
        defer_baseline_updates: bool = False,
        defer_model_judges: bool = False,
        defer_accuracy_consistency: bool = False,
        baseline_source_state: Mapping[str, object] | None = None,
        workload_profile: str = "standard",
        git_sha: str | None = None,
    ) -> None:
        self.manifest = manifest
        self.context = context
        self.store = ArtifactStore(context)
        self.executor = executor or BindingExecutor()
        self.inventory = dict(inventory or {})
        self.resource_inventory = resource_inventory
        selected_mode = baseline_mode or ("capture" if record_baselines else "compare")
        if selected_mode not in {"compare", "capture", "update"}:
            raise ValueError(f"unsupported baseline mode: {selected_mode!r}")
        if record_baselines and selected_mode != "capture":
            raise ValueError(
                "record_baselines is a compatibility alias for baseline_mode='capture'"
            )
        if selected_mode in {"capture", "update"} and baseline_root is None:
            raise ValueError(f"baseline mode {selected_mode!r} requires baseline_root")
        self.baseline_mode = selected_mode
        if workload_profile not in {"standard", "quick", "release"}:
            raise ValueError(f"unsupported workload profile: {workload_profile!r}")
        self.workload_profile = workload_profile
        self.record_baselines = selected_mode == "capture"
        self.defer_baseline_updates = bool(defer_baseline_updates)
        self.defer_model_judges = bool(defer_model_judges)
        self.defer_accuracy_consistency = bool(defer_accuracy_consistency)
        self.baseline_source_state = (
            dict(baseline_source_state) if baseline_source_state is not None else None
        )
        self.baseline_store = (
            BaselineStore(
                baseline_root,
                audit_root=(
                    self.store.run_root / "baseline-audit"
                    if selected_mode in {"capture", "update"}
                    else None
                ),
            )
            if baseline_root
            else None
        )
        self.git_sha = (
            git_sha or current_git_sha()
            if selected_mode in {"capture", "update"}
            else None
        )
        self._owned_service_started = False
        self._managed_redis: ManagedRedis | None = None
        self._managed_redis_resets: list[dict] = []
        self._owned_shm: OwnedSharedMemory | None = None
        self._owned_ray_tmp: OwnedRayTempDirectory | None = None
        self._request_queue: CIRequestQueue | None = None
        self._request_queue_reports: dict[str, dict[str, Any]] = {}
        # Capture is deliberately two-phase.  Suite evaluation prepares an
        # immutable candidate payload, but no baseline file is created until
        # every run and every owned lifecycle/cleanup step has succeeded.
        self._pending_baseline_captures: list[dict] = []
        load_evaluator_plugins(self.manifest.runtime.evaluator_plugins)

    def run(
        self,
        level: str,
        *,
        trigger: str | None = None,
        dry_run: bool = False,
        suite_ids: list[str] | None = None,
        reuse_deployments: bool = False,
        fail_fast: bool = False,
    ) -> dict:
        started = time.time()
        self._managed_redis_resets = []
        self._request_queue_reports = {}
        plan: ExecutionPlan | None = None
        summary = {
            "schema_version": "1.0",
            "run_id": self.context.run_id,
            "model": self.manifest.name,
            "variant": self.context.variant,
            "level": level,
            "trigger": trigger,
            "selected_suites": suite_ids or [],
            "execution": {
                "schedule": self.manifest.execution.schedule,
                "max_parallel_runs": self.manifest.execution.max_parallel_runs,
                "max_service_concurrency": (
                    self.manifest.execution.max_service_concurrency
                ),
                "modality_weights": dict(
                    sorted(self.manifest.execution.modality_weights.items())
                ),
                "order_artifact": "execution/schedule.json",
                "request_queue_artifact": "execution/request-queues.json",
            },
            "verdict": "failed",
            "failure": None,
            "suites": [],
            "cleanup": None,
            "managed_redis": {"enabled": False, "status": "not_required"},
            "owned_shm": {"enabled": False, "status": "not_required"},
            "owned_ray_tmp": {"enabled": False, "status": "not_required"},
            "baseline": {
                "mode": self.baseline_mode,
                "workload_profile": self.workload_profile,
                "root": str(self.baseline_store.root) if self.baseline_store else None,
                "deferred": self.baseline_mode == "update"
                and self.defer_baseline_updates,
            },
            "baseline_updates": [],
            "judge_phase": {
                "mode": "deferred_candidate" if self.defer_model_judges else "inline",
                "pending": False,
            },
        }
        try:
            if self.baseline_mode == "update" and not dry_run:
                self._validated_update_source()
            plan = build_execution_plan(
                self.manifest,
                level,
                trigger=trigger,
                variant=self.context.variant,
                suite_ids=suite_ids,
                allow_mixed_levels=reuse_deployments,
            )
            preflight_only = [
                suite.suite.id
                for suite in plan.suites
                if suite.suite.execution_mode == "preflight_only"
            ]
            if preflight_only:
                raise RuntimeError(
                    "preflight-only suites cannot execute model lifecycle: "
                    + ", ".join(preflight_only)
                )
            plan_data = _plan_dict(plan)
            managed_suite_ids = [
                suite.suite.id
                for suite in plan.suites
                if suite.deployment.uses_managed_redis()
            ]
            local_suite_ids = [
                suite.suite.id
                for suite in plan.suites
                if suite.deployment.strategy == "local"
            ]
            summary["managed_redis"] = {
                "enabled": bool(managed_suite_ids),
                "status": "planned" if managed_suite_ids else "not_required",
                "suites": managed_suite_ids,
                "host": "127.0.0.1" if managed_suite_ids else None,
                "port": None,
                "port_policy": "dynamic" if managed_suite_ids else None,
                "forbidden_ports": sorted(FORBIDDEN_REDIS_PORTS),
                "lifecycle_policy": (
                    "reset_between_deployments" if managed_suite_ids else None
                ),
                "resets": self._managed_redis_resets,
            }
            summary["owned_shm"] = {
                "enabled": bool(local_suite_ids),
                "status": "planned" if local_suite_ids else "not_required",
                "suites": local_suite_ids,
                "path_policy": "run_id_scoped" if local_suite_ids else None,
            }
            summary["owned_ray_tmp"] = {
                "enabled": bool(local_suite_ids),
                "status": "planned" if local_suite_ids else "not_required",
                "suites": local_suite_ids,
                "path_policy": (
                    "short_digest_and_exact_marker" if local_suite_ids else None
                ),
            }
            if self.resource_inventory is not None:
                allocations = {}
                for suite in plan.suites:
                    suite_allocations = ResourceAllocator(
                        self.resource_inventory
                    ).allocate(
                        list(suite.deployment.nodes),
                        transport=(
                            "local" if suite.deployment.strategy == "local" else None
                        ),
                    )
                    allocations[suite.suite.id] = [
                        asdict(item) for item in suite_allocations
                    ]
                plan_data["resource_allocations"] = allocations
            self.store.atomic_write_json(self.store.run_root / "plan.json", plan_data)
            if dry_run:
                summary["verdict"] = "planned"
                summary["suite_count"] = len(plan.suites)
                summary["suites"] = [
                    {
                        "suite_id": suite.suite.id,
                        "verdict": "planned",
                        "failure": None,
                        "performance_regression": None,
                        "accuracy_regression": None,
                        "log_analysis": [],
                        "runs": [],
                    }
                    for suite in plan.suites
                ]
                self._finalize_run_gates(summary, plan=plan)
                return self._finalize_summary(summary, started)
            for suite in plan.suites:
                validate_deployment_environment(suite.deployment)
                for run in suite.suite.runs:
                    validate_run_environment(run)
            if local_suite_ids:
                self._owned_shm = OwnedSharedMemory(self.store)
                summary["owned_shm"] = {
                    **self._owned_shm.start(),
                    "suites": local_suite_ids,
                    "path_policy": "run_id_scoped",
                }
                self._owned_ray_tmp = OwnedRayTempDirectory(self.store)
                summary["owned_ray_tmp"] = {
                    **self._owned_ray_tmp.start(),
                    "suites": local_suite_ids,
                    "path_policy": "short_digest_and_exact_marker",
                }
            if managed_suite_ids:
                self._managed_redis = ManagedRedis(self.store)
                summary["managed_redis"] = {
                    **self._managed_redis.start(),
                    "suites": managed_suite_ids,
                    "port_policy": "dynamic",
                    "forbidden_ports": sorted(FORBIDDEN_REDIS_PORTS),
                    "lifecycle_policy": "reset_between_deployments",
                    "resets": self._managed_redis_resets,
                }
            runtime_env = self._runtime_environment()
            self._runtime_setup(runtime_env=runtime_env)
            suite_results: list[dict] = []
            if reuse_deployments:
                deployment_groups: list[list[SuitePlan]] = []
                for suite in plan.suites:
                    # A per-run suite is an explicit model/cache lifecycle
                    # boundary.  Do not fold it into the deployment-reuse
                    # group: doing so routes it through _run_shared_deployment
                    # and silently turns all of its runs into one concurrent
                    # mixed batch behind a single service.
                    if suite.suite.restart_policy == "per_run":
                        deployment_groups.append([suite])
                    elif (
                        deployment_groups
                        and deployment_groups[-1][0].suite.restart_policy
                        != "per_run"
                        and deployment_groups[-1][0].suite.deployment
                        == suite.suite.deployment
                    ):
                        deployment_groups[-1].append(suite)
                    else:
                        deployment_groups.append([suite])
                for group_index, group in enumerate(deployment_groups):
                    if group_index and self._managed_redis is not None:
                        previous = deployment_groups[group_index - 1][-1]
                        current = group[0]
                        if current.deployment.uses_managed_redis():
                            reset = self._managed_redis.reset_database(
                                boundary=(
                                    f"{previous.suite.deployment}->"
                                    f"{current.suite.deployment}"
                                )
                            )
                            self._managed_redis_resets.append(reset)
                    if group[0].suite.restart_policy == "per_run":
                        group_results = self._run_per_run_deployment(
                            group[0], fail_fast=fail_fast
                        )
                    else:
                        group_results = self._run_shared_deployment(
                            group, fail_fast=fail_fast
                        )
                    suite_results.extend(group_results)
                    if fail_fast and any(
                        item["verdict"] == "failed" for item in group_results
                    ):
                        remaining = [
                            suite
                            for later_group in deployment_groups[group_index + 1 :]
                            for suite in later_group
                        ]
                        suite_results.extend(
                            self._not_run_suite(
                                suite,
                                "model execution stopped after the first anomaly",
                            )
                            for suite in remaining
                        )
                        break
            else:
                previous_managed_suite: str | None = None
                for suite in plan.suites:
                    if (
                        previous_managed_suite is not None
                        and suite.deployment.uses_managed_redis()
                    ):
                        # _run_suite has already stopped the preceding deployment.
                        # Clear its private control/session namespace before any
                        # process belonging to the next suite starts.
                        reset = self._managed_redis.reset_database(
                            boundary=f"{previous_managed_suite}->{suite.suite.id}"
                        )
                        self._managed_redis_resets.append(reset)
                    result = self._run_suite(suite, fail_fast=fail_fast)
                    suite_results.append(result)
                    if suite.deployment.uses_managed_redis():
                        previous_managed_suite = suite.suite.id
                    if fail_fast and result["verdict"] == "failed":
                        suite_results.extend(
                            self._not_run_suite(
                                remaining,
                                "model execution stopped after the first anomaly",
                            )
                            for remaining in plan.suites[len(suite_results) :]
                        )
                        break
            summary["suites"] = suite_results
            summary["verdict"] = (
                "passed"
                if all(item["verdict"] == "passed" for item in summary["suites"])
                else "failed"
            )
        except Exception as error:
            summary["failure"] = str(error)
            summary["failure_category"] = _failure_category(error)
        finally:
            if not dry_run:
                try:
                    summary["cleanup"] = self._runtime_cleanup(
                        run_cleanup_command=self._owned_service_started,
                        plan=plan,
                    )
                    if not summary["cleanup"].get("passed", False):
                        summary["verdict"] = "failed"
                        summary["failure"] = summary["failure"] or summary[
                            "cleanup"
                        ].get("error", "runtime cleanup failed")
                except Exception as error:
                    summary["cleanup"] = {"passed": False, "error": str(error)}
                    summary["verdict"] = "failed"
                    summary["failure"] = (
                        summary["failure"] or f"runtime cleanup failed: {error}"
                    )
                if self._managed_redis is not None:
                    try:
                        redis_report = self._managed_redis.stop()
                        summary["managed_redis"] = {
                            **summary["managed_redis"],
                            **redis_report,
                        }
                    except Exception as error:
                        summary["managed_redis"] = {
                            **summary["managed_redis"],
                            "status": "cleanup_failed",
                            "error": str(error),
                        }
                        summary["verdict"] = "failed"
                        summary["failure"] = summary["failure"] or (
                            f"managed Redis cleanup failed: {error}"
                        )
                if self._owned_shm is not None:
                    try:
                        shm_report = self._owned_shm.stop()
                        summary["owned_shm"] = {
                            **summary["owned_shm"],
                            **shm_report,
                        }
                    except Exception as error:
                        summary["owned_shm"] = {
                            **summary["owned_shm"],
                            "status": "cleanup_failed",
                            "error": str(error),
                        }
                        summary["verdict"] = "failed"
                        summary["failure"] = summary["failure"] or (
                            f"owned shared-memory cleanup failed: {error}"
                        )
                if self._owned_ray_tmp is not None:
                    try:
                        ray_tmp_report = self._owned_ray_tmp.stop()
                        summary["owned_ray_tmp"] = {
                            **summary["owned_ray_tmp"],
                            **ray_tmp_report,
                        }
                    except Exception as error:
                        summary["owned_ray_tmp"] = {
                            **summary["owned_ray_tmp"],
                            "status": "cleanup_failed",
                            "error": str(error),
                        }
                        summary["verdict"] = "failed"
                        summary["failure"] = summary["failure"] or (
                            f"owned Ray temporary cleanup failed: {error}"
                        )
        # Global performance aggregation and generated-media inventory are
        # gates, not presentation.  They must run before a capture/update can
        # mutate any baseline; summary/JUnit rendering remains the final,
        # single write step.
        self._finalize_run_gates(summary, plan=plan)
        if not dry_run and self.baseline_mode in {"capture", "update"}:
            try:
                self._finalize_baseline_captures(summary)
            except Exception as error:
                summary["verdict"] = "failed"
                summary["failure"] = summary["failure"] or (
                    f"baseline capture failed: {error}"
                )
                summary["failure_category"] = _failure_category(error)
        return self._finalize_summary(summary, started)

    def _finalize_baseline_captures(self, summary: dict) -> None:
        """Capture/prepare baselines only after the complete model run is clean."""
        if not self._pending_baseline_captures:
            return
        failed_runs = [
            run.get("run_instance_id", "unknown")
            for suite in summary.get("suites", [])
            for run in suite.get("runs", [])
            if run.get("verdict") != "passed"
        ]
        cleanup_passed = bool(
            summary.get("cleanup") and summary["cleanup"].get("passed") is True
        )
        infrastructure_stopped = all(
            not report.get("enabled")
            or report.get("status") in {"stopped", "not_required", "not_started"}
            for report in (
                summary.get("managed_redis", {}),
                summary.get("owned_shm", {}),
                summary.get("owned_ray_tmp", {}),
            )
        )
        suites_passed = all(
            suite.get("verdict") == "passed" for suite in summary.get("suites", [])
        )
        allowed = (
            summary.get("verdict") == "passed"
            and suites_passed
            and not failed_runs
            and cleanup_passed
            and infrastructure_stopped
        )
        deferred_judge_candidate = (
            summary.get("verdict") == "planned"
            and self.defer_model_judges
            and summary.get("judge_phase", {}).get("pending") is True
            and suites_passed
            and not failed_runs
            and cleanup_passed
            and infrastructure_stopped
        )
        if deferred_judge_candidate:
            candidates = []
            for pending in self._pending_baseline_captures:
                artifact_path = pending.get("artifact_path")
                relative_artifact = None
                if artifact_path is not None:
                    relative_artifact = (
                        Path(artifact_path)
                        .resolve()
                        .relative_to(self.store.run_root.resolve())
                        .as_posix()
                    )
                candidates.append(
                    {
                        "kind": pending["kind"],
                        "key": pending["key"],
                        "metrics": pending["metrics"],
                        "dimensions": pending["dimensions"],
                        "metadata": pending["metadata"],
                        "metric_policies": pending.get("metric_policies", {}),
                        "artifact_path": relative_artifact,
                    }
                )
                result = pending["result"]
                result.update(
                    {
                        "capture": None,
                        "status": "deferred_judge",
                        "capture_skipped_reason": (
                            "baseline candidate is retained until every blocking "
                            "deferred judge passes"
                        ),
                    }
                )
            payload = {
                "schema_version": "1.0",
                "status": "pending_judges",
                "run_id": self.context.run_id,
                "model": self.manifest.name,
                "baseline_git_sha": self.git_sha,
                "baseline_mode": self.baseline_mode,
                "baseline_root": str(self.baseline_store.root),
                "audit_root": str(self.baseline_store.audit_root),
                "candidates": candidates,
            }
            destination = self.store.run_root / "deferred-baseline-candidates.json"
            self.store.atomic_write_json(destination, payload)
            summary.setdefault("baseline", {})["deferred_candidates"] = (
                destination.relative_to(self.store.run_root).as_posix()
            )
            summary["baseline"]["deferred_candidates_sha256"] = _streaming_file_sha256(
                destination
            )
            self._pending_baseline_captures.clear()
            return
        if not allowed:
            reason = (
                "baseline capture/update requires every run, log gate, deployment "
                "lifecycle, and "
                "cleanup step to pass"
            )
            for pending in self._pending_baseline_captures:
                result = pending["result"]
                result.update(
                    {
                        "capture": None,
                        "status": (
                            "update_skipped"
                            if self.baseline_mode == "update"
                            else "capture_skipped"
                        ),
                        "capture_skipped_reason": reason,
                    }
                )
                if self.baseline_mode == "update":
                    summary["baseline_updates"].append(
                        {
                            "kind": pending["kind"],
                            "key": pending["key"],
                            "status": "skipped",
                            "updated": False,
                            "would_update": False,
                            "reason": reason,
                        }
                    )
                artifact_path = pending.get("artifact_path")
                if artifact_path is not None:
                    self.store.atomic_write_json(artifact_path, result)
            if summary.get("verdict") == "passed":
                summary["verdict"] = "failed"
                suffix = f"; non-passing runs: {failed_runs}" if failed_runs else ""
                summary["failure"] = summary.get("failure") or reason + suffix
            self._pending_baseline_captures.clear()
            return

        if self.baseline_store is None:
            raise ValueError("baseline capture/update requires baseline_root")

        if self.baseline_mode == "update":
            prepared: list[tuple[dict, dict[str, object]]] = []
            for pending in self._pending_baseline_captures:
                policies = pending.get("metric_policies", {})
                if not policies:
                    decision: dict[str, object] = {
                        "kind": pending["kind"],
                        "key": pending["key"],
                        "status": "not_applicable",
                        "updated": False,
                        "would_update": False,
                        "reason": "no blocking metric is eligible for baseline update",
                    }
                else:
                    decision = self.baseline_store.prepare_update(
                        kind=pending["kind"],
                        key=pending["key"],
                        git_sha=self.git_sha,
                        metrics=pending["metrics"],
                        dimensions=pending["dimensions"],
                        metadata=pending["metadata"],
                        metric_policies=policies,
                        candidate_id=self.context.run_id,
                    )
                prepared.append((pending, decision))

            decisions_to_finalize = [
                str(decision["decision"])
                for _, decision in prepared
                if decision.get("status") in {"prepared", "not_better"}
            ]
            finalized_by_decision: dict[str, dict] = {}
            if decisions_to_finalize and not self.defer_baseline_updates:
                finalized_by_decision = {
                    str(item["decision"]): item
                    for item in finalize_prepared_updates(decisions_to_finalize)
                }
            for pending, prepared_decision in prepared:
                decision_path = prepared_decision.get("decision")
                decision = finalized_by_decision.get(
                    str(decision_path), prepared_decision
                )
                result = pending["result"]
                result.update(
                    {
                        "capture": decision.get("candidate"),
                        "status": decision["status"],
                        "baseline_update": decision,
                    }
                )
                result.pop("capture_skipped_reason", None)
                summary["baseline_updates"].append(decision)
                artifact_path = pending.get("artifact_path")
                if artifact_path is not None:
                    self.store.atomic_write_json(artifact_path, result)
            self._pending_baseline_captures.clear()
            return

        for pending in self._pending_baseline_captures:
            capture_path = self.baseline_store.capture(
                kind=pending["kind"],
                key=pending["key"],
                git_sha=self.git_sha,
                metrics=pending["metrics"],
                dimensions=pending["dimensions"],
                metadata=pending["metadata"],
                metric_policies=pending.get("metric_policies"),
            )
            result = pending["result"]
            result.update(
                {
                    "capture": str(capture_path),
                    "status": "captured",
                }
            )
            result.pop("capture_skipped_reason", None)
            artifact_path = pending.get("artifact_path")
            if artifact_path is not None:
                self.store.atomic_write_json(artifact_path, result)
        self._pending_baseline_captures.clear()

    def _validated_update_source(self) -> dict[str, object]:
        state = (
            dict(self.baseline_source_state)
            if self.baseline_source_state is not None
            else _git_source_state(Path.cwd())
        )
        if state.get("dirty") is not False:
            raise ValueError(
                "baseline update requires a clean source worktree; dirty or "
                "unverifiable runs may only produce provisional artifacts"
            )
        if not re.fullmatch(r"[0-9A-Fa-f]{40}|[0-9A-Fa-f]{64}", self.git_sha):
            raise ValueError("baseline update requires an exact git commit SHA")
        source_sha = state.get("git_sha")
        if source_sha is not None and str(source_sha) != self.git_sha:
            raise ValueError(
                "baseline update git SHA does not match the validated source state"
            )
        return {**state, "git_sha": self.git_sha}

    def _finalize_run_gates(
        self,
        summary: dict,
        *,
        plan: ExecutionPlan | None,
    ) -> None:
        instances = (
            tuple(instance for suite in plan.suites for instance in suite.run_instances)
            if plan is not None
            else ()
        )
        try:
            consistency = self._evaluate_accuracy_consistency_gates(summary, instances)
            if consistency:
                summary["accuracy_consistency"] = consistency
                if any(item.get("status") == "failed" for item in consistency):
                    summary["verdict"] = "failed"
                    summary["failure"] = summary.get("failure") or (
                        "deployment accuracy consistency gate failed"
                    )
                    summary["failure_category"] = (
                        summary.get("failure_category") or "assertion"
                    )
        except Exception as error:
            summary["accuracy_consistency"] = [
                {"status": "failed", "error": str(error)}
            ]
            summary["verdict"] = "failed"
            summary["failure"] = summary.get("failure") or (
                f"deployment accuracy consistency gate failed: {error}"
            )
            summary["failure_category"] = summary.get("failure_category") or "assertion"
        performance_files, concurrency_files = self._performance_metric_files(instances)
        if performance_files or concurrency_files:
            try:
                summary["aggregate_performance"] = aggregate_performance(
                    performance_files,
                    self.store.run_root / "aggregate/performance.json",
                    concurrency_files,
                    allow_heterogeneous=True,
                )
            except Exception as error:
                summary["aggregate_error"] = str(error)
                summary["verdict"] = "failed"
        try:
            review = write_manual_review(self.store)
            summary["manual_review"] = {
                "json": "manual-review.json",
                "markdown": "manual-review.md",
                "artifact_count": review["artifact_count"],
                "warmup_excluded_count": review["warmup_excluded_count"],
                "judge_counts": review["judge_counts"],
                "manual_pending_count": review["manual_pending_count"],
            }
            failed_judges = review["judge_counts"]["failed"]
            missing_judges = review["judge_counts"]["missing"]
            # Pairwise performance judges retain an authenticated deferred
            # request, but are intentionally absent from the accuracy-oriented
            # manual-review inventory. The request itself is authoritative:
            # never mark a candidate complete while any deferred evaluator is
            # still waiting to run.
            pending_deferred_judges = len(
                list(
                    self.store.run_root.glob(
                        "cases/**/metrics/deferred-evaluations.json"
                    )
                )
            )
            if failed_judges:
                summary["verdict"] = "failed"
                detail = (
                    "generated media judge gate failed: "
                    f"{failed_judges} failed, {missing_judges} missing"
                )
                summary["failure"] = summary.get("failure") or detail
                summary["failure_category"] = (
                    summary.get("failure_category") or "assertion"
                )
            elif missing_judges or pending_deferred_judges:
                if self.defer_model_judges:
                    if summary.get("verdict") == "passed":
                        summary["verdict"] = "planned"
                    summary["judge_phase"] = {
                        "mode": "deferred_candidate",
                        "pending": True,
                        "missing_artifact_judgements": missing_judges,
                        "pending_deferred_requests": pending_deferred_judges,
                        "next_step": "release candidate resources and run pairwise judge",
                    }
                else:
                    summary["verdict"] = "failed"
                    detail = (
                        "generated media judge gate failed: "
                        f"0 failed, {missing_judges} missing"
                    )
                    summary["failure"] = summary.get("failure") or detail
                    summary["failure_category"] = (
                        summary.get("failure_category") or "assertion"
                    )
        except Exception as error:
            summary["manual_review"] = {"error": str(error)}
            summary["verdict"] = "failed"
            summary["failure"] = summary.get("failure") or (
                f"manual review inventory failed: {error}"
            )
            summary["failure_category"] = summary.get("failure_category") or "artifact"

    def _evaluate_accuracy_consistency_gates(
        self,
        summary: Mapping[str, Any],
        instances: tuple[RunInstance, ...] | list[RunInstance],
    ) -> list[dict[str, Any]]:
        """Run bootstrap-only, per-sample topology agreement checks."""

        if not self.manifest.accuracy_consistency:
            return []
        if summary.get("verdict") == "planned":
            return [
                {
                    "id": spec.id,
                    "status": "planned",
                    "passed": True,
                    "runs": list(spec.runs),
                }
                for spec in self.manifest.accuracy_consistency
            ]
        instances_by_reference: dict[str, list[RunInstance]] = {}
        for instance in instances:
            reference = f"{instance.suite_id}/{instance.run_id}"
            instances_by_reference.setdefault(reference, []).append(instance)
        suites_by_id = {
            str(item.get("suite_id")): item
            for item in summary.get("suites", [])
            if isinstance(item, Mapping)
        }
        reports: list[dict[str, Any]] = []
        for spec in self.manifest.accuracy_consistency:
            selected = [
                reference
                for reference in spec.runs
                if reference in instances_by_reference
            ]
            if not selected:
                reports.append(
                    {
                        "id": spec.id,
                        "status": "not_selected",
                        "passed": True,
                        "runs": list(spec.runs),
                    }
                )
                continue

            baseline_ready = True
            for reference in selected:
                suite_id, _ = reference.split("/", 1)
                regression = suites_by_id.get(suite_id, {}).get("accuracy_regression")
                if not isinstance(regression, Mapping) or regression.get(
                    "missing_baseline", True
                ):
                    baseline_ready = False
                    break
            if spec.bootstrap_only and baseline_ready:
                reports.append(
                    {
                        "id": spec.id,
                        "status": "not_required_separate_baselines",
                        "passed": True,
                        "runs": selected,
                    }
                )
                continue

            missing = sorted(set(spec.runs) - set(selected))
            if missing:
                if self.defer_accuracy_consistency:
                    reports.append(
                        {
                            "id": spec.id,
                            "status": "deferred_to_pipeline",
                            "passed": True,
                            "runs": selected,
                            "missing_runs": missing,
                        }
                    )
                    continue
                reports.append(
                    {
                        "id": spec.id,
                        "status": "failed",
                        "passed": False,
                        "runs": selected,
                        "missing_runs": missing,
                        "error": (
                            "initial topology baseline requires every equivalent "
                            "accuracy run in one model invocation"
                        ),
                    }
                )
                continue
            result_files: dict[str, Path] = {}
            for reference in spec.runs:
                selected_instances = instances_by_reference[reference]
                if len(selected_instances) != 1:
                    raise ValueError(
                        f"accuracy consistency {spec.id!r} requires exactly one "
                        f"instance of {reference!r}; observed "
                        f"{len(selected_instances)}"
                    )
                instance = selected_instances[0]
                result_files[reference] = (
                    self.store.case_dir(
                        instance.suite_id, instance.run_id, instance.iteration
                    )
                    / spec.result_path
                )
            report = evaluate_accuracy_consistency(spec, result_files)
            report["status"] = "passed" if report["passed"] else "failed"
            destination = (
                self.store.run_root
                / "aggregate"
                / "accuracy-consistency"
                / f"{spec.id}.json"
            )
            self.store.atomic_write_json(destination, report)
            reports.append(
                {
                    **report,
                    "artifact": destination.relative_to(self.store.run_root).as_posix(),
                }
            )
        return reports

    def _performance_metric_files(
        self,
        instances: tuple[RunInstance, ...] | list[RunInstance],
    ) -> tuple[list[Path], list[Path]]:
        """Return exact artifacts owned by runs with a PerformanceSpec."""

        performance_files: list[Path] = []
        concurrency_files: list[Path] = []
        for instance in instances:
            if instance.performance is None:
                continue
            case_dir = self.store.case_dir(
                instance.suite_id, instance.run_id, instance.iteration
            )
            performance = case_dir / "metrics/performance.json"
            concurrency = case_dir / "metrics/concurrency.json"
            if performance.is_file():
                performance_files.append(performance)
            if concurrency.is_file():
                concurrency_files.append(concurrency)
        return performance_files, concurrency_files

    def _finalize_summary(self, summary: dict, started: float) -> dict:
        summary["duration_ms"] = (time.time() - started) * 1000
        self.store.atomic_write_json(self.store.run_root / "summary.json", summary)
        self._write_junit(summary)
        self._write_summary_markdown(summary)
        return summary

    def _runtime_environment(self, plan: SuitePlan | None = None) -> dict[str, str]:
        environment: dict[str, str] = {}
        if self._owned_ray_tmp is not None and (
            plan is None or plan.deployment.strategy == "local"
        ):
            environment.update(self._owned_ray_tmp.environment)
        if self._owned_shm is not None and (
            plan is None or plan.deployment.strategy == "local"
        ):
            environment.update(self._owned_shm.environment)
        if self._managed_redis is not None and (
            plan is None or plan.deployment.uses_managed_redis()
        ):
            environment.update(self._managed_redis.environment)
        if self._request_queue is not None and (
            plan is None or plan.deployment.strategy == "local"
        ):
            environment.update(self._request_queue.environment)
        return environment

    def _runtime_setup(self, *, runtime_env: Mapping[str, str] | None = None):
        if (
            self.manifest.runtime.model_revision
            and "${" in self.manifest.runtime.model_revision
        ):
            raise EnvironmentError(
                "runtime.model_revision contains an unresolved environment value"
            )
        if self.manifest.runtime.setup:
            result = self.executor.run(
                self.manifest.runtime.setup,
                node=NodeBinding("runtime", socket.gethostname(), os.getcwd()),
                env=runtime_env,
                timeout_s=1800,
            )
            if not result.succeeded:
                raise CommandExecutionError("runtime_setup", result)
        unresolved = [
            path for path in self.manifest.runtime.model_ready_checks if "${" in path
        ]
        if unresolved:
            variables = sorted(
                {
                    item.split("}", 1)[0].split(":-", 1)[0]
                    for path in unresolved
                    for item in path.split("${")[1:]
                }
            )
            raise EnvironmentError(
                f"model readiness environment variables are unset: {variables}; checks={unresolved}"
            )
        missing = [
            path
            for path in self.manifest.runtime.model_ready_checks
            if not Path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"model readiness checks failed; required files do not exist: {missing}"
            )

    def _runtime_cleanup(
        self,
        *,
        run_cleanup_command: bool,
        plan: ExecutionPlan | None = None,
    ):
        result = None
        if self.manifest.runtime.cleanup and run_cleanup_command:
            result = self.executor.run(
                self.manifest.runtime.cleanup,
                node=NodeBinding("runtime", socket.gethostname(), os.getcwd()),
                env=self._runtime_environment(),
                timeout_s=300,
            )
        accelerator = None
        if self.manifest.runtime.accelerator_cleanup:
            accelerator = cleanup_runtime(
                self.manifest.runtime.cleanup_patterns,
                run_id=self.context.run_id,
                # Exact marker-verified paths are removed separately below.
                # cleanup_runtime never infers path ownership from run_id.
                cleanup_shm=False,
            )
        local_ports: set[int] = set()
        cleanup_timeout_s = 60.0
        if plan is not None:
            local_deployments = [
                suite.deployment
                for suite in plan.suites
                if suite.deployment.strategy == "local"
            ]
            local_ports = {
                port
                for deployment in local_deployments
                for node in deployment.nodes
                for port in node.service_ports
            }
            if local_deployments:
                cleanup_timeout_s = max(
                    deployment.cleanup_timeout_s for deployment in local_deployments
                )
        port_release = wait_for_local_ports_released(
            local_ports,
            timeout_s=cleanup_timeout_s,
        )
        cleanup_artifact = {
            "command": asdict(result) if result else None,
            "accelerator": accelerator,
            "port_release": port_release,
        }
        self.store.atomic_write_json(
            self.store.run_root / "cleanup.json",
            cleanup_artifact,
        )
        command_passed = result is None or result.succeeded
        passed = command_passed and port_release["passed"]
        error = None
        if not command_passed:
            error = "runtime cleanup command failed"
        if not port_release["passed"]:
            error = (
                port_release["error"]
                if error is None
                else (f"{error}; {port_release['error']}")
            )
        return {
            "passed": passed,
            "command": asdict(result) if result else None,
            "accelerator": accelerator,
            "port_release": port_release,
            "error": error,
        }

    def _run_shared_deployment(
        self, plans: list[SuitePlan], *, fail_fast: bool
    ) -> list[dict]:
        """Run compatible suites behind one owned service lifecycle."""
        if not plans:
            return []
        first = plans[0]
        try:
            inventory = self._inventory_for(first)
            for plan in plans[1:]:
                if plan.deployment != first.deployment:
                    raise ValueError("shared deployment group contains mixed topologies")
                if self._inventory_for(plan) != inventory:
                    raise ValueError("shared deployment group has inconsistent inventory")
        except Exception as error:
            return [
                self._failed_suite(first, error),
                *[
                    self._not_run_suite(
                        plan, "deployment group preflight failed before startup"
                    )
                    for plan in plans[1:]
                ],
            ]

        runtime_env = self._runtime_environment(first)
        lifecycle = DeploymentLifecycle(
            first, self.executor, inventory, self.store, runtime_env=runtime_env
        )
        results: list[dict] = []
        try:
            lifecycle.start()
            self._owned_service_started = True
            if first.deployment.strategy == "local" and self.manifest.endpoint:
                upstream_url = render_node_variables(
                    self.manifest.endpoint.url, inventory
                )
                self._request_queue = CIRequestQueue(
                    upstream_url,
                    concurrency=self.manifest.execution.max_service_concurrency,
                )
                self._request_queue.start()
                self._write_request_queue_artifact(first.suite.deployment)
            if self.manifest.execution.schedule == "mixed":
                results.extend(
                    self._run_mixed_benchmarks(
                        plans,
                        lifecycle=lifecycle,
                        inventory=inventory,
                        fail_fast=fail_fast,
                    )
                )
            else:
                ordered_schedule = build_schedule(
                    plans,
                    mode="ordered",
                    modality_weights=self.manifest.execution.modality_weights,
                )
                self.store.atomic_write_json(
                    self.store.run_root / "execution" / "schedule.json",
                    {
                        "schema_version": "1.0",
                        "mode": "ordered",
                        "ordering": "manifest_suite_run_fifo",
                        "max_parallel_runs": 1,
                        "runs": [
                            {**item.as_dict(), "status": "planned"}
                            for item in ordered_schedule
                        ],
                    },
                )
                for index, plan in enumerate(plans):
                    result = self._run_suite(
                        plan,
                        lifecycle=lifecycle,
                        shared_lifecycle=True,
                        fail_fast=fail_fast,
                    )
                    results.append(result)
                    if fail_fast and result["verdict"] == "failed":
                        results.extend(
                            self._not_run_suite(
                                remaining,
                                "deployment group stopped after the first anomaly",
                            )
                            for remaining in plans[index + 1 :]
                        )
                        break
        except Exception as error:
            results.append(self._failed_suite(first, error))
            results.extend(
                self._not_run_suite(
                    plan, "deployment failed before benchmark execution"
                )
                for plan in plans[1:]
            )
        finally:
            if self._request_queue is not None:
                try:
                    endpoint_url = self._request_queue.endpoint_url
                    queue_stats = self._request_queue.stop()
                    self._write_request_queue_artifact(
                        first.suite.deployment,
                        stats=queue_stats,
                        endpoint_url=endpoint_url,
                    )
                except Exception as error:
                    if results:
                        results[-1]["verdict"] = "failed"
                        detail = f"CI request queue cleanup failed: {error}"
                        results[-1]["failure"] = "; ".join(
                            value
                            for value in (results[-1].get("failure"), detail)
                            if value
                        )
                    else:
                        results.append(self._failed_suite(first, error))
                finally:
                    self._request_queue = None
            if lifecycle.state.started_nodes:
                try:
                    lifecycle.stop(best_effort=False)
                except Exception as error:
                    if results:
                        results[-1]["verdict"] = "failed"
                        detail = f"deployment cleanup failed: {error}"
                        results[-1]["failure"] = "; ".join(
                            value
                            for value in (results[-1].get("failure"), detail)
                            if value
                        )
                    else:
                        results.append(self._failed_suite(first, error))
        return results

    def _run_per_run_deployment(
        self, plan: SuitePlan, *, fail_fast: bool
    ) -> list[dict]:
        """Honor a per-run service lifecycle while retaining one CI FIFO.

        The queue owns only request forwarding and can safely span model
        restarts at the same local endpoint.  Each run itself is still handled
        by ``_run_suite``, which starts and stops a fresh deployment and resets
        the managed Redis namespace at the declared boundaries.
        """
        try:
            inventory = self._inventory_for(plan)
        except Exception as error:
            return [self._failed_suite(plan, error)]

        result: dict | None = None
        try:
            if plan.deployment.strategy == "local" and self.manifest.endpoint:
                upstream_url = render_node_variables(
                    self.manifest.endpoint.url, inventory
                )
                self._request_queue = CIRequestQueue(
                    upstream_url,
                    concurrency=self.manifest.execution.max_service_concurrency,
                )
                self._request_queue.start()
                self._write_request_queue_artifact(plan.suite.deployment)
            result = self._run_suite(plan, fail_fast=fail_fast)
        except Exception as error:
            result = self._failed_suite(plan, error)
        finally:
            if self._request_queue is not None:
                try:
                    endpoint_url = self._request_queue.endpoint_url
                    queue_stats = self._request_queue.stop()
                    self._write_request_queue_artifact(
                        plan.suite.deployment,
                        stats=queue_stats,
                        endpoint_url=endpoint_url,
                    )
                except Exception as error:
                    if result is None:
                        result = self._failed_suite(plan, error)
                    else:
                        result["verdict"] = "failed"
                        detail = f"CI request queue cleanup failed: {error}"
                        result["failure"] = "; ".join(
                            value
                            for value in (result.get("failure"), detail)
                            if value
                        )
                finally:
                    self._request_queue = None
        assert result is not None
        return [result]

    def _write_request_queue_artifact(
        self,
        deployment_id: str,
        *,
        stats: Mapping[str, Any] | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        if self._request_queue is None and stats is None:
            return
        if stats is None:
            assert self._request_queue is not None
            stats = self._request_queue.snapshot()
        if endpoint_url is None:
            assert self._request_queue is not None
            endpoint_url = self._request_queue.endpoint_url
        report = {
            **stats,
            "deployment": deployment_id,
            "endpoint_url": endpoint_url,
            "ownership": "ci_fifo_sender_workers",
        }
        self._request_queue_reports[deployment_id] = report
        self.store.atomic_write_json(
            self.store.run_root
            / "execution"
            / f"request-queue-{deployment_id}.json",
            report,
        )
        self.store.atomic_write_json(
            self.store.run_root / "execution/request-queues.json",
            {
                "schema_version": "1.0",
                "queues": [
                    self._request_queue_reports[key]
                    for key in sorted(self._request_queue_reports)
                ],
            },
        )

    def _run_mixed_benchmarks(
        self,
        plans: list[SuitePlan],
        *,
        lifecycle: DeploymentLifecycle,
        inventory: Mapping[str, NodeBinding],
        fail_fast: bool,
    ) -> list[dict]:
        """Run a deterministic cross-suite queue with bounded parallel streams."""
        schedule = build_schedule(
            plans,
            mode="mixed",
            modality_weights=self.manifest.execution.modality_weights,
        )
        profile_limit = (
            self.manifest.execution.max_parallel_runs
            if self.workload_profile == "standard"
            else profile_parallelism(self.workload_profile)
        )
        workers = min(
            len(schedule),
            self.manifest.execution.max_parallel_runs,
            profile_limit,
        )
        plan_by_suite = {plan.suite.id: plan for plan in plans}
        results_by_suite: dict[str, list[dict]] = {
            plan.suite.id: [] for plan in plans
        }
        failures_by_suite: dict[str, list[str]] = {
            plan.suite.id: [] for plan in plans
        }
        log_reports_by_suite: dict[str, list[dict]] = {
            plan.suite.id: [] for plan in plans
        }
        schedule_rows = [
            {**item.as_dict(), "status": "pending"} for item in schedule
        ]
        sample_totals: dict[str, int] = {}
        pairwise_totals: dict[str, int] = {}
        for item in schedule:
            sample_totals[item.modality] = (
                sample_totals.get(item.modality, 0) + item.declared_samples
            )
            pairwise_totals[item.modality] = (
                pairwise_totals.get(item.modality, 0) + item.pairwise_samples
            )
        schedule_path = self.store.run_root / "execution" / "schedule.json"
        batch_timing: dict[str, Any] | None = None

        def persist() -> None:
            payload = {
                "schema_version": "1.0",
                "mode": "mixed",
                "ordering": "stable_weighted_modality_fifo",
                "max_parallel_runs": workers,
                "max_service_concurrency": (
                    self.manifest.execution.max_service_concurrency
                ),
                "modality_weights": dict(
                    sorted(self.manifest.execution.modality_weights.items())
                ),
                "declared_sample_totals": dict(sorted(sample_totals.items())),
                "pairwise_sample_totals": dict(sorted(pairwise_totals.items())),
                "runs": schedule_rows,
            }
            if batch_timing is not None:
                payload["batch_performance"] = batch_timing
            self.store.atomic_write_json(
                schedule_path,
                payload,
            )

        persist()
        if not schedule:
            return []
        runtime_env = self._runtime_environment(plans[0])

        def execute(item):
            print(
                f"[{self.context.model}][mixed][{item.ordinal}/{len(schedule)}] "
                f"run_id={item.instance.id} modality={item.modality} started",
                flush=True,
            )
            return self._run_instance(
                item.instance,
                inventory,
                runtime_env=runtime_env,
                log_spec=self._log_analysis_spec(item.plan),
            )

        next_index = 0
        halted = False
        batch_started_epoch_s = time.time()
        batch_started = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            pending = {}

            def submit_next() -> bool:
                nonlocal next_index
                if next_index >= len(schedule) or halted:
                    return False
                item = schedule[next_index]
                next_index += 1
                schedule_rows[item.ordinal - 1]["status"] = "running"
                pending[pool.submit(execute, item)] = item
                return True

            for _ in range(workers):
                submit_next()
            persist()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                completed = sorted(
                    ((pending.pop(future), future) for future in done),
                    key=lambda pair: pair[0].ordinal,
                )
                for item, future in completed:
                    try:
                        result = future.result()
                    except Exception as error:
                        result = self._failed_instance(
                            item.instance,
                            error,
                            log_spec=self._log_analysis_spec(item.plan),
                        )
                    results_by_suite[item.plan.suite.id].append(result)
                    failed = result["verdict"] == "failed"
                    schedule_rows[item.ordinal - 1]["status"] = result["verdict"]
                    if failed:
                        failures_by_suite[item.plan.suite.id].append(
                            f"run {item.instance.id!r} failed: "
                            f"{result.get('failure', 'unknown run failure')}"
                        )
                        halted = halted or fail_fast
                    print(
                        f"[{self.context.model}][mixed] run_id={item.instance.id} "
                        f"{result['verdict']}",
                        flush=True,
                    )
                while len(pending) < workers and submit_next():
                    pass
                persist()

        batch_duration_ms = (time.monotonic() - batch_started) * 1000
        completed_runs = sum(
            row["status"] in {"passed", "flaky"} for row in schedule_rows
        )
        declared_samples = sum(item.declared_samples for item in schedule)
        batch_timing = {
            "started_at_epoch_s": batch_started_epoch_s,
            "completed_at_epoch_s": time.time(),
            "duration_ms": batch_duration_ms,
            "declared_samples": declared_samples,
            "completed_runs": completed_runs,
            "scheduled_runs": len(schedule),
            "request_throughput_rps": (
                declared_samples / (batch_duration_ms / 1000)
                if batch_duration_ms > 0
                else 0.0
            ),
        }

        if halted and next_index < len(schedule):
            for item in schedule[next_index:]:
                schedule_rows[item.ordinal - 1]["status"] = "not_run"
                failures_by_suite[item.plan.suite.id].append(
                    "mixed benchmark queue stopped after the first anomaly; "
                    f"run {item.instance.id!r} was not started"
                )
        for plan in plans:
            self._append_deployment_log_report(
                plan,
                lifecycle,
                scope=f"shared-{plan.suite.id}",
                spec=self._log_analysis_spec(plan),
                reports=log_reports_by_suite[plan.suite.id],
                failures=failures_by_suite[plan.suite.id],
            )
        persist()
        completed = [
            self._complete_suite(
                plan_by_suite[plan.suite.id],
                inventory,
                results_by_suite[plan.suite.id],
                failures_by_suite[plan.suite.id],
                log_reports_by_suite[plan.suite.id],
            )
            for plan in plans
        ]
        batch_result = self._evaluate_mixed_batch_performance(
            plans,
            schedule=schedule,
            schedule_rows=schedule_rows,
            inventory=inventory,
            duration_ms=batch_duration_ms,
        )
        if batch_result is not None and completed:
            completed[0]["mixed_batch_performance"] = batch_result
            if batch_result["blocking_regressed"]:
                completed[0]["verdict"] = "failed"
                detail = "mixed benchmark batch performance regression exceeded threshold"
                completed[0]["failure"] = "; ".join(
                    value for value in (completed[0].get("failure"), detail) if value
                )
        return completed

    def _evaluate_mixed_batch_performance(
        self,
        plans: list[SuitePlan],
        *,
        schedule: list,
        schedule_rows: list[dict],
        inventory: Mapping[str, NodeBinding],
        duration_ms: float,
    ) -> dict[str, Any] | None:
        """Gate the complete mixed workload; keep per-run metrics diagnostic."""
        spec = self.manifest.execution.batch_performance
        if spec is None or not schedule:
            return None

        declared_samples = sum(item.declared_samples for item in schedule)
        successful_runs = sum(
            row["status"] in {"passed", "flaky"} for row in schedule_rows
        )
        success_rate = successful_runs / len(schedule_rows)
        throughput = (
            declared_samples / (duration_ms / 1000) if duration_ms > 0 else 0.0
        )
        metrics = {
            "mixed_batch_duration_ms": statistics([duration_ms]),
            "mixed_batch_throughput_requests_s": statistics([throughput]),
            "success_rate": statistics([success_rate]),
        }
        output_tokens, output_token_requests = self._mixed_output_token_work(
            schedule
        )
        if output_tokens > 0 and output_token_requests > 0:
            metrics.update(
                {
                    "mixed_batch_output_tokens": statistics([output_tokens]),
                    "mixed_batch_output_token_requests": statistics(
                        [output_token_requests]
                    ),
                    "mixed_batch_output_throughput_tokens_s": statistics(
                        [
                            output_tokens / (duration_ms / 1000)
                            if duration_ms > 0
                            else 0.0
                        ]
                    ),
                }
            )
        instances = tuple(item.instance for item in schedule)
        dimensions = {
            **self._baseline_dimensions(
                plans[0], inventory, workload_instances=instances
            ),
            "kind": "performance",
            "suite": "mixed_batch",
            "run_ids": ["all_benchmarks"],
        }
        # A deployment alias may intentionally share the suite-scoped
        # accuracy topology with another lifecycle. Mixed-batch performance is
        # not suite-scoped, so key it by the actual deployment variant to keep
        # P1D1/P1D2/P2D1 (and equivalent modes) from overwriting one another.
        dimensions["topology"] = dimensions["variant"]
        key = baseline_key(dimensions)
        aggregate_path = (
            self.store.run_root
            / "aggregate"
            / "mixed_batch"
            / f"{plans[0].suite.deployment}.json"
        )
        aggregate = {
            "schema_version": "2.0",
            "baseline_key": key,
            "dimensions": dimensions,
            "metrics": metrics,
            "declared_samples": declared_samples,
            "scheduled_runs": len(schedule_rows),
            "successful_runs": successful_runs,
        }
        self.store.atomic_write_json(aggregate_path, aggregate)

        policies = {
            "mixed_batch_duration_ms": {
                "direction": "lower",
                "required": True,
                "statistic": "p50",
                "max_regression_ratio": spec.max_duration_increase_ratio,
            },
            "mixed_batch_throughput_requests_s": {
                "direction": "higher",
                "required": True,
                "statistic": "p50",
                "max_regression_ratio": spec.max_throughput_drop_ratio,
            },
            "success_rate": {
                "direction": "neutral",
                "required": True,
                "statistic": "value",
                "minimum": 1.0,
            },
            # Total generated work explains wall-time variance when sampling is
            # intentionally nondeterministic. Existing baselines may predate
            # these fields, so comparison starts after the next capture.
            "mixed_batch_output_tokens": {
                "direction": "neutral",
                "required": False,
                "statistic": "value",
            },
            "mixed_batch_output_token_requests": {
                "direction": "neutral",
                "required": False,
                "statistic": "value",
            },
            "mixed_batch_output_throughput_tokens_s": {
                "direction": "higher",
                "required": False,
                "statistic": "value",
                "max_regression_ratio": spec.max_throughput_drop_ratio,
            },
        }
        contract = evaluate_metric_contracts(metrics, policies)
        contract["blocking"] = spec.blocking
        comparisons: list[dict[str, Any]] = []
        if self.baseline_mode != "capture":
            baseline_path = self._baseline_path(spec.baseline, key)
            if baseline_path is not None:
                if not baseline_path.is_file():
                    comparisons.append(
                        {
                            "baseline": str(baseline_path),
                            "status": (
                                "record_only"
                                if spec.missing_baseline == "record"
                                else "missing"
                            ),
                            "regressed": spec.missing_baseline == "fail",
                            "blocking": spec.blocking,
                        }
                    )
                else:
                    comparison = compare_performance_baseline(
                        metrics,
                        baseline_path,
                        expected_key=key,
                        default_ratio=spec.max_duration_increase_ratio,
                        max_throughput_drop_ratio=spec.max_throughput_drop_ratio,
                        max_p50_increase_ratio=spec.max_duration_increase_ratio,
                        absolute_slack={
                            "mixed_batch_duration_ms": spec.absolute_slack_ms
                        },
                        metric_policies=policies,
                    )
                    comparison["blocking"] = spec.blocking
                    comparisons.append(comparison)

        comparison_regressed = any(item["regressed"] for item in comparisons)
        blocking_regressed = spec.blocking and (
            not contract["passed"] or comparison_regressed
        )
        result = {
            "schema_version": "2.0",
            "scope": "mixed_batch",
            "status": (
                "pending_capture"
                if self.baseline_mode == "capture"
                else "pending_update"
                if self.baseline_mode == "update"
                else "compared"
            ),
            "baseline_key": key,
            "aggregate": aggregate_path.relative_to(self.store.run_root).as_posix(),
            "dimensions": dimensions,
            "contracts": [contract],
            "baselines": comparisons,
            "regressed": not contract["passed"] or comparison_regressed,
            "blocking_regressed": blocking_regressed,
            "capture": None,
        }
        regression_path = (
            self.store.run_root
            / "aggregate"
            / "mixed_batch"
            / f"{plans[0].suite.deployment}-regression.json"
        )
        self.store.atomic_write_json(regression_path, result)
        if self.baseline_mode in {"capture", "update"}:
            self._pending_baseline_captures.append(
                {
                    "kind": "performance",
                    "key": key,
                    "metrics": metrics,
                    "dimensions": dimensions,
                    "metadata": {
                        "scope": "mixed_batch",
                        "schedule": "execution/schedule.json",
                        "run_instance_ids": [item.instance.id for item in schedule],
                    },
                    "metric_policies": policies,
                    "result": result,
                    "artifact_path": regression_path,
                }
            )
        return result

    def _mixed_output_token_work(self, schedule: list) -> tuple[float, int]:
        """Return exact measured output-token work exposed by run artifacts.

        Performance clients publish an aggregate ``output_tokens`` statistic;
        dataset runners publish one value per JSONL row. A run contributes
        through only one source so copied evidence is never double-counted.
        """

        total = 0.0
        request_count = 0
        for item in schedule:
            case_dir = self.store.case_dir(
                item.instance.suite_id,
                item.instance.run_id,
                item.instance.iteration,
            )
            performance_path = case_dir / "metrics/performance.json"
            if performance_path.is_file():
                try:
                    payload = json.loads(
                        performance_path.read_text(encoding="utf-8")
                    )
                    metric = payload.get("statistics", {}).get("output_tokens")
                    contribution = _output_token_stat_total(
                        metric, default_count=item.declared_samples
                    )
                except (OSError, UnicodeError, json.JSONDecodeError):
                    contribution = None
                if contribution is not None:
                    tokens, count = contribution
                    total += tokens
                    request_count += count
                    continue

            best: tuple[float, int] | None = None
            output_root = case_dir / "outputs"
            for result_path in sorted(output_root.glob("*.jsonl")):
                candidate = _output_token_jsonl_total(result_path)
                if candidate is not None and (
                    best is None or candidate[1] > best[1]
                ):
                    best = candidate
            if best is not None:
                tokens, count = best
                total += tokens
                request_count += count
        return total, request_count

    @staticmethod
    def _not_run_suite(plan: SuitePlan, reason: str) -> dict:
        return {
            "suite_id": plan.suite.id,
            "verdict": "not_run",
            "failure": reason,
            "performance_regression": None,
            "accuracy_regression": None,
            "log_analysis": [],
            "runs": [],
        }

    @staticmethod
    def _failed_suite(plan: SuitePlan, error: BaseException) -> dict:
        return {
            "suite_id": plan.suite.id,
            "verdict": "failed",
            "failure": str(error),
            "failure_category": _failure_category(error),
            "performance_regression": None,
            "accuracy_regression": None,
            "log_analysis": [],
            "runs": [],
        }

    def _run_suite(
        self,
        plan: SuitePlan,
        *,
        lifecycle: DeploymentLifecycle | None = None,
        shared_lifecycle: bool = False,
        fail_fast: bool = False,
    ) -> dict:
        try:
            inventory = self._inventory_for(plan)
        except Exception as error:
            return {
                "suite_id": plan.suite.id,
                "verdict": "failed",
                "failure": str(error),
                "failure_category": "resource",
                "performance_regression": None,
                "runs": [],
            }
        log_spec = self._log_analysis_spec(plan)
        runtime_env = self._runtime_environment(plan)
        lifecycle = lifecycle or DeploymentLifecycle(
            plan, self.executor, inventory, self.store, runtime_env=runtime_env
        )
        results: list[dict] = []
        failures: list[str] = []
        deployment_log_reports: list[dict] = []
        once_started = False
        once_attempted = False
        try:
            if not shared_lifecycle and plan.suite.restart_policy == "once":
                once_attempted = True
                lifecycle.start()
                once_started = True
                self._owned_service_started = True
            total_runs = len(plan.run_instances)
            for run_index, instance in enumerate(plan.run_instances, start=1):
                progress_prefix = (
                    f"[{self.context.model}][{plan.suite.id}]"
                    f"[{run_index}/{total_runs}] run_id={instance.run_id}"
                )
                print(f"{progress_prefix} started", flush=True)
                per_run_started = False
                if not shared_lifecycle and plan.suite.restart_policy == "per_run":
                    lifecycle = DeploymentLifecycle(
                        plan,
                        self.executor,
                        inventory,
                        self.store,
                        runtime_env=runtime_env,
                    )
                    try:
                        lifecycle.start()
                        per_run_started = True
                        self._owned_service_started = True
                    except Exception as error:
                        result = self._failed_instance(
                            instance, error, log_spec=log_spec
                        )
                        results.append(result)
                        failures.append(str(error))
                        self._append_deployment_log_report(
                            plan,
                            lifecycle,
                            scope=f"{instance.id}-start-failed",
                            spec=log_spec,
                            reports=deployment_log_reports,
                            failures=failures,
                        )
                        print(f"{progress_prefix} failed: {error}", flush=True)
                        continue
                try:
                    result = self._run_instance(
                        instance,
                        inventory,
                        runtime_env=runtime_env,
                        log_spec=log_spec,
                    )
                    results.append(result)
                    if result["verdict"] == "failed":
                        failures.append(
                            f"run {instance.id!r} failed: "
                            f"{result.get('failure', 'unknown run failure')}"
                        )
                    print(
                        f"{progress_prefix} {result['verdict']}",
                        flush=True,
                    )
                    if fail_fast and result["verdict"] == "failed":
                        break
                finally:
                    if per_run_started:
                        # Deployment logs are a gate on startup and request-time
                        # behavior.  Snapshot them before sending the expected
                        # shutdown signal: Ray may print SIGTERM/SystemExit
                        # tracebacks while tearing down a healthy foreground
                        # process, and those cleanup diagnostics must not be
                        # misclassified as model-serving failures.
                        self._append_deployment_log_report(
                            plan,
                            lifecycle,
                            scope=instance.id,
                            spec=log_spec,
                            reports=deployment_log_reports,
                            failures=failures,
                        )
                        try:
                            lifecycle.stop(best_effort=False)
                        except Exception as error:
                            failures.append(f"deployment cleanup failed: {error}")
                        else:
                            if (
                                run_index < total_runs
                                and self._managed_redis is not None
                                and plan.deployment.uses_managed_redis()
                            ):
                                next_instance = plan.run_instances[run_index]
                                try:
                                    reset = self._managed_redis.reset_database(
                                        boundary=(f"{instance.id}->{next_instance.id}")
                                    )
                                    self._managed_redis_resets.append(reset)
                                except Exception as error:
                                    failures.append(
                                        "managed Redis per-run reset failed: "
                                        f"{error}"
                                    )
                                    raise RuntimeError(
                                        "managed Redis per-run reset failed; "
                                        "refusing to start the next deployment"
                                    ) from error
        except Exception as error:
            failures.append(str(error))
        finally:
            if once_attempted:
                if once_started:
                    self._append_deployment_log_report(
                        plan,
                        lifecycle,
                        scope="once",
                        spec=log_spec,
                        reports=deployment_log_reports,
                        failures=failures,
                    )
                    try:
                        lifecycle.stop(best_effort=False)
                    except Exception as error:
                        failures.append(f"deployment cleanup failed: {error}")
                else:
                    # A failed startup still needs its partial deployment logs
                    # checked; no shutdown boundary exists in this branch.
                    self._append_deployment_log_report(
                        plan,
                        lifecycle,
                        scope="once",
                        spec=log_spec,
                        reports=deployment_log_reports,
                        failures=failures,
                    )
            if shared_lifecycle:
                self._append_deployment_log_report(
                    plan,
                    lifecycle,
                    scope=f"shared-{plan.suite.id}",
                    spec=log_spec,
                    reports=deployment_log_reports,
                    failures=failures,
                )
        return self._complete_suite(
            plan,
            inventory,
            results,
            failures,
            deployment_log_reports,
        )

    def _complete_suite(
        self,
        plan: SuitePlan,
        inventory: Mapping[str, NodeBinding],
        results: list[dict],
        failures: list[str],
        deployment_log_reports: list[dict],
    ) -> dict:
        """Evaluate one suite after ordered or mixed generation completes."""
        try:
            regression = self._evaluate_suite_performance(plan, inventory)
            if regression and regression.get(
                "blocking_regressed",
                regression["regressed"]
                and any(
                    run.performance and run.performance.blocking
                    for run in plan.run_instances
                ),
            ):
                failures.append("performance regression exceeded blocking threshold")
        except Exception as error:
            failures.append(str(error))
            regression = None
        try:
            accuracy = self._evaluate_suite_accuracy(plan, inventory)
            if accuracy and accuracy.get("regressed"):
                failures.append("accuracy regression exceeded blocking threshold")
        except Exception as error:
            failures.append(str(error))
            accuracy = None
        verdict = (
            "passed"
            if not failures
            and all(r["verdict"] in {"passed", "flaky"} for r in results)
            else "failed"
        )
        return {
            "suite_id": plan.suite.id,
            "verdict": verdict,
            "failure": "; ".join(failures) if failures else None,
            "performance_regression": regression,
            "accuracy_regression": accuracy,
            "log_analysis": deployment_log_reports,
            "runs": results,
        }

    def _log_analysis_spec(self, plan: SuitePlan) -> LogAnalysisSpec:
        return (
            plan.suite.log_analysis
            or plan.deployment.log_analysis
            or self.manifest.runtime.log_analysis
        )

    def _append_deployment_log_report(
        self,
        plan: SuitePlan,
        lifecycle: DeploymentLifecycle,
        *,
        scope: str,
        spec: LogAnalysisSpec,
        reports: list[dict],
        failures: list[str],
    ) -> None:
        try:
            report = self._analyze_deployment_logs(
                plan, lifecycle, scope=scope, spec=spec
            )
            reports.append(report)
            if not report.get("passed", False):
                failures.append(
                    f"blocking log signatures detected in deployment scope {scope!r}"
                )
        except Exception as error:
            failures.append(
                f"deployment log analysis failed for scope {scope!r}: {error}"
            )

    def _analyze_deployment_logs(
        self,
        plan: SuitePlan,
        lifecycle: DeploymentLifecycle,
        *,
        scope: str,
        spec: LogAnalysisSpec,
    ) -> dict:
        analysis_root = (
            self.store.run_root / "deployments" / plan.suite.id / "log-analysis"
        )
        output_path = analysis_root / f"{scope}.json"
        if not spec.enabled:
            report = {
                "schema_version": "1.0",
                "enabled": False,
                "passed": True,
                "status": "disabled",
                "scope": scope,
            }
            self.store.atomic_write_json(output_path, report)
            return report

        log_root = self.store.run_root / "deployments" / plan.suite.id / "logs" / scope
        files: list[Path] = []
        directories: list[str | Path] = list(spec.directories)
        for index, result in enumerate(lifecycle.state.results, start=1):
            phase = _safe_log_component(str(result.get("phase", "unknown")))
            node_id = _safe_log_component(str(result.get("node_id", "unknown")))
            for stream_name in ("stdout", "stderr"):
                value = result.get(stream_name)
                if not isinstance(value, str) or not value:
                    continue
                destination = (
                    log_root / f"{index:04d}-{phase}-{node_id}-{stream_name}.log"
                )
                self.store.atomic_write_text(destination, value)
                files.append(destination)
            ownership = _background_ownership(result, self.context.run_id)
            if ownership:
                candidate = _owned_log_candidate(
                    self.store.run_root, ownership["log_path"]
                )
                if candidate is not None:
                    # The explicit ownership record is authoritative.  Include
                    # a missing path so the configured missing policy applies.
                    files.append(candidate)

        # Every checked-in example launches its service with this run-owned
        # conventional path.  Include it when present; specialized layouts
        # (for example a distributed harness) remain manifest-configurable via
        # LogAnalysisSpec.files/directories rather than core model branches.
        conventional_service_log = self.store.run_root / "service.log"
        if conventional_service_log.is_file():
            files.append(conventional_service_log)
        files.extend(Path(path) for path in spec.files)

        if not files and not directories:
            report = {
                "schema_version": "1.0",
                "enabled": True,
                "passed": True,
                "status": "no_owned_logs",
                "scope": scope,
                "summary": {"file_count": 0, "match_count": 0},
            }
            self.store.atomic_write_json(output_path, report)
            return report

        report = analyze_logs(
            self.store.run_root,
            log_directories=directories,
            files=files,
            config=_log_analysis_config(spec),
            output_path=output_path,
        )
        report.update(
            {
                "enabled": True,
                "status": "scanned",
                "scope": scope,
                "report_path": output_path.relative_to(self.store.run_root).as_posix(),
            }
        )
        self.store.atomic_write_json(output_path, report)
        return report

    def _evaluate_suite_accuracy(
        self, plan: SuitePlan, inventory: Mapping[str, NodeBinding]
    ) -> dict | None:
        accuracy_instances = [
            run
            for run in plan.run_instances
            if run.case_type == "accuracy" and not run.synthetic
        ]
        if not accuracy_instances:
            return None
        eligible_instances = [
            run for run in accuracy_instances if run.accuracy_baseline_eligible
        ]
        excluded_runs = [
            {
                "run_instance_id": run.id,
                "reason": run.accuracy_baseline_exclusion_reason,
            }
            for run in accuracy_instances
            if not run.accuracy_baseline_eligible
        ]

        def evaluation_files(instances: list[RunInstance]) -> list[Path]:
            return sorted(
                {
                    path
                    for run in instances
                    for path in self.store.case_dir(
                        run.suite_id, run.run_id, run.iteration
                    ).glob("**/metrics/evaluations.json")
                }
            )

        if not eligible_instances:
            # Keep executable candidate evidence visible without creating an
            # accuracy aggregate that could later be mistaken for a baseline.
            return {
                "schema_version": "2.0",
                "status": "excluded_from_baseline",
                "baseline_eligible": False,
                "excluded_from_baseline": True,
                "excluded_runs": excluded_runs,
                "raw_evaluation_files": [
                    path.relative_to(self.store.run_root).as_posix()
                    for path in evaluation_files(accuracy_instances)
                ],
                "capture": None,
                "baseline": None,
                "baseline_key": None,
                "comparisons": [],
                "regressed": False,
            }
        specs = {
            spec.id: spec
            for run in eligible_instances
            for spec in run.assertions.evaluators
        }
        blocking_ids = {name for name, spec in specs.items() if spec.blocking}
        blocking_expected_counts: dict[str, int] = {}
        for run in eligible_instances:
            for spec in run.assertions.evaluators:
                if spec.blocking:
                    blocking_expected_counts[spec.id] = (
                        blocking_expected_counts.get(spec.id, 0) + 1
                    )
        files = evaluation_files(eligible_instances)
        scores: dict[str, list[float]] = {}
        for path in files:
            value = json.loads(path.read_text(encoding="utf-8"))
            for item in value.get("evaluations", []):
                if not item.get("accuracy_eligible") or not isinstance(
                    item.get("score"), (int, float)
                ):
                    continue
                scores.setdefault(item["id"], []).append(float(item["score"]))
        missing_current = sorted(
            name
            for name, expected_count in blocking_expected_counts.items()
            if len(scores.get(name, ())) != expected_count
        )
        if missing_current:
            deferred_kinds = {
                "vision_judge",
                "asr_judge",
                "vision_pairwise_judge",
                "asr_pairwise_judge",
            }
            deferred_ids = {
                spec.id
                for run in eligible_instances
                for spec in run.assertions.evaluators
                if spec.blocking and spec.kind in deferred_kinds
            }
            if self.defer_model_judges and set(missing_current) <= deferred_ids:
                dimensions = {
                    **self._baseline_dimensions(plan, inventory),
                    "kind": "accuracy",
                }
                key = baseline_key(dimensions)
                promoted = (
                    self.baseline_store.promoted_path(kind="accuracy", key=key)
                    if self.baseline_store
                    else None
                )
                result = {
                    "baseline_key": key,
                    "capture": None,
                    "baseline": str(promoted) if promoted else None,
                    "baseline_eligible": True,
                    "excluded_from_baseline": bool(excluded_runs),
                    "excluded_runs": excluded_runs,
                    "status": "pending_deferred_accuracy",
                    "missing_baseline": bool(promoted and not promoted.is_file()),
                    "comparisons": [],
                    "regressed": False,
                }
                if self.baseline_mode in {"capture", "update"}:
                    if not self.baseline_store:
                        raise ValueError(
                            "baseline capture/update requires baseline_root"
                        )
                    self._pending_baseline_captures.append(
                        {
                            "kind": "accuracy",
                            "key": key,
                            # Inline evaluator scores, if any, are retained now;
                            # authenticated deferred scores are merged only in
                            # deferred_finalize after the candidate is stopped.
                            "metrics": {
                                name: {
                                    "score": sum(values) / len(values),
                                    "count": len(values),
                                }
                                for name, values in sorted(scores.items())
                            },
                            "dimensions": dimensions,
                            "metadata": {
                                "deferred_accuracy_expected_counts": {
                                    name: blocking_expected_counts[name]
                                    for name in missing_current
                                },
                            },
                            "metric_policies": {
                                name: {
                                    "direction": "higher",
                                    "required": True,
                                    "statistic": "score",
                                }
                                for name in sorted(blocking_ids)
                            },
                            "result": result,
                        }
                    )
                return result
            raise ValueError(
                "current accuracy run is missing blocking evaluator metrics: "
                + ", ".join(missing_current)
            )
        if not scores:
            return None
        metrics = {
            name: {"score": sum(values) / len(values), "count": len(values)}
            for name, values in sorted(scores.items())
        }
        dimensions = {**self._baseline_dimensions(plan, inventory), "kind": "accuracy"}
        key = baseline_key(dimensions)
        destination = (
            self.store.run_root / "aggregate" / plan.suite.id / "accuracy.json"
        )
        payload = {
            "schema_version": "1.0",
            "baseline_key": key,
            "dimensions": dimensions,
            "metrics": metrics,
            "source_files": [
                str(path.relative_to(self.store.run_root)) for path in files
            ],
        }
        self.store.atomic_write_json(destination, payload)
        if self.baseline_mode in {"capture", "update"}:
            if not self.baseline_store:
                raise ValueError("baseline capture/update requires baseline_root")
        promoted = (
            self.baseline_store.promoted_path(kind="accuracy", key=key)
            if self.baseline_store
            else None
        )
        comparisons = []
        missing = bool(promoted and not promoted.is_file())
        if self.baseline_mode != "capture" and promoted and promoted.is_file():
            baseline_data = json.loads(promoted.read_text(encoding="utf-8"))
            baseline_key_value = baseline_data.get("baseline_key")
            if baseline_key_value != key:
                raise ValueError(
                    f"baseline key mismatch: expected {key!r}, "
                    f"found {baseline_key_value!r}"
                )
            baseline_metrics = baseline_data.get("metrics", {})
            missing_baseline = sorted(blocking_ids - set(baseline_metrics))
            if missing_baseline:
                raise ValueError(
                    "accuracy baseline is missing blocking evaluator metrics: "
                    + ", ".join(missing_baseline)
                )
            for name, metric in metrics.items():
                expected = baseline_metrics.get(name, {})
                baseline_score = (
                    expected.get("score") if isinstance(expected, dict) else expected
                )
                spec = specs.get(name)
                if spec and isinstance(baseline_score, (int, float)):
                    result = evaluate_accuracy_tolerance(
                        metric["score"], spec.tolerance, baseline=float(baseline_score)
                    )
                    comparisons.append(
                        {"id": name, **result, "blocking": spec.blocking}
                    )
        blocking_relative = any(
            spec.blocking
            and (
                spec.tolerance.max_absolute_drop_pp is not None
                or spec.tolerance.max_relative_regression is not None
            )
            for run in eligible_instances
            for spec in run.assertions.evaluators
        )
        record_missing = all(
            spec.missing_baseline == "record"
            for run in eligible_instances
            for spec in run.assertions.evaluators
            if spec.blocking
            and (
                spec.tolerance.max_absolute_drop_pp is not None
                or spec.tolerance.max_relative_regression is not None
            )
        )
        regressed = any(item["blocking"] and not item["passed"] for item in comparisons)
        if (
            missing
            and blocking_relative
            and not record_missing
            and self.baseline_mode == "compare"
        ):
            regressed = True
        result = {
            "baseline_key": key,
            "capture": None,
            "baseline": str(promoted) if promoted else None,
            "baseline_eligible": True,
            "excluded_from_baseline": bool(excluded_runs),
            "excluded_runs": excluded_runs,
            "status": (
                "pending_capture"
                if self.baseline_mode == "capture"
                else (
                    "pending_update"
                    if self.baseline_mode == "update"
                    else (
                        ("record_only" if record_missing else "missing")
                        if missing
                        else "compared" if comparisons else "record_only"
                    )
                )
            ),
            "missing_baseline": missing,
            "comparisons": comparisons,
            "regressed": regressed,
        }
        if self.baseline_mode in {"capture", "update"}:
            self._pending_baseline_captures.append(
                {
                    "kind": "accuracy",
                    "key": key,
                    "metrics": metrics,
                    "dimensions": dimensions,
                    "metadata": {},
                    "metric_policies": {
                        name: {
                            "direction": "higher",
                            "required": True,
                            "statistic": "score",
                        }
                        for name in sorted(blocking_ids)
                    },
                    "result": result,
                }
            )
        return result

    def _evaluate_suite_performance(
        self, plan: SuitePlan, inventory: Mapping[str, NodeBinding]
    ):
        performance_instances = [
            run for run in plan.run_instances if run.performance is not None
        ]
        # Command duration metrics exist for every run, but only an explicit
        # PerformanceSpec authorizes a performance comparison or capture.
        if not performance_instances:
            return None

        workload_groups: dict[str, list[RunInstance]] = {}
        for instance in performance_instances:
            # ``repeat`` expands one manifest RunSpec into multiple iterations.
            # Those iterations are samples of one workload, while distinct
            # run IDs can represent unrelated modalities or request shapes.
            workload_groups.setdefault(instance.run_id, []).append(instance)
        per_run = [
            self._evaluate_performance_workload(
                plan,
                tuple(instances),
                inventory,
                legacy_artifact_names=len(workload_groups) == 1,
            )
            for instances in workload_groups.values()
        ]
        if len(per_run) == 1:
            return per_run[0]
        return {
            "schema_version": "2.0",
            "scope": "suite",
            # Capture/update state belongs to each run.  A constant roll-up
            # status avoids becoming stale when the deferred baseline phase
            # mutates those per-run result objects after cleanup gates pass.
            "status": "per_run",
            "regressed": any(item["regressed"] for item in per_run),
            "blocking_regressed": any(item["blocking_regressed"] for item in per_run),
            "baseline_keys": [
                item["baseline_key"]
                for item in per_run
                if item.get("baseline_key") is not None
            ],
            "runs": per_run,
        }

    def _evaluate_performance_workload(
        self,
        plan: SuitePlan,
        instances: tuple[RunInstance, ...],
        inventory: Mapping[str, NodeBinding],
        *,
        legacy_artifact_names: bool,
    ) -> dict[str, Any]:
        """Aggregate repeat iterations of one manifest performance run."""

        if not instances:
            raise ValueError("performance workload cannot be empty")
        run_id = instances[0].run_id
        if any(instance.run_id != run_id for instance in instances):
            raise ValueError("performance workload cannot mix distinct run IDs")
        spec = instances[0].performance
        if spec is None:
            raise ValueError(f"run {run_id!r} has no performance contract")
        if any(instance.performance != spec for instance in instances[1:]):
            raise ValueError(
                f"performance workload {run_id!r} has inconsistent contracts"
            )
        baseline_eligible = all(
            instance.performance_baseline_eligible for instance in instances
        )
        if any(
            instance.performance_baseline_eligible != baseline_eligible
            for instance in instances
        ):
            raise ValueError(
                f"performance workload {run_id!r} has inconsistent baseline "
                "eligibility across repeats"
            )
        exclusion_reasons = sorted(
            {
                instance.performance_baseline_exclusion_reason
                for instance in instances
                if instance.performance_baseline_exclusion_reason
            }
        )
        exclusion_reason = "; ".join(exclusion_reasons) or None
        files, concurrent = self._performance_metric_files(list(instances))
        aggregate_path = (
            self.store.run_root / "aggregate" / plan.suite.id / "performance.json"
            if legacy_artifact_names
            else self.store.run_root
            / "aggregate"
            / plan.suite.id
            / "performance"
            / f"{run_id}.json"
        )
        aggregate = aggregate_performance(files, aggregate_path, concurrent)
        if not aggregate["metrics"]:
            raise ValueError(
                f"performance workload {run_id!r} produced no performance metrics"
            )
        dimensions = (
            {
                **self._baseline_dimensions(
                    plan, inventory, workload_instances=instances
                ),
                "kind": "performance",
            }
            if baseline_eligible
            else None
        )
        key = baseline_key(dimensions) if dimensions is not None else None
        aggregate["baseline_key"] = key
        aggregate["dimensions"] = dimensions
        aggregate["run_id"] = run_id
        aggregate["run_instance_ids"] = [instance.id for instance in instances]
        aggregate["baseline_eligible"] = baseline_eligible
        aggregate["baseline_exclusion_reason"] = exclusion_reason
        self.store.atomic_write_json(aggregate_path, aggregate)
        comparisons = []
        promotion_policies = _promotion_metric_policies([spec])
        policies = {
            name: policy.model_dump(mode="json")
            for name, policy in spec.metrics.items()
        }
        contract = evaluate_metric_contracts(aggregate["metrics"], policies)
        contract["blocking"] = spec.blocking
        contracts = [contract]
        blocking_contract_regression = spec.blocking and not contract["passed"]
        # In mixed execution, completion timing changes how GPU capacity is
        # distributed among individual streams even with a stable launch
        # order.  Preserve each stream's metrics for diagnosis, but let the
        # complete mixed-batch wall time/throughput own the blocking baseline.
        comparison_blocking = spec.blocking and not (
            self.manifest.execution.schedule == "mixed"
            and self.manifest.execution.batch_performance is not None
        )
        # Capture runs create immutable candidates and never compare against an
        # older promoted baseline.  This lets manifests safely use
        # missing_baseline=fail in normal CI without making first capture
        # impossible.
        if baseline_eligible and self.baseline_mode != "capture":
            assert key is not None
            baseline_path = self._baseline_path(spec.baseline, key)
            if baseline_path is not None:
                if not baseline_path.is_file() and self.baseline_mode == "update":
                    comparisons.append(
                        {
                            "baseline": str(baseline_path),
                            "status": "bootstrap_pending",
                            "regressed": False,
                            "blocking": comparison_blocking,
                        }
                    )
                elif not baseline_path.is_file() and spec.missing_baseline == "record":
                    comparisons.append(
                        {
                            "baseline": str(baseline_path),
                            "status": "record_only",
                            "regressed": False,
                            "blocking": comparison_blocking,
                        }
                    )
                else:
                    comparison = compare_performance_baseline(
                        aggregate["metrics"],
                        baseline_path,
                        expected_key=key,
                        default_ratio=spec.max_regression_ratio,
                        max_throughput_drop_ratio=spec.resolved_throughput_drop(),
                        max_p50_increase_ratio=spec.resolved_latency_increase("p50"),
                        max_p95_increase_ratio=spec.resolved_latency_increase("p95"),
                        max_p99_increase_ratio=spec.resolved_latency_increase("p99"),
                        absolute_slack=spec.resolved_absolute_slack(),
                        metric_policies=policies,
                    )
                    comparison["blocking"] = comparison_blocking
                    comparisons.append(comparison)
        if baseline_eligible and self.baseline_mode in {"capture", "update"}:
            if self.baseline_store is None:
                raise ValueError("baseline capture/update requires baseline_root")
        comparison_regressed = any(item["regressed"] for item in comparisons)
        blocking_comparison_regressed = any(
            item["regressed"] and item.get("blocking", False) for item in comparisons
        )
        result = {
            "schema_version": "2.0",
            "scope": "run",
            "run_id": run_id,
            "run_instance_ids": [instance.id for instance in instances],
            "iterations": [instance.iteration for instance in instances],
            "aggregate": aggregate_path.relative_to(self.store.run_root).as_posix(),
            "regressed": comparison_regressed or not contract["passed"],
            "blocking_regressed": (
                blocking_contract_regression or blocking_comparison_regressed
            ),
            "baseline_key": key,
            "dimensions": dimensions,
            "capture": None,
            "baseline_eligible": baseline_eligible,
            "excluded_from_baseline": not baseline_eligible,
            "baseline_exclusion_reason": exclusion_reason,
            "status": (
                "excluded_from_baseline"
                if not baseline_eligible
                else (
                    "pending_capture"
                    if self.baseline_mode == "capture"
                    else (
                        "pending_update"
                        if self.baseline_mode == "update"
                        else "compared"
                    )
                )
            ),
            "baselines": comparisons,
            "contracts": contracts,
            "comparison_blocking": comparison_blocking,
        }
        regression_path = (
            self.store.run_root / "aggregate" / plan.suite.id / "regression.json"
            if legacy_artifact_names
            else self.store.run_root
            / "aggregate"
            / plan.suite.id
            / "regressions"
            / f"{run_id}.json"
        )
        self.store.atomic_write_json(regression_path, result)
        if baseline_eligible and self.baseline_mode in {"capture", "update"}:
            assert key is not None
            assert dimensions is not None
            self._pending_baseline_captures.append(
                {
                    "kind": "performance",
                    "key": key,
                    "metrics": aggregate["metrics"],
                    "dimensions": dimensions,
                    "metadata": {
                        "run_id": run_id,
                        "run_instance_ids": [instance.id for instance in instances],
                        "hardware": [
                            {
                                "node": node_id,
                                "host": binding.host,
                                "attributes": dict(binding.attributes),
                            }
                            for node_id, binding in sorted(inventory.items())
                        ],
                    },
                    "metric_policies": promotion_policies,
                    "result": result,
                    "artifact_path": regression_path,
                }
            )
        return result

    def _baseline_path(self, configured: str | None, key: str) -> Path | None:
        # The pipeline-level store is keyed by stable model/platform/topology/
        # suite/run identity and is the authoritative source when configured.
        # Per-manifest paths remain available for standalone/legacy runs.
        if self.baseline_store:
            return self.baseline_store.promoted_path(kind="performance", key=key)
        if configured:
            value = configured.replace("{baseline_key}", key)
            path = Path(value)
            return path / f"{key}.json" if path.is_dir() else path
        return None

    def _baseline_dimensions(
        self,
        plan: SuitePlan,
        inventory: Mapping[str, NodeBinding],
        *,
        workload_instances: tuple[RunInstance, ...] | None = None,
    ) -> dict:
        if self.baseline_store and self.manifest.runtime.model_revision in {
            None,
            "",
            "unknown",
            "unconfigured",
        }:
            raise ValueError(
                "keyed baseline comparison/capture requires runtime.model_revision"
            )
        accelerators = []
        node_specs = {node.id: node for node in plan.deployment.nodes}
        for node_id, binding in sorted(inventory.items()):
            attributes = dict(binding.attributes)
            requirement = (
                node_specs.get(node_id).resources if node_id in node_specs else None
            )
            accelerators.append(
                {
                    "node": node_id,
                    "platform": attributes.get(
                        "accelerator_type",
                        requirement.accelerator_type if requirement else "cpu",
                    ),
                    "device": attributes.get(
                        "accelerator_model",
                        requirement.accelerator_model if requirement else "cpu",
                    )
                    or "unknown",
                    "count": int(
                        attributes.get(
                            "accelerator_count",
                            requirement.accelerator_count if requirement else "0",
                        )
                        or 0
                    ),
                    "machine_id": attributes.get("machine_id", binding.host),
                    "driver_version": attributes.get("driver_version"),
                    "cuda_version": attributes.get("cuda_version"),
                    "cann_version": attributes.get("cann_version"),
                    "runtime_version": attributes.get("runtime_version"),
                    "dtype": attributes.get("dtype"),
                }
            )
        platforms = sorted({item["platform"] for item in accelerators})
        selected_instances = (
            plan.run_instances if workload_instances is None else workload_instances
        )
        return {
            "model": self.manifest.name,
            "suite": plan.suite.id,
            "run_ids": sorted({run.run_id for run in selected_instances}),
            "model_revision": self.manifest.runtime.model_revision,
            "variant": self.context.variant,
            "workload_profile": self.workload_profile,
            "platform": "+".join(platforms) or "cpu",
            "devices": accelerators,
            "topology": (
                plan.deployment.baseline_topology or plan.suite.deployment
            ),
            "strategy": plan.deployment.strategy,
            "service_request_queue": {
                "policy": "fifo",
                "max_concurrency": (
                    self.manifest.execution.max_service_concurrency
                ),
            },
            "datasets": {
                name: {
                    "revision": spec.revision,
                    "checksum": spec.checksum,
                    "receipt": spec.receipt,
                    "content_files": dict(sorted(spec.content_files.items())),
                    "uri": spec.uri,
                    "limit": spec.limit,
                }
                for name, spec in sorted(self.manifest.datasets.items())
                if name in {run.dataset for run in selected_instances if run.dataset}
            },
        }

    def _run_instance(
        self,
        instance: RunInstance,
        inventory: Mapping[str, NodeBinding],
        *,
        runtime_env: Mapping[str, str] | None = None,
        log_spec: LogAnalysisSpec | None = None,
    ) -> dict:
        log_spec = log_spec or self.manifest.runtime.log_analysis
        case_dir = self.store.case_dir(
            instance.suite_id, instance.run_id, instance.iteration
        )
        node = self._run_node(instance, inventory)
        rendered_instance_env = {
            key: render_node_variables(value, inventory)
            for key, value in instance.env.items()
        }
        env = {
            **rendered_instance_env,
            "OMNI_CI_RUN_ID": self.context.run_id,
            "OMNI_CI_SUITE_ID": instance.suite_id,
            "OMNI_CI_RUN_INSTANCE_ID": instance.id,
            "OMNI_CI_ARTIFACT_DIR": str(case_dir),
            "OMNI_CI_DEPLOYMENT_ARTIFACT_DIR": str(self.store.run_root),
            "OMNI_CI_SERVICE_OUTPUT_DIR": str(self.store.run_root / "service_outputs"),
            "OMNI_CI_OUTPUT_DIR": str(case_dir / "outputs"),
            "OMNI_FLOW_SKIP_STALE_CLEANUP": "1",
            "OMNI_CI_DISALLOW_RAY_AUTO": "1",
            "OMNI_CI_CASE_TYPE": instance.case_type,
            "OMNI_CI_SYNTHETIC": "1" if instance.synthetic else "0",
            # Infrastructure ownership wins over stale run-level defaults.
            **dict(runtime_env or {}),
        }
        started = time.time()
        attempts = []
        last_error = None
        last_log_analysis = None
        for attempt in range(instance.retries + 1):
            try:
                operation_error = None
                try:
                    if instance.request_template:
                        self._run_request(instance, case_dir, inventory)
                    else:
                        media_roots = self._command_media_roots(case_dir)
                        media_before = snapshot_media(media_roots)
                        rendered = render_node_variables(
                            instance.command or "", inventory
                        )
                        command_result = self.executor.run(
                            rendered, node=node, env=env, timeout_s=instance.timeout_s
                        )
                        media_after = snapshot_media(media_roots)
                        media_changes = changed_media(media_before, media_after)
                        self._write_command_media_sources(
                            case_dir,
                            attempt=attempt + 1,
                            roots=media_roots,
                            before=media_before,
                            after=media_after,
                            selected=media_changes,
                        )
                        (
                            canonical_stdout,
                            protocol_checked,
                            finish_data,
                        ) = self._write_command_artifacts(
                            instance, case_dir, command_result
                        )
                        if not command_result.succeeded:
                            raise CommandExecutionError("run", command_result)
                        self._assert_command_result(
                            instance,
                            case_dir,
                            canonical_stdout,
                            media_sources=list(media_changes),
                            protocol_checked=protocol_checked,
                            finish_data=finish_data,
                        )
                except Exception as error:
                    operation_error = error
                last_log_analysis = self._analyze_case_logs(
                    case_dir, attempt=attempt + 1, spec=log_spec
                )
                if not last_log_analysis["passed"]:
                    operation_detail = (
                        f"{operation_error}; " if operation_error is not None else ""
                    )
                    raise LogAnalysisFailure(
                        operation_detail + "blocking log signatures detected in "
                        f"{last_log_analysis['report_path']}"
                    )
                if operation_error is not None:
                    raise operation_error
                attempts.append({"attempt": attempt + 1, "status": "passed"})
                last_error = None
                break
            except Exception as error:
                last_error = error
                attempts.append(
                    {"attempt": attempt + 1, "status": "failed", "error": str(error)}
                )
                if _failure_category(error) != "infra":
                    break
        verdict = (
            "flaky"
            if last_error is None and len(attempts) > 1
            else ("passed" if last_error is None else "failed")
        )
        data = {
            "schema_version": "1.0",
            "suite_id": instance.suite_id,
            "run_id": instance.run_id,
            "iteration": instance.iteration,
            "run_instance_id": instance.id,
            "dataset": instance.dataset,
            "verdict": verdict,
            "duration_ms": (time.time() - started) * 1000,
            "failure_category": _failure_category(last_error),
            "attempts": attempts,
            "baseline_eligibility": {
                "accuracy": {
                    "eligible": instance.accuracy_baseline_eligible,
                    "reason": instance.accuracy_baseline_exclusion_reason,
                },
                "performance": {
                    "eligible": instance.performance_baseline_eligible,
                    "reason": instance.performance_baseline_exclusion_reason,
                },
            },
        }
        if last_log_analysis is not None:
            data["log_analysis"] = last_log_analysis
        if last_error is not None:
            data["failure"] = str(last_error)
        self.store.atomic_write_json(case_dir / "case.json", data)
        return data

    def _analyze_case_logs(
        self,
        case_dir: Path,
        *,
        attempt: int,
        spec: LogAnalysisSpec,
    ) -> dict:
        canonical_path = case_dir / "metrics/log-analysis.json"
        attempt_path = case_dir / "metrics" / f"log-analysis-attempt-{attempt:03d}.json"
        if not spec.enabled:
            report = {
                "schema_version": "1.0",
                "enabled": False,
                "passed": True,
                "status": "disabled",
            }
            self.store.atomic_write_json(attempt_path, report)
        else:
            stress_logs: list[Path] = []
            for stress_root in sorted(
                (case_dir / "outputs").glob("*.requests"),
                key=lambda path: path.as_posix(),
            ):
                if not stress_root.is_dir():
                    continue
                for log_name in ("stdout.txt", "stderr.txt"):
                    stress_logs.extend(
                        sorted(
                            stress_root.glob(f"run-*/*/{log_name}"),
                            key=lambda path: path.as_posix(),
                        )
                    )
            report = analyze_logs(
                self.store.run_root,
                log_directories=[case_dir / "logs"],
                files=stress_logs,
                config=_log_analysis_config(spec),
                output_path=attempt_path,
            )
            report.update({"enabled": True, "status": "scanned"})
            self.store.atomic_write_json(attempt_path, report)
        self.store.atomic_write_json(canonical_path, report)
        return {
            "enabled": report["enabled"],
            "passed": report["passed"],
            "status": report["status"],
            "summary": report.get("summary", {}),
            "report_path": attempt_path.relative_to(self.store.run_root).as_posix(),
        }

    def _command_media_roots(self, case_dir: Path) -> list[Path]:
        """Return run-owned roots, rejecting symlink replacement outside them."""

        run_root = self.store.run_root.resolve()
        roots = [case_dir / "outputs", self.store.run_root / "service_outputs"]
        for root in roots:
            try:
                root.resolve().relative_to(run_root)
            except ValueError as error:
                raise ValueError(
                    f"command media root escapes run artifact root: {root}"
                ) from error
        return roots

    def _failed_instance(
        self,
        instance: RunInstance,
        error: Exception,
        *,
        log_spec: LogAnalysisSpec,
    ) -> dict:
        case_dir = self.store.case_dir(
            instance.suite_id, instance.run_id, instance.iteration
        )
        log_analysis = self._analyze_case_logs(case_dir, attempt=1, spec=log_spec)
        data = {
            "schema_version": "1.0",
            "suite_id": instance.suite_id,
            "run_id": instance.run_id,
            "iteration": instance.iteration,
            "run_instance_id": instance.id,
            "dataset": instance.dataset,
            "verdict": "failed",
            "duration_ms": 0.0,
            "failure": str(error),
            "failure_category": _failure_category(error),
            "attempts": [{"attempt": 1, "status": "failed", "error": str(error)}],
            "log_analysis": log_analysis,
            "baseline_eligibility": {
                "accuracy": {
                    "eligible": instance.accuracy_baseline_eligible,
                    "reason": instance.accuracy_baseline_exclusion_reason,
                },
                "performance": {
                    "eligible": instance.performance_baseline_eligible,
                    "reason": instance.performance_baseline_exclusion_reason,
                },
            },
        }
        self.store.atomic_write_json(case_dir / "case.json", data)
        return data

    @staticmethod
    def _run_node(
        instance: RunInstance, inventory: Mapping[str, NodeBinding]
    ) -> NodeBinding:
        if instance.node:
            return inventory[instance.node]
        for node_id, binding in inventory.items():
            if node_id in {"entry", "client"}:
                return binding
        return next(iter(inventory.values()))

    def _write_command_artifacts(
        self, instance: RunInstance, case_dir: Path, result
    ) -> tuple[str, bool, Any]:
        self.store.atomic_write_json(
            case_dir / "request/command.json",
            {
                "command": result.command,
                "node_id": result.node_id,
            },
        )
        self.store.atomic_write_text(case_dir / "logs/stdout.txt", result.stdout)
        self.store.atomic_write_text(case_dir / "logs/stderr.txt", result.stderr)
        try:
            protocol_response = validate_command_stdout(
                result.stdout,
                required=instance.assertions.protocol_required,
            )
        except ProtocolError as error:
            self.store.atomic_write_json(
                case_dir / "response/protocol.json",
                {
                    "schema_version": "1.0",
                    "applicable": True,
                    "passed": False,
                    "error": str(error),
                },
            )
            raise
        protocol_checked = protocol_response is not None
        protocol_report = {
            "schema_version": "1.0",
            "applicable": protocol_checked,
            "passed": True,
            "frame_count": len(protocol_response.frames) if protocol_response else 0,
            "frames": (
                [asdict(frame) for frame in protocol_response.frames]
                if protocol_response
                else []
            ),
        }
        self.store.atomic_write_json(
            case_dir / "response/protocol.json", protocol_report
        )
        if protocol_response:
            self.store.atomic_write_text(
                case_dir / "response/stream.ndjson",
                "\n".join(protocol_response.raw_lines) + "\n",
            )
        canonical_stdout = (
            canonical_text(protocol_response)[0]
            if protocol_response is not None
            else result.stdout
        )
        self.store.atomic_write_text(
            case_dir / "outputs/text/output.txt", canonical_stdout
        )
        self.store.atomic_write_json(
            case_dir / "outputs/text/text.json",
            {
                "text": canonical_stdout,
                "character_count": len(canonical_stdout),
                "empty": not bool(canonical_stdout.strip()),
            },
        )
        statistics = {
            "request_duration_ms": {"value": result.duration_ms, "unit": "ms"},
        }
        if instance.performance:
            configured = instance.performance.result_path
            candidates = []
            if configured:
                for name, replacement in (
                    ("OMNI_CI_ARTIFACT_DIR", case_dir),
                    ("OMNI_CI_OUTPUT_DIR", case_dir / "outputs"),
                ):
                    configured = configured.replace(
                        "${" + name + "}", str(replacement)
                    ).replace("$" + name, str(replacement))
                if "$" in configured:
                    raise ValueError(
                        "performance result_path contains an unresolved environment "
                        f"reference: {configured!r}"
                    )
                configured_path = Path(configured)
                if not configured_path.is_absolute():
                    configured_path = case_dir / configured_path
                resolved_case_dir = case_dir.resolve()
                resolved_configured = configured_path.resolve()
                if not resolved_configured.is_relative_to(resolved_case_dir):
                    raise ValueError(
                        "performance result_path must stay inside its run-owned "
                        f"case directory: {configured!r}"
                    )
                candidates.append(resolved_configured)
            candidates.extend(
                [
                    case_dir / "outputs/performance.json",
                    case_dir / "metrics/benchmark.json",
                ]
            )
            source = next((path for path in candidates if path.is_file()), None)
            if source:
                value = json.loads(source.read_text(encoding="utf-8"))
                if instance.performance.warmup is not None:
                    warmup_report = _validate_warmup_result(
                        value, instance.performance.warmup
                    )
                    self.store.atomic_write_json(
                        case_dir / "metrics/warmup.json", warmup_report
                    )
                    if not warmup_report["passed"]:
                        raise ValueError(
                            "warmup contract failed: "
                            f"success={warmup_report['success_count']} "
                            f"minimum={warmup_report['minimum_successes']}, "
                            f"failures={warmup_report['failure_count']}, "
                            "excluded="
                            f"{warmup_report['excluded_from_measurements']}"
                        )
                if instance.performance.result_fields():
                    for metric, field in instance.performance.result_fields().items():
                        try:
                            selected = _nested_value(value, field)
                        except KeyError:
                            policy = instance.performance.metrics.get(metric)
                            if policy is not None and not policy.required:
                                continue
                            raise
                        normalized = (
                            dict(selected)
                            if isinstance(selected, dict)
                            else {"value": selected}
                        )
                        policy = instance.performance.metrics.get(metric)
                        if policy is not None and policy.unit:
                            normalized.setdefault("unit", policy.unit)
                        statistics[metric] = normalized
                else:
                    supplied = value.get("statistics", value.get("metrics", value))
                    if isinstance(supplied, dict):
                        statistics.update(supplied)
                self.store.import_file(
                    source, case_dir / "metrics/performance-source.json"
                )
            elif instance.performance.warmup is not None:
                raise ValueError(
                    "performance warmup contract requires a structured result artifact"
                )
        self.store.atomic_write_json(
            case_dir / "metrics/performance.json",
            {
                "schema_version": "1.0",
                "statistics": statistics,
            },
        )
        finish_data = (
            protocol_response.finish_frame.data
            if protocol_response is not None and protocol_response.finish_frame
            else None
        )
        return canonical_stdout, protocol_checked, finish_data

    def _assert_command_result(
        self,
        instance: RunInstance,
        case_dir: Path,
        stdout: str,
        *,
        media_sources: list[Path],
        protocol_checked: bool,
        finish_data: Any,
    ) -> None:
        self._assert_outputs(
            instance,
            case_dir,
            text=stdout,
            finish_data=finish_data,
            media_sources=media_sources,
            metadata={
                "case_type": instance.case_type,
                "synthetic": instance.synthetic,
                "accuracy_eligible": instance.accuracy_baseline_eligible,
                "accuracy_baseline_exclusion_reason": (
                    instance.accuracy_baseline_exclusion_reason
                ),
            },
            protocol_checked=protocol_checked,
        )

    def _write_command_media_sources(
        self,
        case_dir: Path,
        *,
        attempt: int,
        roots: list[Path],
        before: dict,
        after: dict,
        selected: dict[Path, str],
    ) -> None:
        """Persist the exact source-file decision made for a command attempt."""

        run_root = self.store.run_root.resolve()

        def relative(path: Path) -> str:
            return path.resolve().relative_to(run_root).as_posix()

        def records(snapshot: dict) -> list[dict]:
            return [
                {"path": relative(path), **asdict(state)}
                for path, state in sorted(
                    snapshot.items(), key=lambda item: str(item[0])
                )
            ]

        payload = {
            "schema_version": "1.0",
            "attempt": attempt,
            "selection_policy": "added_or_modified_since_command_start",
            "roots": [relative(root) for root in roots],
            "before": records(before),
            "after": records(after),
            "selected": [
                {
                    "path": relative(path),
                    "change": change,
                    **asdict(after[path]),
                }
                for path, change in sorted(
                    selected.items(), key=lambda item: str(item[0])
                )
            ],
        }
        attempt_path = (
            case_dir / "response" / f"media-sources-attempt-{attempt:03d}.json"
        )
        self.store.atomic_write_json(attempt_path, payload)
        self.store.atomic_write_json(case_dir / "response/media-sources.json", payload)

    def _run_request(
        self,
        instance: RunInstance,
        case_dir: Path,
        inventory: Mapping[str, NodeBinding],
    ):
        template = json.loads(
            Path(instance.request_template).read_text(encoding="utf-8")
        )
        endpoint = self.manifest.endpoint
        if endpoint is None:
            raise ValueError("request_template requires manifest.endpoint")
        endpoint_url = (
            self._request_queue.endpoint_url
            if self._request_queue is not None
            else render_node_variables(endpoint.url, inventory)
        )
        raw_payloads = [template]
        case_directories = [case_dir]
        progress = None
        sample_ids: list[str] = []
        cached_samples = 0
        if instance.dataset:
            dataset_spec = self.manifest.datasets[instance.dataset]
            cases = load_benchmark_cases(dataset_spec)
            if not cases:
                raise ValueError(f"dataset {instance.dataset!r} contains no cases")
            if len({case.id for case in cases}) != len(cases):
                raise ValueError(
                    f"dataset {instance.dataset!r} contains duplicate case ids"
                )
            progress_root = case_dir / "progress/dataset"
            identity = {
                "dataset": instance.dataset,
                "dataset_uri": dataset_spec.uri,
                "dataset_revision": dataset_spec.revision,
                "dataset_checksum": dataset_spec.checksum,
                "dataset_sha256": hashlib.sha256(
                    Path(dataset_spec.uri).read_bytes()
                ).hexdigest(),
                "cases_sha256": _json_hash(
                    [case.model_dump(mode="json") for case in cases]
                ),
            }
            identity_path = progress_root / "identity.json"
            if (
                identity_path.is_file()
                and json.loads(identity_path.read_text(encoding="utf-8")) != identity
            ):
                raise ValueError(
                    "dataset resume identity changed (dataset/assets)"
                )
            self.store.atomic_write_json(identity_path, identity)
            progress = DatasetProgress(progress_root, total=len(cases))
            pending = []
            for case in cases:
                directory = case_dir / "dataset" / case.id
                complete = all(
                    (directory / relative).is_file()
                    for relative in (
                        "response/frames.json",
                        "assertions/assertions.json",
                        "provenance.json",
                    )
                )
                if progress.is_passed(case.id) and complete:
                    cached_samples += 1
                    continue
                pending.append(case)
            if not pending:
                return {"status": "passed", "cached": True, "samples": len(cases)}
            raw_payloads = [render_case_request(template, case) for case in pending]
            case_directories = [case_dir / "dataset" / case.id for case in pending]
            sample_ids = [case.id for case in pending]
            progress.mark_scheduled(len(pending))
            for directory in case_directories:
                self.store._ensure_case_layout(directory)
        payloads: list[dict] = []
        metadata: list[dict] = []
        for index, raw in enumerate(raw_payloads):
            payload, meta = split_case_metadata(raw)
            meta.setdefault("case_type", instance.case_type)
            meta.setdefault("synthetic", instance.synthetic)
            # Dataset metadata may further exclude a certified accuracy case,
            # but it can never promote a planned/unassigned run.
            meta["accuracy_eligible"] = bool(
                meta.get("accuracy_eligible", True)
                and instance.accuracy_baseline_eligible
            )
            if not instance.accuracy_baseline_eligible:
                meta["accuracy_baseline_exclusion_reason"] = (
                    instance.accuracy_baseline_exclusion_reason
                )
            payload.setdefault("meta", {})["session_id"] = f"{instance.id}-{index:05d}"
            payloads.append(payload)
            metadata.append(meta)

        def canonicalize(index, request_payload, response):
            directory = case_directories[index]
            return self._canonical_response(
                instance, directory, request_payload, response, metadata[index]
            )

        concurrency = instance.concurrency
        if len(payloads) > 1 or (concurrency and concurrency.requests > 1):
            if len(payloads) == 1 and concurrency:
                payloads = [payloads[0] for _ in range(concurrency.requests)]
                metadata = [metadata[0] for _ in range(concurrency.requests)]
                case_directories = [
                    case_dir / "concurrent" / f"request-{index:05d}"
                    for index in range(concurrency.requests)
                ]
                for directory in case_directories:
                    self.store._ensure_case_layout(directory)
            concurrency_value = concurrency.concurrency if concurrency else 1
            result = run_concurrent(
                endpoint_url,
                payloads[0],
                requests=len(payloads),
                concurrency=concurrency_value,
                timeout_s=instance.timeout_s or endpoint.timeout_s,
                output=case_dir / "metrics/concurrency.json",
                deterministic=concurrency.deterministic if concurrency else False,
                deterministic_repeats=(
                    concurrency.deterministic_repeats if concurrency else 2
                ),
                mixed_timeout_requests=(
                    concurrency.mixed_timeout_requests if concurrency else 0
                ),
                recovery_probe=concurrency.recovery_probe if concurrency else False,
                payloads=payloads,
                on_response=canonicalize,
                raise_on_failure=False,
            )
            if progress:
                for item in result["results"]:
                    index = item.get("index")
                    if not isinstance(index, int) or index >= len(sample_ids):
                        continue
                    status = "passed" if item["status"] == "passed" else "failed"
                    progress.record(
                        sample_ids[index],
                        status,
                        duration_ms=float(item.get("duration_ms", 0)),
                        error=item.get("error"),
                        metrics={"token_count": item.get("token_count")},
                    )
                    print(
                        f"[model][{instance.suite_id}/{instance.run_id}] "
                        f"sample {progress.completed}/{progress.total}: {sample_ids[index]} {status}",
                        flush=True,
                    )
            self.store.atomic_write_json(
                case_dir / "assertions/assertions.json",
                [
                    {
                        "name": "all_concurrent_responses",
                        "passed": result["failed"] == 0,
                        "passed_count": result["passed"],
                        "failed_count": result["failed"],
                    }
                ],
            )
            result["cached_samples"] = cached_samples
            if result["failed"]:
                raise RuntimeError(f"{result['failed']} concurrent requests failed")
            return result
        payload = payloads[0]
        response = NDJSONClient().post(
            endpoint_url, payload, timeout_s=instance.timeout_s or endpoint.timeout_s
        )
        return self._canonical_response(
            instance, case_dir, payload, response, metadata[0]
        )

    def _canonical_response(
        self,
        instance: RunInstance,
        case_dir: Path,
        payload: dict,
        response,
        metadata: dict,
    ) -> dict:
        write_response_artifacts(self.store, case_dir, payload, response)
        text, _ = canonical_text(response)
        finish_data = response.finish_frame.data if response.finish_frame else None
        result = self._assert_outputs(
            instance,
            case_dir,
            text=text,
            finish_data=finish_data,
            metadata=metadata,
            protocol_checked=True,
        )
        return {"status": "passed", "duration_ms": response.duration_ms, **result}

    def _assert_outputs(
        self,
        instance: RunInstance,
        case_dir: Path,
        *,
        text: str,
        finish_data,
        metadata: dict,
        protocol_checked: bool,
        media_sources: list[Path] | None = None,
    ) -> dict:
        assertions = []
        if instance.assertions.protocol:
            protocol_passed = (
                protocol_checked or not instance.assertions.protocol_required
            )
            assertions.append(
                {
                    "name": "protocol",
                    "passed": protocol_passed,
                    "applicable": protocol_checked,
                    "required": instance.assertions.protocol_required,
                }
            )
            if not protocol_passed:
                raise ValueError("required OmniFlow NDJSON protocol was not observed")
        output_modalities = set(
            instance.output_modalities or instance.assertions.output_modalities
        )
        if "text" in output_modalities:
            passed = isinstance(text, str)
            assertions.append({"name": "text_output", "passed": passed})
            if not passed:
                raise ValueError("text output is missing")
        if instance.assertions.text_nonempty:
            passed = bool(text.strip())
            assertions.append({"name": "text_nonempty", "passed": passed})
            if not passed:
                raise ValueError("text output is empty")
        media_requested = bool({"image", "audio", "video"} & output_modalities) or bool(
            instance.assertions.image_openable or instance.assertions.audio_decodable
        )
        response_media = (
            materialize_response_media(
                case_dir,
                finish_data,
                allowed_roots=self._command_media_roots(case_dir),
            )
            if media_requested
            else []
        )
        # Request-template responses retain their historical discovery
        # behavior.  Command-backed runs pass an explicit delta, including an
        # empty list, so stale files can never satisfy a media assertion.
        if media_sources is None:
            roots = discover_media(case_dir, response_media)
        else:
            # Concurrent commands share the deployment's service output
            # directory and therefore observe each other's filesystem delta.
            # A structured terminal response is the strongest request-local
            # ownership proof; use its referenced media instead of every file
            # created by peer streams during the same snapshot window.
            if response_media:
                selected_sources = response_media
            else:
                generated_batch_sources = _select_generated_batch_media_sources(
                    case_dir, media_sources
                )
                selected_sources = (
                    generated_batch_sources
                    if generated_batch_sources is not None
                    else (
                        _select_measured_media_sources(case_dir, media_sources)
                        if _command_stress_report(case_dir) is not None
                        else media_sources
                    )
                )
            roots = _collapse_declared_media_aliases(case_dir, selected_sources)
        image_records = []
        audio_records = []
        video_records = []
        if "image" in output_modalities or instance.assertions.image_openable:
            image_records = canonicalize_images(
                self.store,
                case_dir,
                roots,
                reject_blank=instance.assertions.image_reject_blank,
            )
        if "audio" in output_modalities or instance.assertions.audio_decodable:
            audio_records = canonicalize_audio(
                self.store,
                case_dir,
                roots,
                min_duration_s=instance.assertions.audio_min_duration_s or 0.1,
            )
        if "video" in output_modalities:
            video_records = canonicalize_videos(
                self.store,
                case_dir,
                roots,
                min_frames=instance.assertions.video_min_frames or 1,
                min_duration_s=instance.assertions.video_min_duration_s or 0.0,
            )
        action_records = []
        if "action" in output_modalities:
            # A command-stress stdout record describes the aggregate run, not
            # an action response.  Its per-request action files are the exact
            # measured evidence and must take precedence over that summary.
            action_values = _command_stress_action_values(case_dir)
            if not action_values:
                action_value = None
                if (
                    isinstance(finish_data, Mapping)
                    and "action_response" in finish_data
                ):
                    action_value = finish_data["action_response"]
                elif text.strip():
                    # VLA request clients validate the NDJSON stream themselves
                    # and print the canonical public action object.
                    try:
                        printed_value = json.loads(text)
                    except json.JSONDecodeError:
                        printed_value = None
                    if isinstance(printed_value, Mapping):
                        action_value = printed_value.get(
                            "action_response", printed_value
                        )
                if action_value is not None:
                    action_values = [action_value]
            if not action_values:
                raise ValueError(
                    "action output is missing from terminal response and command JSON"
                )
            for index, value in enumerate(action_values):
                try:
                    action = ActionResponse.from_graph_value(value)
                except VLAContractError as error:
                    raise ValueError(f"invalid action output: {error}") from error
                actual_shape = (len(action.actions), len(action.actions[0]))
                expected_shape = instance.output_shapes.get("action")
                if expected_shape is not None and actual_shape != expected_shape:
                    raise ValueError(
                        "action output shape mismatch: expected "
                        f"{list(expected_shape)}, observed {list(actual_shape)}"
                    )
                action_payload = action.to_dict()
                output_name = (
                    "action.json"
                    if len(action_values) == 1
                    else f"action-{index:03d}.json"
                )
                self.store.atomic_write_json(
                    case_dir / "outputs/action" / output_name, action_payload
                )
                action_records.append(action_payload)
        if instance.output_cardinality is not None:
            measured_request_count = _measured_media_request_count(case_dir)
            observed_cardinality = {
                "text": 1,
                "image": len(image_records),
                "audio": len(audio_records),
                "video": len(video_records),
                "action": len(action_records),
            }
            for modality, expected_count in instance.output_cardinality.items():
                observed_count = observed_cardinality[modality]
                # A command-stress case owns one aggregate case directory but
                # writes one media artifact per measured request. Manifest
                # cardinality remains the per-request API contract.
                aggregate_expected = (
                    expected_count * measured_request_count
                    if modality in {"image", "audio", "video", "action"}
                    else expected_count
                )
                passed = observed_count == aggregate_expected
                assertions.append(
                    {
                        "name": f"{modality}_output_cardinality",
                        "passed": passed,
                        "expected": aggregate_expected,
                        "expected_per_request": expected_count,
                        "measured_request_count": measured_request_count,
                        "actual": observed_count,
                    }
                )
                if not passed:
                    expected_message = str(aggregate_expected)
                    if measured_request_count != 1:
                        expected_message += (
                            f" ({expected_count} per request x "
                            f"{measured_request_count})"
                        )
                    raise ValueError(
                        f"{modality} output cardinality mismatch: expected "
                        f"{expected_message}, observed {observed_count}"
                    )
        evaluator_by_modality = {
            "image": next(
                (
                    spec
                    for spec in instance.assertions.evaluators
                    if spec.kind in {"vision_judge", "vision_pairwise_judge"}
                ),
                None,
            ),
            "video": next(
                (
                    spec
                    for spec in instance.assertions.evaluators
                    if spec.kind in {"vision_judge", "vision_pairwise_judge"}
                ),
                None,
            ),
            "audio": next(
                (
                    spec
                    for spec in instance.assertions.evaluators
                    if spec.kind in {"asr_judge", "asr_pairwise_judge"}
                ),
                None,
            ),
        }
        retained_manifests = []
        for modality, records in (
            ("image", image_records),
            ("video", video_records),
            ("audio", audio_records),
        ):
            if not records:
                continue
            records = _attach_generated_sample_metadata(
                case_dir, self.store.run_root, records
            )
            evaluator = evaluator_by_modality[modality]
            retained = write_retained_case_manifest(
                case_dir=case_dir,
                run_root=self.store.run_root,
                modality=modality,
                records=records,
                source_run_id=f"{self.context.run_id}:{instance.id}",
                reference=(
                    evaluator.reference if evaluator and evaluator.reference else ""
                ),
                prompt=evaluator.prompt if evaluator and evaluator.prompt else "",
                measured_only=(
                    _command_stress_media_request_count(case_dir) is not None
                ),
            )
            retained_manifests.append(
                retained.relative_to(self.store.run_root).as_posix()
            )
        if instance.assertions.quality:
            quality = evaluate_quality(
                instance.assertions.quality,
                text=text,
                images=image_records,
                audio=audio_records,
                case_dir=case_dir,
            )
            self.store.atomic_write_json(case_dir / "metrics/quality.json", quality)
            assertions.extend(quality["metrics"])
            if not quality["passed"]:
                raise ValueError("blocking quality metric failed")
        provenance = {
            "expected": metadata.get("expected", {}),
            "asset_ids": metadata.get("asset_ids", []),
            "description": metadata.get("description"),
            "input_modalities": metadata.get(
                "input_modalities", list(instance.input_modalities)
            ),
            "case_type": metadata.get("case_type", instance.case_type),
            "synthetic": bool(metadata.get("synthetic", instance.synthetic)),
            "accuracy_eligible": bool(
                metadata.get(
                    "accuracy_eligible",
                    instance.accuracy_baseline_eligible,
                )
            ),
            "accuracy_baseline_exclusion_reason": metadata.get(
                "accuracy_baseline_exclusion_reason",
                instance.accuracy_baseline_exclusion_reason,
            ),
        }
        self.store.atomic_write_json(case_dir / "provenance.json", provenance)
        evaluations = None
        if instance.assertions.evaluators:
            deferred_specs = [
                spec
                for spec in instance.assertions.evaluators
                if self.defer_model_judges
                and spec.kind
                in {
                    "vision_judge",
                    "asr_judge",
                    "vision_pairwise_judge",
                    "asr_pairwise_judge",
                }
            ]
            inline_specs = [
                spec
                for spec in instance.assertions.evaluators
                if spec not in deferred_specs
            ]
            if deferred_specs:
                self.store.atomic_write_json(
                    case_dir / "metrics/deferred-evaluations.json",
                    {
                        "schema_version": "1.0",
                        "status": "pending",
                        "candidate_run_id": self.context.run_id,
                        "run_instance_id": instance.id,
                        "evaluators": [
                            spec.model_dump(mode="json") for spec in deferred_specs
                        ],
                        "retained_artifact_manifests": retained_manifests,
                    },
                )
            baseline_scores = {}
            for spec in inline_specs:
                if not spec.baseline:
                    continue
                path = Path(spec.baseline)
                if not path.is_file():
                    continue
                value = json.loads(path.read_text(encoding="utf-8"))
                selected = value.get("scores", value.get("metrics", value))
                score = selected.get(spec.id) if isinstance(selected, dict) else None
                if isinstance(score, dict):
                    score = score.get("score", score.get("value"))
                if isinstance(score, (int, float)):
                    baseline_scores[spec.id] = float(score)
            evaluations = evaluate(
                inline_specs,
                EvaluationContext(
                    case_dir=case_dir,
                    text=text,
                    images=image_records,
                    audio=audio_records,
                    videos=video_records,
                    expected=provenance["expected"],
                    asset_ids=provenance["asset_ids"],
                    case_type=provenance["case_type"],
                    synthetic=provenance["synthetic"],
                    accuracy_eligible=provenance["accuracy_eligible"],
                    baseline_scores=baseline_scores,
                ),
            )
            if inline_specs:
                self.store.atomic_write_json(
                    case_dir / "metrics/evaluations.json", evaluations
                )
                assertions.extend(
                    {
                        "name": f"evaluator:{item['id']}",
                        "passed": item["passed"],
                        "blocking": item["blocking"],
                        "score": item.get("score"),
                    }
                    for item in evaluations["evaluations"]
                )
                if not evaluations["passed"]:
                    raise ValueError("blocking evaluator failed")
            assertions.extend(
                {
                    "name": f"evaluator:{spec.id}",
                    "passed": False,
                    "blocking": spec.blocking,
                    "status": "deferred",
                }
                for spec in deferred_specs
            )
        self.store.atomic_write_json(
            case_dir / "assertions/assertions.json", assertions
        )
        return {
            "assertions": len(assertions),
            "evaluations": len(evaluations["evaluations"]) if evaluations else 0,
            "deferred_evaluations": (
                len(deferred_specs) if instance.assertions.evaluators else 0
            ),
            "asset_ids": provenance["asset_ids"],
            "retained_artifact_manifests": retained_manifests,
        }

    def _write_junit(self, summary: dict):
        suites = summary.get("suites", [])
        root = ET.Element("testsuite", name=self.manifest.name)
        total = failures = 0
        if summary.get("failure"):
            total += 1
            failures += 1
            case = ET.SubElement(
                root, "testcase", classname=self.manifest.name, name="harness"
            )
            failure = ET.SubElement(
                case, "failure", message=summary.get("failure_category") or "failed"
            )
            failure.text = _xml_safe_text(summary["failure"])
        for suite in suites:
            if suite.get("failure") and not suite.get("runs"):
                total += 1
                failures += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name="deployment"
                )
                failure = ET.SubElement(case, "failure", message="deployment")
                failure.text = _xml_safe_text(suite["failure"])
            for run in suite.get("runs", []):
                total += 1
                case = ET.SubElement(
                    root,
                    "testcase",
                    classname=suite["suite_id"],
                    name=run["run_instance_id"],
                )
                if run["verdict"] == "failed":
                    failures += 1
                    failure = ET.SubElement(
                        case, "failure", message=run.get("failure_category") or "failed"
                    )
                    failure.text = _xml_safe_text(run.get("failure", "failed"))
            for gate_name, gate in (
                ("accuracy-regression", suite.get("accuracy_regression")),
                ("performance-regression", suite.get("performance_regression")),
            ):
                if gate is None:
                    continue
                total += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name=gate_name
                )
                if gate.get("regressed"):
                    failures += 1
                    failure = ET.SubElement(case, "failure", message=gate_name)
                    failure.text = _xml_safe_text(
                        json.dumps(gate, ensure_ascii=False, sort_keys=True)
                    )
            if (
                suite.get("failure")
                and suite.get("runs")
                and not any(run.get("verdict") == "failed" for run in suite["runs"])
            ):
                # Lifecycle and suite-level gates can fail after every request
                # case passed.  Preserve that failure in JUnit as its own case.
                total += 1
                failures += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name="suite-gate"
                )
                failure = ET.SubElement(case, "failure", message="suite")
                failure.text = _xml_safe_text(suite["failure"])
        root.set("tests", str(total))
        root.set("failures", str(failures))
        root.set("time", f"{summary.get('duration_ms', 0) / 1000:.6f}")
        ET.ElementTree(root).write(
            self.store.run_root / "junit.xml", encoding="utf-8", xml_declaration=True
        )

    def _write_summary_markdown(self, summary: dict) -> None:
        lines = [
            f"# Omni-Flow CI: {self.manifest.name}",
            "",
            f"- Verdict: **{summary.get('verdict', 'unknown')}**",
            f"- Run: `{summary.get('run_id')}`",
            f"- Variant / level: `{summary.get('variant')}` / `{summary.get('level')}`",
            f"- Duration: `{summary.get('duration_ms', 0):.1f} ms`",
            "- Managed Redis: `{}{}; {}`".format(
                summary.get("managed_redis", {}).get("host") or "n/a",
                (
                    f":{summary.get('managed_redis', {}).get('port')}"
                    if summary.get("managed_redis", {}).get("port")
                    else ""
                ),
                summary.get("managed_redis", {}).get("status", "not_required"),
            ),
            "- Owned shared memory: `{}; {}`".format(
                summary.get("owned_shm", {}).get("path") or "n/a",
                summary.get("owned_shm", {}).get("status", "not_required"),
            ),
            "- Generated media review: `{}` artifacts, `{}` pending; "
            "machine judges `{}` (see `manual-review.md`)".format(
                summary.get("manual_review", {}).get("artifact_count", 0),
                summary.get("manual_review", {}).get("manual_pending_count", 0),
                summary.get("manual_review", {}).get("judge_counts", {}),
            ),
            "",
        ]
        if summary.get("failure"):
            lines.extend(["## Harness failure", "", str(summary["failure"]), ""])
        lines.extend(
            [
                "## Suites",
                "",
                "| Suite | Verdict | Runs | Failure |",
                "|---|---:|---:|---|",
            ]
        )
        for suite in summary.get("suites", []):
            failure = (
                str(suite.get("failure") or "").replace("|", "\\|").replace("\n", " ")
            )
            lines.append(
                f"| {suite['suite_id']} | {suite['verdict']} | {len(suite.get('runs', []))} | {failure} |"
            )
        lines.extend(
            [
                "",
                "## Cases",
                "",
                "| Suite | Case | Verdict | Duration (ms) |",
                "|---|---|---:|---:|",
            ]
        )
        for suite in summary.get("suites", []):
            for run in suite.get("runs", []):
                lines.append(
                    f"| {suite['suite_id']} | {run['run_instance_id']} | {run['verdict']} | "
                    f"{run.get('duration_ms', 0):.1f} |"
                )
        self.store.atomic_write_text(
            self.store.run_root / "summary.md", "\n".join(lines) + "\n"
        )

    def _inventory_for(self, plan: SuitePlan) -> dict[str, NodeBinding]:
        inventory = dict(self.inventory)
        if self.resource_inventory is not None:
            allocations = ResourceAllocator(self.resource_inventory).allocate(
                list(plan.deployment.nodes),
                transport=("local" if plan.deployment.strategy == "local" else None),
            )
            inventory.update({item.node_id: item.to_binding() for item in allocations})
            self.store.atomic_write_json(
                self.store.run_root / "resources" / plan.suite.id / "allocation.json",
                {
                    "suite_id": plan.suite.id,
                    "allocations": [asdict(item) for item in allocations],
                },
            )
        hostname = socket.gethostname()
        cwd = os.getcwd()
        missing = {node.id for node in plan.deployment.nodes} - set(inventory)
        if missing and plan.deployment.strategy == "distributed":
            raise ValueError(
                "distributed deployment requires explicit inventory/resource bindings; "
                f"missing nodes: {sorted(missing)}"
            )
        for node in plan.deployment.nodes:
            inventory.setdefault(
                node.id, NodeBinding(node.id, hostname, cwd, transport="local")
            )
        node_specs = {node.id: node for node in plan.deployment.nodes}
        needs_runtime_identity = any(
            binding.resolved_transport == "local"
            and str(
                binding.attributes.get(
                    "accelerator_type",
                    (
                        node_specs[node_id].resources.accelerator_type
                        if node_id in node_specs and node_specs[node_id].resources
                        else "cpu"
                    ),
                )
            ).lower()
            in {"gpu", "npu"}
            for node_id, binding in inventory.items()
        )
        runtime_identity = (
            _local_accelerator_runtime_identity() if needs_runtime_identity else {}
        )
        if runtime_identity:
            for node_id, binding in list(inventory.items()):
                if binding.resolved_transport != "local":
                    continue
                attributes = dict(binding.attributes)
                requirement = (
                    node_specs.get(node_id).resources if node_id in node_specs else None
                )
                declared = str(
                    attributes.get(
                        "accelerator_type",
                        requirement.accelerator_type if requirement else "cpu",
                    )
                ).lower()
                if declared != runtime_identity.get("platform"):
                    continue
                attributes.update(
                    {
                        key: value
                        for key, value in runtime_identity.items()
                        if key != "platform" and value not in (None, "")
                    }
                )
                attributes.setdefault("accelerator_type", declared)
                attributes.setdefault("machine_id", hostname)
                inventory[node_id] = NodeBinding(
                    binding.id,
                    binding.host,
                    binding.workdir,
                    attributes,
                    binding.transport,
                )
        return inventory


def _failure_category(error: Exception | None) -> str | None:
    if error is None:
        return None
    if isinstance(error, LogAnalysisFailure):
        return "log"
    name = type(error).__name__.lower()
    if "protocol" in name:
        return "protocol"
    if "timeout" in name:
        return "infra"
    if "connection" in name or "urlerror" in name:
        return "infra"
    if "media" in name:
        return "quality"
    if isinstance(error, CommandExecutionError):
        return "execution"
    return "correctness"


def _log_analysis_config(spec: LogAnalysisSpec) -> LogAnalysisConfig:
    values = {
        "ignore_patterns": tuple(spec.ignore_patterns),
        "allowed_count": spec.allowed_count,
        "fatal_blocking": spec.fatal_blocking,
        "max_file_bytes": spec.max_file_bytes,
        "truncation_policy": spec.truncation_policy,
        "binary_policy": spec.binary_policy,
        "missing_policy": spec.missing_policy,
        "excerpt_chars": spec.excerpt_chars,
        "binary_probe_bytes": spec.binary_probe_bytes,
    }
    if spec.rules:
        values["rules"] = tuple(
            LogRule(
                id=rule.id,
                pattern=rule.pattern,
                allowed_count=rule.allowed_count,
                fatal=rule.fatal,
                ignore_case=rule.ignore_case,
            )
            for rule in spec.rules
        )
    return LogAnalysisConfig(**values)


def _background_ownership(result: Mapping, run_id: str) -> dict | None:
    if result.get("phase") != "start" or not isinstance(result.get("stdout"), str):
        return None
    try:
        value = json.loads(result["stdout"])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict):
        return None
    if value.get("run_id") != run_id or not isinstance(value.get("log_path"), str):
        return None
    if value.get("node_id") != result.get("node_id"):
        return None
    return value


def _git_source_state(root: Path) -> dict[str, object]:
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0 or revision.returncode != 0:
        raise ValueError("could not validate source worktree for baseline update")
    entries = [value for value in status.stdout.split(b"\0") if value]
    return {
        "dirty": bool(entries),
        "entry_count": len(entries),
        "git_sha": revision.stdout.strip(),
    }


def _owned_log_candidate(run_root: Path, configured: str) -> Path | None:
    """Accept only the executor's explicit run-owned background log namespace."""

    root = run_root.resolve()
    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return None
    if relative.parts[:2] != ("logs", "nodes"):
        return None
    # Do not resolve here.  ``analyze_logs`` must see and reject a symlink or
    # a ``..`` escape instead of silently following it.
    return candidate


def _safe_log_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", value)[:96] or "unknown"


def _local_accelerator_runtime_identity() -> dict[str, str]:
    """Collect stable local software identity without importing a model stack."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        query = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        rows = [
            [part.strip() for part in line.split(",", 1)]
            for line in query.stdout.splitlines()
            if line.strip()
        ]
        details = subprocess.run(
            [nvidia_smi],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        cuda = re.search(r"CUDA Version:\s*([0-9.]+)", details.stdout)
        if query.returncode == 0 and rows and all(len(row) == 2 for row in rows):
            models = sorted({row[0] for row in rows})
            drivers = sorted({row[1] for row in rows})
            return {
                "platform": "gpu",
                "accelerator_model": "+".join(models),
                "driver_version": "+".join(drivers),
                "cuda_version": cuda.group(1) if cuda else "unknown",
            }
    npu_smi = shutil.which("npu-smi")
    if npu_smi:
        result = subprocess.run(
            [npu_smi, "info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            version = os.environ.get("ASCEND_VERSION") or os.environ.get("CANN_VERSION")
            return {
                "platform": "npu",
                "runtime_version": "npu-smi",
                "cann_version": version or "unknown",
            }
    return {}


def _plan_dict(plan: ExecutionPlan) -> dict:
    return {
        "model": plan.model,
        "level": plan.level,
        "suites": [
            {
                "id": suite.suite.id,
                "restart_policy": suite.suite.restart_policy,
                "managed_redis": suite.deployment.uses_managed_redis(),
                "owned_shm": suite.deployment.strategy == "local",
                "startup_waves": [
                    [node.id for node in wave.nodes] for wave in suite.startup_waves
                ],
                "shutdown_waves": [
                    [node.id for node in wave.nodes] for wave in suite.shutdown_waves
                ],
                "runs": [
                    {
                        **asdict(run),
                        "assertions": run.assertions.model_dump(mode="json"),
                        "required_environment": [
                            item.model_dump(mode="json")
                            for item in run.required_environment
                        ],
                        "concurrency": (
                            run.concurrency.model_dump(mode="json")
                            if run.concurrency
                            else None
                        ),
                        "performance": (
                            run.performance.model_dump(mode="json")
                            if run.performance
                            else None
                        ),
                        "instance_id": run.id,
                    }
                    for run in suite.run_instances
                ],
            }
            for suite in plan.suites
        ],
    }


def load_inventory(path: str | Path | None) -> dict[str, NodeBinding]:
    if path is None:
        return {}
    raw = json.loads(os.path.expandvars(Path(path).read_text(encoding="utf-8")))
    nodes = raw.get("nodes", raw)
    result = {}
    for node_id, value in nodes.items():
        if not isinstance(value, dict):
            raise ValueError(f"inventory node {node_id!r} must be an object")
        if not value.get("host") and not value.get("ip"):
            raise ValueError(f"inventory node {node_id!r} requires host or ip")
        attributes = dict(value.get("attributes", {}))
        for key in (
            "ssh_user",
            "ssh_port",
            "ssh_options",
            "machine_id",
            "accelerator_type",
            "accelerator_model",
            "accelerator_count",
            "device_ids",
        ):
            if key in value:
                attributes[key] = str(value[key])
        result[node_id] = NodeBinding(
            id=node_id,
            host=value.get("host", value.get("ip")),
            workdir=value.get("workdir"),
            attributes=attributes,
            transport=value.get("transport", value.get("executor")),
        )
    return result


def _json_hash(value) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _output_token_stat_total(
    metric: object, *, default_count: int
) -> tuple[float, int] | None:
    if not isinstance(metric, Mapping):
        return None
    count = metric.get("count")
    if not isinstance(count, (int, float)) or count <= 0:
        value = metric.get("value")
        if isinstance(value, (int, float)) and value >= 0 and default_count > 0:
            return float(value), int(default_count)
        return None
    for field in ("total", "sum"):
        value = metric.get(field)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value), int(count)
    for field in ("avg", "mean", "value"):
        value = metric.get(field)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value) * int(count), int(count)
    return None


def _output_token_jsonl_total(path: Path) -> tuple[float, int] | None:
    total = 0.0
    count = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                value = (
                    row.get("output_tokens")
                    if isinstance(row, Mapping)
                    else None
                )
                if not isinstance(value, (int, float)) or value < 0:
                    return None
                total += float(value)
                count += 1
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return (total, count) if count else None


def _collapse_declared_media_aliases(
    case_dir: Path,
    media_sources: list[Path],
) -> list[Path]:
    """Drop client copies that explicitly alias the same service output.

    Generation clients commonly retain both the service-owned source file and
    a requested ``OMNI_CI_OUTPUT_DIR`` copy.  They describe that relationship
    as ``source_media``/``output_media`` in a structured result.  Counting both
    paths as separate model outputs breaks the per-request cardinality contract.

    Only an explicit pair whose two paths are already in the run-owned media
    delta and whose bytes match is collapsed.  Equal outputs from independent
    requests remain distinct.
    """

    selected = {Path(path).resolve(): Path(path) for path in media_sources}
    aliases: set[Path] = set()

    def resolve_selected(raw: object) -> Path | None:
        if not isinstance(raw, str) or not raw:
            return None
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = case_dir / candidate
        resolved = candidate.resolve()
        return resolved if resolved in selected else None

    def visit(value: object) -> None:
        if isinstance(value, dict):
            source = resolve_selected(value.get("source_media"))
            output = resolve_selected(value.get("output_media"))
            if source is not None and output is not None and source != output:
                if (
                    source.stat().st_size == output.stat().st_size
                    and _streaming_file_sha256(source) == _streaming_file_sha256(output)
                ):
                    aliases.add(output)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    output_root = case_dir / "outputs"
    if output_root.is_dir():
        for result_path in sorted(output_root.rglob("*.json")):
            if result_path.is_symlink() or not result_path.is_file():
                continue
            try:
                visit(json.loads(result_path.read_text(encoding="utf-8")))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
    return [path for path in media_sources if Path(path).resolve() not in aliases]


def _select_measured_media_sources(
    case_dir: Path,
    media_sources: list[Path],
) -> list[Path]:
    """Exclude command-stress warmup media from generated-media evidence.

    The stress report owns immutable per-attempt directories and labels every
    result as ``warmup`` or ``measured``.  Generated-media clients retain a
    request-owned output copy and record it beside the service source.  Prefer
    that copy because its path proves the exact request/phase association
    needed by deferred pairwise judges.
    """

    located = _command_stress_report(case_dir)
    if located is None:
        return media_sources
    report_path, report = located
    results = report.get("results")
    warmups = report.get("warmup_results")
    if not isinstance(results, list) or not isinstance(warmups, list):
        return media_sources

    selected = {Path(path).resolve(): Path(path) for path in media_sources}
    media_suffixes = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".wav",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
    }

    def attempt_media(attempt: object) -> set[Path]:
        if not isinstance(attempt, dict) or attempt.get("phase") != "measured":
            return set()
        request_dir_raw = attempt.get("request_dir")
        if not isinstance(request_dir_raw, str):
            return set()
        request_dir = Path(request_dir_raw).resolve()
        artifacts_dir = report.get("artifacts_dir")
        allowed_root = (
            Path(artifacts_dir).resolve()
            if isinstance(artifacts_dir, str) and artifacts_dir
            else report_path.with_suffix(".requests").resolve()
        )
        try:
            allowed_root.relative_to((case_dir / "outputs").resolve())
        except ValueError:
            return set()
        if not request_dir.is_relative_to(allowed_root) or not request_dir.is_dir():
            return set()
        found: set[Path] = set()
        for media_path in sorted(request_dir.iterdir()):
            if (
                media_path.is_symlink()
                or media_path.suffix.casefold() not in media_suffixes
            ):
                continue
            resolved_media = media_path.resolve()
            if resolved_media in selected:
                found.add(resolved_media)
        for payload_path in sorted(request_dir.glob("*.json")):
            try:
                payload = json.loads(payload_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            # This request-owned copy is stronger evidence than the service
            # source. It is intentionally allowed even though it was not part
            # of the service-output pre/post snapshot.
            raw_output = payload.get("output_media")
            if isinstance(raw_output, str) and raw_output:
                output = Path(raw_output)
                if not output.is_absolute():
                    output = request_dir / output
                if output.is_symlink():
                    continue
                try:
                    resolved_output = output.resolve(strict=True)
                    resolved_output.relative_to(request_dir)
                except (FileNotFoundError, OSError, ValueError):
                    continue
                if (
                    resolved_output.is_file()
                    and resolved_output.suffix.casefold() in media_suffixes
                ):
                    found.add(resolved_output)
                    continue
            for key in ("source_media",):
                raw = payload.get(key)
                if not isinstance(raw, str) or not raw:
                    continue
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = request_dir / candidate
                resolved = candidate.resolve()
                if resolved in selected:
                    found.add(resolved)
        return found

    measured = set().union(*(attempt_media(result) for result in results))
    if not measured:
        # Once a structured stress report exists, phase ownership is part of
        # the evidence contract. Falling back to the unclassified delta could
        # let a warmup artifact satisfy a measured-request assertion.
        return []
    return sorted(measured, key=lambda path: path.as_posix())


def _streaming_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _promotion_metric_policies(specs: list) -> dict[str, dict[str, Any]]:
    """Build one unambiguous promotion contract from blocking run specs."""

    policies: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if not spec.blocking:
            continue
        declared: dict[str, dict[str, Any]] = {}
        for name in spec.field_map:
            lower = name in LOWER_IS_BETTER
            policy: dict[str, Any] = {
                "direction": "lower" if lower else "higher",
                "required": True,
            }
            if lower:
                policy["percentiles"] = ["p50", "p95", "p99"]
            else:
                policy["statistic"] = "p50"
            declared[name] = policy
        for name, metric in spec.metrics.items():
            policy = {
                "direction": metric.direction,
                # Promotion is stricter than runtime extraction: an optional
                # metric cannot disappear and let a partial candidate win.
                "required": True,
            }
            if metric.percentiles is not None:
                policy["percentiles"] = list(metric.percentiles)
            else:
                policy["statistic"] = metric.statistic
            declared[name] = policy
        for name, policy in sorted(declared.items()):
            previous = policies.get(name)
            if previous is not None and previous != policy:
                raise ValueError(
                    f"blocking baseline metric {name!r} has conflicting declarations"
                )
            policies[name] = policy
    return policies


def _nested_value(value, path: str):
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"performance field not found: {path}")
        current = current[part]
    return current


def _validate_warmup_result(value: dict, spec) -> dict[str, Any]:
    """Fail closed unless warmup ran, succeeded, and was excluded from data."""

    success = _nested_value(value, spec.success_path)
    failures = _nested_value(value, spec.failure_path)
    excluded = _nested_value(value, spec.excluded_path)
    for label, selected in (("success", success), ("failure", failures)):
        if isinstance(selected, bool) or not isinstance(selected, (int, float)):
            raise ValueError(f"warmup {label} count must be numeric")
        if float(selected) < 0 or not float(selected).is_integer():
            raise ValueError(f"warmup {label} count must be a non-negative integer")
    passed = (
        int(success) >= spec.minimum_successes
        and int(failures) == 0
        and excluded is True
    )
    report = {
        "schema_version": "1.0",
        "passed": passed,
        "minimum_successes": spec.minimum_successes,
        "success_count": int(success),
        "failure_count": int(failures),
        "excluded_from_measurements": excluded is True,
        "paths": {
            "success": spec.success_path,
            "failure": spec.failure_path,
            "excluded": spec.excluded_path,
        },
    }
    return report


def _canonical_command_text(stdout: str) -> str:
    frames = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("kind"), str):
            frames.append(value)
    finishes = [item for item in frames if item.get("kind") == "finish"]
    if finishes and isinstance(finishes[-1].get("data"), dict):
        data = finishes[-1]["data"]
        if isinstance(data.get("full_output_text"), str):
            return data["full_output_text"]
        chunks = [
            item.get("data", {}).get("output_text", "")
            for item in frames
            if isinstance(item.get("data"), dict)
        ]
        if any(chunks):
            return "".join(chunks)
    return stdout
