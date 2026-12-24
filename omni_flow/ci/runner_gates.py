"""Accuracy and performance baseline gating mixin for CI SuiteRunner."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from .artifacts import find_case_artifacts
from .baseline import (
    accuracy_failure_reason,
    baseline_key,
    mixed_batch_scope,
    validate_mixed_batch_contract,
    validate_timing_contract,
)
from .client_report import _nested_value, _validate_warmup_result
from .evaluators import evaluate_accuracy_tolerance
from .manifest import PerformanceSpec, RunSpec
from .metrics import (
    aggregate_performance,
    compare_performance_baseline,
    evaluate_metric_contracts,
)
from .executor import NodeBinding
from .planner import RunInstance, SuitePlan
from .runner_helpers import (
    _git_source_state,
    _json_hash,
    _local_accelerator_runtime_identity,
    _promotion_metric_policies,
)


class SuiteGateMixin:
    """Suite-level accuracy and performance baseline evaluation methods."""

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
                    for path in find_case_artifacts(
                        self.store.case_dir(run.suite_id, run.run_id, run.iteration),
                        "metrics/evaluations.json",
                    )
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
                    "dimensions": dimensions,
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

    def _failed_performance_comparison(
        self, *, error: Exception, aggregate_path: Path, regression_path: Path,
        details: dict, contracts: list[dict], comparisons: list[dict],
    ) -> dict:
        """Retain completed measurement evidence when comparison is impossible.

        The error still fails the suite, including for a diagnostic baseline.
        This path never queues a capture/update or changes the timing contract.
        """
        result = {
            "schema_version": "2.0", **details,
            "aggregate": aggregate_path.relative_to(self.store.run_root).as_posix(),
            "measurement_available": True, "comparison_failed": True,
            "status": "error", "error": str(error), "capture": None,
            "contracts": contracts, "baselines": comparisons,
            "regressed": any(item.get("regressed", False) for item in comparisons)
                or any(not item["passed"] for item in contracts),
            "blocking_regressed": True,
        }
        self.store.atomic_write_json(regression_path, result)
        return result

    def _evaluate_suite_performance(
        self, plan: SuitePlan, inventory: Mapping[str, NodeBinding],
        *, results: list[dict] | None = None,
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
        outcomes = {row["run_instance_id"]: row for row in results or []}
        per_run = []
        for instances in workload_groups.values():
            group=tuple(instances)
            incomplete = results is not None and any(
                outcomes.get(instance.id, {}).get("verdict") not in {"passed", "flaky"}
                for instance in group
            )
            if incomplete:
                per_run.append(self._unmeasured_performance_workload(
                    plan, group, legacy_artifact_names=len(workload_groups)==1))
            else:
                per_run.append(self._evaluate_performance_workload(
                    plan, group, inventory,
                    legacy_artifact_names=len(workload_groups)==1))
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

    def _unmeasured_performance_workload(
        self, plan: SuitePlan, instances: tuple[RunInstance, ...], *,
        legacy_artifact_names: bool,
    ) -> dict:
        """Record why no baseline operation is allowed, without inventing data.

        A command can fail before creating metrics, or a repeat can stop early.
        Neither case is an aggregate of the remaining successful iterations.
        """
        eligible=all(run.performance_baseline_eligible for run in instances)
        operation=self.baseline_mode in {"capture", "update"} and eligible
        reason="performance workload did not complete every declared iteration successfully"
        result={
            "schema_version":"2.0", "scope":"run", "run_id":instances[0].run_id,
            "run_instance_ids":[run.id for run in instances],
            "iterations":[run.iteration for run in instances],
            "status": ("update_skipped" if self.baseline_mode=="update" else "capture_skipped") if operation else "not_evaluated",
            "measurement_available":False, "measurement_failure_reason":reason,
            "capture":None, "baseline_key":None, "dimensions":None,
            "baseline_eligible":eligible, "regressed":False, "blocking_regressed":False,
            "baselines":[], "contracts":[],
        }
        path=(self.store.run_root / "aggregate" / plan.suite.id / "regression.json"
              if legacy_artifact_names else self.store.run_root / "aggregate" /
              plan.suite.id / "regressions" / f"{instances[0].run_id}.json")
        self.store.atomic_write_json(path,result)
        if operation:
            self._pending_baseline_captures.append({
                "kind":"performance", "key":None, "measurement_available":False,
                "result":result, "artifact_path":path,
            })
        return result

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
        # complete mixed-batch wall time/throughput own the blocking baseline
        # only when that batch gate is enabled. A diagnostic-only batch must
        # not silently disable each workload's explicit blocking contract.
        comparison_blocking = spec.blocking and not (
            plan.suite.restart_policy != "per_run"
            and self.manifest.execution.schedule == "mixed"
            and self.manifest.execution.batch_performance is not None
            and self.manifest.execution.batch_performance.blocking
        )
        # Capture runs create immutable candidates and never compare against an
        # older promoted baseline.  This lets manifests safely use
        # missing_baseline=fail in normal CI without making first capture
        # impossible.
        try:
            if baseline_eligible and self.baseline_mode != "capture":
                assert key is not None
                baseline_path = self._baseline_path(spec.baseline, key)
                if baseline_path is not None:
                    if baseline_path.is_file():
                        validate_timing_contract(dimensions, json.loads(baseline_path.read_text(encoding="utf-8")))
                    if not baseline_path.is_file() and self.baseline_mode == "update":
                        comparisons.append(
                            {
                                "baseline": str(baseline_path),
                                "status": "bootstrap_pending",
                                "regressed": False,
                                "blocking": comparison_blocking,
                            }
                        )
                    elif (
                        not baseline_path.is_file()
                        and spec.missing_baseline == "record"
                        and self.workload_profile != "release"
                    ):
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
        except Exception as error:
            regression_path = (
                self.store.run_root / "aggregate" / plan.suite.id / "regression.json"
                if legacy_artifact_names else self.store.run_root / "aggregate" /
                plan.suite.id / "regressions" / f"{run_id}.json")
            return self._failed_performance_comparison(
                error=error, aggregate_path=aggregate_path, regression_path=regression_path,
                details={"scope": "run", "run_id": run_id,
                         "run_instance_ids": [instance.id for instance in instances],
                         "iterations": [instance.iteration for instance in instances],
                         "baseline_key": key, "dimensions": dimensions,
                         "baseline_eligible": baseline_eligible,
                         "baseline_exclusion_reason": exclusion_reason},
                contracts=contracts, comparisons=comparisons)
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
        if (
            self.baseline_store
            and self.baseline_mode in {"capture", "update"}
            and self.manifest.runtime.model_revision in {
                None,
                "",
                "unknown",
                "unconfigured",
            }
        ):
            raise ValueError(
                "keyed baseline capture/update requires runtime.model_revision"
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
        platforms = {item["platform"] for item in accelerators}
        # CPU gateways/support services do not change the accelerator platform.
        # Keep their complete placement in devices/topology, without making a
        # GPU workload miss its existing GPU baseline merely by adding a gateway.
        if platforms - {"cpu"}:
            platforms.discard("cpu")
        platforms = sorted(platforms)
        selected_instances = (
            plan.run_instances if workload_instances is None else workload_instances
        )
        fixed_warmup = {
            run.run_id: {
                "successes": run.performance.warmup.expected_successes,
                "concurrency": run.performance.warmup.expected_concurrency,
                "execution_schedule": self.manifest.execution.schedule,
            }
            for run in selected_instances
            if run.performance is not None
            and run.performance.warmup is not None
            and run.performance.warmup.expected_successes is not None
        }
        timing_identities = {
            run.run_id: run.performance.timing_identity for run in selected_instances
            if run.performance is not None and run.performance.timing_identity is not None
        }
        return {
            **({"warmup_policy": fixed_warmup} if fixed_warmup else {}),
            **({"timing_identity": timing_identities} if timing_identities else {}),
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
                    self.manifest.resolved_max_service_concurrency(
                        self.workload_profile
                    )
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

