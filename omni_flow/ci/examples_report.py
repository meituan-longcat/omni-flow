"""Artifact-backed final report for the ``examples`` pipeline command.

The discovery selection is a plan, not proof that a benchmark ran.  This
module joins that plan with the model ``plan.json`` / ``summary.json`` and the
case metric artifacts written by :class:`SuiteRunner`.  It deliberately does
not rediscover manifests or infer scores from logs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

from .artifacts import find_case_artifacts


SCHEMA_VERSION = "1.0"
REPORT_JSON = "examples-summary.json"
REPORT_MARKDOWN = "examples-summary.md"


def build_examples_report(
    run_root: str | Path,
    pipeline_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a deterministic, fail-closed report from run-owned artifacts.

    ``errors`` means a passed pipeline cannot prove what it ran or cannot
    recover a required score/metric artifact.  A failed benchmark is allowed
    to have stopped before producing its declared metric; that remains visible
    as a warning because the benchmark verdict already fails closed.
    """

    root = Path(run_root).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    pipeline_verdict = str(pipeline_summary.get("verdict") or "failed")

    if pipeline_summary.get("command") != "examples":
        errors.append("examples report requires pipeline command='examples'")

    discovery = pipeline_summary.get("discovery")
    if not isinstance(discovery, Mapping):
        discovery = {}
        errors.append("pipeline summary is missing discovery artifacts")

    selected_raw = _record_list(discovery.get("selected"), "discovery.selected", errors)
    skipped_raw = _record_list(discovery.get("skipped"), "discovery.skipped", errors)
    discovered_raw = _record_list(
        discovery.get("discovered"), "discovery.discovered", errors
    )

    selected_stages: list[dict[str, Any]] = []
    selected_by_id: dict[str, dict[str, Any]] = {}
    for order, raw in enumerate(selected_raw, 1):
        stage = _stage_record(raw, order=order, selected=True, errors=errors)
        stage_id = stage["stage_id"]
        if stage_id in selected_by_id:
            errors.append(f"duplicate selected stage id: {stage_id!r}")
            continue
        selected_by_id[stage_id] = stage
        selected_stages.append(stage)

    skipped_stages: list[dict[str, Any]] = []
    skipped_ids: set[str] = set()
    for order, raw in enumerate(skipped_raw, 1):
        stage = _stage_record(raw, order=order, selected=False, errors=errors)
        stage_id = stage["stage_id"]
        reason = raw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"skipped stage {stage_id!r} has no non-empty reason")
            reason = "missing skip reason"
        verdict = raw.get("verdict", "skipped")
        if verdict != "skipped":
            errors.append(f"skipped stage {stage_id!r} has invalid verdict {verdict!r}")
        if stage_id in skipped_ids:
            errors.append(f"duplicate skipped stage id: {stage_id!r}")
            continue
        if stage_id in selected_by_id:
            errors.append(f"stage is both selected and skipped: {stage_id!r}")
        skipped_ids.add(stage_id)
        skipped_stages.append(
            {
                **stage,
                "verdict": "skipped",
                "reason": str(reason),
                "skip_source": str(raw.get("skip_source") or "selection"),
            }
        )

    discovered_ids = {
        str(item.get("stage_id"))
        for item in discovered_raw
        if isinstance(item.get("stage_id"), str) and item.get("stage_id")
    }
    accounted_ids = set(selected_by_id) | skipped_ids
    if discovered_ids and discovered_ids != accounted_ids:
        missing = sorted(discovered_ids - accounted_ids)
        unknown = sorted(accounted_ids - discovered_ids)
        message = (
            "discovery accounting mismatch: "
            f"unaccounted={missing}, unknown={unknown}"
        )
        # Selection failures leave the discovery inventory intact but never
        # publish selected/skipped accounting.  Preserve that useful inventory
        # without turning an already-failed pre-selection run into a second
        # report failure.  A passed run (or a run that completed selection)
        # must still prove that every discovered stage was accounted for.
        selection_pending = discovery.get("selection_mode") in (None, "pending")
        if pipeline_verdict != "passed" and selection_pending:
            warnings.append(message)
        else:
            errors.append(message)

    invocation = _load_invocation(root, errors, required=bool(selected_stages))
    preflight_only = bool(invocation.get("preflight_only"))
    dry_run_models = bool(invocation.get("dry_run_models"))

    model_records = _record_list(
        pipeline_summary.get("models"), "pipeline models", errors
    )
    seen_model_stages: set[str] = set()
    executed_benchmarks: list[dict[str, Any]] = []
    unexecuted_benchmarks: list[dict[str, Any]] = []
    quality_scores: list[dict[str, Any]] = []
    performance_metrics: list[dict[str, Any]] = []

    for attempt_order, model_record in enumerate(model_records, 1):
        stage_id = _nonempty_string(model_record.get("stage"))
        if stage_id is None:
            errors.append(f"model record {attempt_order} is missing stage id")
            continue
        if stage_id in seen_model_stages:
            errors.append(f"duplicate model execution record: {stage_id!r}")
            continue
        seen_model_stages.add(stage_id)
        stage = selected_by_id.get(stage_id)
        if stage is None:
            errors.append(f"executed model stage was not selected: {stage_id!r}")
            continue

        stage["attempt_order"] = attempt_order
        model_summary = model_record.get("summary")
        if not isinstance(model_summary, Mapping):
            errors.append(f"model stage {stage_id!r} has no summary mapping")
            stage.update({"status": "attempted_no_benchmark", "verdict": "failed"})
            continue
        model_summary = dict(model_summary)
        selected_suite = str(model_record.get("suite") or stage.get("suite") or "")
        suite_summary = next(
            (
                item
                for item in model_summary.get("suites", [])
                if isinstance(item, Mapping)
                and str(item.get("suite_id") or "") == selected_suite
            ),
            None,
        )
        model_verdict = str(
            (suite_summary or {}).get("verdict")
            or model_summary.get("verdict")
            or "failed"
        )
        stage["verdict"] = model_verdict

        artifact_value = model_record.get("artifact_root")
        if artifact_value in (None, ""):
            if model_verdict != "planned":
                errors.append(
                    f"model stage {stage_id!r} has verdict {model_verdict!r} "
                    "without an artifact root"
                )
            stage.update(
                {
                    "status": "planned",
                    "benchmark_count": 0,
                    "not_executed_reason": str(
                        model_summary.get("reason")
                        or stage.get("execution_reason")
                        or "preflight-only stage"
                    ),
                }
            )
            continue

        model_root = _owned_path(
            root, artifact_value, f"model {stage_id} artifact root", errors
        )
        if model_root is None:
            stage.update({"status": "attempted_no_benchmark", "benchmark_count": 0})
            continue

        artifact_summary = _read_json(
            model_root / "summary.json", root, f"model {stage_id} summary", errors
        )
        if artifact_summary is None:
            if model_verdict == "passed":
                errors.append(
                    f"passed model stage {stage_id!r} has no summary artifact"
                )
        elif artifact_summary != model_summary:
            errors.append(
                f"model stage {stage_id!r} embedded summary differs from summary.json"
            )

        if model_verdict == "planned" and dry_run_models:
            stage.update(
                {
                    "status": "planned",
                    "benchmark_count": 0,
                    "not_executed_reason": "dry-run model stage",
                }
            )
            continue

        plan = _read_json(
            model_root / "plan.json", root, f"model {stage_id} plan", errors
        )
        if plan is None:
            stage.update(
                {
                    "status": "attempted_no_benchmark",
                    "benchmark_count": 0,
                    "not_executed_reason": "model failed before writing an execution plan",
                }
            )
            if model_verdict != "passed":
                warnings.append(
                    f"model stage {stage_id!r} failed before a benchmark plan was available"
                )
            continue

        before = len(executed_benchmarks)
        _collect_model_benchmarks(
            root=root,
            model_root=model_root,
            stage=stage,
            model_summary=model_summary,
            plan=plan,
            executed=executed_benchmarks,
            unexecuted=unexecuted_benchmarks,
            quality_scores=quality_scores,
            errors=errors,
            warnings=warnings,
        )
        benchmark_count = len(executed_benchmarks) - before
        stage["benchmark_count"] = benchmark_count
        if benchmark_count:
            stage["status"] = "executed"
        else:
            stage["status"] = "attempted_no_benchmark"
            stage["not_executed_reason"] = (
                "model stage produced no benchmark result artifacts"
            )
            if model_verdict == "passed":
                errors.append(f"passed model stage {stage_id!r} executed no benchmarks")

        _collect_performance_metrics(
            root=root,
            model_root=model_root,
            stage=stage,
            model_summary=model_summary,
            plan=plan,
            executed=executed_benchmarks,
            output=performance_metrics,
            errors=errors,
            warnings=warnings,
        )

    for stage in selected_stages:
        if stage["stage_id"] in seen_model_stages:
            continue
        stage.update(
            {
                "status": "unexecuted",
                "verdict": "not_run",
                "benchmark_count": 0,
            }
        )
        if preflight_only:
            reason = "pipeline was invoked with --preflight-only"
        elif pipeline_verdict != "passed":
            reason = "pipeline stopped before this selected stage executed"
        else:
            reason = "selected stage has no execution record"
            errors.append(
                f"passed pipeline did not execute selected stage {stage['stage_id']!r}"
            )
        stage["not_executed_reason"] = reason

    # A dry-run still creates one planned model record per selected stage.  If
    # it does not, the missing record is a report integrity failure.
    if (
        dry_run_models
        and not preflight_only
        and pipeline_verdict in {"passed", "planned"}
        and len(seen_model_stages) != len(selected_stages)
    ):
        errors.append("dry-run model selection is missing planned stage records")

    unexecuted_stages = [
        dict(stage) for stage in selected_stages if stage.get("status") != "executed"
    ]
    counts = {
        "discovered_stage_count": len(discovered_raw),
        "selected_stage_count": len(selected_stages),
        "skipped_stage_count": len(skipped_stages),
        "attempted_stage_count": len(seen_model_stages),
        "executed_stage_count": sum(
            stage.get("status") == "executed" for stage in selected_stages
        ),
        "unexecuted_stage_count": len(unexecuted_stages),
        "benchmark_count": len(executed_benchmarks),
        "unexecuted_benchmark_count": len(unexecuted_benchmarks),
        "quality_score_count": len(quality_scores),
        "performance_metric_count": len(performance_metrics),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "examples_execution_summary",
        "run_id": pipeline_summary.get("run_id"),
        "pipeline_verdict": pipeline_verdict,
        "status": "passed" if not errors else "failed",
        "valid": not errors,
        "counts": counts,
        "selected_stages": selected_stages,
        "skipped_stages": skipped_stages,
        "unexecuted_stages": unexecuted_stages,
        "executed_benchmarks": executed_benchmarks,
        "unexecuted_benchmarks": unexecuted_benchmarks,
        "quality_scores": quality_scores,
        "performance_metrics": performance_metrics,
        "errors": errors,
        "warnings": warnings,
    }


def persist_examples_report(
    run_root: str | Path, report: dict[str, Any]
) -> dict[str, Any]:
    """Atomically publish JSON and Markdown views of an examples report."""

    root = Path(run_root).resolve()
    output = dict(report)
    output["artifacts"] = {
        "json": str(root / REPORT_JSON),
        "markdown": str(root / REPORT_MARKDOWN),
    }
    _atomic_json(root / REPORT_JSON, output)
    _atomic_text(root / REPORT_MARKDOWN, render_examples_markdown(output))
    return output


def failed_examples_report(
    pipeline_summary: Mapping[str, Any], error: BaseException | str
) -> dict[str, Any]:
    """Return a serializable fail-closed report after an unexpected renderer error."""

    message = str(error)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "examples_execution_summary",
        "run_id": pipeline_summary.get("run_id"),
        "pipeline_verdict": pipeline_summary.get("verdict", "failed"),
        "status": "failed",
        "valid": False,
        "counts": {
            "discovered_stage_count": 0,
            "selected_stage_count": 0,
            "skipped_stage_count": 0,
            "attempted_stage_count": 0,
            "executed_stage_count": 0,
            "unexecuted_stage_count": 0,
            "benchmark_count": 0,
            "unexecuted_benchmark_count": 0,
            "quality_score_count": 0,
            "performance_metric_count": 0,
        },
        "selected_stages": [],
        "skipped_stages": [],
        "unexecuted_stages": [],
        "executed_benchmarks": [],
        "unexecuted_benchmarks": [],
        "quality_scores": [],
        "performance_metrics": [],
        "errors": [f"examples report generation failed: {message}"],
        "warnings": [],
    }


def render_examples_markdown(
    report: Mapping[str, Any], *, heading_level: int = 1
) -> str:
    """Render the complete report without hiding empty/failed categories."""

    heading = "#" * max(1, heading_level)
    subheading = "#" * max(2, heading_level + 1)
    counts = report.get("counts", {})
    lines = [
        f"{heading} Examples execution summary",
        "",
        f"- Report status: **{report.get('status', 'failed')}**",
        f"- Pipeline verdict: **{report.get('pipeline_verdict', 'failed')}**",
        f"- Selected / executed / skipped / not executed: "
        f"`{counts.get('selected_stage_count', 0)}` / "
        f"`{counts.get('executed_stage_count', 0)}` / "
        f"`{counts.get('skipped_stage_count', 0)}` / "
        f"`{counts.get('unexecuted_stage_count', 0)}`",
        f"- Actual benchmarks: `{counts.get('benchmark_count', 0)}`",
        f"- Quality scores: `{counts.get('quality_score_count', 0)}`",
        f"- Performance metrics: `{counts.get('performance_metric_count', 0)}`",
        "",
        f"{subheading} Selected stages",
        "",
        "| Selection | Attempt | Model | Suite | Status | Verdict | Benchmarks |",
        "|---:|---:|---|---|---|---|---:|",
    ]
    for stage in report.get("selected_stages", []):
        lines.append(
            "| {selection} | {attempt} | {model} | {suite} | {status} | "
            "{verdict} | {benchmarks} |".format(
                selection=stage.get("selection_order", ""),
                attempt=stage.get("attempt_order") or "-",
                model=_markdown(stage.get("name")),
                suite=_markdown(stage.get("suite")),
                status=_markdown(stage.get("status")),
                verdict=_markdown(stage.get("verdict")),
                benchmarks=stage.get("benchmark_count", 0),
            )
        )
    if not report.get("selected_stages"):
        lines.append("| - | - | - | - | none | - | 0 |")

    lines.extend(
        [
            "",
            f"{subheading} Actual benchmark execution",
            "",
            "| Order | Model | Suite | Run instance | Dataset | Verdict | Duration (ms) |",
            "|---:|---|---|---|---|---|---:|",
        ]
    )
    for item in report.get("executed_benchmarks", []):
        lines.append(
            f"| {item.get('execution_order')} | {_markdown(item.get('model'))} | "
            f"{_markdown(item.get('suite'))} | "
            f"{_markdown(item.get('run_instance_id'))} | "
            f"{_markdown(item.get('dataset') or '-')} | "
            f"{_markdown(item.get('verdict'))} | "
            f"{_number(item.get('duration_ms'))} |"
        )
    if not report.get("executed_benchmarks"):
        lines.append("| - | - | - | none | - | - | - |")

    lines.extend(
        [
            "",
            f"{subheading} Skipped stages",
            "",
            "| Order | Model | Suite | Source | Reason |",
            "|---:|---|---|---|---|",
        ]
    )
    for item in report.get("skipped_stages", []):
        lines.append(
            f"| {item.get('discovery_order')} | {_markdown(item.get('name'))} | "
            f"{_markdown(item.get('suite'))} | {_markdown(item.get('skip_source'))} | "
            f"{_markdown(item.get('reason'))} |"
        )
    if not report.get("skipped_stages"):
        lines.append("| - | - | - | - | none |")

    lines.extend(
        [
            "",
            f"{subheading} Selected but not executed",
            "",
            "| Selection | Model | Suite | Status | Reason |",
            "|---:|---|---|---|---|",
        ]
    )
    for item in report.get("unexecuted_stages", []):
        lines.append(
            f"| {item.get('selection_order')} | {_markdown(item.get('name'))} | "
            f"{_markdown(item.get('suite'))} | {_markdown(item.get('status'))} | "
            f"{_markdown(item.get('not_executed_reason'))} |"
        )
    if not report.get("unexecuted_stages"):
        lines.append("| - | - | - | none | - |")

    lines.extend(
        [
            "",
            f"{subheading} Quality scores",
            "",
            "| Benchmark | Model | Suite | Run | Source | Metric | Score | Threshold | Passed |",
            "|---:|---|---|---|---|---|---:|---|---|",
        ]
    )
    for item in report.get("quality_scores", []):
        lines.append(
            f"| {item.get('benchmark_order')} | {_markdown(item.get('model'))} | "
            f"{_markdown(item.get('suite'))} | {_markdown(item.get('run_id'))} | "
            f"{_markdown(item.get('source'))} | {_markdown(item.get('metric'))} | "
            f"{_number(item.get('score'))} | "
            f"{_markdown(item.get('threshold') if item.get('threshold') is not None else '-')} | "
            f"{_markdown(item.get('passed'))} |"
        )
    if not report.get("quality_scores"):
        lines.append("| - | - | - | - | - | none | - | - | - |")

    lines.extend(
        [
            "",
            f"{subheading} Performance metrics",
            "",
            "| Benchmarks | Model | Suite | Run | Metric | Statistics | Regressed | Comparison |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for item in report.get("performance_metrics", []):
        lines.append(
            f"| {_markdown(','.join(str(v) for v in item.get('benchmark_orders', [])))} | "
            f"{_markdown(item.get('model'))} | {_markdown(item.get('suite'))} | "
            f"{_markdown(item.get('run_id'))} | {_markdown(item.get('metric'))} | "
            f"{_markdown(_compact_json(item.get('statistics')))} | "
            f"{_markdown(item.get('regressed'))} | "
            f"{_markdown(item.get('comparison_status'))} "
            f"{_markdown(item.get('comparison_error') or '')} |"
        )
    if not report.get("performance_metrics"):
        lines.append("| - | - | - | - | none | - | - | - |")

    if report.get("errors"):
        lines.extend(["", f"{subheading} Report errors", ""])
        lines.extend(f"- {_markdown(error)}" for error in report["errors"])
    if report.get("warnings"):
        lines.extend(["", f"{subheading} Report warnings", ""])
        lines.extend(f"- {_markdown(warning)}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def render_examples_terminal(report: Mapping[str, Any]) -> str:
    """Render a line-oriented terminal hand-off with every requested list."""

    counts = report.get("counts", {})
    lines = [
        "[pipeline][examples][summary] "
        f"status={report.get('status', 'failed')} "
        f"pipeline_verdict={report.get('pipeline_verdict', 'failed')} "
        f"selected={counts.get('selected_stage_count', 0)} "
        f"executed={counts.get('executed_stage_count', 0)} "
        f"benchmarks={counts.get('benchmark_count', 0)} "
        f"skipped={counts.get('skipped_stage_count', 0)} "
        f"not_executed={counts.get('unexecuted_stage_count', 0)} "
        f"quality_scores={counts.get('quality_score_count', 0)} "
        f"performance_metrics={counts.get('performance_metric_count', 0)}"
    ]
    for item in report.get("executed_benchmarks", []):
        lines.append(
            f"[pipeline][examples][benchmark][{item.get('execution_order')}] "
            f"model={_terminal(item.get('model'))} suite={_terminal(item.get('suite'))} "
            f"run={_terminal(item.get('run_instance_id'))} "
            f"verdict={_terminal(item.get('verdict'))}"
        )
    for item in report.get("skipped_stages", []):
        lines.append(
            "[pipeline][examples][skipped] "
            f"model={_terminal(item.get('name'))} suite={_terminal(item.get('suite'))} "
            f"source={_terminal(item.get('skip_source'))} "
            f"reason={_terminal(item.get('reason'))}"
        )
    for item in report.get("unexecuted_stages", []):
        lines.append(
            "[pipeline][examples][not-executed] "
            f"model={_terminal(item.get('name'))} suite={_terminal(item.get('suite'))} "
            f"reason={_terminal(item.get('not_executed_reason'))}"
        )
    for item in report.get("quality_scores", []):
        lines.append(
            "[pipeline][examples][quality] "
            f"benchmark={item.get('benchmark_order')} "
            f"model={_terminal(item.get('model'))} suite={_terminal(item.get('suite'))} "
            f"run={_terminal(item.get('run_id'))} metric={_terminal(item.get('metric'))} "
            f"score={_terminal(item.get('score'))} passed={_terminal(item.get('passed'))}"
        )
    for item in report.get("performance_metrics", []):
        lines.append(
            "[pipeline][examples][performance] "
            f"benchmarks={_terminal(item.get('benchmark_orders'))} "
            f"model={_terminal(item.get('model'))} suite={_terminal(item.get('suite'))} "
            f"run={_terminal(item.get('run_id'))} metric={_terminal(item.get('metric'))} "
            f"statistics={_terminal(item.get('statistics'))} "
            f"comparison_status={_terminal(item.get('comparison_status'))} "
            f"comparison_error={_terminal(item.get('comparison_error'))}"
        )
    for error in report.get("errors", []):
        lines.append(f"[pipeline][examples][report-error] {_terminal(error)}")
    artifacts = report.get("artifacts", {})
    if artifacts:
        lines.append(
            "[pipeline][examples][artifacts] "
            f"json={_terminal(artifacts.get('json'))} "
            f"markdown={_terminal(artifacts.get('markdown'))}"
        )
    return "\n".join(lines)


def _collect_model_benchmarks(
    *,
    root: Path,
    model_root: Path,
    stage: dict[str, Any],
    model_summary: Mapping[str, Any],
    plan: Mapping[str, Any],
    executed: list[dict[str, Any]],
    unexecuted: list[dict[str, Any]],
    quality_scores: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
) -> None:
    stage_id = stage["stage_id"]
    selected_suite = str(stage.get("suite") or "")
    plan_suites = _record_list(
        plan.get("suites"), f"model {stage_id} plan suites", errors
    )
    plan_suites = [
        item for item in plan_suites if str(item.get("id") or "") == selected_suite
    ]
    summary_suites = _record_list(
        model_summary.get("suites"), f"model {stage_id} summary suites", errors
    )
    summary_suites = [
        item
        for item in summary_suites
        if str(item.get("suite_id") or "") == selected_suite
    ]
    plan_by_suite = {str(item.get("id")): item for item in plan_suites}
    summary_suite_ids: list[str] = []

    for suite_summary in summary_suites:
        suite_id = str(suite_summary.get("suite_id") or "")
        summary_suite_ids.append(suite_id)
        suite_plan = plan_by_suite.get(suite_id)
        if suite_plan is None:
            errors.append(
                f"model stage {stage_id!r} summarized unknown suite {suite_id!r}"
            )
            continue
        plan_runs = _record_list(
            suite_plan.get("runs"),
            f"model {stage_id} suite {suite_id} plan runs",
            errors,
        )
        plan_by_instance = {str(item.get("instance_id")): item for item in plan_runs}
        summary_runs = _record_list(
            suite_summary.get("runs"),
            f"model {stage_id} suite {suite_id} summary runs",
            errors,
        )
        seen_instances: set[str] = set()
        for run_summary in summary_runs:
            instance_id = str(run_summary.get("run_instance_id") or "")
            if not instance_id:
                errors.append(
                    f"model stage {stage_id!r} suite {suite_id!r} has a run "
                    "without run_instance_id"
                )
                continue
            if instance_id in seen_instances:
                errors.append(f"duplicate benchmark result: {stage_id}/{instance_id}")
                continue
            seen_instances.add(instance_id)
            run_plan = plan_by_instance.get(instance_id)
            if run_plan is None:
                errors.append(
                    f"benchmark result {stage_id}/{instance_id} is absent from plan.json"
                )
                continue
            benchmark_order = len(executed) + 1
            case_root = _case_root(model_root, model_summary, suite_id, run_plan)
            case = _read_json(
                case_root / "case.json",
                root,
                f"benchmark {stage_id}/{instance_id} case",
                errors,
            )
            run_verdict = str(run_summary.get("verdict") or "failed")
            if case is None:
                if run_verdict in {"passed", "flaky"}:
                    errors.append(
                        f"passing benchmark {stage_id}/{instance_id} has no case artifact"
                    )
                else:
                    warnings.append(
                        f"failed benchmark {stage_id}/{instance_id} has no case artifact"
                    )
            elif (
                case.get("run_instance_id") != instance_id
                or case.get("verdict") != run_verdict
            ):
                errors.append(
                    f"benchmark {stage_id}/{instance_id} summary differs from case.json"
                )
            benchmark = {
                "execution_order": benchmark_order,
                "stage_id": stage_id,
                "stage_attempt_order": stage.get("attempt_order"),
                "model": model_summary.get("model", stage.get("name")),
                "variant": model_summary.get("variant", stage.get("variant")),
                "level": model_summary.get("level", stage.get("level")),
                "suite": suite_id,
                "run_id": run_plan.get("run_id", run_summary.get("run_id")),
                "run_instance_id": instance_id,
                "iteration": run_plan.get("iteration", run_summary.get("iteration")),
                "dataset": run_plan.get("dataset", run_summary.get("dataset")),
                "case_type": run_plan.get("case_type"),
                "synthetic": bool(run_plan.get("synthetic", False)),
                "verdict": run_verdict,
                "duration_ms": _sanitize_numbers(
                    run_summary.get("duration_ms", 0.0),
                    f"benchmark {stage_id}/{instance_id} duration_ms",
                    errors,
                ),
                "artifact": _relative(root, case_root / "case.json"),
            }
            executed.append(benchmark)
            _collect_quality_scores(
                root=root,
                case_root=case_root,
                stage=stage,
                benchmark=benchmark,
                run_plan=run_plan,
                output=quality_scores,
                errors=errors,
                warnings=warnings,
            )

        for run_plan in plan_runs:
            instance_id = str(run_plan.get("instance_id") or "")
            if instance_id in seen_instances:
                continue
            item = {
                "stage_id": stage_id,
                "model": model_summary.get("model", stage.get("name")),
                "suite": suite_id,
                "run_id": run_plan.get("run_id"),
                "run_instance_id": instance_id,
                "iteration": run_plan.get("iteration"),
                "reason": "suite stopped before this planned benchmark produced a result",
            }
            unexecuted.append(item)
            if model_summary.get("verdict") == "passed":
                errors.append(
                    f"passed model stage {stage_id!r} is missing benchmark {instance_id!r}"
                )

    missing_suites = [
        suite_id for suite_id in plan_by_suite if suite_id not in summary_suite_ids
    ]
    for suite_id in missing_suites:
        suite_plan = plan_by_suite[suite_id]
        for run_plan in _record_list(
            suite_plan.get("runs"),
            f"model {stage_id} suite {suite_id} plan runs",
            errors,
        ):
            unexecuted.append(
                {
                    "stage_id": stage_id,
                    "model": model_summary.get("model", stage.get("name")),
                    "suite": suite_id,
                    "run_id": run_plan.get("run_id"),
                    "run_instance_id": run_plan.get("instance_id"),
                    "iteration": run_plan.get("iteration"),
                    "reason": "suite did not produce a summary",
                }
            )
        if model_summary.get("verdict") == "passed":
            errors.append(
                f"passed model stage {stage_id!r} is missing suite summary {suite_id!r}"
            )


def _collect_quality_scores(
    *,
    root: Path,
    case_root: Path,
    stage: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    run_plan: Mapping[str, Any],
    output: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
) -> None:
    assertions = run_plan.get("assertions")
    assertions = assertions if isinstance(assertions, Mapping) else {}
    sources = (
        ("quality", "quality", "metrics", bool(assertions.get("quality"))),
        ("evaluator", "evaluations", "evaluations", bool(assertions.get("evaluators"))),
    )
    passing = benchmark.get("verdict") in {"passed", "flaky"}
    for source_name, filename, collection_key, expected in sources:
        paths = find_case_artifacts(case_root, f"metrics/{filename}.json")
        if expected and not paths:
            if source_name == "evaluator":
                deferred_paths = find_case_artifacts(
                    case_root, "metrics/deferred-evaluations.json"
                )
                if deferred_paths:
                    for deferred_path in deferred_paths:
                        deferred = _read_json(
                            deferred_path,
                            root,
                            f"benchmark {benchmark['run_instance_id']} deferred judges",
                            errors,
                        )
                        if deferred is None or deferred.get("status") != "pending":
                            errors.append(
                                "deferred evaluator artifact must have status=pending: "
                                f"{deferred_path}"
                            )
                    if isinstance(benchmark, dict):
                        benchmark["judge_status"] = "pending"
                        benchmark["deferred_judge_artifacts"] = [
                            _relative(root, path) for path in deferred_paths
                        ]
                    continue
            message = (
                f"benchmark {stage['stage_id']}/{benchmark['run_instance_id']} "
                f"declares {source_name} scores but produced no {filename}.json"
            )
            (errors if passing else warnings).append(message)
            continue
        for path in paths:
            payload = _read_json(
                path,
                root,
                f"benchmark {benchmark['run_instance_id']} {source_name}",
                errors,
            )
            if payload is None:
                continue
            values = payload.get(collection_key)
            if not isinstance(values, list):
                errors.append(f"quality artifact {path} has no {collection_key} list")
                continue
            for value in values:
                if not isinstance(value, Mapping):
                    errors.append(
                        f"quality artifact {path} contains a non-object result"
                    )
                    continue
                metric = (
                    value.get("name") if source_name == "quality" else value.get("id")
                )
                if not isinstance(metric, str) or not metric:
                    errors.append(f"quality artifact {path} contains an unnamed result")
                    metric = "unknown"
                score = value.get("score")
                score = _sanitize_numbers(
                    score,
                    f"quality result {metric} score",
                    errors,
                )
                passed = value.get("passed") is True
                if passed and not _finite_number(score):
                    errors.append(
                        f"passing quality result in {path} has no finite numeric score"
                    )
                output.append(
                    {
                        "benchmark_order": benchmark["execution_order"],
                        "stage_id": stage["stage_id"],
                        "model": benchmark.get("model"),
                        "suite": benchmark.get("suite"),
                        "run_id": benchmark.get("run_id"),
                        "run_instance_id": benchmark.get("run_instance_id"),
                        "source": source_name,
                        "metric": metric,
                        "kind": value.get("kind"),
                        "score": score,
                        "threshold": _sanitize_numbers(
                            value.get("threshold"),
                            f"quality result {metric} threshold",
                            errors,
                        ),
                        "blocking": value.get("blocking"),
                        "passed": value.get("passed"),
                        "error": value.get("error"),
                        "artifact": _relative(root, path),
                    }
                )


def _collect_performance_metrics(
    *,
    root: Path,
    model_root: Path,
    stage: Mapping[str, Any],
    model_summary: Mapping[str, Any],
    plan: Mapping[str, Any],
    executed: list[dict[str, Any]],
    output: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
) -> None:
    selected_suite = str(stage.get("suite") or "")
    plan_suites = {
        str(item.get("id")): item
        for item in _record_list(
            plan.get("suites"), f"model {stage['stage_id']} plan suites", errors
        )
        if str(item.get("id") or "") == selected_suite
    }
    for suite_summary in _record_list(
        model_summary.get("suites"),
        f"model {stage['stage_id']} summary suites",
        errors,
    ):
        suite_id = str(suite_summary.get("suite_id") or "")
        if suite_id != selected_suite:
            continue
        suite_plan = plan_suites.get(suite_id, {})
        performance_run_ids: list[str] = []
        for run in _record_list(
            suite_plan.get("runs"),
            f"model {stage['stage_id']} suite {suite_id} plan runs",
            errors,
        ):
            if run.get("performance") is not None:
                run_id = str(run.get("run_id") or "")
                if run_id and run_id not in performance_run_ids:
                    performance_run_ids.append(run_id)
        mixed = suite_summary.get("mixed_batch_performance")
        if not performance_run_ids and not isinstance(mixed, Mapping):
            continue

        regression = suite_summary.get("performance_regression")
        results: list[Mapping[str, Any]] = []
        if isinstance(regression, Mapping) and regression.get("scope") == "suite":
            results = [
                item for item in regression.get("runs", []) if isinstance(item, Mapping)
            ]
        elif isinstance(regression, Mapping):
            results = [regression]
        by_run = {str(item.get("run_id") or ""): item for item in results}
        measurements = [(run_id, by_run.get(run_id), False)
                        for run_id in performance_run_ids]
        if isinstance(mixed, Mapping):
            if mixed.get("aggregate"):
                measurements.append(("mixed_batch", mixed, True))
            else:
                warnings.append(
                    f"mixed performance benchmark {stage['stage_id']}/{suite_id} "
                    "has no aggregate artifact reference")
        for run_id, result, mixed_scope in measurements:
            if result is None:
                message = (
                    f"performance benchmark {stage['stage_id']}/{suite_id}/{run_id} "
                    "has no regression/aggregate artifact reference"
                )
                if model_summary.get("verdict") == "passed":
                    errors.append(message)
                else:
                    warnings.append(message)
                continue
            if result.get("comparison_failed") and model_summary.get("verdict") == "passed":
                errors.append(
                    f"passed model {stage['stage_id']} has a failed performance "
                    f"comparison for {suite_id}/{run_id}")
            aggregate_value = result.get("aggregate")
            aggregate_path = _owned_relative_path(
                model_root,
                aggregate_value,
                root,
                f"performance aggregate {stage['stage_id']}/{suite_id}/{run_id}",
                errors,
            )
            if aggregate_path is None:
                continue
            aggregate = _read_json(
                aggregate_path,
                root,
                f"performance aggregate {stage['stage_id']}/{suite_id}/{run_id}",
                errors,
            )
            if aggregate is None:
                continue
            metrics = aggregate.get("metrics")
            if not isinstance(metrics, Mapping) or not metrics:
                errors.append(f"performance aggregate {aggregate_path} has no metrics")
                continue
            members = None
            if mixed_scope:
                raw_members = aggregate.get("run_instances")
                if not isinstance(raw_members, list) or not raw_members or any(
                    not isinstance(item, Mapping)
                    or not isinstance(item.get("suite_id"), str)
                    or not isinstance(item.get("run_instance_id"), str)
                    for item in raw_members
                ):
                    message = f"mixed performance aggregate {aggregate_path} has no exact run membership"
                    (errors if model_summary.get("verdict") == "passed" else warnings).append(message)
                    continue
                members = {(item["suite_id"], item["run_instance_id"]) for item in raw_members}
            benchmark_orders = [
                item["execution_order"]
                for item in executed
                if item.get("stage_id") == stage["stage_id"]
                and ((item.get("suite"), item.get("run_instance_id")) in members
                     if members is not None else
                     item.get("suite") == suite_id and item.get("run_id") == run_id)
            ]
            if not benchmark_orders and model_summary.get("verdict") == "passed":
                errors.append(
                    f"performance aggregate {aggregate_path} has no executed benchmark"
                )
            for name, statistics in metrics.items():
                statistics = _sanitize_numbers(
                    statistics,
                    f"performance metric {name!r} in {aggregate_path}",
                    errors,
                )
                if not _metric_has_finite_number(statistics):
                    errors.append(
                        f"performance metric {name!r} in {aggregate_path} has no finite value"
                    )
                output.append(
                    {
                        "benchmark_orders": benchmark_orders,
                        "stage_id": stage["stage_id"],
                        "model": model_summary.get("model", stage.get("name")),
                        "suite": suite_id,
                        "run_id": run_id,
                        "metric": str(name),
                        "statistics": statistics,
                        "scope": "mixed_batch" if mixed_scope else "run",
                        "comparison_status": result.get("status", "compared"),
                        "comparison_error": result.get("error"),
                        "regressed": bool(result.get("regressed", False)),
                        "blocking_regressed": bool(
                            result.get(
                                "blocking_regressed", result.get("regressed", False)
                            )
                        ),
                        "baseline_key": result.get("baseline_key"),
                        "artifact": _relative(root, aggregate_path),
                    }
                )


def _case_root(
    model_root: Path,
    model_summary: Mapping[str, Any],
    suite_id: str,
    run_plan: Mapping[str, Any],
) -> Path:
    return (
        model_root
        / "cases"
        / str(model_summary.get("model"))
        / str(model_summary.get("variant"))
        / str(model_summary.get("level"))
        / suite_id
        / str(run_plan.get("run_id"))
        / f"iteration-{int(run_plan.get('iteration', 0)):03d}"
        / "case"
    )


def _stage_record(
    raw: Mapping[str, Any],
    *,
    order: int,
    selected: bool,
    errors: list[str],
) -> dict[str, Any]:
    stage_id = _nonempty_string(raw.get("stage_id"))
    if stage_id is None:
        stage_id = f"missing-stage-{order}"
        errors.append(f"discovery stage {order} is missing stage_id")
    output = {
        key: raw.get(key)
        for key in (
            "stage_id",
            "name",
            "manifest",
            "suite",
            "level",
            "variant",
            "deployment_strategy",
            "trigger",
            "execution_mode",
            "execution_reason",
        )
    }
    output["stage_id"] = stage_id
    output["selection_order" if selected else "discovery_order"] = order
    if selected:
        output.update(
            {
                "attempt_order": None,
                "status": "pending",
                "verdict": "not_run",
                "benchmark_count": 0,
            }
        )
    return output


def _load_invocation(
    root: Path, errors: list[str], *, required: bool
) -> Mapping[str, Any]:
    path = root / "checkpoint.json"
    if not path.is_file():
        if required:
            errors.append("pipeline checkpoint.json is missing")
        return {}
    checkpoint = _read_json(path, root, "pipeline checkpoint", errors)
    if checkpoint is None:
        return {}
    invocation = checkpoint.get("invocation")
    if not isinstance(invocation, Mapping):
        if required:
            errors.append("pipeline checkpoint has no invocation mapping")
        return {}
    return invocation


def _record_list(value: Any, label: str, errors: list[str]) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        errors.append(f"{label} must be a list")
        return []
    output = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            errors.append(f"{label}[{index}] must be an object")
            continue
        output.append(item)
    return output


def _owned_path(root: Path, value: Any, label: str, errors: list[str]) -> Path | None:
    if not isinstance(value, (str, os.PathLike)):
        errors.append(f"{label} is missing or is not a path")
        return None
    path = Path(value)
    path = path if path.is_absolute() else root / path
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        errors.append(f"{label} escapes pipeline artifact root: {path}")
        return None
    if path.is_symlink():
        errors.append(f"{label} must not be a symlink: {path}")
        return None
    return resolved


def _owned_relative_path(
    owner: Path,
    value: Any,
    root: Path,
    label: str,
    errors: list[str],
) -> Path | None:
    if not isinstance(value, str) or not value:
        errors.append(f"{label} has no artifact path")
        return None
    path = Path(value)
    if path.is_absolute():
        errors.append(f"{label} path must be relative to its model artifact root")
        return None
    resolved = (owner / path).resolve()
    try:
        resolved.relative_to(owner.resolve())
        resolved.relative_to(root)
    except ValueError:
        errors.append(f"{label} escapes its run-owned artifact root: {value}")
        return None
    return resolved


def _read_json(
    path: Path, root: Path, label: str, errors: list[str]
) -> dict[str, Any] | None:
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        errors.append(f"{label} escapes pipeline artifact root: {path}")
        return None
    if path.is_symlink():
        errors.append(f"{label} must not be a symlink: {path}")
        return None
    if not path.is_file():
        errors.append(f"{label} is missing: {path}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"{label} is invalid JSON: {error}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label} JSON must be an object: {path}")
        return None
    return value


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path.resolve())


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _metric_has_finite_number(value: Any) -> bool:
    if _finite_number(value):
        return True
    if isinstance(value, Mapping):
        return any(_metric_has_finite_number(item) for item in value.values())
    if isinstance(value, list):
        return any(_metric_has_finite_number(item) for item in value)
    return False


def _sanitize_numbers(value: Any, label: str, errors: list[str]) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return value
        errors.append(f"{label} contains a non-finite number")
        return None
    if isinstance(value, Mapping):
        return {
            key: _sanitize_numbers(item, f"{label}.{key}", errors)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _sanitize_numbers(item, f"{label}[{index}]", errors)
            for index, item in enumerate(value)
        ]
    return value


def _nonempty_string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    _atomic_text(path, encoded)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _markdown(value: Any) -> str:
    return (
        str(value if value is not None else "-").replace("|", "\\|").replace("\n", " ")
    )


def _number(value: Any) -> str:
    if not _finite_number(value):
        return "-"
    return f"{float(value):.6g}"


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _terminal(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
