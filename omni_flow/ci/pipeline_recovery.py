"""Deferred judge report repair, recovery, and post-run consistency/manual-review helpers."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .artifacts import find_case_artifacts
from .comparisons.consistency import evaluate_accuracy_consistency
from .deferred_finalize import (
    finalize_deferred_models,
    refresh_finalized_model_review,
    synchronize_deferred_judge_outcome,
    synchronize_finalized_cases,
)
from .discovery import discovery_report, select_discovered_stages
from .examples_report import (
    build_examples_report,
    failed_examples_report,
    persist_examples_report,
)
from .manual_review import merge_manual_reviews


def load_manifest(path: str | Path):
    from . import pipeline as _pipeline
    return _pipeline.load_manifest(path)


def _atomic_json(path: Path, value: Any) -> None:
    from . import pipeline as _pipeline
    _pipeline._atomic_json(path, value)


def _write_text(path: Path, value: str) -> None:
    from . import pipeline as _pipeline
    _pipeline._write_text(path, value)


def _resolve(root: Path, value: str | Path) -> Path:
    from . import pipeline as _pipeline
    return _pipeline._resolve(root, value)


def _finish(root: Path, summary: dict[str, Any], started: float) -> int:
    from . import pipeline as _pipeline
    return _pipeline._finish(root, summary, started)


def _unique_model_artifacts(summary: dict[str, Any]) -> list[dict[str, Any]]:
    from . import pipeline as _pipeline
    return _pipeline._unique_model_artifacts(summary)


def _has_model_wide_failure(model: dict[str, Any]) -> bool:
    from . import pipeline as _pipeline
    return _pipeline._has_model_wide_failure(model)

def repair_finalized_pipeline_reports(run_root: str | Path) -> int:
    """Rebuild duplicated reports from finalized model artifacts, fail closed."""

    root = Path(run_root).resolve(strict=True)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("command") != "examples":
        raise ValueError("report repair requires an examples pipeline")
    models = summary.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("report repair requires model artifacts")
    stage_verdicts: dict[str, str] = {}
    repaired_by_root: dict[Path, dict[str, Any]] = {}
    for model in models:
        artifact_value = model.get("artifact_root")
        stage = str(model.get("stage") or "")
        if not artifact_value or not stage:
            raise ValueError("pipeline model record has no artifact identity")
        model_root = Path(str(artifact_value)).resolve(strict=True)
        model_root.relative_to(root)
        model_summary = repaired_by_root.get(model_root)
        if model_summary is None:
            model_summary = json.loads(
                (model_root / "summary.json").read_text(encoding="utf-8")
            )
            if model_summary.get("run_id") not in {
                summary.get("run_id"),
                model_root.name,
            }:
                raise ValueError(f"model artifact run identity changed: {stage}")
            if any(
                find_case_artifacts(
                    model_root / "cases", "metrics/deferred-evaluations.json"
                )
            ):
                synchronize_finalized_cases(model_root, model_summary)
            model_summary = refresh_finalized_model_review(model_root, model_summary)
            repaired_by_root[model_root] = model_summary
        model["summary"] = model_summary
        stage_verdicts[stage] = _model_stage_verdict(model)

    summary["stages"] = [
        {
            **stage,
            "verdict": stage_verdicts.get(str(stage.get("name")), stage.get("verdict")),
        }
        for stage in summary.get("stages", [])
        if stage.get("name")
        not in {"judge-finalize", "manual-review", "examples-summary"}
    ]
    failed = any(value == "failed" for value in stage_verdicts.values()) or any(
        stage.get("verdict") == "failed" for stage in summary["stages"]
    )
    planned = any(value == "planned" for value in stage_verdicts.values())
    summary["verdict"] = "failed" if failed else "planned" if planned else "passed"
    summary["failure"] = (
        (summary.get("failure") or "one or more pipeline stages failed") if failed else None
    )
    if isinstance(summary.get("judge_finalize"), dict):
        synchronize_deferred_judge_outcome(summary)
    summary.pop("manual_review", None)
    summary.pop("examples_report", None)
    duration_ms = float(summary.get("duration_ms") or 0.0)
    return _finish(root, summary, time.time() - duration_ms / 1000.0)


def recover_deferred_pipeline_reports(
    run_root: str | Path, *, judge_tags: list[str]
) -> int:
    """Recover a damaged pipeline wrapper from immutable candidate artifacts."""

    root = Path(run_root).resolve(strict=True)
    checkpoint = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    summary_path = root / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        # A candidate deployment can finish and write its immutable model
        # summary before the pipeline-level aggregation runs.  If aggregation
        # itself crashes (for example, a long-lived process still has an older
        # manifest schema loaded), retain the expensive candidate instead of
        # forcing every benchmark to run again.  Rebuild only the wrapper from
        # authenticated checkpoint paths and the recorded discovery selection;
        # finalize_deferred_models still validates every judge result below.
        discovery = json.loads((root / "discovery.json").read_text(encoding="utf-8"))
        invocation = checkpoint.get("invocation", {})
        recovered_selected, recovered_skipped, recovered_mode = select_discovered_stages(
            discovery.get("discovered", []),
            model_names=invocation.get("models", []),
            suite_ids=invocation.get("suites", []),
            skip_model_names=invocation.get("skip_models", []),
            skip_suite_ids=invocation.get("skip_suites", []),
            tier=invocation.get("tier"),
            deployment_strategies=invocation.get("deployment_strategies", []),
            workload_profile=invocation.get("workload_profile", "release"),
            run_by_default=True,
            static_only=bool(invocation.get("static_only")),
        )
        recorded_ids = {
            str(item.get("stage_id"))
            for item in discovery.get("selected", [])
            if item.get("stage_id")
        }
        recovered_ids = {str(item.get("stage_id")) for item in recovered_selected}
        if recovered_ids != recorded_ids:
            raise ValueError(
                "deferred recovery selection differs from recorded discovery: "
                f"recorded={sorted(recorded_ids)}, recovered={sorted(recovered_ids)}"
            )
        discovery["selection_mode"] = recovered_mode
        discovery["selected"] = discovery_report(recovered_selected)
        discovery["skipped"] = recovered_skipped
        selected = {
            str(item.get("stage_id")): item
            for item in discovery.get("selected", [])
            if item.get("stage_id")
        }
        models: list[dict[str, Any]] = []
        stages: list[dict[str, Any]] = [
            {"name": "discovery", "verdict": "passed"},
            {"name": "coverage", "verdict": "passed"},
            {"name": "preflight", "verdict": "passed"},
        ]
        loaded_summaries: dict[Path, dict[str, Any]] = {}
        for stage_id, stage_state in sorted(checkpoint.get("stages", {}).items()):
            summary_file = Path(str(stage_state.get("summary") or "")).resolve(
                strict=True
            )
            summary_file.relative_to(root)
            model_root = summary_file.parent
            model_summary = loaded_summaries.get(summary_file)
            if model_summary is None:
                model_summary = json.loads(summary_file.read_text(encoding="utf-8"))
                loaded_summaries[summary_file] = model_summary
            discovered = selected.get(stage_id)
            if discovered is None:
                raise ValueError(
                    f"deferred recovery checkpoint stage is not selected: {stage_id}"
                )
            deployment_group = str(stage_state.get("deployment_group") or "")
            models.append(
                {
                    "artifact_root": str(model_root),
                    "deployment_group": deployment_group,
                    "manifest": discovered.get("manifest"),
                    "name": discovered.get("name"),
                    "stage": stage_id,
                    "suite": discovered.get("suite"),
                    "summary": model_summary,
                }
            )
            stages.append(
                {
                    "deployment_group": deployment_group,
                    "name": stage_id,
                    "verdict": str(stage_state.get("verdict") or "failed"),
                }
            )
        if not models:
            raise ValueError("deferred recovery checkpoint has no completed model stage")
        first_model = models[0]["summary"]
        summary = {
            "schema_version": "1.0",
            "run_id": root.name,
            "config": "omni_flow/ci/pipeline.yaml",
            "fingerprint": checkpoint.get("fingerprint"),
            "command": "examples",
            "continue_on_failure": bool(invocation.get("continue_on_failure")),
            "continue_after_group_failure": bool(
                invocation.get("continue_after_group_failure")
            ),
            "workload_profile": invocation.get("workload_profile", "release"),
            "defer_judges": True,
            "verdict": "planned",
            "stages": stages,
            "models": models,
            "discovery": discovery,
        }
        coverage_path = root / "coverage.json"
        if coverage_path.is_file():
            summary["coverage"] = json.loads(coverage_path.read_text(encoding="utf-8"))
    if summary.get("fingerprint") != checkpoint.get("fingerprint"):
        raise ValueError("pipeline/checkpoint fingerprint identity changed")
    if summary.get("command") != "examples" or summary.get("defer_judges") is not True:
        raise ValueError("deferred recovery requires an examples candidate pipeline")
    models = summary.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("deferred recovery requires model artifacts")
    pending = 0
    failed = False
    loaded_by_root: dict[Path, dict[str, Any]] = {}
    for model in models:
        artifact_value = model.get("artifact_root")
        if not artifact_value:
            raise ValueError("pipeline model record has no artifact root")
        model_root = Path(str(artifact_value)).resolve(strict=True)
        model_root.relative_to(root)
        model_summary = loaded_by_root.get(model_root)
        first_observation = model_summary is None
        if model_summary is None:
            artifact_summary_path = model_root / "summary.json"
            if artifact_summary_path.is_file():
                model_summary = json.loads(
                    artifact_summary_path.read_text(encoding="utf-8")
                )
            else:
                # SIGINT/SIGTERM can stop a deployment after its immutable
                # artifact root is allocated but before the model wrapper has
                # written summary.json.  Recovery may retain that known-red
                # stage, but it must never invent a successful or judgeable
                # result for the missing artifact.
                embedded = model.get("summary")
                if (
                    not isinstance(embedded, dict)
                    or embedded.get("verdict") != "failed"
                    or any(
                        find_case_artifacts(
                            model_root / "cases", "metrics/deferred-evaluations.json"
                        )
                    )
                ):
                    raise ValueError(
                        f"deferred recovery model summary is missing: {model_root}"
                    )
                model_summary = dict(embedded)
            loaded_by_root[model_root] = model_summary
        judge_pending = model_summary.get("judge_phase", {}).get("pending") is True
        pending += int(judge_pending and first_observation)
        failed = failed or model_summary.get("verdict") == "failed"
        model["summary"] = model_summary
    if not pending:
        # Recovery may be retried after model-level finalization succeeded but
        # the pipeline wrapper/report write failed.  In that case the
        # authenticated model summaries are authoritative and judges must not
        # be run or attached a second time.
        if not all(
            isinstance(model.get("summary"), dict)
            and model["summary"].get("judge_phase", {}).get("pending") is False
            and (
                model["summary"].get("judge_phase", {}).get("mode")
                == "deferred_finalize"
                or not any(
                    find_case_artifacts(
                        Path(str(model.get("artifact_root"))) / "cases",
                        "metrics/deferred-evaluations.json",
                    )
                )
            )
            for model in models
        ):
            raise ValueError("deferred recovery found no pending model artifact")
        verdict_by_stage = {
            str(model.get("stage")): _model_stage_verdict(model) for model in models
        }
        for stage in summary.get("stages", []):
            stage_name = str(stage.get("name") or "")
            if stage_name in verdict_by_stage:
                stage["verdict"] = verdict_by_stage[stage_name]
        summary["stages"] = [
            stage
            for stage in summary.get("stages", [])
            if stage.get("name")
            not in {"judge-finalize", "manual-review", "examples-summary"}
        ]
        failed = any(value == "failed" for value in verdict_by_stage.values()) or any(
            stage.get("verdict") == "failed" for stage in summary["stages"]
        )
        summary["verdict"] = "failed" if failed else "passed"
        summary["failure"] = (
            (summary.get("failure") or "one or more pipeline stages failed") if failed else None
        )
        synchronize_deferred_judge_outcome(summary)
        summary.pop("manual_review", None)
        summary.pop("examples_report", None)
        from . import pipeline as _pipeline
        _pipeline._ensure_pipeline_manual_review(root, summary)
        _pipeline._ensure_examples_report(root, summary)
        duration_ms = float(summary.get("duration_ms") or 0.0)
        return _finish(root, summary, time.time() - duration_ms / 1000.0)
    # A sibling stage can fail before another stage's retained media is judged.
    # Keep that real failure red while allowing the pending stage to close.
    summary["verdict"] = "failed" if failed else "planned"
    summary["failure"] = (
        "one or more candidate model stages failed before deferred finalize"
        if failed
        else None
    )
    summary["stages"] = [
        stage
        for stage in summary.get("stages", [])
        if stage.get("name")
        not in {"judge-finalize", "manual-review", "examples-summary"}
    ]
    summary.pop("manual_review", None)
    summary.pop("examples_report", None)
    finalized = finalize_deferred_models(root, summary, judge_tags=judge_tags)
    duration_ms = float(finalized.get("duration_ms") or 0.0)
    return _finish(root, finalized, time.time() - duration_ms / 1000.0)


def _model_stage_verdict(model: dict[str, Any]) -> str:
    model_summary = model.get("summary", {})
    # Model-wide failures (capture, lifecycle, cleanup) can occur after each
    # suite passed. A successful suite must not hide that failed deployment.
    if model_summary.get("failure") or _has_model_wide_failure(model_summary):
        return "failed"
    suite_id = str(model.get("suite") or "")
    for suite in model_summary.get("suites", []):
        if str(suite.get("suite_id") or "") == suite_id:
            verdict = str(suite.get("verdict") or "failed")
            # Suite generation can pass before the model-level retained-media
            # judge gate closes. Preserve that pending state in the pipeline,
            # otherwise the deferred finalizer refuses an already-passed run.
            if (
                verdict == "passed"
                and model_summary.get("judge_phase", {}).get("pending") is True
            ):
                return "planned"
            return verdict
    return str(model_summary.get("verdict") or "failed")


def _ensure_examples_report(run_root: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Publish the final artifact-backed examples hand-off and enforce it as a gate."""

    try:
        report = build_examples_report(run_root, summary)
    except Exception as error:
        report = failed_examples_report(summary, error)

    report_stage = {
        "name": "examples-summary",
        "verdict": "passed" if report.get("valid") is True else "failed",
        "benchmarks": report.get("counts", {}).get("benchmark_count", 0),
        "skipped": report.get("counts", {}).get("skipped_stage_count", 0),
        "not_executed": report.get("counts", {}).get("unexecuted_stage_count", 0),
    }
    summary["stages"] = [
        stage
        for stage in summary.get("stages", [])
        if stage.get("name") != "examples-summary"
    ]
    summary["stages"].append(report_stage)
    if report_stage["verdict"] != "passed":
        summary["verdict"] = "failed"
        detail = "examples summary failed closed: " + "; ".join(
            str(error) for error in report.get("errors", ["unknown report error"])
        )
        prior = summary.get("failure")
        summary["failure"] = f"{prior}; {detail}" if prior else detail

    # Persist the verdict after the report gate has had a chance to fail the
    # pipeline.  The standalone JSON and embedded summary therefore agree.
    report["pipeline_verdict"] = summary["verdict"]
    try:
        report = persist_examples_report(run_root, report)
    except Exception as error:
        summary["verdict"] = "failed"
        detail = f"examples summary artifact write failed: {error}"
        prior = summary.get("failure")
        summary["failure"] = f"{prior}; {detail}" if prior else detail
        report = failed_examples_report(summary, error)
        report["pipeline_verdict"] = "failed"
        report_stage["verdict"] = "failed"
        try:
            report = persist_examples_report(run_root, report)
        except Exception as fallback_error:
            report["errors"].append(
                f"failed to persist fail-closed report: {fallback_error}"
            )
    summary["examples_report"] = report
    return report


def _ensure_pipeline_accuracy_consistency(
    repository_root: Path,
    run_root: Path,
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate cross-deployment accuracy only after all model stages finish.

    A pipeline stage owns one deployment and one suite, so a per-stage runner
    cannot legitimately require outputs from other deployment stages.  Stage
    runners defer bootstrap consistency; this aggregator resolves the exact
    run-owned JSONL artifacts and performs the fail-closed comparison before
    any prepared baseline update can be published.
    """

    existing = summary.get("accuracy_consistency")
    if isinstance(existing, list):
        return existing

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model in _unique_model_artifacts(summary):
        manifest_path = model.get("manifest")
        if not manifest_path:
            continue
        grouped.setdefault((str(model.get("name")), str(manifest_path)), []).append(
            model
        )

    reports: list[dict[str, Any]] = []
    output_root = run_root / "aggregate" / "accuracy-consistency"
    suite_filter = {
        str(value)
        for value in (
            summary.get("discovery", {}).get("filters", {}).get("suites", [])
            or []
        )
    }
    for (model_name, manifest_path), model_records in grouped.items():
        manifest = load_manifest(_resolve(repository_root, manifest_path))
        for spec in manifest.accuracy_consistency:
            selected: dict[str, dict[str, Any]] = {}
            stage_statuses: list[str] = []
            for model_record in model_records:
                model_summary = model_record.get("summary", {})
                if not isinstance(model_summary, dict):
                    continue
                for item in model_summary.get("accuracy_consistency", []):
                    if isinstance(item, dict) and item.get("id") == spec.id:
                        stage_statuses.append(str(item.get("status")))
                for suite in model_summary.get("suites", []):
                    if not isinstance(suite, dict):
                        continue
                    suite_id = str(suite.get("suite_id"))
                    for run in suite.get("runs", []):
                        if not isinstance(run, dict):
                            continue
                        reference = f"{suite_id}/{run.get('run_id')}"
                        if reference not in spec.runs:
                            continue
                        if reference in selected:
                            raise ValueError(
                                f"pipeline accuracy consistency {spec.id!r} "
                                f"observed duplicate run {reference!r}"
                            )
                        selected[reference] = model_record

            if not selected:
                continue
            if stage_statuses and all(
                status == "not_required_separate_baselines" for status in stage_statuses
            ):
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "not_required_separate_baselines",
                        "passed": True,
                        "runs": sorted(selected),
                    }
                )
                continue

            required_runs = [
                reference
                for reference in spec.runs
                if not suite_filter or reference.split("/", 1)[0] in suite_filter
            ]
            missing = sorted(set(required_runs) - set(selected))
            if missing:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "failed",
                        "passed": False,
                        "runs": sorted(selected),
                        "missing_runs": missing,
                        "error": (
                            "initial topology baseline requires every equivalent "
                            "accuracy run in one pipeline invocation"
                        ),
                    }
                )
                continue

            # An explicit --suite filter is a deliberate targeted comparison,
            # not a failed attempt to establish the complete topology baseline.
            # Compare every selected equivalent run with the original gate
            # thresholds while leaving unselected topologies out of this run.
            # A single selected topology has nothing to compare and is deferred;
            # a missing run from a selected suite still fails closed above.
            if suite_filter and len(required_runs) < 2:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "not_applicable_partial_selection",
                        "passed": True,
                        "runs": required_runs,
                    }
                )
                continue

            effective_spec = (
                spec.model_copy(update={"runs": required_runs})
                if required_runs != list(spec.runs)
                else spec
            )

            try:
                result_files: dict[str, Path] = {}
                for reference in effective_spec.runs:
                    suite_id, run_id = reference.split("/", 1)
                    artifact_root = Path(
                        str(selected[reference].get("artifact_root") or "")
                    )
                    pattern = (
                        f"cases/{manifest.name}/*/*/{suite_id}/{run_id}/"
                        f"iteration-*/case/{spec.result_path}"
                    )
                    candidates = sorted(artifact_root.glob(pattern))
                    if len(candidates) != 1:
                        raise ValueError(
                            f"accuracy consistency {spec.id!r} expected one "
                            f"artifact for {reference!r}; observed "
                            f"{len(candidates)} under {artifact_root}"
                        )
                    result_files[reference] = candidates[0]
                report = evaluate_accuracy_consistency(effective_spec, result_files)
                report.update(
                    {
                        "model": model_name,
                        "status": "passed" if report["passed"] else "failed",
                        "partial_selection": bool(suite_filter),
                    }
                )
                destination = output_root / f"{model_name}--{spec.id}.json"
                _atomic_json(destination, report)
                report["artifact"] = destination.relative_to(run_root).as_posix()
                reports.append(report)
            except Exception as error:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "failed",
                        "passed": False,
                        "runs": list(spec.runs),
                        "error": str(error),
                    }
                )

    summary["accuracy_consistency"] = reports
    if reports:
        failed = any(item.get("status") == "failed" for item in reports)
        summary["stages"] = [
            stage
            for stage in summary.get("stages", [])
            if stage.get("name") != "accuracy-consistency"
        ]
        summary["stages"].append(
            {
                "name": "accuracy-consistency",
                "verdict": "failed" if failed else "passed",
                "checks": len(reports),
            }
        )
        if failed:
            prior = summary.get("failure")
            detail = "cross-deployment accuracy consistency gate failed"
            summary["failure"] = f"{prior}; {detail}" if prior else detail
            summary["verdict"] = "failed"
    return reports


def _ensure_pipeline_manual_review(
    run_root: Path, summary: dict[str, Any]
) -> dict[str, Any]:
    """Write one fail-closed, all-example human review checklist.

    Every executed model stage writes its own checklist, including an empty
    checklist for stages without generated media.  Requiring those source
    files prevents an interrupted or partially persisted stage from silently
    disappearing from the final human hand-off.  Planned/preflight-only stages
    have no artifact root and are intentionally excluded.
    """

    existing = summary.get("manual_review")
    if isinstance(existing, dict):
        return existing

    sources: list[Path] = []
    missing: list[str] = []
    output_json = run_root / "manual-review.json"
    output_markdown = run_root / "manual-review.md"
    for model in _unique_model_artifacts(summary):
        artifact_root = model.get("artifact_root")
        if not artifact_root:
            continue
        source = Path(artifact_root) / "manual-review.json"
        if source.is_file():
            sources.append(source)
        else:
            missing.append(str(source))

    merged: dict[str, Any] | None = None
    try:
        merged = merge_manual_reviews(
            sources,
            output_json,
            output_markdown,
        )
        invalid_judge_statuses = sum(
            item.get("judge_status") not in {"passed", "missing"}
            for item in merged.get("artifacts", [])
        )
        categorized_judges = sum(
            int(merged["judge_counts"].get(status, 0))
            for status in ("passed", "failed", "missing")
        )
        if (
            invalid_judge_statuses
            or categorized_judges != int(merged["artifact_count"])
            or (
                int(merged["judge_counts"].get("missing", 0)) > 0
                and not summary.get("defer_judges")
            )
        ):
            raise ValueError(
                "generated media review contains failed, missing, or invalid "
                "blocking judge results: "
                f"counts={merged['judge_counts']} artifacts={merged['artifact_count']}"
            )
        if missing:
            raise ValueError(
                "executed model stages are missing manual-review artifacts: "
                + ", ".join(sorted(missing))
            )
    except Exception as error:
        failure_inventory = merged or {
            "schema_version": "1.0",
            "scope": "all_models",
            "source_review_count": 0,
            "source_reviews": [],
            "artifact_count": 0,
            "warmup_excluded_count": 0,
            "judge_counts": {"passed": 0, "failed": 0, "missing": 0},
            "manual_pending_count": 0,
            "artifacts": [],
        }
        failure_inventory.update(
            {
                "verdict": "failed",
                "errors": [str(error)],
                "expected_source_reviews": sorted(
                    [str(path.resolve()) for path in sources] + missing
                ),
            }
        )
        prior_markdown = ""
        if output_markdown.is_file():
            try:
                prior_markdown = output_markdown.read_text(encoding="utf-8")
            except OSError:
                prior_markdown = ""
        _atomic_json(output_json, failure_inventory)
        _write_text(
            output_markdown,
            "# Generated media manual review (FAILED)\n\n"
            f"- Error: `{error}`\n"
            f"- Recoverable artifacts listed: `{failure_inventory['artifact_count']}`\n\n"
            + prior_markdown,
        )
        report = {
            "verdict": "failed",
            "error": str(error),
            "json": str(output_json),
            "markdown": str(output_markdown),
        }
        report.update(
            {
                "source_review_count": failure_inventory["source_review_count"],
                "artifact_count": failure_inventory["artifact_count"],
                "warmup_excluded_count": failure_inventory["warmup_excluded_count"],
                "judge_counts": failure_inventory["judge_counts"],
                "manual_pending_count": failure_inventory["manual_pending_count"],
            }
        )
        summary["manual_review"] = report
        if not any(stage.get("name") == "manual-review" for stage in summary["stages"]):
            summary["stages"].append(
                {"name": "manual-review", "verdict": "failed", "error": str(error)}
            )
        prior = summary.get("failure")
        message = f"manual review aggregation failed: {error}"
        summary["failure"] = f"{prior}; {message}" if prior else message
        summary["verdict"] = "failed"
        return report

    pending_judges = int(merged["judge_counts"].get("missing", 0))
    report = {
        "verdict": "planned" if pending_judges else "passed",
        "json": str(output_json),
        "markdown": str(output_markdown),
        "source_review_count": merged["source_review_count"],
        "artifact_count": merged["artifact_count"],
        "warmup_excluded_count": merged["warmup_excluded_count"],
        "judge_counts": merged["judge_counts"],
        "manual_pending_count": merged["manual_pending_count"],
    }
    summary["manual_review"] = report
    if not any(stage.get("name") == "manual-review" for stage in summary["stages"]):
        summary["stages"].append(
            {
                "name": "manual-review",
                "verdict": report["verdict"],
                "artifacts": merged["artifact_count"],
                "pending": merged["manual_pending_count"],
            }
        )
    return report


