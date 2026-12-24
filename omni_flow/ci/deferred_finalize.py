"""Fail-closed finalization of externally judged candidate model artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactStore, find_case_artifacts
from .baseline import BaselineStore, accuracy_failure_reason
from .context import RunContext, validate_id
from .manual_review import write_manual_review
from .manifest import EvaluatorSpec
from .evaluators import evaluate_accuracy_tolerance


def _has_pending_accuracy(summary: Mapping[str, Any]) -> bool:
    return summary.get("baseline", {}).get("mode") == "compare" and any(
        (suite.get("accuracy_regression") or {}).get("status") == "pending_deferred_accuracy"
        for suite in summary.get("suites", [])
    )


def finalize_deferred_models(
    run_root: str | Path,
    pipeline_summary: Mapping[str, Any],
    *,
    judge_tags: list[str],
) -> dict[str, Any]:
    """Attach authenticated judge reports and finish each planned model stage.

    The candidate services are never restarted.  Every deferred request,
    retained-media manifest, evaluator identity, and result is revalidated
    before canonical case artifacts or model summaries are changed.
    """

    root = Path(run_root).resolve(strict=True)
    summary = dict(pipeline_summary)
    if summary.get("command") != "examples" or summary.get("defer_judges") is not True:
        raise ValueError("deferred finalize requires an examples --defer-judges run")
    repair_accuracy = any(
        _has_pending_accuracy(model.get("summary", {}))
        for model in summary.get("models", []) if isinstance(model, dict)
    )
    if summary.get("verdict") not in {"planned", "failed"} and not (
        summary.get("verdict") == "passed" and repair_accuracy
    ):
        raise ValueError(
            "deferred finalize requires a completed candidate pipeline with "
            "pending judge stages"
        )
    tags = list(dict.fromkeys(validate_id(tag, "judge tag") for tag in judge_tags))
    if not tags:
        raise ValueError("deferred finalize requires at least one judge tag")

    model_records = summary.get("models")
    if not isinstance(model_records, list) or not model_records:
        raise ValueError("candidate pipeline has no model stages")
    finalized_count = 0
    finalized_by_root: dict[Path, dict[str, Any]] = {}
    for model_record in model_records:
        if not isinstance(model_record, dict):
            raise ValueError("pipeline model record is not an object")
        model_summary = model_record.get("summary")
        artifact_value = model_record.get("artifact_root")
        if not isinstance(model_summary, dict) or not artifact_value:
            continue
        model_root = Path(str(artifact_value)).resolve(strict=True)
        model_root.relative_to(root)
        if model_root in finalized_by_root:
            model_record["summary"] = finalized_by_root[model_root]
            continue
        judge_phase = model_summary.get("judge_phase", {})
        if not isinstance(judge_phase, dict):
            judge_phase = {}
        already_finalized = (
            judge_phase.get("mode") == "deferred_finalize"
            and judge_phase.get("pending") is False
        )
        has_requests = any(
            find_case_artifacts(
                model_root / "cases", "metrics/deferred-evaluations.json"
            )
        )
        finalized_successfully = already_finalized and judge_phase.get("passed") is True
        if (finalized_successfully and not _has_pending_accuracy(model_summary)) or (
            judge_phase.get("pending") is not True and not has_requests
        ):
            continue
        artifact_summary = _read_json(model_root / "summary.json")
        if artifact_summary != model_summary:
            raise ValueError(
                f"embedded model summary differs from artifact: {model_record.get('stage')}"
            )
        if not has_requests:
            finalized = _finalize_failed_model_without_requests(
                model_root, artifact_summary, tags=tags
            )
        else:
            finalized = _finalize_model(model_root, artifact_summary, tags=tags)
        model_record["summary"] = finalized
        finalized_by_root[model_root] = finalized
        finalized_count += 1

    if finalized_count == 0:
        raise ValueError("candidate pipeline has no pending deferred judge stages")

    stages_by_name = {
        str(model.get("stage")): _model_record_verdict(model)
        for model in model_records
        if model.get("stage")
    }
    summary["stages"] = [
        {
            **stage,
            "verdict": stages_by_name.get(str(stage.get("name")), stage.get("verdict")),
        }
        for stage in summary.get("stages", [])
        if stage.get("name")
        not in {
            "manual-review",
            "examples-summary",
            "baseline-update",
            "judge-finalize",
        }
    ]
    failed = any(
        model.get("summary", {}).get("verdict") == "failed"
        for model in model_records
        if model.get("artifact_root")
    ) or any(stage.get("verdict") == "failed" for stage in summary["stages"])
    still_planned = any(
        model.get("summary", {}).get("verdict") == "planned"
        for model in model_records
        if model.get("artifact_root")
    )
    summary["verdict"] = (
        "failed" if failed else "planned" if still_planned else "passed"
    )
    summary["failure"] = summary.get("failure") if failed else None
    summary["judge_finalize"] = {
        "schema_version": "1.0",
        "status": summary["verdict"],
        "judge_tags": tags,
        "finalized_model_count": finalized_count,
    }
    synchronize_deferred_judge_outcome(summary)
    summary.pop("manual_review", None)
    summary.pop("examples_report", None)
    return summary


def deferred_judge_verdict(models: list[dict[str, Any]]) -> str:
    """Read the completed judge phase independently of candidate verdicts.

    A failed command with no retained request is an explicit skipped judge,
    while absent, pending or unrecognized phase evidence remains fail closed.
    Authentication of results stays with the existing finalize/recovery paths.
    """
    observed = False
    for model in models:
        artifact_root = model.get("artifact_root")
        if not artifact_root:
            continue
        observed = True
        root = Path(str(artifact_root))
        candidate = model.get("summary", {})
        phase = candidate.get("judge_phase", {})
        if (not root.is_dir() or not isinstance(phase, dict)
                or phase.get("pending") is not False
                or phase.get("missing_artifact_judgements", 0) != 0):
            return "failed"
        requests = find_case_artifacts(
            root / "cases", "metrics/deferred-evaluations.json"
        )
        has_requests = bool(requests)
        if phase.get("mode") == "deferred_finalize":
            if (phase.get("passed") is True
                    and type(phase.get("evaluator_count")) is int
                    and phase["evaluator_count"] > 0 and has_requests):
                continue
            if (phase.get("passed") is False and phase.get("evaluator_count") == 0
                    and phase.get("skipped_reason") == "candidate failed before retaining a deferred request"
                    and candidate.get("verdict") == "failed" and not has_requests):
                continue
            return "failed"
        if phase.get("mode") in {"inline", "deferred_candidate"} and not has_requests:
            continue
        return "failed"
    return "passed" if observed else "failed"


def synchronize_deferred_judge_outcome(summary: dict[str, Any]) -> None:
    """Keep pipeline failure and completed judge stage evidence distinct."""
    verdict = deferred_judge_verdict(summary.get("models", []))
    if verdict == "failed":
        summary["verdict"] = "failed"
    if summary.get("verdict") == "failed":
        if verdict == "failed":
            summary["failure"] = summary.get("failure") or "one or more deferred judge stages failed"
        elif summary.get("failure") in {None, "one or more deferred judge stages failed"}:
            summary["failure"] = "one or more pipeline stages failed"
    else:
        summary["failure"] = None
    if isinstance(summary.get("judge_finalize"), dict):
        summary["judge_finalize"]["status"] = verdict
    summary["stages"] = [stage for stage in summary.get("stages", []) if stage.get("name") != "judge-finalize"]
    summary["stages"].append({"name": "judge-finalize", "verdict": verdict})



def _is_recomputed_judge_failure(failure: object) -> bool:
    accuracy_failures = {"accuracy regression exceeded blocking threshold",
                         "accuracy comparison blocked: required baseline is missing"}
    return isinstance(failure, str) and (
        failure in {"blocking deferred evaluator failed",
                    "generated media review did not close every judge"}
        # A model report joins distinct suite accuracy failures. Recompute that
        # aggregate too, while preserving any non-accuracy execution failure.
        or all(part in accuracy_failures for part in failure.split("; "))
        or failure.startswith("generated media judge gate failed: ")
    )


def _has_model_wide_failure(summary: Mapping[str, Any]) -> bool:
    """Preserve the runner's existing non-judge gates across report refresh."""
    if (summary.get("cleanup") or {}).get("passed") is False:
        return True
    if any((summary.get(name) or {}).get("status") == "cleanup_failed"
           for name in ("managed_redis", "owned_shm", "owned_ray_tmp")):
        return True
    if summary.get("aggregate_error") is not None:
        return True
    if any(item.get("status") == "failed"
           for item in (summary.get("accuracy_consistency") or [])):
        return True
    if (summary.get("manual_review") or {}).get("error") is not None:
        return True
    return (summary.get("verdict") == "failed"
            and summary.get("failure") is not None
            and not _is_recomputed_judge_failure(summary["failure"]))


def _model_record_verdict(model: Mapping[str, Any]) -> str:
    summary = model.get("summary", {})
    if summary.get("failure") or _has_model_wide_failure(summary):
        return "failed"
    suite_id = str(model.get("suite") or "")
    for suite in summary.get("suites", []):
        if str(suite.get("suite_id") or "") == suite_id:
            return str(suite.get("verdict") or "failed")
    return str(summary.get("verdict") or "failed")


def _finalize_failed_model_without_requests(
    model_root: Path, summary: dict[str, Any], *, tags: list[str]
) -> dict[str, Any]:
    """Close a deferred phase when candidate execution retained no judge input.

    A command can fail before generated media and its authenticated deferred
    request are written.  That stage is already red and has nothing a judge can
    evaluate.  Preserve the original execution failure while closing the
    impossible judge phase; a non-failed stage in this state remains invalid.
    """

    if summary.get("verdict") != "failed":
        raise ValueError(f"pending model has no deferred requests: {model_root}")
    if any(
        suite.get("verdict") not in {"failed", "passed"}
        for suite in summary.get("suites", [])
    ):
        raise ValueError(
            f"pending model without deferred requests has unresolved suites: {model_root}"
        )
    summary["judge_phase"] = {
        "mode": "deferred_finalize",
        "pending": False,
        "passed": False,
        "judge_tags": tags,
        "evaluator_count": 0,
        "skipped_reason": "candidate failed before retaining a deferred request",
    }
    _atomic_json(model_root / "summary.json", summary)
    _write_model_junit(model_root / "junit.xml", summary)
    _write_model_markdown(model_root / "summary.md", summary)
    return summary


def _finalize_model(
    model_root: Path, summary: dict[str, Any], *, tags: list[str]
) -> dict[str, Any]:
    original_failure = summary.get("failure")
    original_failure_category = summary.get("failure_category")
    model_wide_failed = _has_model_wide_failure(summary)
    requests = find_case_artifacts(
        model_root / "cases", "metrics/deferred-evaluations.json"
    )
    if not requests:
        raise ValueError(f"pending model has no deferred requests: {model_root}")
    failed_instances: dict[str, str] = {}
    case_dirs_by_instance: dict[str, Path] = {}
    completed_evaluators = 0
    for request_path in requests:
        request = _read_json(request_path)
        case_dir = request_path.parents[1]
        instance_id = str(request.get("run_instance_id") or "")
        if not instance_id:
            raise ValueError(f"deferred request has no run_instance_id: {request_path}")
        previous_case_dir = case_dirs_by_instance.setdefault(instance_id, case_dir)
        if previous_case_dir != case_dir:
            raise ValueError(
                f"deferred run instance maps to multiple cases: {instance_id!r}"
            )
        expected = request.get("evaluators")
        if not isinstance(expected, list) or not expected:
            raise ValueError(f"deferred request has no evaluators: {request_path}")
        expected_by_id = _unique_by_id(expected, "deferred request")
        observed: dict[str, dict[str, Any]] = {}
        for tag in tags:
            result_path = case_dir / "metrics" / f"deferred-evaluations-{tag}.json"
            if not result_path.is_file():
                continue
            result = _read_json(result_path)
            contract = result.get("deferred_contract")
            _validate_contract(contract, request_path, request, case_dir, tag)
            for evaluation in result.get("evaluations", []):
                evaluator_id = str(evaluation.get("id", ""))
                if evaluator_id not in expected_by_id:
                    continue
                if evaluator_id in observed:
                    raise ValueError(
                        f"duplicate deferred result for evaluator {evaluator_id!r}"
                    )
                _validate_evaluation(evaluation, expected_by_id[evaluator_id])
                observed[evaluator_id] = evaluation
        missing = sorted(set(expected_by_id) - set(observed))
        if missing:
            raise ValueError(
                f"deferred results are missing evaluators for {case_dir}: {missing}"
            )

        canonical_path = case_dir / "metrics/evaluations.json"
        canonical = (
            _read_json(canonical_path)
            if canonical_path.is_file()
            else {
                "schema_version": "1.0",
                "passed": True,
                "report_only_failures": 0,
                "evaluations": [],
            }
        )
        inline = canonical.get("evaluations", [])
        inline_by_id = _unique_by_id(inline, "inline evaluations")
        duplicates = sorted(set(inline_by_id) & set(observed))
        if duplicates:
            prior_finalize = canonical.get("deferred_finalize")
            if not isinstance(prior_finalize, dict) or prior_finalize.get(
                "request_sha256"
            ) != _sha256(request_path):
                raise ValueError(
                    f"inline/deferred evaluator IDs overlap: {duplicates}"
                )
            # A prior finalize attempt may have committed this case before a
            # later case failed validation.  Treat only results authenticated
            # against this exact deferred request as retryable deferred output;
            # undeclared inline evaluators remain immutable.
            inline = [
                evaluation
                for evaluation in inline
                if str(evaluation.get("id", "")) not in expected_by_id
            ]
        evaluations = [*inline, *(observed[key] for key in expected_by_id)]
        canonical.update(
            {
                "passed": all(
                    item.get("passed") is True or item.get("blocking") is not True
                    for item in evaluations
                ),
                "report_only_failures": sum(
                    item.get("passed") is not True and item.get("blocking") is not True
                    for item in evaluations
                ),
                "evaluations": evaluations,
                "deferred_finalize": {
                    "judge_tags": tags,
                    "request_sha256": _sha256(request_path),
                },
            }
        )
        _atomic_json(canonical_path, canonical)
        _finalize_assertions(case_dir, observed)
        completed_evaluators += len(observed)
        if not canonical["passed"]:
            failed_instances[instance_id] = "blocking deferred evaluator failed"

    for suite in summary.get("suites", []):
        for run in suite.get("runs", []):
            instance_id = str(run.get("run_instance_id"))
            if instance_id in failed_instances:
                run["verdict"] = "failed"
                run["failure"] = failed_instances[instance_id]
                run["failure_category"] = "assertion"
            elif run.get("failure") == "blocking deferred evaluator failed":
                run["verdict"] = "passed"
                run.pop("failure", None)
                run.pop("failure_category", None)
            case_dir = case_dirs_by_instance.get(instance_id)
            if case_dir is not None:
                _sync_case_summary(case_dir, run)
        if any(
            str(run.get("run_instance_id")) in failed_instances
            for run in suite.get("runs", [])
        ):
            suite["verdict"] = "failed"
            suite["failure"] = "blocking deferred evaluator failed"
        elif suite.get("failure") == "blocking deferred evaluator failed":
            suite["verdict"] = "passed"
            suite.pop("failure", None)

    _finalize_accuracy_comparisons(model_root, summary)
    accuracy_failed = any(
        (suite.get("accuracy_regression") or {}).get("regressed")
        for suite in summary.get("suites", [])
    )
    failed = model_wide_failed or any(
        suite.get("verdict") != "passed" for suite in summary.get("suites", [])
    )
    judge_failed = bool(failed_instances)
    summary["verdict"] = "failed" if failed else "passed"
    summary["failure"] = (
        (original_failure if not _is_recomputed_judge_failure(original_failure) else None)
        or "candidate model-wide gate failed"
        if model_wide_failed else "blocking deferred evaluator failed"
        if judge_failed
        else "; ".join(dict.fromkeys(accuracy_failure_reason(suite["accuracy_regression"])
            for suite in summary.get("suites", [])
            if (suite.get("accuracy_regression") or {}).get("regressed"))) if accuracy_failed
        else original_failure if failed else None
    )
    summary["failure_category"] = (
        original_failure_category if model_wide_failed else "assertion"
        if judge_failed or accuracy_failed
        else original_failure_category if failed else None
    )
    summary["judge_phase"] = {
        "mode": "deferred_finalize",
        "pending": False,
        "passed": not judge_failed,
        "judge_tags": tags,
        "evaluator_count": completed_evaluators,
    }
    if not failed:
        _finalize_model_baselines(model_root, summary)

    return refresh_finalized_model_review(model_root, summary)


def refresh_finalized_model_review(
    model_root: str | Path, summary: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild review-derived verdicts after authenticated judge finalization."""

    model_root = Path(model_root).resolve(strict=True)
    model_wide_failed = _has_model_wide_failure(summary)
    judge_phase = summary.get("judge_phase")
    if not isinstance(judge_phase, dict) or judge_phase.get("pending") is not False:
        raise ValueError("model review refresh requires a finalized judge phase")
    context = RunContext(
        str(summary["run_id"]),
        model_root.parent,
        str(summary["model"]),
        str(summary["variant"]),
        str(summary["level"]),
    )
    store = ArtifactStore(context)
    if store.run_root != model_root:
        raise ValueError("model artifact root does not match its immutable run context")
    review = write_manual_review(store)
    summary["manual_review"] = {
        "json": "manual-review.json",
        "markdown": "manual-review.md",
        "artifact_count": review["artifact_count"],
        "warmup_excluded_count": review["warmup_excluded_count"],
        "judge_counts": review["judge_counts"],
        "manual_pending_count": review["manual_pending_count"],
    }
    suites_failed = any(
        suite.get("verdict") != "passed" for suite in summary.get("suites", [])
    )
    if model_wide_failed:
        summary["verdict"] = "failed"
        summary["failure"] = (
            summary.get("failure") if not _is_recomputed_judge_failure(summary.get("failure")) else None
        ) or "candidate model-wide gate failed"
    elif review["judge_counts"]["failed"] or review["judge_counts"]["missing"]:
        summary["verdict"] = "failed"
        summary["failure"] = "generated media review did not close every judge"
        summary["failure_category"] = "assertion"
    elif not suites_failed:
        summary["verdict"] = "passed"
        summary["failure"] = None
        summary["failure_category"] = None
    _atomic_json(model_root / "summary.json", summary)
    _write_model_junit(model_root / "junit.xml", summary)
    _write_model_markdown(model_root / "summary.md", summary)
    return summary


def _sync_case_summary(case_dir: Path, run: Mapping[str, Any]) -> None:
    """Keep the canonical case verdict aligned with its embedded run summary."""

    path = case_dir / "case.json"
    case = _read_json(path)
    instance_id = str(run.get("run_instance_id") or "")
    if case.get("run_instance_id") != instance_id:
        raise ValueError(
            f"case identity differs from deferred run summary: {instance_id!r}"
        )
    case["verdict"] = run.get("verdict")
    for field in ("failure", "failure_category"):
        if field in run:
            case[field] = run[field]
        else:
            case.pop(field, None)
    _atomic_json(path, case)


def synchronize_finalized_cases(
    model_root: str | Path, summary: Mapping[str, Any]
) -> int:
    """Repair case/run duplication after a fully authenticated finalization."""

    root = Path(model_root).resolve(strict=True)
    judge_phase = summary.get("judge_phase")
    if not isinstance(judge_phase, dict) or judge_phase.get("pending") is not False:
        raise ValueError("case synchronization requires a finalized judge phase")
    runs: dict[str, Mapping[str, Any]] = {}
    for suite in summary.get("suites", []):
        for run in suite.get("runs", []):
            instance_id = str(run.get("run_instance_id") or "")
            if not instance_id or instance_id in runs:
                raise ValueError(
                    f"finalized model has invalid run instance identity: {instance_id!r}"
                )
            runs[instance_id] = run
    synchronized = 0
    seen: set[str] = set()
    for request_path in find_case_artifacts(
        root / "cases", "metrics/deferred-evaluations.json"
    ):
        request = _read_json(request_path)
        instance_id = str(request.get("run_instance_id") or "")
        run = runs.get(instance_id)
        if run is None or instance_id in seen:
            raise ValueError(
                f"deferred case has invalid finalized run identity: {instance_id!r}"
            )
        _sync_case_summary(request_path.parents[1], run)
        seen.add(instance_id)
        synchronized += 1
    if not synchronized:
        raise ValueError("finalized model has no deferred cases to synchronize")
    return synchronized


def _validate_contract(
    contract: object,
    request_path: Path,
    request: dict[str, Any],
    case_dir: Path,
    tag: str,
) -> None:
    if not isinstance(contract, dict) or contract.get("schema_version") != "1.0":
        raise ValueError(f"judge result lacks a deferred contract: {case_dir}")
    if contract.get("judge_tag") != tag:
        raise ValueError(f"judge result tag mismatch: {case_dir}")
    request_identity = contract.get("request")
    if not isinstance(request_identity, dict) or request_identity.get(
        "sha256"
    ) != _sha256(request_path):
        raise ValueError(f"deferred request identity changed: {request_path}")
    evaluators = contract.get("evaluators")
    if not isinstance(evaluators, list) or contract.get(
        "evaluator_sha256"
    ) != _json_sha256(evaluators):
        raise ValueError(f"deferred evaluator contract is invalid: {case_dir}")
    requested_by_id = _unique_by_id(request.get("evaluators", []), "deferred request")
    for evaluator in evaluators:
        evaluator_id = str(evaluator.get("id", ""))
        original = requested_by_id.get(evaluator_id)
        if original is None:
            raise ValueError(f"judge evaluated undeclared evaluator {evaluator_id!r}")
        # These are centrally managed transport/routing fields, not checkpoint
        # identity.  The immutable model_revision below remains authenticated.
        immutable_fields = (set(original) | set(evaluator)) - {
            "endpoint",
            "protocol",
            "model",
        }
        for field in sorted(immutable_fields):
            if evaluator.get(field) != original.get(field):
                raise ValueError(f"deferred evaluator {evaluator_id!r} changed {field}")
    declared_manifests = {
        _resolve_declared_manifest(request_path, str(relative))
        for relative in request.get("retained_artifact_manifests", [])
    }
    observed_manifests = set()
    for identity in contract.get("retained_artifact_manifests", []):
        if not isinstance(identity, dict):
            raise ValueError("retained manifest identity is not an object")
        path = (case_dir / str(identity.get("path", ""))).resolve()
        path.relative_to(case_dir.resolve())
        if (
            not path.is_file()
            or path.is_symlink()
            or _sha256(path) != identity.get("sha256")
        ):
            raise ValueError(f"retained artifact manifest changed: {path}")
        observed_manifests.add(path)
    if observed_manifests != declared_manifests:
        raise ValueError("judge result did not authenticate every retained manifest")


def _resolve_declared_manifest(request_path: Path, relative: str) -> Path:
    candidate_relative = Path(relative)
    if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
        raise ValueError(f"retained artifact manifest must be relative: {relative}")
    matches = []
    for parent in request_path.parents:
        candidate = parent / candidate_relative
        if candidate.is_file():
            matches.append(candidate.resolve())
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(
            f"retained artifact manifest {relative!r} resolved to {len(matches)} files"
        )
    return matches[0]


def _validate_evaluation(evaluation: dict[str, Any], expected: dict[str, Any]) -> None:
    for field in ("id", "kind", "blocking"):
        if evaluation.get(field) != expected.get(field):
            raise ValueError(
                f"evaluation {expected.get('id')!r} changed declared {field}"
            )
    if not isinstance(evaluation.get("passed"), bool):
        raise ValueError(f"evaluation {expected.get('id')!r} has no boolean verdict")
    if "score" in evaluation:
        _validated_accuracy_score(
            evaluation["score"], evaluator_id=str(expected.get("id") or "")
        )
    media = evaluation.get("media_evaluations")
    if expected.get("all_media") is True and (not isinstance(media, list) or not media):
        raise ValueError(f"evaluation {expected.get('id')!r} has no media evidence")
    for item in media or []:
        if item.get("judge_model_revision") != expected.get("model_revision"):
            raise ValueError(
                f"evaluation {expected.get('id')!r} used the wrong judge revision"
            )


def _finalize_assertions(
    case_dir: Path, observed: Mapping[str, dict[str, Any]]
) -> None:
    path = case_dir / "assertions/assertions.json"
    assertions = _read_json(path)
    found: set[str] = set()
    for assertion in assertions:
        name = str(assertion.get("name", ""))
        if not name.startswith("evaluator:"):
            continue
        evaluator_id = name.split(":", 1)[1]
        evaluation = observed.get(evaluator_id)
        if evaluation is None:
            continue
        if assertion.get("status") == "deferred":
            assertion.pop("status", None)
        elif assertion.get("judge_status") not in {"passed", "failed"}:
            raise ValueError(f"evaluator assertion was not deferred: {evaluator_id}")
        # A failed finalized judge may be retried with a new authenticated
        # report for the same retained request. Replace its prior verdict.
        assertion["passed"] = evaluation["passed"]
        assertion["score"] = evaluation.get("score")
        assertion["judge_status"] = (
            "passed" if evaluation["passed"] else "failed"
        )
        found.add(evaluator_id)
    if found != set(observed):
        raise ValueError(
            f"deferred assertion set mismatch: missing={sorted(set(observed) - found)}"
        )
    _atomic_json(path, assertions)


def _finalize_accuracy_comparisons(model_root: Path, summary: dict[str, Any]) -> None:
    """Close compare-mode accuracy gates after authenticated scores are merged."""
    if not _has_pending_accuracy(summary):
        return
    plans = {suite["id"]: suite for suite in _read_json(model_root / "plan.json")["suites"]}
    for suite in summary["suites"]:
        result = suite.get("accuracy_regression") or {}
        if result.get("status") != "pending_deferred_accuracy":
            continue
        eligible_runs = [run for run in plans[suite["suite_id"]]["runs"]
                         if run.get("case_type") == "accuracy"
                         and not run.get("synthetic")
                         and run.get("accuracy_baseline_eligible", True)]
        identities = {(run["run_id"], run["iteration"]) for run in eligible_runs}
        execution_failures = [run for run in suite.get("runs", [])
                              if (run.get("run_id"), run.get("iteration")) in identities
                              and run.get("verdict") == "failed"
                              and run.get("failure_category") == "execution"]
        if execution_failures:
            # Failed execution has no complete accuracy evidence. Keep this
            # gate red without preventing sibling suites from finalizing.
            result.update(status="execution_failed", regressed=True, metrics={},
                          source_files=[], comparisons=[], failed_runs=[
                              run["run_instance_id"] for run in execution_failures])
            suite["verdict"] = "failed"
            suite["failure"] = suite.get("failure") or "accuracy run execution failed"
            _atomic_json(model_root / "aggregate" / suite["suite_id"]
                         / "accuracy-regression.json", result)
            continue
        scores: dict[str, list[float]] = {}
        specs: dict[str, EvaluatorSpec] = {}
        files = []
        for run in eligible_runs:
            paths = find_case_artifacts(
                model_root / "cases",
                f"{suite['suite_id']}/{run['run_id']}/"
                f"iteration-{run['iteration']:03d}/case/metrics/evaluations.json",
            )
            if len(paths) != 1:
                raise ValueError("finalized accuracy run must have exactly one evaluation file")
            files.append(paths[0].relative_to(model_root).as_posix())
            observed = _unique_by_id(_read_json(paths[0])["evaluations"], "finalized accuracy")
            for raw in run["assertions"]["evaluators"]:
                spec = EvaluatorSpec.model_validate(raw)
                specs[spec.id] = spec
                evaluation = observed.get(spec.id)
                if evaluation is None or evaluation.get("accuracy_eligible") is not True:
                    if spec.blocking:
                        raise ValueError(f"missing blocking finalized accuracy metric: {spec.id}")
                    continue
                scores.setdefault(spec.id, []).append(_validated_accuracy_score(
                    evaluation.get("score"), evaluator_id=spec.id))
        metrics = {name: {"score": sum(values) / len(values), "count": len(values)}
                   for name, values in sorted(scores.items())}
        baseline_path = Path(result["baseline"]) if result.get("baseline") else None
        missing = bool(baseline_path and not baseline_path.is_file())
        comparisons = []
        if baseline_path and baseline_path.is_file():
            baseline = _read_json(baseline_path)
            if baseline.get("baseline_key") != result["baseline_key"]:
                raise ValueError("finalized accuracy baseline key mismatch")
            for name, spec in specs.items():
                if spec.blocking and name not in baseline.get("metrics", {}):
                    raise ValueError(f"accuracy baseline is missing blocking evaluator metrics: {name}")
            for name, metric in metrics.items():
                expected = baseline.get("metrics", {}).get(name)
                if expected is None:
                    continue
                score = expected.get("score") if isinstance(expected, dict) else expected
                comparisons.append({"id": name, "blocking": specs[name].blocking,
                    **evaluate_accuracy_tolerance(metric["score"], specs[name].tolerance, baseline=score)})
        relative = [spec for spec in specs.values() if spec.blocking and (
            spec.tolerance.max_absolute_drop_pp is not None
            or spec.tolerance.max_relative_regression is not None)]
        record_missing = all(spec.missing_baseline == "record" for spec in relative)
        regressed = any(item["blocking"] and not item["passed"] for item in comparisons)
        regressed |= bool(missing and relative and not record_missing)
        result.update(metrics=metrics, source_files=files, comparisons=comparisons,
            missing_baseline=missing, regressed=regressed,
            status=("record_only" if record_missing else "missing") if missing
            else "compared" if comparisons else "record_only")
        destination = model_root / "aggregate" / suite["suite_id"]
        _atomic_json(destination / "accuracy-regression.json", result)
        if result.get("dimensions"):
            _atomic_json(destination / "accuracy.json", {
                "schema_version": "1.0", "baseline_key": result["baseline_key"],
                "dimensions": result["dimensions"], "metrics": metrics, "source_files": files})
        # Older retained runs have no dimensions in their pending record. Their
        # comparisons remain complete, but must not fabricate capture identity.
        if regressed:
            suite["verdict"] = "failed"
            suite["failure"] = accuracy_failure_reason(result)


def _finalize_model_baselines(model_root: Path, summary: dict[str, Any]) -> None:
    baseline = summary.get("baseline", {})
    relative = baseline.get("deferred_candidates")
    if not relative:
        return
    path = (model_root / str(relative)).resolve(strict=True)
    path.relative_to(model_root)
    if _sha256(path) != baseline.get("deferred_candidates_sha256"):
        raise ValueError("deferred baseline candidate record changed")
    payload = _read_json(path)
    if payload.get("status") != "pending_judges" or payload.get(
        "run_id"
    ) != summary.get("run_id"):
        raise ValueError("deferred baseline candidate identity is invalid")
    store = BaselineStore(payload["baseline_root"], audit_root=payload["audit_root"])
    updates = []
    for candidate in payload.get("candidates", []):
        metadata = dict(candidate["metadata"])
        expected_counts = metadata.pop("deferred_accuracy_expected_counts", None)
        metrics = dict(candidate["metrics"])
        if expected_counts is not None:
            metrics.update(
                _finalized_deferred_accuracy_metrics(model_root, expected_counts)
            )
        if payload.get("baseline_mode") == "update":
            policies = candidate.get("metric_policies", {})
            if policies:
                decision = store.prepare_update(
                    kind=candidate["kind"],
                    key=candidate["key"],
                    git_sha=payload["baseline_git_sha"],
                    metrics=metrics,
                    dimensions=candidate["dimensions"],
                    metadata=metadata,
                    metric_policies=policies,
                    candidate_id=str(summary["run_id"]),
                )
            else:
                decision = {
                    "kind": candidate["kind"],
                    "key": candidate["key"],
                    "status": "not_applicable",
                    "updated": False,
                    "would_update": False,
                    "reason": "no blocking metric is eligible for baseline update",
                }
            updates.append(decision)
            capture = decision.get("candidate")
            status = decision["status"]
        else:
            capture_path = store.capture(
                kind=candidate["kind"],
                key=candidate["key"],
                git_sha=payload["baseline_git_sha"],
                metrics=metrics,
                dimensions=candidate["dimensions"],
                metadata=metadata,
                metric_policies=candidate.get("metric_policies"),
            )
            capture = str(capture_path)
            status = "captured"
        result = _find_baseline_result(summary, candidate["kind"], candidate["key"])
        result.update({"capture": capture, "status": status})
        result.pop("capture_skipped_reason", None)
        artifact = candidate.get("artifact_path")
        if artifact:
            artifact_path = (model_root / artifact).resolve()
            artifact_path.relative_to(model_root)
            _atomic_json(artifact_path, result)
    if updates:
        summary.setdefault("baseline_updates", []).extend(updates)
    summary["baseline"]["deferred_finalize_status"] = "prepared"


def _validated_accuracy_score(value: Any, *, evaluator_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"evaluation {evaluator_id!r} has a non-numeric score")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            f"evaluation {evaluator_id!r} score must be finite and within [0, 1]"
        )
    return score


def _finalized_deferred_accuracy_metrics(
    model_root: Path, expected_counts: Mapping[str, Any]
) -> dict[str, dict[str, float | int]]:
    """Build accuracy metrics only from authenticated finalized evaluations."""

    expected = {str(name): int(count) for name, count in expected_counts.items()}
    if not expected or any(count <= 0 for count in expected.values()):
        raise ValueError("deferred accuracy expected counts are invalid")
    scores: dict[str, list[float]] = {name: [] for name in expected}
    for path in find_case_artifacts(model_root / "cases", "metrics/evaluations.json"):
        payload = _read_json(path)
        for evaluation in payload.get("evaluations", []):
            evaluator_id = str(evaluation.get("id") or "")
            if (
                evaluator_id in scores
                and evaluation.get("accuracy_eligible") is True
            ):
                scores[evaluator_id].append(
                    _validated_accuracy_score(
                        evaluation.get("score"), evaluator_id=evaluator_id
                    )
                )
    mismatched = {
        name: {"expected": expected[name], "observed": len(values)}
        for name, values in scores.items()
        if len(values) != expected[name]
    }
    if mismatched:
        raise ValueError(f"deferred accuracy metric counts do not match: {mismatched}")
    return {
        name: {"score": sum(values) / len(values), "count": len(values)}
        for name, values in sorted(scores.items())
    }


def _find_baseline_result(
    summary: dict[str, Any], kind: str, key: str
) -> dict[str, Any]:
    matches = []

    def visit(value: object) -> None:
        if isinstance(value, dict):
            if (
                value.get("baseline_key") == key
                and value.get("status") == "deferred_judge"
            ):
                matches.append(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(summary.get("suites", []))
    unique = {id(item): item for item in matches}
    if len(unique) != 1:
        raise ValueError(
            f"expected one deferred {kind} baseline result for {key!r}; found {len(unique)}"
        )
    return next(iter(unique.values()))


def _unique_by_id(values: object, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(values, list):
        raise ValueError(f"{label} is not a list")
    result: dict[str, dict[str, Any]] = {}
    for value in values:
        if not isinstance(value, dict) or not value.get("id"):
            raise ValueError(f"{label} contains an evaluator without an id")
        key = str(value["id"])
        if key in result:
            raise ValueError(f"{label} contains duplicate evaluator {key!r}")
        result[key] = value
    return result


def _write_model_junit(path: Path, summary: Mapping[str, Any]) -> None:
    root = ET.Element("testsuite", name=str(summary.get("model", "model")))
    total = failures = 0
    for suite in summary.get("suites", []):
        for run in suite.get("runs", []):
            total += 1
            case = ET.SubElement(
                root,
                "testcase",
                classname=str(suite.get("suite_id", "suite")),
                name=str(run.get("run_instance_id", "run")),
            )
            if run.get("verdict") == "failed":
                failures += 1
                failure = ET.SubElement(case, "failure", message="assertion")
                failure.text = str(run.get("failure") or "failed")
    root.set("tests", str(total))
    root.set("failures", str(failures))
    root.set("time", f"{float(summary.get('duration_ms', 0)) / 1000:.6f}")
    temporary = path.with_suffix(".xml.tmp")
    ET.ElementTree(root).write(temporary, encoding="utf-8", xml_declaration=True)
    os.replace(temporary, path)


def _write_model_markdown(path: Path, summary: Mapping[str, Any]) -> None:
    lines = [
        f"# Omni-Flow CI: {summary.get('model')}",
        "",
        f"- Verdict: **{summary.get('verdict', 'failed')}**",
        f"- Run: `{summary.get('run_id')}`",
        f"- Deferred judge phase: `{summary.get('judge_phase', {})}`",
        "",
        "| Suite | Verdict | Runs |",
        "|---|---:|---:|",
    ]
    for suite in summary.get("suites", []):
        lines.append(
            f"| {suite.get('suite_id')} | {suite.get('verdict')} | {len(suite.get('runs', []))} |"
        )
    _atomic_text(path, "\n".join(lines) + "\n")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON artifact {path}: {error}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    canonical = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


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
