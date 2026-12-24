from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from omni_flow.ci import runner as runner_module
from omni_flow.ci.context import RunContext
from omni_flow.ci.deferred_finalize import (
    _finalize_model,
    _finalize_accuracy_comparisons,
    _finalized_deferred_accuracy_metrics,
    finalize_deferred_models,
    synchronize_finalized_cases,
)
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.runner import SuiteRunner


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(value: object) -> str:
    canonical = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_finalized_deferred_accuracy_metrics_require_exact_counts(tmp_path):
    root = tmp_path / "model"
    for index, score in enumerate((0.75, 1.0)):
        _write(
            root / f"cases/suite/run-{index}/metrics/evaluations.json",
            {
                "evaluations": [
                    {
                        "id": "vision_score",
                        "score": score,
                        "accuracy_eligible": True,
                    }
                ]
            },
        )

    metrics = _finalized_deferred_accuracy_metrics(root, {"vision_score": 2})
    assert metrics == {"vision_score": {"score": 0.875, "count": 2}}
    with pytest.raises(ValueError, match="counts do not match"):
        _finalized_deferred_accuracy_metrics(root, {"vision_score": 1})


@pytest.mark.parametrize("baseline_score,regressed", [(0.8, False), (1.0, True), (None, True)])
def test_compare_mode_closes_pending_accuracy_and_enforces_relative_gate(tmp_path, baseline_score, regressed):
    root = tmp_path / "model"
    baseline = tmp_path / "baseline.json"
    if baseline_score is not None:
        _write(baseline, {"baseline_key": "key", "metrics": {"vision": {"score": baseline_score}}})
    spec = {"id": "vision", "kind": "direct_score", "blocking": True,
            "tolerance": {"max_relative_regression": 0.05}}
    _write(root / "plan.json", {"suites": [{"id": "quality", "runs": [{
        "run_id": "generated", "iteration": 1, "case_type": "accuracy",
        "assertions": {"evaluators": [spec]}}]}]})
    _write(root / "cases/m/local/quality/quality/generated/iteration-001/case/metrics/evaluations.json",
           {"evaluations": [{"id": "vision", "accuracy_eligible": True, "score": 0.8}]})
    # An identically named evaluator in another suite must not contaminate it.
    _write(root / "cases/m/local/quality/other/generated/iteration-001/case/metrics/evaluations.json",
           {"evaluations": [{"id": "vision", "accuracy_eligible": True, "score": 0.0}]})
    result = {"status": "pending_deferred_accuracy", "baseline_key": "key",
              "baseline": str(baseline), "dimensions": {"model": "m"}}
    summary = {"baseline": {"mode": "compare"}, "suites": [{
        "suite_id": "quality", "verdict": "passed", "accuracy_regression": result}]}
    _finalize_accuracy_comparisons(root, summary)
    assert result["status"] == ("missing" if baseline_score is None else "compared")
    if regressed:
        expected = ("accuracy comparison blocked: required baseline is missing"
                    if baseline_score is None else "accuracy regression exceeded blocking threshold")
        assert summary["suites"][0]["failure"] == expected
    assert result["metrics"] == {"vision": {"score": 0.8, "count": 1}}
    assert result["regressed"] is regressed
    assert summary["suites"][0]["verdict"] == ("failed" if regressed else "passed")
    assert (root / "aggregate/quality/accuracy.json").is_file()


def test_compare_mode_rejects_missing_blocking_finalized_accuracy(tmp_path):
    root = tmp_path / "model"
    _write(root / "plan.json", {"suites": [{"id": "quality", "runs": [{
        "run_id": "generated", "iteration": 1, "case_type": "accuracy",
        "assertions": {"evaluators": [{"id": "vision", "kind": "direct_score", "blocking": True}]}}]}]})
    _write(root / "cases/m/local/quality/quality/generated/iteration-001/case/metrics/evaluations.json",
           {"evaluations": []})
    summary = {"baseline": {"mode": "compare"}, "suites": [{
        "suite_id": "quality", "accuracy_regression": {"status": "pending_deferred_accuracy"}}]}
    with pytest.raises(ValueError, match="missing blocking finalized accuracy"):
        _finalize_accuracy_comparisons(root, summary)


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_finalized_deferred_accuracy_metrics_reject_invalid_scores(
    tmp_path, score
):
    root = tmp_path / "model"
    _write(
        root / "cases/suite/run/metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "vision_score",
                    "score": score,
                    "accuracy_eligible": True,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="score"):
        _finalized_deferred_accuracy_metrics(root, {"vision_score": 1})


def _fixture(tmp_path: Path, *, passed: bool = True) -> tuple[Path, dict, Path]:
    run_root = tmp_path / "pipeline-run"
    model_root = run_root / "models/generated/artifact/stage-run"
    case_dir = (
        model_root
        / "cases/generated/local/quality/quality/generated/iteration-001/case"
    )
    image = case_dir / "outputs/images/image.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"generated-image")
    digest = _sha256(image)
    manifest = case_dir / "deferred-image-artifacts.json"
    _write(
        manifest,
        {
            "schema_version": "1.0",
            "modality": "image",
            "sample_count": 1,
            "samples": [
                {
                    "sample_id": "sample-000",
                    "path": "outputs/images/image.png",
                    "sha256": digest,
                    "size_bytes": image.stat().st_size,
                    "reference": "green square",
                    "prompt": "green square",
                }
            ],
        },
    )
    image_relative = image.relative_to(model_root).as_posix()
    _write(
        case_dir / "outputs/images/images.json",
        {
            "images": [
                {
                    "path": image_relative,
                    "sha256": digest,
                    "size_bytes": image.stat().st_size,
                    "mime_type": "image/png",
                }
            ]
        },
    )
    evaluator = {
        "id": "vision",
        "kind": "vision_judge",
        "endpoint": "http://judge.invalid/v1/chat/completions",
        "protocol": "openai_chat",
        "model": "qwen-vl",
        "model_revision": "judge-revision-1",
        "blocking": True,
        "all_media": True,
    }
    request_path = case_dir / "metrics/deferred-evaluations.json"
    request = {
        "schema_version": "1.0",
        "status": "pending",
        "candidate_run_id": "stage-run",
        "run_instance_id": "quality.generated.001",
        "evaluators": [evaluator],
        "retained_artifact_manifests": [manifest.relative_to(model_root).as_posix()],
    }
    _write(request_path, request)
    _write(
        case_dir / "assertions/assertions.json",
        [
            {
                "name": "evaluator:vision",
                "passed": False,
                "blocking": True,
                "status": "deferred",
            }
        ],
    )
    _write(
        case_dir / "case.json",
        {
            "schema_version": "1.0",
            "run_instance_id": "quality.generated.001",
            "verdict": "passed",
            "failure_category": None,
        },
    )
    evaluation = {
        "id": "vision",
        "kind": "vision_judge",
        "blocking": True,
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "media_evaluations": [
            {
                "path": "outputs/images/image.png",
                "sha256": digest,
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "judge_model": "qwen-vl",
                "judge_model_revision": "judge-revision-1",
            }
        ],
    }
    result = {
        "schema_version": "1.0",
        "passed": passed,
        "report_only_failures": 0,
        "evaluations": [evaluation],
        "deferred_contract": {
            "schema_version": "1.0",
            "request": {
                "path": "metrics/deferred-evaluations.json",
                "sha256": _sha256(request_path),
            },
            "evaluators": [evaluator],
            "evaluator_sha256": _json_sha256([evaluator]),
            "retained_artifact_manifests": [
                {
                    "path": "deferred-image-artifacts.json",
                    "sha256": _sha256(manifest),
                }
            ],
            "judge_tag": "vision-final",
        },
    }
    _write(case_dir / "metrics/deferred-evaluations-vision-final.json", result)
    run_summary = {
        "schema_version": "1.0",
        "run_id": "stage-run",
        "model": "generated",
        "variant": "local",
        "level": "quality",
        "verdict": "planned",
        "failure": None,
        "suites": [
            {
                "suite_id": "quality",
                "verdict": "passed",
                "failure": None,
                "runs": [
                    {
                        "run_instance_id": "quality.generated.001",
                        "verdict": "passed",
                    }
                ],
            }
        ],
        "baseline": {"mode": "compare", "root": None},
        "baseline_updates": [],
        "judge_phase": {
            "mode": "deferred_candidate",
            "pending": True,
            "missing_artifact_judgements": 1,
        },
    }
    _write(model_root / "summary.json", run_summary)
    pipeline_summary = {
        "schema_version": "1.0",
        "command": "examples",
        "run_id": "pipeline-run",
        "verdict": "planned",
        "defer_judges": True,
        "models": [
            {
                "name": "generated",
                "stage": "model.generated.quality.fixture",
                "artifact_root": str(model_root),
                "summary": run_summary,
            }
        ],
        "stages": [
            {"name": "discovery", "verdict": "passed"},
            {"name": "model.generated.quality.fixture", "verdict": "planned"},
            {"name": "manual-review", "verdict": "planned"},
            {"name": "examples-summary", "verdict": "passed"},
        ],
    }
    return run_root, pipeline_summary, case_dir


def test_deferred_finalize_closes_case_review_and_model_reports(tmp_path: Path):
    run_root, summary, case_dir = _fixture(tmp_path)

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    assert finalized["verdict"] == "passed"
    model = finalized["models"][0]["summary"]
    assert model["verdict"] == "passed"
    assert model["judge_phase"]["pending"] is False
    assert model["manual_review"]["judge_counts"] == {
        "passed": 1,
        "failed": 0,
        "missing": 0,
    }
    evaluations = json.loads(
        (case_dir / "metrics/evaluations.json").read_text(encoding="utf-8")
    )
    assert evaluations["passed"] is True
    assert evaluations["evaluations"][0]["id"] == "vision"
    assertions = json.loads(
        (case_dir / "assertions/assertions.json").read_text(encoding="utf-8")
    )
    assert assertions == [
        {
            "blocking": True,
            "judge_status": "passed",
            "name": "evaluator:vision",
            "passed": True,
            "score": 1.0,
        }
    ]
    model_root = Path(finalized["models"][0]["artifact_root"])
    assert (model_root / "junit.xml").is_file()
    assert "Deferred judge phase" in (model_root / "summary.md").read_text()


@pytest.mark.parametrize("execution_failure", [False, True])
def test_deferred_finalize_recomputes_combined_accuracy_failure_only(tmp_path, execution_failure):
    run_root, summary, _ = _fixture(tmp_path)
    record = summary["models"][0]
    model = record["summary"]
    failure = ("accuracy comparison blocked: required baseline is missing; "
               "accuracy regression exceeded blocking threshold")
    if execution_failure:
        failure += "; candidate command failed"
    model.update(verdict="failed", failure=failure)
    _write(Path(record["artifact_root"]) / "summary.json", model)
    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])
    refreshed = finalized["models"][0]["summary"]
    assert refreshed["verdict"] == ("failed" if execution_failure else "passed")
    assert refreshed["failure"] == (failure if execution_failure else None)


def test_deferred_finalize_retries_a_case_committed_by_partial_attempt(
    tmp_path: Path,
):
    run_root, summary, case_dir = _fixture(tmp_path)
    model_root = Path(summary["models"][0]["artifact_root"])
    original = json.loads(json.dumps(summary["models"][0]["summary"]))

    first = _finalize_model(model_root, original, tags=["vision-final"])
    assert first["verdict"] == "passed"

    # Simulate a pipeline-level failure after this case was committed but
    # before the planned model summary was replaced.
    retry_summary = json.loads(json.dumps(summary["models"][0]["summary"]))
    retried = _finalize_model(model_root, retry_summary, tags=["vision-final"])

    assert retried["verdict"] == "passed"
    evaluations = json.loads(
        (case_dir / "metrics/evaluations.json").read_text(encoding="utf-8")
    )
    assert [item["id"] for item in evaluations["evaluations"]] == ["vision"]


def test_deferred_finalize_closes_pending_stage_after_sibling_failed(
    tmp_path: Path,
):
    run_root, summary, _case_dir = _fixture(tmp_path)
    failed_root = run_root / "models/generated/artifact/failed-stage-run"
    failed_summary = {
        "schema_version": "1.0",
        "run_id": "failed-stage-run",
        "model": "generated",
        "variant": "local",
        "level": "performance",
        "verdict": "failed",
        "failure": "four requests failed",
        "suites": [
            {
                "suite_id": "performance",
                "verdict": "failed",
                "runs": [
                    {
                        "run_instance_id": "performance.generated.001",
                        "verdict": "failed",
                    }
                ],
            }
        ],
        "judge_phase": {"mode": "deferred_candidate", "pending": False},
    }
    _write(failed_root / "summary.json", failed_summary)
    summary["verdict"] = "failed"
    summary["failure"] = "one or more model stages failed"
    summary["models"].insert(
        0,
        {
            "name": "generated",
            "stage": "model.generated.performance.fixture",
            "artifact_root": str(failed_root),
            "summary": failed_summary,
        },
    )
    summary["stages"].insert(
        1, {"name": "model.generated.performance.fixture", "verdict": "failed"}
    )

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    assert finalized["verdict"] == "failed"
    assert finalized["failure"] == "one or more model stages failed"
    assert next(stage for stage in finalized["stages"] if stage["name"] == "judge-finalize")["verdict"] == "passed"
    assert finalized["judge_finalize"] == {
        "schema_version": "1.0",
        "status": "passed",
        "judge_tags": ["vision-final"],
        "finalized_model_count": 1,
    }
    assert finalized["models"][0]["summary"] == failed_summary
    judged = finalized["models"][1]["summary"]
    assert judged["verdict"] == "passed"
    assert judged["judge_phase"] == {
        "mode": "deferred_finalize",
        "pending": False,
        "passed": True,
        "judge_tags": ["vision-final"],
        "evaluator_count": 1,
    }
    assert judged["manual_review"]["judge_counts"] == {
        "passed": 1,
        "failed": 0,
        "missing": 0,
    }


def test_deferred_finalize_closes_failed_stage_with_no_retained_request(
    tmp_path: Path,
):
    run_root, summary, _case_dir = _fixture(tmp_path)
    failed_root = run_root / "models/generated/artifact/failed-before-retain"
    failed_summary = {
        "schema_version": "1.0",
        "run_id": "failed-before-retain",
        "model": "generated",
        "variant": "local",
        "level": "quality",
        "verdict": "failed",
        "failure": "candidate command failed",
        "failure_category": "execution",
        "suites": [
            {
                "suite_id": "quality-failed",
                "verdict": "failed",
                "runs": [
                    {
                        "run_instance_id": "quality-failed.generated.001",
                        "verdict": "failed",
                        "failure": "candidate command failed",
                        "failure_category": "execution",
                    }
                ],
            }
        ],
        "judge_phase": {"mode": "deferred_candidate", "pending": True},
    }
    _write(failed_root / "summary.json", failed_summary)
    summary["verdict"] = "failed"
    summary["models"].insert(
        0,
        {
            "name": "generated",
            "stage": "model.generated.quality-failed.fixture",
            "artifact_root": str(failed_root),
            "summary": failed_summary,
        },
    )
    summary["stages"].insert(
        1, {"name": "model.generated.quality-failed.fixture", "verdict": "failed"}
    )

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    assert finalized["verdict"] == "failed"
    failed = finalized["models"][0]["summary"]
    assert failed["failure"] == "candidate command failed"
    assert failed["failure_category"] == "execution"
    assert failed["judge_phase"] == {
        "mode": "deferred_finalize",
        "pending": False,
        "passed": False,
        "judge_tags": ["vision-final"],
        "evaluator_count": 0,
        "skipped_reason": "candidate failed before retaining a deferred request",
    }
    assert finalized["models"][1]["summary"]["verdict"] == "passed"


def test_deferred_finalize_closes_judges_without_hiding_baseline_failure(
    tmp_path: Path,
):
    run_root, summary, _case_dir = _fixture(tmp_path)
    model = summary["models"][0]["summary"]
    model["verdict"] = "failed"
    model["failure"] = "accuracy baseline is missing"
    model["failure_category"] = "baseline"
    model["judge_phase"]["pending"] = False
    model["suites"][0]["verdict"] = "failed"
    model["suites"][0]["failure"] = "accuracy baseline is missing"
    _write(Path(summary["models"][0]["artifact_root"]) / "summary.json", model)
    summary["verdict"] = "failed"
    summary["stages"][1]["verdict"] = "failed"

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    judged = finalized["models"][0]["summary"]
    assert finalized["verdict"] == "failed"
    assert judged["verdict"] == "failed"
    assert judged["failure"] == "accuracy baseline is missing"
    assert judged["failure_category"] == "baseline"
    assert judged["judge_phase"]["pending"] is False
    assert judged["judge_phase"]["passed"] is True
    assert judged["manual_review"]["judge_counts"] == {
        "passed": 1,
        "failed": 0,
        "missing": 0,
    }


def test_runner_marks_deferred_judges_pending_even_after_prior_gate_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest = Manifest.model_validate(
        {
            "name": "failed-before-judge",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "quality",
                    "trigger": "nightly",
                    "level": "quality",
                    "deployment": "local",
                    "runs": [{"id": "run", "command": "true"}],
                }
            ],
        }
    )
    runner = SuiteRunner(
        manifest,
        RunContext(
            "failed-before-judge-run",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
        defer_model_judges=True,
    )
    monkeypatch.setattr(
        runner_module,
        "write_manual_review",
        lambda _store: {
            "artifact_count": 1,
            "warmup_excluded_count": 0,
            "judge_counts": {"passed": 0, "failed": 0, "missing": 1},
            "manual_pending_count": 0,
        },
    )
    summary = {
        "verdict": "failed",
        "failure": "accuracy baseline is missing",
        "failure_category": "baseline",
        "suites": [],
    }

    runner._finalize_run_gates(summary, plan=None)

    assert summary["verdict"] == "failed"
    assert summary["failure"] == "accuracy baseline is missing"
    assert summary["judge_phase"]["pending"] is True


def test_deferred_finalize_preserves_failed_judge_as_red(tmp_path: Path):
    run_root, summary, case_dir = _fixture(tmp_path, passed=False)

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    assert finalized["verdict"] == "failed"
    assert finalized["judge_finalize"]["status"] == "failed"
    assert next(stage for stage in finalized["stages"] if stage["name"] == "judge-finalize")["verdict"] == "failed"
    model = finalized["models"][0]["summary"]
    assert model["verdict"] == "failed"
    assert model["manual_review"]["judge_counts"]["failed"] == 1
    assert (
        json.loads(
            (case_dir / "assertions/assertions.json").read_text(encoding="utf-8")
        )[0]["passed"]
        is False
    )
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    assert case["verdict"] == "failed"
    assert case["failure"] == "blocking deferred evaluator failed"
    assert case["failure_category"] == "assertion"

    case["verdict"] = "passed"
    _write(case_dir / "case.json", case)
    assert (
        synchronize_finalized_cases(finalized["models"][0]["artifact_root"], model) == 1
    )
    repaired = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    assert repaired["verdict"] == "failed"


def test_deferred_finalize_rejects_tampered_request_identity(tmp_path: Path):
    run_root, summary, case_dir = _fixture(tmp_path)
    request_path = case_dir / "metrics/deferred-evaluations.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["run_instance_id"] = "changed.001"
    _write(request_path, request)

    with pytest.raises(ValueError, match="request identity changed"):
        finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    assertions = json.loads(
        (case_dir / "assertions/assertions.json").read_text(encoding="utf-8")
    )
    assert assertions[0]["status"] == "deferred"


def test_deferred_finalize_rejects_self_consistent_but_changed_evaluator(
    tmp_path: Path,
):
    run_root, summary, case_dir = _fixture(tmp_path)
    result_path = case_dir / "metrics/deferred-evaluations-vision-final.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["deferred_contract"]["evaluators"][0]["all_media"] = False
    result["deferred_contract"]["evaluator_sha256"] = _json_sha256(
        result["deferred_contract"]["evaluators"]
    )
    _write(result_path, result)

    with pytest.raises(ValueError, match="changed all_media"):
        finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])


def test_deferred_finalize_captures_retained_baseline_only_after_judge_passes(
    tmp_path: Path,
):
    run_root, summary, _case_dir = _fixture(tmp_path)
    model_record = summary["models"][0]
    model_root = Path(model_record["artifact_root"])
    model_summary = model_record["summary"]
    baseline_root = tmp_path / "baselines"
    key = "generated--gpu--local--0123456789abcdef"
    regression = {
        "schema_version": "2.0",
        "scope": "run",
        "baseline_key": key,
        "capture": None,
        "status": "deferred_judge",
        "capture_skipped_reason": "pending judge",
    }
    model_summary["suites"][0]["performance_regression"] = regression
    payload = {
        "schema_version": "1.0",
        "status": "pending_judges",
        "run_id": "stage-run",
        "model": "generated",
        "baseline_git_sha": "a" * 40,
        "baseline_mode": "capture",
        "baseline_root": str(baseline_root),
        "audit_root": str(model_root / "baseline-audit"),
        "candidates": [
            {
                "kind": "performance",
                "key": key,
                "metrics": {"request_throughput_rps": 2.0},
                "dimensions": {
                    "model": "generated",
                    "platform": "gpu",
                    "topology": "local",
                    "kind": "performance",
                },
                "metadata": {},
                "metric_policies": {
                    "request_throughput_rps": {
                        "direction": "higher",
                        "required": True,
                        "statistic": "value",
                    }
                },
                "artifact_path": None,
            }
        ],
    }
    candidate_path = model_root / "deferred-baseline-candidates.json"
    _write(candidate_path, payload)
    model_summary["baseline"] = {
        "mode": "capture",
        "root": str(baseline_root),
        "deferred_candidates": candidate_path.name,
        "deferred_candidates_sha256": _sha256(candidate_path),
    }
    _write(model_root / "summary.json", model_summary)

    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])

    result = finalized["models"][0]["summary"]["suites"][0]["performance_regression"]
    assert result["status"] == "captured"
    assert Path(result["capture"]).is_file()
    assert list(baseline_root.glob("promoted/**/*.json")) == []


def test_runner_persists_unpublished_baseline_candidate_for_deferred_judge(
    tmp_path: Path,
):
    manifest = Manifest.model_validate(
        {
            "name": "deferred-baseline",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "target-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "nightly",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [{"id": "run", "command": "true"}],
                }
            ],
        }
    )
    runner = SuiteRunner(
        manifest,
        RunContext(
            "deferred-baseline-run",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "smoke",
        ),
        baseline_root=tmp_path / "baselines",
        baseline_mode="capture",
        defer_model_judges=True,
        git_sha="a" * 40,
    )
    result = {
        "baseline_key": "deferred--gpu--local--0123456789abcdef",
        "status": "pending_capture",
    }
    runner._pending_baseline_captures = [
        {
            "kind": "performance",
            "key": result["baseline_key"],
            "metrics": {"request_throughput_rps": 2.0},
            "dimensions": {
                "model": manifest.name,
                "platform": "gpu",
                "topology": "local",
                "kind": "performance",
            },
            "metadata": {},
            "metric_policies": {
                "request_throughput_rps": {
                    "direction": "higher",
                    "required": True,
                    "statistic": "value",
                }
            },
            "result": result,
        }
    ]
    summary = {
        "verdict": "planned",
        "suites": [
            {
                "verdict": "passed",
                "runs": [{"run_instance_id": "smoke.run.001", "verdict": "passed"}],
            }
        ],
        "cleanup": {"passed": True},
        "managed_redis": {"enabled": False, "status": "not_required"},
        "owned_shm": {"enabled": False, "status": "not_required"},
        "owned_ray_tmp": {"enabled": False, "status": "not_required"},
        "baseline": {"mode": "capture"},
        "judge_phase": {"mode": "deferred_candidate", "pending": True},
    }

    runner._finalize_baseline_captures(summary)

    candidate = runner.store.run_root / "deferred-baseline-candidates.json"
    assert candidate.is_file()
    assert _sha256(candidate) == summary["baseline"]["deferred_candidates_sha256"]
    assert result["status"] == "deferred_judge"
    assert list((tmp_path / "baselines").glob("captures/**/*.json")) == []


def test_already_finalized_pipeline_repairs_pending_accuracy_without_rerunning_judges(tmp_path):
    run_root, summary, case_dir = _fixture(tmp_path)
    judge_path = case_dir / "metrics/deferred-evaluations-vision-final.json"
    judge = json.loads(judge_path.read_text())
    judge["evaluations"][0]["accuracy_eligible"] = True
    _write(judge_path, judge)
    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])
    assert finalized["verdict"] == "passed"
    record = finalized["models"][0]
    root = Path(record["artifact_root"])
    baseline = tmp_path / "baseline.json"
    _write(baseline, {"baseline_key": "key", "metrics": {"vision": {"score": 1.0}}})
    record["summary"]["suites"][0]["accuracy_regression"] = {
        "status": "pending_deferred_accuracy", "baseline_key": "key", "baseline": str(baseline)}
    _write(root / "summary.json", record["summary"])
    _write(root / "plan.json", {"suites": [{"id": "quality", "runs": [{
        "run_id": "generated", "iteration": 1, "case_type": "accuracy",
        "assertions": {"evaluators": judge["deferred_contract"]["evaluators"]}}]}]})
    judge_bytes = judge_path.read_bytes()
    repaired = finalize_deferred_models(run_root, finalized, judge_tags=["vision-final"])
    assert repaired["verdict"] == "passed"
    result = repaired["models"][0]["summary"]["suites"][0]["accuracy_regression"]
    assert result["status"] == "compared"
    assert result["metrics"] == {"vision": {"score": 1.0, "count": 1}}
    assert judge_path.read_bytes() == judge_bytes
    assert not (root / "aggregate/quality/accuracy.json").exists()  # Legacy identity is unavailable.
    with pytest.raises(ValueError, match="pending judge stages"):
        finalize_deferred_models(run_root, repaired, judge_tags=["vision-final"])


@pytest.mark.parametrize("failure_category", ["execution", None])
def test_failed_accuracy_execution_does_not_abort_sibling_judges(tmp_path, failure_category):
    run_root, summary, case_dir = _fixture(tmp_path)
    record = summary["models"][0]
    root = Path(record["artifact_root"])
    record["summary"]["suites"].append({
        "suite_id": "broken", "verdict": "failed", "failure": "command failed",
        "accuracy_regression": {"status": "pending_deferred_accuracy"},
        "runs": [{"run_id": "missing", "iteration": 1,
                  "run_instance_id": "broken.missing.001", "verdict": "failed",
                  "failure_category": failure_category}],
    })
    _write(root / "summary.json", record["summary"])
    _write(root / "plan.json", {"suites": [{"id": "broken", "runs": [{
        "run_id": "missing", "iteration": 1, "case_type": "accuracy"}]}]})
    if failure_category is None:
        # An absent evaluation without a recorded execution failure still
        # fails closed; missing evidence must never become a successful gate.
        with pytest.raises(ValueError, match="exactly one evaluation"):
            finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])
        return
    finalized = finalize_deferred_models(run_root, summary, judge_tags=["vision-final"])
    assert finalized["verdict"] == "failed"
    suites = finalized["models"][0]["summary"]["suites"]
    assert suites[0]["verdict"] == "passed"
    assert suites[1]["verdict"] == "failed"
    assert suites[1]["failure"] == "command failed"
    assert suites[1]["accuracy_regression"]["status"] == "execution_failed"
    assert suites[1]["accuracy_regression"]["metrics"] == {}
    assert (case_dir / "metrics/evaluations.json").is_file()


def test_deferred_optional_metric_retry_preserves_candidate_receipt(tmp_path, monkeypatch):
    from omni_flow.ci import baseline as baseline_module
    from omni_flow.ci.deferred_finalize import _finalize_model_baselines

    model_root = tmp_path / "model"
    candidate_path = model_root / "deferred-baseline-candidates.json"
    key = "deferred-optional"
    payload = {
        "status": "pending_judges", "run_id": "run", "baseline_mode": "update",
        "baseline_root": str(tmp_path / "baselines"),
        "audit_root": str(tmp_path / "audit"), "baseline_git_sha": "a" * 40,
        "candidates": [{
            "kind": "performance", "key": key,
            "metrics": {"wall_ms": 10.0}, "dimensions": {"model": "fixture"},
            "metadata": {}, "metric_policies": {
                "wall_ms": {"direction": "lower", "required": True, "statistic": "value"},
                "output_tokens": {"direction": "higher", "required": False, "statistic": "value"},
            },
        }],
    }
    _write(candidate_path, payload)
    before = candidate_path.read_bytes()
    summary = {
        "run_id": "run", "baseline": {
            "deferred_candidates": candidate_path.name,
            "deferred_candidates_sha256": _sha256(candidate_path),
        },
        "suites": [{"performance_regression": {
            "baseline_key": key, "status": "deferred_judge",
        }}],
    }
    # Reproduce an interrupted pre-fix finalization, then retry the same receipt.
    original = baseline_module.validate_promotion_metrics
    def old_validation(metrics, policies):
        return original(metrics, payload["candidates"][0]["metric_policies"])
    with monkeypatch.context() as patch:
        patch.setattr(baseline_module, "validate_promotion_metrics", old_validation)
        with pytest.raises(ValueError, match="missing declared blocking metric: output_tokens"):
            _finalize_model_baselines(model_root, summary)
    _finalize_model_baselines(model_root, summary)
    assert candidate_path.read_bytes() == before
    assert summary["baseline"]["deferred_finalize_status"] == "prepared"
    update = summary["baseline_updates"][0]
    captured = json.loads(Path(update["candidate"]).read_text())
    assert captured["git_sha"] == payload["baseline_git_sha"]
    assert set(captured["metric_policies"]) == {"wall_ms"}
    assert update["would_update"] is True
    assert not list((tmp_path / "baselines").glob("promoted/**/*.json"))


def _candidate_failure_fixture(tmp_path):
    root, summary, case = _fixture(tmp_path)
    candidate = summary["models"][0]["summary"]
    candidate["verdict"] = "failed"
    candidate["failure"] = "cancel cycle 95 failed"
    candidate["failure_category"] = "execution"
    candidate["suites"].append({"suite_id": "cancel", "verdict": "failed",
                                "failure": "cancel cycle 95 failed", "runs": []})
    _write(Path(summary["models"][0]["artifact_root"]) / "summary.json", candidate)
    summary["verdict"] = "failed"
    summary["failure"] = "cancel cycle 95 failed"
    return root, summary, case


@pytest.mark.parametrize("rebuild", ["repair", "recover"])
def test_candidate_failure_and_successful_judge_survive_report_rebuild(tmp_path, monkeypatch, rebuild):
    from omni_flow.ci import pipeline
    root, summary, _case = _candidate_failure_fixture(tmp_path)
    finalized = finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    assert finalized["verdict"] == "failed"
    assert finalized["failure"] == "cancel cycle 95 failed"
    assert finalized["judge_finalize"]["status"] == "passed"
    finalized["fingerprint"] = "fixture"
    _write(root / "summary.json", finalized)
    _write(root / "checkpoint.json", {"fingerprint": "fixture"})
    monkeypatch.setattr(pipeline, "_finish", lambda _root, result, _started: result)
    monkeypatch.setattr(pipeline, "_ensure_pipeline_manual_review", lambda *_: None)
    monkeypatch.setattr(pipeline, "_ensure_examples_report", lambda *_: None)
    result = (pipeline.repair_finalized_pipeline_reports(root) if rebuild == "repair"
              else pipeline.recover_deferred_pipeline_reports(root, judge_tags=["vision-final"]))
    assert result["verdict"] == "failed"
    assert result["failure"] == "cancel cycle 95 failed"
    assert result["judge_finalize"]["status"] == "passed"
    assert next(stage for stage in result["stages"] if stage["name"] == "judge-finalize")["verdict"] == "passed"
    assert result["models"][0]["summary"]["suites"][1]["verdict"] == "failed"


def test_missing_judge_result_does_not_close_candidate_failure_as_success(tmp_path):
    root, summary, case = _candidate_failure_fixture(tmp_path)
    (case / "metrics/deferred-evaluations-vision-final.json").unlink()
    with pytest.raises(ValueError, match="missing evaluators"):
        finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    assert summary["verdict"] == "failed"
    assert summary["failure"] == "cancel cycle 95 failed"
    assert summary["models"][0]["summary"]["judge_phase"]["pending"] is True


@pytest.mark.parametrize("phase", [
    {}, {"mode": "deferred_finalize", "pending": True, "passed": True, "evaluator_count": 1},
    {"mode": "deferred_finalize", "pending": False, "evaluator_count": 1},
    {"mode": "deferred_finalize", "pending": False, "passed": False, "evaluator_count": 1},
    {"mode": "deferred_finalize", "pending": False, "passed": True, "evaluator_count": 0},
    {"mode": "unknown", "pending": False, "passed": True, "evaluator_count": 1},
    {"mode": "deferred_finalize", "pending": False, "passed": True, "evaluator_count": 1,
     "missing_artifact_judgements": 1},
])
def test_judge_outcome_rejects_absent_pending_or_unproven_phase(tmp_path, phase):
    from omni_flow.ci.deferred_finalize import synchronize_deferred_judge_outcome
    root, summary, _case = _fixture(tmp_path)
    summary["models"][0]["summary"]["judge_phase"] = phase
    summary["verdict"] = "passed"
    summary["judge_finalize"] = {"status": "passed"}
    synchronize_deferred_judge_outcome(summary)
    assert summary["verdict"] == "failed"
    assert summary["judge_finalize"]["status"] == "failed"
    assert summary["stages"][-1] == {"name": "judge-finalize", "verdict": "failed"}


def test_framework_failure_is_not_cleared_by_successful_judges(tmp_path):
    root, summary, _case = _fixture(tmp_path)
    summary["verdict"] = "failed"
    summary["failure"] = "initialization metadata failed"
    summary["stages"].append({"name": "initialization", "verdict": "failed"})
    finalized = finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    assert finalized["verdict"] == "failed"
    assert finalized["failure"] == "initialization metadata failed"
    assert finalized["judge_finalize"]["status"] == "passed"


@pytest.mark.parametrize("rebuild", ["repair", "recover"])
@pytest.mark.parametrize("framework_stage,failure", [
    ("initialization", "initialization failed"),
    ("managed-judges", "managed-judges failed"),
    ("managed-judges", None),
    (None, "one or more deferred judge stages failed"),
])
def test_report_rebuild_preserves_framework_failure_but_drops_stale_derived_failure(
    tmp_path, monkeypatch, rebuild, framework_stage, failure
):
    from omni_flow.ci import pipeline
    root, summary, _case = _fixture(tmp_path)
    finalized = finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    assert finalized["models"][0]["summary"]["verdict"] == "passed"
    finalized["verdict"] = "failed"
    finalized["failure"] = failure
    finalized["judge_finalize"]["status"] = "failed"
    for stage in finalized["stages"]:
        if stage["name"] == "judge-finalize":
            stage["verdict"] = "failed"
    finalized["stages"].extend([
        {"name": "manual-review", "verdict": "failed"},
        {"name": "examples-summary", "verdict": "failed"},
    ])
    if framework_stage:
        finalized["stages"].append({"name": framework_stage, "verdict": "failed"})
    finalized["fingerprint"] = "fixture"
    _write(root / "summary.json", finalized)
    _write(root / "checkpoint.json", {"fingerprint": "fixture"})
    monkeypatch.setattr(pipeline, "_finish", lambda _root, result, _started: result)
    monkeypatch.setattr(pipeline, "_ensure_pipeline_manual_review", lambda *_: None)
    monkeypatch.setattr(pipeline, "_ensure_examples_report", lambda *_: None)
    result = (pipeline.repair_finalized_pipeline_reports(root) if rebuild == "repair"
              else pipeline.recover_deferred_pipeline_reports(root, judge_tags=["vision-final"]))
    assert result["verdict"] == ("failed" if framework_stage else "passed")
    assert result["failure"] == ((failure or "one or more pipeline stages failed")
                                 if framework_stage else None)
    assert result["judge_finalize"]["status"] == "passed"
    assert next(stage for stage in result["stages"] if stage["name"] == "judge-finalize")["verdict"] == "passed"
    if framework_stage:
        assert next(stage for stage in result["stages"] if stage["name"] == framework_stage)["verdict"] == "failed"


@pytest.mark.parametrize("evidence,failure,category", [
    ({"cleanup": {"passed": False, "error": "candidate cleanup failed"}}, "candidate cleanup failed", None),
    ({"managed_redis": {"enabled": True, "status": "cleanup_failed"}}, "managed Redis cleanup failed", None),
    ({"owned_shm": {"enabled": True, "status": "cleanup_failed"}}, "owned shared-memory cleanup failed", None),
    ({"owned_ray_tmp": {"enabled": True, "status": "cleanup_failed"}}, "owned Ray cleanup failed", None),
    ({"aggregate_error": "aggregation failed"}, None, None),
    ({"accuracy_consistency": [{"status": "failed"}]}, "accuracy consistency failed", "assertion"),
    ({"manual_review": {"error": "inventory failed"}}, "manual inventory failed", "artifact"),
    ({}, "baseline capture failed", "artifact"),
])
def test_model_wide_failure_survives_judges_review_and_cannot_finalize_baselines(
    tmp_path, monkeypatch, evidence, failure, category
):
    from omni_flow.ci import deferred_finalize, pipeline
    root, summary, _case = _fixture(tmp_path)
    record = summary["models"][0]
    record["suite"] = "quality"  # Exercise a successful suite projected from a failed model.
    candidate = record["summary"]
    candidate.update(evidence)
    candidate.update(verdict="failed", failure=failure, failure_category=category)
    candidate["baseline"]["mode"] = "capture"
    _write(Path(record["artifact_root"]) / "summary.json", candidate)
    baseline_calls = []
    monkeypatch.setattr(deferred_finalize, "_finalize_model_baselines",
                        lambda *_: baseline_calls.append(True))
    finalized = finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    model = finalized["models"][0]["summary"]
    assert model["verdict"] == finalized["verdict"] == "failed"
    assert finalized["judge_finalize"]["status"] == "passed"
    assert next(stage for stage in finalized["stages"] if stage["name"] == record["stage"])["verdict"] == "failed"
    assert pipeline._model_stage_verdict(finalized["models"][0]) == "failed"
    assert baseline_calls == []
    if failure is not None:
        assert model["failure"] == failure
    assert model["failure_category"] == category
    refreshed = deferred_finalize.refresh_finalized_model_review(record["artifact_root"], model)
    assert refreshed["verdict"] == "failed"
    if failure is not None:
        assert refreshed["failure"] == failure


@pytest.mark.parametrize("old_judge_failure", [
    None, "blocking deferred evaluator failed",
    "generated media judge gate failed: 1 failed, 0 missing",
    "generated media review did not close every judge",
])
def test_authenticated_judges_clear_only_resolved_judge_placeholder_failures(
    tmp_path, monkeypatch, old_judge_failure
):
    from omni_flow.ci import deferred_finalize
    root, summary, _case = _fixture(tmp_path)
    candidate = summary["models"][0]["summary"]
    candidate.update(verdict="failed" if old_judge_failure else "planned",
                     failure=old_judge_failure,
                     failure_category="assertion" if old_judge_failure else None)
    candidate["baseline"]["mode"] = "capture"
    _write(Path(summary["models"][0]["artifact_root"]) / "summary.json", candidate)
    baseline_calls = []
    monkeypatch.setattr(deferred_finalize, "_finalize_model_baselines",
                        lambda *_: baseline_calls.append(True))
    finalized = finalize_deferred_models(root, summary, judge_tags=["vision-final"])
    assert finalized["verdict"] == "passed"
    assert finalized["models"][0]["summary"]["failure"] is None
    assert finalized["judge_finalize"]["status"] == "passed"
    assert baseline_calls == [True]
