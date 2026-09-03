from __future__ import annotations

import json
import time
from pathlib import Path

from omni_flow.ci import pipeline
from omni_flow.ci.examples_report import (
    build_examples_report,
    persist_examples_report,
    render_examples_markdown,
    render_examples_terminal,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _stage(stage_id: str, name: str, suite: str) -> dict:
    return {
        "stage_id": stage_id,
        "name": name,
        "manifest": f"omni_flow/examples/{name}/ci/ci.yaml",
        "suite": suite,
        "level": "perf",
        "variant": "local",
        "deployment_strategy": "local",
        "trigger": "nightly",
        "execution_mode": "run",
        "execution_reason": None,
    }


def _case_root(model_root: Path, run_id: str) -> Path:
    return model_root / "cases/foo/local/perf/smoke" / run_id / "iteration-000/case"


def _complete_run(tmp_path: Path) -> tuple[Path, dict, Path]:
    run_root = tmp_path / "artifacts/examples-run"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    skipped = {
        **_stage("model.bar.smoke.bbb", "bar", "smoke"),
        "verdict": "skipped",
        "reason": "operator excluded this model",
        "skip_source": "cli",
    }
    _write_json(
        run_root / "checkpoint.json",
        {
            "fingerprint": "fingerprint",
            "invocation": {"preflight_only": False, "dry_run_models": False},
        },
    )

    model_root = run_root / "models/foo/foo-aaa/examples-run.foo-aaa"
    plan = {
        "model": "foo",
        "level": "perf",
        "suites": [
            {
                "id": "smoke",
                "runs": [
                    {
                        "run_id": "quality",
                        "iteration": 0,
                        "instance_id": "quality#000",
                        "dataset": None,
                        "case_type": "quality",
                        "synthetic": False,
                        "performance": None,
                        "assertions": {
                            "quality": [{"name": "clip"}],
                            "evaluators": [{"id": "vl-judge"}],
                        },
                    },
                    {
                        "run_id": "load",
                        "iteration": 0,
                        "instance_id": "load#000",
                        "dataset": "load-cases",
                        "case_type": "performance",
                        "synthetic": False,
                        "performance": {"metrics": {"ttft_ms": {}}},
                        "assertions": {"quality": [], "evaluators": []},
                    },
                ],
            }
        ],
    }
    _write_json(model_root / "plan.json", plan)

    quality_case = _case_root(model_root, "quality")
    quality_run = {
        "run_id": "quality",
        "iteration": 0,
        "run_instance_id": "quality#000",
        "verdict": "passed",
        "duration_ms": 25.0,
    }
    _write_json(quality_case / "case.json", {"schema_version": "1.0", **quality_run})
    _write_json(
        quality_case / "metrics/quality.json",
        {
            "schema_version": "1.0",
            "passed": True,
            "metrics": [
                {
                    "name": "clip",
                    "score": 0.91,
                    "threshold": 0.8,
                    "blocking": True,
                    "passed": True,
                }
            ],
        },
    )
    _write_json(
        quality_case / "metrics/evaluations.json",
        {
            "schema_version": "1.0",
            "passed": True,
            "evaluations": [
                {
                    "id": "vl-judge",
                    "kind": "vision_judge",
                    "score": 0.88,
                    "blocking": True,
                    "passed": True,
                }
            ],
        },
    )

    load_case = _case_root(model_root, "load")
    load_run = {
        "run_id": "load",
        "iteration": 0,
        "run_instance_id": "load#000",
        "dataset": "load-cases",
        "verdict": "passed",
        "duration_ms": 200.0,
    }
    _write_json(load_case / "case.json", {"schema_version": "1.0", **load_run})

    aggregate_path = model_root / "aggregate/smoke/performance.json"
    _write_json(
        aggregate_path,
        {
            "schema_version": "1.0",
            "metrics": {
                "ttft_ms": {
                    "count": 1,
                    "value": 12.5,
                    "mean": 12.5,
                    "p50": 12.5,
                    "p95": 12.5,
                    "p99": 12.5,
                    "unit": "ms",
                }
            },
        },
    )
    regression = {
        "schema_version": "2.0",
        "scope": "run",
        "run_id": "load",
        "aggregate": "aggregate/smoke/performance.json",
        "regressed": False,
        "blocking_regressed": False,
        "baseline_key": "baseline-key",
    }
    model_summary = {
        "schema_version": "1.0",
        "run_id": "examples-run.foo-aaa",
        "git_sha": "a" * 40,
        "model": "foo",
        "variant": "local",
        "level": "perf",
        "verdict": "passed",
        "suites": [
            {
                "suite_id": "smoke",
                "verdict": "passed",
                "failure": None,
                "performance_regression": regression,
                "runs": [quality_run, load_run],
            }
        ],
    }
    _write_json(model_root / "summary.json", model_summary)

    pipeline_summary = {
        "schema_version": "1.0",
        "run_id": "examples-run",
        "git_sha": "a" * 40,
        "command": "examples",
        "verdict": "passed",
        "stages": [],
        "discovery": {
            "manifest_count": 2,
            "stage_count": 2,
            "selection_mode": "explicit_filter",
            "filters": {},
            "discovered": [selected, skipped],
            "selected": [selected],
            "skipped": [skipped],
        },
        "models": [
            {
                "name": "foo",
                "manifest": selected["manifest"],
                "suite": "smoke",
                "stage": selected["stage_id"],
                "artifact_root": str(model_root),
                "summary": model_summary,
            }
        ],
    }
    return run_root, pipeline_summary, quality_case


def test_report_uses_actual_artifacts_and_preserves_execution_order(
    tmp_path: Path,
) -> None:
    run_root, summary, _quality_case = _complete_run(tmp_path)

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["counts"] == {
        "discovered_stage_count": 2,
        "selected_stage_count": 1,
        "skipped_stage_count": 1,
        "attempted_stage_count": 1,
        "executed_stage_count": 1,
        "unexecuted_stage_count": 0,
        "benchmark_count": 2,
        "unexecuted_benchmark_count": 0,
        "quality_score_count": 2,
        "performance_metric_count": 1,
    }


def test_deferred_judge_planned_stage_still_reports_executed_benchmarks(
    tmp_path: Path,
) -> None:
    run_root, summary, _quality_case = _complete_run(tmp_path)
    summary["verdict"] = "planned"
    summary["defer_judges"] = True
    summary["models"][0]["summary"]["verdict"] = "planned"
    model_root = Path(summary["models"][0]["artifact_root"])
    persisted = json.loads((model_root / "summary.json").read_text())
    persisted["verdict"] = "planned"
    _write_json(model_root / "summary.json", persisted)

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["counts"]["executed_stage_count"] == 1
    assert report["counts"]["benchmark_count"] == 2
    assert report["unexecuted_stages"] == []
    assert [item["run_instance_id"] for item in report["executed_benchmarks"]] == [
        "quality#000",
        "load#000",
    ]
    assert [item["execution_order"] for item in report["executed_benchmarks"]] == [1, 2]
    assert [
        (item["source"], item["metric"], item["score"])
        for item in report["quality_scores"]
    ] == [
        ("quality", "clip", 0.91),
        ("evaluator", "vl-judge", 0.88),
    ]
    assert report["performance_metrics"][0]["benchmark_orders"] == [2]
    assert report["performance_metrics"][0]["statistics"]["p95"] == 12.5
    assert report["skipped_stages"][0]["skip_source"] == "cli"


def test_persisted_markdown_and_terminal_show_all_requested_lists(
    tmp_path: Path,
) -> None:
    run_root, summary, _quality_case = _complete_run(tmp_path)
    report = persist_examples_report(run_root, build_examples_report(run_root, summary))

    stored = json.loads((run_root / "examples-summary.json").read_text())
    markdown = (run_root / "examples-summary.md").read_text()
    terminal = render_examples_terminal(report)

    assert stored["executed_benchmarks"][0]["run_instance_id"] == "quality#000"
    for heading in (
        "Actual benchmark execution",
        "Skipped stages",
        "Selected but not executed",
        "Quality scores",
        "Performance metrics",
    ):
        assert heading in markdown
    assert "[pipeline][examples][benchmark][1]" in terminal
    assert "[pipeline][examples][skipped]" in terminal
    assert "[pipeline][examples][quality]" in terminal
    assert "[pipeline][examples][performance]" in terminal
    assert render_examples_markdown(report) == markdown


def test_passed_benchmark_missing_declared_quality_artifact_fails_closed(
    tmp_path: Path,
) -> None:
    run_root, summary, quality_case = _complete_run(tmp_path)
    (quality_case / "metrics/quality.json").unlink()

    report = build_examples_report(run_root, summary)

    assert report["valid"] is False
    assert any("declares quality scores" in error for error in report["errors"])


def test_failed_pipeline_lists_selected_but_unexecuted_without_calling_it_skipped(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/failed"
    run_root.mkdir(parents=True)
    selected = [
        _stage("model.first.smoke.aaa", "first", "smoke"),
        _stage("model.second.smoke.bbb", "second", "smoke"),
    ]
    skipped = {
        **_stage("model.third.smoke.ccc", "third", "smoke"),
        "verdict": "skipped",
        "reason": "not selected by --model",
        "skip_source": "filter",
    }
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": False, "dry_run_models": False}},
    )
    summary = {
        "run_id": "failed",
        "git_sha": "b" * 40,
        "command": "examples",
        "verdict": "failed",
        "discovery": {
            "discovered": [*selected, skipped],
            "selected": selected,
            "skipped": [skipped],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert [item["name"] for item in report["unexecuted_stages"]] == ["first", "second"]
    assert [item["name"] for item in report["skipped_stages"]] == ["third"]
    assert report["executed_benchmarks"] == []


def test_passed_pipeline_with_missing_selected_execution_is_invalid(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/missing"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": False, "dry_run_models": False}},
    )
    summary = {
        "run_id": "missing",
        "git_sha": "c" * 40,
        "command": "examples",
        "verdict": "passed",
        "discovery": {
            "discovered": [selected],
            "selected": [selected],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is False
    assert report["unexecuted_stages"][0]["status"] == "unexecuted"
    assert any("did not execute selected stage" in error for error in report["errors"])


def test_preselection_failure_warns_for_unaccounted_discovery(tmp_path: Path) -> None:
    run_root = tmp_path / "artifacts/preselection-failure"
    run_root.mkdir(parents=True)
    discovered = _stage("model.foo.smoke.aaa", "foo", "smoke")
    summary = {
        "run_id": "preselection-failure",
        "git_sha": "e" * 40,
        "command": "examples",
        "verdict": "failed",
        "discovery": {
            "selection_mode": "pending",
            "discovered": [discovered],
            "selected": [],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["errors"] == []
    assert any("discovery accounting mismatch" in item for item in report["warnings"])


def test_passed_pipeline_fails_closed_for_unaccounted_discovery(tmp_path: Path) -> None:
    run_root = tmp_path / "artifacts/unaccounted-pass"
    run_root.mkdir(parents=True)
    discovered = _stage("model.foo.smoke.aaa", "foo", "smoke")
    summary = {
        "run_id": "unaccounted-pass",
        "git_sha": "f" * 40,
        "command": "examples",
        "verdict": "passed",
        "discovery": {
            "selection_mode": "pending",
            "discovered": [discovered],
            "selected": [],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is False
    assert any("discovery accounting mismatch" in item for item in report["errors"])


def test_preflight_only_pass_can_report_intentional_non_execution(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/preflight"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": True, "dry_run_models": False}},
    )
    summary = {
        "run_id": "preflight",
        "git_sha": "d" * 40,
        "command": "examples",
        "verdict": "passed",
        "discovery": {
            "discovered": [selected],
            "selected": [selected],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["unexecuted_stages"][0]["not_executed_reason"] == (
        "pipeline was invoked with --preflight-only"
    )


def test_preflight_only_takes_precedence_over_model_dry_run(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/preflight-dry-run"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": True, "dry_run_models": True}},
    )
    summary = {
        "run_id": "preflight-dry-run",
        "git_sha": "e" * 40,
        "command": "examples",
        "verdict": "passed",
        "discovery": {
            "discovered": [selected],
            "selected": [selected],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["unexecuted_stages"][0]["not_executed_reason"] == (
        "pipeline was invoked with --preflight-only"
    )


def test_failed_dry_run_before_model_execution_preserves_root_failure(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/dry-run-preflight-failure"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": False, "dry_run_models": True}},
    )
    summary = {
        "run_id": "dry-run-preflight-failure",
        "git_sha": "e" * 40,
        "command": "examples",
        "verdict": "failed",
        "failure": "preflight failed",
        "discovery": {
            "discovered": [selected],
            "selected": [selected],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is True
    assert report["errors"] == []
    assert report["unexecuted_stages"][0]["not_executed_reason"] == (
        "pipeline stopped before this selected stage executed"
    )


def test_successful_dry_run_still_requires_every_planned_model_record(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "artifacts/dry-run-missing-record"
    run_root.mkdir(parents=True)
    selected = _stage("model.foo.smoke.aaa", "foo", "smoke")
    _write_json(
        run_root / "checkpoint.json",
        {"invocation": {"preflight_only": False, "dry_run_models": True}},
    )
    summary = {
        "run_id": "dry-run-missing-record",
        "git_sha": "e" * 40,
        "command": "examples",
        "verdict": "planned",
        "discovery": {
            "discovered": [selected],
            "selected": [selected],
            "skipped": [],
        },
        "models": [],
    }

    report = build_examples_report(run_root, summary)

    assert report["valid"] is False
    assert "dry-run model selection is missing planned stage records" in report["errors"]


def test_pipeline_finish_embeds_report_updates_progress_and_prints_terminal_lists(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    run_root, summary, _quality_case = _complete_run(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "_ensure_pipeline_manual_review",
        lambda _root, value: value.setdefault("manual_review", None),
    )

    result = pipeline._finish(run_root, summary, time.time())

    assert result == 0
    stored = json.loads((run_root / "summary.json").read_text())
    progress = json.loads((run_root / "progress.json").read_text())
    markdown = (run_root / "summary.md").read_text()
    terminal = capsys.readouterr().out
    assert stored["examples_report"]["counts"]["benchmark_count"] == 2
    assert stored["stages"][-1]["name"] == "examples-summary"
    assert progress["examples"]["counts"]["quality_score_count"] == 2
    assert progress["current_index"] == 1
    assert progress["total"] == 1
    assert "## Examples execution summary" in markdown
    assert "[pipeline][examples][benchmark][1]" in terminal
    assert '"examples_counts"' in terminal


def test_pipeline_finish_fails_closed_when_required_metric_artifact_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_root, summary, quality_case = _complete_run(tmp_path)
    (quality_case / "metrics/quality.json").unlink()
    monkeypatch.setattr(
        pipeline,
        "_ensure_pipeline_manual_review",
        lambda _root, value: value.setdefault("manual_review", None),
    )

    result = pipeline._finish(run_root, summary, time.time())

    stored = json.loads((run_root / "summary.json").read_text())
    assert result == 1
    assert stored["verdict"] == "failed"
    assert stored["examples_report"]["valid"] is False
    assert stored["stages"][-1]["verdict"] == "failed"
    assert "examples summary failed closed" in stored["failure"]
