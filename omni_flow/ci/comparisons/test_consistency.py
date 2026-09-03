from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from omni_flow.ci.comparisons.consistency import evaluate_accuracy_consistency
from omni_flow.ci.manifest import AccuracyConsistencySpec, Manifest
from omni_flow.ci.pipeline import _ensure_pipeline_accuracy_consistency
from omni_flow.ci.runner import SuiteRunner


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _rows(*, changed: bool = False) -> list[dict]:
    return [
        {
            "sample_id": str(index),
            "reference": str(index),
            "parsed_prediction": str(index + (1 if changed and index == 3 else 0)),
            "correct": not (changed and index == 3),
        }
        for index in range(5)
    ]


def test_accuracy_consistency_requires_exact_per_sample_agreement(tmp_path: Path):
    first = tmp_path / "single.jsonl"
    second = tmp_path / "pd.jsonl"
    _write(first, _rows())
    _write(second, _rows())
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
        minimum_samples=5,
    )

    report = evaluate_accuracy_consistency(
        spec,
        {"single/gsm8k": first, "pd/gsm8k": second},
    )

    assert report["passed"] is True
    assert report["disagreement_count"] == 0
    assert report["sample_count"] == 5


def test_accuracy_consistency_reports_topology_disagreement(tmp_path: Path):
    first = tmp_path / "single.jsonl"
    second = tmp_path / "pd.jsonl"
    _write(first, _rows())
    _write(second, _rows(changed=True))
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
        minimum_samples=5,
    )

    report = evaluate_accuracy_consistency(
        spec,
        {"single/gsm8k": first, "pd/gsm8k": second},
    )

    assert report["passed"] is False
    assert report["disagreement_count"] == 1
    assert report["comparisons"][0]["disagreements"][0]["sample_id"] == "3"


def test_accuracy_consistency_can_gate_score_spread_without_hiding_answers(
    tmp_path: Path,
):
    first = tmp_path / "single.jsonl"
    second = tmp_path / "pd.jsonl"
    anchor = _rows()
    candidate = _rows()
    candidate[1]["parsed_prediction"] = "different-but-still-correct"
    _write(first, anchor)
    _write(second, candidate)
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
        minimum_samples=5,
        comparison_mode="aggregate_score",
        aggregate_score_field="correct",
        max_score_spread=0.05,
    )

    report = evaluate_accuracy_consistency(
        spec,
        {"single/gsm8k": first, "pd/gsm8k": second},
    )

    assert report["passed"] is True
    assert report["disagreement_count"] == 1
    assert report["run_scores"] == {"single/gsm8k": 1.0, "pd/gsm8k": 1.0}
    assert report["score_spread"] == 0.0
    assert report["comparisons"][0]["per_sample_passed"] is False


def test_manifest_rejects_consistency_reference_to_non_accuracy_run():
    with pytest.raises(ValueError, match="requires accuracy runs"):
        Manifest.model_validate(
            {
                "name": "fixture",
                "deployments": {
                    "local": {
                        "nodes": [
                            {
                                "id": "service",
                                "start": "true",
                                "resources": {
                                    "accelerator_type": "cpu",
                                    "accelerator_count": 0,
                                },
                            }
                        ],
                    },
                },
                "accuracy_consistency": [
                    {
                        "id": "same",
                        "runs": ["one/a", "two/b"],
                        "result_path": "outputs/results.jsonl",
                    }
                ],
                "suites": [
                    {
                        "id": "one",
                        "trigger": "merge",
                        "level": "smoke",
                        "deployment": "local",
                        "runs": [{"id": "a", "command": "true"}],
                    },
                    {
                        "id": "two",
                        "trigger": "merge",
                        "level": "smoke",
                        "deployment": "local",
                        "runs": [{"id": "b", "command": "true"}],
                    },
                ],
            }
        )


def test_bootstrap_consistency_stops_after_each_suite_has_its_own_baseline():
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
    )
    runner = object.__new__(SuiteRunner)
    runner.manifest = SimpleNamespace(accuracy_consistency=[spec])

    report = runner._evaluate_accuracy_consistency_gates(
        {
            "verdict": "passed",
            "suites": [
                {
                    "suite_id": "pd",
                    "accuracy_regression": {"missing_baseline": False},
                }
            ],
        },
        [SimpleNamespace(suite_id="pd", run_id="gsm8k")],
    )

    assert report == [
        {
            "id": "gsm8k_topologies",
            "status": "not_required_separate_baselines",
            "passed": True,
            "runs": ["pd/gsm8k"],
        }
    ]


def test_pipeline_runner_defers_partial_bootstrap_consistency():
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
    )
    runner = object.__new__(SuiteRunner)
    runner.manifest = SimpleNamespace(accuracy_consistency=[spec])
    runner.defer_accuracy_consistency = True

    report = runner._evaluate_accuracy_consistency_gates(
        {
            "verdict": "passed",
            "suites": [
                {
                    "suite_id": "single",
                    "accuracy_regression": {"missing_baseline": True},
                }
            ],
        },
        [SimpleNamespace(suite_id="single", run_id="gsm8k")],
    )

    assert report == [
        {
            "id": "gsm8k_topologies",
            "status": "deferred_to_pipeline",
            "passed": True,
            "runs": ["single/gsm8k"],
            "missing_runs": ["pd/gsm8k"],
        }
    ]


@pytest.mark.parametrize("changed,expected", [(False, "passed"), (True, "failed")])
def test_pipeline_aggregates_accuracy_across_deployment_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool, expected: str
):
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
        minimum_samples=5,
    )
    monkeypatch.setattr(
        "omni_flow.ci.pipeline.load_manifest",
        lambda _path: SimpleNamespace(name="fixture", accuracy_consistency=[spec]),
    )
    models = []
    for suite_id, rows in (("single", _rows()), ("pd", _rows(changed=changed))):
        artifact_root = tmp_path / suite_id
        result = (
            artifact_root
            / "cases/fixture/gpu/quality"
            / suite_id
            / "gsm8k/iteration-001/case/outputs/gsm8k.jsonl"
        )
        result.parent.mkdir(parents=True)
        _write(result, rows)
        models.append(
            {
                "name": "fixture",
                "manifest": "fixture/ci/ci.yaml",
                "artifact_root": str(artifact_root),
                "summary": {
                    "accuracy_consistency": [
                        {
                            "id": spec.id,
                            "status": "deferred_to_pipeline",
                        }
                    ],
                    "suites": [
                        {
                            "suite_id": suite_id,
                            "runs": [{"run_id": "gsm8k"}],
                        }
                    ],
                },
            }
        )
    summary = {"models": models, "stages": [], "verdict": "passed"}

    reports = _ensure_pipeline_accuracy_consistency(tmp_path, tmp_path / "run", summary)

    assert reports[0]["status"] == expected
    assert summary["stages"] == [
        {
            "name": "accuracy-consistency",
            "verdict": expected,
            "checks": 1,
        }
    ]
    if changed:
        assert summary["verdict"] == "failed"
    else:
        assert reports[0]["disagreement_count"] == 0


def test_pipeline_compares_explicit_accuracy_suite_subset(tmp_path: Path, monkeypatch):
    spec = AccuracyConsistencySpec(
        id="gsm8k_topologies",
        runs=["single/gsm8k", "pd1/gsm8k", "pd2/gsm8k"],
        result_path="outputs/gsm8k.jsonl",
        minimum_samples=5,
    )
    monkeypatch.setattr(
        "omni_flow.ci.pipeline.load_manifest",
        lambda _path: SimpleNamespace(name="fixture", accuracy_consistency=[spec]),
    )
    models = []
    for suite_id in ("pd1", "pd2"):
        artifact_root = tmp_path / suite_id
        result = (
            artifact_root / "cases/fixture/gpu/quality" / suite_id
            / "gsm8k/iteration-001/case/outputs/gsm8k.jsonl"
        )
        result.parent.mkdir(parents=True)
        _write(result, _rows())
        models.append({
            "name": "fixture",
            "manifest": "fixture/ci/ci.yaml",
            "artifact_root": str(artifact_root),
            "summary": {
                "accuracy_consistency": [{
                    "id": spec.id, "status": "deferred_to_pipeline",
                }],
                "suites": [{
                    "suite_id": suite_id, "runs": [{"run_id": "gsm8k"}],
                }],
            },
        })
    summary = {
        "models": models,
        "stages": [],
        "verdict": "passed",
        "discovery": {"filters": {"suites": ["pd1", "pd2"]}},
    }

    reports = _ensure_pipeline_accuracy_consistency(tmp_path, tmp_path / "run", summary)

    assert reports[0]["status"] == "passed"
    assert reports[0]["partial_selection"] is True
    assert reports[0]["runs"] == ["pd1/gsm8k", "pd2/gsm8k"]
    assert summary["verdict"] == "passed"
