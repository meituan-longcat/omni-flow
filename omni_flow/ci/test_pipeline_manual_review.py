from __future__ import annotations

import json
from pathlib import Path

from omni_flow.ci.pipeline import _ensure_pipeline_manual_review


def _stage_review(
    path: Path,
    *,
    model: str,
    run_id: str,
    digest: str,
    judge_status: str = "passed",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model": model,
                "run_id": run_id,
                "artifact_count": 1,
                "warmup_excluded_count": 2,
                "judge_counts": {"passed": 1, "failed": 0, "missing": 0},
                "manual_pending_count": 1,
                "artifacts": [
                    {
                        "case": {
                            "suite_id": "quality",
                            "run_id": "generated",
                            "case_path": "cases/quality/generated",
                        },
                        "path": "outputs/image.png",
                        "sha256": digest,
                        "modality": "image",
                        "judge_status": judge_status,
                        "manual_status": "pending",
                        "judges": [{"passed": True, "blocking": True}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _summary(*artifact_roots: Path | None) -> dict:
    return {
        "command": "examples",
        "verdict": "passed",
        "stages": [],
        "models": [
            {"artifact_root": str(path) if path is not None else None}
            for path in artifact_roots
        ],
    }


def test_pipeline_merges_all_stage_reviews_into_one_human_checklist(tmp_path: Path):
    first = tmp_path / "models/alpha/run"
    second = tmp_path / "models/beta/run"
    _stage_review(
        first / "manual-review.json", model="alpha", run_id="a", digest="a" * 64
    )
    _stage_review(
        second / "manual-review.json", model="beta", run_id="b", digest="b" * 64
    )
    summary = _summary(first, None, second)

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "passed"
    assert report["source_review_count"] == 2
    assert report["artifact_count"] == 2
    assert report["manual_pending_count"] == 2
    assert report["warmup_excluded_count"] == 4
    assert (tmp_path / "manual-review.md").is_file()
    merged = json.loads((tmp_path / "manual-review.json").read_text(encoding="utf-8"))
    assert [item["model"] for item in merged["artifacts"]] == ["alpha", "beta"]
    assert summary["stages"] == [
        {"name": "manual-review", "verdict": "passed", "artifacts": 2, "pending": 2}
    ]


def test_pipeline_manual_review_fails_closed_when_stage_inventory_is_missing(
    tmp_path: Path,
):
    missing = tmp_path / "models/missing/run"
    summary = _summary(missing)

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "failed"
    assert summary["verdict"] == "failed"
    assert summary["stages"][0]["verdict"] == "failed"
    assert "missing manual-review artifacts" in summary["failure"]
    assert json.loads((tmp_path / "manual-review.json").read_text())["artifacts"] == []


def test_pipeline_manual_review_blocks_failed_judge_before_baseline_finalize(
    tmp_path: Path,
):
    stage = tmp_path / "models/generated/run"
    _stage_review(
        stage / "manual-review.json",
        model="generated",
        run_id="generated-run",
        digest="c" * 64,
        judge_status="failed",
    )
    summary = _summary(stage)

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "failed"
    assert report["judge_counts"] == {"passed": 0, "failed": 1, "missing": 0}
    assert summary["verdict"] == "failed"
    assert "failed, missing, or invalid blocking judge" in summary["failure"]
    assert (
        json.loads((tmp_path / "manual-review.json").read_text())["artifact_count"] == 1
    )


def test_pipeline_manual_review_allows_only_missing_judges_in_deferred_phase(
    tmp_path: Path,
):
    stage = tmp_path / "models/generated/run"
    _stage_review(
        stage / "manual-review.json",
        model="generated",
        run_id="candidate-run",
        digest="e" * 64,
        judge_status="missing",
    )
    summary = _summary(stage)
    summary["defer_judges"] = True

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "planned"
    assert report["judge_counts"] == {"passed": 0, "failed": 0, "missing": 1}
    assert summary["verdict"] == "passed"
    assert summary["stages"][0]["verdict"] == "planned"


def test_pipeline_manual_review_rejects_uncategorized_judge_status(tmp_path: Path):
    stage = tmp_path / "models/generated/run"
    _stage_review(
        stage / "manual-review.json",
        model="generated",
        run_id="generated-run",
        digest="d" * 64,
        judge_status="unknown",
    )
    summary = _summary(stage)

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "failed"
    assert report["artifact_count"] == 1
    assert sum(report["judge_counts"].values()) == 0


def test_pipeline_manual_review_writes_empty_list_before_any_model_runs(tmp_path: Path):
    summary = _summary()

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "passed"
    assert report["source_review_count"] == 0
    assert report["artifact_count"] == 0
    assert json.loads((tmp_path / "manual-review.json").read_text())["artifacts"] == []


def test_pipeline_manual_review_writes_failure_list_for_malformed_source(
    tmp_path: Path,
):
    stage = tmp_path / "models/corrupt/run"
    stage.mkdir(parents=True)
    (stage / "manual-review.json").write_text("not-json", encoding="utf-8")
    summary = _summary(stage)

    report = _ensure_pipeline_manual_review(tmp_path, summary)

    assert report["verdict"] == "failed"
    inventory = json.loads((tmp_path / "manual-review.json").read_text())
    assert inventory["verdict"] == "failed"
    assert inventory["artifacts"] == []
    assert inventory["errors"]
    assert (
        str((stage / "manual-review.json").resolve())
        in inventory["expected_source_reviews"]
    )
    assert "FAILED" in (tmp_path / "manual-review.md").read_text()
