from __future__ import annotations

import json

import pytest

from omni_flow.examples.benchmark.warmup_merge import main, merge


def test_merge_keeps_measured_metrics_and_attaches_excluded_warmup():
    result = merge(
        {"summary": {"success_count": 2, "failure_count": 0}},
        {"summary": {"request_throughput_rps": 7.5}},
        success_path="summary.success_count",
        failure_path="summary.failure_count",
        minimum_successes=2,
    )
    assert result["summary"]["request_throughput_rps"] == 7.5
    assert result["warmup_success_count"] == 2
    assert result["warmup_failure_count"] == 0
    assert result["measurement_policy"]["warmup_excluded_from_samples"] is True


def test_cli_fails_closed_without_minimum_warmup(tmp_path):
    warmup = tmp_path / "warmup.json"
    measured = tmp_path / "measured.json"
    output = tmp_path / "output.json"
    warmup.write_text(json.dumps({
        "summary": {"success_count": 0, "failure_count": 0},
    }))
    measured.write_text(json.dumps({"summary": {"rps": 1}}))
    assert main([
        "--warmup", str(warmup),
        "--measured", str(measured),
        "--output", str(output),
    ]) == 1
    assert not output.exists()


def test_distribution_coverage_audit_requires_every_successful_request():
    result = merge(
        {"summary": {"success_count": 2, "failure_count": 0}},
        {"summary": {
            "success_count": 3,
            "tpot_ms": {"count": 3, "min": 1.25, "p50": 2.0},
        }},
        success_path="summary.success_count",
        failure_path="summary.failure_count",
        minimum_successes=2,
        distribution_coverage=[
            "tpot:summary.tpot_ms:summary.success_count",
        ],
    )

    assert result["distribution_coverage"]["tpot"] == {
        "distribution_path": "summary.tpot_ms",
        "expected_count_path": "summary.success_count",
        "observed_count": 3,
        "expected_count": 3,
        "missing_count": 0,
        "minimum": 1.25,
        "minimum_is_positive": True,
        "complete": True,
    }


@pytest.mark.parametrize(
    ("distribution", "expected"),
    [
        ({"count": 2, "min": 1.0}, 3),
        ({"count": 0, "min": 0.0}, 3),
        ({"count": 3, "min": 0.0}, 3),
        ({"count": 0, "min": None}, 0),
    ],
)
def test_distribution_coverage_rejects_partial_empty_or_zero_tpot(
    distribution,
    expected,
):
    with pytest.raises(ValueError, match="distribution coverage failed"):
        merge(
            {"summary": {"success_count": 2, "failure_count": 0}},
            {"summary": {
                "success_count": expected,
                "tpot_ms": distribution,
            }},
            success_path="summary.success_count",
            failure_path="summary.failure_count",
            minimum_successes=2,
            distribution_coverage=[
                "summary.tpot_ms:summary.success_count",
            ],
        )


def test_cli_distribution_coverage_failure_writes_no_result(tmp_path):
    warmup = tmp_path / "warmup.json"
    measured = tmp_path / "measured.json"
    output = tmp_path / "output.json"
    warmup.write_text(json.dumps({
        "summary": {"success_count": 2, "failure_count": 0},
    }))
    measured.write_text(json.dumps({
        "summary": {
            "success_count": 2,
            "tpot_ms": {"count": 1, "min": 2.0},
        },
    }))

    assert main([
        "--warmup", str(warmup),
        "--measured", str(measured),
        "--output", str(output),
        "--minimum-successes", "2",
        "--require-distribution-coverage",
        "tpot:summary.tpot_ms:summary.success_count",
    ]) == 1
    assert not output.exists()
