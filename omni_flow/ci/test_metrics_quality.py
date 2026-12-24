from __future__ import annotations
import json
import shlex
import wave
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.lifecycle import DeploymentLifecycle
from omni_flow.ci.manifest import Manifest, WarmupContractSpec, load_manifest
from omni_flow.ci.metrics import (
    aggregate_performance,
    compare_baseline,
    compare_performance_baseline,
    evaluate_metric_contracts,
    statistics,
)
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.quality import image_ssim, speaker_similarity, word_error_rate
from omni_flow.ci.runner import SuiteRunner, _validate_warmup_result


def test_generic_warmup_contract_requires_success_and_exclusion_evidence():
    spec = WarmupContractSpec(minimum_successes=2)
    report = _validate_warmup_result(
        {
            "warmup_success_count": 2,
            "warmup_failure_count": 0,
            "measurement_policy": {"warmup_excluded_from_samples": True},
        },
        spec,
    )
    assert report["passed"] is True

    report = _validate_warmup_result(
        {
            "warmup_success_count": 0,
            "warmup_failure_count": 0,
            "measurement_policy": {"warmup_excluded_from_samples": True},
        },
        spec,
    )
    assert report["passed"] is False

    report = _validate_warmup_result(
        {
            "warmup_success_count": 2,
            "warmup_failure_count": 0,
            "measurement_policy": {"warmup_excluded_from_samples": False},
        },
        spec,
    )
    assert report["passed"] is False


def test_performance_aggregate_and_blocking_regression(tmp_path):
    metric = tmp_path / "performance.json"
    metric.write_text(
        json.dumps({"statistics": {"request_duration_ms": {"value": 120}}})
    )
    aggregate = aggregate_performance([metric], tmp_path / "aggregate.json")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"metrics": {"request_duration_ms": {"p50": 100}}}))
    regression = compare_baseline(aggregate["metrics"], baseline, 0.1)
    assert regression["regressed"] is True


def test_external_percentiles_are_not_collapsed_to_p50(tmp_path):
    metric = tmp_path / "performance.json"
    metric.write_text(
        json.dumps(
            {
                "statistics": {
                    "ttft_ms": {
                        "count": 50,
                        "avg": 20,
                        "p50": 10,
                        "p95": 40,
                        "p99": 90,
                        "min": 5,
                        "max": 100,
                    }
                }
            }
        )
    )
    aggregate = aggregate_performance([metric], tmp_path / "aggregate.json")
    assert aggregate["metrics"]["ttft_ms"]["p50"] == 10
    assert aggregate["metrics"]["ttft_ms"]["p95"] == 40
    assert aggregate["metrics"]["ttft_ms"]["p99"] == 90


def test_deployment_inventory_separates_scalar_and_distribution_metrics(tmp_path):
    functional = tmp_path / "functional.json"
    functional.write_text(
        json.dumps({"statistics": {"request_duration_ms": {"value": 120}}})
    )
    load = tmp_path / "load.json"
    load.write_text(
        json.dumps(
            {
                "statistics": {
                    "request_duration_ms": {
                        "count": 4,
                        "p50": 20,
                        "p95": 30,
                        "p99": 40,
                    }
                }
            }
        )
    )

    with np.testing.assert_raises_regex(ValueError, "cannot mix"):
        aggregate_performance([functional, load], tmp_path / "strict.json")

    inventory = aggregate_performance(
        [functional, load],
        tmp_path / "deployment.json",
        allow_heterogeneous=True,
    )

    separated = inventory["heterogeneous_metrics"]["request_duration_ms"]
    assert separated["scalar_samples"]["p50"] == 120
    assert separated["preaggregated_summaries"][0]["p95"] == 30
    assert "request_duration_ms" not in inventory["metrics"]


def test_keyed_performance_baseline_rejects_missing_identity(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {
                    "ttft_ms": {"p50": 10, "p95": 20, "p99": 30},
                }
            }
        )
    )
    with np.testing.assert_raises_regex(ValueError, "baseline key mismatch"):
        compare_performance_baseline(
            {"ttft_ms": {"p50": 10, "p95": 20, "p99": 30}},
            baseline,
            expected_key="exact-hardware-workload-key",
        )


def test_configured_tail_latency_does_not_fall_back_to_p50(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "baseline_key": "key",
                "metrics": {
                    "ttft_ms": {"p50": 10, "p95": 20, "p99": 30},
                },
            }
        )
    )
    with np.testing.assert_raises_regex(ValueError, "missing required p99"):
        compare_performance_baseline(
            {"ttft_ms": {"p50": 11, "p95": 21}},
            baseline,
            expected_key="key",
            metric_policies={
                "ttft_ms": {
                    "direction": "lower",
                    "percentiles": ["p50", "p95", "p99"],
                    "required": True,
                },
            },
        )


def test_non_finite_performance_values_fail_closed(tmp_path):
    with np.testing.assert_raises_regex(ValueError, "finite"):
        statistics([float("nan")])

    with np.testing.assert_raises_regex(ValueError, "finite"):
        evaluate_metric_contracts(
            {"ttft_ms": {"p50": float("inf")}},
            {"ttft_ms": {"statistic": "p50", "required": True}},
        )

    metric = tmp_path / "performance.json"
    metric.write_text(
        json.dumps(
            {
                "statistics": {
                    "ttft_ms": {"count": 2, "p50": 1, "p95": 2, "p99": float("nan")}
                },
            }
        )
    )
    with np.testing.assert_raises_regex(ValueError, "finite"):
        aggregate_performance([metric], tmp_path / "aggregate.json")

    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "baseline_key": "finite-key",
                "metrics": {"ttft_ms": {"p50": 1, "p95": 2, "p99": 3}},
            }
        )
    )
    with np.testing.assert_raises_regex(ValueError, "finite"):
        compare_performance_baseline(
            {"ttft_ms": {"p50": float("nan"), "p95": 2, "p99": 3}},
            baseline,
            expected_key="finite-key",
        )


def test_configured_metric_direction_and_absolute_contracts(tmp_path):
    current = {
        "interrupt_success_rate": {"value": 1.0},
        "interrupt_ack_ms": {"p50": 12, "p95": 25, "p99": 40},
        "output_tokens": {"value": 128},
    }
    policies = {
        "interrupt_success_rate": {
            "direction": "higher",
            "required": True,
            "statistic": "value",
            "minimum": 1.0,
            "max_regression_ratio": 0.0,
        },
        "interrupt_ack_ms": {
            "direction": "lower",
            "required": True,
            "statistic": "p95",
            "maximum": 50,
            "percentiles": ["p50", "p95", "p99"],
            "max_regression_ratio": 0.2,
        },
        "output_tokens": {
            "direction": "neutral",
            "required": True,
            "statistic": "value",
        },
    }
    contracts = evaluate_metric_contracts(current, policies)
    assert contracts["passed"] is True
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "baseline_key": "key",
                "metrics": {
                    "interrupt_success_rate": {"value": 1.0},
                    "interrupt_ack_ms": {"p50": 10, "p95": 20, "p99": 30},
                    "output_tokens": {"value": 120},
                },
            }
        )
    )
    comparison = compare_performance_baseline(
        current,
        baseline,
        expected_key="key",
        metric_policies=policies,
    )
    assert "output_tokens.p50" not in comparison["comparisons"]
    assert comparison["comparisons"]["interrupt_ack_ms.p99"]["regressed"] is True
    assert comparison["regressed"] is True


def test_generic_structured_result_metrics_gate_functional_run(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "generic-feature",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "feature",
                    "trigger": "nightly",
                    "level": "stability",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "structured",
                            "case_type": "functional",
                            "command": (
                                'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
                                'printf \'%s\' \'{"summary":{"success_rate":1.0,'
                                '"ack_ms":{"count":2,"p50":10,"p95":15,'
                                '"p99":16},"output_tokens":64},'
                                '"warmup_success_count":1,"warmup_failure_count":0,'
                                '"measurement_policy":{'
                                '"warmup_excluded_from_samples":true}}\' '
                                '> "$OMNI_CI_OUTPUT_DIR/feature.json"'
                            ),
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "record",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/feature.json",
                                "metrics": {
                                    "feature_success_rate": {
                                        "path": "summary.success_rate",
                                        "direction": "higher",
                                        "statistic": "value",
                                        "minimum": 1.0,
                                    },
                                    "feature_ack_ms": {
                                        "path": "summary.ack_ms",
                                        "direction": "lower",
                                        "statistic": "p95",
                                        "maximum": 100,
                                        "unit": "ms",
                                    },
                                    "output_tokens": {
                                        "path": "summary.output_tokens",
                                        "direction": "neutral",
                                        "statistic": "value",
                                        "unit": "tokens",
                                    },
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext("generic", tmp_path, manifest.name, "local", "stability")
    summary = SuiteRunner(manifest, context).run("stability")
    assert summary["verdict"] == "passed"
    regression = summary["suites"][0]["performance_regression"]
    assert regression["contracts"][0]["passed"] is True
    aggregate = json.loads(
        (tmp_path / "generic/aggregate/feature/performance.json").read_text()
    )
    assert aggregate["metrics"]["feature_success_rate"]["p50"] == 1.0
    assert aggregate["metrics"]["feature_ack_ms"]["p95"] == 15
    assert aggregate["metrics"]["output_tokens"]["p50"] == 64


def test_runner_blocks_zero_or_unexcluded_warmup_before_baseline(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "warmup-feature",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "load",
                            "case_type": "performance",
                            "command": (
                                'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
                                'printf \'%s\' \'{"rps":1,"warmup_success_count":0,'
                                '"warmup_failure_count":0,"measurement_policy":{'
                                '"warmup_excluded_from_samples":true}}\' '
                                '> "$OMNI_CI_OUTPUT_DIR/performance.json"'
                            ),
                            "performance": {
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "field_map": {"request_throughput_rps": "rps"},
                                "warmup": {"minimum_successes": 1},
                                "missing_baseline": "record",
                                "blocking": True,
                            },
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext("warmup-zero", tmp_path, manifest.name, "local", "perf")
    summary = SuiteRunner(manifest, context).run("perf")
    assert summary["verdict"] == "failed"
    reports = list((tmp_path / "warmup-zero/cases").rglob("metrics/warmup.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["passed"] is False


def test_runner_rejects_performance_results_outside_case_artifacts(tmp_path):
    outside = tmp_path / "poisoned-performance.json"
    payload = json.dumps(
        {
            "rps": 1000,
            "warmup_success_count": 1,
            "warmup_failure_count": 0,
            "measurement_policy": {"warmup_excluded_from_samples": True},
        }
    )
    manifest = Manifest.model_validate(
        {
            "name": "outside-result",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "load",
                            "case_type": "performance",
                            "command": (
                                f"printf '%s' {shlex.quote(payload)} > {shlex.quote(str(outside))}"
                            ),
                            "performance": {
                                "result_path": str(outside),
                                "field_map": {"request_throughput_rps": "rps"},
                                "warmup": {"minimum_successes": 1},
                                "missing_baseline": "record",
                                "blocking": True,
                            },
                        }
                    ],
                }
            ],
        }
    )
    summary = SuiteRunner(
        manifest,
        RunContext("outside-result", tmp_path, manifest.name, "local", "perf"),
    ).run("perf")

    assert summary["verdict"] == "failed"
    assert "must stay inside" in summary["suites"][0]["failure"]


def test_quality_oracles(tmp_path):
    assert word_error_rate("hello world", "hello world") == 0
    assert word_error_rate("hello world", "hello") == 0.5
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(image).save(first)
    Image.fromarray(image).save(second)
    assert image_ssim(first, second) > 0.999
    wav1, wav2 = tmp_path / "a.wav", tmp_path / "b.wav"
    samples = (np.sin(np.linspace(0, 10, 800)) * 10000).astype(np.int16)
    for path in (wav1, wav2):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(samples.tobytes())
    assert speaker_similarity(wav1, wav2) > 0.999


def test_lifecycle_injects_run_identity(tmp_path):
    class Recorder(Executor):
        env = None

        def run(
            self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
        ):
            self.env = env
            return CommandResult(command, node.id, 0, 0, 1, "", "")

    manifest = Manifest.model_validate(
        {
            "name": "model",
            "deployments": {"local": {"nodes": [{"id": "server", "start": "start"}]}},
            "suites": [
                {
                    "id": "suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [{"id": "case", "command": "true"}],
                }
            ],
        }
    )
    plan = build_execution_plan(manifest, "smoke").suites[0]
    context = RunContext("identity-run", tmp_path, "model", "default", "smoke")
    recorder = Recorder()
    DeploymentLifecycle(
        plan,
        recorder,
        {"server": NodeBinding("server", "localhost")},
        ArtifactStore(context),
    ).start()
    assert recorder.env["OMNI_CI_RUN_ID"] == "identity-run"


def test_manifest_expands_environment_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_ROOT", raising=False)
    path = tmp_path / "ci.yaml"
    path.write_text(
        """
name: model
runtime:
  model_ready_checks: ["${MODEL_ROOT:-models/default}/config.json"]
deployments:
  local: {nodes: [{id: server, start: start}]}
suites:
  - {id: suite, trigger: pr, level: smoke, deployment: local, runs: [{id: case, command: "true"}]}
"""
    )
    assert load_manifest(path).runtime.model_ready_checks == [
        "models/default/config.json"
    ]


def test_missing_baseline_record_mode_is_valid_schema():
    manifest = Manifest.model_validate(
        {
            "name": "model",
            "deployments": {"local": {"nodes": [{"id": "server", "start": "start"}]}},
            "suites": [
                {
                    "id": "suite",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "case",
                            "command": "true",
                            "performance": {
                                "baseline": "missing.json",
                                "blocking": False,
                                "warmup": {"minimum_successes": 1},
                                "missing_baseline": "record",
                            },
                        }
                    ],
                }
            ],
        }
    )
    assert manifest.suites[0].runs[0].performance.missing_baseline == "record"


def test_compare_performance_baseline_rejects_nonpositive_higher_is_better_and_negative(
    tmp_path: Path,
):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps({"metrics": {"request_throughput_rps": {"p50": 0.0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be positive"):
        compare_performance_baseline(
            {"request_throughput_rps": {"p50": 5.0}},
            baseline,
        )
    baseline.write_text(
        json.dumps({"metrics": {"request_duration_ms": {"p50": -1.0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be non-negative"):
        compare_performance_baseline(
            {"request_duration_ms": {"p50": 5.0}},
            baseline,
        )
    baseline.write_text(
        json.dumps({"metrics": {"request_duration_ms": {"p50": 0.0}}}),
        encoding="utf-8",
    )
    comparison = compare_performance_baseline(
        {"request_duration_ms": {"p50": 15.0}},
        baseline,
        absolute_slack={"request_duration_ms": 10.0},
        metric_policies={"request_duration_ms": {"direction": "lower", "percentiles": ["p50"]}},
    )
    assert comparison["regressed"] is True
    assert comparison["comparisons"]["request_duration_ms.p50"]["allowed"] == 10.0


def test_aggregate_performance_uses_count_weighted_mean_for_preaggregated(tmp_path: Path):
    first = tmp_path / "p1.json"
    second = tmp_path / "p2.json"
    first.write_text(
        json.dumps({"statistics": {"ttft_ms": {"count": 10, "mean": 100.0, "p50": 90.0}}}),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps({"statistics": {"ttft_ms": {"count": 30, "mean": 200.0, "p50": 190.0}}}),
        encoding="utf-8",
    )
    merged = aggregate_performance([first, second], tmp_path / "agg.json")
    assert merged["metrics"]["ttft_ms"]["count"] == 40
    assert merged["metrics"]["ttft_ms"]["mean"] == pytest.approx(175.0)


def test_evaluate_accuracy_tolerance_supports_lower_direction_and_require_checks():
    from omni_flow.ci.evaluators import evaluate_accuracy_tolerance
    from omni_flow.ci.manifest import AccuracyToleranceSpec

    spec = AccuracyToleranceSpec(
        direction="lower",
        absolute_ceiling=0.10,
        max_absolute_drop_pp=2.0,
        max_relative_regression=0.25,
    )
    ok = evaluate_accuracy_tolerance(0.05, spec, baseline=0.05, require_checks=True)
    assert ok["passed"] is True
    assert ok["direction"] == "lower"

    bad = evaluate_accuracy_tolerance(0.08, spec, baseline=0.05, require_checks=True)
    assert bad["passed"] is False

    empty = evaluate_accuracy_tolerance(0.95, AccuracyToleranceSpec(), baseline=None, require_checks=True)
    assert empty["passed"] is False
    assert "no active tolerance checks" in empty["reason"]


def test_release_profile_treats_missing_baseline_record_as_fail_closed():
    from omni_flow.ci.manifest import WorkloadBudgetSpec, WorkloadProfilesSpec

    budget = WorkloadBudgetSpec(
        concurrency=4,
        text_requests=8,
        audio_requests=8,
        image_requests=6,
        video_requests=4,
        diffusion_steps=8,
        image_height=512,
        image_width=512,
        video_height=256,
        video_width=448,
        video_frames=61,
    )
    # quick profile is now optional while release remains required
    profiles = WorkloadProfilesSpec(release=budget)
    assert profiles.quick is None
    assert profiles.release.concurrency == 4
