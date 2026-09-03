from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan


def _run(manifest, suite_id: str, run_id: str):
    suite = next(item for item in manifest.suites if item.id == suite_id)
    return next(item for item in suite.runs if item.id == run_id)


def test_video_ci_reuses_one_videomme_c4_run_for_accuracy_and_performance():
    manifest = load_manifest("omni_flow/examples/qwen3_vl/ci/ci.yaml")
    task = next(item for item in manifest.coverage.tasks if item.id == "video_understanding")
    assert task.support_status == "supported"
    assert task.tiers.functional.status == "covered"
    assert task.tiers.performance.status == "covered"
    assert task.tiers.accuracy.status == "covered"

    functional = _run(manifest, "fixture_quality", "synthetic_video_motion")
    assert functional.synthetic is True
    assert "generate_video_fixture.py" in functional.command

    run = _run(manifest, "benchmark_performance", "videomme_c4")
    assert run.dataset == "videomme"
    assert set(run.input_modalities) == {"text", "video"}
    assert "--concurrency 4" in run.command
    assert '--limit "64"' in run.command
    assert run.case_type == "accuracy"
    assert run.assertions.evaluators[0].id == "videomme_score"
    assert run.performance.warmup.minimum_successes == 1
    assert run.performance.missing_baseline == "record"
    assert run.performance.absolute_slack["tpot_ms"] == 10.0
    assert set(run.performance.result_fields()) >= {
        "request_throughput_rps",
        "request_duration_ms",
        "output_tokens",
        "ttft_ms",
        "tpot_ms",
        "output_throughput_tokens_s",
    }


def test_video_runs_are_present_in_offline_execution_plans():
    manifest = load_manifest("omni_flow/examples/qwen3_vl/ci/ci.yaml")
    quality = build_execution_plan(manifest, "quality")
    perf = build_execution_plan(manifest, "perf")
    quality_ids = {run.run_id for suite in quality.suites for run in suite.run_instances}
    perf_ids = {run.run_id for suite in perf.suites for run in suite.run_instances}
    assert "synthetic_video_motion" in quality_ids
    assert "videomme_c4" in perf_ids
    assert "videomme_c8" not in perf_ids


def test_understanding_benchmarks_share_one_c4_accuracy_performance_run():
    manifest = load_manifest("omni_flow/examples/qwen3_vl/ci/ci.yaml")
    modalities = {
        "gsm8k": {"text"},
        "mmlu_pro": {"text"},
        "realworldqa": {"text", "image"},
        "mmmu": {"text", "image"},
        "videomme": {"text", "video"},
    }

    for dataset, expected_modalities in modalities.items():
        run = _run(manifest, "benchmark_performance", f"{dataset}_c4")
        assert run.dataset == dataset
        assert set(run.input_modalities) == expected_modalities
        assert "--concurrency 4" in run.command
        requests = 64 if dataset == "videomme" else 256
        assert f'--limit "{requests}"' in run.command
        assert run.case_type == "accuracy"
        assert run.assertions.evaluators[0].kind == "direct_score"
        assert run.performance.blocking is True
        if dataset == "mmmu":
            assert "--model-profile mixed_1_2_3_images" in run.command
            assert run.input_cardinality == {"text": 1, "image": 3}

    run_ids = {
        run.id
        for suite in manifest.suites
        if suite.id == "benchmark_performance"
        for run in suite.runs
    }
    assert run_ids == {f"{dataset}_c4" for dataset in modalities}

    plan = build_execution_plan(
        manifest, "perf", suite_ids=["benchmark_performance"]
    ).suites[0]
    assert all(run.accuracy_baseline_eligible for run in plan.run_instances)
    assert all(run.performance_baseline_eligible for run in plan.run_instances)


def test_release_accuracy_tolerances_cover_at_least_one_sample():
    manifest = load_manifest("omni_flow/examples/qwen3_vl/ci/ci.yaml")
    expected_drop_pp = {
        "gsm8k_c4": 5.0,
        "mmlu_pro_c4": 5.0,
        "realworldqa_c4": 6.25,
        "mmmu_c4": 6.25,
        "videomme_c4": 25.0,
    }

    for run_id, expected in expected_drop_pp.items():
        evaluator = _run(
            manifest, "benchmark_performance", run_id
        ).assertions.evaluators[0]
        assert evaluator.tolerance.max_absolute_drop_pp == expected
