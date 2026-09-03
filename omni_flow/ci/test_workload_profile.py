from __future__ import annotations

from pathlib import Path

import pytest

from omni_flow.ci import pipeline
from omni_flow.ci.context import RunContext
from omni_flow.ci.discovery import discover_example_stages, select_discovered_stages
from omni_flow.ci.manifest import (
    EvaluatorSpec,
    Manifest,
    MixedBatchPerformanceSpec,
    load_manifest,
)
from omni_flow.ci.mixed_schedule import build_schedule
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner
from omni_flow.ci.workload_profile import (
    _numeric_flag,
    apply_workload_profile,
    profile_parallelism,
)


REPOSITORY_ROOT = Path(__file__).parents[2]


def test_lance_video_quick_uses_two_samples_and_release_uses_four():
    path = REPOSITORY_ROOT / "omni_flow/examples/lance_pipeline/ci/ci.yaml"
    expected = {"release": 4, "quick": 2}
    for profile, sample_count in expected.items():
        manifest = apply_workload_profile(load_manifest(path), profile)
        video_runs = [
            suite.runs[0]
            for suite in manifest.suites
            if suite.deployment == "video_local"
        ]
        assert len(video_runs) == 7
        for run in video_runs:
            assert _numeric_flag(run.command or "", "requests") == sample_count
            assert _numeric_flag(run.command or "", "concurrency") >= 2
            if _numeric_flag(run.command or "", "warmup"):
                assert _numeric_flag(run.command or "", "warmup") == 1
            if _numeric_flag(run.command or "", "steps") is not None:
                assert _numeric_flag(run.command or "", "steps") == 30
            if "video" in run.output_modalities:
                assert _numeric_flag(run.command or "", "height") == 480
                expected_width = 752 if "video" in run.input_modalities else 848
                assert _numeric_flag(run.command or "", "width") == expected_width
        pairwise = [
            evaluator
            for run in video_runs
            for evaluator in run.assertions.evaluators
            if evaluator.kind == "vision_pairwise_judge"
        ]
        assert len(pairwise) == 1
        assert pairwise[0].pairwise_sample_count == sample_count


def test_profile_ffmpeg_preflight_follows_video_transport() -> None:
    assert not pipeline._selected_stages_require_ffmpeg(
        REPOSITORY_ROOT,
        [
            {
                "manifest": "omni_flow/examples/longcat_next/ci/ci.yaml",
                "suite": "media_generation_perf",
            }
        ],
    )
    assert not pipeline._selected_stages_require_ffmpeg(
        REPOSITORY_ROOT,
        [
            {
                "manifest": "omni_flow/examples/longcat_lion/ci/ci.yaml",
                "suite": "audio_video_functional",
            }
        ],
    )
    assert not pipeline._selected_stages_require_ffmpeg(
        REPOSITORY_ROOT,
        [
            {
                "manifest": "omni_flow/examples/qwen3_vl/ci/ci.yaml",
                "suite": "fixture_quality",
            }
        ],
    )


def _manifest(*, start: str = "true", stop: str = "true") -> Manifest:
    return Manifest.model_validate(
        {
            "name": "mixed-profile-fixture",
            "profiles": {
                "quick": {
                    "concurrency": 4,
                    "text_requests": 8,
                    "audio_requests": 8,
                    "image_requests": 6,
                    "video_requests": 4,
                    "diffusion_steps": 8,
                    "image_height": 1024,
                    "image_width": 1024,
                    "video_height": 256,
                    "video_width": 448,
                    "video_frames": 61,
                },
                "release": {
                    "concurrency": 8,
                    "text_requests": 24,
                    "audio_requests": 16,
                    "image_requests": 12,
                    "video_requests": 4,
                    "diffusion_steps": 20,
                    "image_height": 1024,
                    "image_width": 1024,
                    "video_height": 480,
                    "video_width": 832,
                    "video_frames": 121,
                },
            },
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
            },
            "deployments": {
                "local": {
                    "nodes": [
                        {"id": "service", "start": start, "stop": stop}
                    ]
                }
            },
            "suites": [
                {
                    "id": "image_quality",
                    "trigger": "merge",
                    "level": "quality",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "images",
                            "command": "runner --limit 100 --concurrency 8",
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["text"],
                        }
                    ],
                },
                {
                    "id": "video_generation",
                    "trigger": "weekly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "per_run",
                    "runs": [
                        {
                            "id": "videos",
                            "command": (
                                "runner --requests 64 --concurrency 8 --steps 50 "
                                "--height 720 --width 1280 --frames 189 --fps 24"
                            ),
                            "input_modalities": ["text"],
                            "output_modalities": ["video"],
                            "assertions": {
                                "video_decodable": True,
                                "video_min_frames": 189,
                                "video_min_duration_s": 7.5,
                            },
                        }
                    ],
                },
            ],
        }
    )


def test_quick_profile_favors_images_and_reduces_generated_video_cost():
    manifest = apply_workload_profile(_manifest(), "quick")
    image = manifest.suites[0].runs[0]
    video = manifest.suites[1].runs[0]

    # Stream parallelism and request concurrency are independent. Keep two
    # measured samples per worker while bounding image workloads to N6.
    assert "--limit 6 --concurrency 3" in image.command
    assert "--requests 4 --concurrency 2" in video.command
    assert "--steps 8" in video.command
    assert "--height 256 --width 448 --frames 61" in video.command
    assert video.assertions.video_min_frames == 61
    assert video.assertions.video_min_duration_s == 2.5


def test_release_profile_is_bounded_but_larger_than_quick():
    manifest = apply_workload_profile(_manifest(), "release")
    image = manifest.suites[0].runs[0]
    video = manifest.suites[1].runs[0]

    assert "--limit 12 --concurrency 6" in image.command
    assert "--requests 4 --concurrency 2" in video.command
    assert "--steps 20" in video.command
    assert "--height 480 --width 832 --frames 121" in video.command
    assert video.assertions.video_min_duration_s == 5.0


def test_profile_honors_a_reviewed_minimum_diffusion_step_floor():
    manifest = _manifest()
    video = manifest.suites[1].runs[0]
    video.profile_min_diffusion_steps = 20

    quick = apply_workload_profile(manifest, "quick")

    assert "--steps 20" in quick.suites[1].runs[0].command


def test_profile_preserves_reviewed_video_dimensions_and_duration_contract():
    manifest = _manifest()
    video = manifest.suites[1].runs[0]
    video.profile_preserve_generation_dimensions = True

    quick = apply_workload_profile(manifest, "quick")
    profiled = quick.suites[1].runs[0]

    assert "--height 720 --width 1280 --frames 189" in profiled.command
    assert profiled.assertions.video_min_frames == 189
    assert profiled.assertions.video_min_duration_s == 7.5


def test_ordered_profile_keeps_the_full_per_run_concurrency_budget():
    manifest = _manifest()
    manifest.execution.schedule = "ordered"

    quick = apply_workload_profile(manifest, "quick")

    assert "--limit 6 --concurrency 3" in quick.suites[0].runs[0].command
    assert "--requests 4 --concurrency 2" in quick.suites[1].runs[0].command


def test_profile_parallelism_allows_target_deployment_streams_to_start_together():
    assert profile_parallelism("quick") == 16
    assert profile_parallelism("release") == 16


def test_profile_caps_repeated_frame_flags_independently():
    manifest = load_manifest(
        REPOSITORY_ROOT / "omni_flow/examples/cosmos3/ci/ci.yaml"
    )
    release = apply_workload_profile(
        manifest, "release", suite_ids=["edge_contract"]
    )
    run = next(
        run
        for suite in release.suites
        if suite.id == "edge_contract"
        for run in suite.runs
        if run.id == "video_forward"
    )

    assert "--output \"$fixture\" --width 64 --height 64 --frames 17" in run.command
    assert "--steps 1 --frames 1 --height 64 --width 64" in run.command


def test_longcat_lion_chunk_profile_keeps_per_benchmark_concurrency():
    path = REPOSITORY_ROOT / "omni_flow/examples/longcat_lion/ci/ci.yaml"

    release = apply_workload_profile(
        load_manifest(path),
        "release",
        suite_ids=[
            "chunk_multimodal_functional",
            "chunk_multimodal_perf",
            "chunk_multimodal_accuracy",
        ],
    )
    release_runs = [
        run
        for suite in release.suites
        if suite.id.startswith("chunk_multimodal_")
        for run in suite.runs
    ]
    assert release_runs
    for run in release_runs:
        expected = 6 if "image" in run.input_modalities else 8
        assert f"--concurrency {expected}" in run.command

    quick = apply_workload_profile(
        load_manifest(path),
        "quick",
        suite_ids=[
            "chunk_multimodal_functional",
            "chunk_multimodal_perf",
            "chunk_multimodal_accuracy",
        ],
    )
    quick_runs = [
        run
        for suite in quick.suites
        if suite.id.startswith("chunk_multimodal_")
        for run in suite.runs
    ]
    assert quick_runs
    for run in quick_runs:
        expected = 3 if "image" in run.input_modalities else 4
        assert f"--concurrency {expected}" in run.command


def test_stability_suite_cannot_be_counted_as_accuracy():
    payload = _manifest().model_dump(mode="python")
    suite = payload["suites"][0]
    suite["level"] = "stability"
    suite["runs"][0]["case_type"] = "accuracy"
    suite["runs"][0]["assertions"]["quality"] = [
        {"name": "wer", "threshold": 0.0}
    ]

    with pytest.raises(ValueError, match="stability suite.*cannot contribute accuracy"):
        Manifest.model_validate(payload)


def test_profile_caps_shell_default_flags_and_preserves_pairwise_batch_size():
    manifest = _manifest()
    run = manifest.suites[0].runs[0]
    run.command = 'runner --requests "${CI_REQUESTS:-64}" --concurrency 8'
    run.output_modalities = ["audio"]
    run.assertions.evaluators = [
        EvaluatorSpec.model_validate({
            "id": "audio_ab",
            "kind": "asr_pairwise_judge",
            "endpoint": "http://127.0.0.1:8191/v1/audio/transcriptions",
            "baseline_manifest": "baseline.json",
            "pairwise_sample_count": 16,
            "all_media": True,
        })
    ]

    quick = apply_workload_profile(manifest, "quick")

    assert '--requests "16" --concurrency 4' in quick.suites[0].runs[0].command


def test_profile_caps_num_requests_and_reports_the_capped_sample_count():
    manifest = _manifest()
    run = manifest.suites[0].runs[0]
    run.input_modalities = ["text"]
    run.command = (
        'runner --num-requests "${CI_REQUESTS:-512}" --concurrency "8"'
    )

    release = apply_workload_profile(manifest, "release")
    profiled = release.suites[0].runs[0]
    assert '--num-requests "24" --concurrency "8"' in profiled.command

    plan = build_execution_plan(
        release,
        "quality",
        suite_ids=[release.suites[0].id],
        allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites,
        mode=release.execution.schedule,
        modality_weights=release.execution.modality_weights,
    )
    assert schedule[0].declared_samples == 24


def test_profile_caps_shell_measured_request_assignments():
    manifest = _manifest()
    run = manifest.suites[0].runs[0]
    run.input_modalities = ["text"]
    run.command = (
        'measured_requests="${CI_REQUESTS:-512}"\n'
        'measured_concurrency="${CI_CONCURRENCY:-8}"\n'
        'runner "$measured_requests" "$measured_concurrency"'
    )

    quick = apply_workload_profile(manifest, "quick")
    command = quick.suites[0].runs[0].command
    assert 'measured_requests="8"' in command
    assert 'measured_concurrency="4"' in command

    plan = build_execution_plan(
        quick,
        "quality",
        suite_ids=[quick.suites[0].id],
        allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites,
        mode=quick.execution.schedule,
        modality_weights=quick.execution.modality_weights,
    )
    assert schedule[0].declared_samples == 8


def test_profile_preserves_fixed_generated_media_pairwise_candidate():
    manifest = _manifest()
    run = manifest.suites[1].runs[0]
    run.command = (
        "runner --requests 4 --concurrency 4 --steps 30 "
        "--height 480 --width 848 --frames 61"
    )
    run.case_type = "accuracy"
    run.assertions.evaluators = [
        EvaluatorSpec.model_validate(
            {
                "id": "video_ab",
                "kind": "vision_pairwise_judge",
                "endpoint": "http://127.0.0.1:8190/v1/chat/completions",
                "baseline_manifest": "baseline.json",
                "pairwise_sample_count": 4,
                "all_media": True,
            }
        )
    ]
    original = run.command

    quick = apply_workload_profile(manifest, "quick")

    assert quick.suites[1].runs[0].command == original


def test_profile_preserves_protected_cosmos_n4_c4_command():
    manifest = _manifest()
    run = manifest.suites[1].runs[0]
    run.command = (
        "python3 omni_flow/examples/cosmos3/ci/tools/run_c4_workload.py "
        "--requests 4 --concurrency 4 --steps 30 --frames 17"
    )
    original = run.command

    release = apply_workload_profile(manifest, "release")

    assert release.suites[1].runs[0].command == original


def test_profile_preserves_sample_aligned_action_ab_cardinality():
    manifest = _manifest()
    run = manifest.suites[0].runs[0]
    run.case_type = "accuracy"
    run.command = (
        "runner --requests 4 --concurrency 4; "
        "python3 -m omni_flow.ci.comparisons.action --stress-report report.json"
    )
    original = run.command

    quick = apply_workload_profile(manifest, "quick")
    release = apply_workload_profile(manifest, "release")

    assert quick.suites[0].runs[0].command == original
    assert release.suites[0].runs[0].command == original


def test_openvla_profiles_bound_heterogeneous_load_and_preserve_action_ab():
    path = REPOSITORY_ROOT / "omni_flow/examples/openvla/ci/ci.yaml"

    quick = apply_workload_profile(load_manifest(path), "quick")
    release = apply_workload_profile(load_manifest(path), "release")

    quick_runs = {
        (suite.id, run.id): run.command
        for suite in quick.suites
        for run in suite.runs
    }
    release_runs = {
        (suite.id, run.id): run.command
        for suite in release.suites
        for run in suite.runs
    }
    for commands, requests, concurrency in (
        (quick_runs, 6, 3),
        (release_runs, 12, 4),
    ):
        for suite_id in (
            "heterogeneous_action_functional",
            "heterogeneous_action_perf",
        ):
            command = commands[(suite_id, "bridge_c4")]
            assert f"--requests {requests} --concurrency {concurrency}" in command
            assert f"--requests {requests} --concurrency {concurrency} \\" in command
        action_ab = commands[("heterogeneous_action_ab", "bridge_c4")]
        assert "--requests 4 --concurrency 4" in action_ab


def test_smolvla_profiles_bound_heterogeneous_load_and_preserve_action_ab():
    path = REPOSITORY_ROOT / "omni_flow/examples/smolvla/ci/ci.yaml"

    for profile, requests, concurrency in (
        ("quick", 6, 3),
        ("release", 12, 4),
    ):
        manifest = apply_workload_profile(load_manifest(path), profile)
        commands = {
            (suite.id, run.id): run.command
            for suite in manifest.suites
            for run in suite.runs
        }
        for suite_id in (
            "diffusion_v2_action_functional",
            "diffusion_v2_action_perf",
        ):
            command = commands[(suite_id, "heterogeneous_c4")]
            assert f"--requests {requests} --concurrency {concurrency}" in command
        action_ab = commands[("diffusion_v2_action_ab", "heterogeneous_c4")]
        assert "--requests 4 --concurrency 4" in action_ab


def test_deepseek_release_preserves_accuracy_sample_and_caps_load():
    path = REPOSITORY_ROOT / "omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml"
    suites = ["deterministic_accuracy", "local_pd_concurrency"]

    quick = apply_workload_profile(load_manifest(path), "quick", suite_ids=suites)
    release = apply_workload_profile(load_manifest(path), "release", suite_ids=suites)

    for manifest, accuracy_count, load_count, concurrency in (
        (quick, 8, 8, 4),
        (release, 128, 24, 8),
    ):
        for suite in manifest.suites:
            if suite.id not in suites:
                continue
            runs = {run.id: run.command for run in suite.runs}
            assert f'--limit "{accuracy_count}" --concurrency "{concurrency}"' in runs[
                "gsm8k_rule_accuracy"
            ]
            assert f'--limit "{accuracy_count}" --concurrency "{concurrency}"' in runs[
                "mmlu_pro_accuracy"
            ]
            load_id = "non_pd_load" if suite.id == "deterministic_accuracy" else "pd_load"
            assert f'--concurrency "{concurrency}" --num-requests "{load_count}"' in runs[
                load_id
            ]
            load = next(run for run in suite.runs if run.id == load_id)
            assert load.performance is not None
            assert load.performance.blocking is False
            assert load.performance.missing_baseline == "record"


def test_profile_preserves_direct_generated_media_accuracy_command():
    manifest = _manifest()
    run = manifest.suites[1].runs[0]
    run.case_type = "accuracy"
    run.assertions.evaluators = []
    run.command = (
        "runner --requests 4 --concurrency 4 --steps 30 "
        "--height 480 --width 848 --frames 45"
    )
    original = run.command

    release = apply_workload_profile(manifest, "release")

    assert release.suites[1].runs[0].command == original


def test_profile_does_not_expand_fixed_c4_generated_media_functional_batch():
    manifest = _manifest()
    run = manifest.suites[1].runs[0]
    run.case_type = "functional"
    run.output_modalities = ["image"]
    run.command = (
        "runner --requests 4 --concurrency 4; "
        "verify --requests 4 --concurrency 4"
    )

    release = apply_workload_profile(manifest, "release")

    command = release.suites[1].runs[0].command
    assert command.count("--requests 4") == 2
    assert command.count("--concurrency 4") == 2


def test_profile_can_preserve_native_generated_media_dimensions():
    manifest = _manifest()
    run = manifest.suites[1].runs[0]
    run.output_modalities = ["image"]
    run.profile_preserve_generation_dimensions = True
    run.command = (
        "runner --requests 8 --concurrency 4 --steps 30 "
        "--height 1024 --width 1024"
    )

    release = apply_workload_profile(manifest, "release")

    command = release.suites[1].runs[0].command
    assert "--steps 20" in command
    assert "--height 1024 --width 1024" in command


def test_release_can_preserve_accuracy_baseline_cardinality_while_quick_is_bounded():
    release_manifest = _manifest()
    release_run = release_manifest.suites[0].runs[0]
    release_run.case_type = "accuracy"
    release_run.profile_preserve_release_workload = True
    release_run.command = "benchmark --limit 128 --concurrency 4"

    release = apply_workload_profile(release_manifest, "release")

    assert release.suites[0].runs[0].command == "benchmark --limit 128 --concurrency 4"

    quick_manifest = _manifest()
    quick_run = quick_manifest.suites[0].runs[0]
    quick_run.case_type = "accuracy"
    quick_run.profile_preserve_release_workload = True
    quick_run.command = "benchmark --limit 128 --concurrency 4"

    quick = apply_workload_profile(quick_manifest, "quick")

    assert quick.suites[0].runs[0].command == "benchmark --limit 6 --concurrency 3"


def test_mixed_levels_share_one_deployment_lifecycle(tmp_path):
    lifecycle_log = tmp_path / "lifecycle.log"
    manifest = _manifest(
        start=f"printf 'start\\n' >> {lifecycle_log}",
        stop=f"printf 'stop\\n' >> {lifecycle_log}",
    )
    manifest.execution.batch_performance = MixedBatchPerformanceSpec()
    manifest.suites[1].restart_policy = "once"
    # Replace external fixture commands with local successful commands; this
    # test covers lifecycle ownership, not benchmark client behavior.
    for suite in manifest.suites:
        for run in suite.runs:
            run.command = "true"
            run.assertions.protocol = False
            run.assertions.video_decodable = False
            run.assertions.video_min_frames = None
            run.output_modalities = ["text"]

    context = RunContext(
        "shared-deployment",
        tmp_path / "artifacts",
        manifest.name,
        "local",
        "quality",
    )
    runner = SuiteRunner(manifest, context)
    summary = runner.run(
        "quality",
        suite_ids=["image_quality", "video_generation"],
        reuse_deployments=True,
        fail_fast=True,
    )

    assert summary["verdict"] == "passed"
    assert [item["verdict"] for item in summary["suites"]] == ["passed", "passed"]
    assert lifecycle_log.read_text(encoding="utf-8").splitlines() == ["start", "stop"]
    schedule = __import__("json").loads(
        (runner.store.run_root / "execution/schedule.json").read_text(encoding="utf-8")
    )
    assert schedule["mode"] == "mixed"
    assert [item["ordinal"] for item in schedule["runs"]] == [1, 2]
    assert {item["status"] for item in schedule["runs"]} == {"passed"}
    assert schedule["batch_performance"]["completed_runs"] == 2
    batch_result = summary["suites"][0]["mixed_batch_performance"]
    batch = __import__("json").loads(
        (runner.store.run_root / batch_result["aggregate"]).read_text(
            encoding="utf-8"
        )
    )
    assert batch["metrics"]["success_rate"]["value"] == 1.0


def test_reused_deployment_honors_per_run_restart_policy(tmp_path):
    lifecycle_log = tmp_path / "per-run-lifecycle.log"
    manifest = _manifest(
        start=f"printf 'start\\n' >> {lifecycle_log}",
        stop=f"printf 'stop\\n' >> {lifecycle_log}",
    )
    suite = manifest.suites[1]
    first = suite.runs[0]
    first.command = "true"
    first.assertions.video_decodable = False
    first.assertions.video_min_frames = None
    first.output_modalities = ["text"]
    suite.runs.append(first.model_copy(update={"id": "videos-second"}))

    context = RunContext(
        "reused-per-run-deployment",
        tmp_path / "artifacts",
        manifest.name,
        "local",
        "perf",
    )
    summary = SuiteRunner(manifest, context).run(
        "perf",
        suite_ids=["video_generation"],
        reuse_deployments=True,
        fail_fast=True,
    )

    assert summary["verdict"] == "passed"
    assert [item["verdict"] for item in summary["suites"]] == ["passed"]
    assert lifecycle_log.read_text(encoding="utf-8").splitlines() == [
        "start",
        "stop",
        "start",
        "stop",
    ]


def test_mixed_batch_records_total_output_token_work(tmp_path):
    manifest = _manifest()
    manifest.execution.batch_performance = MixedBatchPerformanceSpec()
    plan = build_execution_plan(
        manifest,
        "quality",
        suite_ids=["image_quality", "video_generation"],
        allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites,
        mode="mixed",
        modality_weights=manifest.execution.modality_weights,
    )
    rows = [{**item.as_dict(), "status": "passed"} for item in schedule]
    runner = SuiteRunner(
        manifest,
        RunContext(
            "mixed-token-work",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
    )
    expected_tokens = 0
    expected_requests = 0
    for ordinal, item in enumerate(schedule, start=1):
        output = (
            runner.store.case_dir(
                item.instance.suite_id,
                item.instance.run_id,
                item.instance.iteration,
            )
            / "outputs/results.jsonl"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        values = [ordinal * 10, ordinal * 10 + 1]
        output.write_text(
            "".join(
                __import__("json").dumps({"output_tokens": value}) + "\n"
                for value in values
            ),
            encoding="utf-8",
        )
        if ordinal == 1:
            performance = output.parents[1] / "metrics/performance.json"
            performance.parent.mkdir(parents=True, exist_ok=True)
            performance.write_text(
                __import__("json").dumps(
                    {
                        "statistics": {
                            "output_tokens": {"value": 10}
                        }
                    }
                ),
                encoding="utf-8",
            )
            expected_tokens += 10
            expected_requests += item.declared_samples
        else:
            expected_tokens += sum(values)
            expected_requests += len(values)

    result = runner._evaluate_mixed_batch_performance(
        plan.suites,
        schedule=schedule,
        schedule_rows=rows,
        inventory={},
        duration_ms=2000,
    )

    assert result is not None
    aggregate = __import__("json").loads(
        (runner.store.run_root / result["aggregate"]).read_text(encoding="utf-8")
    )
    metrics = aggregate["metrics"]
    assert metrics["mixed_batch_output_tokens"]["value"] == expected_tokens
    assert (
        metrics["mixed_batch_output_token_requests"]["value"]
        == expected_requests
    )
    assert metrics["mixed_batch_output_throughput_tokens_s"]["value"] == (
        expected_tokens / 2
    )


def test_mixed_batch_baseline_key_separates_deployment_variants(tmp_path):
    manifest = _manifest()
    manifest.execution.batch_performance = MixedBatchPerformanceSpec()
    plan = build_execution_plan(
        manifest,
        "quality",
        suite_ids=["image_quality", "video_generation"],
        allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites,
        mode="mixed",
        modality_weights=manifest.execution.modality_weights,
    )
    rows = [{**item.as_dict(), "status": "passed"} for item in schedule]
    keys = set()
    for variant in ("remote_pd_p1d1", "remote_pd_p1d2", "remote_pd_p2d1"):
        runner = SuiteRunner(
            manifest,
            RunContext(
                f"mixed-{variant}",
                tmp_path / "artifacts",
                manifest.name,
                variant,
                "quality",
            ),
        )
        result = runner._evaluate_mixed_batch_performance(
            plan.suites,
            schedule=schedule,
            schedule_rows=rows,
            inventory={},
            duration_ms=1000,
        )
        assert result is not None
        assert result["dimensions"]["topology"] == variant
        keys.add(result["baseline_key"])

    assert len(keys) == 3


def test_mixed_batch_baseline_owns_blocking_wall_time_regression(tmp_path):
    baseline = tmp_path / "mixed-batch-baseline.json"
    manifest = _manifest()
    manifest.execution.batch_performance = MixedBatchPerformanceSpec(
        baseline=str(baseline),
        missing_baseline="fail",
        max_duration_increase_ratio=0.10,
        max_throughput_drop_ratio=0.10,
        absolute_slack_ms=0,
    )
    plan = build_execution_plan(
        manifest,
        "quality",
        suite_ids=["image_quality", "video_generation"],
        allow_mixed_levels=True,
    )
    schedule = build_schedule(
        plan.suites,
        mode="mixed",
        modality_weights=manifest.execution.modality_weights,
    )
    rows = [{**item.as_dict(), "status": "passed"} for item in schedule]
    runner = SuiteRunner(
        manifest,
        RunContext(
            "mixed-batch-gate",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "quality",
        ),
    )
    initial = runner._evaluate_mixed_batch_performance(
        plan.suites,
        schedule=schedule,
        schedule_rows=rows,
        inventory={},
        duration_ms=1000,
    )
    assert initial is not None
    aggregate = __import__("json").loads(
        (runner.store.run_root / initial["aggregate"]).read_text(encoding="utf-8")
    )
    baseline.write_text(
        __import__("json").dumps(
            {
                "schema_version": "2.0",
                "kind": "performance",
                "baseline_key": initial["baseline_key"],
                "metrics": aggregate["metrics"],
            }
        ),
        encoding="utf-8",
    )

    regressed = runner._evaluate_mixed_batch_performance(
        plan.suites,
        schedule=schedule,
        schedule_rows=rows,
        inventory={},
        duration_ms=1500,
    )

    assert regressed is not None
    assert regressed["blocking_regressed"] is True
    comparisons = regressed["baselines"][0]["comparisons"]
    assert comparisons["mixed_batch_duration_ms.p50"]["regressed"] is True
    assert (
        comparisons["mixed_batch_throughput_requests_s.p50"]["regressed"]
        is True
    )


def test_quick_and_release_select_the_same_task_set():
    root = Path(__file__).resolve().parents[2]
    stages = discover_example_stages(
        root, {"root": "omni_flow/examples", "pattern": "**/ci/ci.yaml"}
    )
    selections = {}
    for profile in ("quick", "release"):
        selected, _, _ = select_discovered_stages(
            stages,
            tier="manual",
            deployment_strategies=["local"],
            workload_profile=profile,
        )
        selections[profile] = {
            (item["manifest"], item["suite"]) for item in selected
        }

    assert selections["quick"] == selections["release"]
    assert all(
        stage["profile_enabled"]["quick"]
        == stage["profile_enabled"]["release"]
        for stage in stages
    )

    manifests = {
        path.relative_to(root).as_posix(): load_manifest(path)
        for path in (root / "omni_flow/examples").glob("*/ci/ci.yaml")
    }
    for stage in stages:
        suite = next(
            item
            for item in manifests[stage["manifest"]].suites
            if item.id == stage["suite"]
        )
        if all(run.case_type == "functional" for run in suite.runs):
            assert stage["profile_enabled"] == {"quick": False, "release": False}


def test_readiness_fails_fast_when_background_launcher_logs_fatal_error(tmp_path):
    manifest = _manifest(
        start="printf 'RuntimeError: actor startup failed\\n'; sleep 30",
        stop="true",
    )
    deployment = manifest.deployments["local"]
    deployment.ready_timeout_s = 30
    node = deployment.nodes[0]
    node.background = True
    node.ready = "false"
    context = RunContext(
        "fatal-readiness",
        tmp_path / "artifacts",
        manifest.name,
        "local",
        "quality",
    )

    summary = SuiteRunner(manifest, context).run(
        "quality", suite_ids=["image_quality"], fail_fast=True
    )

    assert summary["verdict"] == "failed"
    failure = summary["suites"][0]["failure"]
    assert "RuntimeError: actor startup failed" in failure
    assert (
        "fatal startup log signature" in failure
        or "exited or lost run ownership" in failure
    )
    assert summary["duration_ms"] < 25_000
