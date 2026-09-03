from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan


def _run(manifest, suite_id: str, run_id: str):
    suite = next(item for item in manifest.suites if item.id == suite_id)
    return next(item for item in suite.runs if item.id == run_id)


def test_video_ci_is_synthetic_non_accuracy_and_has_separate_warmup():
    manifest = load_manifest("omni_flow/examples/minicpmo_4_5/ci/ci.yaml")
    task = next(item for item in manifest.coverage.tasks if item.id == "video_input")
    assert task.support_status == "supported"
    assert task.tiers.functional.status == "covered"
    assert task.tiers.performance.status == "covered"
    assert task.tiers.accuracy.status == "planned"

    functional = _run(manifest, "multimodal_quality", "synthetic_video_reply")
    performance = _run(manifest, "multimodal_perf", "synthetic_video_load")
    for run in (functional, performance):
        assert run.synthetic is True
        assert run.case_type != "accuracy"
        assert set(run.input_modalities) == {"text", "video"}
        assert "generate_video_fixture.py" in run.command
        assert '--video "$fixture"' in run.command
        assert "--require-text" in run.command
    assert "--warmup" in performance.command
    assert "--protocol ndjson" in performance.command
    assert performance.performance.warmup.minimum_successes == 1
    assert performance.performance.warmup.success_path == "warmup_success_count"
    assert performance.performance.warmup.failure_path == "warmup_failure_count"
    assert performance.performance.warmup.excluded_path == (
        "measurement_policy.warmup_excluded_from_samples"
    )
    assert set(performance.performance.result_fields()) >= {
        "request_throughput_rps",
        "request_duration_ms",
        "output_tokens",
        "ttft_ms",
        "tpot_ms",
    }


def test_video_runs_are_present_in_offline_execution_plans():
    manifest = load_manifest("omni_flow/examples/minicpmo_4_5/ci/ci.yaml")
    quality = build_execution_plan(manifest, "quality")
    perf = build_execution_plan(manifest, "perf")
    quality_ids = {run.run_id for suite in quality.suites for run in suite.run_instances}
    perf_ids = {run.run_id for suite in perf.suites for run in suite.run_instances}
    assert "synthetic_video_reply" in quality_ids
    assert "synthetic_video_load" in perf_ids


def test_mixed_quality_runs_use_disjoint_explicit_session_namespaces():
    manifest = load_manifest("omni_flow/examples/minicpmo_4_5/ci/ci.yaml")
    commands = {
        run_id: _run(manifest, "multimodal_quality", run_id).command
        for run_id in (
            "beach_ground_truth",
            "image_audio_chain",
            "synthetic_video_reply",
        )
    }

    assert '"minicpmo-beach-quality-{phase}-{request_id}"' in commands[
        "beach_ground_truth"
    ]
    assert '"minicpmo-image-audio-quality-{phase}-{request_id}"' in commands[
        "image_audio_chain"
    ]
    assert '"minicpmo-video-quality-{phase}-{request_id}"' in commands[
        "synthetic_video_reply"
    ]
