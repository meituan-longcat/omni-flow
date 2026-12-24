from pathlib import Path

import yaml

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.static import repository_regular_files
from omni_flow.ci.workload_profile import apply_workload_profile
from omni_flow.data_flow.client.media import MediaBlobRef, MediaBlobStore
from omni_flow.data_flow.tests.python.native_fixture import native_media_factory
from omni_flow.ci.benchmark.openai_multimodal_request import build_content


def _run(manifest, suite_id: str, run_id: str):
    suite = next(item for item in manifest.suites if item.id == suite_id)
    return next(item for item in suite.runs if item.id == run_id)


def test_all_input_runs_really_send_generated_video_and_remain_non_accuracy():
    manifest = load_manifest("omni_flow/examples/qwen3_omni/ci/ci.yaml")
    task = next(
        item
        for item in manifest.coverage.tasks
        if item.id == "all_inputs_to_text_audio"
    )
    assert task.tiers.functional.status == "planned"
    assert set(task.tiers.functional.candidate_runs) == {
        "combined_quality/synthetic_all_inputs",
        "combined_quality_pd/synthetic_all_inputs",
    }
    assert task.tiers.performance.status == "planned"
    assert task.tiers.performance.candidate_runs == ["combined_perf/all_inputs"]

    functional = _run(manifest, "combined_quality", "synthetic_all_inputs")
    performance = _run(manifest, "combined_perf", "all_inputs")
    for run in (functional, performance):
        assert run.synthetic is True
        assert run.case_type != "accuracy"
        assert set(run.input_modalities) == {"text", "image", "audio", "video"}
        assert "generate_video_fixture.py" in run.command
        assert '--video "$fixture"' in run.command
    assert "--warmup" in performance.command
    assert performance.performance.warmup.minimum_successes == 1
    assert performance.performance.warmup.success_path == "warmup_success_count"
    assert performance.performance.warmup.failure_path == "warmup_failure_count"
    assert performance.performance.warmup.excluded_path == (
        "measurement_policy.warmup_excluded_from_samples"
    )
    assert set(performance.performance.result_fields()) == {
        "request_throughput_rps",
        "request_duration_ms",
    }


def test_image_audio_quality_really_checks_both_session_turns():
    manifest = load_manifest(Path(__file__).parents[1] / "ci" / "ci.yaml")
    run = next(
        run
        for suite in manifest.suites
        for run in suite.runs
        if run.id == "image_audio_reply"
    )

    assert "round1_text=beach" in run.command
    assert "round2_text=ocean" in run.command
    assert "remember the keyword ocean" in run.command
    assert "What keyword did I ask you to remember?" in run.command
    assert run.output_cardinality == {"text": 1, "audio": 2}


def test_exact_streaming_token_metrics_are_explicitly_not_fabricated():
    manifest = load_manifest("omni_flow/examples/qwen3_omni/ci/ci.yaml")
    task = next(
        item
        for item in manifest.coverage.tasks
        if item.id == "all_inputs_streaming_text_audio"
    )
    assert task.tiers.performance.status == "planned"
    assert not task.tiers.performance.runs
    assert task.tiers.performance.blocked_by == "missing_evaluator"
    assert "exact token-count usage evidence" in task.tiers.performance.reason


def test_all_input_runs_are_present_in_offline_execution_plans():
    manifest = load_manifest("omni_flow/examples/qwen3_omni/ci/ci.yaml")
    quality = build_execution_plan(manifest, "quality")
    perf = build_execution_plan(manifest, "perf")
    quality_ids = {
        run.run_id for suite in quality.suites for run in suite.run_instances
    }
    perf_ids = {run.run_id for suite in perf.suites for run in suite.run_instances}
    assert "synthetic_all_inputs" in quality_ids
    assert "all_inputs" in perf_ids


def test_mmmu_quick_profile_preserves_promoted_accuracy_sample_set():
    manifest = load_manifest("omni_flow/examples/qwen3_omni/ci/ci.yaml")
    profiled = apply_workload_profile(manifest, "quick", suite_ids=["combined_quality"])
    run = _run(profiled, "combined_quality", "mmmu_single_image")
    assert '--limit "8"' in run.command
    assert "--concurrency 4" in run.command


def test_identified_inline_video_is_staged_by_the_media_store(tmp_path, native_media_factory):
    video = tmp_path / "synthetic.mp4"
    video.write_bytes(b"synthetic-video")
    item = build_content("describe motion", video=str(video))[0]
    assert item["type"] == "video_url"
    inline = item["video_url"]["url"]
    assert inline.startswith("data:video/mp4;base64,")

    manager = native_media_factory()
    manager.begin_request("inline-video")
    store = MediaBlobStore(memory_manager=manager, capacity_bytes=1024)
    scope = store.new_scope_id("inline-video")
    try:
        item["video_url"]["id"] = "synthetic-video:v1"
        staged = store.stage_tree(scope, item)
        ref = MediaBlobRef.from_uri(staged["video_url"]["url"])
        assert ref.kind == "video"
        assert ref.mime_type == "video/mp4"
        assert ref.byte_length == len(b"synthetic-video")
    finally:
        store.release_scope(scope)
        store.close()
        manager.finish_request("inline-video")


def test_entry_enables_request_scoped_graph_attachments():
    config = yaml.safe_load(
        Path("omni_flow/examples/qwen3_omni/config.yaml").read_text(encoding="utf-8")
    )
    assert config["entry"]["attachments"] == {"enabled": True, "capacity_gb": 2}


def test_quality_scores_every_concurrent_round_one_result():
    manifest = load_manifest("omni_flow/examples/qwen3_omni/ci/ci.yaml")
    run = _run(manifest, "combined_quality", "image_audio_reply")
    # request.sh deliberately sends two turns in each isolated session. The
    # command stress report validates round-one text for every C=32 request.
    assert run.output_cardinality == {"text": 1, "audio": 2}
    evaluator = run.assertions.evaluators[0]
    assert evaluator.metric == "numeric"
    assert evaluator.result_path == "outputs/quality_concurrency.json"
    assert evaluator.score_field == "success_rate"
    assert '--expect-json-field-contains "round1_text=beach"' in run.command
    launcher = Path("omni_flow/examples/qwen3_omni/request.sh").read_text(
        encoding="utf-8"
    )
    assert "omni_flow.examples.qwen3_omni.request" in launcher
    client = Path("omni_flow/examples/qwen3_omni/request.py").read_text(encoding="utf-8")
    assert "openai_multimodal_sequence:prepare_native" in client
    writer = Path("omni_flow/ci/benchmark/command_stress.py").read_text(
        encoding="utf-8"
    )
    assert "os.fsync" in writer and "os.replace" in writer


def test_ci_runtime_has_a_bounded_shared_memory_contract():
    root = Path(__file__).parents[1]
    manifest = load_manifest(root / "ci/ci.yaml")
    deployment = manifest.deployments["local"]
    assert deployment.nodes[0].resources.shared_memory_gb == 28

    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory["cpu_capacity_gb"] == 12
    assert memory["global_params_cpu_radio"] == 0.0

    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert "bridge_history_capacity_multiplier" not in config["thinker"]["backend_params"]
    # Both independent GPU pools derive KV capacity from available memory.
    assert "max_total_tokens" not in config["talker"]["backend_params"]
    assert "max_total_tokens" not in config["thinker"]["backend_params"]
    assert config["thinker"]["backend_params"]["context_length"] == 65536


def test_talker_text_config_is_in_the_static_snapshot_source_closure():
    repository = Path(__file__).resolve().parents[4]
    relative = "omni_flow/examples/qwen3_omni/role_impl/talker_text_config.json"
    source = repository / relative
    assert source.is_file()
    assert relative in repository_regular_files(repository)
