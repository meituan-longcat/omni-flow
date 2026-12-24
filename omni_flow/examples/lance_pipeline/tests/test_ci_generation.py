import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from omni_flow.ci import preflight as preflight_module
from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.deploy.launch.config import (
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    parse_resource_config,
)
from omni_flow.examples.lance_pipeline import request as lance_request


ROOT = Path(__file__).parents[1]


class _Response:
    elapsed_ms = 10.0
    first_output_ms = 3.0

    def __init__(self, frames):
        self.frames = [("data: " + (frame if isinstance(frame, str) else json.dumps(frame)) + "\n\n").encode() for frame in frames]

    def __enter__(self):
        return self

    def __iter__(self):
        return iter(self.frames)

    def __exit__(self, *_args):
        return False


def test_release_concurrency_capacity_is_sized_for_all_parallel_stages():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

    assert config["entry"]["max_running_requests"] == 16
    llm = config["llm"]["backend_params"]
    assert llm["max_running_requests"] == 16
    assert "max_total_tokens" not in llm
    diffusion = config["diffusion"]["llm_backbone_params"]
    assert diffusion["max_running_requests"] == 16
    assert "max_total_tokens" not in diffusion
    decoder = config["vae_decoder"]["backend_params"]
    assert decoder["release_cuda_cache_after_decode"] is True


def test_request_client_materializes_and_validates_image(tmp_path, monkeypatch):
    source = tmp_path / "service.png"
    Image.new("RGB", (16, 8), "blue").save(source)
    monkeypatch.setattr(
        lance_request,
        "open_response",
        lambda *_request, **kwargs: _Response([
            { "choices": [{"delta": {"content": [{"type": "image_url", "image_url": {"url": str(source)}}]}}]},
            "[DONE]",
        ]),
    )
    destination = tmp_path / "outputs/generated.png"
    report = lance_request.send_request(
        server="http://unused",
        payload={"name": "generate_image", "input_params": {"input_request": {"model": "lance"}}},
        expected_media="image",
        output_media=destination,
        output_stream=io.StringIO(),
    )
    assert report["passed"] is True
    assert (report["width"], report["height"]) == (16, 8)
    assert destination.is_file()


def test_request_client_rejects_error_frame(monkeypatch):
    monkeypatch.setattr(
        lance_request,
        "open_response",
        lambda *_request, **kwargs: _Response([{"error": "decode failed"}, "[DONE]"]),
    )
    with pytest.raises((RuntimeError, ValueError), match="decode failed"):
        lance_request.send_request(
            server="http://unused",
            payload={"name": "generate_video", "input_params": {"input_request": {"model": "lance"}}},
            expected_media="video",
            output_stream=io.StringIO(),
        )


def test_request_client_rejects_non_object_protocol_data(monkeypatch):
    monkeypatch.setattr(
        lance_request,
        "open_response",
        lambda *_request, **kwargs: _Response([
            ["not-an-event-object"], "[DONE]",
        ]),
    )
    with pytest.raises(ValueError, match="OpenAI stream event must be an object"):
        lance_request.send_request(
            server="http://unused", payload={"input_params": {"input_request": {"model": "lance"}}}, output_stream=io.StringIO()
        )


def test_image_and_video_edit_runs_have_honest_v11_tier_assignment():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    tasks = {task.id: task for task in manifest.coverage.tasks}
    image_edit = tasks["image_editing"]
    assert image_edit.support_status == "supported"
    assert image_edit.tiers.accuracy.status == "covered"
    assert image_edit.tiers.accuracy.runs == ["editing_functional/image_edit"]
    assert image_edit.tiers.functional.status == "not_applicable"
    assert image_edit.tiers.performance.status == "planned"
    assert image_edit.tiers.performance.candidate_runs == [
        "editing_perf/image_edit_load"
    ]

    video_edit = tasks["video_editing"]
    assert video_edit.support_status == "supported"
    assert video_edit.tiers.accuracy.status == "covered"
    assert video_edit.tiers.accuracy.runs == [
        "video_editing_functional/video_edit"
    ]
    assert video_edit.tiers.functional.status == "not_applicable"
    assert video_edit.tiers.performance.status == "covered"
    assert video_edit.tiers.performance.runs == [
        "video_editing_perf/video_edit_load"
    ]
    for task in (image_edit, video_edit):
        assert "generated_media_bytes" in task.required_metrics

    quality = build_execution_plan(manifest, "quality")
    quality_runs = {
        run.run_id for suite in quality.suites for run in suite.run_instances
    }
    assert {"image_edit", "video_edit"} <= quality_runs
    video_run = next(
        run for suite in quality.suites for run in suite.run_instances
        if run.run_id == "video_edit"
    )
    assert video_run.synthetic is False
    assert video_run.case_type == "accuracy"
    assert "edit_source_car.mp4" in video_run.command
    assert "snowy road" in video_run.command

    source = manifest.datasets["official_video_edit"]
    assert source.revision == "4baeee086648996f6ab12e673cbe461b0b149997"
    assert source.content_files == {
        "edit_source_car.mp4": (
            "sha256:0632322812d0de7632c7ac15516e3a78340ae2a0479e249e0fe5a5127ae8e572"
        )
    }
    image_source = manifest.datasets["official_image_edit"]
    assert image_source.revision == "4baeee086648996f6ab12e673cbe461b0b149997"
    assert image_source.content_files == {
        "edit_img.jpg": (
            "sha256:eaf98dfbf660da50d489f4adeee0b1472d38ed1562a8ad1afd34a7e21a01b3c0"
        )
    }
    image_run = next(
        run for suite in quality.suites for run in suite.run_instances
        if run.run_id == "image_edit"
    )
    assert image_run.case_type == "accuracy"
    assert "edit_img.jpg" in image_run.command
    assert "Remove the hat" in image_run.command

    perf = build_execution_plan(manifest, "perf")
    perf_deployments = {
        run.run_id: suite.suite.deployment
        for suite in perf.suites
        for run in suite.run_instances
    }
    assert perf_deployments["image_edit_load"] == "image_local"
    assert perf_deployments["video_edit_load"] == "video_local"
    for suite in perf.suites:
        for run in suite.run_instances:
            assert run.performance.warmup.minimum_successes >= 1
            assert "--warmup" in run.command or "--prewarmup" in run.command
            if "generation" in suite.suite.id or "editing" in suite.suite.id:
                assert "--require-file" in run.command
                assert "{request_dir}" in run.command


def test_generation_commands_write_run_owned_media_and_reports():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    commands = {
        f"{suite.id}/{run.id}": run.command
        for suite in manifest.suites for run in suite.runs
    }
    for key in (
        "editing_functional/image_edit",
        "video_editing_functional/video_edit",
    ):
        assert "$OMNI_CI_OUTPUT_DIR" in commands[key]
        assert "--result-json" in commands[key]


def test_local_ci_resources_are_fail_closed_and_source_is_repository_local():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    image_deployment = manifest.deployments["image_local"]
    video_deployment = manifest.deployments["video_local"]
    node = image_deployment.nodes[0]

    assert set(manifest.deployments) == {"image_local", "video_local"}
    for profile in (image_deployment, video_deployment):
        assert profile.nodes[0].resources.shared_memory_gb == 18
    assert {
        "omni_flow/examples/lance_pipeline/entry.py",
        "omni_flow/examples/lance_pipeline/request.py",
    } <= set(image_deployment.identity_files)
    assert not image_deployment.required_environment
    assert "--mode image" in image_deployment.nodes[0].start
    assert "/Lance_3B\"" in image_deployment.nodes[0].start
    assert "--mode video" in video_deployment.nodes[0].start
    assert "/Lance_3B_Video\"" in video_deployment.nodes[0].start
    assert "OMNI_FLOW_LANCE_SOURCE" not in (ROOT / "ci/ci.yaml").read_text()

    resource = yaml.safe_load((ROOT / "resource.yaml").read_text())
    assert "object_store_memory_bytes" not in resource["resources"]["ray"]
    plasma_bytes = DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory["cpu_capacity_gb"] == 16
    assert memory["global_params_cpu_radio"] == 0.0
    assert node.resources.shared_memory_gb == (
        memory["cpu_capacity_gb"] + plasma_bytes / 2**30
    )


def test_local_ci_shared_memory_contract_rejects_17_48_gib_with_host_reserve(
    monkeypatch,
):
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    required_gb = manifest.deployments["image_local"].nodes[0].resources.shared_memory_gb
    gib = 2**30
    monkeypatch.setattr(
        preflight_module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=int(17.48 * gib)),
    )

    passed, detail = preflight_module._local_shared_memory_available(required_gb, {})

    assert passed is False
    assert "deployment=18.00GiB" in detail
    assert "reserve=1.00GiB" in detail
    assert "required_total=19.00GiB" in detail


def test_runtime_parser_uses_the_deploy_layer_ray_store_default(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_MODEL_ROOT", "/models/lance-fixture")

    resource = parse_resource_config(str(ROOT / "resource.yaml"))["resources"]

    assert (
        resource["ray"]["object_store_memory_bytes"]
        == DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
    )
    assert DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES == 2 * 2**30
    assert resource["resource_groups"][0]["memory_manager"]["cpu_capacity_gb"] == 16


def test_editing_functional_requires_concurrent_generated_media_judges():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    suites = {
        item.id: item
        for item in manifest.suites
        if item.id in {"editing_functional", "video_editing_functional"}
    }
    assert suites["editing_functional"].deployment == "image_local"
    assert suites["editing_functional"].level == "quality"
    assert {run.id for run in suites["editing_functional"].runs} == {"image_edit"}
    assert suites["video_editing_functional"].deployment == "video_local"
    assert suites["video_editing_functional"].level == "quality"
    assert {run.id for run in suites["video_editing_functional"].runs} == {
        "video_edit"
    }
    for suite in suites.values():
        for run in suite.runs:
            judges = run.assertions.evaluators
            assert len(judges) == 1
            judge = judges[0]
            assert judge.kind == "vision_judge"
            assert judge.blocking is True
            assert judge.all_media is True
            assert judge.concurrency == 4


def test_shared_kv_pool_uses_matching_automatic_memory_budgets():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    llm = config["llm"]["backend_params"]
    diffusion = config["diffusion"]["llm_backbone_params"]
    assert "max_total_tokens" not in llm
    assert "max_total_tokens" not in diffusion
    assert llm["mem_fraction_static"] == diffusion["mem_fraction_static"]
    assert 0 < llm["mem_fraction_static"] < 1
    # Workspace belongs to each process, even when their physical KV pool is
    # shared. The aggregate reserve must leave space for weights and KV.
    reserve_fraction = sum(1 - params["mem_fraction_static"] for params in (llm, diffusion))
    assert 0 < reserve_fraction < 1
    assert llm["kv_pool_token_share"] == diffusion["kv_pool_token_share"] == 1.0


def test_native_session_limits_cover_the_release_context_reference_geometry():
    config = yaml.safe_load((ROOT / "resource.yaml").read_text())
    memory = config["resources"]["resource_groups"][0]["memory_manager"]
    # 36 layers * K/V * two TP ranks, plus five persisted history streams.
    per_context_refs = (128000 // 64) * (36 * 2 * 2 + 5)
    assert memory["native_session_max_pages"] >= per_context_refs
    derived_checkpoint_bytes = 16 * 128000 * 3 * 128
    assert memory["native_session_retained_mb"] * 2**20 > derived_checkpoint_bytes
    assert memory["native_session_retained_pages"] >= 8 * per_context_refs
