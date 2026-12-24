import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from omni_flow.ci.baseline import validate_baseline_catalog
from omni_flow.ci.metrics import validate_promotion_metrics
from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.workload_profile import apply_workload_profile
from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.compute_flow.utils.attention_masks import (
    materialize_compact_attention_mask,
)
from omni_flow.examples.hunyuan_image3_pipeline.e2e import request_client as ci_request
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_diffusion import (
    _HunyuanImage3Numerics,
    _integer_row,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
    _last_contiguous_token_block,
    build_hunyuan_image3_joint_full_mask,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
    MiniImageProcessor,
)


ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "ci/ci.yaml"


class _Response:
    elapsed_ms = 10.0
    first_output_ms = 3.0

    def __init__(self, frames, *, done=True):
        self.frames = [
            ("data: " + json.dumps(frame, ensure_ascii=False) + "\n\n").encode("utf-8")
            for frame in frames
        ]
        if done:
            self.frames.append(b"data: [DONE]\n\n")

    def __enter__(self):
        return self

    def __iter__(self):
        return iter(self.frames)

    def __exit__(self, *_args):
        return False


def test_ci_client_copies_and_decodes_generated_image(tmp_path, monkeypatch):
    source = tmp_path / "service.png"
    Image.new("RGB", (12, 10), "red").save(source)
    monkeypatch.setattr(
        ci_request,
        "open_response",
        lambda *_request, **kwargs: _Response([
            {"choices": [{"delta": {"content": [
                {"type": "image_url", "image_url": {"url": str(source)}}]}}]},
        ]),
    )
    destination = tmp_path / "case/edited.png"
    report = ci_request.send(
        url="http://unused/request",
        payload={"name": "send_request"},
        expect_image=True,
        output_image=destination,
    )
    assert report["passed"] is True
    assert report["media_bytes"] == destination.stat().st_size
    assert (report["width"], report["height"]) == (12, 10)
    with Image.open(destination) as image:
        image.verify()


def test_ci_client_rejects_false_success_without_media(monkeypatch):
    monkeypatch.setattr(
        ci_request,
        "open_response",
        lambda *_request, **kwargs: _Response([]),
    )
    with pytest.raises(RuntimeError, match="without an image path"):
        ci_request.send(
            url="http://unused/request",
            payload={"name": "send_request"},
            expect_image=True,
            output_image=None,
        )


def test_ci_client_rejects_stream_without_done(monkeypatch):
    monkeypatch.setattr(
        ci_request,
        "open_response",
        lambda *_request, **kwargs: _Response([{ "choices": [{"delta": {"content": "partial"}}]}], done=False),
    )
    with pytest.raises(ValueError, match=r"without \[DONE\]"):
        ci_request.send(
            url="http://unused/request", payload={},
            expect_image=False, output_image=None,
        )


def test_generation_and_multi_image_edit_candidates_have_warmup_contracts():
    manifest = load_manifest(MANIFEST)
    assert manifest.datasets["gsm8k"].limit == 128
    assert manifest.datasets["realworldqa"].limit == 128
    assert manifest.datasets["t2i_compbench"].limit == 12
    tasks = {task.id: task for task in manifest.coverage.tasks}
    edit = tasks["image_edit"]
    assert edit.support_status == "supported"
    assert edit.tiers.accuracy.runs == [
        "benchmark_performance/gedit_idea_mixed_c4",
    ]
    assert edit.tiers.functional.runs == [
        "generation_edit_functional/two_image_material_edit",
    ]
    assert edit.tiers.performance.runs == [
        "benchmark_performance/gedit_idea_mixed_c4"
    ]
    assert "generated_media_bytes" in edit.required_metrics
    assert edit.input_signature.cardinality["image"].minimum == 1
    assert edit.input_signature.cardinality["image"].maximum == 3

    understanding = tasks["image_understanding"]
    assert understanding.input_signature.cardinality["image"].maximum == 1
    assert understanding.tiers.accuracy.runs == [
        "benchmark_performance/realworldqa_c4",
    ]

    suites = {suite.id: suite for suite in manifest.suites}
    benchmark = suites["benchmark_performance"]
    assert (
        manifest.deployments["local"].nodes[0].env[
            "OMNI_FLOW_HUNYUAN_IMAGE3_GENERATION_BASE_SIZE"
        ]
        == "1024"
    )
    assert benchmark.restart_policy == "once"
    assert [run.id for run in benchmark.runs] == [
        "gsm8k_c4",
        "realworldqa_c4",
        "t2i_compbench_c4",
        "gedit_idea_mixed_c4",
    ]

    quality = suites["multimodal_quality"].runs[0]
    quality_judge = quality.assertions.evaluators[0]
    assert quality_judge.tolerance.absolute_floor == 0.6

    material_edit = suites["generation_edit_functional"].runs[0]
    material_judge = material_edit.assertions.evaluators[0]
    assert material_edit.case_type == "functional"
    assert material_edit.performance is None
    assert "--requests 4 --concurrency 4" in material_edit.command
    assert '--env "SEED={request_id}"' in material_edit.command
    assert material_judge.media_min_pass_rate == 0.75
    assert material_judge.media_score_quantile == 0.5

    for suite_id in (
        "diffusion_v2_generation_ab",
        "diffusion_v2_heterogeneous_ab",
    ):
        pairwise = suites[suite_id].runs[0].assertions.evaluators[0]
        assert pairwise.pairwise_sample_count == 4
        assert pairwise.pairwise_min_candidate_win_rate == 0.5

    t2i_judge = next(
        item for item in benchmark.runs if item.id == "t2i_compbench_c4"
    ).assertions.evaluators[0]
    edit_judge = next(
        item for item in benchmark.runs if item.id == "gedit_idea_mixed_c4"
    ).assertions.evaluators[0]
    assert t2i_judge.media_min_pass_rate == 0.9375
    assert edit_judge.media_min_pass_rate == 0.80
    assert t2i_judge.media_score_quantile == 0.1
    assert edit_judge.media_score_quantile == 0.2
    gsm8k, realworldqa, t2i, image_edit = benchmark.runs
    assert gsm8k.performance.warmup.minimum_successes == 2
    assert realworldqa.performance.warmup.minimum_successes == 2
    assert "completion_rate" in gsm8k.performance.metrics
    assert "success_rate" not in gsm8k.performance.metrics
    assert "completion_rate" in realworldqa.performance.metrics
    for run in (gsm8k, realworldqa):
        tolerance = run.assertions.evaluators[0].tolerance
        assert tolerance.max_absolute_drop_pp == 5.0
        assert tolerance.max_relative_regression == 0.15
    assert '--limit "128"' in gsm8k.command
    assert '--limit "128"' in realworldqa.command
    assert '--limit "12"' in t2i.command
    assert "--task generate" in t2i.command
    assert "--steps 50" in t2i.command
    assert "--limit 12" in image_edit.command
    assert "--task auto_split" in image_edit.command
    assert "--steps 50" in image_edit.command

    assert manifest.execution.max_service_concurrency == 8
    assert manifest.profiles.release.concurrency == 8
    assert manifest.profiles.quick.concurrency == 8
    assert manifest.profiles.release.include_suites == [
        "benchmark_performance",
        "diffusion_v2_generation_ab",
        "diffusion_v2_heterogeneous_ab",
    ]
    assert manifest.profiles.quick.include_suites == manifest.profiles.release.include_suites

    release = apply_workload_profile(load_manifest(MANIFEST), "release")
    quick = apply_workload_profile(load_manifest(MANIFEST), "quick")
    release_benchmark = next(
        suite for suite in release.suites if suite.id == "benchmark_performance"
    )
    quick_benchmark = next(
        suite for suite in quick.suites if suite.id == "benchmark_performance"
    )
    for run in release_benchmark.runs[2:]:
        assert "--limit 12" in run.command or '--limit "12"' in run.command
        assert "--height 1024 --width 1024" in run.command
        assert "--steps 50" in run.command
    for run in quick_benchmark.runs[2:]:
        assert "--limit 6" in run.command or '--limit "6"' in run.command
        assert "--height 1024 --width 1024" in run.command
        assert "--steps 50" in run.command

    for run in release_benchmark.runs[:2]:
        assert '--limit "128"' in run.command
    for run in quick_benchmark.runs[:2]:
        assert '--limit "8"' in run.command
        assert "--concurrency 8" in run.command

    assert "--concurrency 8" in release_benchmark.runs[0].command
    assert "--concurrency 8" in release_benchmark.runs[1].command
    assert "--concurrency 8" in release_benchmark.runs[2].command
    assert "--concurrency 8" in release_benchmark.runs[3].command
    assert "--concurrency 6" in quick_benchmark.runs[2].command
    assert "--concurrency 6" in quick_benchmark.runs[3].command

    performance_runs = [
        run
        for suite in manifest.suites
        for run in suite.runs
        if run.performance is not None
    ]
    assert performance_runs
    for run in performance_runs:
        assert run.case_type == "accuracy"
        assert run.performance.baseline == (
            "omni_flow/examples/hunyuan_image3_pipeline/ci/baselines/"
            "promoted/performance/{baseline_key}.json"
        )
        assert run.performance.warmup.minimum_successes >= 1

    for suite_id in (
        "generation_edit_functional",
        "diffusion_v2_generation_functional",
        "diffusion_v2_heterogeneous_functional",
    ):
        for run in suites[suite_id].runs:
            assert run.case_type == "functional"
            assert run.performance is None

    identity_files = set(manifest.deployments["local"].identity_files)
    assert "omni_flow/ci/benchmark/runner.py" in identity_files
    assert "omni_flow/ci/benchmark/gsm8k/benchmark.py" in identity_files
    assert "omni_flow/ci/benchmark/realworldqa/benchmark.py" in identity_files

    heterogeneous = tasks["diffusion_v2_heterogeneous_generation_c4"]
    assert heterogeneous.input_signature.cardinality["image"].minimum == 0
    assert heterogeneous.input_signature.cardinality["image"].maximum == 3
    assert heterogeneous.tiers.accuracy.runs == [
        "diffusion_v2_heterogeneous_ab/mixed_t2i_ti2i_c4"
    ]
    assert heterogeneous.tiers.performance.runs == [
        "diffusion_v2_heterogeneous_ab/mixed_t2i_ti2i_c4"
    ]

    plans = {
        level: build_execution_plan(manifest, level)
        for level in ("smoke", "quality", "perf")
    }
    assert any(
        run.run_id == "two_image_material_edit"
        for suite in plans["smoke"].suites for run in suite.run_instances
    )
    for suite in plans["perf"].suites:
        for run in suite.run_instances:
            assert run.performance.warmup.minimum_successes >= 1
            if "{request_dir}" in run.command:
                assert "--warmup" in run.command
                assert "--require-file" in run.command


def test_ci_baseline_catalog_preserves_identity_and_provenance():
    baseline_root = ROOT / "ci/baselines"
    catalog = json.loads((baseline_root / "index.json").read_text())
    validate_baseline_catalog(baseline_root, catalog)
    for entry in catalog["active"]:
        payload = json.loads((baseline_root / entry["path"]).read_text())
        assert (payload["baseline_key"], payload["kind"], payload["git_sha"]) == (
            entry["key"], entry["kind"], entry["git_sha"],
        )
        if payload.get("metric_policies"):
            validate_promotion_metrics(payload["metrics"], payload["metric_policies"])
        metadata = payload["metadata"]
        if "protected_master_eligible" in metadata and not metadata["protected_master_eligible"]:
            # Existing user-authorized workspace captures are not evidence of
            # protected-master or independent regression validation.
            assert metadata["protected_master_eligible"] is False
            assert metadata.get("independent_regression_validated", False) is False
            assert metadata.get("authorization") or metadata.get("initialization", "").startswith("user_authorized_")
            assert metadata.get("replacement_reason") or metadata.get("reason")
            assert metadata["source_run_id"]
            sources = set(metadata["source_files"])
            # Initial captures and later scope-alignment imports retain
            # different receipts; both must include a plan and run results.
            assert {"plan", "current-plan"} & sources
            assert {"model_summary", "summary", "current-summary"} & sources
    assert {item["workload_profile"] for item in catalog["provisional"]} == {
        "quick",
        "release",
    }
    assert all(
        item["dirty_or_unverified_source"]["code"]
        == "dirty_worktree_candidate"
        for item in catalog["provisional"]
    )
    assert all("/" not in item["suite"] for item in catalog["planned"])
    assert {
        (item["kind"], item["suite"], item.get("workload_profile"))
        for item in catalog["planned"]
    } >= {
        ("performance", "diffusion_v2_generation_ab", "release"),
        ("performance", "diffusion_v2_heterogeneous_ab", "release"),
        ("accuracy", "benchmark_performance", "quick"),
        ("performance", "benchmark_performance", "quick"),
    }


def test_generation_base_size_uses_a_supported_model_token(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "image_base_size": 1024,
                "vae_downsample_factor": [16, 16],
                "cond_token_attn_type": "joint",
            }
        )
    )

    monkeypatch.setenv("OMNI_FLOW_HUNYUAN_IMAGE3_GENERATION_BASE_SIZE", "512")
    processor = MiniImageProcessor(str(model))
    info = processor.build_gen_image_info((512, 512))
    assert processor.vae_reso_group.base_size == 1024
    assert processor.gen_vae_reso_group.base_size == 512
    assert processor.vae_reso_group.get_target_size(512, 512) == (1024, 1024)
    assert processor.gen_vae_reso_group.get_target_size(512, 512) == (512, 512)
    assert info.base_size == 512
    assert info.image_height == 512
    assert info.image_width == 512
    assert info.token_height == 32
    assert info.token_width == 32

    # The 1280x720 extra bucket scales to 640x360 at base 512.  The raw 360
    # height is not divisible by the four-stage VAE downsampling factor, so it
    # must be quantized to the nearest encoder-safe bucket (640x368).
    target_width, target_height = processor.gen_vae_reso_group.get_target_size(
        1179, 685
    )
    assert (target_width, target_height) == (640, 368)
    assert all(
        resolution.height % processor.vae_info.h_factor == 0
        and resolution.width % processor.vae_info.w_factor == 0
        for resolution in processor.gen_vae_reso_group.data
    )

    monkeypatch.setenv("OMNI_FLOW_HUNYUAN_IMAGE3_GENERATION_BASE_SIZE", "320")
    with pytest.raises(ValueError, match="must be one of 512, 768 or 1024"):
        MiniImageProcessor(str(model))

def test_request_script_uses_example_owned_assets_and_strict_client():
    source = (ROOT / "e2e/request.sh").read_text(encoding="utf-8")
    assert 'ASSETS_DIR="${SCRIPT_DIR}/assets"' in source
    assert "../../asset" not in source
    assert "input_1_0.png" in source
    assert "input_1_1.png" in source
    assert "input_2_2.png" in source
    assert "request_client.py" in source
    assert "OUTPUT_MEDIA" in source and "RESULT_JSON" in source


def test_unified_recaption_prompt_preserves_explicit_edits():
    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import (
        unified_system_prompt_en,
    )

    assert "Explicit Instructions Take Precedence" in unified_system_prompt_en
    assert "user's requested edit" in unified_system_prompt_en


def test_start_script_acknowledges_the_bounded_context_override():
    source = (ROOT / "e2e/start.sh").read_text(encoding="utf-8")
    assert 'SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1' in source


def test_all_generation_runs_keep_cache_dit_enabled():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    start = manifest.deployments["local"].nodes[0].start
    subprocess.run(["bash", "-n", "-c", start], check=True)

    image_quality = next(
        suite for suite in manifest.suites
        if suite.id == "diffusion_v2_generation_ab"
    )
    assert "DISABLE_CACHE_ACCELERATION" not in image_quality.runs[0].command

    heterogeneous_quality = next(
        suite for suite in manifest.suites
        if suite.id == "diffusion_v2_heterogeneous_ab"
    )
    command = heterogeneous_quality.runs[0].command
    assert "--requests 4 --concurrency 4" in command
    assert command.count("--concurrency 4") == 2
    assert "--disable-cache-acceleration" not in command

    request_script = (ROOT / "e2e/request.sh").read_text(encoding="utf-8")
    assert '"disable_cache_acceleration"' not in request_script


def test_kv_capacity_is_profiled_for_both_shared_pool_participants():
    config = (ROOT / "e2e/config.yaml").read_text(encoding="utf-8")
    resource = (ROOT / "e2e/resource.yaml").read_text(encoding="utf-8")
    assert "max_total_tokens:" not in config
    assert config.count("mem_fraction_static:") == 2
    assert "disable_cuda_graph: true" in config
    assert "hbm_capacity_gb:" not in resource
    assert "global_params_cpu_radio: 1.0" in resource


def test_diffusion_selects_conditional_row_from_cfg_matrix():
    rows = [[128001, 128006, 128006], [128001, 128007, 128007]]
    assert _integer_row(json.dumps(rows), select_first=True) == tuple(rows[0])
    with pytest.raises(ValueError, match="multiple token rows"):
        _integer_row(rows)


def test_multi_image_cfg_recompute_marks_every_joint_source_block_full():
    image = 128006
    separator = 128018
    # text | vae0 sep vit0 | text | vae1 sep vit1 | timestep | generated
    ids = [1, image, image, separator, image, 2,
           image, separator, image, image, 128017, image, image, image]
    blocks = _HunyuanImage3Numerics._attention_blocks(
        ids,
        patches=3,
        device="cpu",
        image_token_id=image,
        vae_lengths=(2, 1),
        vit_lengths=(1, 2),
    )

    first = (1 << 32) | 5
    second = (6 << 32) | 10
    generated = (11 << 32) | 14
    assert blocks.tolist() == [
        -1, first, first, first, first, -1,
        second, second, second, second, -1,
        generated, generated, generated,
    ]


def test_multi_image_cfg_recompute_rejects_encoder_token_drift():
    with pytest.raises(ValueError, match="token count does not match"):
        _HunyuanImage3Numerics._attention_blocks(
            [128006, 128018, 128006, 128006],
            patches=1,
            device="cpu",
            vae_lengths=(2,),
            vit_lengths=(1,),
        )


def test_prefix_backed_conditional_suffix_has_only_generated_image_block():
    blocks = _HunyuanImage3Numerics._attention_blocks(
        [128017, 128006, 128006, 128006],
        patches=3,
        device="cpu",
        vae_lengths=(),
        vit_lengths=(),
    )
    generated = (1 << 32) | 4
    assert blocks.tolist() == [-1, generated, generated, generated]


def test_full_condition_row_keeps_source_and_generated_image_blocks():
    image = 128006
    separator = 128018
    ids = [7, image, image, separator, image, 8, 128017, image, image]
    blocks = _HunyuanImage3Numerics._attention_blocks(
        ids,
        patches=2,
        device="cpu",
        image_token_id=image,
        vae_lengths=(2,),
        vit_lengths=(1,),
    )
    source = (1 << 32) | 5
    generated = (7 << 32) | 9
    assert blocks.tolist() == [
        -1, source, source, source, source, -1, -1, generated, generated,
    ]


def test_ti2i_generated_latent_uses_the_last_image_token_block():
    image = 128006
    ids = torch.tensor(
        [1, image, image, 128018, image, 2, 128017, image, image, image, 128001]
    )
    assert _last_contiguous_token_block(ids, image, 3) == (7, 10)
    assert _last_contiguous_token_block(ids, image, 4) is None


def test_hunyuan_layout_keeps_stable_rows_in_private_prefix():
    numerics = object.__new__(_HunyuanImage3Numerics)
    numerics.image_token_id = 128006
    latent = torch.zeros((1, 2, 1, 2))
    values = {
        "diffusion_params": {"cfg_distilled": False},
        "prefix_len": 0,
        "cond_input_ids": (10, 20, 128006, 128006),
        "uncond_input_ids": (11, 21, 128006, 128006),
        "branches": ("cond", "uncond"),
    }

    rows, _meta, _patches = numerics._layout(values, latent)
    assert rows[0]["private_prefix_ids"] == (10,)
    assert rows[0]["suffix_ids"] == (20, 128006, 128006)
    assert rows[0]["prefix_len"] == 1
    assert rows[1]["private_prefix_ids"] == (11,)

    values["prefix_len"] = 4
    values["cond_input_ids"] = (20, 128006, 128006)
    rows, _meta, _patches = numerics._layout(values, latent)
    assert rows[0]["private_prefix_ids"] == ()
    assert rows[0]["prefix_len"] == 4


def test_production_dit_rejects_inaccurate_tail_splice_fallback():
    source = (ROOT / "role_impl/modeling/hunyuan_image3.py").read_text(
        encoding="utf-8"
    )
    assert "refusing the inaccurate tail-splice" in source
    assert "Validate every row before mutating" in source


def test_joint_full_mask_matches_causal_plus_same_block_without_dense_temporaries():
    first = (1 << 32) | 4
    second = (5 << 32) | 7
    block_ids = torch.tensor(
        [-1, first, first, first, -1, second, second], dtype=torch.int64
    )
    forward_batch = SimpleNamespace(
        seq_lens=torch.tensor([9], dtype=torch.int32),
        extend_seq_lens=torch.tensor([7], dtype=torch.int32),
        request_cache_input={
            "custom_mask_required": True,
            "attention_block_ids": block_ids,
        },
    )
    ctx = SimpleNamespace(
        enable_deterministic=False,
        device=torch.device("cpu"),
        mask_indptr_buf=None,
    )

    compact = build_hunyuan_image3_joint_full_mask(
        forward_batch,
        torch.tensor([0, 7], dtype=torch.int32),
        1,
        ctx,
    )
    actual, indptr = materialize_compact_attention_mask(
        compact,
        torch.tensor([0, 7], dtype=torch.int32),
        forward_batch.seq_lens,
        forward_batch.extend_seq_lens,
    )

    idx = torch.arange(7)
    expected_extend = (idx[:, None] >= idx[None, :]) | (
        (block_ids[:, None] == block_ids[None, :])
        & (block_ids[:, None] >= 0)
    )
    expected = torch.ones((7, 9), dtype=torch.bool)
    expected[:, 2:] = expected_extend
    assert torch.equal(actual.view(7, 9), expected)
    assert indptr.tolist() == [0, 63]

    # Runtime metadata remains linear in E even with a resident prefix.
    assert compact.block_ids.numel() == 7
    assert not hasattr(compact, "dense_mask")

    # Fresh IPC metadata preserves the compact semantic layout.
    forward_batch.request_cache_input["attention_block_ids"] = block_ids.clone()
    replay = build_hunyuan_image3_joint_full_mask(
        forward_batch,
        torch.tensor([0, 7], dtype=torch.int32),
        1,
        ctx,
    )
    assert torch.equal(replay.block_ids, compact.block_ids)


@pytest.mark.parametrize("task,model", [
    ("understand", "hunyuan-image3-understand"),
    ("generate", "hunyuan-image3-generate"),
    ("auto_split", "hunyuan-image3-auto"),
])
def test_request_binds_public_task_without_model_discovery(monkeypatch, task, model):
    from omni_flow.examples.tools import openai_chat_client
    def unexpected_discovery(*args, **kwargs):
        raise AssertionError("request must bind its public model mode")
    monkeypatch.setattr(openai_chat_client, "discover_model", unexpected_discovery)
    payload = {"name": "send_request", "meta": {"session_id": "binding-test"},
               "input_params": {"task": task, "messages": [{"role": "user", "content": "draw"}],
                                "diffusion_params": {"num_inference_steps": 8}}}
    result = ci_request.chat_payload(payload, "http://127.0.0.1:1/v1/chat/completions")
    assert result["model"] == model
    assert result["messages"] == payload["input_params"]["messages"]
    assert result["diffusion_params"] == {"num_inference_steps": 8}
