from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import wave
from pathlib import Path

from PIL import Image
import yaml

from omni_flow.ci.discovery import discover_example_stages, select_discovered_stages
from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan


ROOT = Path(__file__).resolve().parents[3]
BASELINE_BOOTSTRAP_MODELS = (
    "qwen3_asr",
    "qwen3_tts",
    "longcat_lion",
    "longcat_next",
)
FIXED16_C8_MODELS = frozenset(BASELINE_BOOTSTRAP_MODELS) | {
    "fish_speech_s2_pro",
    "llama_moe_asr",
    "qwen3_vl",
    "whisper_asr",
    "minicpmo_4_5",
    "personaplex",
    "qwen3_omni",
}
MODEL_CONCURRENCY = {
    # Explicit C=4 pipelines.
    "bagel_pipeline": 4,
    "cosmos3": 4,
    "hunyuan_image3_pipeline": 4,
    "lance_pipeline": 4,
    # DeepSeek uses a bounded C=8 with a larger 512-request measured sample.
    "deepseek_v2_llm_only": 8,
    # PersonaPlex is the explicit bounded realtime-audio exception: fixed16 C8.
    "personaplex": 8,
    # The baseline expansion is intentionally bounded to fixed16/C8.
    "fish_speech_s2_pro": 8,
    "llama_moe_asr": 8,
    "longcat_lion": 8,
    "longcat_next": 8,
    "minicpmo_4_5": 8,
    "qwen3_asr": 8,
    "qwen3_omni": 8,
    "qwen3_tts": 8,
    # Qwen3-VL reuses one C4 run per benchmark for accuracy and performance.
    "qwen3_vl": 4,
    "whisper_asr": 8,
    # Diffusion-v2 joint audio/video migration workload.
    "minimax_h3_pipeline": 4,
    # VLA models.
    "openvla": 16,
    "smolvla": 16,
}
RUN_CONCURRENCY_OVERRIDES = {
    ("hunyuan_image3_pipeline", "benchmark_performance", "gsm8k_c4"): 16,
    ("hunyuan_image3_pipeline", "benchmark_performance", "realworldqa_c4"): 16,
    ("hunyuan_image3_pipeline", "benchmark_performance", "t2i_compbench_c4"): 12,
    ("hunyuan_image3_pipeline", "benchmark_performance", "gedit_idea_mixed_c4"): 12,
    ("minicpmo_4_5", "multimodal_quality", "videomme_subset"): 8,
    ("personaplex", "audio_ab_quality", "generated_reply_c32_distinct"): 32,
    ("qwen3_omni", "combined_quality", "videomme_subset"): 8,
    ("openvla", "heterogeneous_action_ab", "bridge_c4"): 4,
    ("openvla", "heterogeneous_action_functional", "bridge_c4"): 4,
    ("openvla", "heterogeneous_action_perf", "bridge_c4"): 4,
    ("smolvla", "diffusion_v2_action_ab", "heterogeneous_c4"): 4,
    ("smolvla", "diffusion_v2_action_functional", "heterogeneous_c4"): 4,
    ("smolvla", "diffusion_v2_action_perf", "heterogeneous_c4"): 4,
    ("cosmos3", "diffusion_v2_edge_action_ab", "edge_heterogeneous_action_c4"): 4,
    ("cosmos3", "diffusion_v2_nano_action_ab", "nano_heterogeneous_action_c4"): 4,
}

PAIRWISE_WORKLOAD_OVERRIDES = {
    ("bagel_pipeline", "diffusion_v2_generation_ab", "text_to_image_c4_distinct"): (
        4,
        4,
    ),
    ("cosmos3", "diffusion_v2_official_i2v_ab", "official_i2v_c4_distinct"): (4, 4),
    ("hunyuan_image3_e2e", "diffusion_v2_generation_ab", "text_to_image_c4_distinct"): (
        4,
        4,
    ),
    ("hunyuan_image3_e2e", "diffusion_v2_heterogeneous_ab", "mixed_t2i_ti2i_c4"): (
        4,
        4,
    ),
    ("lance_pipeline", "diffusion_v2_generation_ab", "text_to_image_c4_distinct"): (
        4,
        4,
    ),
    ("lance_pipeline", "diffusion_v2_video_generation_ab", "text_to_video_c4_distinct"): (
        4,
        4,
    ),
    ("minimax_h3_pipeline", "joint_av_ab", "t2va_c4_distinct"): (4, 4),
}


def _default_integer(command: str, option: str) -> int:
    match = re.search(
        rf"{re.escape(option)}\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))",
        command,
    )
    assert match, f"missing {option}: {command}"
    value = next(group for group in match.groups() if group is not None)
    match = re.search(r":-(\d+)}", value)
    return int(match.group(1) if match else value)


def _model_concurrency(command: str) -> int:
    if "--concurrency" in command:
        return _default_integer(command, "--concurrency")
    if "--concurrent-sessions" in command:
        return _default_integer(command, "--concurrent-sessions")
    measured = re.search(r'measured_concurrency=["\']?(\d+)', command)
    if measured and re.search(
        r'export\s+OMNI_FLOW_PD_CONCURRENCY=["\']?\$measured_concurrency', command
    ):
        return int(measured.group(1))
    pd_values = re.findall(r"export\s+OMNI_FLOW_PD_CONCURRENCY=(\d+)", command)
    assert pd_values, f"missing measured concurrency: {command}"
    return int(pd_values[-1])


def test_quality_and_performance_use_the_model_concurrency_policy() -> None:
    checked = {name: 0 for name in MODEL_CONCURRENCY}
    for name, expected in MODEL_CONCURRENCY.items():
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        for suite in manifest.suites:
            if suite.level not in {"quality", "perf"}:
                continue
            for run in suite.runs:
                run_expected = RUN_CONCURRENCY_OVERRIDES.get(
                    (name, suite.id, run.id), expected
                )
                assert (
                    _model_concurrency(run.command) == run_expected
                ), f"{name}/{suite.id}/{run.id} must run with C={run_expected}"
                checked[name] += 1

    assert all(checked.values())


def test_stress_workloads_have_at_least_as_many_requests_as_workers() -> None:
    for name, expected in MODEL_CONCURRENCY.items():
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        for suite in manifest.suites:
            for run in suite.runs:
                if "omni_flow/examples/benchmark/command_stress.py" not in run.command:
                    continue
                run_expected = RUN_CONCURRENCY_OVERRIDES.get(
                    (name, suite.id, run.id), expected
                )
                assert (
                    _default_integer(run.command, "--requests") >= run_expected
                ), f"{name}/{suite.id}/{run.id} has fewer requests than workers"


def test_pairwise_experiments_use_declared_repository_workload_identity() -> None:
    checked = 0
    for path in sorted((ROOT / "omni_flow" / "examples").glob("*/ci/ci.yaml")):
        manifest = load_manifest(path)
        for suite in manifest.suites:
            for run in suite.runs:
                for evaluator in run.assertions.evaluators:
                    if evaluator.kind not in {
                        "vision_pairwise_judge",
                        "asr_pairwise_judge",
                    }:
                        continue
                    expected_n, expected_c = PAIRWISE_WORKLOAD_OVERRIDES.get(
                        (manifest.name, suite.id, run.id),
                        (16, 8)
                        if manifest.name in FIXED16_C8_MODELS
                        else (32, 32),
                    )
                    assert (
                        evaluator.pairwise_sample_count == expected_n
                    ), f"{manifest.name}/{suite.id}/{run.id} pairwise N must be {expected_n}"
                    assert (
                        evaluator.concurrency == expected_c
                    ), f"{manifest.name}/{suite.id}/{run.id} pairwise C must be {expected_c}"
                    assert "command_stress.py" in run.command
                    assert _default_integer(run.command, "--requests") == expected_n
                    assert _model_concurrency(run.command) == expected_c
                    checked += 1
    assert checked > 0


def test_minimax_absolute_vision_gates_ignore_audio_and_have_a_floor() -> None:
    manifest = load_manifest(
        ROOT / "omni_flow/examples/minimax_h3_pipeline/ci/ci.yaml"
    )
    checked = set()
    for suite in manifest.suites:
        for run in suite.runs:
            if suite.id in {"joint_av_functional", "joint_av_perf"}:
                assert "--prompt-record-catalog" in run.command
                assert "--reference-record-catalog" in run.command
            elif suite.id == "joint_av_ab":
                assert "--prompt-record-catalog" not in run.command
            for evaluator in run.assertions.evaluators:
                if evaluator.kind != "vision_judge":
                    continue
                checked.add(evaluator.id)
                assert evaluator.prompt is not None
                assert "visual track" in evaluator.prompt
                assert "audio track is evaluated independently" in evaluator.prompt
                assert evaluator.tolerance.absolute_floor == 0.5
    assert checked == {"h3_functional_vision", "h3_perf_vision"}


def test_diffusion_v2_baselines_are_owned_by_each_example() -> None:
    targets = {
        "minimax_h3_pipeline": {"joint_av_ab", "joint_av_perf"},
        "bagel_pipeline": {"diffusion_v2_generation_ab"},
        "lance_pipeline": {
            "diffusion_v2_generation_ab",
            "diffusion_v2_generation_perf",
            "diffusion_v2_video_generation_ab",
            "diffusion_v2_video_generation_perf",
        },
        "smolvla": {"diffusion_v2_action_ab", "diffusion_v2_action_perf"},
        "cosmos3": {
            "diffusion_v2_official_i2v_ab",
            "diffusion_v2_official_i2v_perf",
            "diffusion_v2_edge_action_ab",
            "diffusion_v2_edge_multitask_perf",
            "diffusion_v2_edge_action_perf",
            "diffusion_v2_edge_reasoner_perf",
            "diffusion_v2_nano_action_ab",
            "diffusion_v2_nano_multitask_perf",
            "diffusion_v2_nano_action_perf",
            "diffusion_v2_nano_reasoner_perf",
        },
        "openvla": {"heterogeneous_action_ab", "heterogeneous_action_perf"},
        "hunyuan_image3_pipeline": {
            "diffusion_v2_generation_ab",
            "diffusion_v2_heterogeneous_ab",
        },
    }
    for directory, suite_ids in targets.items():
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / directory / "ci" / "ci.yaml"
        )
        suites = {suite.id: suite for suite in manifest.suites}
        for suite in manifest.suites:
            for run in suite.runs:
                if run.performance is not None:
                    assert (
                        f"omni_flow/examples/{directory}/ci/baselines/"
                        in run.performance.baseline
                    )
        for suite_id in suite_ids:
            for run in suites[suite_id].runs:
                if run.performance is not None:
                    assert (
                        f"omni_flow/examples/{directory}/ci/baselines/"
                        in run.performance.baseline
                    )
                for evaluator in run.assertions.evaluators:
                    if evaluator.kind.endswith("pairwise_judge"):
                        assert (
                            f"omni_flow/examples/{directory}/ci/baselines/pairwise/"
                            in str(evaluator.baseline_manifest)
                        )
                assert "artifacts/ci-baselines" not in run.command
                assert "artifacts/baselines" not in run.command


def test_default_model_environment_excludes_reference_checkouts() -> None:
    create_env = ROOT / "omni_flow/deploy/create_env.sh"
    reference_paths = (
        ROOT / "fluentllm/python",
        ROOT / "megatron-mlp",
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = ":".join(
        [*(str(path) for path in reference_paths), "/opt/omni-flow-ci-sentinel"]
    )
    completed = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" >/dev/null && printf "%s" "$PYTHONPATH"',
            "bash",
            str(create_env),
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    paths = completed.stdout.split(":")
    assert str(ROOT / "sglang/python") in paths
    assert "/opt/omni-flow-ci-sentinel" in paths
    assert not set(map(str, reference_paths)) & set(paths)

    launcher = (ROOT / "omni_flow/deploy/launch/start.sh").read_text()
    assert '"${OMNI_FLOW_USE_FLUENTLLM:-0}" == "1"' in launcher
    assert '"${OMNI_FLOW_ENABLE_MEGATRON_MLP:-0}" == "1"' in launcher


def test_slow_visual_suites_align_request_and_graph_timeouts() -> None:
    for name in ("qwen3_omni", "minicpmo_4_5"):
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        deployment = manifest.deployments["local"]
        assert all(
            node.env.get("__OMNI_FLOW_SEND_TIMEOUT__") == "3600"
            for node in deployment.nodes
        )
        quality = next(suite for suite in manifest.suites if suite.level == "quality")
        for run_id in ("mmmu_single_image", "videomme_subset"):
            run = next(run for run in quality.runs if run.id == run_id)
            assert _default_integer(run.command, "--timeout") == 3600
        mmmu = next(run for run in quality.runs if run.id == "mmmu_single_image")
        assert _default_integer(mmmu.command, "--max-new-tokens") == 2048


def test_videomme_uses_fixed16_c8_exception() -> None:
    expected = {
        "qwen3_omni": ("combined_quality", "QWEN3_OMNI_CI_VIDEOMME_LIMIT"),
        "minicpmo_4_5": ("multimodal_quality", "MINICPMO_CI_VIDEOMME_LIMIT"),
    }
    for name, (suite_id, limit_variable) in expected.items():
        manifest_path = ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        manifest = load_manifest(manifest_path)
        suite = next(item for item in manifest.suites if item.id == suite_id)
        run = next(item for item in suite.runs if item.id == "videomme_subset")
        assert _default_integer(run.command, "--limit") == 16
        assert _model_concurrency(run.command) == 8
        assert f"${{{limit_variable}:-16}}" in manifest_path.read_text()


def test_target_omni_vision_pipeline_declares_its_specialized_inflight_limit() -> None:
    for name in ("qwen3_omni", "minicpmo_4_5"):
        config = yaml.safe_load(
            (ROOT / "omni_flow" / "examples" / name / "config.yaml").read_text()
        )
        settings = config["vision_encoder"]["dynamic_batching"]["encode"]
        assert settings["max_batch_size"] == 8
        assert settings["max_inflight_batches"] == 2
        assert "max_concurrent_batches" not in settings


def test_target_omni_models_share_realtime_cancel_recovery_stability() -> None:
    script = "omni_flow/examples/benchmark/realtime_cancel_stress.py"
    for name in ("qwen3_omni", "minicpmo_4_5"):
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        suite = next(
            item
            for item in manifest.suites
            if item.id == "realtime_cancel_stability"
        )
        run = suite.runs[0]
        assert suite.level == "stability"
        assert run.id == "repeated_cancel_recovery"
        assert run.case_type == "functional"
        assert script in run.command
        assert _default_integer(run.command, "--cycles") == 128
        assert _default_integer(run.command, "--settle-seconds") == 12
        task = next(
            item
            for item in manifest.coverage.tasks
            if item.id == "realtime_cancel_recovery"
        )
        assert task.tiers.functional.runs == [
            "realtime_cancel_stability/repeated_cancel_recovery"
        ]


def test_longcat_lion_interrupt_stability_uses_fixed16_active_sessions() -> None:
    manifest = load_manifest(
        ROOT / "omni_flow" / "examples" / "longcat_lion" / "ci" / "ci.yaml"
    )
    suite = next(
        item for item in manifest.suites if item.id == "interrupt_rollback_stability"
    )
    run = suite.runs[0]
    assert run.case_type == "functional"
    assert run.performance is not None
    assert _default_integer(run.command, "--concurrent-sessions") == 8
    assert _default_integer(run.command, "--total-sessions") == 16
    assert "--interrupt-stage mixed" in run.command
    assert _default_integer(run.command, "--interrupt-rounds") == 2
    assert _default_integer(run.command, "--decode-interrupt-after-tokens") == 4
    assert _default_integer(run.command, "--rollback-min-chunk") == 1


def test_longcat_lion_raw_image_and_audio_use_segmented_fixed16_c8_benchmarks() -> None:
    manifest = load_manifest(
        ROOT / "omni_flow" / "examples" / "longcat_lion" / "ci" / "ci.yaml"
    )
    expected_model_root = "/path/to/longcat-lion-checkpoint"
    assert manifest.runtime.model_ready_checks == [f"{expected_model_root}/config.json"]
    for deployment_id in ("local", "chunk_local"):
        start = manifest.deployments[deployment_id].nodes[0].start
        assert f'OMNI_FLOW_MODEL_ROOT="{expected_model_root}"' in start

    functional = next(
        suite for suite in manifest.suites if suite.id == "chunk_multimodal_functional"
    )
    performance = next(
        suite for suite in manifest.suites if suite.id == "chunk_multimodal_perf"
    )

    assert {run.id for run in functional.runs} == {
        "image_stream_segmented",
        "audio_stream_segmented",
    }
    for run in functional.runs:
        assert "--backend longcat-lion-chunk" in run.command
        assert _default_integer(run.command, "--limit") == 16
        assert _model_concurrency(run.command) == 8
        assert run.dataset in {"realworldqa", "librispeech_asr"}

    assert {tuple(run.input_modalities) for run in performance.runs} == {
        ("text", "image"),
        ("text", "audio"),
    }
    for run in performance.runs:
        assert run.case_type == "performance"
        assert run.input_transport == "raw"
        assert run.output_modalities == ["text"]
        assert run.performance is not None and run.performance.blocking
        assert _default_integer(run.command, "--limit") == 16
        assert _model_concurrency(run.command) == 8
        assert "--backend longcat-lion-chunk" in run.command

    installer = (
        ROOT / "omni_flow" / "examples" / "longcat_lion" / "install.sh"
    ).read_text()
    assert "python-rapidjson==${PYTHON_RAPIDJSON_VERSION}" in installer
    assert "import rapidjson" in installer


def test_tts_pairwise_catalogs_force_long_codec_streams() -> None:
    cases = {
        "qwen3_tts": "OMNI_FLOW_TTS_TEXT_CATALOG",
        "longcat_next": "LONGCAT_NEXT_TTS_PROMPT_CATALOG",
    }
    for model, catalog_env in cases.items():
        catalog_path = (
            ROOT / "omni_flow" / "examples" / model / "ci/cases/tts_prompts.txt"
        )
        prompts = [line for line in catalog_path.read_text().splitlines() if line]
        assert len(prompts) == len(set(prompts)) == 32
        assert min(map(len, prompts)) >= 90
        assert all(prompt.count("。") >= 3 for prompt in prompts)

        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / model / "ci" / "ci.yaml"
        )
        pairwise_runs = [
            run
            for suite in manifest.suites
            for run in suite.runs
            if any(
                evaluator.kind == "asr_pairwise_judge"
                for evaluator in run.assertions.evaluators
            )
        ]
        assert len(pairwise_runs) == 1
        assert catalog_env in pairwise_runs[0].command
        if model == "longcat_next":
            assert "LONGCAT_NEXT_TTS_MAX_NEW_TOKENS=2048" in pairwise_runs[0].command

    qwen_manifest = load_manifest(
        ROOT / "omni_flow" / "examples" / "qwen3_tts" / "ci" / "ci.yaml"
    )
    qwen_pairwise = next(
        run
        for suite in qwen_manifest.suites
        for run in suite.runs
        if any(
            evaluator.kind == "asr_pairwise_judge"
            for evaluator in run.assertions.evaluators
        )
    )
    # Long prompts must exercise one continuous codec-token generation.  Text
    # segmentation creates independent generations and decoder states, which
    # can introduce audible speaker/prosody jumps at the concatenation points.
    assert "OMNI_FLOW_TTS_SEED=42" in qwen_pairwise.command
    assert "OMNI_FLOW_TTS_SPLIT_GRANULARITY=none" in qwen_pairwise.command
    assert "OMNI_FLOW_TTS_MAX_SEGMENT_CHARS=0" in qwen_pairwise.command

    qwen_long_request = (
        ROOT / "omni_flow" / "examples" / "qwen3_tts" / "long_request.sh"
    ).read_text()
    assert "OMNI_FLOW_TTS_SPLIT_GRANULARITY=none" in qwen_long_request
    assert "OMNI_FLOW_TTS_MAX_SEGMENT_CHARS=0" in qwen_long_request
    assert "OMNI_FLOW_TTS_INITIAL_CODEC_CHUNK_FRAMES=5" in qwen_long_request


def test_tts_pairwise_audio_baselines_are_complete_and_content_addressed() -> None:
    cases = {
        "qwen3_tts": (
            "tts_perf/baseline",
            "qwen3_tts/ci/cases/tts_prompts.txt",
        ),
        "longcat_next": (
            "voice_clone_tts/baseline",
            "longcat_next/ci/cases/tts_prompts.txt",
        ),
    }
    for model, (baseline_suffix, catalog_suffix) in cases.items():
        baseline_root = (
            ROOT
            / "omni_flow"
            / "examples"
            / model
            / "ci"
            / "baselines"
            / "pairwise"
            / baseline_suffix
        )
        manifest = json.loads((baseline_root / "artifacts.json").read_text())
        catalog = (
            (ROOT / "omni_flow" / "examples" / catalog_suffix).read_text().splitlines()
        )

        assert manifest["modality"] == "audio"
        assert manifest["sample_count"] == len(manifest["samples"]) == 16
        assert [sample["prompt"] for sample in manifest["samples"]] == catalog[:16]
        assert [sample["reference"] for sample in manifest["samples"]] == catalog[:16]
        assert len({sample["sample_id"] for sample in manifest["samples"]}) == 16
        assert len({sample["sha256"] for sample in manifest["samples"]}) == 16

        for sample in manifest["samples"]:
            audio_path = baseline_root / sample["path"]
            payload = audio_path.read_bytes()
            assert len(payload) == sample["size_bytes"]
            assert hashlib.sha256(payload).hexdigest() == sample["sha256"]
            with wave.open(str(audio_path), "rb") as reader:
                assert reader.getnframes() > 0
                assert reader.getframerate() > 0
        self_compare = json.loads((baseline_root / "self_compare.json").read_text())
        assert self_compare["passed"] is True
        assert self_compare["sample_count"] == 16
        assert self_compare["decision_counts"]["equal"] == 16


def test_longcat_image_pairwise_baseline_is_fixed16_and_content_addressed() -> None:
    baseline_root = (
        ROOT / "omni_flow/examples/longcat_next/ci/baselines/pairwise/"
        "image_generation/baseline"
    )
    manifest = json.loads((baseline_root / "artifacts.json").read_text())
    catalog = (
        ROOT / "omni_flow/examples/longcat_next/ci/cases/image_generation_prompts.txt"
    ).read_text().splitlines()

    assert manifest["modality"] == "image"
    assert manifest["sample_count"] == len(manifest["samples"]) == 16
    assert [sample["prompt"] for sample in manifest["samples"]] == catalog[:16]
    assert len({sample["sample_id"] for sample in manifest["samples"]}) == 16
    assert len({sample["sha256"] for sample in manifest["samples"]}) == 16
    for sample in manifest["samples"]:
        image_path = baseline_root / sample["path"]
        payload = image_path.read_bytes()
        assert len(payload) == sample["size_bytes"]
        assert hashlib.sha256(payload).hexdigest() == sample["sha256"]
        with Image.open(image_path) as image:
            image.verify()
    self_compare = json.loads((baseline_root / "self_compare.json").read_text())
    assert self_compare["passed"] is True
    assert self_compare["sample_count"] == 16
    assert self_compare["decision_counts"]["equal"] == 16


def test_target_pr_smoke_suites_cover_core_request_paths() -> None:
    expected = {
        "qwen3_asr": {"asr_smoke"},
        "qwen3_tts": {"tts_smoke"},
        "longcat_next": {"understanding_smoke"},
    }
    for name, suite_ids in expected.items():
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        selected = {suite.id for suite in manifest.suites if suite.trigger == "pr"}
        assert suite_ids <= selected


def test_target_baseline_bootstrap_selects_every_suite_for_four_models() -> None:
    config = yaml.safe_load((ROOT / "omni_flow/ci/pipeline.yaml").read_text())
    discovered = discover_example_stages(ROOT, config["discovery"])
    selected, _, mode = select_discovered_stages(
        discovered,
        model_names=BASELINE_BOOTSTRAP_MODELS,
    )

    assert mode == "explicit_filter"
    assert {item["name"] for item in selected} == set(BASELINE_BOOTSTRAP_MODELS)
    for name in BASELINE_BOOTSTRAP_MODELS:
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        assert {item["suite"] for item in selected if item["name"] == name} == {
            suite.id for suite in manifest.suites
        }


def test_target_models_have_fixed16_c8_accuracy_and_performance_rerun_contracts() -> None:
    for name in BASELINE_BOOTSTRAP_MODELS:
        manifest = load_manifest(
            ROOT / "omni_flow" / "examples" / name / "ci" / "ci.yaml"
        )
        accuracy_runs = []
        performance_runs = []
        for suite in manifest.suites:
            plan = build_execution_plan(
                manifest, suite.level, suite_ids=[suite.id]
            ).suites[0]
            for run in plan.run_instances:
                if run.case_type == "accuracy":
                    accuracy_runs.append(run)
                if run.performance is not None:
                    performance_runs.append(run)
        assert accuracy_runs, f"{name} has no accuracy rerun"
        assert performance_runs, f"{name} has no performance rerun"
        for run in (*accuracy_runs, *performance_runs):
            command = run.command or ""
            assert _model_concurrency(command) == 8
            option = next(
                item for item in ("--requests", "--limit", "--total-sessions")
                if item in command
            )
            assert _default_integer(command, option) == 16


def test_qwen3_vl_judge_uses_run_owned_media_and_bounded_mr_chunks() -> None:
    start = (ROOT / "omni_flow/examples/qwen3_vl/start.sh").read_text()
    resource = yaml.safe_load(
        (ROOT / "omni_flow/examples/qwen3_vl/resource.yaml").read_text()
    )

    assert (
        'OMNI_FLOW_MEDIA_ROOT="${OMNI_FLOW_MEDIA_ROOT:-'
        '${OMNI_FLOW_SHM_PREFIX}/media}"' in start
    )
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory["transfer_engine_chunk_size_limit_gb"] == 4
