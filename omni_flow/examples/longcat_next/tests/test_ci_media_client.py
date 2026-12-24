import base64
import json
import wave
from pathlib import Path

import pytest
from PIL import Image

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.examples.longcat_next.request import media_client as ci_media_client


ROOT = Path(__file__).parents[1]


class _Response:
    elapsed_ms = 10.0
    first_output_ms = 3.0

    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 800)


@pytest.mark.parametrize("kind,suffix,key,mime", [
    ("image", ".png", "image_url", "image/png"),
    ("audio", ".wav", "audio_url", "audio/wav"),
])
@pytest.mark.parametrize("tokens", [None, 0, 324])
def test_media_client_requires_and_decodes_generation_output(
    kind, suffix, key, mime, tokens, tmp_path, monkeypatch,
):
    source = tmp_path / f"service{suffix}"
    if kind == "image":
        Image.new("RGB", (10, 9), "green").save(source)
    else:
        _write_wav(source)
    monkeypatch.setattr(
        ci_media_client,
        "open_response",
        lambda *request, **kwargs: _Response({
            "usage": {"completion_tokens": tokens},
            "choices": [{"message": {"content": [{
                "type": key,
                key: {"url": f"data:{mime};base64,{base64.b64encode(source.read_bytes()).decode()}"},
            }]}}],
        }),
    )
    destination = tmp_path / f"request/output{suffix}"
    report = ci_media_client.send(
        url="http://unused/v1/chat/completions",
        payload={"meta": {}, "input_params": {"input_request": {"messages": []}}},
        media_kind=kind,
        output_media=destination,
    )
    assert report["passed"] is True
    if tokens is None:
        assert "output_tokens" not in report
    else:
        assert report["output_tokens"] == tokens
    assert destination.is_file()
    if kind == "audio":
        assert report["audio_duration_s"] == pytest.approx(0.1)
        assert report["audio_rtf"] > 0


def test_media_client_rejects_completion_without_media(monkeypatch):
    monkeypatch.setattr(
        ci_media_client,
        "open_response",
        lambda *_request, **kwargs: _Response({"choices": [{"message": {"content": ""}}]}),
    )
    with pytest.raises(RuntimeError, match="without OpenAI image content"):
        ci_media_client.send(
            url="http://unused/v1/chat/completions",
            payload={"meta": {}, "input_params": {"input_request": {"messages": []}}},
            media_kind="image",
            output_media=None,
        )


def test_openai_payload_selects_public_generation_model():
    native = {
        "meta": {"session_id": "session"},
        "input_params": {"input_request": {
            "messages": [{"role": "user", "content": "hello"}],
            "sampling_params": {"sampling_seed": 7},
        }},
    }
    payload = ci_media_client.openai_payload(native, "image")
    assert payload["model"] == "longcat-next-image"
    assert payload["metadata"] == {"session_id": "session"}
    assert payload["sampling_params"]["sampling_seed"] == 7


def test_image_and_tts_generation_coverage_and_warmup_contracts():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    assert "OMNI_FLOW_MODEL_HIDDEN_SIZE=3072" in (
        manifest.deployments["local"].nodes[0].start
    )
    tasks = {task.id: task for task in manifest.coverage.tasks}
    assert tasks["image_understanding"].tiers.functional.status == "covered"
    assert tasks["text_chat"].tiers.functional.status == "covered"
    assert tasks["audio_understanding"].tiers.functional.status == "covered"
    image_generation = tasks["image_generation"]
    assert image_generation.support_status == "supported"
    assert image_generation.tiers.functional.status == "covered"
    assert image_generation.tiers.performance.status == "covered"
    speech_generation = tasks["speech_generation"]
    assert speech_generation.support_status == "supported"
    assert speech_generation.tiers.functional.status == "planned"
    assert speech_generation.tiers.functional.candidate_runs == [
        "media_generation_functional/voice_clone_tts"
    ]
    assert speech_generation.tiers.performance.status == "covered"
    assert speech_generation.tiers.performance.runs == [
        "media_generation_perf/voice_clone_tts_load"
    ]
    assert set(speech_generation.input_signature.modalities) == {"text", "audio"}

    smoke = build_execution_plan(manifest, "smoke")
    assert {run.run_id for suite in smoke.suites for run in suite.run_instances} == {
        "audio_understanding", "image_generation", "text_chat", "voice_clone_tts",
    }
    functional_generation = {
        run.run_id: run
        for suite in smoke.suites
        for run in suite.run_instances
        if suite.suite.id == "media_generation_functional"
    }
    assert set(functional_generation) == {"image_generation", "voice_clone_tts"}
    assert {
        evaluator.kind
        for run in functional_generation.values()
        for evaluator in run.assertions.evaluators
    } == {"vision_judge", "asr_judge"}
    assert all(
        evaluator.all_media and evaluator.blocking and evaluator.concurrency == 1
        for run in functional_generation.values()
        for evaluator in run.assertions.evaluators
    )
    assert all(
        "pairwise" not in evaluator.kind
        for run in functional_generation.values()
        for evaluator in run.assertions.evaluators
    )
    assert "command_stress.py" not in functional_generation["image_generation"].command
    assert "generated.png" in functional_generation["image_generation"].command
    perf = build_execution_plan(manifest, "perf")
    pairwise = {}
    for suite in perf.suites:
        for run in suite.run_instances:
            assert run.performance.warmup.minimum_successes == 1
            assert "--warmup" in run.command
            if suite.suite.id == "media_generation_perf":
                assert "{request_dir}" in run.command
                assert "--require-file" in run.command
            for evaluator in run.assertions.evaluators:
                if evaluator.kind == "vision_pairwise_judge":
                    pairwise[evaluator.id] = evaluator

    performance_pairwise = pairwise["image_generation_perf_pairwise_judge"]
    for suite in perf.suites:
        if suite.suite.id == "media_generation_perf":
            for run in suite.run_instances:
                assert "--metric output_tokens=output_tokens" in run.command
                assert run.performance.metrics["output_tokens"].path == "output_tokens"
    assert performance_pairwise.pairwise_sample_count == 16
    assert performance_pairwise.concurrency == 8
    assert performance_pairwise.all_media is True
    image_perf = next(
        run
        for suite in perf.suites
        for run in suite.run_instances
        if run.run_id == "image_generation_load"
    )
    assert 'env "PROMPT=' not in image_perf.command
    assert "prompt.txt" in image_perf.command
    assert {item.kind for item in image_perf.assertions.evaluators} == {
        "vision_pairwise_judge"
    }


def test_image_generation_fixed16_uses_distinct_versioned_prompts():
    prompts = [
        line.strip()
        for line in (ROOT / "ci/cases/image_generation_prompts.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    script = (ROOT / "request/request_img_gen.sh").read_text(encoding="utf-8")

    assert len(prompts) >= 16
    assert len(set(prompts[:16])) == 16
    assert "OMNI_STRESS_REQUEST_ID" in script
    assert "PROMPT_INDEX" in script
    assert "prompt.txt" in script


def test_tts_script_defaults_to_classified_asset():
    source = (ROOT / "request/request_aud_tts.sh").read_text(encoding="utf-8")
    assert "../assets/spk_syn.wav" in source
    assert "../../asset/audio/speaker_reference.wav" not in source
    assert "media_client.py" in source
    assert "OUTPUT_MEDIA" in source and "RESULT_JSON" in source


def test_audio_decoder_cuda_graph_validation_is_stability_not_accuracy():
    manifest = load_manifest(ROOT / "ci/ci.yaml")
    deployment = manifest.deployments["decoder_graph_local"]
    assert deployment.managed_redis is False
    assert len(deployment.nodes) == 1
    assert deployment.nodes[0].lifecycle == "resource_only"
    assert deployment.nodes[0].resources.accelerator_count == 1

    suite = next(
        item
        for item in manifest.suites
        if item.id == "audio_decoder_cuda_graph_stability"
    )
    assert suite.level == "stability"
    assert suite.deployment == "decoder_graph_local"
    assert len(suite.runs) == 1
    run = suite.runs[0]
    assert run.case_type == "functional"
    assert "-m omni_flow.examples.longcat_next.tools.audio_decoder_graph_accuracy" in (
        run.command
    )
    assert "--capture-mel" in run.command
    assert "--min-cosine 0.999" in run.command
    assert run.output_modalities == ["text"]
    evaluator = run.assertions.evaluators[0]
    assert evaluator.kind == "direct_score"
    assert evaluator.blocking is True
    assert evaluator.tolerance.absolute_floor == pytest.approx(0.999)

    task = next(
        item
        for item in manifest.coverage.tasks
        if item.id == "audio_decoder_cuda_graph_equivalence"
    )
    assert task.tiers.accuracy.status == "not_applicable"
    assert task.tiers.functional.status == "covered"
    assert task.tiers.performance.status == "not_applicable"
