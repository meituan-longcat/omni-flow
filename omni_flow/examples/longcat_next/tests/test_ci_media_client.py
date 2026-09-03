import json
import wave
from pathlib import Path

import pytest
from PIL import Image

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.examples.longcat_next.request import media_client as ci_media_client


ROOT = Path(__file__).parents[1]


class _Response:
    def __init__(self, frames):
        self.frames = [(json.dumps(frame) + "\n").encode() for frame in frames]

    def __enter__(self):
        return iter(self.frames)

    def __exit__(self, *_args):
        return False


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 800)


@pytest.mark.parametrize("kind,suffix,key", [
    ("image", ".png", "image_file"),
    ("audio", ".wav", "audio_file"),
])
def test_media_client_requires_and_decodes_generation_output(
    kind, suffix, key, tmp_path, monkeypatch,
):
    source = tmp_path / f"service{suffix}"
    if kind == "image":
        Image.new("RGB", (10, 9), "green").save(source)
    else:
        _write_wav(source)
    monkeypatch.setattr(
        ci_media_client.urllib.request,
        "urlopen",
        lambda _request: _Response([
            {"kind": "wait", "data": {"output_tokens": [1]}},
            {"kind": "wait", "data": {"output_tokens": [2]}},
            {"kind": "finish", "data": {key: str(source)}},
        ]),
    )
    destination = tmp_path / f"request/output{suffix}"
    report = ci_media_client.send(
        url="http://unused/request",
        payload={"name": "send_request"},
        media_kind=kind,
        output_media=destination,
    )
    assert report["passed"] is True
    assert report["output_tokens"] == 2
    assert report["tpot_ms"] >= 0
    assert destination.is_file()
    if kind == "audio":
        assert report["audio_duration_s"] == pytest.approx(0.1)
        assert report["audio_rtf"] > 0


def test_media_client_rejects_terminal_frame_without_media(monkeypatch):
    monkeypatch.setattr(
        ci_media_client.urllib.request,
        "urlopen",
        lambda _request: _Response([{"kind": "finish", "data": {}}]),
    )
    with pytest.raises(RuntimeError, match="without a image path"):
        ci_media_client.send(
            url="http://unused/request",
            payload={"name": "send_request"},
            media_kind="image",
            output_media=None,
        )


def test_media_client_rejects_non_object_protocol_data(monkeypatch):
    monkeypatch.setattr(
        ci_media_client.urllib.request,
        "urlopen",
        lambda _request: _Response([
            {"kind": "wait", "data": []},
            {"kind": "finish", "data": {}},
        ]),
    )
    with pytest.raises(StreamProtocolError, match="wait frame data must be an object"):
        ci_media_client.send(
            url="http://unused/request", payload={},
            media_kind="image", output_media=None,
        )


def test_media_client_tpot_excludes_first_batch_and_terminal_delay(
    tmp_path, monkeypatch,
):
    source = tmp_path / "service.png"
    Image.new("RGB", (10, 9), "green").save(source)
    monkeypatch.setattr(
        ci_media_client.urllib.request,
        "urlopen",
        lambda _request: _Response([
            {"kind": "wait", "data": {"output_tokens": [1, 2]}},
            {"kind": "wait", "data": {"output_tokens": [3, 4, 5]}},
            {
                "kind": "finish",
                "data": {
                    "image_file": str(source),
                    "full_output_tokens": [1, 2, 3, 4, 5],
                },
            },
        ]),
    )
    clock = iter((100.0, 100.01, 100.07, 100.50))
    monkeypatch.setattr(ci_media_client.time, "perf_counter", lambda: next(clock))

    report = ci_media_client.send(
        url="http://unused/request",
        payload={},
        media_kind="image",
        output_media=None,
    )

    assert report["output_tokens"] == 5
    assert report["tpot_ms"] == pytest.approx(20.0)
    assert report["output_throughput_tokens_s"] == pytest.approx(50.0)
    assert report["e2e_ms"] == pytest.approx(500.0)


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
