from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from PIL import Image

from omni_flow.ci.comparisons.artifacts import capture_artifact_manifest
from omni_flow.examples.benchmark.utils import image_generation
from omni_flow.examples.benchmark.utils import image_generation_backends as backends


def _args(output: Path, **overrides) -> argparse.Namespace:
    values = {
        "dataset": "fixture_t2i",
        "backend": "omniflow",
        "omniflow_task": "generate",
        "url": "http://127.0.0.1:8181/request",
        "run_name": "candidate",
        "output_dir": output,
        "limit": 2,
        "offset": 0,
        "concurrency": 2,
        "warmup": 1,
        "height": 6,
        "width": 8,
        "steps": 30,
        "guidance_scale": 2.5,
        "seed_base": 42,
        "selection_manifest": None,
        "timeout": 1800.0,
        "resume": False,
        "repeat_to_limit": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _samples() -> list[image_generation.GenerationSample]:
    return [
        image_generation.GenerationSample("sample-1", "a red cube", {"group": "one"}),
        image_generation.GenerationSample("sample-2", "a blue sphere", {"group": "two"}),
    ]


def test_payload_matches_omniflow_image_generation_contract():
    request = backends.GenerationRequest(
        prompt=_samples()[0].prompt,
        session_id="benchmark-sample-1",
        height=512,
        width=768,
        steps=30,
        guidance_scale=2.5,
        seed=123,
        timeout_s=1800,
    )
    payload = backends.OmniFlowBackend.payload(request)

    assert payload["input_params"]["task"] == "generate"
    assert payload["input_params"]["persist_history"] is False
    assert payload["input_params"]["bot_task"] == "image"
    assert payload["input_params"]["messages"] == [
        {"role": "user", "content": "a red cube"}
    ]
    assert payload["input_params"]["diffusion_params"] == {
        "height": 512,
        "width": 768,
        "num_inference_steps": 30,
        "guidance_scale": 2.5,
        "seed": 123,
        "cfg_distilled": False,
    }


def test_payload_keeps_editing_images_in_input_order(tmp_path: Path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.jpg"
    third = tmp_path / "third.png"
    Image.new("RGB", (3, 2), "red").save(first)
    Image.new("RGB", (3, 2), "blue").save(second)
    Image.new("RGB", (3, 2), "green").save(third)
    request = backends.GenerationRequest(
        prompt="combine the subjects",
        session_id="edit-sample",
        height=512,
        width=512,
        steps=30,
        guidance_scale=2.5,
        seed=123,
        timeout_s=1800,
        task="auto_split",
        input_images=(first, second, third),
    )

    payload = backends.OmniFlowBackend.payload(request)

    content = payload["input_params"]["messages"][0]["content"]
    assert [part["type"] for part in content] == [
        "image_url", "image_url", "image_url", "text"
    ]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[2]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[3] == {"type": "text", "text": "combine the subjects"}
    assert payload["input_params"]["task"] == "auto_split"
    assert payload["input_params"]["bot_task"] == "think_recaption"
    assert payload["input_params"]["use_system_prompt"] == "en_unified"
    assert payload["input_params"]["infer_align_image_size"] is True
    assert payload["input_params"]["sampling_params"] == {
        "max_new_tokens": 2048,
        "temperature": 0.0,
    }
    assert payload["input_params"]["diffusion_params"]["cfg_distilled"] is False


def test_backend_records_streamed_auto_split_text(tmp_path: Path, monkeypatch):
    generated = tmp_path / "server-output.png"
    Image.new("RGB", (8, 6), "green").save(generated)
    frames = [
        {"kind": "ack", "data": {"task": "auto_split"}},
        {"kind": "wait", "data": {"output_text": "first "}},
        {"kind": "wait", "data": {"output_text": "second"}},
        {
            "kind": "finish",
            "data": {
                "image_path": str(generated),
                "full_output_text": "canonical CoT",
            },
        },
    ]

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def __iter__(self):
            return iter(
                (json.dumps(frame).encode("utf-8") + b"\n") for frame in frames
            )

    monkeypatch.setattr(backends.urllib.request, "urlopen", lambda *_args, **_kwargs: Response())
    request = backends.GenerationRequest(
        prompt="edit",
        session_id="edit-text",
        height=6,
        width=8,
        steps=30,
        guidance_scale=2.5,
        seed=42,
        timeout_s=1800,
        task="auto_split",
    )

    result = backends.OmniFlowBackend().generate(
        url="http://localhost/request",
        request=request,
        output_path=tmp_path / "result.png",
    )

    assert result.output_text == "canonical CoT"


def test_frozen_selection_reuses_exact_samples_and_rejects_prompt_drift(
    tmp_path: Path,
):
    samples = _samples()
    manifest = tmp_path / "selection.json"
    image_generation.atomic_write_json(
        manifest, image_generation.selection_contract("fixture_t2i", samples, seed_base=42)
    )

    selected = image_generation.select_from_manifest(
        manifest,
        dataset="fixture_t2i",
        available_samples=list(reversed(samples)),
        seed_base=42,
    )

    assert [sample.sample_id for sample in selected] == ["sample-1", "sample-2"]
    changed = [image_generation.GenerationSample("sample-1", "changed prompt", {"group": "one"})]
    try:
        image_generation.select_from_manifest(
            manifest,
            dataset="fixture_t2i",
            available_samples=[*changed, samples[1]],
            seed_base=42,
        )
    except ValueError as error:
        assert "sample changed" in str(error)
    else:
        raise AssertionError("prompt drift must be rejected")


def test_selection_repeats_deterministically_and_manifest_reconstructs_repeats(
    tmp_path: Path,
):
    samples = _samples()
    selected = image_generation.select_samples(samples, offset=0, limit=5, repeat_to_limit=True)

    assert [sample.sample_id for sample in selected] == [
        "sample-1",
        "sample-2",
        "sample-1--repeat-0001",
        "sample-2--repeat-0001",
        "sample-1--repeat-0002",
    ]
    assert [sample.prompt for sample in selected] == [
        "a red cube",
        "a blue sphere",
        "a red cube",
        "a blue sphere",
        "a red cube",
    ]
    manifest = tmp_path / "selection.json"
    image_generation.atomic_write_json(
        manifest, image_generation.selection_contract("fixture_t2i", selected, seed_base=42)
    )

    restored = image_generation.select_from_manifest(
        manifest,
        dataset="fixture_t2i",
        available_samples=list(reversed(samples)),
        seed_base=42,
    )

    assert restored == selected


def test_runner_writes_pairwise_samples_and_performance_summary(
    tmp_path: Path, monkeypatch
):
    calls: list[tuple[str, backends.GenerationRequest, Path]] = []

    class FakeBackend:
        def generate(self, *, url, request, output_path):
            calls.append((url, request, output_path))
            Image.new("RGB", (8, 6), "red").save(output_path)
            return backends.GenerationResult(
                e2e_ms=25.0,
                ttft_ms=20.0,
                media_bytes=output_path.stat().st_size,
                width=8,
                height=6,
            )

    monkeypatch.setitem(backends.BACKENDS, "omniflow", FakeBackend())
    output = tmp_path / "run"

    status = image_generation.run(_args(output), _samples())

    samples = [
        json.loads(line)
        for line in (output / "generated-samples.jsonl").read_text().splitlines()
    ]
    summary = json.loads((output / "summary.json").read_text())
    records = [
        json.loads(line)
        for line in (output / "generation-results.jsonl").read_text().splitlines()
    ]
    assert status == 0
    assert len(calls) == 3
    assert all(call[0] == "http://127.0.0.1:8181/request" for call in calls)
    assert [row["sample_id"] for row in samples] == ["sample-1", "sample-2"]
    assert all(row["reference"] == row["prompt"] for row in samples)
    assert all(not Path(row["path"]).is_absolute() for row in samples)
    assert all((output / row["path"]).is_file() for row in samples)
    assert len({row["seed"] for row in records}) == 2
    assert summary["sample_count"] == summary["success_count"] == 2
    assert summary["concurrency"] == 2
    assert summary["warmup_success_count"] == 1
    assert summary["warmup_failure_count"] == 0
    assert summary["warmup_excluded_from_measurement"] is True
    assert summary["measurement_policy"] == {
        "warmup_excluded_from_samples": True,
        "warmup_excluded_from_wall_time": True,
        "measured_request_count": 2,
        "measured_concurrency": 2,
    }
    assert summary["request_duration_ms"]["p50"] == 25.0
    assert summary["request_throughput_rps"] > 0

    retained = capture_artifact_manifest(
        samples_path=output / "generated-samples.jsonl",
        output_dir=tmp_path / "retained",
        modality="image",
        source_run_id="candidate",
    )
    retained_payload = json.loads(retained.read_text())
    assert retained_payload["sample_count"] == 2


def test_runner_prepares_and_records_editing_inputs(tmp_path: Path, monkeypatch):
    seen_inputs: list[tuple[Path, ...]] = []

    class FakeBackend:
        def generate(self, *, url, request, output_path):
            seen_inputs.append(request.input_images)
            Image.new("RGB", (4, 4), "green").save(output_path)
            return backends.GenerationResult(
                e2e_ms=10.0,
                ttft_ms=8.0,
                media_bytes=output_path.stat().st_size,
                width=4,
                height=4,
            )

    def prepare(samples, output_dir):
        output_dir.mkdir()
        source = output_dir / "source.png"
        Image.new("RGB", (4, 4), "white").save(source)
        return [replace(sample, input_images=(source,)) for sample in samples]

    monkeypatch.setitem(backends.BACKENDS, "omniflow", FakeBackend())
    ci_output = tmp_path / "ci-output"
    output = ci_output / "benchmark"
    args = _args(output, limit=1, warmup=0, height=4, width=4)

    assert image_generation.run(args, _samples(), prepare) == 0

    rows = [
        json.loads(line)
        for line in (output / "generated-samples.jsonl").read_text().splitlines()
    ]
    assert seen_inputs == [(output / "inputs/source.png",)]
    assert rows[0]["input_paths"] == ["inputs/source.png"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["input_image_count_distribution"] == {"1": 1}


def test_resume_reuses_matching_run_and_rejects_configuration_drift(
    tmp_path: Path, monkeypatch
):
    calls = 0

    class FakeBackend:
        def generate(self, *, url, request, output_path):
            nonlocal calls
            calls += 1
            Image.new("RGB", (4, 4), "blue").save(output_path)
            return backends.GenerationResult(
                e2e_ms=10.0,
                ttft_ms=8.0,
                media_bytes=output_path.stat().st_size,
                width=4,
                height=4,
            )

    monkeypatch.setitem(backends.BACKENDS, "omniflow", FakeBackend())
    output = tmp_path / "resume-run"
    args = _args(
        output,
        limit=1,
        warmup=0,
        height=4,
        width=4,
    )

    assert image_generation.run(args, _samples()) == 0
    assert calls == 1
    args.resume = True
    assert image_generation.run(args, _samples()) == 0
    assert calls == 1
    args.steps = 31
    try:
        image_generation.run(args, _samples())
    except ValueError as error:
        assert "configuration differs" in str(error)
    else:
        raise AssertionError("configuration drift must be rejected")
    assert calls == 1
