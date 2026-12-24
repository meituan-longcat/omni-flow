from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from PIL import Image
from omni_flow.ci.benchmark.test_native_client import endpoint
import base64

from omni_flow.ci.comparisons.artifacts import capture_artifact_manifest
from omni_flow.ci.benchmark.utils import image_generation
from omni_flow.ci.benchmark.utils import image_generation_backends as backends


def _args(output: Path, **overrides) -> argparse.Namespace:
    values = {
        "dataset": "fixture_t2i",
        "backend": "openai",
        "task": "generate",
        "url": "http://127.0.0.1:8181/v1/chat/completions",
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


def test_payload_matches_openai_image_generation_contract():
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
    payload = backends.OpenAIBackend.payload(request)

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

    payload = backends.OpenAIBackend.payload(request)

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


def test_backend_records_streamed_auto_split_text(tmp_path: Path):
    import base64
    generated=tmp_path/"server-output.png"
    Image.new("RGB",(8,6),"green").save(generated)
    values=[{"choices":[{"delta":{"content":"first "}}]},
            {"choices":[{"delta":{"content":"second"}}]},
            {"choices":[{"delta":{"content":[{"type":"image_url","image_url":{"url":str(generated)}}]},"finish_reason":"stop"}]}]
    encoded=[json.dumps(v).encode() for v in values]+[b"[DONE]"]
    row=dict(start_ns=0,drained_ns=5,error=None,events=[dict(observed_ns=index+1,data_base64=base64.b64encode(value).decode()) for index,value in enumerate(encoded)])
    result=backends.OpenAIBackend.evaluate_native(row,tmp_path/"result.png")
    assert result.output_text=="first second"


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


def test_runner_writes_pairwise_samples_and_performance_summary(tmp_path: Path, endpoint):
    url, calls = endpoint
    output = tmp_path / "run"
    assert image_generation.run(_args(output, url=url, served_model="fixture"), _samples()) == 0
    samples = [json.loads(line) for line in (output / "generated-samples.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    records = [json.loads(line) for line in (output / "generation-results.jsonl").read_text().splitlines()]
    assert len(calls) == 3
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
    assert summary["request_duration_ms"]["p50"] > 0
    assert summary["request_throughput_rps"] > 0
    from omni_flow.ci.runner import _validate_measured_client_report
    assert _validate_measured_client_report(summary["native_client"]) == 2
    retained = capture_artifact_manifest(samples_path=output / "generated-samples.jsonl",
        output_dir=tmp_path / "retained", modality="image", source_run_id="candidate")
    assert json.loads(retained.read_text())["sample_count"] == 2


def test_runner_prepares_and_records_editing_inputs(tmp_path: Path, endpoint):
    url, calls = endpoint
    def prepare(samples, output_dir):
        output_dir.mkdir()
        source = output_dir / "source.png"
        Image.new("RGB", (4, 4), "white").save(source)
        return [replace(sample, input_images=(source,)) for sample in samples]
    output = tmp_path / "ci-output/benchmark"
    args = _args(output, url=url, served_model="fixture", limit=1, warmup=0, height=4, width=4)
    assert image_generation.run(args, _samples(), prepare) == 0
    assert len(calls) == 1
    content = calls[0][0]["omni_input"]["messages"][0]["content"]
    assert base64.b64decode(content[0]["image_url"]["url"].split(",",1)[1]) == (output / "inputs/source.png").read_bytes()
    rows = [json.loads(line) for line in (output / "generated-samples.jsonl").read_text().splitlines()]
    assert rows[0]["input_paths"] == ["inputs/source.png"]
    assert json.loads((output / "summary.json").read_text())["input_image_count_distribution"] == {"1": 1}


def test_resume_reuses_matching_run_and_rejects_configuration_drift(tmp_path: Path, endpoint):
    url, calls = endpoint
    output = tmp_path / "resume-run"
    args = _args(output, url=url, served_model="fixture", limit=1, warmup=0, height=4, width=4)
    assert image_generation.run(args, _samples()) == 0
    assert len(calls) == 1
    args.resume = True
    assert image_generation.run(args, _samples()) == 0
    assert len(calls) == 1
    args.steps = 31
    try:
        image_generation.run(args, _samples())
    except ValueError as error:
        assert "configuration differs" in str(error)
    else:
        raise AssertionError("configuration drift must be rejected")
    assert len(calls) == 1


def test_explicit_model_binding_skips_discovery_and_does_not_mutate_shared_backend(monkeypatch):
    def unexpected_discovery(url):
        raise AssertionError("explicit model must not issue discovery IO")

    monkeypatch.setattr(backends, "discover_model", unexpected_discovery)
    shared = backends.OpenAIBackend()
    first = shared.bind("http://unused/v1/chat/completions", model="generation")
    second = shared.bind("http://unused/v1/chat/completions", model="editing")
    assert first.model == "generation"
    assert second.model == "editing"
    assert shared.model is None


def test_partial_resume_keeps_prior_native_evidence_and_measures_only_new_io(tmp_path,endpoint,monkeypatch):
    url,calls=endpoint
    original=backends.OpenAIBackend.evaluate_native
    failed=False
    def evaluate(self,row,target):
        nonlocal failed
        if target.name=='sample-2.png' and not failed:
            failed=True
            raise ValueError('one output failed semantic validation')
        return original(row,target)
    monkeypatch.setattr(backends.OpenAIBackend,'evaluate_native',evaluate)
    output=tmp_path/'partial'
    args=_args(output,url=url,served_model='fixture',warmup=0)
    assert image_generation.run(args,_samples())==1
    evidence=output/'native/events.json'
    retained=evidence.read_bytes()
    assert len(calls)==2
    args.resume=True
    assert image_generation.run(args,_samples())==0
    assert len(calls)==3
    summary=json.loads((output/'summary.json').read_text())
    assert summary['success_count']==2 and summary['resumed_success_count']==1
    assert summary['native_client']['requests']==1
    assert Path(summary['native_client']['raw_events_file'])!=evidence
    assert evidence.read_bytes()==retained
