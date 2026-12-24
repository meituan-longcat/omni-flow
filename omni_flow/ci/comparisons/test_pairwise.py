from __future__ import annotations

import hashlib
import base64
import re
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from omni_flow.ci.manifest import EvaluatorSpec
from omni_flow.ci.comparisons.artifacts import (
    capture_artifact_manifest,
    write_retained_case_manifest,
)
from omni_flow.ci.evaluators import _judge_request_spec, _judge_response_text
from omni_flow.ci.comparisons.pairwise import (
    _aggregate,
    _parse_decision,
    _require_candidate_prerequisite,
    _vision_content,
    load_pairwise_prompt,
    run_pairwise_judge,
)
from omni_flow.ci import run_deferred_judges


def _mock_native(monkeypatch, *, judge=None, audio=None):
    """Stub one completed native batch while retaining pure scoring assertions."""
    invocations=[]
    def run(groups,warmup,**options):
        assert not warmup
        invocations.append(dict(options,groups=groups))
        rows=[]
        for group in groups:
            for request in group:
                index=len(rows);body=request["body"]
                if request["headers"].get("content-type",request["headers"].get("Content-Type","")).startswith("multipart/"):
                    filename=re.search(rb'filename="([^"]+)"',body).group(1).decode()
                    text=audio(None,Path(filename))
                    value={"text":text}
                else:
                    text=judge(None,json.loads(body)["messages"])
                    value={"choices":[{"message":{"content":text}}]}
                start=1_000_000+index*10_000
                rows.append(dict(id=f"requests-{index}",lane=0,start_ns=start,headers_ns=start+10,
                    terminal_ns=start+1000,drained_ns=start+1000,status=200,error=None,
                    events=[dict(observed_ns=start+1000,data_base64=base64.b64encode(json.dumps(value).encode()).decode())]))
        return dict(requests=rows,warmup=[],passed=True,timing_identity="rust-client-send-to-drain-v1",
            clock="CLOCK_MONOTONIC/client-host/ns",arrival_schedule="bounded-ordered-sequences-v1",client_sha256="fixture",
            raw_events_file="fixture-events.json",errors=[],not_started_request_count=0,
            measured_started_ns=rows[0]["start_ns"],measured_drained_ns=rows[-1]["drained_ns"])
    monkeypatch.setattr("omni_flow.ci.comparisons.pairwise.run_sequences",run)
    return invocations


def _mock_judge(monkeypatch,reply):return _mock_native(monkeypatch,judge=reply)
def _mock_audio(monkeypatch,reply):return _mock_native(monkeypatch,audio=reply)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(
    root: Path, *, modality: str, samples: list[tuple[str, Path, str]]
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for sample_id, source, reference in samples:
        target = root / source.name
        if source.resolve() != target.resolve():
            target.write_bytes(source.read_bytes())
        records.append(
            {
                "sample_id": sample_id,
                "path": target.name,
                "sha256": _sha256(target),
                "reference": reference,
                "prompt": f"generation prompt for {sample_id}",
            }
        )
    path = root / "artifacts.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "modality": modality,
                "samples": records,
            }
        ),
        encoding="utf-8",
    )
    return path


def _spec(kind: str, *, count: int = 1, protocol: str = "openai_chat") -> EvaluatorSpec:
    return EvaluatorSpec(
        id="pairwise",
        kind=kind,
        endpoint="http://judge.invalid/v1",
        protocol=protocol,
        model="judge",
        model_revision="f" * 40,
        metric="wer" if kind.startswith("asr") else None,
        baseline_manifest="baseline.json",
        pairwise_sample_count=count,
        all_media=True,
        concurrency=1,
        blocking=True,
    )


def test_vision_content_labels_video_frames_with_normalized_progress(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "omni_flow.ci.comparisons.pairwise.sample_video_frames",
        lambda _path, sample_size: SimpleNamespace(
            frame_count=5,
            frames=(
                (0, np.zeros((2, 2, 3), dtype=np.uint8)),
                (4, np.zeros((2, 2, 3), dtype=np.uint8)),
            ),
        ),
    )

    content = _vision_content(tmp_path / "sample.mp4", sample_size=2)

    assert content[0]["text"] == "Frame 0/4 (0.0% elapsed):"
    assert content[2]["text"] == "Frame 4/4 (100.0% elapsed):"


def test_vision_pairwise_reverses_order_and_reports_candidate_win(
    tmp_path, monkeypatch
):
    baseline_image = tmp_path / "baseline.png"
    candidate_image = tmp_path / "candidate.png"
    Image.new("RGB", (4, 4), "red").save(baseline_image)
    Image.new("RGB", (4, 4), "green").save(candidate_image)
    baseline = _manifest(
        tmp_path / "base",
        modality="image",
        samples=[
            ("sample-001", baseline_image, "make it green"),
        ],
    )
    candidate = _manifest(
        tmp_path / "test",
        modality="image",
        samples=[
            ("sample-001", candidate_image, "make it green"),
        ],
    )
    responses = iter(
        (
            '{"decision":"B","reason":"green is better"}',
            '{"decision":"A","reason":"green is better"}',
        )
    )
    _mock_judge(monkeypatch, lambda spec, messages: next(responses))
    summary = tmp_path / "summary.json"
    summary.write_text('{"verdict":"passed"}', encoding="utf-8")
    output = tmp_path / "report.json"

    report = run_pairwise_judge(
        spec=_spec("vision_pairwise_judge"),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=output,
        prerequisite_summary=summary,
    )

    assert report["passed"] is True
    assert report["decision_counts"] == {
        "baseline": 0,
        "candidate": 1,
        "equal": 0,
        "inconsistent": 0,
    }


def test_pairwise_compares_declared_prefix_of_larger_measured_batch(
    tmp_path, monkeypatch
):
    baseline_image = tmp_path / "baseline.png"
    candidate_image = tmp_path / "candidate.png"
    extra_image = tmp_path / "extra.png"
    Image.new("RGB", (4, 4), "red").save(baseline_image)
    Image.new("RGB", (4, 4), "green").save(candidate_image)
    Image.new("RGB", (4, 4), "blue").save(extra_image)
    baseline = _manifest(
        tmp_path / "base-prefix",
        modality="image",
        samples=[("sample-001", baseline_image, "make it green")],
    )
    candidate = _manifest(
        tmp_path / "candidate-batch",
        modality="image",
        samples=[
            ("sample-001", candidate_image, "make it green"),
            ("sample-002", extra_image, "make it blue"),
        ],
    )
    responses = iter(
        (
            '{"decision":"B","reason":"green is better"}',
            '{"decision":"A","reason":"green is better"}',
        )
    )
    _mock_judge(monkeypatch, lambda spec, messages: next(responses))

    output = tmp_path / "prefix-report.json"
    report = run_pairwise_judge(
        spec=_spec("vision_pairwise_judge", count=1),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=output,
    )

    assert report["passed"] is True
    assert report["sample_count"] == 1
    assert [item["sample_id"] for item in report["samples"]] == ["sample-001"]
    assert report["first_position_selection_rate"] == 0.5
    assert report["position_bias"] == 0.0
    prompt_contract = report["judge"]["prompt_contract"]
    assert prompt_contract["profile"] == "qwen_vl_pairwise_v1"
    assert prompt_contract["decision_policy"] == "model_choice"
    assert prompt_contract["allowed_decisions"] == ["A", "B", "A==B"]
    assert len(prompt_contract["template_sha256"]) == 64
    sample = report["samples"][0]
    assert sample["forward"]["decision"] == "B"
    assert sample["reverse"]["decision"] == "A"
    assert sample["forward"]["request"]
    rendered_prompt = sample["forward"]["request"]["prompt"]
    assert "make it green" in rendered_prompt
    # A speech transcript can differ from the generation instructions. Vision
    # comparisons need both, in both A/B orders, from the immutable manifest.
    for order in ("forward", "reverse"):
        assert "generation prompt for sample-001" in sample[order]["request"]["prompt"]
        assert "make it green" in sample[order]["request"]["prompt"]
    assert "{reference}" not in rendered_prompt
    assert '"A==B"' in rendered_prompt
    assert sample["forward"]["response"].startswith("{")
    assert json.loads(output.read_text()) == report


def test_asr_pairwise_byte_identical_audio_is_deterministically_equal(
    tmp_path, monkeypatch
):
    audio = tmp_path / "same.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(bytes([1, 0]) * 160)
    baseline = _manifest(
        tmp_path / "base-identical-audio",
        modality="audio",
        samples=[("sample-000", audio, "immutable transcript")],
    )
    candidate = _manifest(
        tmp_path / "test-identical-audio",
        modality="audio",
        samples=[("sample-000", audio, "immutable transcript")],
    )

    def unexpected_transcription(*_args, **_kwargs):
        raise AssertionError("byte-identical audio must not be retranscribed")

    _mock_audio(monkeypatch, unexpected_transcription)
    report = run_pairwise_judge(
        spec=_spec("asr_pairwise_judge", count=1, protocol="openai_audio"),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "identical-audio-report.json",
    )

    assert report["passed"] is True
    assert report["decision_counts"] == {
        "baseline": 0,
        "candidate": 0,
        "equal": 1,
        "inconsistent": 0,
    }
    assert report["samples"][0]["identity_short_circuit"] is True


def test_asr_pairwise_rejects_candidate_prompt_mismatch(tmp_path):
    audio = tmp_path / "same.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(bytes([1, 0]) * 160)
    baseline = _manifest(
        tmp_path / "base-audio-prompt",
        modality="audio",
        samples=[("sample-000", audio, "immutable transcript")],
    )
    candidate = _manifest(
        tmp_path / "test-audio-prompt",
        modality="audio",
        samples=[("sample-000", audio, "immutable transcript")],
    )
    value = json.loads(candidate.read_text(encoding="utf-8"))
    value["samples"][0]["prompt"] = "a different generation prompt"
    candidate.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="different immutable generation prompts"):
        run_pairwise_judge(
            spec=_spec("asr_pairwise_judge", count=1, protocol="openai_audio"),
            baseline_manifest=baseline,
            candidate_manifest=candidate,
            output_path=tmp_path / "mismatched-audio-prompt-report.json",
        )


def test_vision_pairwise_byte_identical_artifacts_are_deterministically_equal(
    tmp_path, monkeypatch
):
    image = tmp_path / "same.png"
    Image.new("RGB", (4, 4), "green").save(image)
    baseline = _manifest(
        tmp_path / "base-identical",
        modality="image",
        samples=[("sample-001", image, "make it green")],
    )
    candidate = _manifest(
        tmp_path / "test-identical",
        modality="image",
        samples=[("sample-001", image, "make it green")],
    )
    _mock_judge(monkeypatch, lambda _spec, _messages: pytest.fail("identical media must not call judge"))

    report = run_pairwise_judge(
        spec=_spec("vision_pairwise_judge"),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "identical-report.json",
    )

    assert report["passed"] is True
    assert report["decision_counts"]["equal"] == 1
    assert report["first_position_selection_rate"] == 0.5
    sample = report["samples"][0]
    assert sample["identity_short_circuit"] is True
    assert sample["forward"]["identity_short_circuit"] is True
    assert sample["reverse"]["identity_short_circuit"] is True
    assert sample["forward"]["decision"] == "A==B"
    assert sample["reverse"]["decision"] == "A==B"


def test_pairwise_quick_profile_matches_release_baseline_prefix(tmp_path, monkeypatch):
    images = []
    for index, color in enumerate(("red", "green", "blue")):
        image = tmp_path / f"sample-{index}.png"
        Image.new("RGB", (4, 4), color).save(image)
        images.append(image)
    baseline = _manifest(
        tmp_path / "release-baseline",
        modality="image",
        samples=[
            (f"request-{index:06d}", image, f"make sample {index}")
            for index, image in enumerate(images)
        ],
    )
    candidate = _manifest(
        tmp_path / "quick-candidate",
        modality="image",
        samples=[
            (f"request-{index:06d}", image, f"make sample {index}")
            for index, image in enumerate(images[:2])
        ],
    )
    _mock_judge(monkeypatch, lambda _spec, _messages: pytest.fail("identical media must not call judge"))

    report = run_pairwise_judge(
        spec=_spec("vision_pairwise_judge", count=2),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "quick-prefix-report.json",
    )

    assert report["passed"] is True
    assert report["sample_count"] == 2
    assert [sample["sample_id"] for sample in report["samples"]] == [
        "request-000000",
        "request-000001",
    ]


def test_deferred_runner_executes_retained_vision_pairwise_contract(
    tmp_path, monkeypatch
):
    baseline_image = tmp_path / "baseline.png"
    Image.new("RGB", (4, 4), "red").save(baseline_image)
    baseline = _manifest(
        tmp_path / "baseline",
        modality="image",
        samples=[("sample-000000", baseline_image, "make it green")],
    )
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/local/quality/suite/run/iteration-001/case"
    candidate_image = case_dir / "outputs/images/candidate.png"
    candidate_image.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), "green").save(candidate_image)
    write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="image",
        records=[
            {
                "path": candidate_image.relative_to(run_root).as_posix(),
                "sha256": _sha256(candidate_image),
                "source_path": "functional/generated.png",
                "phase": "direct",
            }
        ],
        source_run_id="candidate-001",
        reference="make it green",
        prompt="generation prompt for sample-000000",
    )
    deferred = case_dir / "metrics/deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    spec = _spec("vision_pairwise_judge").model_copy(
        update={"baseline_manifest": str(baseline)}
    )
    deferred.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "pending",
                "evaluators": [spec.model_dump(mode="json")],
                "retained_artifact_manifests": ["deferred-image-artifacts.json"],
            }
        ),
        encoding="utf-8",
    )
    responses = iter(("B", "A"))
    _mock_judge(monkeypatch, lambda _spec, _messages: next(responses))
    output = tmp_path / "judge-summary.json"

    report = run_deferred_judges.run(
        SimpleNamespace(
            kind="vision-pairwise",
            run_root=[str(run_root)],
            endpoint="http://judge.invalid/v1",
            protocol="openai_chat",
            model_revision="f" * 40,
            tag="pairwise-final",
            output=str(output),
        )
    )

    assert report["failed_count"] == 0
    result = json.loads(
        (case_dir / "metrics/deferred-evaluations-pairwise-final.json").read_text()
    )
    evaluation = result["evaluations"][0]
    assert evaluation["passed"] is True
    assert evaluation["score"] == 1.0
    assert evaluation["accuracy_eligible"] is True
    assert evaluation["actual"]["decision_counts"]["candidate"] == 1


def test_deferred_runner_does_not_block_on_report_only_pairwise_failure(
    tmp_path, monkeypatch
):
    baseline_image = tmp_path / "baseline.png"
    Image.new("RGB", (4, 4), "green").save(baseline_image)
    baseline = _manifest(
        tmp_path / "baseline",
        modality="image",
        samples=[("sample-000000", baseline_image, "make it green")],
    )
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/local/quality/suite/run/iteration-001/case"
    candidate_image = case_dir / "outputs/images/candidate.png"
    candidate_image.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), "red").save(candidate_image)
    write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="image",
        records=[
            {
                "path": candidate_image.relative_to(run_root).as_posix(),
                "sha256": _sha256(candidate_image),
                "source_path": "functional/generated.png",
                "phase": "direct",
            }
        ],
        source_run_id="candidate-001",
        reference="make it green",
        prompt="generation prompt for sample-000000",
    )
    deferred = case_dir / "metrics/deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    spec = _spec("vision_pairwise_judge").model_copy(
        update={"baseline_manifest": str(baseline), "blocking": False}
    )
    deferred.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "pending",
                "evaluators": [spec.model_dump(mode="json")],
                "retained_artifact_manifests": ["deferred-image-artifacts.json"],
            }
        ),
        encoding="utf-8",
    )
    responses = iter(("A", "B"))
    _mock_judge(monkeypatch, lambda _spec, _messages: next(responses))

    report = run_deferred_judges.run(
        SimpleNamespace(
            kind="vision-pairwise",
            run_root=[str(run_root)],
            endpoint="http://judge.invalid/v1",
            protocol="openai_chat",
            model_revision="f" * 40,
            tag="pairwise-final",
            output=str(tmp_path / "judge-summary.json"),
        )
    )

    assert report["failed_count"] == 0
    result = json.loads(
        (case_dir / "metrics/deferred-evaluations-pairwise-final.json").read_text()
    )
    assert result["passed"] is True
    assert result["report_only_failures"] == 1
    assert result["evaluations"][0]["passed"] is False


def test_deferred_vision_pairwise_selects_the_baseline_video_modality(tmp_path):
    case_dir = tmp_path / "case"
    deferred = case_dir / "metrics/deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    manifest = case_dir / "deferred-video-artifacts.json"
    manifest.write_text(
        json.dumps({"schema_version": "1.0", "modality": "video", "samples": []}),
        encoding="utf-8",
    )
    payload = {"retained_artifact_manifests": [manifest.name]}

    selected = run_deferred_judges._candidate_manifest(
        deferred,
        payload,
        "vision_pairwise_judge",
        "video",
    )

    assert selected == manifest.resolve()
    with pytest.raises(ValueError, match="retained image manifest"):
        run_deferred_judges._candidate_manifest(
            deferred,
            payload,
            "vision_pairwise_judge",
            "image",
        )


def test_deferred_direct_vision_uses_authoritative_accuracy_provenance(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/local/perf/suite/run/case"
    image = case_dir / "outputs/generated.png"
    image.parent.mkdir(parents=True)
    (case_dir / "provenance.json").write_text(
        json.dumps({"case_type": "accuracy", "accuracy_eligible": True}),
        encoding="utf-8",
    )
    Image.new("RGB", (4, 4), "green").save(image)
    retained = case_dir / "deferred-image-artifacts.json"
    retained.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "modality": "image",
                "samples": [
                    {
                        "path": "outputs/generated.png",
                        "sha256": _sha256(image),
                        "size_bytes": image.stat().st_size,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    spec = EvaluatorSpec(
        id="vision",
        kind="vision_judge",
        endpoint="http://judge.invalid/v1",
        protocol="openai_chat",
        model="judge",
        model_revision="f" * 40,
        all_media=True,
        blocking=True,
        reference="make it green",
        quality_dimensions=["prompt_alignment", "visual_quality"],
        tolerance={"absolute_floor": 0.6},
    )
    deferred = case_dir / "metrics/deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    deferred.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "pending",
                "evaluators": [spec.model_dump(mode="json")],
                "retained_artifact_manifests": [retained.name],
            }
        ),
        encoding="utf-8",
    )

    def fake_evaluate(_specs, context):
        assert context.case_type == "accuracy"
        assert context.accuracy_eligible is True
        return {
            "schema_version": "1.0",
            "passed": True,
            "report_only_failures": 0,
            "evaluations": [
                {
                    "id": "vision",
                    "kind": "vision_judge",
                    "blocking": True,
                    "passed": True,
                    "score": 1.0,
                    "case_type": context.case_type,
                    "synthetic": False,
                    "accuracy_eligible": context.accuracy_eligible,
                }
            ],
        }

    monkeypatch.setattr(run_deferred_judges, "evaluate", fake_evaluate)
    run_deferred_judges.run(
        SimpleNamespace(
            kind="vision",
            run_root=[str(run_root)],
            endpoint="http://judge.invalid/v1",
            protocol="openai_chat",
            model_revision="f" * 40,
            tag="vision-final",
            output=str(tmp_path / "judge-summary.json"),
        )
    )

    result = json.loads(
        (case_dir / "metrics/deferred-evaluations-vision-final.json").read_text()
    )
    assert result["evaluations"][0]["accuracy_eligible"] is True


def test_asr_pairwise_transcribes_each_artifact_once_and_allows_equal(
    tmp_path, monkeypatch
):
    baseline_wav = tmp_path / "baseline.wav"
    candidate_wav = tmp_path / "candidate.wav"
    for path, byte in ((baseline_wav, 1), (candidate_wav, 2)):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(bytes([byte, 0]) * 160)
    baseline = _manifest(
        tmp_path / "base",
        modality="audio",
        samples=[
            ("sample-001", baseline_wav, "hello world"),
        ],
    )
    candidate = _manifest(
        tmp_path / "test",
        modality="audio",
        samples=[
            ("sample-001", candidate_wav, "hello world"),
        ],
    )
    calls = []

    def transcribe(spec, path):
        assert path.name not in calls
        calls.append(path.name)
        return "hello world"

    _mock_audio(monkeypatch, transcribe)
    report = run_pairwise_judge(
        spec=_spec("asr_pairwise_judge", protocol="openai_audio"),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "report.json",
    )

    assert calls == ["baseline.wav", "candidate.wav"]
    assert report["passed"] is True
    assert report["decision_counts"]["equal"] == 1
    assert report["first_position_selection_rate"] == 0.5
    assert report["samples"][0]["forward"]["decision"] == "A==B"
    assert report["samples"][0]["reverse"]["decision"] == "A==B"
    assert report["judge"]["prompt_contract"]["profile"] == "qwen_asr_pairwise_v1"
    assert (
        report["judge"]["prompt_contract"]["decision_policy"] == "reference_error_rate"
    )


def test_asr_pairwise_cer_ignores_punctuation_only_differences(tmp_path, monkeypatch):
    baseline_wav = tmp_path / "baseline-punctuation.wav"
    candidate_wav = tmp_path / "candidate-punctuation.wav"
    for path, byte in ((baseline_wav, 1), (candidate_wav, 2)):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(bytes([byte, 0]) * 160)
    reference = "你好，世界。"
    baseline = _manifest(
        tmp_path / "base-punctuation",
        modality="audio",
        samples=[("sample-001", baseline_wav, reference)],
    )
    candidate = _manifest(
        tmp_path / "test-punctuation",
        modality="audio",
        samples=[("sample-001", candidate_wav, reference)],
    )
    transcripts = {
        "baseline-punctuation.wav": "你好，世界。",
        "candidate-punctuation.wav": "你好。世界，",
    }
    _mock_audio(monkeypatch, lambda _spec, path: transcripts[path.name])
    spec = _spec("asr_pairwise_judge", protocol="openai_audio").model_copy(
        update={"metric": "cer"}
    )

    report = run_pairwise_judge(
        spec=spec,
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "punctuation-report.json",
    )

    assert report["passed"] is True
    assert report["decision_counts"]["equal"] == 1
    assert report["samples"][0]["forward"]["response"]["first_error_rate"] == 0.0
    assert report["samples"][0]["forward"]["response"]["second_error_rate"] == 0.0


def test_asr_pairwise_processes_32_samples_in_both_orders(tmp_path, monkeypatch):
    baseline_samples = []
    candidate_samples = []
    for index in range(32):
        sample_id = f"sample-{index:03d}"
        baseline_wav = tmp_path / f"baseline-{index:03d}.wav"
        candidate_wav = tmp_path / f"candidate-{index:03d}.wav"
        for path, byte in ((baseline_wav, 1), (candidate_wav, 2)):
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(bytes([byte, 0]) * 16)
        baseline_samples.append((sample_id, baseline_wav, "hello world"))
        candidate_samples.append((sample_id, candidate_wav, "hello world"))

    baseline = _manifest(
        tmp_path / "base-32", modality="audio", samples=baseline_samples
    )
    candidate = _manifest(
        tmp_path / "test-32", modality="audio", samples=candidate_samples
    )
    calls = []
    def transcribe(spec, path):
        calls.append(path.name)
        return "hello world"

    invocations=_mock_audio(monkeypatch, transcribe)
    pass  # Native concurrency is asserted from the immutable batch plan.
    monkeypatch.setenv("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS", "1")
    report = run_pairwise_judge(
        spec=_spec("asr_pairwise_judge", count=32, protocol="openai_audio"),
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=tmp_path / "report-32.json",
    )

    assert report["passed"] is True
    assert report["sample_count"] == 32
    assert report["decision_counts"] == {
        "baseline": 0,
        "candidate": 0,
        "equal": 32,
        "inconsistent": 0,
    }
    assert len(calls) == 64
    assert [call["concurrency"] for call in invocations] == [1]
    assert len(invocations[0]["groups"])==32
    assert all(len(group)==2 for group in invocations[0]["groups"])
    assert report["first_position_selection_rate"] == 0.5
    assert report["position_bias"] == 0.0


def test_pairwise_rejects_repeated_generation_prompts(tmp_path):
    baseline_samples = []
    candidate_samples = []
    for index in range(2):
        baseline_image = tmp_path / f"baseline-duplicate-{index}.png"
        candidate_image = tmp_path / f"candidate-duplicate-{index}.png"
        Image.new("RGB", (4, 4), "red").save(baseline_image)
        Image.new("RGB", (4, 4), "green").save(candidate_image)
        sample_id = f"sample-{index:03d}"
        baseline_samples.append((sample_id, baseline_image, "same request"))
        candidate_samples.append((sample_id, candidate_image, "same request"))
    baseline = _manifest(
        tmp_path / "base-duplicate", modality="image", samples=baseline_samples
    )
    candidate = _manifest(
        tmp_path / "test-duplicate", modality="image", samples=candidate_samples
    )
    for manifest in (baseline, candidate):
        value = json.loads(manifest.read_text(encoding="utf-8"))
        for sample in value["samples"]:
            sample["prompt"] = "repeated generation prompt"
        manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="generation prompts must be distinct"):
        run_pairwise_judge(
            spec=_spec("vision_pairwise_judge", count=2),
            baseline_manifest=baseline,
            candidate_manifest=candidate,
            output_path=tmp_path / "duplicate-report.json",
        )


def test_prompt_profiles_are_versioned_and_replaceable(tmp_path):
    default = load_pairwise_prompt(kind="vision_pairwise_judge")
    assert default.profile == "qwen_vl_pairwise_v1"
    assert default.allowed_decisions == ("A", "B", "A==B")
    assert "{reference}" in default.prompt
    assert "a difference in degree on that attribute" in default.prompt
    assert "visibly absent" in default.prompt
    assert len(default.config_sha256 or "") == 64

    custom = tmp_path / "prompts.yaml"
    custom.write_text(
        """\
schema_version: "1.0"
defaults:
  vision_pairwise_judge: replacement_vl_v1
profiles:
  replacement_vl_v1:
    kind: vision_pairwise_judge
    decision_policy: model_choice
    allowed_decisions: [A, B, A==B]
    prompt: "Compare {reference}; return A, B, or A==B."
""",
        encoding="utf-8",
    )
    replacement = load_pairwise_prompt(kind="vision_pairwise_judge", config_path=custom)
    assert replacement.profile == "replacement_vl_v1"
    assert replacement.prompt.startswith("Compare {reference}")
    assert replacement.config_sha256 != default.config_sha256


def test_prompt_profile_rejects_a_changed_decision_vocabulary(tmp_path):
    config = tmp_path / "prompts.yaml"
    config.write_text(
        """\
schema_version: "1.0"
defaults:
  vision_pairwise_judge: invalid_v1
profiles:
  invalid_v1:
    kind: vision_pairwise_judge
    decision_policy: model_choice
    allowed_decisions: [A, B, tie]
    prompt: "Compare {reference}."
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly A, B, and A==B"):
        load_pairwise_prompt(kind="vision_pairwise_judge", config_path=config)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"decision":"A"}', "A"),
        ('{"decision":"B"}', "B"),
        ('{"decision":"A == B"}', "A==B"),
    ],
)
def test_parse_decision_accepts_only_three_states(raw, expected):
    assert _parse_decision(raw)[0] == expected


@pytest.mark.parametrize(
    "raw", ['{"decision":"tie"}', '{"decision":"C"}', "maybe A or B"]
)
def test_parse_decision_rejects_ambiguous_or_unknown_states(raw):
    with pytest.raises(ValueError, match="exactly A, B, or A==B"):
        _parse_decision(raw)


def test_aggregate_combines_ab_ba_votes_instead_of_discarding_inconsistency():
    spec = _spec("vision_pairwise_judge", count=2)
    report = _aggregate(
        spec,
        [
            {
                # The judge picks the first position in both orders: one vote
                # for baseline and one for candidate after physical mapping.
                "forward": {"decision": "A"},
                "reverse": {"decision": "A"},
                "order_consistent": False,
            },
            {
                # Candidate wins in both orders.
                "forward": {"decision": "B"},
                "reverse": {"decision": "A"},
                "order_consistent": True,
                "physical_decision": "candidate",
            },
        ],
    )
    assert report["passed"] is True
    assert report["decision_counts"]["inconsistent"] == 1
    assert report["vote_counts"] == {"baseline": 1, "candidate": 3, "equal": 0}
    assert report["candidate_win_rate"] == 0.75
    assert report["diagnostics"]["order_consistency"] is False
    assert report["diagnostics"]["position_bias"] is False


def test_aggregate_requires_strict_candidate_majority_after_ab_ba():
    spec = _spec("vision_pairwise_judge")
    report = _aggregate(
        spec,
        [
            {
                "forward": {"decision": "A"},
                "reverse": {"decision": "A"},
                "order_consistent": False,
            }
        ],
    )

    assert report["passed"] is False
    assert report["candidate_win_rate"] == 0.5
    assert report["checks"]["candidate_vote_majority"] is False


def test_aggregate_allows_explicit_stochastic_noninferiority_floor():
    results = []
    results.extend(
        {
            "forward": {"decision": "B"},
            "reverse": {"decision": "A"},
            "order_consistent": True,
            "physical_decision": "candidate",
        }
        for _ in range(6)
    )
    results.extend(
        {
            "forward": {"decision": "A"},
            "reverse": {"decision": "B"},
            "order_consistent": True,
            "physical_decision": "baseline",
        }
        for _ in range(7)
    )
    results.extend(
        {
            "forward": {"decision": "A==B"},
            "reverse": {"decision": "A==B"},
            "order_consistent": True,
            "physical_decision": "equal",
        }
        for _ in range(3)
    )
    strict = _spec("asr_pairwise_judge", count=16)
    assert _aggregate(strict, results)["passed"] is False

    noninferiority = _spec("asr_pairwise_judge", count=16)
    noninferiority.pairwise_min_candidate_win_rate = 0.4375
    report = _aggregate(noninferiority, results)
    assert report["candidate_win_rate"] == 0.46875
    assert report["passed"] is True
    assert report["thresholds"]["candidate_win_rate"] == ">=0.4375"


def test_candidate_prerequisite_and_artifact_hash_fail_closed(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2), "red").save(image)
    baseline = _manifest(
        tmp_path / "base",
        modality="image",
        samples=[
            ("sample-001", image, "red"),
        ],
    )
    candidate = _manifest(
        tmp_path / "test",
        modality="image",
        samples=[
            ("sample-001", image, "red"),
        ],
    )
    summary = tmp_path / "summary.json"
    summary.write_text('{"verdict":"failed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="prerequisite did not pass"):
        run_pairwise_judge(
            spec=_spec("vision_pairwise_judge"),
            baseline_manifest=baseline,
            candidate_manifest=candidate,
            output_path=tmp_path / "report.json",
            prerequisite_summary=summary,
        )
    value = json.loads(candidate.read_text())
    value["samples"][0]["sha256"] = "0" * 64
    candidate.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        run_pairwise_judge(
            spec=_spec("vision_pairwise_judge"),
            baseline_manifest=baseline,
            candidate_manifest=candidate,
            output_path=tmp_path / "report.json",
        )


def test_pairwise_accepts_only_a_fully_released_deferred_candidate(tmp_path):
    summary = tmp_path / "summary.json"
    candidate = {
        "verdict": "planned",
        "failure": None,
        "judge_phase": {"mode": "deferred_candidate", "pending": True},
        "suites": [
            {
                "verdict": "passed",
                "runs": [
                    {"run_instance_id": "quality.generated.001", "verdict": "passed"}
                ],
            }
        ],
        "cleanup": {"passed": True},
        "managed_redis": {"enabled": False, "status": "not_required"},
        "owned_shm": {"enabled": True, "status": "stopped"},
        "owned_ray_tmp": {"enabled": True, "status": "stopped"},
    }
    summary.write_text(json.dumps(candidate), encoding="utf-8")

    _require_candidate_prerequisite(summary)

    candidate["owned_shm"]["status"] = "running"
    summary.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="prerequisite did not pass"):
        _require_candidate_prerequisite(summary)


def test_capture_artifact_manifest_copies_and_refuses_overwrite(tmp_path):
    image = tmp_path / "source.png"
    Image.new("RGB", (3, 3), "blue").save(image)
    rows = tmp_path / "samples.jsonl"
    rows.write_text(
        json.dumps(
            {
                "sample_id": "sample/001",
                "path": image.name,
                "reference": "blue square",
                "prompt": "draw blue",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "retained"

    manifest = capture_artifact_manifest(
        samples_path=rows,
        output_dir=output_dir,
        modality="image",
        source_run_id="candidate-001",
    )

    value = json.loads(manifest.read_text())
    retained = output_dir / value["samples"][0]["path"]
    assert retained.read_bytes() == image.read_bytes()
    assert value["samples"][0]["sha256"] == _sha256(image)
    assert value["source_run_id"] == "candidate-001"
    with pytest.raises(FileExistsError, match="already exists"):
        capture_artifact_manifest(
            samples_path=rows,
            output_dir=output_dir,
            modality="image",
            source_run_id="candidate-002",
        )


def test_write_retained_case_manifest_preserves_measured_request_ids(tmp_path):
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/suite/case"
    output_dir = case_dir / "outputs/images"
    output_dir.mkdir(parents=True)
    records = []
    for request_id, color in ((7, "red"), (8, "blue")):
        target = output_dir / f"image-{request_id}.png"
        Image.new("RGB", (3, 3), color).save(target)
        records.append(
            {
                "path": target.relative_to(run_root).as_posix(),
                "sha256": _sha256(target),
                "source_path": (
                    f"service_outputs/run/request-{request_id:06d}/generated.png"
                ),
                "phase": "measured",
            }
        )

    manifest_path = write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="image",
        records=records,
        source_run_id="candidate-001:suite.case.001",
        reference="draw the requested object",
        prompt="choose better prompt alignment",
        measured_only=True,
    )

    manifest = json.loads(manifest_path.read_text())
    assert [sample["sample_id"] for sample in manifest["samples"]] == [
        "request-000007",
        "request-000008",
    ]
    assert all(not Path(sample["path"]).is_absolute() for sample in manifest["samples"])
    assert manifest["samples"][0]["reference"] == "draw the requested object"


def test_write_retained_case_manifest_uses_request_prompt_record(tmp_path):
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/suite/case"
    request_dir = case_dir / "service_outputs/run/request-000003"
    request_dir.mkdir(parents=True)
    source = request_dir / "generated.png"
    Image.new("RGB", (3, 3), "blue").save(source)
    (request_dir / "prompt.txt").write_text(
        "a unique blue lighthouse\n", encoding="utf-8"
    )
    canonical = case_dir / "outputs/images/image.png"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(source.read_bytes())

    manifest_path = write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="image",
        records=[
            {
                "path": canonical.relative_to(run_root).as_posix(),
                "sha256": _sha256(canonical),
                "source_path": source.relative_to(run_root).as_posix(),
                "phase": "measured",
            }
        ],
        source_run_id="candidate-prompts",
        reference="static fallback",
        measured_only=True,
    )

    sample = json.loads(manifest_path.read_text())["samples"][0]
    assert sample["sample_id"] == "request-000003"
    assert sample["reference"] == "a unique blue lighthouse"
    assert sample["prompt"] == "a unique blue lighthouse"
    assert sample["reference_source"].endswith("request-000003/prompt.txt")


def test_write_retained_case_manifest_keeps_prompt_and_reference_separate(tmp_path):
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/suite/case"
    request_dir = case_dir / "service_outputs/run/request-000004"
    request_dir.mkdir(parents=True)
    source = request_dir / "reply.wav"
    source.write_bytes(b"audio-payload")
    (request_dir / "prompt.txt").write_text("speak as a calm guide\n", encoding="utf-8")
    (request_dir / "reference.txt").write_text(
        "the generated speech transcript\n", encoding="utf-8"
    )
    canonical = case_dir / "outputs/audio/reply.wav"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(source.read_bytes())

    manifest_path = write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="audio",
        records=[
            {
                "path": canonical.relative_to(run_root).as_posix(),
                "sha256": _sha256(canonical),
                "source_path": source.relative_to(run_root).as_posix(),
                "phase": "measured",
            }
        ],
        source_run_id="candidate-audio",
        reference="static fallback",
        measured_only=True,
    )

    sample = json.loads(manifest_path.read_text())["samples"][0]
    assert sample["sample_id"] == "request-000004"
    assert sample["prompt"] == "speak as a calm guide"
    assert sample["reference"] == "the generated speech transcript"
    assert sample["reference_source"].endswith("request-000004/reference.txt")


def test_write_retained_case_manifest_preserves_catalog_identity_and_language(tmp_path):
    run_root = tmp_path / "run"
    case_dir = run_root / "cases/model/suite/case"
    request_dir = case_dir / "service_outputs/request-000000"
    request_dir.mkdir(parents=True)
    source = request_dir / "reply.wav"
    source.write_bytes(b"audio-payload")
    (request_dir / "prompt.txt").write_text("hello\n", encoding="utf-8")
    (request_dir / "reference.txt").write_text("hello\n", encoding="utf-8")
    (request_dir / "metadata.json").write_text(
        json.dumps(
            {
                "sample_id": "fleurs-en_us-example",
                "language": "en",
                "speaker_id": "speaker-7",
                "source_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    canonical = case_dir / "outputs/audio/reply.wav"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(source.read_bytes())

    manifest_path = write_retained_case_manifest(
        case_dir=case_dir,
        run_root=run_root,
        modality="audio",
        records=[
            {
                "path": canonical.relative_to(run_root).as_posix(),
                "sha256": _sha256(canonical),
                "source_path": source.relative_to(run_root).as_posix(),
                "phase": "measured",
            }
        ],
        source_run_id="candidate-audio",
        measured_only=True,
    )

    sample = json.loads(manifest_path.read_text())["samples"][0]
    assert sample["sample_id"] == "fleurs-en_us-example"
    assert sample["language"] == "en"
    assert sample["speaker_id"] == "speaker-7"
    assert sample["metadata"]["source_sha256"] == "a" * 64


def test_write_retained_case_manifest_rejects_warmup_media(tmp_path):
    run_root = tmp_path / "run"
    case_dir = run_root / "case"
    output = case_dir / "outputs/images/image.png"
    output.parent.mkdir(parents=True)
    Image.new("RGB", (2, 2), "green").save(output)
    with pytest.raises(ValueError, match="measured request directories"):
        write_retained_case_manifest(
            case_dir=case_dir,
            run_root=run_root,
            modality="image",
            records=[
                {
                    "path": output.relative_to(run_root).as_posix(),
                    "sha256": _sha256(output),
                    "source_path": "service_outputs/warmup-000001/generated.png",
                    "phase": "direct",
                }
            ],
            source_run_id="candidate-001",
            measured_only=True,
        )


def test_openai_judge_prepares_nonstreaming_json_and_pure_response_text():
    spec=_spec("vision_pairwise_judge",protocol="openai_chat")
    request=_judge_request_spec(spec,[{"role":"user","content":"choose"}])
    assert json.loads(request["body"])["stream"] is False
    assert request["framing"]=="json" and request["terminal"] is None
    assert _judge_response_text({"choices":[{"message":{"content":"A"}}]})=="A"


def test_judge_specs_reject_non_openai_protocols():
    with pytest.raises(ValueError, match="openai_chat.*openai_audio"):
        _spec("vision_pairwise_judge", protocol="omniflow")
    with pytest.raises(ValueError, match="openai_chat.*openai_audio"):
        _spec("asr_pairwise_judge", protocol="ndjson")
