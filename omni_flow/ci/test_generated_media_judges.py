from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import wave
from pathlib import Path

import pytest
from PIL import Image

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.evaluators import (
    EvaluationContext,
    _aggregate_media_judgements,
    evaluate,
)
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.manifest import (
    EvaluatorSpec,
    ManifestError,
    load_manifest,
    Manifest,
)
from omni_flow.ci.manual_review import merge_manual_reviews, write_manual_review
from omni_flow.ci.media import canonicalize_audio, snapshot_media
from omni_flow.ci.runner import SuiteRunner
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.test_native_judges import judge_socket


ROOT = Path(__file__).resolve().parents[2]


def _audio_records(case_dir: Path, count: int) -> list[dict]:
    records = []
    for index in range(count):
        path = case_dir / f"audio-{index}.wav"
        path.write_bytes(f"audio-{index}".encode())
        records.append(
            {
                "path": path.name,
                "sha256": f"sha-{index}",
                "mime_type": "audio/wav",
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _asr_spec(**updates) -> EvaluatorSpec:
    values = {
        "id": "generated_audio",
        "kind": "asr_judge",
        "endpoint": "http://judge.invalid/v1/audio/transcriptions",
        "protocol": "openai_audio",
        "model": "qwen-asr-fixture",
        "model_revision": "judge-revision-1",
        "metric": "transcript_nonempty",
        "all_media": True,
        "concurrency": 3,
        "blocking": True,
        "tolerance": {"absolute_floor": 1.0},
    }
    values.update(updates)
    return EvaluatorSpec.model_validate(values)


def test_all_media_judge_is_concurrent_and_result_order_is_stable(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _audio_records(tmp_path, 4)
    lock = threading.Lock()
    active = 0
    peak = 0

    def transcribe(_spec, path):
        nonlocal active, peak
        index = int(path.stem.rsplit("-", 1)[1])
        with lock:
            active += 1
            peak = max(peak, active)
        # Reverse completion order to prove output ordering is not incidental.
        time.sleep((4 - index) * 0.015)
        with lock:
            active -= 1
        return f"transcript {index}"

    judge_socket.install('audio',transcribe)
    result = evaluate(
        [_asr_spec()],
        EvaluationContext(case_dir=tmp_path, audio=records),
    )

    assert result["passed"] is True
    evaluation = result["evaluations"][0]
    assert peak > 1
    assert len(judge_socket.batches)==1
    for item in evaluation["media_evaluations"]:
        raw=json.loads(Path(item["judge_events_file"]).read_text())
        row=next(row for row in raw["requests"] if row["id"]==item["judge_native_request_id"])
        assert item["judge_duration_ms"]==(row["drained_ns"]-row["start_ns"])/1e6
        assert item["judge_client_runtime"]=="rust" and Path(item["judge_native_log"]).is_file()
    assert evaluation["discovered_count"] == 4
    assert evaluation["required_count"] == 4
    assert [item["sequence"] for item in evaluation["media_evaluations"]] == [
        0,
        1,
        2,
        3,
    ]
    assert [item["transcript"] for item in evaluation["media_evaluations"]] == [
        "transcript 0",
        "transcript 1",
        "transcript 2",
        "transcript 3",
    ]
    assert all(
        item["judge_model_revision"] == "judge-revision-1"
        for item in evaluation["media_evaluations"]
    )


def test_media_judge_runtime_worker_cap_preserves_all_results(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _audio_records(tmp_path, 5)
    lock = threading.Lock()
    active = 0
    peak = 0

    def transcribe(_spec, path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return path.stem

    monkeypatch.setenv("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS", "2")
    judge_socket.install('audio',transcribe)
    result = evaluate(
        [_asr_spec(concurrency=5)],
        EvaluationContext(case_dir=tmp_path, audio=records),
    )

    evaluation = result["evaluations"][0]
    assert result["passed"] is True
    assert peak == 2
    assert evaluation["discovered_count"] == 5
    assert len(evaluation["media_evaluations"]) == 5


def test_media_judge_can_use_reviewed_lower_tail_contract():
    spec = _asr_spec(media_min_pass_rate=0.9375, media_score_quantile=0.1)
    scores = [0.0, 0.8, *([1.0] * 14)]
    result = _aggregate_media_judgements(
        spec,
        [
            {"score": score, "passed": score >= 0.6, "actual": score}
            for score in scores
        ],
        discovered_count=16,
        expected=None,
    )

    assert result["passed"] is True
    assert result["passed_count"] == 15
    assert result["pass_rate"] == 0.9375
    assert result["score"] == pytest.approx(0.9)


def test_media_judge_lower_tail_contract_still_requires_complete_judging():
    spec = _asr_spec(media_min_pass_rate=0.5, media_score_quantile=0.1)
    result = _aggregate_media_judgements(
        spec,
        [
            {"score": 1.0, "passed": True, "actual": 1.0},
            {"score": None, "passed": False, "error": "judge timed out"},
        ],
        discovered_count=2,
        expected=None,
    )

    assert result["passed"] is False
    assert result["judged_count"] == 1


def test_asr_judge_uses_each_artifacts_own_generated_text_reference(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _audio_records(tmp_path, 2)
    records[0]["reference"] = "Hello, world!"
    records[1]["reference"] = "A different answer."
    transcripts = {
        "audio-0.wav": "Hello world",
        "audio-1.wav": "A different answer",
    }
    judge_socket.install('audio',lambda _spec, path: transcripts[path.name])

    result = evaluate(
        [
            _asr_spec(
                metric="cer",
                asr_reference_mode="artifact",
                tolerance={"absolute_floor": 1.0},
            )
        ],
        EvaluationContext(case_dir=tmp_path, audio=records),
    )

    assert result["passed"] is True
    evaluation = result["evaluations"][0]
    assert evaluation["expected"] == "per-artifact generated response text"
    assert [
        item["reference"] for item in evaluation["media_evaluations"]
    ] == ["Hello, world!", "A different answer."]
    assert all(
        item["error_rate"] == 0.0
        for item in evaluation["media_evaluations"]
    )


@pytest.mark.parametrize("metric", ["cer", "wer"])
@pytest.mark.parametrize("kind,reference_mode", [
    ("direct_score", "evaluator"),
    ("asr_judge", "evaluator"),
    ("asr_judge", "artifact"),
])
def test_insertion_heavy_error_rate_remains_a_reportable_failure(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric, kind, reference_mode
):
    from omni_flow.ci.deferred_finalize import _validated_accuracy_score

    reference = "The children are playing in the garden."
    transcript = "Tom's little tots are bare-headed and merry. " + reference
    records = _audio_records(tmp_path, 1)
    records[0]["reference"] = reference
    judge_socket.install('audio',lambda *_args: transcript)
    result = evaluate(
        [_asr_spec(
            kind=kind, metric=metric, reference=reference,
            asr_reference_mode=reference_mode,
            tolerance={"absolute_floor": 0.70},
        )],
        EvaluationContext(case_dir=tmp_path, audio=records, text=transcript),
    )

    assert result["passed"] is False
    evaluation = result["evaluations"][0]
    assert "error" not in evaluation
    assert evaluation["passed"] is False
    assert evaluation["score"] == 0.0
    assert _validated_accuracy_score(
        evaluation["score"], evaluator_id=evaluation["id"]
    ) == 0.0
    detail = (
        evaluation["media_evaluations"][0] if kind == "asr_judge" else evaluation
    )
    assert detail["error_rate"] > 1.0
    assert detail["actual"] == transcript
    if kind == "asr_judge":
        assert detail["passed"] is False
        assert detail["score"] == 0.0


def test_partial_media_judge_failure_is_fail_closed(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _audio_records(tmp_path, 3)

    def transcribe(_spec, path):
        if path.name == "audio-1.wav":
            raise TimeoutError("judge timed out")
        return "nonempty"

    judge_socket.install('audio',transcribe)
    result = evaluate(
        [_asr_spec()],
        EvaluationContext(case_dir=tmp_path, audio=records),
    )

    assert result["passed"] is False
    evaluation = result["evaluations"][0]
    assert evaluation["judged_count"] == 2
    assert evaluation["passed_count"] == 2
    assert evaluation["media_evaluations"][1]["passed"] is False
    assert evaluation["media_evaluations"][1]["error"] == "judge timed out"


def test_bilingual_asr_uses_each_retained_reference_and_reports_language_tails(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _audio_records(tmp_path, 4)
    references = ["hello world", "fixed text", "你好世界", "固定文本"]
    for record, reference, language in zip(
        records, references, ("en", "en", "zh", "zh")
    ):
        record.update({"reference": reference, "language": language})
    by_name = {
        f"audio-{index}.wav": reference for index, reference in enumerate(references)
    }

    judge_socket.install('audio',lambda _spec, path: by_name[path.name])
    spec = _asr_spec(
        metric="bilingual_wer_cer",
        reference_mode="per_media",
        tolerance={"absolute_floor": 1.0},
    )
    result = evaluate([spec], EvaluationContext(case_dir=tmp_path, audio=records))

    assert result["passed"] is True
    evaluation = result["evaluations"][0]
    assert evaluation["language_metrics"]["en"]["metric"] == "wer"
    assert evaluation["language_metrics"]["zh"]["metric"] == "cer"
    assert evaluation["language_metrics"]["en"]["corpus_error_rate"] == 0.0
    assert evaluation["language_metrics"]["zh"]["sample_error_rate"]["p95"] == 0.0
    assert [item["reference"] for item in evaluation["media_evaluations"]] == references


def test_vision_judge_sends_one_request_for_every_image_and_video(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    images = []
    for index in range(2):
        path = tmp_path / f"image-{index}.png"
        path.write_bytes(f"png-{index}".encode())
        images.append(
            {
                "path": path.name,
                "sha256": f"image-sha-{index}",
                "mime_type": "image/png",
                "size_bytes": path.stat().st_size,
            }
        )
    frame = tmp_path / "video-frame.png"
    frame.write_bytes(b"frame")
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    videos = [
        {
            "path": video.name,
            "sha256": "video-sha",
            "mime_type": "video/mp4",
            "size_bytes": video.stat().st_size,
            "sampled_frames": [{"path": frame.name}],
        }
    ]
    calls = []

    def judge_request(_spec, messages):
        calls.append(messages)
        return '{"score": 0.9, "reason": "matches"}'

    judge_socket.install('chat',judge_request)
    spec = EvaluatorSpec.model_validate(
        {
            "id": "generated_visuals",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "model": "qwen-vl-fixture",
            "model_revision": "judge-revision-1",
            "reference": "expected visual",
            "all_media": True,
            "concurrency": 3,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.5},
        }
    )

    result = evaluate(
        [spec],
        EvaluationContext(case_dir=tmp_path, images=images, videos=videos),
    )

    assert result["passed"] is True
    evaluation = result["evaluations"][0]
    assert len(calls) == 3
    assert [item["modality"] for item in evaluation["media_evaluations"]] == [
        "image",
        "image",
        "video",
    ]
    assert evaluation["media_evaluations"][2]["sample_count"] == 1
    assert any(
        item.get("type") == "text"
        and "Chronological video frame 1/1 (0.0% elapsed)" in item.get("text", "")
        for call in calls
        for item in call[0]["content"]
    )


def test_deferred_vision_judge_rebuilds_storyboard_from_retained_video(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    video = tmp_path / "retained.mp4"
    video.write_bytes(b"authenticated-video-container")
    storyboard = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,frame-{index}"},
        }
        for index in range(2)
    ]
    sampled = []

    def judge_media_content(path, *, sample_size):
        sampled.append((path, sample_size))
        return storyboard

    calls = []
    monkeypatch.setattr(
        "omni_flow.ci.evaluators._judge_media_content", judge_media_content
    )
    judge_socket.install('chat',lambda _spec, messages: calls.append(messages)
        or '{"score":0.9,"reason":"decoded retained video"}')
    spec = EvaluatorSpec.model_validate(
        {
            "id": "deferred_video",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "model_revision": "judge-revision-1",
            "sample_size": 2,
            "all_media": True,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.5},
        }
    )

    result = evaluate(
        [spec],
        EvaluationContext(
            case_dir=tmp_path,
            videos=[
                {
                    "path": video.name,
                    "sha256": "retained-video-sha",
                    "mime_type": "video/mp4",
                    "size_bytes": video.stat().st_size,
                }
            ],
        ),
    )

    assert result["passed"] is True
    assert sampled == [(video, 2)]
    assert result["evaluations"][0]["media_evaluations"][0]["sample_count"] == 2
    content = calls[0][0]["content"]
    assert sum(item["type"] == "image_url" for item in content) == 2
    labels = [
        item["text"]
        for item in content
        if item["type"] == "text" and item["text"].startswith("Chronological")
    ]
    assert labels == [
        "Chronological video frame 1/2 (0.0% elapsed):",
        "Chronological video frame 2/2 (100.0% elapsed):",
    ]


def test_deferred_vision_judge_uses_each_retained_sample_prompt_and_reference(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    images = []
    for index in range(2):
        path = tmp_path / f"candidate-{index}.png"
        path.write_bytes(f"image-{index}".encode())
        images.append(
            {
                "path": path.name,
                "sha256": f"sha-{index}",
                "mime_type": "image/png",
                "size_bytes": path.stat().st_size,
                "prompt": f"draw object {index}",
                "reference": f"expected object {index}",
            }
        )
    calls = []
    judge_socket.install('chat',lambda _spec, messages: calls.append(messages)
        or '{"score":0.9,"reason":"matches sample prompt"}')
    spec = EvaluatorSpec.model_validate(
        {
            "id": "deferred_images",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "model_revision": "judge-revision-1",
            "reference": "static fallback that must not replace sample semantics",
            "all_media": True,
            "concurrency": 1,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.5},
        }
    )

    result = evaluate(
        [spec], EvaluationContext(case_dir=tmp_path, images=images)
    )

    assert result["passed"] is True
    prompts = [call[0]["content"][0]["text"] for call in calls]
    assert "draw object 0" in prompts[0]
    assert "expected object 0" in prompts[0]
    assert "draw object 1" in prompts[1]
    assert "expected object 1" in prompts[1]
    assert "static fallback" not in "\n".join(prompts)
    evidence = result["evaluations"][0]["media_evaluations"]
    assert evidence[0]["prompt"] == prompts[0]
    assert evidence[1]["prompt"] == prompts[1]


def test_deferred_edit_judge_uses_each_samples_authenticated_conditioning_media(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / "outputs/benchmark/inputs/source.png"
    source.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), "red").save(source)
    candidate = tmp_path / "candidate.png"
    Image.new("RGB", (4, 4), "green").save(candidate)
    calls = []
    judge_socket.install('chat',lambda _spec, messages: calls.append(messages)
        or json.dumps(
            {
                "score": 0.8,
                "dimensions": {
                    "edit_fidelity": 0.8,
                    "content_preservation": 0.8,
                    "visual_quality": 0.9,
                },
                "reason": "the requested edit is preserved",
            }
        ))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    spec = EvaluatorSpec.model_validate(
        {
            "id": "sample_edit",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "model_revision": "judge-revision-1",
            "all_media": True,
            "quality_dimensions": [
                "edit_fidelity",
                "content_preservation",
                "visual_quality",
            ],
            "tolerance": {"absolute_floor": 0.6},
        }
    )

    result = evaluate(
        [spec],
        EvaluationContext(
            case_dir=tmp_path,
            images=[
                {
                    "path": candidate.name,
                    "prompt": "turn the source green",
                    "reference": "a green edited source",
                    "conditioning_media": [
                        {
                            "path": "outputs/benchmark/inputs/source.png",
                            "sha256": digest,
                            "size_bytes": source.stat().st_size,
                        }
                    ],
                }
            ],
        ),
    )

    assert result["passed"] is True
    content = calls[0][0]["content"]
    assert sum(item["type"] == "image_url" for item in content) == 2
    evidence = result["evaluations"][0]["media_evaluations"][0]
    assert evidence["conditioning_media"][0]["path"] == (
        "outputs/benchmark/inputs/source.png"
    )


def test_edit_vision_judge_receives_conditioning_media_and_gates_weakest_dimension(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    case_dir = tmp_path / "artifacts/case"
    case_dir.mkdir(parents=True)
    source = tmp_path / "fixtures/source.png"
    source.parent.mkdir()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(source)
    candidate = case_dir / "candidate.png"
    Image.new("RGB", (4, 4), (0, 255, 0)).save(candidate)
    calls = []

    def judge_request(_spec, messages):
        calls.append(messages)
        return json.dumps(
            {
                "score": 0.95,
                "dimensions": {
                    "edit_fidelity": 0.8,
                    "content_preservation": 0.6,
                    "visual_quality": 0.9,
                },
                "reason": "edit applied but preservation is weakest",
            }
        )

    judge_socket.install('chat',judge_request)
    spec = EvaluatorSpec.model_validate(
        {
            "id": "edit_quality",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "model": "qwen-vl-fixture",
            "model_revision": "judge-revision-1",
            "reference": "change red to green and preserve composition",
            "conditioning_media": ["fixtures/source.png"],
            "quality_dimensions": [
                "edit_fidelity",
                "content_preservation",
                "visual_quality",
            ],
            "all_media": True,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.55},
        }
    )
    result = evaluate(
        [spec],
        EvaluationContext(
            case_dir=case_dir,
            repository_root=tmp_path,
            images=[
                {
                    "path": candidate.name,
                    "sha256": "candidate-sha",
                    "mime_type": "image/png",
                    "size_bytes": candidate.stat().st_size,
                }
            ],
        ),
    )

    assert result["passed"] is True
    evaluation = result["evaluations"][0]
    assert evaluation["score"] == pytest.approx(0.6)
    media = evaluation["media_evaluations"][0]
    assert media["actual"]["reported_score"] == pytest.approx(0.95)
    assert media["conditioning_media"][0]["path"] == "fixtures/source.png"
    content = calls[0][0]["content"]
    text_parts = [part["text"] for part in content if part["type"] == "text"]
    assert any("Conditioning/source media" in value for value in text_parts)
    assert any("Candidate generated media" in value for value in text_parts)
    assert sum(part["type"] == "image_url" for part in content) == 2


def test_dimensioned_vision_judge_fails_closed_on_incomplete_scores(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    candidate = tmp_path / "candidate.png"
    Image.new("RGB", (4, 4), (0, 0, 255)).save(candidate)
    judge_socket.install('chat',lambda *_: '{"score":0.9,"dimensions":{"prompt_alignment":0.9}}')
    spec = EvaluatorSpec.model_validate(
        {
            "id": "video_quality",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "quality_dimensions": [
                "prompt_alignment",
                "visual_quality",
                "temporal_consistency",
            ],
            "all_media": True,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.5},
        }
    )
    result = evaluate(
        [spec],
        EvaluationContext(
            case_dir=tmp_path,
            images=[
                {
                    "path": candidate.name,
                    "sha256": "candidate-sha",
                    "mime_type": "image/png",
                    "size_bytes": candidate.stat().st_size,
                }
            ],
        ),
    )

    assert result["passed"] is False
    media = result["evaluations"][0]["media_evaluations"][0]
    assert "missing required dimensions" in media["error"]


def test_video_edit_judge_uses_source_and_candidate_storyboards(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    case_dir = tmp_path / "case"
    source = case_dir / "outputs/inputs/source.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture-video-container")
    sampled_frames = []
    for index, color in enumerate(((255, 0, 0), (0, 255, 0))):
        frame = case_dir / f"candidate-frame-{index}.png"
        Image.new("RGB", (4, 4), color).save(frame)
        sampled_frames.append(
            {
                "path": frame.name,
                "sha256": f"candidate-frame-{index}",
                "mime_type": "image/png",
                "size_bytes": frame.stat().st_size,
            }
        )

    source_frames = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,source-{index}"},
        }
        for index in range(2)
    ]
    monkeypatch.setattr(
        "omni_flow.ci.evaluators._judge_media_content",
        lambda path, *, sample_size: source_frames,
    )
    calls = []

    def judge_request(_spec, messages):
        calls.append(messages)
        return json.dumps(
            {
                "score": 0.9,
                "dimensions": {
                    "edit_fidelity": 0.8,
                    "content_preservation": 0.75,
                    "visual_quality": 0.85,
                    "temporal_consistency": 0.7,
                },
                "reason": "the requested edit is visible and motion is retained",
            }
        )

    judge_socket.install('chat',judge_request)
    spec = EvaluatorSpec.model_validate(
        {
            "id": "video_edit_quality",
            "kind": "vision_judge",
            "endpoint": "http://judge.invalid/v1/chat/completions",
            "conditioning_media": ["outputs/inputs/source.mp4"],
            "quality_dimensions": [
                "edit_fidelity",
                "content_preservation",
                "visual_quality",
                "temporal_consistency",
            ],
            "sample_size": 4,
            "all_media": True,
            "blocking": True,
            "tolerance": {"absolute_floor": 0.65},
        }
    )
    result = evaluate(
        [spec],
        EvaluationContext(
            case_dir=case_dir,
            videos=[
                {
                    "path": "candidate.mp4",
                    "sha256": "candidate-video",
                    "mime_type": "video/mp4",
                    "sampled_frames": sampled_frames,
                }
            ],
        ),
    )

    assert result["passed"] is True
    media = result["evaluations"][0]["media_evaluations"][0]
    assert media["score"] == pytest.approx(0.7)
    assert media["sample_count"] == 2
    assert media["conditioning_media"][0]["sample_count"] == 2
    content = calls[0][0]["content"]
    assert sum(item["type"] == "image_url" for item in content) == 4


def test_manual_review_deduplicates_same_case_sha_and_excludes_inputs_and_warmup(
    tmp_path: Path,
):
    context = RunContext("review-run", tmp_path, "media-model", "local", "perf")
    store = ArtifactStore(context)
    case_dir = store.case_dir("media-suite", "media-run", 1)
    measured = case_dir / "outputs/performance.requests/run-1/request-000000/result.wav"
    duplicate = (
        case_dir / "outputs/performance.requests/run-1/request-000001/result.wav"
    )
    warmup = case_dir / "outputs/performance.requests/run-1/warmup-000000/result.wav"
    warmup_alias = store.run_root / "service_outputs/0_abcd1234.wav"
    input_fixture = case_dir / "outputs/inputs/input.wav"
    for path in (measured, duplicate, input_fixture):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"same-generated-audio")
    for path in (warmup, warmup_alias):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"same-warmup-audio")
    canonical = case_dir / "outputs/audio/audio-000.wav"
    shutil.copyfile(measured, canonical)
    record = store.describe(canonical).__dict__
    record.update({"duration_s": 1.0, "sample_rate": 16000, "phase": "measured"})
    store.atomic_write_json(case_dir / "outputs/audio/audio.json", {"audio": [record]})
    selected = []
    for path in (measured, duplicate, warmup, warmup_alias, input_fixture):
        selected.append(
            {
                "path": path.relative_to(store.run_root).as_posix(),
                "change": "added",
            }
        )
    store.atomic_write_json(
        case_dir / "response/media-sources.json",
        {"schema_version": "1.0", "selected": selected},
    )
    store.atomic_write_json(
        case_dir / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "asr",
                    "kind": "asr_judge",
                    "blocking": True,
                    "media_evaluations": [
                        {
                            "path": record["path"],
                            "sha256": record["sha256"],
                            "passed": True,
                            "score": 1.0,
                            "transcript": "hello",
                            "response_summary": "hello",
                            "judge_model": "qwen-asr-fixture",
                            "judge_model_revision": "judge-r1",
                            "prompt": "",
                        }
                    ],
                }
            ],
        },
    )

    report = write_manual_review(store)

    assert report["artifact_count"] == 1
    assert report["warmup_excluded_count"] == 1
    assert report["judge_counts"] == {"passed": 1, "failed": 0, "missing": 0}
    assert report["artifacts"][0]["manual_status"] == "pending"
    assert report["artifacts"][0]["judges"][0]["transcript"] == "hello"
    assert (store.run_root / "manual-review.json").is_file()
    assert "- [ ]" in (store.run_root / "manual-review.md").read_text()


def test_manual_review_indexes_pairwise_candidate_digest(tmp_path: Path):
    context = RunContext("pairwise-review", tmp_path, "media-model", "local", "perf")
    store = ArtifactStore(context)
    case_dir = store.case_dir("media-suite", "media-run", 1)
    audio = case_dir / "outputs/audio/audio-000.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"generated-audio")
    record = store.describe(audio).__dict__
    record.update({"duration_s": 1.0, "sample_rate": 16000, "phase": "measured"})
    store.atomic_write_json(case_dir / "outputs/audio/audio.json", {"audio": [record]})
    store.atomic_write_json(
        case_dir / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "asr-pairwise",
                    "kind": "asr_pairwise_judge",
                    "blocking": True,
                    "passed": True,
                    "media_evaluations": [
                        {
                            "baseline": {"path": "files/base.wav", "sha256": "base"},
                            "candidate": {
                                "path": "outputs/audio/audio-000.wav",
                                "sha256": record["sha256"],
                            },
                            "physical_decision": "equal",
                            "passed": False,
                            "judge_model": "qwen-asr-fixture",
                            "judge_model_revision": "judge-r1",
                        }
                    ],
                }
            ]
        },
    )

    report = write_manual_review(store)

    assert report["judge_counts"] == {"passed": 1, "failed": 0, "missing": 0}
    assert report["artifacts"][0]["judges"][0]["kind"] == "asr_pairwise_judge"
    assert report["artifacts"][0]["judges"][0]["response_summary"] == "equal"
    assert report["artifacts"][0]["judges"][0]["sample_passed"] is False


def test_manual_review_excludes_canonical_source_alias_with_different_digest(
    tmp_path: Path,
):
    context = RunContext("alias-review", tmp_path, "media-model", "local", "perf")
    store = ArtifactStore(context)
    case_dir = store.case_dir("media-suite", "media-run", 1)
    source = case_dir / "outputs/stress.requests/run-1/request-000000/generated.png"
    service_alias = store.run_root / "service_outputs/generated.png"
    canonical = case_dir / "outputs/images/image-000.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    service_alias.parent.mkdir(parents=True, exist_ok=True)
    canonical.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"source-encoding")
    service_alias.write_bytes(b"source-encoding")
    canonical.write_bytes(b"canonical-encoding")
    record = store.describe(canonical).__dict__
    record.update(
        {
            "phase": "measured",
            "source_path": source.relative_to(store.run_root).as_posix(),
        }
    )
    store.atomic_write_json(case_dir / "outputs/images/images.json", {"images": [record]})
    store.atomic_write_json(
        case_dir / "response/media-sources.json",
        {
            "schema_version": "1.0",
            "selected": [
                {"path": source.relative_to(store.run_root).as_posix(), "change": "added"},
                {
                    "path": service_alias.relative_to(store.run_root).as_posix(),
                    "change": "added",
                },
            ],
        },
    )
    store.atomic_write_json(
        case_dir / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "vision",
                    "kind": "vision_judge",
                    "blocking": True,
                    "passed": True,
                    "media_evaluations": [
                        {
                            "path": record["path"],
                            "sha256": record["sha256"],
                            "passed": True,
                        }
                    ],
                }
            ]
        },
    )

    report = write_manual_review(store)

    assert report["artifact_count"] == 1
    assert report["judge_counts"] == {"passed": 1, "failed": 0, "missing": 0}
    assert report["artifacts"][0]["path"] == record["path"]


def test_manual_review_excludes_concurrent_sibling_service_output_aliases(
    tmp_path: Path,
):
    context = RunContext("concurrent-review", tmp_path, "media-model", "local", "accuracy")
    store = ArtifactStore(context)
    cases = [
        store.case_dir("media-suite", f"media-run-{index}", 1)
        for index in range(2)
    ]
    service_outputs = []
    for index, case_dir in enumerate(cases):
        source = case_dir / f"outputs/stress.requests/run-1/request-000000/generated-{index}.png"
        canonical = case_dir / "outputs/images/image-000.png"
        service_output = store.run_root / f"service_outputs/generated-{index}.png"
        source.parent.mkdir(parents=True, exist_ok=True)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        service_output.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(f"source-{index}".encode())
        service_output.write_bytes(f"source-{index}".encode())
        canonical.write_bytes(f"canonical-{index}".encode())
        service_outputs.append(service_output)
        record = store.describe(canonical).__dict__
        record.update(
            {
                "phase": "measured",
                "source_path": source.relative_to(store.run_root).as_posix(),
            }
        )
        store.atomic_write_json(
            case_dir / "outputs/images/images.json", {"images": [record]}
        )
        store.atomic_write_json(
            case_dir / "metrics/evaluations.json",
            {
                "evaluations": [
                    {
                        "id": f"vision-{index}",
                        "kind": "vision_judge",
                        "blocking": True,
                        "passed": True,
                        "media_evaluations": [
                            {
                                "path": record["path"],
                                "sha256": record["sha256"],
                                "passed": True,
                            }
                        ],
                    }
                ]
            },
        )

    # Both stages started together and each snapshot observed both service
    # outputs.  Only the case-owned canonical record should enter review.
    selected = [
        {
            "path": path.relative_to(store.run_root).as_posix(),
            "change": "added",
        }
        for path in service_outputs
    ]
    for case_dir in cases:
        store.atomic_write_json(
            case_dir / "response/media-sources.json",
            {"schema_version": "1.0", "selected": selected},
        )

    report = write_manual_review(store)

    assert report["artifact_count"] == 2
    assert report["judge_counts"] == {"passed": 2, "failed": 0, "missing": 0}
    assert all("/outputs/images/" in item["path"] for item in report["artifacts"])


def test_manual_review_excludes_concurrent_sibling_warmup_aliases(tmp_path: Path):
    context = RunContext(
        "concurrent-warmup-review", tmp_path, "media-model", "local", "accuracy"
    )
    store = ArtifactStore(context)
    cases = [
        store.case_dir("media-suite", "image-run", 1),
        store.case_dir("media-suite", "audio-run", 1),
    ]
    suffixes = (".png", ".wav")
    warmups = []
    aliases = []
    for index, (case_dir, suffix) in enumerate(zip(cases, suffixes)):
        canonical = case_dir / f"outputs/images/image-{index:03d}.png"
        warmup = (
            case_dir
            / f"outputs/performance.requests/run-1/warmup-000000/generated{suffix}"
        )
        alias = store.run_root / f"service_outputs/0_{index:08d}{suffix}"
        for path, content in (
            (canonical, f"canonical-{index}".encode()),
            (warmup, f"warmup-{index}".encode()),
            (alias, f"warmup-{index}".encode()),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        warmups.append(warmup)
        aliases.append(alias)
        record = store.describe(canonical).__dict__
        record["phase"] = "measured"
        store.atomic_write_json(
            case_dir / "outputs/images/images.json", {"images": [record]}
        )
        store.atomic_write_json(
            case_dir / "metrics/evaluations.json",
            {
                "evaluations": [
                    {
                        "id": f"judge-{index}",
                        "kind": "vision_judge",
                        "blocking": True,
                        "passed": True,
                        "media_evaluations": [
                            {
                                "path": record["path"],
                                "sha256": record["sha256"],
                                "passed": True,
                            }
                        ],
                    }
                ]
            },
        )

    # Each concurrent case owns one warmup path but observes the sibling's
    # unclassified service alias.  Deployment-wide warmup identity must remove
    # both aliases from review.
    for index, case_dir in enumerate(cases):
        selected = [
            {
                "path": warmups[index].relative_to(store.run_root).as_posix(),
                "change": "added",
            },
            {
                "path": aliases[1 - index].relative_to(store.run_root).as_posix(),
                "change": "added",
            },
        ]
        store.atomic_write_json(
            case_dir / "response/media-sources.json",
            {"schema_version": "1.0", "selected": selected},
        )

    report = write_manual_review(store)

    assert report["artifact_count"] == 2
    assert report["warmup_excluded_count"] == 2
    assert report["judge_counts"] == {"passed": 2, "failed": 0, "missing": 0}


def test_canonical_media_keeps_measured_requests_and_excludes_warmup_and_inputs(
    tmp_path: Path,
):
    context = RunContext("phase-run", tmp_path, "media-model", "local", "perf")
    store = ArtifactStore(context)
    case_dir = store.case_dir("media-suite", "media-run", 1)
    root = case_dir / "outputs"
    sources = [
        root / "performance.requests/run-1/request-000000/result.wav",
        root / "performance.requests/run-1/warmup-000000/result.wav",
        root / "inputs/input.wav",
    ]
    for path in sources:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes((b"\x01\x00" * 1600))

    assert len(snapshot_media([root])) == 3
    records = canonicalize_audio(store, case_dir, [root], min_duration_s=0.1)

    assert len(records) == 1
    assert records[0]["phase"] == "measured"
    assert "/request-000000/" in f"/{records[0]['source_path']}/"


def test_manual_review_is_written_for_failed_or_unjudged_media(tmp_path: Path):
    context = RunContext("failed-review", tmp_path, "media-model", "local", "smoke")
    store = ArtifactStore(context)
    case_dir = store.case_dir("media-suite", "failed-run", 1)
    path = case_dir / "outputs/images/image-000.png"
    path.write_bytes(b"completed-but-case-failed")
    record = store.describe(path).__dict__
    store.atomic_write_json(
        case_dir / "outputs/images/images.json", {"images": [record]}
    )

    report = write_manual_review(store)

    assert report["artifact_count"] == 1
    assert report["judge_counts"]["missing"] == 1
    assert json.loads((store.run_root / "manual-review.json").read_text())["artifacts"]


def test_advisory_judge_closes_review_coverage_without_becoming_a_gate():
    from omni_flow.ci.manual_review import _judge_status

    assert _judge_status([{"blocking": False, "passed": True}]) == "passed"
    assert _judge_status([{"blocking": False, "passed": False}]) == "passed"
    assert _judge_status([{"blocking": True, "passed": False}]) == "failed"
    assert _judge_status([]) == "missing"


def test_merge_manual_reviews_builds_one_all_model_pending_checklist(tmp_path: Path):
    sources = []
    for index, model in enumerate(("audio-model", "vision-model")):
        path = tmp_path / f"stage-{index}/manual-review.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "run_id": f"stage-run-{index}",
                    "model": model,
                    "warmup_excluded_count": index,
                    "artifacts": [
                        {
                            "case": {
                                "suite_id": "suite",
                                "run_id": "case",
                                "case_path": f"cases/{model}/suite/case",
                            },
                            "modality": "audio" if index == 0 else "image",
                            "path": f"outputs/media-{index}",
                            "sha256": f"sha-{index}",
                            "judge_status": "passed",
                            "judges": [],
                            "manual_status": "pending",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        sources.append(path)

    merged = merge_manual_reviews(
        [sources[1], sources[0], sources[0]],
        tmp_path / "all/manual-review.json",
        tmp_path / "all/manual-review.md",
    )

    assert merged["source_review_count"] == 2
    assert merged["artifact_count"] == 2
    assert merged["manual_pending_count"] == 2
    assert [item["model"] for item in merged["artifacts"]] == [
        "audio-model",
        "vision-model",
    ]
    assert [item["stage_run_id"] for item in merged["artifacts"]] == [
        "stage-run-0",
        "stage-run-1",
    ]
    assert (tmp_path / "all/manual-review.json").is_file()
    assert (tmp_path / "all/manual-review.md").read_text().count("- [ ]") == 2


class _GeneratedPerformanceExecutor(Executor):
    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        output = Path(env["OMNI_CI_OUTPUT_DIR"])
        output.mkdir(parents=True, exist_ok=True)
        request_dir = output / "performance.requests/run-1/request-000000"
        request_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (200, 10, 10)).save(request_dir / "generated.png")
        (output / "performance.json").write_text(
            json.dumps(
                {
                    "tool": "omni_flow_command_stress",
                    "requests": 1,
                    "count": 1,
                    "success_count": 1,
                    "measured_failure_count": 0,
                    "passed": True,
                    "artifacts_dir": str(request_dir.parent),
                    "results": [{"request_id": 0, "phase": "measured", "request_dir": str(request_dir)}],
                    "request_throughput_rps": 1.0,
                    "request_duration_ms": {
                        "count": 1,
                        "p50": 10.0,
                        "p95": 10.0,
                        "p99": 10.0,
                    },
                    "warmup_success_count": 1,
                    "warmup_failure_count": 0,
                    "measurement_policy": {
                        "warmup_excluded_from_samples": True,
                        "warmup_excluded_from_wall_time": True,
                        "measured_request_count": 1,
                    },
                }
            )
        )
        return CommandResult(command, node.id, 0, 0.0, 10.0, "", "")


def test_judge_latency_is_outside_measured_performance_metrics(judge_socket,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest = Manifest.model_validate(
        {
            "name": "media-performance-order",
            "runtime": {"accelerator_cleanup": False, "model_revision": "target-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "generated_image_performance",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["image"],
                        "output_cardinality": {"image": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "gate fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "gate fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["perf/generate"],
                                "evidence": "synthetic_workload",
                                "data_sources": [
                                    "reference:fixtures/generated-image-load"
                                ],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "generate",
                            "command": "generate",
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["image"],
                            "output_cardinality": {"image": 1},
                            "assertions": {
                                "output_modalities": ["image"],
                                "image_openable": True,
                                "evaluators": [
                                    {
                                        "id": "vision",
                                        "kind": "vision_judge",
                                        "endpoint": "http://judge.invalid/v1/chat/completions",
                                        "model": "qwen-vl",
                                        "model_revision": "judge-r1",
                                        "reference": "red square",
                                        "all_media": True,
                                        "blocking": True,
                                        "tolerance": {"absolute_floor": 0.5},
                                    }
                                ],
                            },
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "record",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "field_map": {
                                    "request_throughput_rps": "request_throughput_rps",
                                    "request_duration_ms": "request_duration_ms",
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )

    def delayed_judge(_spec, _messages):
        time.sleep(0.08)
        return '{"score": 0.9, "reason": "matches"}'

    judge_socket.install('chat',delayed_judge)
    summary = SuiteRunner(
        manifest,
        RunContext(
            "judge-order", tmp_path / "artifacts", manifest.name, "local", "perf"
        ),
        executor=_GeneratedPerformanceExecutor(),
    ).run("perf")

    assert summary["verdict"] == "passed"
    case_dir = next(
        (tmp_path / "artifacts/judge-order/cases").glob("**/case.json")
    ).parent
    performance = json.loads((case_dir / "metrics/performance.json").read_text())
    assert performance["statistics"]["request_duration_ms"]["p50"] == 10.0
    evaluation = json.loads((case_dir / "metrics/evaluations.json").read_text())
    assert (
        evaluation["evaluations"][0]["media_evaluations"][0]["judge_duration_ms"]
        >= 70.0
    )


def test_deferred_judge_retains_candidate_and_never_reports_passed(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "deferred-media",
            "runtime": {"accelerator_cleanup": False, "model_revision": "target-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "functional",
                    "trigger": "nightly",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "generate",
                            "command": "python omni_flow/ci/benchmark/command_stress.py -- generate",
                            "output_modalities": ["image"],
                            "output_cardinality": {"image": 1},
                            "assertions": {
                                "protocol": False,
                                "output_modalities": ["image"],
                                "image_openable": True,
                                "evaluators": [
                                    {
                                        "id": "vision",
                                        "kind": "vision_judge",
                                        "endpoint": "http://offline.invalid/v1/chat/completions",
                                        "model": "qwen-vl",
                                        "model_revision": "judge-r1",
                                        "reference": "red square",
                                        "all_media": True,
                                        "blocking": True,
                                    },
                                    {
                                        "id": "vision-pairwise",
                                        "kind": "vision_pairwise_judge",
                                        "endpoint": "http://offline.invalid/v1/chat/completions",
                                        "model": "qwen-vl",
                                        "model_revision": "judge-r1",
                                        "baseline_manifest": "baseline/artifacts.json",
                                        "pairwise_sample_count": 1,
                                        "all_media": True,
                                        "blocking": False,
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
    )
    summary = SuiteRunner(
        manifest,
        RunContext(
            "deferred-candidate",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "smoke",
        ),
        executor=_GeneratedPerformanceExecutor(),
        defer_model_judges=True,
    ).run("smoke")

    assert summary["verdict"] == "planned"
    assert summary["failure"] is None
    assert summary["judge_phase"]["pending"] is True
    assert summary["judge_phase"]["pending_deferred_requests"] == 1
    run_root = tmp_path / "artifacts/deferred-candidate"
    manifests = list(run_root.rglob("deferred-image-artifacts.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["sample_count"] == 1
    pending = list(run_root.rglob("metrics/deferred-evaluations.json"))
    assert len(pending) == 1
    deferred = json.loads(pending[0].read_text())
    assert deferred["status"] == "pending"
    assert [item["id"] for item in deferred["evaluators"]] == [
        "vision",
        "vision-pairwise",
    ]


@pytest.mark.parametrize("baseline_mode", ["capture", "update"])
def test_performance_media_is_excluded_from_quality_review(
    tmp_path: Path, baseline_mode: str
):
    manifest = Manifest.model_validate(
        {
            "name": "media-baseline-gate",
            "runtime": {"accelerator_cleanup": False, "model_revision": "target-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "generated_image_performance",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["image"],
                        "output_cardinality": {"image": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "gate fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "gate fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["perf/generate"],
                                "evidence": "synthetic_workload",
                                "data_sources": [
                                    "reference:fixtures/generated-image-load"
                                ],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "generate",
                            "command": "generate",
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["image"],
                            "output_cardinality": {"image": 1},
                            "assertions": {
                                "output_modalities": ["image"],
                                "image_openable": True,
                            },
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "record",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "field_map": {
                                    "request_throughput_rps": "request_throughput_rps",
                                    "request_duration_ms": "request_duration_ms",
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )
    baseline_root = tmp_path / "baselines"
    source_sha = "a" * 40
    summary = SuiteRunner(
        manifest,
        RunContext(
            f"manual-gate-{baseline_mode}",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "perf",
        ),
        executor=_GeneratedPerformanceExecutor(),
        baseline_root=baseline_root,
        baseline_mode=baseline_mode,
        baseline_source_state={"dirty": False, "git_sha": source_sha},
        git_sha=source_sha,
    ).run("perf")

    assert summary["verdict"] == "passed"
    assert summary["manual_review"]["artifact_count"] == 0
    assert summary["manual_review"]["judge_counts"]["missing"] == 0
    regression = summary["suites"][0]["performance_regression"]
    expected_status = "captured" if baseline_mode == "capture" else "initialized"
    assert regression["status"] == expected_status


def test_accuracy_baseline_policies_exclude_functional_media_judges(tmp_path: Path):
    manifest = Manifest.model_validate(
        {
            "name": "mixed-accuracy-functional",
            "runtime": {"accelerator_cleanup": False, "model_revision": "target-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "text_accuracy",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "covered",
                                "runs": ["mixed/accuracy"],
                                "evidence": "reference_parity",
                                "data_sources": ["reference:fixtures/quality-score"],
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                        },
                    },
                    {
                        "id": "functional_audio",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["audio"],
                        "output_cardinality": {"audio": 1},
                        "audio_generation_profile": "speech_response",
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "covered",
                                "runs": ["mixed/functional-media"],
                            },
                            "performance": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                        },
                    },
                ]
            },
            "suites": [
                {
                    "id": "mixed",
                    "trigger": "nightly",
                    "level": "quality",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "accuracy",
                            "command": "true",
                            "case_type": "accuracy",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "assertions": {
                                "evaluators": [
                                    {
                                        "id": "quality_score",
                                        "kind": "direct_score",
                                        "metric": "exact_match",
                                        "reference": "ok",
                                        "blocking": True,
                                    }
                                ]
                            },
                        },
                        {
                            "id": "functional-media",
                            "command": "true",
                            "case_type": "functional",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["audio"],
                            "output_cardinality": {"audio": 1},
                            "assertions": {
                                "output_modalities": ["audio"],
                                "audio_decodable": True,
                                "evaluators": [
                                    {
                                        "id": "media_completion",
                                        "kind": "asr_judge",
                                        "endpoint": "http://judge.invalid/v1/audio/transcriptions",
                                        "protocol": "openai_audio",
                                        "model": "qwen-asr",
                                        "model_revision": "judge-r1",
                                        "metric": "transcript_nonempty",
                                        "all_media": True,
                                        "blocking": True,
                                    }
                                ],
                            },
                        },
                    ],
                }
            ],
        }
    )
    runner = SuiteRunner(
        manifest,
        RunContext(
            "mixed-policy", tmp_path / "artifacts", manifest.name, "local", "quality"
        ),
        baseline_root=tmp_path / "baselines",
        baseline_mode="update",
        baseline_source_state={"dirty": False, "git_sha": "b" * 40},
        git_sha="b" * 40,
    )
    accuracy = runner.store.case_dir("mixed", "accuracy", 1)
    functional = runner.store.case_dir("mixed", "functional-media", 1)
    runner.store.atomic_write_json(
        accuracy / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "quality_score",
                    "score": 0.9,
                    "accuracy_eligible": True,
                }
            ],
        },
    )
    runner.store.atomic_write_json(
        functional / "metrics/evaluations.json",
        {
            "evaluations": [
                {
                    "id": "media_completion",
                    "score": 1.0,
                    "accuracy_eligible": False,
                }
            ],
        },
    )
    suite_plan = build_execution_plan(manifest, "quality").suites[0]

    result = runner._evaluate_suite_accuracy(
        suite_plan, {"service": NodeBinding("service", "localhost")}
    )

    assert result is not None
    assert set(result["comparisons"] or []) == set()
    assert runner._pending_baseline_captures[-1]["metric_policies"] == {
        "quality_score": {
            "direction": "higher",
            "required": True,
            "statistic": "score",
        }
    }


def test_checked_in_media_runs_require_correct_all_media_judges():
    manifests = sorted((ROOT / "omni_flow/examples").glob("*/ci/ci.yaml"))
    assert manifests
    for path in manifests:
        manifest = load_manifest(path)
        covered_accuracy_runs = {
            reference
            for task in (manifest.coverage.tasks if manifest.coverage else [])
            if task.is_v11
            and task.tiers is not None
            and task.tiers.accuracy.status == "covered"
            for reference in task.tiers.accuracy.runs
        }
        for suite in manifest.suites:
            for run in suite.runs:
                if f"{suite.id}/{run.id}" not in covered_accuracy_runs:
                    continue
                outputs = set(run.output_modalities or run.assertions.output_modalities)
                if run.case_type != "performance" and outputs & {"image", "video"}:
                    assert any(
                        spec.kind in {"vision_judge", "vision_pairwise_judge"}
                        and spec.blocking
                        and spec.all_media
                        for spec in run.assertions.evaluators
                    ), f"{path}: {suite.id}/{run.id}"
                if run.case_type != "performance" and "audio" in outputs:
                    assert any(
                        spec.kind in {"asr_judge", "asr_pairwise_judge"}
                        and spec.blocking
                        and spec.all_media
                        for spec in run.assertions.evaluators
                    ), f"{path}: {suite.id}/{run.id}"


def test_manifest_loader_rejects_unjudged_generated_media(tmp_path: Path):
    path = tmp_path / "ci.yaml"
    path.write_text(
        """
name: missing-judge
deployments:
  local:
    nodes: [{id: service, start: "true"}]
suites:
  - id: media
    trigger: merge
    level: smoke
    deployment: local
    runs:
      - id: generate
        command: "true"
        assertions: {output_modalities: [image], image_openable: true}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="blocking vision judge"):
        load_manifest(path)


def test_manifest_loader_accepts_unjudged_performance_media(tmp_path: Path):
    path = tmp_path / "ci.yaml"
    path.write_text(
        """
name: performance-media
deployments:
  local:
    nodes: [{id: service, start: "true"}]
suites:
  - id: media
    trigger: nightly
    level: perf
    deployment: local
    runs:
      - id: generate
        command: "true"
        case_type: performance
        output_modalities: [image]
        output_cardinality: {image: 1}
        assertions: {output_modalities: [image], image_openable: true}
        performance:
          baseline: baseline.json
          missing_baseline: record
          result_path: output.json
          warmup: {minimum_successes: 1}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    assert load_manifest(path).suites[0].runs[0].case_type == "performance"


def test_manifest_loader_rejects_unjudged_v11_generated_media(tmp_path: Path):
    path = tmp_path / "ci.yaml"
    path.write_text(
        """
name: missing-v11-judge
deployments:
  local:
    nodes: [{id: service, start: "true"}]
suites:
  - id: media
    trigger: merge
    level: smoke
    deployment: local
    runs:
      - id: generate
        command: "true"
        output_modalities: [video]
        output_cardinality: {video: 1}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="blocking vision judge"):
        load_manifest(path)
