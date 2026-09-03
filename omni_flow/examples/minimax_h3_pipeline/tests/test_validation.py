from __future__ import annotations

import asyncio
import json
from pathlib import Path
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from omni_flow.examples.minimax_h3_pipeline.abort import build_abort_payload
from omni_flow.examples.minimax_h3_pipeline.request import build_payload
from omni_flow.examples.minimax_h3_pipeline.validate_e2e import (
    _decode_response_value,
    _normalize_transcript,
    _validation_level,
    H3ValidationError,
    inspect_mp4,
)


class _IdentityMemoryManager:
    @staticmethod
    def get_real_tensor(value, **_kwargs):
        return value


def test_request_builder_uses_native_graph_envelope(tmp_path) -> None:
    output = tmp_path / "result.mp4"
    payload = build_payload(
        task="t2va",
        prompt="test",
        duration=4,
        height=256,
        width=448,
        steps=50,
        seed=7,
        output_path=str(output),
        session_id="validation-session",
    )
    assert payload["name"] == "generate_video"
    assert payload["meta"] == {"session_id": "validation-session"}
    request = payload["input_params"]["input_request"]
    assert request["output_path"] == str(output.resolve())
    assert request["target"] == {
        "duration_seconds": 4,
        "height": 256,
        "width": 448,
    }


def test_request_builder_rejects_task_condition_mismatch() -> None:
    with pytest.raises(ValueError, match="only valid"):
        build_payload(task="t2va", prompt="test", images=("first.png",))
    with pytest.raises(ValueError, match="requires"):
        build_payload(task="fl2va", prompt="test")


def test_semantic_chunk_request_uses_current_extend_admission() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import (
        H3ShapePlan,
    )
    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import (
        H3RequestParserRole,
    )

    payload = build_payload(
        task="t2va",
        prompt="test",
        duration=8,
        height=256,
        width=448,
        steps=2,
        max_chunks=2,
    )
    request = payload["input_params"]["input_request"]
    assert request["stream"] == {
        "mode": "chunk",
        "max_chunks": 2,
        "semantic_chunk_profile_ref": "minimax_h3.causal_latent.v1",
    }
    chunk_tokens = H3ShapePlan.build(4, 256, 448).current_tokens(text_tokens=0)
    full_tokens = H3ShapePlan.build(8, 256, 448).current_tokens(text_tokens=0)
    assert chunk_tokens < full_tokens
    role = H3RequestParserRole.__new__(H3RequestParserRole)
    role.memory_manager = _IdentityMemoryManager()
    role.max_total_tokens = chunk_tokens
    frame = next(
        role.parse_request(
            SimpleNamespace(gc_id="request", session_id="session"),
            {"input_request": request},
        )
    )
    generation = json.loads(frame["generation_params"])
    assert generation["stream"]["max_chunks"] == 2

    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import (
        _h3_admission_shape,
    )

    assert _h3_admission_shape(generation) == H3ShapePlan.build(4, 256, 448)


def test_diffusion_role_emits_each_committed_semantic_chunk() -> None:
    import torch

    from omni_flow.compute_flow.diffusion_v2.runtime.abort import (
        RequestAbortRegistry,
    )

    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import (
        H3ShapePlan,
    )
    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import H3DiffusionRole

    shape = H3ShapePlan.build(4, 256, 448)
    result_shape = SimpleNamespace(
        frames=shape.frames,
        height=256,
        width=448,
        audio_samples=shape.audio_samples,
    )
    chunks = tuple(
        SimpleNamespace(
            shape=result_shape,
            video_latent=torch.full((1, 1), float(index)),
            audio_latent=torch.full((1, 1), float(index)),
        )
        for index in range(2)
    )

    class _Runtime:
        @staticmethod
        def generate_semantic_chunks(_spec, _text, *, on_chunk, **_kwargs):
            for index, value in enumerate(chunks):
                on_chunk(index, value)
            return SimpleNamespace(chunks=chunks)

    role = H3DiffusionRole.__new__(H3DiffusionRole)
    role.memory_manager = _IdentityMemoryManager()
    role.variant = "fl2va"
    role.max_total_tokens = 70_000
    role.parallel_world_size = 1
    role.max_model_batch_rows = 1
    role.device = torch.device("cpu")
    role.runtime = _Runtime()
    role._forward_slots = asyncio.Semaphore(1)
    role._abort_registry = RequestAbortRegistry()
    role._generation_metadata = lambda _result, _condition, **kwargs: {
        "semantic_chunk": True,
        "semantic_chunk_index": kwargs["chunk_index"],
        "semantic_chunk_count": kwargs["chunk_count"],
        "semantic_chunk_final": kwargs["chunk_index"] == kwargs["chunk_count"] - 1,
        "frames": shape.frames,
        "audio_samples": shape.audio_samples,
    }
    current_tokens = shape.current_tokens(text_tokens=1)
    inputs = {
        "task_route": "t2va",
        "text_embeddings": torch.zeros(1, 5120),
        "text_tags": torch.zeros(1, dtype=torch.long),
        "video_condition_rows": torch.empty(0, 96),
        "audio_condition_rows": torch.empty(0, 32),
        "condition_metadata": json.dumps(
            {
                "keyframe_indices": [],
                "blocks": [],
                "current_tokens": current_tokens,
            }
        ),
            "generation_params": json.dumps(
                {
                "duration_seconds": 8,
                "height": 256,
                "width": 448,
                "num_steps": 2,
                "seed": 0,
                "stream": {
                    "mode": "chunk",
                    "max_chunks": 2,
                    "semantic_chunk_profile_ref": "minimax_h3.causal_latent.v1",
                    },
                }
            ),
            "output_contract": json.dumps(
                {"fps": 24, "sample_rate": 32000, "output_path": None}
            ),
        }

    async def collect():
        return [
            frame
            async for frame in role.generate(
                SimpleNamespace(gc_id="request", session_id="session"), inputs
            )
        ]

    frames = asyncio.run(collect())
    assert len(frames) == 2
    metadata = [json.loads(frame["generation_metadata"]) for frame in frames]
    assert all("streamed_output_contract" in frame for frame in frames)
    assert [item["semantic_chunk_index"] for item in metadata] == [0, 1]
    assert [item["semantic_chunk_final"] for item in metadata] == [False, True]
    assert [item["semantic_chunk_causal_modalities"] for item in metadata] == [
        ["video"],
        ["video"],
    ]


def test_condition_cache_hit_recomputes_current_request_admission() -> None:
    import torch

    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.condition_cache import (
        H3CachedCondition,
    )
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import (
        H3ShapePlan,
    )
    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import (
        H3ContextRole,
        _request_key,
    )
    from omni_flow.compute_flow.diffusion_v2.runtime.abort import (
        RequestAbortRegistry,
    )

    cached = H3CachedCondition(
        torch.zeros(2, 5120),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(3, 96),
        torch.zeros(4, 32),
        {
            "current_tokens": 999_999,
            "text_rows": 2,
            "video_condition_rows": 3,
            "audio_condition_rows": 4,
            "reference_count": 0,
            "blocks": [],
            "keyframe_indices": [],
        },
    )

    class _Cache:
        resident_bytes = 1

        @staticmethod
        def get(_key):
            return cached

    class _ReferenceCache:
        resident_bytes = 0

    role = H3ContextRole.__new__(H3ContextRole)
    role.memory_manager = _IdentityMemoryManager()
    role.variant = "ref2va"
    role.condition_cache = _Cache()
    role.reference_cache = _ReferenceCache()
    role.max_total_tokens = 70_000
    meta = SimpleNamespace(gc_id="request", session_id="session")
    token = RequestAbortRegistry().begin(_request_key(meta))
    frame = asyncio.run(
        role._encode_one(
            meta,
            {
                "task_route": "ref2va",
                "prompt": "test",
                "reference_plan": json.dumps({"items": []}),
                "generation_params": json.dumps(
                    {
                        "duration_seconds": 8,
                        "height": 256,
                        "width": 448,
                        "stream": {"mode": "chunk", "max_chunks": 2},
                    }
                ),
            },
            token=token,
        )
    )
    metadata = json.loads(frame["condition_metadata"])
    expected = H3ShapePlan.build(4, 256, 448).current_tokens(
        text_tokens=2, reference_tokens=7
    )
    assert metadata["current_tokens"] == expected
    assert metadata["condition_cache_hit"] is True


def test_request_builder_preserves_ordered_ref2va_conditions(tmp_path) -> None:
    image = tmp_path / "reference.png"
    video = tmp_path / "reference.mp4"
    payload = build_payload(
        task="ref2va",
        prompt="test",
        references=(("video", str(video)), ("image", str(image))),
    )
    conditions = payload["input_params"]["input_request"]["conditions"]
    assert [item["type"] for item in conditions] == ["video", "image"]


def test_abort_builder_uses_shared_entry_control_contract() -> None:
    assert build_abort_payload(" h3-session ") == {
        "name": "interrupt_or_abort",
        "meta": {"session_id": "h3-session"},
    }
    with pytest.raises(ValueError, match="non-empty"):
        build_abort_payload(" ")


def test_completed_response_is_found_inside_ndjson_data() -> None:
    expected = {"status": "completed", "path": "/tmp/result.mp4", "steps": 50}
    value = {"response": json.dumps(expected)}
    assert _decode_response_value(value) == expected


def test_low_step_output_cannot_be_mistaken_for_quality_validation() -> None:
    with pytest.raises(H3ValidationError, match="structural smoke"):
        _validation_level(2, allow_low_step_smoke=False)
    assert (
        _validation_level(2, allow_low_step_smoke=True)
        == "structural_smoke_not_for_quality"
    )
    assert (
        _validation_level(50, allow_low_step_smoke=False)
        == "quality_candidate_requires_semantic_review"
    )
    assert _normalize_transcript(" What a beautiful day! ") == ("what a beautiful day")


def test_single_visual_reference_survives_graph_batch_unwrapping(tmp_path) -> None:
    from PIL import Image
    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import (
        H3RequestParserRole,
        _load_images,
    )

    image_path = tmp_path / "first.png"
    Image.new("RGB", (448, 256), "red").save(image_path)
    role = H3RequestParserRole.__new__(H3RequestParserRole)
    role.memory_manager = _IdentityMemoryManager()
    role.max_total_tokens = 70_000
    frame = next(
        role.parse_request(
            SimpleNamespace(gc_id="request", session_id="session"),
            {
                "input_request": {
                    "task": "fl2va",
                    "prompt": "test",
                    "conditions": [
                        {"type": "image", "uri": str(image_path), "frame_index": 0}
                    ],
                    "target": {"duration_seconds": 4, "height": 256, "width": 448},
                    "num_inference_steps": 2,
                    "seed": 0,
                }
            },
        )
    )
    envelope = json.loads(frame["reference_plan"])
    assert envelope == {
        "items": [{"type": "image", "uri": str(image_path), "frame_index": 0}]
    }
    loaded = _load_images(envelope["items"])
    assert len(loaded) == 1 and loaded[0].size == (448, 256)


def test_request_parser_rejects_target_that_cannot_fit_before_conditioning() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.roles import (
        H3RequestParserRole,
    )

    role = H3RequestParserRole.__new__(H3RequestParserRole)
    role.memory_manager = _IdentityMemoryManager()
    role.max_total_tokens = 70_000
    with pytest.raises(ValueError, match="before conditioning"):
        next(
            role.parse_request(
                SimpleNamespace(gc_id="request", session_id="session"),
                {
                    "input_request": {
                        "task": "t2va",
                        "prompt": "test",
                        "target": {
                            "duration_seconds": 15,
                            "height": 768,
                            "width": 1344,
                        },
                        "num_inference_steps": 2,
                        "seed": 0,
                    }
                },
            )
        )


def test_mp4_inspector_validates_joint_media_contract(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("av")
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.pipeline import (
        mux_h3_tensors,
    )

    frames = 5
    height = 32
    width = 48
    ramp = torch.linspace(-1, 1, frames * height * width * 3).reshape(
        1, frames, height, width, 3
    )
    audio = torch.zeros(1, 2, 6400)
    path = mux_h3_tensors(ramp, audio, tmp_path / "joint.mp4")
    report = inspect_mp4(path, expected_width=width, expected_height=height)
    assert report["frames"] == frames
    assert report["audio_samples_decoded"] > 0
    assert report["video_codec"] in {"h264", "mpeg4"}
    assert report["audio_codec"] == "aac"


def test_reference_video_is_normalized_for_vae_qwen_and_audio(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("av")
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.media import (
        load_reference_video,
        load_reference_video_for_qwen,
    )
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.pipeline import (
        mux_h3_tensors,
    )

    video = torch.zeros(1, 48, 256, 256, 3)
    video[:, :, :, :, 0] = torch.linspace(0, 1, 48)[None, :, None, None]
    audio = torch.zeros(2, 64_000)
    source = mux_h3_tensors(video, audio, tmp_path / "reference.mp4")
    media = load_reference_video(str(source))
    assert media.frames.shape == (48, 768, 768, 3)
    assert media.qwen_frames.shape[0] == 4
    assert media.qwen_timestamps == pytest.approx((0.0, 0.5, 1.0, 1.5))
    assert media.audio is not None and media.audio.shape[0] == 2
    assert media.audio.shape[1] >= 63_000
    qwen_media = load_reference_video_for_qwen(str(source))
    assert qwen_media.frames.shape == media.qwen_frames.shape
    assert np.array_equal(qwen_media.frames, media.qwen_frames)
    assert qwen_media.qwen_timestamps == media.qwen_timestamps


def test_reference_temporal_budgets_are_fail_closed(tmp_path) -> None:
    pytest.importorskip("av")
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.media import (
        load_reference_audio,
        validate_reference_budget,
    )

    with pytest.raises(RuntimeError, match="total video"):
        validate_reference_budget(video_seconds=15.2, audio_seconds=0)
    with pytest.raises(RuntimeError, match="total audio"):
        validate_reference_budget(video_seconds=0, audio_seconds=15.2)

    source = tmp_path / "short-reference.wav"
    with wave.open(str(source), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(32_000)
        output.writeframes(b"\0" * 2 * 2 * 32_000)
    with pytest.raises(RuntimeError, match="audio references"):
        load_reference_audio(str(source))


def test_reference_descriptor_limits_are_checked_before_decode(tmp_path) -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.media import (
        H3_AUDIO_MAX_BYTES,
        validate_reference_uri,
    )

    image = tmp_path / "reference.png"
    image.write_bytes(b"not decoded during descriptor validation")
    validate_reference_uri(str(image), kind="image")
    validate_reference_uri("https://example.test/clip.MOV", kind="video")

    with pytest.raises(RuntimeError, match="audio reference format"):
        validate_reference_uri(str(tmp_path / "reference.mp4"), kind="audio")
    with pytest.raises(RuntimeError, match="unsupported media URI scheme"):
        validate_reference_uri("s3://bucket/reference.png", kind="image")

    oversized = tmp_path / "reference.wav"
    with oversized.open("wb") as output:
        output.truncate(H3_AUDIO_MAX_BYTES + 1)
    with pytest.raises(RuntimeError, match="15 MiB"):
        validate_reference_uri(str(oversized), kind="audio")


def test_ref2va_context_ir_uses_canonical_labels_and_embedded_audio() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.context_ir import (
        canonicalize_references,
        ensure_ref2va_context_ir,
        reference_labels,
    )

    references = (
        {"kind": "audio", "waveform": object()},
        {"kind": "video", "waveform": object()},
        {"kind": "image", "image": object()},
    )
    canonical = canonicalize_references(references)
    assert tuple(item["kind"] for item in canonical) == ("image", "video", "audio")
    assert reference_labels(references) == (
        "<Picture 1>",
        "<Audio 1>",
        "<Video 1>",
        "<Audio 2>",
    )
    context_ir = ensure_ref2va_context_ir(
        "The subject speaks naturally in a close-up shot.", references
    )
    assert all(label in context_ir for label in reference_labels(references))
    assert "detailed_description:" in context_ir
    assert "remains synchronized" in context_ir


def test_ref2va_supplied_context_ir_must_name_every_condition() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.context_ir import (
        ensure_ref2va_context_ir,
    )

    incomplete = "\n\n".join(
        (
            "subject_definitions:\n<Picture 1> is the subject.",
            "summary:\nAnimate the subject.",
            "retention_analysis:\n<Picture 1>: reference.",
            "detailed_description:\nThe subject speaks.",
            "overall_soundscape:\nUse synchronized speech.",
            "non_diegetic_music:\nN/A",
        )
    )
    with pytest.raises(RuntimeError, match="<Audio 1>"):
        ensure_ref2va_context_ir(
            incomplete,
            (
                {"kind": "image", "image": object()},
                {"kind": "audio", "waveform": object()},
            ),
        )


def test_ref2va_supplied_context_ir_requires_all_sections() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.context_ir import (
        ensure_ref2va_context_ir,
    )

    incomplete = "\n\n".join(
        (
            "subject_definitions:\n<Picture 1> is the subject.",
            "summary:\nAnimate the subject.",
            "retention_analysis:\n<Picture 1>: reference.",
            "detailed_description:\nThe subject moves.",
            "overall_soundscape:\nNatural room tone.",
        )
    )
    with pytest.raises(RuntimeError, match="non_diegetic_music"):
        ensure_ref2va_context_ir(incomplete, ({"kind": "image", "image": object()},))


def test_ref2va_dialogue_requires_stable_speaker_id() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.context_ir import (
        ensure_ref2va_context_ir,
    )

    context_ir = "\n\n".join(
        (
            "subject_definitions:\n<Picture 1> is the subject.",
            "summary:\nThe subject speaks.",
            "retention_analysis:\n<Picture 1>: reference.",
            "detailed_description:\nThe subject says <d>[English] Hello!</d>",
            "overall_soundscape:\nClear speech.",
            "non_diegetic_music:\nN/A",
        )
    )
    with pytest.raises(RuntimeError, match="speaker ID"):
        ensure_ref2va_context_ir(context_ir, ({"kind": "image", "image": object()},))


def test_checked_ref2va_dialogue_prompt_is_valid_context_ir() -> None:
    from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.context_ir import (
        ensure_ref2va_context_ir,
    )

    prompt = (
        Path(__file__).parents[1] / "prompts" / "ref2va_red_panda_audio_sync.txt"
    ).read_text(encoding="utf-8")
    assert (
        ensure_ref2va_context_ir(
            prompt,
            (
                {"kind": "image", "image": object()},
                {"kind": "audio", "waveform": object()},
            ),
        )
        == prompt.strip()
    )
