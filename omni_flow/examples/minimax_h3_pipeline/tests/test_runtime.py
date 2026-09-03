from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from omni_flow.compute_flow.diffusion_v2.identity import RequestGeneration
from omni_flow.compute_flow.diffusion_v2.runtime.abort import (
    AbortReason,
    RequestAbortToken,
)
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.layout import (
    H3ReferenceBlock,
    build_fl2va_layout,
    build_ref2va_layout,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.components import (
    _normalize_decoded_video,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import H3ShapePlan
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.native import (
    H3NativeOutput,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.pipeline import (
    H3EndToEndPipeline,
    mux_h3_mp4,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3ReferenceCondition,
    H3RuntimeError,
    H3TextCondition,
    H3VisualCondition,
    _StepMetadataPlan,
    _step_metadata,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.tp_runtime import (
    _cpu_text,
)


def test_tp_transport_owns_cpu_tensor_storage() -> None:
    embeddings = torch.arange(3 * 5120, dtype=torch.float32).reshape(3, 5120)
    tags = torch.arange(3, dtype=torch.long)

    transported = _cpu_text(H3TextCondition(embeddings, tags))

    torch.testing.assert_close(transported.embeddings, embeddings)
    torch.testing.assert_close(transported.token_tags, tags)
    assert transported.embeddings.data_ptr() != embeddings.data_ptr()
    assert transported.token_tags.data_ptr() != tags.data_ptr()


class _ZeroDenoiser:
    def __init__(self, token: RequestAbortToken | None = None) -> None:
        self.calls = 0
        self.token = token

    def __call__(self, packed):
        self.calls += 1
        if self.token is not None and self.calls == 1:
            self.token.request_abort(AbortReason.CLIENT, observed_ns=1)
        return H3NativeOutput(
            torch.zeros_like(packed.video), torch.zeros_like(packed.audio)
        )


class _CaptureDenoiser(_ZeroDenoiser):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = []

    def __call__(self, packed):
        self.inputs.append(packed)
        return super().__call__(packed)


class _PreparedCaptureDenoiser(_CaptureDenoiser):
    def __init__(self) -> None:
        super().__init__()
        self.prepare_calls = 0

    def prepare_text(self, text):
        self.prepare_calls += 1
        return torch.ones(text.shape[0], text.shape[1], 7)

    def __call__(self, packed):
        assert packed.encoded_text is not None
        assert packed.encoded_text.shape[-1] == 7
        return super().__call__(packed)


class _Text:
    def encode(self, prompt, images=()):
        assert prompt and not images
        return H3TextCondition(
            torch.zeros(3, 5120, dtype=torch.bfloat16),
            torch.ones(3, dtype=torch.long),
        )


class _VideoVAE:
    def encode_keyframes(self, images, *, frame_indices):
        raise AssertionError("T2VA must not call keyframe encode")

    def decode(self, latent):
        batch, _, _, height, width = latent.shape
        return torch.zeros(batch, 107, height * 16, width * 16, 3)


class _AudioVAE:
    def decode(self, latent):
        return torch.zeros(2, 200_000)


def _spec(steps: int = 3) -> H3GenerateSpec:
    return H3GenerateSpec("t2va", 4.0, 32, 32, steps, 7)


def test_h3_shape_and_layout_use_released_17n_plus_5_geometry() -> None:
    shape = H3ShapePlan.build(4.0, 32, 64)
    assert shape.frames == 107
    assert shape.video_latent_t == 32
    assert shape.audio_latent_t == 178
    assert shape.audio_samples == 142_400
    layout = build_fl2va_layout(shape, text_tags=torch.ones(5, dtype=torch.long))
    assert layout.sequence_length % 64 == 0
    assert layout.used_length == 5 + shape.video_tokens + shape.audio_tokens
    assert layout.document_ids[: layout.used_length].eq(0).all()
    assert layout.document_ids[layout.used_length :].eq(1).all()


def test_h3_layout_uses_checkpoint_rope_coordinates() -> None:
    shape = H3ShapePlan.build(4.0, 32, 64)
    text_rows = 5
    layout = build_fl2va_layout(
        shape,
        text_tags=torch.ones(text_rows, dtype=torch.long),
        keyframe_indices=(0, shape.frames - 1),
    )
    frame_rows = (shape.video_latent_h // 2) * (shape.video_latent_w // 2)
    condition_rows = 2 * frame_rows
    target_start = text_rows + condition_rows + shape.audio_tokens
    target_positions = layout.position_ids[
        target_start : target_start + shape.video_tokens
    ].reshape(shape.video_latent_t, frame_rows, 3)

    # Spatial coordinates are aspect-ratio aware, endpoint exclusive, and
    # scaled by the checkpoint's fixed interpolation factor 32.
    sqrt_area = math.sqrt(shape.video_latent_h * shape.video_latent_w)
    expected_h0 = ((1.0 - shape.video_latent_h / sqrt_area) * 0.5) * 32.0
    expected_w0 = ((1.0 - shape.video_latent_w / sqrt_area) * 0.5) * 32.0
    assert target_positions[0, 0, 1].item() == pytest.approx(expected_h0)
    assert target_positions[0, 0, 2].item() == pytest.approx(expected_w0)

    # Temporal origins follow the VAE's periodic 1,4,4,4,4 pixel-frame
    # pattern, each rescaled by 5/3.  A constant stride is incorrect.
    assert target_positions[:6, 0, 0].tolist() == pytest.approx(
        [
            text_rows,
            text_rows + 5 / 3,
            text_rows + 25 / 3,
            text_rows + 15,
            text_rows + 65 / 3,
            text_rows + 85 / 3,
        ]
    )
    first_cond = layout.position_ids[text_rows, 0].item()
    last_cond = layout.position_ids[text_rows + frame_rows, 0].item()
    spans = [
        5 / 3 * (1, 4, 4, 4, 4)[index % 5] for index in range(shape.video_latent_t)
    ]
    assert first_cond == pytest.approx(text_rows)
    assert last_cond == pytest.approx(text_rows + sum(spans) - 5 / 3)


def test_step_metadata_four_class_plan_matches_full_row_reference() -> None:
    shape = H3ShapePlan.build(4.0, 32, 64)
    layout = build_ref2va_layout(
        shape,
        text_tags=torch.ones(5, dtype=torch.long),
        references=(
            H3ReferenceBlock("image", latent_t=1, latent_h=2, latent_w=4),
            H3ReferenceBlock("audio", audio_t=3),
        ),
    )
    plan = _StepMetadataPlan.build(layout, device=torch.device("cpu"))
    for video_sigma, audio_sigma in ((1.0, 1.0), (0.5, 0.25), (0.0, 0.0)):
        expected = _step_metadata(
            layout,
            video_sigma=video_sigma,
            audio_sigma=audio_sigma,
            device=torch.device("cpu"),
        )
        actual = plan.materialize(video_sigma=video_sigma, audio_sigma=audio_sigma)
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])


def test_end_to_end_t2va_runtime_uses_one_state_machine() -> None:
    denoiser = _ZeroDenoiser()
    pipeline = H3EndToEndPipeline(
        text_encoder=_Text(),
        video_vae=_VideoVAE(),
        audio_vae=_AudioVAE(),
        diffusion=H3GenerationRuntime(denoiser, device="cpu"),
    )
    result = pipeline.generate(_spec(), "a concise prompt")
    assert denoiser.calls == 2
    assert result.video.shape == (1, 107, 32, 32, 3)
    assert result.audio.shape == (2, result.latents.shape.audio_samples)
    assert len(result.latents.metrics) == 2
    assert torch.isfinite(result.latents.video_latent).all()
    assert torch.isfinite(result.latents.audio_latent).all()


def test_invariant_text_condition_is_prepared_once_for_all_steps() -> None:
    denoiser = _PreparedCaptureDenoiser()
    result = H3GenerationRuntime(denoiser, device="cpu").generate_latents(
        _spec(steps=4), _Text().encode("prompt")
    )
    assert len(result.metrics) == 3
    assert denoiser.calls == 3
    assert denoiser.prepare_calls == 1
    assert result.condition_refine_ns > 0
    assert result.condition_refine_reuses == 2
    assert all(
        packed.encoded_text is denoiser.inputs[0].encoded_text
        for packed in denoiser.inputs
    )


def test_runtime_step_batch_keys_are_seed_and_step_independent() -> None:
    denoiser = _CaptureDenoiser()
    runtime = H3GenerationRuntime(denoiser, device="cpu")
    runtime.generate_latents(_spec(steps=3), _Text().encode("first"))
    runtime.generate_latents(
        H3GenerateSpec("t2va", 4.0, 32, 32, 3, 99),
        _Text().encode("second"),
    )
    first_request = tuple(item.batch_key for item in denoiser.inputs[:2])
    second_request = tuple(item.batch_key for item in denoiser.inputs[2:])
    assert first_request == second_request
    assert all(item is not None for item in first_request)
    assert first_request[0] == first_request[1]
    assert all(
        item.batch_token_count == item.position_ids.shape[0] for item in denoiser.inputs
    )


def test_mux_abort_preserves_existing_durable_artifact(tmp_path: Path) -> None:
    pytest.importorskip("av")
    output = tmp_path / "durable.mp4"
    output.write_bytes(b"previous-complete-artifact")
    key = RequestKey("session", "mux")
    token = RequestAbortToken(RequestGeneration(key, 0))
    token.request_abort(AbortReason.CLIENT, observed_ns=1)

    with pytest.raises(RuntimeError, match="cancelled"):
        mux_h3_mp4(
            H3EndToEndPipeline(
                text_encoder=_Text(),
                video_vae=_VideoVAE(),
                audio_vae=_AudioVAE(),
                diffusion=H3GenerationRuntime(_ZeroDenoiser(), device="cpu"),
            ).generate(_spec(steps=2), "prompt"),
            output,
            abort_token=token,
        )
    assert output.read_bytes() == b"previous-complete-artifact"
    assert list(tmp_path.glob(".*.tmp.mp4")) == []


def test_initial_noise_matches_checkpoint_channel_major_rng_contract() -> None:
    runtime = H3GenerationRuntime(_ZeroDenoiser(), device="cpu")
    spec = _spec(steps=2)
    result = runtime.generate_latents(spec, _Text().encode("prompt"))
    shape = result.shape
    video_generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    expected_video = torch.randn(
        1,
        24,
        shape.video_latent_t,
        shape.video_latent_h,
        shape.video_latent_w,
        generator=video_generator,
    )
    audio_generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    expected_audio = torch.randn(
        shape.audio_tokens, 32, generator=audio_generator
    ).reshape(1, 2, shape.audio_latent_t, 32)
    assert torch.equal(result.video_latent, expected_video)
    assert torch.equal(result.audio_latent, expected_audio)


def test_fl2va_condition_is_lightly_noised_pinned_and_tagged_at_point_999() -> None:
    denoiser = _CaptureDenoiser()
    runtime = H3GenerationRuntime(denoiser, device="cpu")
    spec = H3GenerateSpec("fl2va", 4.0, 32, 32, 3, 7)
    clean = torch.full((1, 96), 0.25)
    visual = H3VisualCondition(clean, (0,))
    runtime.generate_latents(spec, _Text().encode("prompt"), visual=visual)
    assert len(denoiser.inputs) == 2
    first, second = denoiser.inputs
    condition_row = int(first.video_indices[0])
    first_timestep = first.timestep[first.timestep_indices[condition_row]]
    second_timestep = second.timestep[second.timestep_indices[condition_row]]
    assert first_timestep.item() == pytest.approx(0.999)
    assert second_timestep.item() == pytest.approx(0.999)
    assert not torch.equal(first.video[0, 0], clean[0])
    assert torch.equal(first.video[0, 0], second.video[0, 0])


def test_ref2va_layout_preserves_reference_order_and_target_origin() -> None:
    shape = H3ShapePlan.build(4.0, 32, 64)
    blocks = (
        H3ReferenceBlock("image", latent_t=1, latent_h=2, latent_w=4),
        H3ReferenceBlock("audio", audio_t=3),
        H3ReferenceBlock("video", latent_t=2, latent_h=2, latent_w=4, audio_t=2),
    )
    layout = build_ref2va_layout(
        shape,
        text_tags=torch.ones(5, dtype=torch.long),
        references=blocks,
    )
    assert (~layout.video_update_mask).sum().item() == 2 + 4
    assert (~layout.audio_update_mask).sum().item() == 6 + 4
    assert layout.video_indices[0].item() == 5
    assert layout.audio_indices[0].item() == 7
    target_origin = 5 + 1 + 3 + 25 / 3
    target_audio_row = int((~layout.audio_update_mask).sum().item())
    target_video_row = int((~layout.video_update_mask).sum().item())
    target_audio_index = layout.audio_indices[target_audio_row]
    target_video_index = layout.video_indices[target_video_row]
    assert layout.position_ids[target_audio_index, 0].item() == pytest.approx(
        target_origin
    )
    assert layout.position_ids[target_video_index, 0].item() == pytest.approx(
        target_origin
    )


def test_ref2va_reference_rows_are_pinned_with_distinct_timesteps() -> None:
    denoiser = _CaptureDenoiser()
    runtime = H3GenerationRuntime(denoiser, device="cpu")
    spec = H3GenerateSpec("ref2va", 4.0, 32, 32, 3, 7)
    blocks = (
        H3ReferenceBlock("image", latent_t=1, latent_h=2, latent_w=2),
        H3ReferenceBlock("audio", audio_t=2),
    )
    reference = H3ReferenceCondition(
        blocks,
        visual_rows=torch.full((1, 96), 0.25),
        audio_rows=torch.full((4, 32), 0.5),
    )
    result = runtime.generate_latents(
        spec,
        _Text().encode("prompt"),
        reference=reference,
    )
    assert result.video_latent.shape[2:] == (32, 2, 2)
    assert len(denoiser.inputs) == 2
    first, second = denoiser.inputs
    visual_row = int(first.video_indices[0])
    audio_row = int(first.audio_indices[0])
    visual_t = first.timestep[first.timestep_indices[visual_row]]
    audio_t = first.timestep[first.timestep_indices[audio_row]]
    assert visual_t.item() == pytest.approx(0.999)
    assert audio_t.item() == pytest.approx(1.0)
    assert torch.equal(first.video[0, 0], second.video[0, 0])
    assert torch.equal(first.audio[0, 0], second.audio[0, 0])
    assert torch.equal(first.audio[0, 0], reference.audio_rows[0])


def test_abort_is_observed_at_the_next_denoise_safe_point() -> None:
    generation = RequestGeneration(RequestKey("h3", "abort"), 0)
    token = RequestAbortToken(generation)
    denoiser = _ZeroDenoiser(token)
    runtime = H3GenerationRuntime(denoiser, device="cpu")
    text = _Text().encode("prompt")
    with pytest.raises(H3RuntimeError, match="aborted"):
        runtime.generate_latents(_spec(steps=3), text, abort_token=token)
    assert denoiser.calls == 1


def test_mux_writes_a_nonempty_mp4(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pipeline = H3EndToEndPipeline(
        text_encoder=_Text(),
        video_vae=_VideoVAE(),
        audio_vae=_AudioVAE(),
        diffusion=H3GenerationRuntime(_ZeroDenoiser(), device="cpu"),
    )
    result = pipeline.generate(_spec(steps=2), "prompt")
    path = mux_h3_mp4(result, tmp_path / "h3.mp4")
    assert path.is_file() and path.stat().st_size > 1024


def test_checkpoint_video_layout_is_normalized_to_channel_last() -> None:
    native = torch.zeros(1, 3, 5, 8, 12)
    public = _normalize_decoded_video(native)
    assert public.shape == (1, 5, 8, 12, 3)
    assert public.is_contiguous()
    already_public = torch.zeros(1, 5, 8, 12, 3)
    assert _normalize_decoded_video(already_public).shape == already_public.shape
