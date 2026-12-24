# SPDX-License-Identifier: Apache-2.0
"""Composable MiniMax-H3 encode/generate/decode/mux pipeline."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import torch

from omni_flow.compute_flow.diffusion.runtime.abort import RequestAbortToken
from omni_flow.compute_flow.decoder.video_encoding import configure_canonical_h264

from .runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3LatentResult,
    H3TextCondition,
    H3VisualCondition,
)


def _raise_if_aborted(token: RequestAbortToken | None) -> None:
    if token is not None and token.requested:
        raise RuntimeError("H3 request cancelled")


class H3TextEncoderProtocol(Protocol):
    def encode(self, prompt: str, images: Sequence[Any] = ()) -> H3TextCondition: ...


class H3VideoVAEProtocol(Protocol):
    def encode_keyframes(
        self, images: Sequence[Any], *, frame_indices: Sequence[int]
    ) -> H3VisualCondition: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...


class H3AudioVAEProtocol(Protocol):
    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class H3DecodedResult:
    video: torch.Tensor
    audio: torch.Tensor
    latents: H3LatentResult


class H3EndToEndPipeline:
    """One H3 task partition composed from independently placeable leaves."""

    def __init__(
        self,
        *,
        text_encoder: H3TextEncoderProtocol,
        video_vae: H3VideoVAEProtocol,
        audio_vae: H3AudioVAEProtocol,
        diffusion: H3GenerationRuntime,
    ) -> None:
        for name, value, methods in (
            ("text_encoder", text_encoder, ("encode",)),
            ("video_vae", video_vae, ("encode_keyframes", "decode")),
            ("audio_vae", audio_vae, ("decode",)),
            ("diffusion", diffusion, ("generate_latents",)),
        ):
            if any(not callable(getattr(value, method, None)) for method in methods):
                raise TypeError(f"{name} does not implement {methods}")
        self.text_encoder = text_encoder
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.diffusion = diffusion

    def generate(
        self,
        spec: H3GenerateSpec,
        prompt: str,
        *,
        images: Sequence[Any] = (),
        keyframe_indices: Sequence[int] = (),
        abort_token: RequestAbortToken | None = None,
    ) -> H3DecodedResult:
        images = tuple(images)
        text = self.text_encoder.encode(prompt, images)
        visual = None
        if spec.task == "fl2va":
            visual = self.video_vae.encode_keyframes(
                images, frame_indices=keyframe_indices
            )
        latents = self.diffusion.generate_latents(
            spec,
            text,
            visual=visual,
            abort_token=abort_token,
        )
        video = self.video_vae.decode(latents.video_latent)
        audio = self.audio_vae.decode(latents.audio_latent)
        # VAE padding is an implementation detail; public products are trimmed
        # to the resolved joint timebase.
        video = video[:, : latents.shape.frames]
        audio = audio[..., : latents.shape.audio_samples]
        return H3DecodedResult(video, audio, latents)


def mux_h3_mp4(
    result: H3DecodedResult,
    output_path: str | Path,
    *,
    fps: int = 24,
    sample_rate: int = 32_000,
    abort_token: RequestAbortToken | None = None,
) -> Path:
    """Encode H3 video and stereo waveform into one MP4 using PyAV."""

    return mux_h3_tensors(
        result.video,
        result.audio,
        output_path,
        fps=fps,
        sample_rate=sample_rate,
        abort_token=abort_token,
    )


def mux_h3_tensors(
    video: torch.Tensor,
    audio: torch.Tensor,
    output_path: str | Path,
    *,
    fps: int = 24,
    sample_rate: int = 32_000,
    abort_token: RequestAbortToken | None = None,
) -> Path:
    """Encode decoded H3 products without constructing a fake latent result."""

    try:
        import av
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError("H3 MP4 mux requires PyAV") from exc
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    _raise_if_aborted(abort_token)
    video = video.detach().float().cpu()
    audio = audio.detach().float().cpu()
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[-1] != 3:
        raise ValueError(f"video must be [1,T,H,W,3], got {tuple(video.shape)}")
    if audio.ndim == 3 and audio.shape[0] == 1:
        audio = audio[0]
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError(f"audio must be [2,S], got {tuple(audio.shape)}")
    # Accept either normalized [0,1] RGB or model-native [-1,1].
    if float(video.min()) < 0:
        video = (video + 1.0) * 0.5
    video_u8 = (video.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    audio_np = audio.clamp(-1, 1).numpy().astype(np.float32, copy=False)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp.mp4", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with av.open(str(temporary), mode="w") as container:
            try:
                video_stream = container.add_stream("libx264", rate=fps)
                configure_canonical_h264(video_stream)
            except av.AVError:
                video_stream = container.add_stream("mpeg4", rate=fps)
            video_stream.width = int(video_u8.shape[3])
            video_stream.height = int(video_u8.shape[2])
            video_stream.pix_fmt = "yuv420p"
            audio_stream = container.add_stream("aac", rate=sample_rate)
            audio_stream.layout = "stereo"
            audio_stream.time_base = Fraction(1, sample_rate)

            for frame_array in video_u8[0]:
                _raise_if_aborted(abort_token)
                frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
                for packet in video_stream.encode(frame):
                    container.mux(packet)
            for packet in video_stream.encode():
                container.mux(packet)

            block = 1024
            for offset in range(0, audio_np.shape[1], block):
                _raise_if_aborted(abort_token)
                samples = audio_np[:, offset : offset + block]
                if samples.shape[1] < block:
                    samples = np.pad(samples, ((0, 0), (0, block - samples.shape[1])))
                frame = av.AudioFrame.from_ndarray(
                    samples, format="fltp", layout="stereo"
                )
                frame.sample_rate = sample_rate
                frame.pts = offset
                frame.time_base = Fraction(1, sample_rate)
                for packet in audio_stream.encode(frame):
                    container.mux(packet)
            for packet in audio_stream.encode():
                container.mux(packet)
        _raise_if_aborted(abort_token)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


__all__ = (
    "H3DecodedResult",
    "H3EndToEndPipeline",
    "mux_h3_mp4",
    "mux_h3_tensors",
)
