# SPDX-License-Identifier: Apache-2.0
"""Native H3 shape, schedule, patchification, and dual-solver primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from .adapter import (
    H3_AUDIO_FLOW_SHIFT,
    H3_AUDIO_SAMPLE_RATE,
    H3_FPS,
    H3_MAX_DURATION_SECONDS,
    H3_MIN_DURATION_SECONDS,
    H3_VIDEO_FLOW_SHIFT,
)


class H3MathError(ValueError):
    """Raised when an H3 tensor or schedule violates its exact geometry."""


@dataclass(frozen=True, slots=True)
class H3ShapePlan:
    duration_seconds: float
    height: int
    width: int
    frames: int
    audio_samples: int
    video_latent_t: int
    video_latent_h: int
    video_latent_w: int
    audio_latent_t: int
    video_tokens: int
    audio_tokens: int

    @classmethod
    def build(cls, duration_seconds: float, height: int, width: int) -> "H3ShapePlan":
        if isinstance(duration_seconds, bool) or not isinstance(
            duration_seconds, (int, float)
        ):
            raise H3MathError("duration_seconds must be numeric")
        duration = float(duration_seconds)
        if not math.isfinite(duration) or not (
            H3_MIN_DURATION_SECONDS <= duration <= H3_MAX_DURATION_SECONDS
        ):
            raise H3MathError("H3 duration_seconds must be finite and between 4 and 15")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (height, width)
        ):
            raise H3MathError("height and width must be integers")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise H3MathError("height and width must be positive multiples of 32")
        if not 0.25 <= width / height <= 4.0:
            raise H3MathError("aspect ratio must be between 1:4 and 4:1")
        requested_frames = int(round(duration * H3_FPS))
        frames = requested_frames
        while frames % 17 != 5:
            frames += 1
        # The released causal VAE emits 5n+2 latent frames for 17n+5 pixels.
        video_latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        video_latent_h = height // 16
        video_latent_w = width // 16
        audio_latent_t = round((frames / H3_FPS) * 40)
        # The released 32 kHz AudioVAE has a fixed 800-sample hop.  Reporting
        # the continuous video duration here would overstate the decoded
        # waveform by up to half a latent hop.
        audio_samples = audio_latent_t * (H3_AUDIO_SAMPLE_RATE // 40)
        video_tokens = video_latent_t * (video_latent_h // 2) * (video_latent_w // 2)
        audio_tokens = 2 * audio_latent_t
        return cls(
            duration,
            height,
            width,
            frames,
            audio_samples,
            video_latent_t,
            video_latent_h,
            video_latent_w,
            audio_latent_t,
            video_tokens,
            audio_tokens,
        )

    def current_tokens(self, *, text_tokens: int, reference_tokens: int = 0) -> int:
        for name, value in (
            ("text_tokens", text_tokens),
            ("reference_tokens", reference_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise H3MathError(f"{name} must be a non-negative integer")
        return text_tokens + reference_tokens + self.video_tokens + self.audio_tokens


@dataclass(frozen=True, slots=True)
class H3DualSchedule:
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.video_sigmas) < 2 or len(self.video_sigmas) != len(
            self.audio_sigmas
        ):
            raise H3MathError("dual schedule requires equally sized sigma sequences")
        for name, sigmas in (
            ("video_sigmas", self.video_sigmas),
            ("audio_sigmas", self.audio_sigmas),
        ):
            if any(not math.isfinite(value) or value < 0 for value in sigmas):
                raise H3MathError(f"{name} contains an invalid sigma")
            if any(left < right for left, right in zip(sigmas, sigmas[1:])):
                raise H3MathError(f"{name} must be monotonically non-increasing")
            if not math.isclose(sigmas[-1], 0.0, abs_tol=1e-12):
                raise H3MathError(f"{name} must terminate at zero")

    @property
    def num_steps(self) -> int:
        return len(self.video_sigmas) - 1


def _shift_sigma(sigma: float, shift: float) -> float:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def build_dual_schedule(
    num_steps: int,
    *,
    video_shift: float = H3_VIDEO_FLOW_SHIFT,
    audio_shift: float = H3_AUDIO_FLOW_SHIFT,
) -> H3DualSchedule:
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 2:
        raise H3MathError("num_steps must contain at least two sigma points")
    for name, shift in (("video_shift", video_shift), ("audio_shift", audio_shift)):
        if not isinstance(shift, (int, float)) or isinstance(shift, bool):
            raise H3MathError(f"{name} must be numeric")
        if not math.isfinite(float(shift)) or shift <= 0:
            raise H3MathError(f"{name} must be finite and positive")
    base = tuple(1.0 - index / (num_steps - 1) for index in range(num_steps))
    return H3DualSchedule(
        tuple(_shift_sigma(value, float(video_shift)) for value in base),
        tuple(_shift_sigma(value, float(audio_shift)) for value in base),
    )


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - production dependency
        raise RuntimeError("H3 tensor primitives require PyTorch") from exc
    return torch


def patchify_video_latent(latent: "torch.Tensor") -> "torch.Tensor":
    """Convert ``[B,C,T,H,W]`` f16t4d24 latents to packed 1x2x2 rows."""

    torch = _require_torch()
    if not isinstance(latent, torch.Tensor) or latent.ndim != 5:
        raise H3MathError("video latent must be a rank-5 torch.Tensor")
    batch, channels, frames, height, width = latent.shape
    if channels != 24 or height % 2 or width % 2:
        raise H3MathError("video latent must have C=24 and even spatial dimensions")
    return (
        latent.reshape(batch, channels, frames, height // 2, 2, width // 2, 2)
        .permute(0, 2, 3, 5, 1, 4, 6)
        .reshape(batch, frames * (height // 2) * (width // 2), channels * 4)
        .contiguous()
    )


def unpatchify_video_tokens(
    tokens: "torch.Tensor", *, frames: int, height: int, width: int
) -> "torch.Tensor":
    torch = _require_torch()
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
        raise H3MathError("video tokens must be a rank-3 torch.Tensor")
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (frames, height, width)
        )
        or height % 2
        or width % 2
    ):
        raise H3MathError("unpatchify geometry must be positive with even H/W")
    batch, rows, width_in = tokens.shape
    expected_rows = frames * (height // 2) * (width // 2)
    if rows != expected_rows or width_in != 96:
        raise H3MathError(
            f"video token shape must be [B,{expected_rows},96], got {tuple(tokens.shape)}"
        )
    return (
        tokens.reshape(batch, frames, height // 2, width // 2, 24, 2, 2)
        .permute(0, 4, 1, 2, 5, 3, 6)
        .reshape(batch, 24, frames, height, width)
        .contiguous()
    )


def pack_audio_latent(latent: "torch.Tensor") -> "torch.Tensor":
    """Convert ``[B,channel,T,dim]`` audio latents to channel-major rows."""

    torch = _require_torch()
    if not isinstance(latent, torch.Tensor) or latent.ndim != 4:
        raise H3MathError("audio latent must be a rank-4 torch.Tensor")
    batch, channels, steps, width = latent.shape
    if channels != 2 or width != 32 or steps <= 0:
        raise H3MathError("audio latent must have shape [B,2,T,32] with T>0")
    return latent.reshape(batch, channels * steps, width).contiguous()


def unpack_audio_tokens(tokens: "torch.Tensor", *, steps: int) -> "torch.Tensor":
    """Restore channel-major audio rows to ``[B,2,T,32]`` latents."""

    torch = _require_torch()
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
        raise H3MathError("audio tokens must be a rank-3 torch.Tensor")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise H3MathError("audio steps must be positive")
    batch, rows, width = tokens.shape
    if rows != 2 * steps or width != 32:
        raise H3MathError(
            f"audio token shape must be [B,{2 * steps},32], got {tuple(tokens.shape)}"
        )
    return tokens.reshape(batch, 2, steps, 32).contiguous()


def _apply_update_mask(original: Any, updated: Any, mask: Any, name: str) -> Any:
    torch = _require_torch()
    if mask is None:
        return updated
    if not isinstance(mask, torch.Tensor) or mask.dtype is not torch.bool:
        raise H3MathError(f"{name} must be a boolean torch.Tensor")
    try:
        return torch.where(mask.to(device=original.device), updated, original)
    except RuntimeError as exc:
        raise H3MathError(f"{name} is not broadcastable to latent shape") from exc


def dual_euler_step(
    video_latent: "torch.Tensor",
    audio_latent: "torch.Tensor",
    video_prediction: "torch.Tensor",
    audio_prediction: "torch.Tensor",
    schedule: H3DualSchedule,
    step_index: int,
    *,
    video_update_mask: "torch.Tensor | None" = None,
    audio_update_mask: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Advance video/audio latents while preserving immutable condition rows."""

    torch = _require_torch()
    values = (video_latent, audio_latent, video_prediction, audio_prediction)
    if not all(isinstance(value, torch.Tensor) for value in values):
        raise H3MathError("dual Euler inputs must be torch.Tensor values")
    if video_latent.shape != video_prediction.shape:
        raise H3MathError("video prediction shape must match video latent")
    if audio_latent.shape != audio_prediction.shape:
        raise H3MathError("audio prediction shape must match audio latent")
    if isinstance(step_index, bool) or not isinstance(step_index, int):
        raise H3MathError("step_index must be an integer")
    if not 0 <= step_index < schedule.num_steps:
        raise H3MathError("step_index is outside the schedule")
    # The network predicts rectified-flow velocity and H3 uses Euler eta=0.
    # x0 = x_t + sigma_t * v; interpolation to sigma_next simplifies to
    # x_next = x_t + (sigma_t - sigma_next) * v.
    video_delta = (
        schedule.video_sigmas[step_index] - schedule.video_sigmas[step_index + 1]
    )
    audio_delta = (
        schedule.audio_sigmas[step_index] - schedule.audio_sigmas[step_index + 1]
    )
    video_next = video_latent + video_prediction.to(video_latent.dtype) * video_delta
    audio_next = audio_latent + audio_prediction.to(audio_latent.dtype) * audio_delta
    return (
        _apply_update_mask(
            video_latent, video_next, video_update_mask, "video_update_mask"
        ),
        _apply_update_mask(
            audio_latent, audio_next, audio_update_mask, "audio_update_mask"
        ),
    )


__all__ = (
    "H3DualSchedule",
    "H3MathError",
    "H3ShapePlan",
    "build_dual_schedule",
    "dual_euler_step",
    "pack_audio_latent",
    "patchify_video_latent",
    "unpack_audio_tokens",
    "unpatchify_video_tokens",
)
