# SPDX-License-Identifier: Apache-2.0
"""Common request and rolling-history contracts for diffusion world models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import torch


class WorldModelMode(str, Enum):
    TEXT_TO_VIDEO = "text_to_video"
    IMAGE_TO_VIDEO = "image_to_video"
    POLICY = "policy"
    FORWARD_DYNAMICS = "forward_dynamics"
    INVERSE_DYNAMICS = "inverse_dynamics"

    @property
    def produces_action(self) -> bool:
        return self in {self.POLICY, self.INVERSE_DYNAMICS}

    @property
    def requires_action(self) -> bool:
        return self is self.FORWARD_DYNAMICS

    @property
    def requires_visual_condition(self) -> bool:
        return self in {
            self.IMAGE_TO_VIDEO,
            self.POLICY,
            self.FORWARD_DYNAMICS,
            self.INVERSE_DYNAMICS,
        }


def normalize_world_model_mode(value: Any) -> WorldModelMode:
    normalized = str(value or "text_to_video").strip().lower().replace("-", "_")
    aliases = {"t2v": "text_to_video", "i2v": "image_to_video"}
    try:
        return WorldModelMode(aliases.get(normalized, normalized))
    except ValueError as exc:
        raise ValueError(
            f"unsupported world-model mode {value!r}; expected one of "
            f"{[item.value for item in WorldModelMode]}"
        ) from exc


def action_tensor(
    value: Any,
    *,
    max_dim: int,
    expected_length: int | None = None,
    pad: bool = True,
) -> tuple["torch.Tensor", int]:
    """Validate one finite ``[T,D]`` action chunk and optionally right-pad D."""

    # The history/mode contracts are control-plane safe; tensor execution is
    # imported only when an action payload is normalized.
    import torch

    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim <= 0:
        raise ValueError("max_dim must be a positive integer")
    if expected_length is not None and (
        isinstance(expected_length, bool)
        or not isinstance(expected_length, int)
        or expected_length <= 0
    ):
        raise ValueError("expected_length must be a positive integer")
    if not isinstance(pad, bool):
        raise ValueError("pad must be a boolean")

    tensor = (
        value.detach().float()
        if isinstance(value, torch.Tensor)
        else torch.as_tensor(value, dtype=torch.float32)
    )
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2 or not tensor.shape[0] or not tensor.shape[1]:
        raise ValueError(
            f"action must have non-empty shape [T,D], got {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("action contains NaN or infinity")
    if expected_length is not None and int(tensor.shape[0]) != int(expected_length):
        raise ValueError(
            f"action length {tensor.shape[0]} does not match expected {expected_length}"
        )
    raw_dim = int(tensor.shape[1])
    if raw_dim > int(max_dim):
        raise ValueError(f"action dimension {raw_dim} exceeds model maximum {max_dim}")
    if pad and raw_dim < int(max_dim):
        tensor = torch.nn.functional.pad(tensor, (0, int(max_dim) - raw_dim))
    return tensor.contiguous(), raw_dim


@dataclass(frozen=True)
class WorldModelHistoryWindow:
    """Serializable control metadata; media tensors stay in global parameters."""

    turn: int = 0
    frame_count: int = 0
    action_count: int = 0
    max_frames: int = 121
    max_actions: int = 120
    frame_timestamps_ms: tuple[int, ...] = ()
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("turn", "frame_count", "action_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("max_frames", "max_actions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.frame_count > self.max_frames or self.action_count > self.max_actions:
            raise ValueError("world-model history count exceeds its window")
        timestamps = tuple(self.frame_timestamps_ms)
        if len(timestamps) > self.max_frames or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in timestamps
        ):
            raise ValueError("frame_timestamps_ms is invalid")
        if len(timestamps) > self.frame_count:
            raise ValueError("timestamps cannot exceed frame_count")
        if not isinstance(self.attributes, Mapping) or not all(
            isinstance(key, str) for key in self.attributes
        ):
            raise ValueError("attributes must be a string-keyed mapping")
        object.__setattr__(self, "frame_timestamps_ms", timestamps)
        object.__setattr__(self, "attributes", dict(self.attributes))

    def append(
        self,
        *,
        frame_timestamps_ms: Sequence[int] = (),
        action_count: int = 0,
        attributes: Mapping[str, Any] | None = None,
    ) -> "WorldModelHistoryWindow":
        if (
            isinstance(action_count, bool)
            or not isinstance(action_count, int)
            or action_count < 0
        ):
            raise ValueError("action_count must be a non-negative integer")
        raw_timestamps = tuple(frame_timestamps_ms)
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in raw_timestamps
        ):
            raise ValueError("frame_timestamps_ms must contain non-negative integers")
        timestamps = (
            self.frame_timestamps_ms + raw_timestamps
        )[-self.max_frames :]
        merged = dict(self.attributes)
        merged.update(dict(attributes or {}))
        return WorldModelHistoryWindow(
            turn=self.turn + 1,
            frame_count=min(
                self.max_frames, self.frame_count + len(raw_timestamps)
            ),
            action_count=min(self.max_actions, self.action_count + int(action_count)),
            max_frames=self.max_frames,
            max_actions=self.max_actions,
            frame_timestamps_ms=timestamps,
            attributes=merged,
        )


__all__ = (
    "WorldModelHistoryWindow",
    "WorldModelMode",
    "action_tensor",
    "normalize_world_model_mode",
)
