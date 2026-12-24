# SPDX-License-Identifier: Apache-2.0
"""Modality-neutral 3-D mRoPE grids for V2 world-model leaves."""

from __future__ import annotations

import math

import torch


def text_positions(num_tokens: int, temporal_offset: int = 0):
    ids = torch.arange(int(num_tokens), dtype=torch.long) + int(temporal_offset)
    return ids.unsqueeze(0).expand(3, -1).contiguous(), int(temporal_offset) + int(
        num_tokens
    )


def vision_positions(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    *,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 0,
):
    fps_modulation = bool(enable_fps_modulation and fps is not None)
    if fps_modulation:
        tokens_per_second = float(fps) / int(temporal_compression_factor)
        base_factor = (
            int(base_temporal_compression_factor)
            if base_temporal_compression_factor is not None
            else int(temporal_compression_factor)
        )
        base_tokens_per_second = float(base_fps) / base_factor
        frames = torch.arange(int(grid_t), dtype=torch.float32)
        time = (
            (
                (frames + int(start_frame_offset))
                / tokens_per_second
                * base_tokens_per_second
                + float(temporal_offset)
            )
            .view(-1, 1)
            .expand(-1, int(grid_h) * int(grid_w))
            .flatten()
        )
    else:
        time = (
            torch.arange(int(grid_t), dtype=torch.long)
            .view(-1, 1)
            .expand(-1, int(grid_h) * int(grid_w))
            .flatten()
            + int(temporal_offset)
            + int(start_frame_offset)
        )
    height = (
        torch.arange(int(grid_h), dtype=torch.long)
        .view(1, -1, 1)
        .expand(int(grid_t), -1, int(grid_w))
        .flatten()
    )
    width = (
        torch.arange(int(grid_w), dtype=torch.long)
        .view(1, 1, -1)
        .expand(int(grid_t), int(grid_h), -1)
        .flatten()
    )
    if fps_modulation:
        positions = torch.stack((time, height.float(), width.float()), dim=0)
    else:
        positions = torch.stack((time, height, width), dim=0)
    return positions, math.floor(positions.max().item()) + 1


def action_positions(
    grid_t: int,
    temporal_offset: int | float,
    *,
    action_fps: float | None,
    base_fps: float = 24.0,
    base_temporal_compression_factor: int = 4,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 1,
):
    return vision_positions(
        grid_t,
        1,
        1,
        temporal_offset,
        fps=action_fps,
        base_fps=base_fps,
        temporal_compression_factor=1,
        base_temporal_compression_factor=base_temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
        start_frame_offset=start_frame_offset,
    )


__all__ = ("action_positions", "text_positions", "vision_positions")
