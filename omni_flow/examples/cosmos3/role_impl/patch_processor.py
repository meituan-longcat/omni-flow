"""Cosmos3 image/video patchification for Nano and Edge vision towers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tv_functional


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
    num_frames: int = 1,
    temporal_factor: int = 1,
) -> tuple[int, int]:
    """Resize while preserving aspect ratio and patch-grid divisibility."""

    if num_frames < temporal_factor:
        raise ValueError(
            f"frame count must be at least temporal_factor={temporal_factor}: "
            f"{num_frames}"
        )
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height = int(height * scale)
        width = int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"image aspect ratio is too large: {(height, width)}")
    resized_h = round(height / factor) * factor
    resized_w = round(width / factor) * factor
    padded_frames = round(num_frames / temporal_factor) * temporal_factor
    pixels = padded_frames * resized_h * resized_w
    if pixels > max_pixels:
        scale = math.sqrt((num_frames * height * width) / max_pixels)
        resized_h = max(factor, math.floor(height / scale / factor) * factor)
        resized_w = max(factor, math.floor(width / scale / factor) * factor)
    elif pixels < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        resized_h = math.ceil(height * scale / factor) * factor
        resized_w = math.ceil(width * scale / factor) * factor
    return resized_h, resized_w


@dataclass(frozen=True)
class CosmosPatchifiedVision:
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor


class CosmosVisionPatchProcessor:
    """Normalize and patchify without an HF processor runtime dependency."""

    def __init__(
        self,
        *,
        patch_size: int = 16,
        merge_size: int = 2,
        temporal_patch_size: int = 2,
        min_pixels: int = 65536,
        max_pixels: int = 16777216,
        channel_last_patches: bool = False,
    ) -> None:
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.channel_last_patches = bool(channel_last_patches)

    @staticmethod
    def _rgb_tensor(frame: Image.Image | np.ndarray | torch.Tensor) -> torch.Tensor:
        if not isinstance(frame, Image.Image):
            if isinstance(frame, torch.Tensor):
                value = frame.detach().cpu()
                if value.ndim == 3 and value.shape[0] in (1, 3, 4):
                    value = value.permute(1, 2, 0)
                frame = Image.fromarray(value.numpy().astype(np.uint8))
            else:
                frame = Image.fromarray(np.asarray(frame).astype(np.uint8))
        # HF fast image/video processors resize the original uint8 tensor and
        # only convert to floating point during rescale/normalize. Bicubic
        # interpolation rounds differently when the input is promoted before
        # resize, which is visible in ViT outputs.
        array = np.asarray(frame.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1)

    def __call__(
        self,
        frames: Image.Image | np.ndarray | torch.Tensor | Sequence,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        resized_height: int | None = None,
        resized_width: int | None = None,
    ) -> CosmosPatchifiedVision:
        is_still_image = isinstance(frames, (Image.Image, np.ndarray, torch.Tensor))
        if is_still_image:
            frames = [frames]
        frames = list(frames)
        if not frames:
            raise ValueError("vision input contains no frames")
        first = self._rgb_tensor(frames[0])
        factor = self.patch_size * self.merge_size
        if resized_height is None or resized_width is None:
            resized_height, resized_width = smart_resize(
                int(first.shape[1]),
                int(first.shape[2]),
                factor=factor,
                min_pixels=self.min_pixels if min_pixels is None else int(min_pixels),
                max_pixels=self.max_pixels if max_pixels is None else int(max_pixels),
                # Image processor limits are spatial. Video processor limits
                # cover the complete temporal volume.
                num_frames=1 if is_still_image else len(frames),
                temporal_factor=1 if is_still_image else self.temporal_patch_size,
            )
        if resized_height % factor or resized_width % factor:
            raise ValueError(
                f"resized dimensions must be divisible by {factor}: "
                f"{(resized_height, resized_width)}"
            )
        tensors = []
        for frame in frames:
            value = self._rgb_tensor(frame)
            value = tv_functional.resize(
                value,
                [int(resized_height), int(resized_width)],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ).float().div_(127.5).sub_(1.0)
            tensors.append(value)
        patches = torch.stack(tensors, dim=0)
        if pad := (-patches.shape[0]) % self.temporal_patch_size:
            patches = torch.cat((patches, patches[-1:].expand(pad, -1, -1, -1)))
        grid_t = patches.shape[0] // self.temporal_patch_size
        grid_h = int(resized_height) // self.patch_size
        grid_w = int(resized_width) // self.patch_size
        patches = patches.view(
            grid_t,
            self.temporal_patch_size,
            3,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        if self.channel_last_patches:
            # Cosmos3 Edge consumes H,W,C,T values within each patch while
            # Qwen/Nano consumes C,T,H,W.
            patches = patches.permute(0, 3, 6, 4, 7, 5, 8, 2, 1)
        else:
            patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        patches = patches.reshape(
            grid_t * grid_h * grid_w,
            3 * self.temporal_patch_size * self.patch_size * self.patch_size,
        ).contiguous()
        return CosmosPatchifiedVision(
            pixel_values=patches,
            grid_thw=torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.int32),
        )


__all__ = ["CosmosPatchifiedVision", "CosmosVisionPatchProcessor", "smart_resize"]
