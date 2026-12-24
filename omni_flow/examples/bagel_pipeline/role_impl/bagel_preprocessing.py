# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
# Modified by Omni Flow: only BAGEL inference preprocessing is retained.

"""Compact image preprocessing helpers used by BAGEL encoder roles."""

from __future__ import annotations

from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as functional


def patchify(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    channels, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image shape {(height, width)} is not divisible by {patch_size}"
        )
    image = image.reshape(
        channels,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    )
    image = torch.einsum("chpwq->hwpqc", image)
    return image.reshape(-1, patch_size**2 * channels)


def flattened_position_ids(
    image_height: int,
    image_width: int,
    patch_size: int,
    max_patches_per_side: int,
) -> torch.Tensor:
    patch_height = image_height // patch_size
    patch_width = image_width // patch_size
    rows = torch.arange(patch_height)
    columns = torch.arange(patch_width)
    return (rows[:, None] * max_patches_per_side + columns).flatten()


def pil_image_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA" or image.info.get("transparency") is not None:
        image = image.convert("RGBA")
        background = Image.new("RGB", image.size, color=(255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        return background
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


class MaxLongEdgeMinShortEdgeResize(torch.nn.Module):
    def __init__(
        self,
        max_size: int,
        min_size: int,
        stride: int,
        max_pixels: int,
        interpolation=InterpolationMode.BICUBIC,
        antialias: bool = True,
    ):
        super().__init__()
        self.max_size = max_size
        self.min_size = min_size
        self.stride = stride
        self.max_pixels = max_pixels
        self.interpolation = interpolation
        self.antialias = antialias

    def _make_divisible(self, value: float) -> int:
        return max(self.stride, int(round(value / self.stride) * self.stride))

    def _scaled_size(self, width: int, height: int, scale: float) -> tuple[int, int]:
        return (
            self._make_divisible(round(width * scale)),
            self._make_divisible(round(height * scale)),
        )

    def target_size(self, width: int, height: int, image_count: int = 1) -> tuple[int, int]:
        scale = min(self.max_size / max(width, height), 1.0)
        scale = max(scale, self.min_size / min(width, height))
        new_width, new_height = self._scaled_size(width, height, scale)

        pixel_limit = self.max_pixels / image_count
        if new_width * new_height > pixel_limit:
            scale = pixel_limit / (new_width * new_height)
            new_width, new_height = self._scaled_size(new_width, new_height, scale)
        if max(new_width, new_height) > self.max_size:
            scale = self.max_size / max(new_width, new_height)
            new_width, new_height = self._scaled_size(new_width, new_height, scale)
        return new_width, new_height

    def forward(self, image, image_count: int = 1):
        if isinstance(image, torch.Tensor):
            height, width = image.shape[-2:]
        else:
            width, height = image.size

        new_width, new_height = self.target_size(width, height, image_count=image_count)
        if (new_height, new_width) == (height, width):
            return image

        return functional.resize(
            image,
            (new_height, new_width),
            self.interpolation,
            antialias=self.antialias,
        )


class ImageTransform:
    def __init__(
        self,
        max_image_size: int,
        min_image_size: int,
        image_stride: int,
        max_pixels: int = 14 * 14 * 9 * 1024,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    ):
        self.resize_transform = MaxLongEdgeMinShortEdgeResize(
            max_image_size,
            min_image_size,
            image_stride,
            max_pixels,
        )
        self.to_tensor_transform = transforms.ToTensor()
        self.normalize_transform = transforms.Normalize(
            mean=image_mean,
            std=image_std,
            inplace=True,
        )

    def __call__(self, image, image_count: int = 1) -> torch.Tensor:
        image = self.resize_transform(image, image_count=image_count)
        image = self.to_tensor_transform(image)
        return self.normalize_transform(image)


__all__ = [
    "ImageTransform",
    "flattened_position_ids",
    "patchify",
    "pil_image_to_rgb",
]
