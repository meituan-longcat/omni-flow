from __future__ import annotations

import torch


def patchify_spatial_temporal_images(
    pixels: torch.Tensor,
    *,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
) -> torch.Tensor:
    """Pack ``(B, C, H, W)`` images into ``(B, N_patches, C * T_p * P * P)``.

    Decomposes the spatial block reorder in 7D before expanding along the
    temporal patch axis so every intermediate tensor stays well within backend
    rank limits (e.g. 8D on Ascend CANN) while reducing transpose memory traffic
    on all accelerators.
    """
    if pixels.ndim != 4:
        raise ValueError(f"Expected 4D (B, C, H, W) tensor, got shape {tuple(pixels.shape)}")
    batch_size, channels, height, width = pixels.shape
    grid_h = height // patch_size
    grid_w = width // patch_size
    if (
        grid_h * patch_size != height
        or grid_w * patch_size != width
        or grid_h % merge_size != 0
        or grid_w % merge_size != 0
    ):
        raise ValueError(
            f"Image spatial size {(height, width)} must be divisible by patch_size*merge_size "
            f"({patch_size * merge_size})"
        )
    num_patches = grid_h * grid_w
    patch_area = patch_size * patch_size
    patch_dim = channels * temporal_patch_size * patch_area

    spatial = (
        pixels.reshape(
            batch_size * channels,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(batch_size, channels, num_patches, patch_area)
        .permute(0, 2, 1, 3)
    )
    if temporal_patch_size == 1:
        return spatial.reshape(batch_size, num_patches, patch_dim)
    return (
        spatial.unsqueeze(3)
        .expand(batch_size, num_patches, channels, temporal_patch_size, patch_area)
        .reshape(batch_size, num_patches, patch_dim)
    )
