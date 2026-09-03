# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 request projection for Diffusion V2."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion_v2.backends.torch.flow_match import (
    TorchFlowMatchSchedulerV2,
)
from omni_flow.compute_flow.diffusion_v2.migration import (
    MigrationWave,
    ModelMigrationSpec,
    PrefixStrategy,
    build_migration_config,
    build_migration_program,
)


MIGRATION_SPEC = ModelMigrationSpec(
    "hunyuan_image3",
    MigrationWave.IMAGE_LLM_BACKBONE,
    ("t2i", "ti2i"),
    ("cond", "uncond"),
    PrefixStrategy.EXTERNAL_COND,
    "hunyuan_image3_backbone",
    "image",
    cache_dit=True,
    supports_physical_batching=True,
    supports_mixed_timestep_batching=True,
)


def build_hunyuan_program():
    return build_migration_program(MIGRATION_SPEC)


def build_hunyuan_runtime_config(module_names, **overrides):
    return build_migration_config(
        MIGRATION_SPEC, module_names=module_names, **overrides
    )


def build_hunyuan_scheduler(num_inference_steps: int = 50):
    return TorchFlowMatchSchedulerV2(num_inference_steps)


def combine_hunyuan_guidance(
    predictions: torch.Tensor,
    *,
    guidance_scale: float,
    cfg_distilled: bool = False,
) -> torch.Tensor:
    """Reduce Hunyuan's physical rows with FP32 numerical accumulation."""

    if not isinstance(predictions, torch.Tensor) or predictions.ndim < 1:
        raise TypeError("Hunyuan predictions must be a tensor with a row axis")
    rows = int(predictions.shape[0])
    if rows < 1:
        raise ValueError("Hunyuan predictions must contain a cond row")
    scale = float(guidance_scale)
    if cfg_distilled or scale <= 1.0:
        return predictions.float()
    if rows % 2:
        raise ValueError(
            "classical Hunyuan guidance requires equal cond and uncond rows"
        )
    cond, uncond = predictions.float().chunk(2, dim=0)
    return uncond + scale * (cond - uncond)


def project_hunyuan_request_extras(
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    """Project graph inputs into model-owned Hunyuan leaf extras.

    GlobalParameter KV views and scheduler fields are intentionally absent;
    those are V2 runtime ownership, not model request data.
    Text/CFG embeddings are intentionally absent as well: every non-modal
    token is embedded natively by the resident Hunyuan modeling forward.
    """

    extras: dict[str, Any] = {}
    for name in (
        "image_embeds",
        "vae_latents",
        "vae_spatial_shapes",
        "vit_spatial_shapes",
    ):
        value = normalized.get(name)
        if value is not None:
            extras[name] = value

    return extras


__all__ = (
    "MIGRATION_SPEC",
    "build_hunyuan_program",
    "build_hunyuan_runtime_config",
    "build_hunyuan_scheduler",
    "combine_hunyuan_guidance",
    "project_hunyuan_request_extras",
)
