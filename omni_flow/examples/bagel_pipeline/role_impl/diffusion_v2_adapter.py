# SPDX-License-Identifier: Apache-2.0
"""BAGEL request/branch projection for Diffusion V2."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion.migration import (
    MigrationWave,
    ModelMigrationSpec,
    PrefixStrategy,
    build_migration_config,
    build_migration_program,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_IDS_KEY,
)
from omni_flow.compute_flow.diffusion.solvers.flow_match import (
    build_flow_match_schedule,
)


MIGRATION_SPEC = ModelMigrationSpec(
    "bagel",
    MigrationWave.IMAGE_LLM_BACKBONE,
    ("t2i", "image_edit"),
    ("cond", "text_uncond", "image_uncond"),
    PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND,
    "bagel_backbone",
    "image",
    cache_dit=True,
    supports_physical_batching=True,
    supports_mixed_timestep_batching=True,
)


def build_bagel_program():
    return build_migration_program(MIGRATION_SPEC)


def build_bagel_runtime_config(module_names, **overrides):
    return build_migration_config(
        MIGRATION_SPEC, module_names=module_names, **overrides
    )


def build_bagel_schedule(num_inference_steps: int, *, shift: float = 3.0):
    """Return BAGEL's N boundary / N-1 update shifted-flow schedule."""

    if (
        isinstance(num_inference_steps, bool)
        or not isinstance(num_inference_steps, int)
        or num_inference_steps < 2
    ):
        raise ValueError("BAGEL num_inference_steps must be >= 2")
    return build_flow_match_schedule(num_inference_steps - 1, shift=shift)


def bagel_cfg_reduce(
    cond: torch.Tensor,
    text_uncond: torch.Tensor | None = None,
    image_uncond: torch.Tensor | None = None,
    *,
    cfg_text_scale: float,
    cfg_img_scale: float,
    cfg_renorm_min: float,
    cfg_renorm_type: str,
) -> torch.Tensor:
    """BAGEL's nested text-then-image guidance in FP32."""

    for value in (cond, text_uncond, image_uncond):
        if value is not None and not isinstance(value, torch.Tensor):
            raise TypeError("BAGEL guidance inputs must be tensors")
    if cond is None:
        raise ValueError("BAGEL guidance requires the conditional prediction")
    if any(value is not None and value.shape != cond.shape for value in (text_uncond, image_uncond)):
        raise ValueError("BAGEL guidance branch shapes must match")
    cond = cond.float()
    if float(cfg_text_scale) <= 1.0:
        return cond
    if text_uncond is None:
        raise ValueError("BAGEL text guidance requires the text-unconditional prediction")
    text_uncond = text_uncond.float()
    if float(cfg_img_scale) > 1.0:
        if image_uncond is None:
            raise ValueError("BAGEL image guidance requires the image-unconditional prediction")
        image_uncond = image_uncond.float()
    text_raw = text_uncond + float(cfg_text_scale) * (cond - text_uncond)
    if cfg_renorm_type == "text_channel":
        scale = (
            torch.linalg.vector_norm(cond, dim=-1, keepdim=True)
            / (torch.linalg.vector_norm(text_raw, dim=-1, keepdim=True) + 1e-8)
        ).clamp(min=float(cfg_renorm_min), max=1.0)
        text_guided = text_raw * scale
        if float(cfg_img_scale) > 1.0:
            return image_uncond + float(cfg_img_scale) * (
                text_guided - image_uncond
            )
        return text_guided

    guided = text_raw
    if float(cfg_img_scale) > 1.0:
        guided = image_uncond + float(cfg_img_scale) * (
            text_raw - image_uncond
        )
    if cfg_renorm_type == "global":
        norm_cond = torch.linalg.vector_norm(cond)
        norm_guided = torch.linalg.vector_norm(guided)
    elif cfg_renorm_type in ("channel", "local"):
        norm_cond = torch.linalg.vector_norm(cond, dim=-1, keepdim=True)
        norm_guided = torch.linalg.vector_norm(guided, dim=-1, keepdim=True)
    else:
        raise ValueError(f"unsupported BAGEL cfg_renorm_type={cfg_renorm_type!r}")
    scale = (norm_cond / (norm_guided + 1e-8)).clamp(
        min=float(cfg_renorm_min), max=1.0,
    )
    return guided * scale


def bagel_history_field_map() -> dict[str, str]:
    return {
        SEQUENCE_INPUT_IDS_KEY: "joined_input_ids",
        SEQUENCE_INPUT_EMBS_KEY: "joined_emb",
    }


def project_bagel_history(normalized: dict[str, Any]) -> None:
    ids = normalized["joined_input_ids"]
    if not isinstance(ids, torch.Tensor):
        raise TypeError("BAGEL joined_input_ids must be a tensor")
    ids = ids.reshape(-1)
    normalized["joined_modality_mask"] = ids.eq(151654) | ids.eq(151655)


def plan_bagel_prefix_branches(
    normalized: Mapping[str, Any], *, session_id: str
) -> tuple[dict[str, Any], ...]:
    cond_len = int(normalized.get("prefix_len", 0) or 0)
    if cond_len <= 0:
        return ()
    return (
        {"name": "cond", "prefix_len": cond_len, "session_id": session_id},
        {"name": "text_uncond", "prefix_len": 0, "session_id": session_id},
        {"name": "image_uncond", "prefix_len": 0, "session_id": session_id},
    )


def project_bagel_request_extras(
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    extras = {
        name: normalized[name]
        for name in (
            "vae_spatial_shapes",
            "joined_input_ids",
            "joined_emb",
            "joined_modality_mask",
            "history_extra_metadata",
        )
        if normalized.get(name) is not None
    }
    raw = normalized.get("diffusion_params") or {}
    if isinstance(raw, str):
        raw = json.loads(raw)
    params = raw if isinstance(raw, Mapping) else {}
    for name, default in (
        ("cfg_text_scale", 4.0),
        ("cfg_img_scale", 1.5),
        ("cfg_interval", [0.4, 1.0]),
        ("timestep_shift", 3.0),
        ("cfg_renorm_min", 0.0),
        ("cfg_renorm_type", "global"),
    ):
        extras[name] = params.get(name, default)
    return extras


__all__ = (
    "MIGRATION_SPEC",
    "bagel_cfg_reduce",
    "bagel_history_field_map",
    "build_bagel_program",
    "build_bagel_runtime_config",
    "build_bagel_schedule",
    "plan_bagel_prefix_branches",
    "project_bagel_history",
    "project_bagel_request_extras",
)
