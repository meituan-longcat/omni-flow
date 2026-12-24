# SPDX-License-Identifier: Apache-2.0
"""Lance request/branch projection for Diffusion V2."""

from __future__ import annotations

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

from .backend_common import (
    LANCE_JOINED_POSITIONS_KEY,
    LANCE_MODALITY_CODES_KEY,
    _as_mapping,
    _lance_cfg_branch_names,
)


MIGRATION_SPEC = ModelMigrationSpec(
    "lance",
    MigrationWave.IMAGE_LLM_BACKBONE,
    ("t2i", "image_edit", "i2v", "video_edit"),
    ("cond", "text_uncond", "text_vision_uncond"),
    PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND,
    "lance_backbone",
    "multimodal",
    cache_dit=True,
    supports_physical_batching=True,
    supports_mixed_timestep_batching=True,
)


def build_lance_program():
    return build_migration_program(MIGRATION_SPEC)


def build_lance_runtime_config(module_names, **overrides):
    return build_migration_config(
        MIGRATION_SPEC, module_names=module_names, **overrides
    )


def build_lance_schedule(num_inference_steps: int, *, shift: float = 3.0):
    return build_flow_match_schedule(num_inference_steps, shift=shift)


def lance_cfg_reduce(
    predictions: Mapping[str, torch.Tensor],
    *,
    timestep: float,
    cfg_text_scale: float,
    cfg_vit_scale: float,
    cfg_interval: tuple[float, float] | list[float] = (0.4, 1.0),
    cfg_renorm_type: str = "global",
    cfg_renorm_min: float = 0.0,
) -> torch.Tensor:
    """Reduce Lance's dynamic one/two/three-row CFG in FP32."""

    if not isinstance(predictions, Mapping) or "cond" not in predictions:
        raise ValueError("Lance guidance requires a cond prediction")
    cond = predictions["cond"]
    if not isinstance(cond, torch.Tensor):
        raise TypeError("Lance guidance predictions must be tensors")
    if not isinstance(cfg_interval, (tuple, list)) or len(cfg_interval) != 2:
        raise ValueError("Lance cfg_interval must contain two values")
    cond = cond.float()
    active = float(cfg_interval[0]) < float(timestep) <= float(cfg_interval[1])
    if not active or float(cfg_text_scale) <= 1.0:
        return cond
    text_uncond = predictions.get("text_uncond")
    if not isinstance(text_uncond, torch.Tensor):
        raise ValueError("active Lance text CFG requires text_uncond")
    if text_uncond.shape != cond.shape:
        raise ValueError("Lance guidance branch shapes must match")
    text_uncond = text_uncond.float()
    vision_uncond = predictions.get("text_vision_uncond")
    if float(cfg_vit_scale) > 1.0:
        if not isinstance(vision_uncond, torch.Tensor):
            raise ValueError(
                "active Lance vision CFG requires text_vision_uncond"
            )
        if vision_uncond.shape != cond.shape:
            raise ValueError("Lance guidance branch shapes must match")
        vision_uncond = vision_uncond.float()
        guided = (
            vision_uncond
            + float(cfg_text_scale) * (cond - text_uncond)
            + float(cfg_vit_scale) * (text_uncond - vision_uncond)
        )
    else:
        guided = text_uncond + float(cfg_text_scale) * (cond - text_uncond)

    mode = str(cfg_renorm_type or "global").lower()
    if mode in {"", "none", "null"}:
        return guided
    if mode == "global":
        cond_norm = torch.linalg.vector_norm(cond)
        guided_norm = torch.linalg.vector_norm(guided)
    elif mode == "channel":
        cond_norm = torch.linalg.vector_norm(cond, dim=-1, keepdim=True)
        guided_norm = torch.linalg.vector_norm(guided, dim=-1, keepdim=True)
    else:
        raise ValueError(f"unsupported Lance cfg_renorm_type={mode!r}")
    scale = (cond_norm / (guided_norm + 1e-8)).clamp(
        min=float(cfg_renorm_min), max=1.0
    )
    return guided * scale


def lance_history_field_map() -> dict[str, str]:
    return {
        SEQUENCE_INPUT_IDS_KEY: "joined_input_ids",
        SEQUENCE_INPUT_EMBS_KEY: "joined_emb",
        LANCE_MODALITY_CODES_KEY: "lance_modality_codes",
        LANCE_JOINED_POSITIONS_KEY: "lance_forward_position_ids",
    }


def project_lance_history(normalized: dict[str, Any]) -> None:
    codes = normalized["lance_modality_codes"]
    ids = normalized["joined_input_ids"]
    if not isinstance(codes, torch.Tensor) or not isinstance(ids, torch.Tensor):
        raise TypeError("Lance history ids and modality codes must be tensors")
    codes = codes.reshape(-1)
    ids = ids.reshape(-1)
    normalized["joined_modality_mask"] = (
        (codes.eq(2) | codes.eq(4)) & ids.eq(151656)
    )


def plan_lance_prefix_branches(
    normalized: Mapping[str, Any], *, session_id: str
) -> tuple[dict[str, Any], ...]:
    """Only cond references LLM-owned GP pages.

    Unconditioned branches are derived filtered prefixes and must be prefixed
    through request-local transactions by the model adapter.
    """

    return (
        {
            "name": "cond",
            "prefix_len": int(normalized.get("prefix_len", 0) or 0),
            "session_id": session_id,
        },
    )


def project_lance_request_extras(
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    params = _as_mapping(normalized.get("diffusion_params"))
    height = int(params.get("height", 1024))
    width = int(params.get("width", 1024))
    frames = max(1, int(params.get("num_frames", 1)))
    extras: dict[str, Any] = {
        "latent_channels": 48,
        "token_height": int(params.get("token_height", max(1, height // 16))),
        "token_width": int(params.get("token_width", max(1, width // 16))),
        "token_frames": int(params.get("token_frames", (frames - 1) // 4 + 1)),
        "timestep_shift": float(params.get("timestep_shift", 3.0)),
        "cfg_text_scale": float(params.get("cfg_text_scale", 1.0)),
        "cfg_vit_scale": float(params.get("cfg_vit_scale", 1.0)),
        "cfg_renorm_min": float(params.get("cfg_renorm_min", 0.0)),
        "cfg_renorm_type": params.get("cfg_renorm_type", "global"),
        "cfg_interval": params.get("cfg_interval", (0.4, 1.0)),
        "denoising_strength": float(params.get("denoising_strength", 1.0)),
        "lance_cfg_branch_names": _lance_cfg_branch_names(normalized),
        "task": str(params.get("task") or ""),
    }
    if normalized.get("init_latents") is not None:
        extras["init_latents"] = normalized["init_latents"]
    for source, target in (
        ("joined_input_ids", "lance_joined_input_ids"),
        ("joined_emb", "lance_joined_emb"),
        ("joined_modality_mask", "lance_joined_modality_mask"),
        ("lance_modality_codes", "lance_joined_modality_codes"),
        ("lance_forward_position_ids", "lance_joined_positions"),
        ("history_extra_metadata", "lance_history_metadata"),
    ):
        if normalized.get(source) is not None:
            extras[target] = normalized[source]
    return extras


__all__ = (
    "MIGRATION_SPEC",
    "build_lance_program",
    "build_lance_runtime_config",
    "build_lance_schedule",
    "lance_cfg_reduce",
    "lance_history_field_map",
    "plan_lance_prefix_branches",
    "project_lance_history",
    "project_lance_request_extras",
)
