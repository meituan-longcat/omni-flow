# SPDX-License-Identifier: Apache-2.0
"""Cosmos3 request and row planning for the stage-free Diffusion V2 path."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion_v2.migration import (
    MigrationWave,
    ModelMigrationSpec,
    PrefixStrategy,
    build_migration_config,
    build_migration_program,
)


MIGRATION_SPEC = ModelMigrationSpec(
    "cosmos3",
    MigrationWave.VIDEO_VLA,
    (
        "text_to_video",
        "image_to_video",
        "forward_dynamics",
        "policy",
        "inverse_dynamics",
    ),
    ("cond", "uncond"),
    PrefixStrategy.EXTERNAL_COND,
    "cosmos3_backbone",
    "multimodal",
    solver_id="flow_unipc",
    cache_dit=True,
    supports_physical_batching=True,
    supports_mixed_timestep_batching=True,
)
COSMOS_MODES = frozenset(
    {
        "text_to_video",
        "image_to_video",
        "forward_dynamics",
        "policy",
        "inverse_dynamics",
    }
)


def combine_cosmos3_guidance(
    conditional: torch.Tensor,
    unconditional: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Combine conditional and unconditional flow predictions in FP32."""

    if not isinstance(conditional, torch.Tensor) or not isinstance(
        unconditional, torch.Tensor
    ):
        raise TypeError("Cosmos3 guidance inputs must be tensors")
    if conditional.shape != unconditional.shape:
        raise ValueError("Cosmos3 guidance input shapes must match")
    return unconditional.float() + float(guidance_scale) * (
        conditional.float() - unconditional.float()
    )


def _params(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("Cosmos3 diffusion_params must be an object")
    return dict(value)


def build_cosmos3_program():
    return build_migration_program(MIGRATION_SPEC)


def build_cosmos3_runtime_config(module_names, **overrides):
    return build_migration_config(
        MIGRATION_SPEC, module_names=module_names, **overrides
    )


def project_cosmos3_request_extras(normalized: Mapping[str, Any]) -> dict[str, Any]:
    params = _params(normalized.get("diffusion_params"))
    mode = str(params.get("mode", "text_to_video"))
    if mode not in COSMOS_MODES:
        raise ValueError(f"unsupported Cosmos3 mode: {mode}")
    params["mode"] = mode
    extras = {"diffusion_params": params}
    for name in (
        "condition_latents",
        "condition_shape",
        "action_latents",
        "action_mask",
        "action_domain_id",
        "raw_action_dim",
        "negative_input_ids",
        "decode_context",
    ):
        value = normalized.get(name)
        if value is not None:
            extras[name] = value
    if mode == "forward_dynamics" and extras.get("action_latents") is None:
        raise ValueError("Cosmos3 forward_dynamics requires action_latents")
    if float(params.get("guidance_scale", 1.0)) > 1.0 and not _has_values(
        extras.get("negative_input_ids")
    ):
        raise ValueError("Cosmos3 CFG requires negative_input_ids")
    return extras


def _has_values(value: Any) -> bool:
    if value is None:
        return False
    numel = getattr(value, "numel", None)
    if callable(numel):
        return int(numel()) > 0
    try:
        return len(value) > 0
    except TypeError:
        return True


def plan_cosmos3_prefix_branches(
    normalized: Mapping[str, Any], *, session_id: str
) -> tuple[dict[str, Any], ...]:
    """Reference only the LLM-authored condition pages.

    The CFG negative prompt is recomputed into a request-local transaction and
    is deliberately absent from the GlobalParameter branch set.
    """

    prefix_len = int(normalized.get("prefix_len", 0) or 0)
    if prefix_len <= 0:
        return ()
    return ({"name": "cond", "prefix_len": prefix_len, "session_id": session_id},)


def cosmos3_extend_tokens(params: Mapping[str, Any]) -> int:
    """Return current GEN tokens; resident causal prefix is not admitted."""

    mode = str(params.get("mode", "text_to_video"))
    frames = (int(params.get("num_frames", 121)) - 1) // 4 + 1
    height = int(params.get("height", 480)) // 16
    width = int(params.get("width", 832)) // 16
    video_tokens = frames * ((height + 1) // 2) * ((width + 1) // 2)
    action_tokens = 0
    if mode in {"policy", "inverse_dynamics", "forward_dynamics"}:
        action_tokens = int(
            params.get("action_chunk_size")
            or max(1, int(params.get("num_frames", 2)) - 1)
        )
    return video_tokens + action_tokens


def build_cosmos3_decode_context(
    diffusion_params: Mapping[str, Any], decode_context: Any = None
) -> dict[str, Any]:
    context = _params(decode_context)
    context.update(
        {
            "mode": str(diffusion_params.get("mode", "text_to_video")),
            "fps": float(diffusion_params.get("fps", 24.0)),
            "latent_grid": [
                (int(diffusion_params.get("num_frames", 121)) - 1) // 4 + 1,
                int(diffusion_params.get("height", 480)) // 16,
                int(diffusion_params.get("width", 832)) // 16,
            ],
        }
    )
    return context


__all__ = (
    "COSMOS_MODES",
    "MIGRATION_SPEC",
    "build_cosmos3_decode_context",
    "build_cosmos3_program",
    "build_cosmos3_runtime_config",
    "combine_cosmos3_guidance",
    "cosmos3_extend_tokens",
    "plan_cosmos3_prefix_branches",
    "project_cosmos3_request_extras",
)
