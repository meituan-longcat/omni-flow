"""Checkpoint-driven normalization helpers for action decoding."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from omni_flow.compute_flow.llm.vla.contracts import VLAContractError


SUPPORTED_MODES = frozenset({"identity", "mean_std", "min_max", "quantiles"})


def _tensor_vector(
    value: Any,
    *,
    name: str,
    size: int,
    like: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Materialize one finite statistic vector beside ``like``."""

    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        raise VLAContractError(
            f"normalization statistic {name!r} must be an array"
        )
    try:
        result = torch.as_tensor(
            value,
            device=like.device,
            dtype=dtype if dtype is not None else like.dtype,
        )
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise VLAContractError(
            f"normalization statistic {name!r} must be an array"
        ) from exc
    if result.ndim != 1 or int(result.numel()) != size:
        raise VLAContractError(
            f"normalization statistic {name!r} has shape "
            f"{tuple(result.shape)}, expected ({size},)"
        )
    if result.dtype != torch.bool and not bool(torch.isfinite(result).all()):
        raise VLAContractError(
            f"normalization statistic {name!r} must contain finite values"
        )
    return result


def transform_action_tensor(
    actions: torch.Tensor,
    *,
    mode: str,
    stats: Mapping[str, Any] | None,
    inverse: bool,
    mask: Any = None,
    eps: float = 1e-8,
    span_epsilon: float = 0.0,
) -> torch.Tensor:
    """Normalize or unnormalize ``[..., action_dim]`` without leaving Torch.

    Statistics and masks are materialized on the action tensor's device and
    in its dtype, so callers do not lose accelerator placement or numerical
    precision. ``span_epsilon`` is added to min/max or quantile spans; this is
    configurable because OpenVLA-OFT's reference inverse transform uses
    ``high - low + 1e-8`` while vanilla OpenVLA and SmolVLA do not.
    """

    if not isinstance(actions, torch.Tensor):
        raise VLAContractError("actions must be a torch.Tensor")
    if actions.ndim == 0 or int(actions.shape[-1]) <= 0:
        raise VLAContractError(
            "actions must have a non-empty final action dimension"
        )
    if not actions.is_floating_point():
        raise VLAContractError("actions must use a floating-point dtype")
    if not bool(torch.isfinite(actions).all()):
        raise VLAContractError("actions must contain finite values")
    if not math.isfinite(eps) or eps <= 0:
        raise VLAContractError("normalization eps must be finite and > 0")
    if not math.isfinite(span_epsilon) or span_epsilon < 0:
        raise VLAContractError(
            "normalization span_epsilon must be finite and >= 0"
        )

    mode = str(mode).lower()
    if mode not in SUPPORTED_MODES:
        raise VLAContractError(f"unsupported normalization mode {mode!r}")
    if mode == "identity":
        return actions
    if not isinstance(stats, Mapping):
        raise VLAContractError(f"{mode} normalization requires statistics")

    size = int(actions.shape[-1])
    mask_value = stats.get("mask") if mask is None else mask
    enabled = (
        torch.ones(size, dtype=torch.bool, device=actions.device)
        if mask_value is None
        else _tensor_vector(
            mask_value,
            name="mask",
            size=size,
            like=actions,
            dtype=torch.bool,
        )
    )

    if mode == "mean_std":
        mean = _tensor_vector(
            stats.get("mean"), name="mean", size=size, like=actions
        )
        std = _tensor_vector(
            stats.get("std"), name="std", size=size, like=actions
        )
        if inverse:
            transformed = actions * std + mean
        else:
            denominator = torch.where(
                std.abs() >= eps,
                std,
                torch.where(
                    std < 0,
                    -torch.full_like(std, eps),
                    torch.full_like(std, eps),
                ),
            )
            transformed = (actions - mean) / denominator
    else:
        low_name, high_name = (
            ("min", "max") if mode == "min_max" else ("q01", "q99")
        )
        low = _tensor_vector(
            stats.get(low_name), name=low_name, size=size, like=actions
        )
        high = _tensor_vector(
            stats.get(high_name), name=high_name, size=size, like=actions
        )
        span = high - low + span_epsilon
        if inverse:
            transformed = 0.5 * (actions + 1.0) * span + low
        else:
            denominator = torch.where(
                span.abs() >= eps,
                span,
                torch.where(
                    span < 0,
                    -torch.full_like(span, eps),
                    torch.full_like(span, eps),
                ),
            )
            transformed = 2.0 * (actions - low) / denominator - 1.0
    return torch.where(enabled, transformed, actions)


__all__ = [
    "transform_action_tensor",
]
