"""Engine-agnostic Ascend NPU hyper-connection residual operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _ascend_hyperconnection_mix(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
    weights_independent: bool,
    packed_up_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    del weights_independent, packed_up_weight
    projected = F.linear(normalized, projection_weight[:projection_rows])
    projected_f = projected.float() * projection_scale
    activated = F.silu(projected_f[:, :lowrank]).to(normalized.dtype)
    inject = (
        projected_f[:, lowrank:].to(normalized.dtype)
        if projection_rows > lowrank
        else None
    )
    gate = F.linear(activated, up_weight)
    mixed = (
        torch.sigmoid(gate.float()).unflatten(-1, (hc_count, hidden_size))
        * normalized.float().unflatten(-1, (hc_count, hidden_size))
    ).mean(dim=-2).to(normalized.dtype)
    return mixed, inject


def _ascend_hyperconnection_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    gate = (2.0 * torch.sigmoid(inject_logits.float())).unsqueeze(-1)
    updated = (
        residual.float().unflatten(-1, (hc_count, hidden_size))
        + gate * block_output.float().unsqueeze(-2)
    ).flatten(-2)
    return updated.to(residual.dtype)
