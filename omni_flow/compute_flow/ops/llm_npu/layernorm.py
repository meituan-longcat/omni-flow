"""Engine-agnostic Ascend NPU layernorm operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms * weight.float()).to(x.dtype)


def _grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.numel() == 0:
        return x if out is None else out
    width = int(x.shape[-1])
    if group_size <= 0 or width % group_size != 0:
        raise ValueError("x width must be divisible by positive group_size")
    num_groups = width // group_size
    x_f = x.float().unflatten(-1, (num_groups, group_size))
    inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    w_f = (weight.float() + 1.0).view(num_groups, group_size)
    result = (x_f * inv_rms * w_f).flatten(-2).to(x.dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _grouped_rmsnorm(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.numel() == 0:
        return x if out is None else out
    width = int(x.shape[-1])
    if group_size <= 0 or width % group_size != 0:
        raise ValueError("x width must be divisible by positive group_size")
    num_groups = width // group_size
    x_f = x.float().unflatten(-1, (num_groups, group_size))
    inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    result = (x_f * inv_rms).flatten(-2).to(x.dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _gated_residual_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    weight: torch.Tensor,
    hidden_size: int,
    eps: float,
    preload_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del preload_residual
    hc_count = int(residual.shape[-1]) // hidden_size
    gate = (2.0 * torch.sigmoid(inject_logits.float())).unsqueeze(-1)
    updated = (
        residual.float().unflatten(-1, (hc_count, hidden_size))
        + gate * block_output.float().unsqueeze(-2)
    ).flatten(-2).to(residual.dtype)
    if weight.numel() == hidden_size:
        full_weight = weight.unsqueeze(0).expand(hc_count, hidden_size).reshape(-1)
    else:
        full_weight = weight
    normalized = _grouped_gemma_rmsnorm(updated, full_weight, hidden_size, eps)
    return updated, normalized


def _nextn_input_rmsnorm(
    embed_weight: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor | None,
    hidden_states: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    column_start: int,
    width: int,
) -> torch.Tensor:
    embedded = embed_weight.index_select(0, input_ids.to(torch.long))
    if positions is not None:
        embedded = torch.where(
            (positions != 0).unsqueeze(-1), embedded, torch.zeros_like(embedded)
        )
    full = torch.cat(
        [_rmsnorm(embedded, enorm_weight, eps), _rmsnorm(hidden_states, hnorm_weight, eps)],
        dim=-1,
    )
    return full[:, column_start : column_start + width].contiguous().to(hidden_states.dtype)


def _gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if residual is None:
        return _grouped_gemma_rmsnorm(x, weight, int(x.shape[-1]), eps)
    summed = (x.float() + residual.float()).to(residual.dtype)
    normed = _grouped_gemma_rmsnorm(summed, weight, int(x.shape[-1]), eps)
    residual.copy_(summed)
    x.copy_(normed)
    return x, residual


def _gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    fp8_scale: torch.Tensor | None,
    weights_independent: bool,
) -> torch.Tensor:
    del weights_independent
    if fp8_scale is not None:
        raise NotImplementedError("Ascend gated_rmsnorm does not support FP8 output")
    if x.numel() == 0:
        return x
    width = int(x.shape[-1])
    num_groups = width // group_size
    x_f = x.float().unflatten(-1, (num_groups, group_size))
    if weight.numel() == group_size:
        w_f = weight.float().view(1, group_size)
    else:
        w_f = weight.float().view(num_groups, group_size)
    if z is None:
        inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
        return (x_f * inv_rms * w_f).flatten(-2).to(x.dtype)
    z_f = z.float().unflatten(-1, (num_groups, group_size))
    gate = torch.sigmoid(z_f) if sigmoid_gate else F.silu(z_f)
    if norm_before_gate:
        inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
        out = (x_f * inv_rms * w_f) * gate
    else:
        gated = x_f * gate
        inv_rms = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps)
        out = gated * inv_rms * w_f
    return out.flatten(-2).to(x.dtype)
