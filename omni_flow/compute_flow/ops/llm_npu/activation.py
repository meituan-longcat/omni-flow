"""Engine-agnostic Ascend NPU activation and GDN gating operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _ascend_sigmoid_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.numel() == 0:
        return x
    if head_bias is None:
        gate_2d = gate.reshape(x.shape) if gate.ndim == 3 else gate
        out = (x.float() * torch.sigmoid(gate_2d.float())).to(x.dtype)
    else:
        num_heads = int(head_bias.numel())
        head_dim = x.shape[1] // num_heads
        gate_3d = gate if gate.ndim == 3 else gate.view(x.shape[0], num_heads, head_dim)
        sig = torch.sigmoid(gate_3d.float() + head_bias.float().view(1, num_heads, 1))
        out = (x.float().view(x.shape[0], num_heads, head_dim) * sig).reshape(x.shape).to(x.dtype)
    x.copy_(out)
    return x


def _ascend_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> torch.Tensor:
    return -torch.exp(A_log.float()) * F.softplus(
        a.float() + dt_bias.float(), beta=beta, threshold=threshold
    )
