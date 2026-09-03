# SPDX-License-Identifier: Apache-2.0
"""Model-neutral flow-matching update primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def batched_flow_euler_step(
    state: torch.Tensor,
    velocity: torch.Tensor,
    deltas: Sequence[float],
) -> torch.Tensor:
    """Apply one Euler update to any state shaped ``[batch, ...]``."""

    if state.shape != velocity.shape or state.ndim < 1:
        raise ValueError("flow-Euler state and velocity shapes must match")
    values = [float(value) for value in deltas]
    batch_size = int(state.shape[0])
    if (
        batch_size < 1
        or len(values) != batch_size
        or not all(math.isfinite(value) for value in values)
    ):
        raise ValueError("flow-Euler deltas must contain one finite value per row")
    if batch_size == 1:
        # Preserve the established scalar expression exactly for single-row
        # numerical parity with step-at-a-time execution.
        return state + values[0] * velocity
    scale_shape = (batch_size,) + (1,) * (state.ndim - 1)
    scale = torch.as_tensor(
        values, dtype=state.dtype, device=state.device
    ).reshape(scale_shape)
    return state + scale * velocity


__all__ = ("batched_flow_euler_step",)
