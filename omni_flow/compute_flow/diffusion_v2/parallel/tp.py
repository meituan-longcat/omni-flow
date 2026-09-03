# SPDX-License-Identifier: Apache-2.0
"""Reference tensor-parallel slicing; production collectives use a provider."""

from __future__ import annotations

from .contracts import ParallelContractError, ShardRange


def shard_tensor(tensor: object, shard: ShardRange, *, axis: int):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - import smoke
        raise ParallelContractError("TP reference slicing requires PyTorch") from exc
    if not isinstance(tensor, torch.Tensor):
        raise ParallelContractError("tensor must be a PyTorch tensor")
    if not isinstance(shard, ShardRange):
        raise ParallelContractError("shard must be ShardRange")
    if (
        isinstance(axis, bool)
        or not isinstance(axis, int)
        or not -tensor.ndim <= axis < tensor.ndim
    ):
        raise ParallelContractError("axis is outside tensor rank")
    axis %= tensor.ndim
    if tensor.shape[axis] != shard.original_size:
        raise ParallelContractError("tensor axis differs from shard original_size")
    if shard.padded_size != shard.original_size:
        padding_shape = list(tensor.shape)
        padding_shape[axis] = shard.padded_size - shard.original_size
        padding = torch.zeros(padding_shape, dtype=tensor.dtype, device=tensor.device)
        tensor = torch.cat((tensor, padding), dim=axis)
    return tensor.narrow(axis, shard.start, shard.width)


__all__ = ("shard_tensor",)
