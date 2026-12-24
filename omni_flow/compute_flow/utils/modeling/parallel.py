# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral tensor-parallel context.

The implementation only depends on ``torch.distributed``.  The process group
chooses the transport (NCCL for CUDA, HCCL for Ascend NPU, or Gloo for CPU), so
model definitions do not contain accelerator-specific branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TensorParallelContext:
    """The rank-local view of one tensor-parallel process group."""

    world_size: int = 1
    rank: int = 0
    process_group: Optional[Any] = None

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or type(self.rank) is not int:
            raise ValueError("TP world_size and rank must be integers")
        if self.world_size < 1:
            raise ValueError("world_size must be positive")
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}), got {self.rank}")

    @classmethod
    def from_torch_distributed(
        cls, process_group: Optional[Any] = None
    ) -> "TensorParallelContext":
        """Build a context from an initialized ``torch.distributed`` group."""
        if not dist.is_available() or not dist.is_initialized():
            return cls()
        return cls(
            world_size=dist.get_world_size(process_group),
            rank=dist.get_rank(process_group),
            process_group=process_group,
        )

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    def split(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Return this rank's equal, contiguous shard of ``tensor``."""
        dim %= tensor.ndim
        size = tensor.shape[dim]
        if size % self.world_size:
            raise ValueError(
                f"dimension {dim} with size {size} is not divisible by "
                f"TP world_size={self.world_size}"
            )
        return tensor.chunk(self.world_size, dim=dim)[self.rank].contiguous()

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Sum rank-local partial results in place and return ``tensor``."""
        if self.enabled:
            self._require_distributed()
            dist.all_reduce(tensor, group=self.process_group)
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Gather equally-shaped rank-local tensors and concatenate on ``dim``."""
        if not self.enabled:
            return tensor
        self._require_distributed()
        parts = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(parts, tensor.contiguous(), group=self.process_group)
        return torch.cat(parts, dim=dim)

    def validate_binding(self) -> None:
        """Validate explicit groups at startup, including a TP=1 subgroup."""
        if self.enabled or self.process_group is not None:
            self._require_distributed()

    def _require_distributed(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "tensor-parallel communication requires an initialized "
                "torch.distributed process group"
            )
        if (dist.get_world_size(self.process_group) != self.world_size
                or dist.get_rank(self.process_group) != self.rank):
            raise ValueError("model TP binding differs from the actual process group")


__all__ = ["TensorParallelContext"]
