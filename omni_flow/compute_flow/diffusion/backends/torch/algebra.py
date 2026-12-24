# SPDX-License-Identifier: Apache-2.0
"""FP32 PyTorch implementation of the solver/guidance tensor algebra."""

from __future__ import annotations

import math

import torch

from ...solvers.base import SolverContractError


class TorchTensorAlgebra:
    """Keep all solver accumulation in FP32 and on the input device."""

    @staticmethod
    def _tensor(value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise SolverContractError(f"{name} must be a torch.Tensor")
        return value.to(dtype=torch.float32)

    def add(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self._tensor(left, "left") + self._tensor(right, "right")

    def sub(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self._tensor(left, "left") - self._tensor(right, "right")

    def scale(self, value: torch.Tensor, factor: float) -> torch.Tensor:
        if not math.isfinite(float(factor)):
            raise SolverContractError("scale factor must be finite")
        return self._tensor(value, "value") * float(factor)

    def norm(
        self, value: torch.Tensor, mode: str = "global"
    ) -> torch.Tensor | float:
        tensor = self._tensor(value, "value")
        mode = str(mode).lower()
        if mode == "global":
            return float(torch.linalg.vector_norm(tensor).item())
        if mode in {"channel", "local"}:
            return torch.linalg.vector_norm(tensor, dim=-1, keepdim=True)
        raise SolverContractError(f"unsupported norm mode: {mode!r}")

    def ratio_scale(
        self,
        value: torch.Tensor,
        numerator: torch.Tensor | float,
        denominator: torch.Tensor | float,
        *,
        minimum: float,
        maximum: float,
        epsilon: float,
    ) -> torch.Tensor:
        if not 0.0 <= minimum <= maximum or epsilon <= 0.0:
            raise SolverContractError("ratio scale bounds are invalid")
        tensor = self._tensor(value, "value")
        top = (
            self._tensor(numerator, "numerator")
            if isinstance(numerator, torch.Tensor)
            else float(numerator)
        )
        bottom = (
            self._tensor(denominator, "denominator")
            if isinstance(denominator, torch.Tensor)
            else float(denominator)
        )
        ratio = torch.as_tensor(top, device=tensor.device, dtype=torch.float32) / (
            torch.as_tensor(bottom, device=tensor.device, dtype=torch.float32)
            + float(epsilon)
        )
        return tensor * ratio.clamp(min=float(minimum), max=float(maximum))


__all__ = ("TorchTensorAlgebra",)
