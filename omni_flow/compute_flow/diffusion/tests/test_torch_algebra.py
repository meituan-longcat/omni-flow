from __future__ import annotations

import torch

from ..backends.torch.algebra import TorchTensorAlgebra


def test_torch_solver_algebra_accumulates_in_fp32() -> None:
    algebra = TorchTensorAlgebra()
    left = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    right = torch.tensor([[3.0, 5.0]], dtype=torch.bfloat16)
    assert algebra.add(left, right).dtype == torch.float32
    assert algebra.sub(right, left).tolist() == [[2.0, 3.0]]
    assert algebra.scale(left, 0.5).tolist() == [[0.5, 1.0]]
    local = algebra.norm(right, "channel")
    assert isinstance(local, torch.Tensor) and local.shape == (1, 1)
    scaled = algebra.ratio_scale(
        right,
        torch.tensor([[2.0]]),
        torch.tensor([[4.0]]),
        minimum=0.0,
        maximum=1.0,
        epsilon=1e-8,
    )
    assert torch.allclose(scaled, right.float() * 0.5)
