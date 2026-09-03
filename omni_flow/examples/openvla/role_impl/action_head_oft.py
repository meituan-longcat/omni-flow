"""OpenVLA-OFT continuous L1 action head.

This module reproduces the checkpoint architecture locally; it does not import
the external OpenVLA-OFT repository at runtime.
"""

from __future__ import annotations

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import ParallelModule


class MLPResNetBlock(ParallelModule):
    """Pre-LayerNorm feed-forward block with one residual connection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
            nn.ReLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.ffn(value)


class MLPResNet(ParallelModule):
    """Checkpoint-compatible OFT MLP ResNet."""

    def __init__(
        self,
        *,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList(
            [MLPResNetBlock(hidden_dim) for _ in range(num_blocks)]
        )
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.relu(self.fc1(self.layer_norm1(value)))
        for block in self.mlp_resnet_blocks:
            value = block(value)
        return self.fc2(self.layer_norm2(value))


class L1RegressionActionHead(ParallelModule):
    """Predict a full continuous action chunk in parallel."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        chunk_size: int,
    ) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, action_dim, chunk_size) <= 0:
            raise ValueError("OFT action-head dimensions must be positive")
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.model = MLPResNet(
            num_blocks=2,
            input_dim=self.input_dim * self.action_dim,
            hidden_dim=int(hidden_dim),
            output_dim=self.action_dim,
        )

    def predict_action(self, action_hidden_states: torch.Tensor) -> torch.Tensor:
        if action_hidden_states.ndim != 3:
            raise ValueError(
                "OFT action hidden states must be [B,chunk*action_dim,hidden]"
            )
        batch, tokens, hidden = map(int, action_hidden_states.shape)
        expected_tokens = self.chunk_size * self.action_dim
        if tokens != expected_tokens or hidden != self.input_dim:
            raise ValueError(
                "OFT action feature shape mismatch: "
                f"got={tuple(action_hidden_states.shape)}, expected="
                f"[B,{expected_tokens},{self.input_dim}]"
            )
        per_step = action_hidden_states.reshape(
            batch, self.chunk_size, self.input_dim * self.action_dim
        )
        return self.model(per_step)

    def forward(self, action_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.predict_action(action_hidden_states)


__all__ = ["L1RegressionActionHead", "MLPResNet", "MLPResNetBlock"]
