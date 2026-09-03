"""Qwen3-TTS layers implemented against the installed SGLang API."""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import RMSNorm
from omni_flow.compute_flow.llm.sglang_layers import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    SiluAndMul,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3Attention
from sglang.srt.utils import add_prefix


_original_rms_norm_forward_cuda = RMSNorm.forward_cuda


def _qwen3_tts_rms_norm_forward_cuda(
    self: RMSNorm,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
    **kwargs,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Handle Qwen talker empty tensors and mixed residual dtypes safely."""
    if x.numel() == 0:
        return x
    if (
        getattr(self, "cast_x_before_out_mul", False)
        or residual is not None and residual.dtype != x.dtype
        or post_residual_addition is not None
        and post_residual_addition.dtype != x.dtype
    ):
        return self.forward_native(
            x,
            residual,
            post_residual_addition=post_residual_addition,
            **kwargs,
        )
    return _original_rms_norm_forward_cuda(
        self,
        x,
        residual,
        post_residual_addition=post_residual_addition,
        **kwargs,
    )


if RMSNorm.forward_cuda is not _qwen3_tts_rms_norm_forward_cuda:
    RMSNorm.forward_cuda = _qwen3_tts_rms_norm_forward_cuda


def bind_default_weight_loaders(module: nn.Module) -> None:
    for parameter in module.parameters():
        if not hasattr(parameter, "weight_loader"):
            parameter.weight_loader = default_weight_loader


class Qwen3TTSTextAttention(Qwen3Attention):
    """Discard Qwen3-Omni-only constructor fields and use native Qwen3 attention."""

    def __init__(
        self,
        *args: Any,
        config: Any = None,
        dual_chunk_attention_config: Any = None,
        **kwargs: Any,
    ) -> None:
        del config, dual_chunk_attention_config
        super().__init__(*args, **kwargs)


class ResizeMLP(nn.Module):
    def __init__(
        self,
        in_size: int,
        intermediate_size: int,
        out_size: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.linear_fc1 = ReplicatedLinear(
            in_size,
            intermediate_size,
            bias=True,
            prefix=add_prefix("linear_fc1", prefix),
        )
        self.act = nn.SiLU()
        self.linear_fc2 = ReplicatedLinear(
            intermediate_size,
            out_size,
            bias=True,
            prefix=add_prefix("linear_fc2", prefix),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.linear_fc1(inputs)
        hidden = self.act(hidden)
        hidden, _ = self.linear_fc2(hidden)
        return hidden


class Qwen3TTSDenseMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gate_up_proj(inputs)
        hidden = self.act_fn(hidden)
        hidden, _ = self.down_proj(hidden)
        return hidden
