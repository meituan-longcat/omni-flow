# SPDX-License-Identifier: Apache-2.0
"""Inference-only Vision Transformer components with stable checkpoint names."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.regions import tensor_graph_region

import torch
import torch.nn.functional as F
from torch import nn

from omni_flow.compute_flow.utils.modeling.module import ParallelModule


class PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int = 14) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True
        )

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.proj(pixels).flatten(2).transpose(1, 2)


class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("vision width must be divisible by attention heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden_states.shape
        qkv = self.qkv(hidden_states).reshape(
            batch, length, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        output = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0
        )
        output = output.transpose(1, 2).reshape(batch, length, width)
        return self.proj(output)


@tensor_graph_region
class VisionMLP(nn.Module):
    def __init__(self, dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, intermediate_size, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(intermediate_size, dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(hidden_states)))


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale_factor = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.scale_factor


class VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        intermediate_size: int,
        *,
        layer_scale: bool,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = VisionAttention(dim, num_heads)
        self.ls1 = LayerScale(dim) if layer_scale else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = VisionMLP(dim, intermediate_size)
        self.ls2 = LayerScale(dim) if layer_scale else nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.ls1(self.attn(self.norm1(hidden_states)))
        return hidden_states + self.ls2(self.mlp(self.norm2(hidden_states)))


class VisionTransformer(ParallelModule):
    """ViT feature extractor that returns second-to-last block patches."""

    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        num_heads: int,
        intermediate_size: int,
        image_size: int = 224,
        patch_size: int = 14,
        class_token: bool = False,
        register_tokens: int = 0,
        no_embed_class: bool = False,
        layer_scale: bool = False,
    ) -> None:
        super().__init__()
        patches = (image_size // patch_size) ** 2
        self.no_embed_class = no_embed_class
        self.num_prefix_tokens = int(class_token) + register_tokens
        self.patch_embed = PatchEmbed(dim, patch_size)
        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, dim)) if class_token else None
        )
        self.reg_token = (
            nn.Parameter(torch.zeros(1, register_tokens, dim))
            if register_tokens
            else None
        )
        position_length = patches if no_embed_class else patches + self.num_prefix_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, position_length, dim))
        self.blocks = nn.ModuleList(
            VisionBlock(
                dim,
                num_heads,
                intermediate_size,
                layer_scale=layer_scale,
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        hidden_states = self.patch_embed(pixels)
        prefix = []
        if self.cls_token is not None:
            prefix.append(self.cls_token.expand(hidden_states.shape[0], -1, -1))
        if self.reg_token is not None:
            prefix.append(self.reg_token.expand(hidden_states.shape[0], -1, -1))
        if self.no_embed_class:
            hidden_states = hidden_states + self.pos_embed
            if prefix:
                hidden_states = torch.cat((*prefix, hidden_states), dim=1)
        else:
            if prefix:
                hidden_states = torch.cat((*prefix, hidden_states), dim=1)
            hidden_states = hidden_states + self.pos_embed
        target_block = len(self.blocks) - 2
        for index, block in enumerate(self.blocks):
            hidden_states = block(hidden_states)
            if index == target_block:
                break
        return hidden_states[:, self.num_prefix_tokens :]


def dinov2_vit_large_patch14() -> VisionTransformer:
    return VisionTransformer(
        dim=1024,
        depth=24,
        num_heads=16,
        intermediate_size=4096,
        class_token=True,
        register_tokens=4,
        no_embed_class=True,
        layer_scale=True,
    )


def siglip_vit_so400m_patch14() -> VisionTransformer:
    return VisionTransformer(
        dim=1152,
        depth=27,
        num_heads=16,
        intermediate_size=4304,
    )


__all__ = [
    "VisionTransformer",
    "dinov2_vit_large_patch14",
    "siglip_vit_so400m_patch14",
]
