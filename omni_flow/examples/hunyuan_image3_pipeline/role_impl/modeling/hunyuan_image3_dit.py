# SPDX-License-Identifier: Apache-2.0
"""DiT-mode (image-generation) modules for HunyuanImage-3.

Ported from ``HunyuanImage-3.0/hunyuan_image_3/modeling_hunyuan_image_3.py``
(classes ``TimestepEmbedder`` / ``Upsample`` / ``Downsample`` / ``ResBlock``
/ ``UNetDown`` / ``UNetUp``). Pure-pytorch nn.Modules — no TP/EP slicing,
no sglang.srt parallel-layer wiring. They are loaded as a single replicate
on every TP rank.

These modules implement the per-step DiT ingestion (``patch_embed``) +
unpatchify head (``final_layer``) plus the timestep / guidance / second-time
embedders. The HF reference's ``Hunyuan_xxx_pre_forward`` glue (which
scatters image embeddings onto prompt-positions and prepends timestep /
guidance tokens) is replicated in
:class:`HunyuanImage3ForCausalLM` by a small adapter — see the
``forward_batch.extra`` branch in ``omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3``.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    if dims == 2:
        return nn.Conv2d(*args, **kwargs)
    if dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dims: {dims}")


def _avg_pool_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    if dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    if dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dims: {dims}")


def _normalization(channels, **kwargs):
    """GroupNorm(32, C) — same as the HF reference."""
    return nn.GroupNorm(32, channels, **kwargs)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal timestep embedding matching the HF reference.

    Args:
        t: 1-D tensor of length N (continuous timesteps).
        dim: output embedding size.
        max_period: lowest frequency.
    Returns:
        Tensor of shape (N, dim).
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half,
    ).to(device=t.device)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1,
        )
    return embedding


class TimestepEmbedder(nn.Module):
    """Sinusoidal-frequency timestep → MLP embedding.

    Used by HunyuanImage-3 DiT for ``time_embed`` / ``time_embed_2`` /
    ``timestep_emb`` / ``timestep_r_emb`` / ``guidance_emb``. All five
    instances share this same class (their weights differ).
    """

    def __init__(
        self,
        hidden_size: int,
        act_layer=nn.GELU,
        frequency_embedding_size: int = 256,
        max_period: int = 10000,
        out_size: Optional[int] = None,
        dtype=None,
        device=None,
    ):
        factory_kwargs = {"dtype": dtype, "device": device}
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        if out_size is None:
            out_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True, **factory_kwargs),
            act_layer(),
            nn.Linear(hidden_size, out_size, bias=True, **factory_kwargs),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = timestep_embedding(
            t, self.frequency_embedding_size, self.max_period,
        ).type(self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None,
                 device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = _conv_nd(
                dims, self.channels, self.out_channels, 3, padding=1,
                **factory_kwargs,
            )

    def forward(self, x):
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest",
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None,
                 device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = _conv_nd(
                dims, self.channels, self.out_channels, 3,
                stride=stride, padding=1, **factory_kwargs,
            )
        else:
            assert self.channels == self.out_channels
            self.op = _avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        return self.op(x)


class ResBlock(nn.Module):
    """ResBlock with timestep-embedding modulation. Optional up/down in
    the spatial axis (HunyuanImage-3 only uses ``down=True`` in
    ``UNetDown`` and ``up=True`` in ``UNetUp``).
    """

    def __init__(
        self,
        in_channels: int,
        emb_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.0,
        use_conv: bool = False,
        dims: int = 2,
        up: bool = False,
        down: bool = False,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"dtype": dtype, "device": device}
        super().__init__()
        self.in_channels = in_channels
        self.dropout = dropout
        self.out_channels = out_channels or in_channels
        self.use_conv = use_conv

        self.in_layers = nn.Sequential(
            _normalization(self.in_channels, **factory_kwargs),
            nn.SiLU(),
            _conv_nd(dims, self.in_channels, self.out_channels, 3, padding=1,
                     **factory_kwargs),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(self.in_channels, False, dims, **factory_kwargs)
            self.x_upd = Upsample(self.in_channels, False, dims, **factory_kwargs)
        elif down:
            self.h_upd = Downsample(self.in_channels, False, dims, **factory_kwargs)
            self.x_upd = Downsample(self.in_channels, False, dims, **factory_kwargs)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels, **factory_kwargs),
        )

        self.out_layers = nn.Sequential(
            _normalization(self.out_channels, **factory_kwargs),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            _conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1,
                     **factory_kwargs),
        )

        if self.out_channels == self.in_channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = _conv_nd(
                dims, self.in_channels, self.out_channels, 3, padding=1,
                **factory_kwargs,
            )
        else:
            self.skip_connection = _conv_nd(
                dims, self.in_channels, self.out_channels, 1, **factory_kwargs,
            )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = out_norm(h) * (1.0 + scale) + shift
        h = out_rest(h)
        return self.skip_connection(x) + h


class UNetDown(nn.Module):
    """``patch_embed``: VAE-latent → DiT token sequence."""

    def __init__(
        self,
        patch_size: int,
        in_channels: int,
        emb_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"dtype": dtype, "device": device}
        super().__init__()
        assert patch_size in (1, 2, 4, 8), f"patch_size must be 1/2/4/8, got {patch_size}"
        self.patch_size = patch_size

        self.model = nn.ModuleList(
            [_conv_nd(2, in_channels=in_channels, out_channels=hidden_channels,
                      kernel_size=3, padding=1, **factory_kwargs)],
        )
        if patch_size == 1:
            self.model.append(ResBlock(
                in_channels=hidden_channels,
                emb_channels=emb_channels,
                out_channels=out_channels,
                dropout=dropout,
                **factory_kwargs,
            ))
        else:
            for i in range(patch_size // 2):
                self.model.append(ResBlock(
                    in_channels=hidden_channels,
                    emb_channels=emb_channels,
                    out_channels=hidden_channels if (i + 1) * 2 != patch_size else out_channels,
                    dropout=dropout,
                    down=True,
                    **factory_kwargs,
                ))

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        for module in self.model:
            x = module(x, t) if isinstance(module, ResBlock) else module(x)
        _, _, token_h, token_w = x.shape
        # (B, C, H, W) → (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        return x, token_h, token_w


class UNetUp(nn.Module):
    """``final_layer``: DiT token sequence → VAE-latent prediction."""

    def __init__(
        self,
        patch_size: int,
        in_channels: int,
        emb_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        device=None,
        dtype=None,
        out_norm: bool = False,
    ):
        factory_kwargs = {"dtype": dtype, "device": device}
        super().__init__()
        assert patch_size in (1, 2, 4, 8)
        self.patch_size = patch_size

        self.model = nn.ModuleList()
        if patch_size == 1:
            self.model.append(ResBlock(
                in_channels=in_channels,
                emb_channels=emb_channels,
                out_channels=hidden_channels,
                dropout=dropout,
                **factory_kwargs,
            ))
        else:
            for i in range(patch_size // 2):
                self.model.append(ResBlock(
                    in_channels=in_channels if i == 0 else hidden_channels,
                    emb_channels=emb_channels,
                    out_channels=hidden_channels,
                    dropout=dropout,
                    up=True,
                    **factory_kwargs,
                ))

        if out_norm:
            self.model.append(nn.Sequential(
                _normalization(hidden_channels, **factory_kwargs),
                nn.SiLU(),
                _conv_nd(2, in_channels=hidden_channels, out_channels=out_channels,
                         kernel_size=3, padding=1, **factory_kwargs),
            ))
        else:
            self.model.append(_conv_nd(
                2, in_channels=hidden_channels, out_channels=out_channels,
                kernel_size=3, padding=1, **factory_kwargs,
            ))

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                token_h: int, token_w: int) -> torch.Tensor:
        # (B, H*W, C) → (B, C, H, W)
        x = x.transpose(1, 2).reshape(x.shape[0], -1, token_h, token_w)
        for module in self.model:
            x = module(x, t) if isinstance(module, ResBlock) else module(x)
        return x
