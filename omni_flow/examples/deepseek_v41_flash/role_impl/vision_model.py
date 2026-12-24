"""Standalone DeepSeek-V4.1-Flash vision tower, 3x3 aligner, and image preprocessing.

Implements the checkpoint's ViT + 3x3 Aligner + learned image sentinels
(`[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`)
without depending on an LLM serving runtime so the E (VisionEncoder) role
works identically with SGLang P/D backends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class DeepseekV41VisionParams:
    vision_dim: int = 1152
    vision_n_heads: int = 16
    vision_n_layers: int = 27
    vision_inter_dim: int = 4304
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_rope_theta: float = 10000.0
    vision_min_pixels: int = 14 * 14 * 9
    vision_max_n_token: int = 1024
    vision_max_wh_ratio: Optional[float] = 4.0
    llm_hidden_size: int = 4096

    @classmethod
    def from_hf_config(cls, config: Any) -> "DeepseekV41VisionParams":
        raw = config.to_dict() if hasattr(config, "to_dict") else dict(config or {})
        vision = dict(raw.get("vision_config") or {})
        text = dict(raw.get("text_config") or {})

        def pick(keys: Sequence[str], default: Any) -> Any:
            for key in keys:
                if key in vision and vision[key] is not None:
                    return vision[key]
                if key in raw and raw[key] is not None:
                    return raw[key]
            return default

        llm_hidden = int(
            text.get("hidden_size")
            or raw.get("hidden_size")
            or raw.get("dim")
            or cls.llm_hidden_size
        )
        return cls(
            vision_dim=int(pick(("vision_dim", "hidden_size"), cls.vision_dim)),
            vision_n_heads=int(pick(("vision_n_heads", "num_attention_heads"), cls.vision_n_heads)),
            vision_n_layers=int(pick(("vision_n_layers", "num_hidden_layers"), cls.vision_n_layers)),
            vision_inter_dim=int(pick(("vision_inter_dim", "intermediate_size"), cls.vision_inter_dim)),
            vision_patch_size=int(pick(("vision_patch_size", "patch_size"), cls.vision_patch_size)),
            vision_downsample_ratio=int(
                pick(("vision_downsample_ratio", "downsample_ratio"), cls.vision_downsample_ratio)
            ),
            vision_rope_theta=float(pick(("vision_rope_theta", "rope_theta"), cls.vision_rope_theta)),
            vision_min_pixels=int(pick(("vision_min_pixels", "min_pixels"), cls.vision_min_pixels)),
            vision_max_n_token=int(pick(("vision_max_n_token", "max_n_token"), cls.vision_max_n_token)),
            vision_max_wh_ratio=pick(("vision_max_wh_ratio", "max_wh_ratio"), cls.vision_max_wh_ratio),
            llm_hidden_size=llm_hidden,
        )


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> Tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(
    height: float, width: float, patch_size: int, downsample_ratio: int, max_n_token: int
) -> Tuple[int, int]:
    ratio = height / width
    max_w_float = math.sqrt((max_n_token - 2) / ratio + 0.25) - 0.5
    max_h_float = max_w_float * ratio
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def plan_image_grid(width: int, height: int, params: DeepseekV41VisionParams) -> Tuple[int, int, int, int]:
    patch = params.vision_patch_size
    w_f, h_f = float(width), float(height)
    if params.vision_max_wh_ratio is not None and w_f > h_f * params.vision_max_wh_ratio:
        w_f = h_f * params.vision_max_wh_ratio
    if 0 < w_f * h_f < params.vision_min_pixels:
        scale = (params.vision_min_pixels / (w_f * h_f)) ** 0.5
        w_f = float(int(w_f * scale))
        h_f = float(int(h_f * scale))
    best_w = math.ceil(w_f / patch) * patch
    best_h = math.ceil(h_f / patch) * patch
    n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, params.vision_downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > params.vision_max_n_token:
        best_h, best_w = solve_resize_ratio(
            h_f, w_f, patch, params.vision_downsample_ratio, params.vision_max_n_token
        )
        n_llm_h, n_llm_w = llm_grid(best_h, best_w, patch, params.vision_downsample_ratio)
    return n_llm_h, n_llm_w, best_h, best_w


def patchify_image(
    image: Image.Image, params: DeepseekV41VisionParams, *, dtype: torch.dtype = torch.bfloat16
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int], torch.Tensor]:
    patch = params.vision_patch_size
    rgb = image.convert("RGB")
    n_llm_h, n_llm_w, best_h, best_w = plan_image_grid(rgb.width, rgb.height, params)
    n_vit_h, n_vit_w = best_h // patch, best_w // patch
    if params.vision_max_wh_ratio is not None and rgb.width >= params.vision_max_wh_ratio * rgb.height:
        rgb = rgb.resize((best_w, best_h))
    else:
        rgb = ImageOps.pad(rgb, (best_w, best_h), color=(127, 127, 127))
    arr = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1) / 255.0
    arr = ((arr - 0.5) / 0.5).to(dtype)
    patches = (
        arr.reshape(3, n_vit_h, patch, n_vit_w, patch)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, patch, patch)
    )
    types = torch.tensor(
        [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END],
        dtype=torch.int64,
    )
    return patches, (n_vit_h, n_vit_w), (n_llm_h, n_llm_w), types


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden.dtype
        fp32 = hidden.float()
        normed = fp32 * torch.rsqrt(fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


@lru_cache(maxsize=32)
def _vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def _apply_rotary(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = tensor.dtype
    first, second = tensor.float().chunk(2, dim=-1)
    return torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1).to(dtype)


class _VisionAttention(nn.Module):
    def __init__(self, params: DeepseekV41VisionParams) -> None:
        super().__init__()
        self.num_heads = params.vision_n_heads
        self.head_dim = params.vision_dim // params.vision_n_heads
        self.qkv = nn.Linear(params.vision_dim, 3 * params.vision_dim, bias=True)
        self.proj = nn.Linear(params.vision_dim, params.vision_dim, bias=True)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        seq_len = hidden.shape[0]
        qkv = self.qkv(hidden).reshape(seq_len, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=1)
        query = _apply_rotary(query, cos, sin).transpose(0, 1).unsqueeze(0)
        key = _apply_rotary(key, cos, sin).transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(query, key, value, is_causal=False)
        out = out.squeeze(0).transpose(0, 1).reshape(seq_len, -1)
        return self.proj(out)


class _VisionMLP(nn.Module):
    def __init__(self, params: DeepseekV41VisionParams) -> None:
        super().__init__()
        self.w1 = nn.Linear(params.vision_dim, 2 * params.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(params.vision_inter_dim, params.vision_dim, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(hidden).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class _VisionBlock(nn.Module):
    def __init__(self, params: DeepseekV41VisionParams) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(params.vision_dim)
        self.attn = _VisionAttention(params)
        self.norm2 = _RMSNorm(params.vision_dim)
        self.mlp = _VisionMLP(params)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attn(self.norm1(hidden), cos, sin)
        return hidden + self.mlp(self.norm2(hidden))


class DeepseekV41VisionTower(nn.Module):
    """ViT + 3x3 Aligner + learned sentinel embeddings for EPD E-role serving."""

    def __init__(self, params: DeepseekV41VisionParams) -> None:
        super().__init__()
        self.params = params
        self.rope_dim = params.vision_dim // params.vision_n_heads // 2
        self.patch_embed_proj = nn.Linear(3 * params.vision_patch_size**2, params.vision_dim)
        self.blocks = nn.ModuleList([_VisionBlock(params) for _ in range(params.vision_n_layers)])
        self.norm = _RMSNorm(params.vision_dim)
        aligner_in = params.vision_dim * (params.vision_downsample_ratio**2)
        self.aligner_w1 = nn.Linear(aligner_in, params.llm_hidden_size)
        self.aligner_w2 = nn.Linear(params.llm_hidden_size, params.llm_hidden_size)
        self.image_start = nn.Parameter(torch.zeros(params.llm_hidden_size))
        self.image_end = nn.Parameter(torch.zeros(params.llm_hidden_size))
        self.image_newline = nn.Parameter(torch.zeros(params.llm_hidden_size))

    def forward_one(
        self, patches: torch.Tensor, n_vit_h: int, n_vit_w: int, types: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.patch_embed_proj(patches.flatten(1))
        cos, sin = _vision_cos_sin(n_vit_h, n_vit_w, self.rope_dim, self.params.vision_rope_theta)
        cos = cos.to(device=hidden.device)
        sin = sin.to(device=hidden.device)
        for block in self.blocks:
            hidden = block(hidden, cos, sin)
        hidden = self.norm(hidden)

        ratio = self.params.vision_downsample_ratio
        grid = hidden.view(n_vit_h, n_vit_w, -1).permute(2, 0, 1)
        grid = F.pad(grid, (0, -n_vit_w % ratio, 0, -n_vit_h % ratio))
        unfolded = F.unfold(grid.unsqueeze(0), ratio, stride=ratio).squeeze(0).transpose(0, 1)
        aligned = self.aligner_w2(F.gelu(self.aligner_w1(unfolded)))

        types = types.reshape(-1).to(device=aligned.device, dtype=torch.int64)
        sentinels = torch.stack(
            [self.image_start, self.image_start, self.image_newline, self.image_end]
        ).to(dtype=aligned.dtype, device=aligned.device)
        span = sentinels[types].clone()
        span[types == IMAGE] = aligned
        return span


def _map_vision_weight_name(name: str) -> Optional[str]:
    stripped = name
    for prefix in ("model.", "vision_model."):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
    if stripped in ("image_start", "image_end", "image_newline"):
        return stripped
    if stripped.startswith("vision.patch_embed.proj."):
        return "patch_embed_proj." + stripped[len("vision.patch_embed.proj.") :]
    if stripped.startswith("vision.blocks."):
        return "blocks." + stripped[len("vision.blocks.") :]
    if stripped.startswith("vision.norm."):
        return "norm." + stripped[len("vision.norm.") :]
    if stripped.startswith("aligner.w1."):
        return "aligner_w1." + stripped[len("aligner.w1.") :]
    if stripped.startswith("aligner.w2."):
        return "aligner_w2." + stripped[len("aligner.w2.") :]
    return None


def load_deepseek_v41_vision_weights(model: DeepseekV41VisionTower, model_path: str) -> int:
    """Load only vision/aligner/sentinel weights from checkpoint safetensors."""
    from safetensors.torch import safe_open

    root = Path(model_path)
    param_map = dict(model.named_parameters())
    loaded = 0
    for sf_path in sorted(root.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                target_name = _map_vision_weight_name(key)
                if target_name is None or target_name not in param_map:
                    continue
                tensor = handle.get_tensor(key)
                param = param_map[target_name]
                with torch.no_grad():
                    param.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded += 1
    return loaded
