"""SGLang SigLIP vision hook for SmolVLA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import register_vision_encoder_hook
from omni_flow.compute_flow.utils.modeling import iter_safetensor_weights
from sglang.srt.layers.activation import get_act_fn
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.idefics2 import Idefics2VisionEmbeddings


_VISION_PREFIX = "model.vlm_with_expert.vlm.model."


class _Projection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(12288, 960, bias=False)


class _Connector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.modality_projection = _Projection()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = value.shape
        height = int(sequence**0.5)
        value = value.view(batch, height, height, width)
        value = value.view(batch, height, height // 4, width * 4)
        value = value.permute(0, 2, 1, 3).reshape(
            batch, height // 4, height // 4, width * 16
        )
        value = value.permute(0, 2, 1, 3).reshape(batch, sequence // 16, width * 16)
        return self.modality_projection.proj(value)


def _linear(module: ReplicatedLinear, value: torch.Tensor) -> torch.Tensor:
    # ReplicatedLinear owns loading/sharding; PyTorch's linear primitive keeps
    # the exact SmolVLM SDPA projection order used by the reference model.
    return F.linear(value, module.weight, module.bias)


class _VisionMLP(nn.Module):
    """Idefics2 MLP using SGLang's explicit TP=1 linear primitive."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        self.fc1 = ReplicatedLinear(
            config.hidden_size, config.intermediate_size, bias=True,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = ReplicatedLinear(
            config.intermediate_size, config.hidden_size, bias=True,
            prefix=f"{prefix}.fc2",
        )
        self.activation_fn = get_act_fn(config.hidden_act)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return _linear(self.fc2, self.activation_fn(_linear(self.fc1, value)))


class _VisionAttention(nn.Module):
    """SmolVLM SDPA attention using SGLang-owned linear primitives."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        width = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = width // self.num_heads
        self.q_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.q_proj"
        )
        self.k_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.k_proj"
        )
        self.v_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.v_proj"
        )
        self.out_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.out_proj"
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = hidden.shape
        shape = (batch, sequence, self.num_heads, self.head_dim)
        query = _linear(self.q_proj, hidden).view(shape).transpose(1, 2)
        key = _linear(self.k_proj, hidden).view(shape).transpose(1, 2)
        value = _linear(self.v_proj, hidden).view(shape).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )
        output = output.transpose(1, 2).reshape(batch, sequence, width).contiguous()
        return _linear(self.out_proj, output)


class _VisionLayer(nn.Module):
    """SGLang Idefics2 layer without requiring a serving TP process group."""

    def __init__(self, config, index: int) -> None:
        super().__init__()
        prefix = f"vision_model.encoder.layers.{index}"
        self.self_attn = _VisionAttention(config, f"{prefix}.self_attn")
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.mlp = _VisionMLP(config, f"{prefix}.mlp")

    def forward(self, hidden: torch.Tensor):
        residual = hidden
        hidden = residual + self.self_attn(self.layer_norm1(hidden))
        return hidden + self.mlp(self.layer_norm2(hidden))


class _VisionTransformer(nn.Module):
    """Split-role form of SGLang's Idefics2VisionTransformer."""

    def __init__(self, config) -> None:
        super().__init__()
        self.embeddings = Idefics2VisionEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            _VisionLayer(config, index)
            for index in range(config.num_hidden_layers)
        )
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

    def forward(self, pixels: torch.Tensor, patch_mask: torch.Tensor):
        hidden = self.embeddings(pixels, patch_mask)
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        return self.post_layernorm(hidden)


class _SmolVLAVisionModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        config = SimpleNamespace(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            image_size=512,
            patch_size=16,
            num_channels=3,
            attention_dropout=0.0,
            layer_norm_eps=1e-6,
            hidden_act="gelu_pytorch_tanh",
        )
        self.vision_model = _VisionTransformer(config)
        self.connector = _Connector()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        patches = pixels.shape[-1] // 16
        patch_mask = torch.ones(
            (pixels.shape[0], patches, patches),
            dtype=torch.bool,
            device=pixels.device,
        )
        return self.connector(self.vision_model(pixels, patch_mask))

    def load_weights(self, checkpoint: str) -> None:
        params = dict(self.named_parameters())
        loaded = set()
        for raw_name, weight in iter_safetensor_weights(
            checkpoint, prefixes=_VISION_PREFIX, strip_prefix=True
        ):
            if not raw_name.startswith(("vision_model.", "connector.")):
                continue
            name = raw_name
            param = params.get(name)
            if param is None:
                raise KeyError(f"unmapped SmolVLA vision weight: {raw_name} -> {name}")
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing SmolVLA vision weights: {sorted(missing)[:8]}")


@dataclass
class _PreparedImage:
    pixels: torch.Tensor


@register_vision_encoder_hook("smolvla")
class SmolVLAVisionEncoderHook(VisionEncoderHook):
    model_family = "smolvla"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # SmolVLAPolicy fixes this process-wide mode before constructing the
        # vision tower.  A split encoder actor must establish the same
        # contract explicitly instead of inheriting SGLang worker defaults.
        torch.set_float32_matmul_precision("high")

        def build_model():
            return _SmolVLAVisionModule()

        def load_weights(model):
            model.load_weights(self.model_path)

        def prepare(model):
            # The released SmolVLM keeps vision parameters (notably LayerNorm)
            # in FP32 and applies BF16 autocast around inference.  Converting
            # the resident module itself to BF16 changes every residual block.
            model.to(device=self.device, dtype=torch.float32)
            model.eval()

        self.model = self.load_managed_model(
            build_model=build_model,
            load_weights=load_weights,
            postprocess=prepare,
            weight_root=self.model_path,
            target_device=self.device,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        del options
        import numpy as np

        image = load_image(payload)
        pixels = torch.from_numpy(np.asarray(image, dtype="float32").copy())
        return _PreparedImage(pixels.permute(2, 0, 1).div_(255.0).contiguous())

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("SmolVLA vision batch cannot be empty")
        pixels = torch.stack([item.pixels for item in prepared], dim=0).to(
            device=self.device, dtype=torch.float32, non_blocking=True
        )
        current_height, current_width = pixels.shape[-2:]
        ratio = max(current_width / 512, current_height / 512)
        resized_height = int(current_height / ratio)
        resized_width = int(current_width / ratio)
        pixels = F.interpolate(
            pixels,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        pixels = F.pad(
            pixels, (512 - resized_width, 0, 512 - resized_height, 0), value=0.0
        ).mul_(2.0).sub_(1.0)
        return VisionEncoderBatch(
            {"pixels": pixels}, torch.ones(len(prepared), dtype=torch.int32)
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        # Match SmolVLA embed_prefix: image tokens are scaled before they are
        # spliced into the SGLang text stream.
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda",
        ):
            return self.model(batch.tensors["pixels"]) * math.sqrt(960)

    def split(self, output: torch.Tensor, batch: VisionEncoderBatch):
        if output.ndim != 3 or int(output.shape[0]) != batch.size:
            raise ValueError(f"SmolVLA vision output must be [B,T,H], got {tuple(output.shape)}")
        return [
            VisionEncoderResult(
                embedding=declare_output(item, device=self.device),
                token_count=int(item.shape[0]),
            )
            for item in output.unbind(0)
        ]


__all__ = ["SmolVLAVisionEncoderHook"]
