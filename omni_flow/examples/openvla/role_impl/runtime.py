"""Shared OpenVLA image preprocessing and vision-encoder runtime."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF

from omni_flow.examples.openvla.checkpoint_oft import load_openvla_oft_checkpoint
from omni_flow.compute_flow.utils.modeling import (
    ParallelModule,
    load_model,
    load_module_from_safetensors,
)
from .vision_transformer import (
    dinov2_vit_large_patch14,
    siglip_vit_so400m_patch14,
)
from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object


def _load_openvla_config(model_root: Path) -> SimpleNamespace:
    """Read the vision fields without executing checkpoint-provided Python."""

    raw = load_json_object(model_root / "config.json")
    text = dict(raw.get("text_config") or {})
    return SimpleNamespace(
        raw=raw,
        text_config=SimpleNamespace(hidden_size=int(text.get("hidden_size", 4096))),
        use_fused_vision_backbone=bool(raw["use_fused_vision_backbone"]),
        image_sizes=list(raw["image_sizes"]),
    )


class OpenVLAVisionComponent(ParallelModule):
    """Only the two checkpoint namespaces used by the vision actor."""

    def __init__(self, config) -> None:
        super().__init__()
        if not config.use_fused_vision_backbone:
            raise ValueError("OpenVLA requires its fused DINOv2 + SigLIP vision tower")
        self.vision_backbone = PrismaticVisionBackbone()
        self.projector = PrismaticProjector(config.text_config.hidden_size)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.projector(self.vision_backbone(pixels))


class PrismaticVisionBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.featurizer = dinov2_vit_large_patch14()
        self.fused_featurizer = siglip_vit_so400m_patch14()
        self.embed_dim = 1024 + 1152

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        first, second = torch.split(pixels, [3, 3], dim=1)
        return torch.cat(
            (self.featurizer(first), self.fused_featurizer(second)), dim=-1
        )


class PrismaticProjector(nn.Module):
    def __init__(self, llm_dim: int) -> None:
        super().__init__()
        vision_dim = 1024 + 1152
        intermediate = 4 * vision_dim
        self.fc1 = nn.Linear(vision_dim, intermediate, bias=True)
        self.fc2 = nn.Linear(intermediate, llm_dim, bias=True)
        self.fc3 = nn.Linear(llm_dim, llm_dim, bias=True)
        self.act_fn1 = nn.GELU()
        self.act_fn2 = nn.GELU()

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        patches = self.act_fn1(self.fc1(patches))
        patches = self.act_fn2(self.fc2(patches))
        return self.fc3(patches)


def _load_vision_component(
    model_root: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    model_loader: Callable[..., nn.Module] | None,
) -> OpenVLAVisionComponent:
    config = _load_openvla_config(model_root)

    def build_model():
        return OpenVLAVisionComponent(config)

    def load_weights(model):
        load_module_from_safetensors(
            model.vision_backbone.featurizer,
            model_root,
            prefix="vision_backbone.featurizer.",
            strict=True,
        )
        load_module_from_safetensors(
            model.vision_backbone.fused_featurizer,
            model_root,
            prefix="vision_backbone.fused_featurizer.",
            predicate=lambda name: not name.startswith("attn_pool."),
            strict=True,
        )
        load_module_from_safetensors(
            model.projector,
            model_root,
            prefix="projector.",
            strict=True,
        )

    def prepare(model):
        model.to(device=device, dtype=dtype)
        model.eval()

    managed_load = model_loader or load_model
    return managed_load(
        build_model=build_model,
        load_weights=load_weights,
        weight_root=str(model_root),
        target_device=device,
        postprocess=prepare,
    )


def _center_crop_like_oft(image: Image.Image) -> Image.Image:
    """Apply OFT's deterministic 90%-area center crop at 224x224."""

    # Match tf.image.crop_and_resize used by the OFT evaluator: sample a
    # centered sqrt(0.9)-by-sqrt(0.9) box from the original observation and
    # resize it directly to 224x224 with align-corners bilinear coordinates.
    side = math.sqrt(0.9)
    lo = (1.0 - side) / 2.0
    hi = lo + side
    tensor = TVF.pil_to_tensor(image).float().div_(255.0)
    grid_y = torch.linspace(2.0 * lo - 1.0, 2.0 * hi - 1.0, 224, dtype=torch.float32)
    grid_x = torch.linspace(2.0 * lo - 1.0, 2.0 * hi - 1.0, 224, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)
    cropped = torch.nn.functional.grid_sample(
        tensor.unsqueeze(0), grid.unsqueeze(0), mode="bilinear", align_corners=True
    )[0]
    return TVF.to_pil_image(cropped.clamp_(0, 1))


def preprocess_image(
    image: Image.Image,
    *,
    center_crop: bool = True,
    oft_normalization: bool = False,
) -> torch.Tensor:
    image = image.convert("RGB")
    if center_crop:
        image = _center_crop_like_oft(image)
    elif image.size != (224, 224):
        image = TVF.resize(
            image,
            [224, 224],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    value = TVF.pil_to_tensor(image).float().div_(255.0)
    # Vanilla OpenVLA's serialized processor carries BF16-rounded ImageNet
    # constants.  The OFT processor reconstructs its transform from the
    # original ``means``/``stds`` fields and therefore uses the canonical
    # FP32 constants.  This one-ULP input distinction is observable after the
    # 7B VLM, so the graph selects the checkpoint-specific contract explicitly.
    if oft_normalization:
        first_mean = [0.485, 0.456, 0.406]
        first_std = [0.229, 0.224, 0.225]
    else:
        first_mean = [0.484375, 0.455078125, 0.40625]
        first_std = [0.228515625, 0.2236328125, 0.224609375]
    first = TVF.normalize(value, mean=first_mean, std=first_std)
    second = TVF.normalize(value, mean=[0.5] * 3, std=[0.5] * 3)
    return torch.cat((first, second), dim=0).contiguous()


class OpenVLAOFTVisionRuntime:
    def __init__(
        self,
        model_path: str,
        *,
        assets_path: str | None,
        device,
        dtype,
        model_loader: Callable[..., nn.Module] | None = None,
    ) -> None:
        self.checkpoint = load_openvla_oft_checkpoint(model_path)
        del assets_path
        self.model = _load_vision_component(
            self.checkpoint.root,
            device=torch.device(device),
            dtype=dtype,
            model_loader=model_loader,
        )

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixels)


__all__ = [
    "OpenVLAOFTVisionRuntime",
    "_load_vision_component",
    "preprocess_image",
]
