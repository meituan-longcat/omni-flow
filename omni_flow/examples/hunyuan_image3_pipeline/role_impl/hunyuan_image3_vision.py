"""HunyuanImage3 Vision Role —— 派生自通用 :class:`VisionRole`。

通用骨架（图片解码 / safetensors 子集加载 / 框架 shared-memory I/O）由
``omni_flow.compute_flow.vision.vision_role.VisionRole`` 提供；本文件只实现
HunyuanImage3 专有的部分：

- ``vit`` + ``vit_aligner`` 字段探测（real mode 判定）
- ``Siglip2VisionTransformer`` + ``LightProjector`` 搭建
- ``vision_model.*`` / ``vision_aligner.*`` 权重前缀加载
- ViT 前向 → projector → (num_image_tokens, n_embed) embedding
- ``HunyuanImage3UnderstandingProcessor``：i2t（image+text → text）ViT 预处理，
  包 ``Siglip2ImageProcessorFast`` 并附带 base_size/ratio_index 分桶元数据。

i2t first-cut 只走 ViT-only 路径，刻意跳过 VAE 生图分支（vae_pixel_values /
patch_embed / time_embed），因为图像理解只需 ViT encoder + projector 把
image token 喂进 LLM。若后续加 i2i/t2i 生图，再补 VAE pathway。
"""

from typing import Any, Dict, List, Tuple, Union

import torch
from PIL import Image
# 显式子模块路径，绕开 transformers __init__.py lazy-load 在 Ray actor 子进程的偶发问题
from transformers.models.siglip2.image_processing_siglip2_fast import Siglip2ImageProcessorFast

from omni_flow.compute_flow.vision.processor import ResolutionGroup, _rgba_to_rgb
from omni_flow.compute_flow.vision.siglip2 import LightProjector, Siglip2VisionTransformer
from omni_flow.compute_flow.vision.vision_role import VisionRole
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


class HunyuanImage3UnderstandingProcessor:
    """Image processor for HunyuanImage3 understanding-mode (image+text → text).

    Wraps ``Siglip2ImageProcessorFast`` and additionally returns
    ``base_size``/``ratio_index`` so the LLM-side prompt builder can emit the
    correct ``<img_size_*>`` / ``<img_ratio_*>`` tokens.

    Output keys (i2t)
    -----------------
    - vit_pixel_values:         (B, num_patches, channels * patch_size**2)
    - vit_pixel_attention_mask: (B, num_patches)
    - vit_spatial_shapes:       (B, 2)  ViT patch grid (H, W)
    - base_size:                (B,)    chosen base size — feeds prompt template's
                                         ``<img_size_X>`` token
    - ratio_index:              (B,)    aspect-ratio bucket — feeds prompt
                                         template's ``<img_ratio_Y>`` token
    """

    def __init__(self, hf_config):
        self.hf_config = hf_config
        base_size = (
            getattr(hf_config, "image_base_size", None)
            or getattr(hf_config, "vit_input_resolution", None)
            or 1024  # Hunyuan default
        )
        self.reso_group = ResolutionGroup(base_size=int(base_size))
        self.vit_processor = Siglip2ImageProcessorFast.from_dict(hf_config.vit_processor)

    @staticmethod
    def _vit_attr(vit_cfg, key, default=None):
        if isinstance(vit_cfg, dict):
            return vit_cfg.get(key, default)
        return getattr(vit_cfg, key, default)

    def __call__(self, images: Union[Image.Image, List[Image.Image]]):
        if isinstance(images, Image.Image):
            images = [images]
        if not images:
            return {}

        batch = []
        for image in images:
            if self._vit_attr(self.hf_config.vit, "num_channels", 3) == 3 and image.mode == "RGBA":
                image = _rgba_to_rgb(image)

            entry = {}

            # ---------- ViT path (Siglip2 fast processor) ----------
            vit_out = self.vit_processor(image)
            for key in ("pixel_values", "pixel_attention_mask", "spatial_shapes"):
                v = vit_out[key]
                if isinstance(v, list):
                    v = (
                        torch.tensor(v, dtype=torch.long)
                        if key == "spatial_shapes"
                        else torch.stack(v, dim=0)
                    )
                entry[f"vit_{key}"] = v.squeeze(0)

            # ---------- Aspect-ratio bucket metadata (used by LLM-side
            # prompt builder for ``<img_size_*> <img_ratio_*>`` tokens) ----
            target_w, target_h = self.reso_group.get_target_size(image.width, image.height)
            base_size, ratio_index = self.reso_group.get_base_size_and_ratio_index(
                target_w, target_h
            )
            entry["base_size"] = torch.tensor(base_size, dtype=torch.long)
            entry["ratio_index"] = torch.tensor(ratio_index, dtype=torch.long)

            batch.append(entry)

        return {k: torch.stack([d[k] for d in batch], dim=0) for k in batch[0]}


def _has_hunyuan_image3_vision(hf_config) -> bool:
    """检测 hf_config 是否含 HunyuanImage3 的 vision 子配置。"""
    return hasattr(hf_config, "vit") and (
        hasattr(hf_config, "vit_aligner") or hasattr(hf_config, "projector_type")
    )


def _build_aligner_config(hf_config) -> Dict[str, Any]:
    """LightProjector 期望 config 含 projector_type / input_dim / n_embed / depth。
    HunyuanImage3 把它们放在 hf_config.vit_aligner 子 dict。
    """
    if hasattr(hf_config, "vit_aligner") and hf_config.vit_aligner:
        a = hf_config.vit_aligner if isinstance(hf_config.vit_aligner, dict) else hf_config.vit_aligner.__dict__
    else:
        a = {}
    return {
        "projector_type": a.get("projector_type", "mlp_gelu"),
        "input_dim": a.get("input_dim", hf_config.vit.get("hidden_size") if isinstance(hf_config.vit, dict) else hf_config.vit.hidden_size),
        "n_embed": a.get("n_embed", hf_config.hidden_size),
        "depth": a.get("depth", 2),
    }


class HunyuanImage3VisionRole(VisionRole):
    """VisionRole specialised with HunyuanImage3 ViT + projector."""

    def _is_real_mode(self, hf_config) -> bool:
        # DIAG: 打印 hf_config 的关键字段是否都在
        print(
            f"[DIAG][VisionRole] hf_config type={type(hf_config).__name__} "
            f"has_vit={hasattr(hf_config, 'vit')} "
            f"has_vit_aligner={hasattr(hf_config, 'vit_aligner')} "
            f"has_projector_type={hasattr(hf_config, 'projector_type')} "
            f"hidden_size={getattr(hf_config, 'hidden_size', None)}",
            flush=True,
        )
        return _has_hunyuan_image3_vision(hf_config)

    def _build_real(self) -> None:
        self.processor = HunyuanImage3UnderstandingProcessor(self.hf_config)
        print("[VisionRole] processor built", flush=True)
        self.vision_tower = (
            Siglip2VisionTransformer(self.hf_config.vit).to(device=self.device, dtype=self.dtype).eval()
        )
        print("[VisionRole] vision_tower built", flush=True)
        aligner_cfg = _build_aligner_config(self.hf_config)
        print(f"[VisionRole] aligner_cfg={aligner_cfg}", flush=True)
        self.projector = LightProjector(aligner_cfg).to(device=self.device, dtype=self.dtype).eval()
        print("[VisionRole] projector built", flush=True)
        self.hidden_size = aligner_cfg["n_embed"]
        self._load_real_weights()
        print(
            f"[VisionRole] REAL mode build done: "
            f"vit_hidden={aligner_cfg['input_dim']} projector_n_embed={self.hidden_size}",
            flush=True,
        )

    def _load_real_weights(self) -> None:
        """从 HunyuanImage3 safetensors 加载 vision_model.* 和 vision_aligner.* 权重。"""
        print("[VisionRole] _load_real_weights: reading vision_model.* ...", flush=True)
        vt_state = self._safetensors_load_subset(self.model_path, "vision_model.")
        print(f"[VisionRole] vision_model loaded {len(vt_state)} tensors from safetensors", flush=True)
        missing, unexpected = self.vision_tower.load_state_dict(vt_state, strict=False)
        print(
            f"[VisionRole] vision_tower load_state_dict: "
            f"loaded={len(vt_state)} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
        if missing:
            print(f"[VisionRole] vision_tower missing[:5]: {missing[:5]}", flush=True)
        if unexpected:
            print(f"[VisionRole] vision_tower unexpected[:5]: {unexpected[:5]}", flush=True)

        print("[VisionRole] _load_real_weights: reading vision_aligner.* ...", flush=True)
        proj_state = self._safetensors_load_subset(self.model_path, "vision_aligner.")
        print(f"[VisionRole] vision_aligner loaded {len(proj_state)} tensors", flush=True)
        missing, unexpected = self.projector.load_state_dict(proj_state, strict=False)
        print(
            f"[VisionRole] projector load_state_dict: "
            f"loaded={len(proj_state)} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
        if missing:
            print(f"[VisionRole] projector missing: {missing}", flush=True)
        if unexpected:
            print(f"[VisionRole] projector unexpected: {unexpected}", flush=True)

        self.vision_tower.to(dtype=self.dtype)
        self.projector.to(dtype=self.dtype)

    def _encode_images(self, images: List["Image.Image"]) -> Tuple["torch.Tensor", "torch.Tensor"]:
        feats = self.processor(images)
        pixel_values = feats["vit_pixel_values"].to(device=self.device, dtype=self.dtype)
        attn_mask = feats["vit_pixel_attention_mask"].to(device=self.device)
        spatial_shapes = feats["vit_spatial_shapes"].to(device=self.device)
        vit_out = self.vision_tower(
            pixel_values=pixel_values, attention_mask=attn_mask, spatial_shapes=spatial_shapes,
        )
        hidden = vit_out.last_hidden_state if hasattr(vit_out, "last_hidden_state") else vit_out[0]
        local_embeds = self.projector(hidden).reshape(-1, self.hidden_size).contiguous()
        # spatial_shapes is [B, 2] (h, w) per image — keep as int32 for
        # cross-process serialization (smaller, deterministic).
        spatial_grid_local = spatial_shapes.to(dtype=torch.int32).contiguous()
        return local_embeds, spatial_grid_local
