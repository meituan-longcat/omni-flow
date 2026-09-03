"""Longcat Next 模型专用的视觉编码辅助函数。

提供:
- decode_image_payload: 各种 image_url 形式 → PIL.Image
- extract_image_payloads: OpenAI messages → image_url payload list
- preprocess_image: PIL.Image → (image_pixels, patch_nums, grid)
- compute_image_emb: 跑视觉塔产 image_embeds（未与 text embedding 融合）
"""

from __future__ import annotations

import base64
import io
import json
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


def decode_image_payload(payload) -> "PIL.Image.Image":
    """支持四种 image_url 形式：
    - PIL.Image / bytes（直接喂图）
    - "data:image/...;base64,..."   data URI
    - "http(s)://..."               远程 URL
    - "file:///abs/path" 或 "/abs/path"   本地文件
    """
    from PIL import Image  # 推迟到调用点，避免顶层 import 时环境未 pin
    from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image

    if isinstance(payload, Image.Image):
        return payload
    if isinstance(payload, (bytes, bytearray)):
        return Image.open(io.BytesIO(payload)).convert("RGB")
    if isinstance(payload, dict):
        payload = payload.get("url") or payload.get("path")
    if not isinstance(payload, str):
        raise TypeError(f"unsupported image payload type: {type(payload)}")

    s = payload.strip()
    if s.startswith("omniflow-media://"):
        return load_image(s)
    if s.startswith("data:"):
        _, _, b64 = s.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if s.startswith("http://") or s.startswith("https://"):
        import urllib.request
        with urllib.request.urlopen(s, timeout=10) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    if s.startswith("file://"):
        s = s[len("file://"):]
    if s.startswith("/") or s.startswith("./") or s.startswith("../"):
        return Image.open(s).convert("RGB")
    # bare base64 (无 data URI 前缀) 兜底
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def extract_image_payloads(input_request) -> List:
    """从 OpenAI messages 里按出现顺序收集 image_url payload。"""
    if isinstance(input_request, str):
        try:
            input_request = json.loads(input_request)
        except Exception:
            return []
    if not isinstance(input_request, dict):
        return []
    messages = input_request.get("messages") or []
    if not isinstance(messages, list):
        return []
    payloads = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "image_url":
                    url = item.get("image_url")
                    if isinstance(url, dict):
                        url = url.get("url") or url.get("path")
                    if url:
                        payloads.append(url)
    return payloads


def preprocess_image(
    pil_image,
    image_processor,
) -> Tuple[torch.Tensor, int, list]:
    """PIL.Image → image_transform → (image_pixels, patch_nums, grid)。

    逻辑搬自 OmniMMProcessor._get_image (processor_omni.py:723)，
    简化掉训练相关分支。

    Args:
        pil_image: PIL.Image 实例
        image_processor: OmniImageProcessor 实例

    Returns:
        image_pixels: Tensor
        patch_nums: int
        grid: list (image_grid)
    """
    image_feat, org_size, image_list = image_processor.image_transform(
        pil_image, fix_res=-1
    )
    if not (org_size[0] * org_size[1] > 16 ** 2):
        raise ValueError(
            f"[preprocess_image] image too small: size={org_size}"
        )
    merge_length = image_processor.merge_size ** 2
    patch_nums = int(np.array(image_list).prod() // merge_length)
    image_pixels = (
        torch.tensor(image_feat) if not isinstance(image_feat, torch.Tensor) else image_feat
    )
    return image_pixels, patch_nums, [image_list]


def compute_image_emb(
    image_pixels: torch.Tensor,
    image_patch_nums,
    image_grid,
    visual_model: nn.Module,
    visual_bridge_model: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """跑视觉塔产 images_embed (未融合)。

    等价于 modeling_longcat_oe.LongcatModel.get_visual_embed 中的前半段：
        visual_indices = visual_model(visual_input, grid_thw=visual_grid)
        visual_embed   = visual_bridge_model(visual_indices)
        images_embed   = visual_embed[:sum(patch_nums)]

    当前不传 video，video 走 fake_input 占位（与原版一致），
    仅取前 sum(patch_nums) 行作为真 image_emb。

    Args:
        image_pixels: 图像像素 Tensor
        image_patch_nums: patch 数量（int Tensor 或直接传 int）
        image_grid: grid 列表
        visual_model: DiscreteQwenVitEncoder 实例
        visual_bridge_model: VisualEmbeddingBridge 实例
        device: 目标设备

    Returns:
        image_emb: [sum(patch_nums), hidden_size] 的连续 Tensor
    """
    visual_input_image = image_pixels.to(device=device).contiguous()
    patch_nums = (
        image_patch_nums.to(device=device)
        if hasattr(image_patch_nums, "to") else image_patch_nums
    )

    videos, videos_grid, _ = visual_model.fake_input(device)
    if len(videos) > 0:
        visual_input = torch.cat([visual_input_image] + videos, dim=0)
    else:
        visual_input = visual_input_image

    if isinstance(image_grid, torch.Tensor):
        image_grid_list = image_grid.tolist()
    else:
        image_grid_list = list(image_grid)
    visual_grid = image_grid_list + list(videos_grid)
    visual_grid_tensor = torch.tensor(np.array(visual_grid))

    visual_indices, _, _ = visual_model(visual_input, grid_thw=visual_grid_tensor)
    visual_embed = visual_bridge_model(visual_indices)
    return visual_embed[: int(sum(patch_nums))].contiguous()
