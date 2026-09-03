"""Pure request-layout helpers shared by Lance's two SGLang roles."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

LANCE_MODALITY_CODES_KEY = "lance_modality_codes"
LANCE_JOINED_POSITIONS_KEY = "lance_forward_position_ids"

def _as_mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _decode_lance_modality_layout(
    value: Any,
) -> Tuple[int, List[str], List[Tuple[int, int]]]:
    """Decode the compact prompt layout used while rebuilding joined rows."""
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        value = value[0]
    if isinstance(value, str):
        value = json.loads(value or "{}")
    if not isinstance(value, Mapping):
        raise TypeError("Lance modality layout must be a JSON object")
    if int(value.get("version", 1)) != 1:
        raise ValueError("unsupported Lance modality layout version")
    system_end = int(value.get("system_end", 0))
    kinds = [str(kind) for kind in (value.get("kinds") or [])]
    if any(kind not in {"cond_vae_image", "cond_vit_image"} for kind in kinds):
        raise ValueError("Lance modality layout contains an unknown segment kind")
    text_ranges = []
    for item in value.get("text_ranges") or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Lance text condition range must be [start, end]")
        start, end = (int(point) for point in item)
        if start < 0 or end < start:
            raise ValueError("Lance text condition range is invalid")
        text_ranges.append((start, end))
    return system_end, kinds, text_ranges


def _effective_lance_grid(shape: Any, token_count: int) -> Tuple[int, int, int]:
    """Resolve the Qwen mRoPE grid after its 2x2 spatial merge."""
    values = torch.as_tensor(shape).reshape(-1).tolist()
    if len(values) < 3:
        raise ValueError(f"Lance visual grid must be [T,H,W], got {values}")
    t, h, w = (max(1, int(value)) for value in values[:3])
    if t * h * w == int(token_count):
        return t, h, w
    if h % 2 == 0 and w % 2 == 0:
        merged = (t, h // 2, w // 2)
        if merged[0] * merged[1] * merged[2] == int(token_count):
            return merged
    raise ValueError(
        "Lance visual grid/token mismatch: "
        f"shape={values[:3]} tokens={int(token_count)}"
    )


def _build_lance_mrope_positions(
    length: int,
    modality_codes: torch.Tensor,
    blocks: List[Mapping[str, Any]],
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Match Qwen2.5-VL ``get_rope_index`` plus Lance's modality shifts."""
    codes = torch.as_tensor(modality_codes, device=device).reshape(-1)
    if int(codes.numel()) != int(length):
        raise ValueError("Lance modality/position lengths differ")
    device = codes.device
    positions = torch.empty((int(length), 3), dtype=torch.long, device=device)
    cursor = 0
    next_position = 0
    for block in sorted(blocks, key=lambda item: int(item["inner_start"])):
        inner_start = int(block["inner_start"])
        inner_end = int(block["inner_end"])
        if not cursor <= inner_start < inner_end <= int(length):
            raise ValueError("Lance visual blocks overlap or exceed the sequence")
        text_length = inner_start - cursor
        if text_length:
            ordinary = torch.arange(
                next_position,
                next_position + text_length,
                dtype=torch.long,
                device=device,
            )
            positions[cursor:inner_start] = ordinary[:, None].expand(-1, 3)
        visual_start = next_position + text_length
        t, h, w = _effective_lance_grid(
            block.get("shape"), inner_end - inner_start
        )
        tt, hh, ww = torch.meshgrid(
            torch.arange(t, device=device),
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        local = torch.stack(
            (tt.reshape(-1) * 2, hh.reshape(-1), ww.reshape(-1)), dim=-1
        ).to(torch.long)
        positions[inner_start:inner_end] = local + visual_start
        next_position = visual_start + int(local.max().item()) + 1
        cursor = inner_end
    if cursor < int(length):
        ordinary = torch.arange(
            next_position,
            next_position + int(length) - cursor,
            dtype=torch.long,
            device=device,
        )
        positions[cursor:] = ordinary[:, None].expand(-1, 3)
    for code, anchor in ((4, 1000), (3, 2000)):
        mask = codes.eq(code)
        if bool(mask.any().item()):
            first = int(torch.nonzero(mask, as_tuple=False)[0].item())
            # Upstream ``shift_position_ids`` moves only the temporal mRoPE
            # axis. Height/width retain their Qwen grid coordinates.
            positions[mask, 0] += int(anchor) - positions[first, 0]
    return positions


def _source_vae_mrope_positions(
    modality_codes: Any,
    positions: Any,
    token_count: int,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Return source-VAE positions when they exactly cover the target block."""
    if not isinstance(modality_codes, torch.Tensor) or not isinstance(
        positions, torch.Tensor
    ):
        return None
    codes = modality_codes.reshape(-1).to(device=device)
    values = positions.reshape(-1, 3).to(device=device, dtype=torch.long)
    selected = values[codes.eq(2)]
    return (
        selected.contiguous()
        if int(selected.shape[0]) == int(token_count)
        else None
    )


_LANCE_SYSTEM_PROMPTS = {
    "text2img": (
        "Describe the image by detailing the color, quantity, text, shape, "
        "size, texture, spatial relationships of the objects and background:"
    ),
    "text2video": (
        "Describe the video by detailing the color, quantity, visible text, "
        "shape, size, texture, spatial relationships and motion/camera "
        "movements of the objects and background:"
    ),
    "image2video": (
        "Describe the video by detailing the color, quantity, visible text, "
        "shape, size, texture, spatial relationships and motion/camera "
        "movements of the objects and background:"
    ),
    "img2img": (
        "Describe the key features of the input image (color, shape, size, "
        "texture, objects, background), then explain how the user’s text "
        "instruction should alter or modify the image. Generate a new image "
        "that meets the user’s requirements while maintaining consistency "
        "with the original input where appropriate."
    ),
    "video2video": (
        "Describe the key features of the input video (color, shape, size, "
        "texture, objects, background), then explain how the user’s text "
        "instruction should alter or modify the video. Generate a new video "
        "that meets the user’s requirements while maintaining consistency "
        "with the original input where appropriate."
    ),
    "img2text": (
        "View the image attentively and provide a suitable answer to the "
        "posed question."
    ),
    "video2text": (
        "View the video attentively and provide a suitable answer to the "
        "posed question."
    ),
}


def _lance_cfg_branch_names(norm: Mapping[str, Any]) -> List[str]:
    """Derive the official CFG rows from request scales and stored modalities."""
    params = _as_mapping(norm.get("diffusion_params"))
    cfg_text = float(params.get("cfg_text_scale", 1.0) or 1.0)
    cfg_vit = float(params.get("cfg_vit_scale", 1.0) or 1.0)
    codes = norm.get("lance_modality_codes")
    if isinstance(codes, torch.Tensor):
        has_vit = bool(codes.reshape(-1).eq(4).any().item())
    elif isinstance(codes, (list, tuple)):
        has_vit = any(int(value) == 4 for value in codes)
    else:
        has_vit = False
    names = ["cond"]
    if cfg_text > 1.0:
        names.append("text_uncond")
        if has_vit and cfg_vit > 1.0:
            names.append("text_vision_uncond")
    elif has_vit and cfg_vit > 1.0:
        raise ValueError("Lance cfg_vit_scale > 1 requires cfg_text_scale > 1")
    return names


def _task(request: Mapping[str, Any]) -> str:
    value = str(
        request.get("task")
        or request.get("mode")
        or _as_mapping(request.get("input_extra_infos")).get("task")
        or "text2img"
    ).lower()
    aliases = {
        "image": "text2img",
        "generate": "text2img",
        "img2img": "image_edit",
        "edit": "image_edit",
        "text2video": "t2v",
        "image2video": "i2v",
        "video2video": "video_edit",
        "chat": "understand",
    }
    return aliases.get(value, value)


def _encoder_source_task(request: Mapping[str, Any]) -> str:
    """Normalize the public task to the Lance ValidationDataset vocabulary."""
    aliases = {
        "image_edit": "img2img",
        "x2t_image": "img2text",
        "x2t_video": "video2text",
        "t2v": "text2video",
        "i2v": "image2video",
        "video_edit": "video2video",
    }
    supported = {
        "text2img", "img2img", "img2text", "text2video",
        "image2video", "video2video", "video2text",
    }
    for raw in (request.get("mode"), request.get("task")):
        candidate = aliases.get(str(raw or "").lower(), str(raw or "").lower())
        if candidate in supported:
            return candidate
    for message in request.get("messages") or []:
        content = message.get("content") if isinstance(message, Mapping) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, Mapping) and str(part.get("type", "")).startswith("video"):
                return "video2text"
    return "img2text"


def _compact_encoder_request(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the small request envelope consumed by Lance encoder tensorizers."""
    diffusion = _as_mapping(request.get("diffusion_params"))
    result: Dict[str, Any] = {
        "_normalized_task": _encoder_source_task(request),
        "prompt": str(
            request.get("prompt")
            or _text_from_messages(list(request.get("messages") or []))
            or ""
        ),
    }
    if request.get("system_prompt") is not None:
        result["system_prompt"] = request["system_prompt"]
    for key in (
        "height", "width", "video_height", "video_width", "num_frames",
        "resolution", "num_inference_steps", "steps", "timestep_shift",
        "seed", "cfg_text_scale", "cfg_vit_scale",
    ):
        value = request.get(key)
        if value is None:
            value = diffusion.get(key)
        if value is not None:
            result[key] = value
    return result


def _media_from_request(request: Mapping[str, Any]) -> List[Any]:
    media: List[Any] = []
    for message in request.get("messages") or []:
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            kind = str(part.get("type") or "")
            if kind not in {"image", "image_url", "video", "video_url"}:
                continue
            value = part.get(kind)
            if isinstance(value, Mapping):
                value = value.get("url")
            if value is None:
                value = part.get("url")
            if value is not None:
                media.append(value)
    for key in ("image_url", "video_url"):
        value = request.get(key)
        if value is not None and value not in media:
            media.append(value)
    return media


def _text_from_messages(messages: List[Dict[str, Any]]) -> str:
    pieces: List[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            pieces.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "text":
                    pieces.append(str(part.get("text") or ""))
    return "\n".join(piece for piece in pieces if piece)
