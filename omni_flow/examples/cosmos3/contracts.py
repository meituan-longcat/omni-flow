"""Dependency-free Cosmos3 HTTP request normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from omni_flow.compute_flow.diffusion_v2.world_model import (
    WorldModelMode,
    normalize_world_model_mode,
)


_ACTION_MODES = frozenset(
    {
        WorldModelMode.POLICY,
        WorldModelMode.INVERSE_DYNAMICS,
        WorldModelMode.FORWARD_DYNAMICS,
    }
)


def _request_defaults(
    mode: WorldModelMode, model_variant: str, action: Any
) -> dict[str, int | float]:
    """Resolve one authoritative set of serving defaults for each mode."""

    if mode in _ACTION_MODES:
        action_rows = len(action) if isinstance(action, (list, tuple)) else 0
        chunk = action_rows or 16
        return {
            "action_chunk_size": chunk,
            "num_frames": chunk + 1,
            "num_inference_steps": 30,
            "guidance_scale": 1.0,
            "flow_shift": 5.0,
        }
    return {
        # This example intentionally uses the compact 121-frame deployment
        # profile for both variants; the upstream Nano quality default is 189.
        "num_frames": 121,
        "num_inference_steps": 35,
        "guidance_scale": 5.0 if model_variant == "edge" else 6.0,
        "flow_shift": 3.0 if model_variant == "edge" else 10.0,
    }


def format_json_video_prompt(prompt: str, params: Mapping[str, Any]) -> str:
    """Inject actual generation metadata into a structured Cosmos3 prompt."""
    try:
        value = json.loads(prompt)
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt
    if not isinstance(value, dict):
        return prompt
    num_frames = int(params.get("num_frames", 121))
    fps = float(params.get("fps", 24.0))
    if num_frames > 1:
        value.update(
            {
                "duration": f"{int(num_frames / fps) if fps > 0 else 0}s",
                "fps": fps,
            }
        )
    else:
        value.pop("duration", None)
        value.pop("fps", None)
    value["resolution"] = {
        "H": int(params.get("height", 480)),
        "W": int(params.get("width", 832)),
    }
    return json.dumps(value)


def _prompt_from_messages(messages) -> str:
    parts = []
    for message in messages or ():
        content = message.get("content", "") if isinstance(message, Mapping) else ""
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, Mapping) and item.get("type") == "text"
            )
    return "\n".join(item for item in parts if item).strip()


def _media_from_messages(messages) -> Any:
    for message in reversed(messages or ()):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for media_type in ("video_url", "image_url"):
            for item in content:
                if not isinstance(item, Mapping) or item.get("type") != media_type:
                    continue
                node = item.get(media_type)
                value = node.get("url") if isinstance(node, Mapping) else None
                if value:
                    return value
    return None


@dataclass(frozen=True)
class Cosmos3Request:
    prompt: str
    mode: WorldModelMode
    condition_media: Any = None
    action: Any = None
    domain_name: str | None = None
    domain_id: int | None = None
    raw_action_dim: int | None = None
    action_chunk_size: int | None = None
    seed: int = 0
    num_frames: int = 121
    fps: float = 24.0
    height: int = 480
    width: int = 832
    num_inference_steps: int = 35
    guidance_scale: float = 5.0
    flow_shift: float = 3.0
    negative_prompt: str = ""
    use_system_prompt: bool = False
    model_variant: str = "edge"
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_graph_value(cls, value: Any) -> "Cosmos3Request":
        while isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, Mapping):
            raise TypeError("Cosmos3 input_request must be a JSON object")
        mode = normalize_world_model_mode(value.get("mode", value.get("action_mode")))
        prompt = str(
            value.get("prompt") or _prompt_from_messages(value.get("messages"))
        ).strip()
        if not prompt:
            raise ValueError("Cosmos3 request requires a non-empty prompt")
        media = value.get(
            "condition_media",
            value.get(
                "video",
                value.get(
                    "image",
                    value.get("image_url", _media_from_messages(value.get("messages"))),
                ),
            ),
        )
        action = value.get("action")
        if isinstance(action, str) and action.strip():
            action = json.loads(action)
        if mode.requires_visual_condition and media is None:
            raise ValueError(f"Cosmos3 {mode.value} requires image/video conditioning")
        if mode.requires_action and action is None:
            raise ValueError("Cosmos3 forward_dynamics requires an action chunk")
        variant = str(value.get("model_variant") or "edge").strip().lower()
        if variant not in {"edge", "nano"}:
            raise ValueError("Cosmos3 model_variant must be 'edge' or 'nano'")
        defaults = _request_defaults(mode, variant, action)
        chunk = value.get("action_chunk_size")
        if chunk is None:
            chunk = defaults.get("action_chunk_size")
        chunk = int(chunk) if chunk is not None else None
        if chunk is not None and chunk <= 0:
            raise ValueError("Cosmos3 action_chunk_size must be positive")
        raw_action_dim = value.get("raw_action_dim")
        raw_action_dim = int(raw_action_dim) if raw_action_dim is not None else None
        if raw_action_dim is not None and not 1 <= raw_action_dim <= 64:
            raise ValueError("Cosmos3 raw_action_dim must be in [1,64]")
        default_num_frames = (
            chunk + 1
            if mode in _ACTION_MODES and chunk is not None
            else defaults["num_frames"]
        )
        num_frames = int(value.get("num_frames", default_num_frames))
        if num_frames < 1 or (num_frames - 1) % 4:
            raise ValueError(
                "Cosmos3 num_frames must be 4k+1 (for example 1, 17, 61, "
                "121, or 189) so Wan VAE decoding returns the requested length"
            )
        if chunk is not None and num_frames not in (chunk, chunk + 1):
            raise ValueError(
                "Cosmos3 num_frames must equal action_chunk_size or action_chunk_size + 1"
            )
        height = int(value.get("height", 480))
        width = int(value.get("width", 832))
        if height < 16 or width < 16 or height % 16 or width % 16:
            raise ValueError(
                "Cosmos3 height and width must be positive multiples of 16"
            )
        num_inference_steps = int(
            value.get("num_inference_steps", defaults["num_inference_steps"])
        )
        guidance_scale = float(value.get("guidance_scale", defaults["guidance_scale"]))
        flow_shift = float(value.get("flow_shift", defaults["flow_shift"]))
        if num_inference_steps <= 0:
            raise ValueError("Cosmos3 num_inference_steps must be positive")
        if guidance_scale <= 0:
            raise ValueError("Cosmos3 guidance_scale must be positive")
        if flow_shift <= 0:
            raise ValueError("Cosmos3 flow_shift must be positive")
        known = {
            "prompt",
            "messages",
            "mode",
            "action_mode",
            "condition_media",
            "video",
            "image",
            "image_url",
            "action",
            "domain_name",
            "domain_id",
            "raw_action_dim",
            "action_chunk_size",
            "seed",
            "num_frames",
            "fps",
            "height",
            "width",
            "num_inference_steps",
            "guidance_scale",
            "flow_shift",
            "negative_prompt",
            "use_system_prompt",
            # Backward-compatible no-op: generator HTTP state is request-scoped.
            "step",
            "model_variant",
        }
        return cls(
            prompt=prompt,
            mode=mode,
            condition_media=media,
            action=action,
            domain_name=(
                str(value["domain_name"])
                if value.get("domain_name") is not None
                else None
            ),
            domain_id=(
                int(value["domain_id"]) if value.get("domain_id") is not None else None
            ),
            raw_action_dim=raw_action_dim,
            action_chunk_size=chunk,
            seed=int(value.get("seed", 0)),
            num_frames=num_frames,
            fps=float(value.get("fps", 24.0)),
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            flow_shift=flow_shift,
            negative_prompt=str(value.get("negative_prompt") or ""),
            use_system_prompt=bool(value.get("use_system_prompt", False)),
            model_variant=variant,
            extra={key: item for key, item in value.items() if key not in known},
        )

    def diffusion_params(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "seed": self.seed,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "height": self.height,
            "width": self.width,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "flow_shift": self.flow_shift,
            "negative_prompt": self.negative_prompt,
            "domain_name": self.domain_name,
            "domain_id": self.domain_id,
            "raw_action_dim": self.raw_action_dim,
            "action_chunk_size": self.action_chunk_size,
            "model_variant": self.model_variant,
            **dict(self.extra),
        }


__all__ = ["Cosmos3Request", "format_json_video_prompt"]
