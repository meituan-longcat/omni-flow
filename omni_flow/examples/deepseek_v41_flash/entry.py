"""DeepSeek-V4.1-Flash HTTP Entry derived from shared EntryImpl."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from omni_flow.compute_flow.entry import EntryImpl

DSV41_TOOL_PROTOCOL: Dict[str, Any] = {
    "kind": "attributed_tags",
    "block_start": "<｜DSML｜ calls>",
    "block_end": "</｜DSML｜ calls>",
    "invoke_tag": "｜DSML｜ invoke",
    "param_tag": "｜DSML｜ parameter",
    "block_leading_separator": "\n\n",
    "strip_string_values": False,
    "allow_bare_invoke": True,
    "allow_json_invoke_body": True,
}

DSV41_REASONING_EXIT_MARKERS = [
    "\n\n<｜DSML｜ calls>",
    "<｜DSML｜ calls>",
]


def resolve_thinking_enabled(payload: Any) -> bool:
    """Determine whether DeepSeek-V4.1-Flash starts the assistant turn in `<think>`."""
    if not isinstance(payload, dict):
        return True
    kwargs = payload.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        for key in ("thinking", "enable_thinking"):
            if key in kwargs and kwargs[key] is not None:
                return bool(kwargs[key])
        effort = kwargs.get("reasoning_effort")
    else:
        effort = None
    if effort is None:
        effort = payload.get("reasoning_effort")
    if isinstance(effort, str):
        normalized = effort.strip()
        if normalized in {"none", "minimal"}:
            return False
        if normalized in {"low", "medium", "high", "xhigh", "max"}:
            return True
    if "thinking" in payload and payload["thinking"] is not None:
        return bool(payload["thinking"])
    return True


class Entry(EntryImpl):
    """Derived Entry declaring DeepSeek-V4.1-Flash DSML and dynamic reasoning hooks."""

    GRAPH_RESULTS = {"send_request": {"decode_text": True}}
    OUTPUT_PROTOCOLS = {
        "send_request": {
            "kind": "tokens",
            "tools": True,
            "reasoning_tags": True,
            "dynamic_initial_in_reasoning": True,
            "reasoning_exit_markers": list(DSV41_REASONING_EXIT_MARKERS),
            "tool_protocol": dict(DSV41_TOOL_PROTOCOL),
        }
    }

    def resolve_media_layout_spec(self, modality: str = "image") -> Optional[Dict[str, Any]]:
        configured = super().resolve_media_layout_spec(modality)
        if configured is not None:
            return configured
        if modality != "image":
            return None
        model_root = self.resolve_model_root()
        if not model_root:
            return None
        cfg_path = Path(model_root) / "config.json"
        if not cfg_path.is_file():
            return None
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        from omni_flow.examples.deepseek_v41_flash.role_impl.vision_model import (
            DeepseekV41VisionParams,
        )
        params = DeepseekV41VisionParams.from_hf_config(raw_cfg)
        return {
            "family": "aspect_grid_with_newlines",
            "patch_size": int(params.vision_patch_size),
            "downsample_ratio": int(params.vision_downsample_ratio),
            "min_pixels": int(params.vision_min_pixels),
            "max_n_token": int(params.vision_max_n_token),
            "max_wh_ratio": (
                float(params.vision_max_wh_ratio)
                if params.vision_max_wh_ratio is not None
                else None
            ),
            "row_sep_tokens": 1,
            "boundary_tokens": 2,
            "apply_exif_orientation": False,
        }
