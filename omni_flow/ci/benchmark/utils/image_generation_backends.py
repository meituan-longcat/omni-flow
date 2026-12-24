"""Serving backends for model-independent image-generation benchmarks."""

from __future__ import annotations

import base64
import json
import mimetypes
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        parse_frame,
    )
    from omni_flow.examples.tools.openai_chat_client import discover_model, graph_envelope_to_chat, iter_native_frames
except ModuleNotFoundError:  # Direct execution from benchmark/.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
    )
    from omni_flow.examples.tools.openai_chat_client import discover_model, graph_envelope_to_chat, iter_native_frames  # type: ignore[no-redef]




@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    session_id: str
    height: int
    width: int
    steps: int
    guidance_scale: float
    seed: int
    timeout_s: float
    task: str = "generate"
    input_images: tuple[Path, ...] = ()


@dataclass(frozen=True)
class GenerationResult:
    e2e_ms: float
    ttft_ms: float | None
    media_bytes: int
    width: int
    height: int
    output_text: str = ""


class Backend(Protocol):
    def generate(
        self, *, url: str, request: GenerationRequest, output_path: Path
    ) -> GenerationResult: ...


def _image_data_url(path: Path) -> str:
    source = path.expanduser().resolve(strict=True)
    media_type = mimetypes.guess_type(source.name)[0] or "image/png"
    encoded = base64.b64encode(source.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _find_image_path(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in ("image_path", "image_b64", "image_file", "path"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            selected = _find_image_path(candidate)
            if selected:
                return selected
    elif isinstance(value, list):
        for candidate in value:
            selected = _find_image_path(candidate)
            if selected:
                return selected
    elif isinstance(value, str) and Path(value).suffix.casefold() in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }:
        return value
    return None


def _validate_image(path: Path) -> tuple[int, int, int]:
    from PIL import Image

    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"generated image is missing or empty: {path}")
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"generated image has invalid size: {width}x{height}")
    return path.stat().st_size, width, height


class OpenAIBackend:
    """Image-generation requests using OpenAI Chat Completions."""

    def __init__(self, model: str | None = None):
        self.model = model

    def bind(self, url: str, *, model: str | None = None) -> "OpenAIBackend":
        return OpenAIBackend(model or self.model or discover_model(url))

    @staticmethod
    def evaluate_native(row: dict, output_path: Path) -> GenerationResult:
        import base64
        from omni_flow.utils.client import batch as native_client
        frames = native_client.native_frames(row, output_path.parent)
        raw_path = next((_find_image_path(frame.get("data")) for frame in reversed(frames)
                         if _find_image_path(frame.get("data"))), None)
        if not raw_path:
            raise ValueError("generation finished without an image path")
        source = Path(raw_path).expanduser().resolve(strict=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if source != output_path.resolve():
            shutil.copy2(source, output_path)
        media_bytes, width, height = _validate_image(output_path)
        first = None
        for event in row["events"]:
            raw = base64.b64decode(event["data_base64"])
            if raw == b"[DONE]":
                continue
            value = json.loads(raw)
            for choice in value.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, list) and any(part.get("type") == "image_url" for part in content):
                    first = event["observed_ns"] if first is None else first
        text = frames[-1].get("data", {}).get("full_output_text", "")
        return GenerationResult(e2e_ms=(row["drained_ns"]-row["start_ns"])/1e6,
            ttft_ms=(first-row["start_ns"])/1e6 if first is not None else None,
            media_bytes=media_bytes, width=width, height=height, output_text=text)

    @staticmethod
    def payload(request: GenerationRequest) -> dict[str, Any]:
        content: str | list[dict[str, Any]] = request.prompt
        if request.input_images:
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": _image_data_url(path)},
                }
                for path in request.input_images
            ]
            content.append({"type": "text", "text": request.prompt})
        input_params = {
            "task": request.task,
            "persist_history": False,
            "messages": [{"role": "user", "content": content}],
            "bot_task": "image",
            "sampling_params": {"max_new_tokens": 1},
            "diffusion_params": {
                "height": request.height,
                "width": request.width,
                "num_inference_steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "seed": request.seed,
                "cfg_distilled": False,
            },
        }
        if request.task == "auto_split":
            input_params.update(
                {
                    "bot_task": "think_recaption",
                    "use_system_prompt": "en_unified",
                    "infer_align_image_size": True,
                    "sampling_params": {
                        "max_new_tokens": 2048,
                        "temperature": 0.0,
                    },
                }
            )
            input_params["diffusion_params"]["cfg_distilled"] = False
        return {
            "name": "send_request",
            "meta": {"session_id": request.session_id},
            "input_params": input_params,
            "timeout": request.timeout_s,
        }



BACKENDS: dict[str, Backend] = {"openai": OpenAIBackend()}


def get_backend(name: str) -> Backend:
    try:
        return BACKENDS[name]
    except KeyError as error:
        raise ValueError(f"unsupported image-generation backend: {name}") from error
