"""Serving backends for model-independent image-generation benchmarks."""

from __future__ import annotations

import base64
import json
import mimetypes
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
        validate_frames,
    )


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
    ttft_ms: float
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


class OmniFlowBackend:
    """Image-generation requests using OmniFlow's native streaming protocol."""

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

    def generate(
        self, *, url: str, request: GenerationRequest, output_path: Path
    ) -> GenerationResult:
        http_request = urllib.request.Request(
            url,
            data=json.dumps(self.payload(request), ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        first_wait_ms: float | None = None
        frames: list[dict[str, Any]] = []
        output_text_parts: list[str] = []
        with urllib.request.urlopen(
            http_request, timeout=request.timeout_s + 30
        ) as response:
            for line_number, raw in enumerate(response, start=1):
                line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
                if not line.strip():
                    continue
                frame = parse_frame(line, line_number=line_number)
                if frame["kind"] == "wait" and first_wait_ms is None:
                    first_wait_ms = (time.perf_counter() - started) * 1000
                data = frame.get("data")
                if frame["kind"] == "wait" and isinstance(data, dict):
                    output_text = data.get("output_text")
                    if isinstance(output_text, str):
                        output_text_parts.append(output_text)
                    elif isinstance(output_text, list) and all(
                        isinstance(part, str) for part in output_text
                    ):
                        output_text_parts.extend(output_text)
                frames.append(frame)

        elapsed_ms = (time.perf_counter() - started) * 1000
        validate_frames(frames)
        finish = next(frame for frame in frames if frame["kind"] == "finish")
        finish_data = finish.get("data")
        raw_path = _find_image_path(finish_data)
        if not raw_path:
            raise RuntimeError("generation finished without an image path")
        output_text = "".join(output_text_parts)
        if isinstance(finish_data, dict):
            full_output_text = finish_data.get("full_output_text")
            if isinstance(full_output_text, str) and full_output_text:
                output_text = full_output_text
            elif isinstance(full_output_text, list) and all(
                isinstance(part, str) for part in full_output_text
            ):
                output_text = "".join(full_output_text) or output_text
        source = Path(raw_path).expanduser().resolve(strict=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if source != output_path.resolve():
            shutil.copy2(source, output_path)
        media_bytes, width, height = _validate_image(output_path)
        return GenerationResult(
            e2e_ms=elapsed_ms,
            ttft_ms=first_wait_ms if first_wait_ms is not None else elapsed_ms,
            media_bytes=media_bytes,
            width=width,
            height=height,
            output_text=output_text,
        )


BACKENDS: dict[str, Backend] = {"omniflow": OmniFlowBackend()}


def get_backend(name: str) -> Backend:
    try:
        return BACKENDS[name]
    except KeyError as error:
        raise ValueError(f"unsupported image-generation backend: {name}") from error
