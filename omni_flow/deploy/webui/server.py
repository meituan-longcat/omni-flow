"""FastAPI + Gradio bridge for multi-backend OpenAI-compatible services.

Routes
------
GET  /                -> custom HTML/JS single-page UI
POST /api/chat        -> OpenAI Chat Completions proxy (same as /v1/chat/completions)
POST /api/interrupt   -> interrupt request routed by current model/session service binding
POST /api/upload      -> save uploaded file under uploads/, return its absolute path
GET  /api/health      -> reports backend reachability
GET  /gradio          -> optional Gradio fallback UI (text-only)

Default backend URL is read from env ``OMNI_BACKEND_URL`` (default ``http://127.0.0.1:8181``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import mimetypes
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple
from urllib.parse import quote, unquote, urlencode, urlparse

from .catalog import CatalogIssue, ModelDefinition, ServiceDefinition
from .catalog.entry_backend import EntryCatalogBackend

import aiohttp
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket
from fastapi.websockets import WebSocketDisconnect
from omni_flow.compute_flow.entry.stream_protocol import (
    StreamProtocolError,
    validate_frame,
)
from omni_flow.utils import logging
from omni_flow.utils.openai_shim import log_openai_request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles


logger = logging.getLogger(__name__)

BACKEND_URL = os.environ.get("OMNI_BACKEND_URL", "http://127.0.0.1:8181").rstrip("/")
MAX_ASR_UPLOAD_BYTES = max(
    1,
    int(
        os.environ.get(
            "OMNI_WEBUI_MAX_ASR_UPLOAD_BYTES", str(25 * 1024 * 1024)
        )
    ),
)

WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
UPLOAD_DIR = WEBUI_DIR / "uploads"
REPO_ROOT = WEBUI_DIR.parent.parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Function traces contain source paths and request identifiers.  Keep their
# filesystem surface deliberately smaller than the generic upload endpoint:
# callers select a trace id, never an arbitrary server-side path.
FUNCTION_TRACE_DIR = Path(
    os.environ.get("OMNI_WEBUI_FUNCTION_TRACE_DIR")
    or os.environ.get("OMNI_FLOW_FUNCTION_TRACE_DIR")
    or REPO_ROOT / "function_traces"
).resolve()
_FUNCTION_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")

catalog_backend = EntryCatalogBackend(
    backend_url=BACKEND_URL,
    timeout_seconds=float(os.environ.get("OMNI_WEBUI_ENTRY_TIMEOUT", "2.0")),
)

_DEFAULT_PROXY_ALLOWED_HOSTS = ["127.0.0.1", "localhost", "::1"]
_backend_host = (urlparse(BACKEND_URL).hostname or "").strip().lower()
if _backend_host:
    _DEFAULT_PROXY_ALLOWED_HOSTS.append(_backend_host)
_PROXY_ALLOWED_HOSTS = [
    item.strip().lower()
    for item in (
        os.environ.get("OMNI_WEBUI_PROXY_ALLOWED_HOSTS")
        or ",".join(_DEFAULT_PROXY_ALLOWED_HOSTS)
    ).split(",")
    if item.strip()
]

_ROUTE_FORBIDDEN_FIELDS = {
    "backend",
    "backend_id",
    "backend_url",
    "base_url",
    "project",
    "project_id",
    "service",
    "service_id",
    "service_url",
}
_ROUTE_FORBIDDEN_EXTRA_FIELDS = {
    "backend",
    "backend_id",
    "backend_url",
    "base_url",
    "project",
    "project_id",
    "service",
    "service_id",
    "service_url",
}

# Only these model controls cross the OpenAI/WebUI-to-graph boundary.  Graph
# selection is kept separate: ``graph_name`` is supplied by the selected
# model's trusted request defaults, consumed by this adapter, and never sent
# to a compute role as model input.
_GRAPH_INPUT_FIELDS = {
    "task",
    "mode",
    "height",
    "width",
    "video_height",
    "video_width",
    "num_inference_steps",
    "steps",
    "seed",
    "num_frames",
    "fps",
    "resolution",
    "guidance_scale",
    "negative_prompt",
    "flow_shift",
    "domain_name",
    "domain_id",
    "action",
    "action_chunk_size",
    "raw_action_dim",
    "model_variant",
    "cfg_text_scale",
    "cfg_img_scale",
    "cfg_vit_scale",
    "cfg_interval",
    "cfg_renorm_min",
    "cfg_renorm_type",
    "timestep_shift",
    "think",
}
_GRAPH_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")

_GRAPH_ARTIFACT_SUFFIXES = {
    ".gif": "image",
    ".jpeg": "image",
    ".jpg": "image",
    ".png": "image",
    ".webp": "image",
    ".m4v": "video",
    ".mov": "video",
    ".mp4": "video",
    ".webm": "video",
}


def _artifact_roots() -> tuple[Path, ...]:
    """Return explicit or conventional graph-output roots.

    A path is never exposed merely because a graph returned it: it must also
    live below one of these roots.  ``OMNI_WEBUI_ARTIFACT_ROOTS`` is a
    path-separator-delimited override/addition for deployments whose decoder
    writes outside the repository examples.
    """

    configured = [
        item.strip()
        for item in os.environ.get("OMNI_WEBUI_ARTIFACT_ROOTS", "").split(os.pathsep)
        if item.strip()
    ]
    decoder_root = os.environ.get("OMNI_FLOW_MOT_OUTPUT_DIR", "").strip()
    if decoder_root:
        configured.append(decoder_root)
    examples_root = REPO_ROOT / "omni_flow" / "examples"
    configured.extend(str(path) for path in examples_root.glob("*/output"))
    roots = {Path(value).expanduser().resolve() for value in configured}
    return tuple(sorted(roots, key=str))


_GRAPH_ARTIFACT_TTL_SECONDS = max(
    60, int(os.environ.get("OMNI_WEBUI_ARTIFACT_TTL_SECONDS", "3600"))
)
_GRAPH_ARTIFACT_MAX_ENTRIES = max(
    32, int(os.environ.get("OMNI_WEBUI_ARTIFACT_MAX_ENTRIES", "2048"))
)
# token -> (resolved path, expiry, model id, session id)
_GRAPH_ARTIFACTS: Dict[str, tuple[Path, float, str, str]] = {}
_GRAPH_ARTIFACTS_LOCK = threading.Lock()

_SESSION_SERVICE_BINDINGS: Dict[Tuple[str, str], Dict[str, Any]] = {}
_SESSION_BINDINGS_LOCK = asyncio.Lock()
_SESSION_BINDING_TTL_SECONDS = max(
    60,
    int(os.environ.get("OMNI_WEBUI_SESSION_STICKY_TTL_SECONDS", "1800")),
)
_SESSION_BINDING_MAX_ENTRIES = max(
    100,
    int(os.environ.get("OMNI_WEBUI_SESSION_MAX_BINDINGS", "10000")),
)
_CLIENT_NAMESPACE_HEADER = "x-omni-client-id"


class SessionOwnershipError(ValueError):
    """A WebUI client attempted to reuse another client's backend session."""

app = FastAPI(title="omni_flow webui")


@app.middleware("http")
async def disable_webui_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _is_proxy_target_allowed(target: str) -> bool:
    entry_url = getattr(catalog_backend, "entry_url", "")
    target_origin = urlparse(target)
    entry_origin = urlparse(entry_url)
    if (entry_origin.scheme, entry_origin.netloc) == (
        target_origin.scheme,
        target_origin.netloc,
    ):
        return True
    if _PROXY_ALLOWED_HOSTS == ["*"]:
        return True
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    return host in _PROXY_ALLOWED_HOSTS


def _openai_error_payload(
    message: str,
    *,
    error_type: str,
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
        }
    }
    if code:
        payload["error"]["code"] = code
    if param:
        payload["error"]["param"] = param
    return payload


def _openai_error_response(
    message: str,
    *,
    status_code: int,
    error_type: str,
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> JSONResponse:
    return JSONResponse(
        _openai_error_payload(message, error_type=error_type, code=code, param=param),
        status_code=status_code,
    )


def _openai_error_sse(
    message: str,
    *,
    error_type: str,
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> bytes:
    payload = _openai_error_payload(
        message, error_type=error_type, code=code, param=param
    )
    return (
        "data: " + json.dumps(payload, ensure_ascii=False) + "\n\ndata: [DONE]\n\n"
    ).encode("utf-8")


def _extract_session_id(payload: Dict[str, Any]) -> str:
    for key in ("session_id", "conversation_id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        for key in ("session_id", "conversation_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    extra_body = payload.get("extra_body")
    if isinstance(extra_body, dict):
        for key in ("session_id", "conversation_id"):
            value = extra_body.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        metadata = extra_body.get("metadata")
        if isinstance(metadata, dict):
            for key in ("session_id", "conversation_id"):
                value = metadata.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return ""


def _check_forbidden_route_fields(payload: Dict[str, Any]) -> Optional[str]:
    for key in _ROUTE_FORBIDDEN_FIELDS:
        if key in payload:
            return key

    extra_body = payload.get("extra_body")
    if isinstance(extra_body, dict):
        for key in _ROUTE_FORBIDDEN_EXTRA_FIELDS:
            if key in extra_body:
                return f"extra_body.{key}"
    return None


def _merge_extra_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(payload)
    extra_body = merged.pop("extra_body", None)
    if isinstance(extra_body, dict):
        expanded = dict(extra_body)
        expanded.update(merged)
        return expanded
    return merged


def _client_namespace(request: Request) -> str:
    """Return an explicit client namespace without relying on unstable IP data."""
    return str(request.headers.get(_CLIENT_NAMESPACE_HEADER) or "").strip()[:128]


def _session_binding_key(session_id: str, client_namespace: str) -> Tuple[str, str]:
    return ((client_namespace or "").strip(), (session_id or "").strip())


def _prune_session_bindings_unlocked(now: float) -> None:
    threshold = now - _SESSION_BINDING_TTL_SECONDS
    expired = [
        key
        for key, value in _SESSION_SERVICE_BINDINGS.items()
        if value.get("updated_at", 0.0) < threshold
    ]
    for key in expired:
        _SESSION_SERVICE_BINDINGS.pop(key, None)
    overflow = len(_SESSION_SERVICE_BINDINGS) - _SESSION_BINDING_MAX_ENTRIES
    if overflow > 0:
        oldest = sorted(
            _SESSION_SERVICE_BINDINGS,
            key=lambda key: _SESSION_SERVICE_BINDINGS[key].get("updated_at", 0.0),
        )
        for key in oldest[:overflow]:
            _SESSION_SERVICE_BINDINGS.pop(key, None)


async def _bind_session_service(
    session_id: str, model_id: str, service_id: str, client_namespace: str = ""
) -> None:
    key = _session_binding_key(session_id, client_namespace)
    if not key[1]:
        return
    async with _SESSION_BINDINGS_LOCK:
        now = time.time()
        _prune_session_bindings_unlocked(now)
        conflicting_owner = next(
            (
                owner
                for owner, bound_session_id in _SESSION_SERVICE_BINDINGS
                if bound_session_id == key[1] and owner != key[0]
            ),
            None,
        )
        if conflicting_owner is not None:
            raise SessionOwnershipError(
                "session_id is already owned by another WebUI client"
            )
        _SESSION_SERVICE_BINDINGS[key] = {
            "service_id": service_id,
            "model_id": model_id,
            "updated_at": now,
        }
        _prune_session_bindings_unlocked(now)


async def _get_bound_service_id(session_id: str, client_namespace: str = "") -> str:
    key = _session_binding_key(session_id, client_namespace)
    if not key[1]:
        return ""
    async with _SESSION_BINDINGS_LOCK:
        _prune_session_bindings_unlocked(time.time())
        binding = _SESSION_SERVICE_BINDINGS.get(key)
        if not binding:
            return ""
        return str(binding.get("service_id") or "").strip()


def _apply_request_defaults(
    payload: Dict[str, Any],
    *,
    service: ServiceDefinition,
    model: ModelDefinition,
) -> Dict[str, Any]:
    merged = dict(payload)
    for defaults in (service.request_defaults, model.request_defaults):
        if not isinstance(defaults, dict):
            continue
        for key, value in defaults.items():
            merged.setdefault(key, value)
    return merged


def _is_asr_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "asr_ndjson"


def _is_tts_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "tts_audio"


def _is_graph_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "graph_ndjson"


def _is_vla_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "vla_ndjson"


def _is_graph_route(service: ServiceDefinition) -> bool:
    return _is_graph_service(service) or _is_vla_service(service)


def _is_realtime_only_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "realtime_only"


def _build_graph_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Translate one OpenAI chat request to EntryImpl's graph envelope."""

    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")
    session_id = _extract_session_id(payload) or uuid.uuid4().hex
    messages = _prepare_graph_messages(
        messages,
        model_id=str(payload.get("model") or "").strip(),
        session_id=session_id,
    )

    sampling_params = payload.get("sampling_params")
    sampling_params = dict(sampling_params) if isinstance(sampling_params, dict) else {}
    aliases = {
        "max_tokens": "max_new_tokens",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "repetition_penalty": "repetition_penalty",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
    }
    for source, target in aliases.items():
        value = payload.get(source)
        if value is not None and target not in sampling_params:
            sampling_params[target] = value

    input_request: Dict[str, Any] = {
        "messages": messages,
        "sampling_params": sampling_params,
        "input_extra_infos": (
            dict(payload["input_extra_infos"])
            if isinstance(payload.get("input_extra_infos"), dict)
            else {}
        ),
    }
    for key in ("raw_text", "step"):
        if key in payload:
            input_request[key] = payload[key]
    for key in _GRAPH_INPUT_FIELDS:
        if key in payload:
            input_request[key] = payload[key]
    action = input_request.get("action")
    if isinstance(action, str) and action.strip():
        try:
            input_request["action"] = json.loads(action)
        except json.JSONDecodeError as exc:
            raise ValueError(f"action must be a JSON [T,D] array: {exc}") from exc

    # Nested diffusion controls are useful for existing graph models, but do
    # not turn this adapter into an arbitrary payload tunnel.  Apply the same
    # fixed allow-list used for top-level controls.
    diffusion_params = payload.get("diffusion_params")
    if isinstance(diffusion_params, dict):
        allowed_diffusion_params = {
            key: value
            for key, value in diffusion_params.items()
            if key in _GRAPH_INPUT_FIELDS
        }
        if allowed_diffusion_params:
            input_request["diffusion_params"] = allowed_diffusion_params

    graph_name = str(payload.get("graph_name") or "send_request").strip()
    if not _GRAPH_NAME_RE.fullmatch(graph_name):
        raise ValueError("graph_name must be a valid graph call name")

    request_body: Dict[str, Any] = {
        "name": graph_name,
        "meta": {"session_id": session_id},
        "input_params": {"input_request": input_request},
    }
    if payload.get("timeout") is not None:
        request_body["timeout"] = payload["timeout"]
    return request_body


def _parse_vla_state(value: Any, *, expected_dim: int) -> list[float]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"state must be a JSON array or numeric list: {exc}"
                ) from exc
        else:
            value = [part for part in re.split(r"[\s,]+", stripped) if part]
    if not isinstance(value, (list, tuple)):
        raise ValueError("state must be an array or comma/space-separated numeric list")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("state must contain only numbers")
    try:
        state = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError("state must contain only numbers") from exc
    if any(not math.isfinite(item) for item in state):
        raise ValueError("state must contain only finite numbers")
    if len(state) != expected_dim:
        raise ValueError(f"state must contain exactly {expected_dim} values")
    return state


def _latest_vla_observation(messages: Any) -> tuple[str, list[str]]:
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            task = content.strip()
            images: list[str] = []
        elif isinstance(content, list):
            task_parts: list[str] = []
            images = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text" and str(part.get("text") or "").strip():
                    task_parts.append(str(part["text"]).strip())
                if part.get("type") == "image_url":
                    image = part.get("image_url")
                    url = (
                        str(image.get("url") or "").strip()
                        if isinstance(image, dict)
                        else ""
                    )
                    if url:
                        images.append(url)
            task = "\n".join(task_parts)
        else:
            continue
        if not task:
            raise ValueError("VLA request requires a task in the latest user message")
        return task, images
    raise ValueError("VLA request requires a latest user message")


def _build_vla_request(
    payload: Dict[str, Any], model: ModelDefinition
) -> Dict[str, Any]:
    """Translate the WebUI form into the canonical one-observation VLA ABI."""

    task, image_urls = _latest_vla_observation(payload.get("messages"))
    config = model.extra.get("vla")
    if not isinstance(config, dict):
        raise ValueError("selected model has no VLA WebUI contract")
    camera_names = config.get("camera_names")
    if (
        not isinstance(camera_names, list)
        or not camera_names
        or any(not isinstance(name, str) or not name.strip() for name in camera_names)
    ):
        raise ValueError("VLA WebUI contract has invalid camera_names")
    camera_names = [name.strip() for name in camera_names]
    if len(image_urls) != len(camera_names):
        raise ValueError(
            f"{model.model_id} requires {len(camera_names)} images in this order: "
            + ", ".join(camera_names)
        )
    state_dim = int(config.get("state_dim") or 0)
    if state_dim <= 0:
        raise ValueError("VLA WebUI contract has invalid state_dim")
    state = _parse_vla_state(payload.get("state"), expected_dim=state_dim)
    input_request: Dict[str, Any] = {
        "model": model.model_id,
        "observation": {
            "task": task,
            "state": state,
            "images": dict(zip(camera_names, image_urls)),
        },
    }
    for key in ("unnorm_key", "seed", "reset"):
        value = payload.get(key)
        if value is not None and value != "":
            input_request[key] = value
    inference = payload.get("inference")
    if isinstance(inference, dict) and inference:
        input_request["inference"] = dict(inference)
    graph_name = str(payload.get("graph_name") or "predict_action").strip()
    if graph_name != "predict_action":
        raise ValueError("VLA WebUI supports only the predict_action graph call")
    request_body: Dict[str, Any] = {
        "name": graph_name,
        "meta": {"session_id": _extract_session_id(payload) or uuid.uuid4().hex},
        "input_params": {"input_request": input_request},
    }
    if payload.get("timeout") is not None:
        request_body["timeout"] = payload["timeout"]
    return request_body


def _extract_tts_text(messages: Any) -> str:
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(part.get("text") or "").strip()
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            text = "\n".join(part for part in parts if part)
            if text:
                return text
    raise ValueError("TTS request requires text in the latest user message")


def _build_tts_request(
    payload: Dict[str, Any], *, stream: bool = False
) -> Dict[str, Any]:
    request_body: Dict[str, Any] = {
        "input": _extract_tts_text(payload.get("messages")),
        "stream": stream,
        "response_format": "pcm" if stream else "wav",
    }
    if stream:
        # Raw PCM can be forwarded as soon as it is decoded.  WAV needs a
        # completed payload because its header contains the final data length.
        request_body["stream_format"] = "audio"
    direct_fields = (
        "model",
        "model_family",
        "voice",
        "language",
        "task_type",
        "instructions",
        "x_vector_only_mode",
        "speed",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "seed",
        "initial_codec_chunk_frames",
        "split_granularity",
        "max_segment_chars",
    )
    for field in direct_fields:
        value = payload.get(field)
        if value is not None and value != "":
            request_body[field] = value
    if "max_new_tokens" not in request_body and payload.get("max_tokens") is not None:
        request_body["max_new_tokens"] = payload["max_tokens"]
    session_id = _extract_session_id(payload)
    if session_id:
        request_body["session_id"] = session_id
    return request_body


def _openai_audio_chunk(
    model_id: str,
    audio: bytes,
    *,
    finish: bool = False,
    mime_type: str = "audio/wav",
    sample_rate: Optional[int] = None,
    channels: int = 1,
    bit_depth: int = 16,
) -> bytes:
    delta: Dict[str, Any] = {}
    if not finish:
        audio_delta: Dict[str, Any] = {
            "data": base64.b64encode(audio).decode("ascii"),
            "mime_type": mime_type,
        }
        if mime_type == "audio/pcm":
            audio_delta.update(
                {
                    "format": "pcm_s16le",
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "bit_depth": bit_depth,
                }
            )
        delta["audio"] = audio_delta
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": "stop" if finish else None,
            }
        ],
    }
    return ("data: " + json.dumps(payload) + "\n\n").encode("utf-8")


async def _request_tts_audio(
    target_url: str, payload: Dict[str, Any]
) -> Tuple[int, bytes, str]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    request_body = _build_tts_request(payload)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=request_body) as resp:
            return (
                resp.status,
                await resp.read(),
                resp.content_type or "application/octet-stream",
            )


async def _stream_tts_completion(
    target_url: str, payload: Dict[str, Any], model_id: str
) -> AsyncIterator[bytes]:
    """Forward native TTS PCM chunks as OpenAI-compatible audio SSE deltas."""
    try:
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
        request_body = _build_tts_request(payload, stream=True)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=request_body) as resp:
                if resp.status != 200:
                    error = await resp.read()
                    yield _openai_error_sse(
                        f"TTS backend status={resp.status}: {error.decode(errors='replace')}",
                        error_type="backend_error",
                        code="backend_error",
                    )
                    return
                content_type = resp.content_type or "application/octet-stream"
                if content_type != "audio/pcm":
                    yield _openai_error_sse(
                        f"TTS backend returned unexpected content type {content_type}",
                        error_type="backend_error",
                        code="invalid_backend_response",
                    )
                    return
                try:
                    sample_rate = int(resp.headers.get("X-Sample-Rate", "24000"))
                    channels = int(resp.headers.get("X-Channels", "1"))
                    bit_depth = int(resp.headers.get("X-Bit-Depth", "16"))
                except ValueError:
                    yield _openai_error_sse(
                        "TTS backend returned invalid PCM format headers",
                        error_type="backend_error",
                        code="invalid_backend_response",
                    )
                    return
                if sample_rate <= 0 or channels != 1 or bit_depth != 16:
                    yield _openai_error_sse(
                        "WebUI supports only mono signed 16-bit PCM TTS streams",
                        error_type="backend_error",
                        code="unsupported_audio_format",
                    )
                    return
                async for audio in resp.content.iter_chunked(8192):
                    if audio:
                        yield _openai_audio_chunk(
                            model_id,
                            audio,
                            mime_type="audio/pcm",
                            sample_rate=sample_rate,
                            channels=channels,
                            bit_depth=bit_depth,
                        )
        yield _openai_audio_chunk(model_id, b"", finish=True)
        yield b"data: [DONE]\n\n"
    except ValueError as exc:
        yield _openai_error_sse(
            str(exc), error_type="invalid_request_error", code="invalid_tts_request"
        )
    except aiohttp.ClientError as exc:
        yield _openai_error_sse(
            f"TTS backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


def _build_asr_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")

    has_audio = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "audio_url":
                continue
            audio_url = part.get("audio_url")
            if isinstance(audio_url, dict) and str(audio_url.get("url") or "").strip():
                has_audio = True
                break
    if not has_audio:
        raise ValueError("ASR request requires at least one audio_url input")

    sampling_params = payload.get("sampling_params")
    if not isinstance(sampling_params, dict):
        sampling_params = {}
    else:
        sampling_params = dict(sampling_params)
    if "max_tokens" in payload and "max_new_tokens" not in sampling_params:
        sampling_params["max_new_tokens"] = payload["max_tokens"]

    input_request: Dict[str, Any] = {
        "messages": messages,
        "sampling_params": sampling_params,
        "input_extra_infos": (
            dict(payload["input_extra_infos"])
            if isinstance(payload.get("input_extra_infos"), dict)
            else {}
        ),
    }
    for key in ("language", "task"):
        value = payload.get(key)
        if value is not None and value != "":
            input_request[key] = value

    request_body: Dict[str, Any] = {
        "name": "send_request",
        "meta": {"session_id": _extract_session_id(payload) or uuid.uuid4().hex},
        "input_params": {"input_request": input_request},
    }
    timeout = payload.get("timeout")
    if timeout is not None:
        request_body["timeout"] = timeout
    return request_body


def _ndjson_output_text(chunk: Dict[str, Any], emitted_text: str) -> str:
    data = chunk.get("data")
    if not isinstance(data, dict):
        return ""
    if chunk.get("kind") == "wait":
        return str(data.get("output_text") or "")
    if chunk.get("kind") != "finish":
        return ""
    full_text = str(data.get("full_output_text") or "")
    if not emitted_text:
        return full_text
    if full_text.startswith(emitted_text):
        return full_text[len(emitted_text) :]
    return ""


def _ndjson_output_action(chunk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Decode one canonical VLA result without converting it to display text."""

    if chunk.get("kind") != "wait":
        return None
    data = chunk.get("data")
    if not isinstance(data, dict) or "action_response" not in data:
        return None
    value = data["action_response"]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise StreamProtocolError(
                f"action_response is not valid JSON: {exc}"
            ) from exc
    if not isinstance(value, dict):
        raise StreamProtocolError("action_response must be an object")
    actions = value.get("actions")
    if not isinstance(actions, list) or not actions:
        raise StreamProtocolError(
            "action_response.actions must be a non-empty [H,D] array"
        )
    rows: list[list[float]] = []
    action_dim: Optional[int] = None
    for row in actions:
        if not isinstance(row, list) or not row:
            raise StreamProtocolError(
                "action_response.actions must be a rectangular [H,D] array"
            )
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float)) for item in row
        ):
            raise StreamProtocolError(
                "action_response.actions must contain only numbers"
            )
        numbers = [float(item) for item in row]
        if any(not math.isfinite(item) for item in numbers):
            raise StreamProtocolError(
                "action_response.actions must contain only finite numbers"
            )
        action_dim = len(numbers) if action_dim is None else action_dim
        if len(numbers) != action_dim:
            raise StreamProtocolError(
                "action_response.actions must be a rectangular [H,D] array"
            )
        rows.append(numbers)
    declared_horizon = value.get("action_horizon", len(rows))
    declared_dim = value.get("action_dim", action_dim)
    if (
        isinstance(declared_horizon, bool)
        or not isinstance(declared_horizon, int)
        or isinstance(declared_dim, bool)
        or not isinstance(declared_dim, int)
    ):
        raise StreamProtocolError(
            "action_response shape metadata must contain integer dimensions"
        )
    if declared_horizon != len(rows) or declared_dim != action_dim:
        raise StreamProtocolError(
            "action_response shape metadata does not match actions"
        )
    metadata = value.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise StreamProtocolError("action_response.metadata must be an object")
    normalized = value.get("normalized", False)
    if not isinstance(normalized, bool):
        raise StreamProtocolError("action_response.normalized must be a boolean")
    return {
        "actions": rows,
        "model": str(value.get("model") or ""),
        "action_horizon": len(rows),
        "action_dim": action_dim,
        "normalized": normalized,
        "metadata": metadata,
    }


def _path_within_artifact_root(path: Path) -> bool:
    # Resolve lazily so a launcher or embedding process may configure an
    # artifact root after importing this module but before serving a result.
    return any(path.is_relative_to(root) for root in _artifact_roots())


def _prune_graph_artifacts(now: float) -> None:
    expired = [
        token
        for token, (
            _path,
            expires_at,
            _model_id,
            _session_id,
        ) in _GRAPH_ARTIFACTS.items()
        if expires_at <= now
    ]
    for token in expired:
        _GRAPH_ARTIFACTS.pop(token, None)
    overflow = len(_GRAPH_ARTIFACTS) - _GRAPH_ARTIFACT_MAX_ENTRIES
    if overflow > 0:
        oldest = sorted(
            _GRAPH_ARTIFACTS,
            key=lambda token: _GRAPH_ARTIFACTS[token][1],
        )[:overflow]
        for token in oldest:
            _GRAPH_ARTIFACTS.pop(token, None)


def _register_graph_artifact(
    raw_path: Any, *, model_id: str, session_id: str
) -> Optional[Dict[str, Any]]:
    """Register one graph-produced media path and return an OpenAI part.

    Returning an arbitrary path in graph NDJSON is insufficient: the resolved
    file must exist, have a supported media suffix, and be contained by a
    configured artifact root.  The browser receives only an opaque, expiring
    token rather than the filesystem path.
    """

    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    value = raw_path.strip()
    if value.startswith("file://"):
        parsed = urlparse(value)
        if parsed.netloc not in {"", "localhost"}:
            return None
        value = unquote(parsed.path)
    elif "://" in value:
        # Remote and data URLs were not produced by the local decoder and do
        # not need (or receive) filesystem proxy privileges.
        return None
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    media_kind = _GRAPH_ARTIFACT_SUFFIXES.get(path.suffix.lower())
    if not media_kind or not path.is_file() or not _path_within_artifact_root(path):
        return None

    now = time.time()
    token = uuid.uuid4().hex
    with _GRAPH_ARTIFACTS_LOCK:
        _prune_graph_artifacts(now)
        _GRAPH_ARTIFACTS[token] = (
            path,
            now + _GRAPH_ARTIFACT_TTL_SECONDS,
            model_id,
            session_id,
        )
    encoded_name = quote(path.name, safe="")
    url = f"/api/artifacts/{token}/{encoded_name}"
    return {
        "type": f"{media_kind}_url",
        f"{media_kind}_url": {"url": url},
        "omni_artifact_id": token,
    }


def _resolve_graph_artifact_ref(
    token: str, *, media_kind: str, model_id: str, session_id: str
) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("invalid graph artifact reference")
    now = time.time()
    with _GRAPH_ARTIFACTS_LOCK:
        _prune_graph_artifacts(now)
        record = _GRAPH_ARTIFACTS.get(token)
    if record is None:
        raise ValueError("graph artifact reference is missing or expired")
    path, expires_at, bound_model_id, bound_session_id = record
    expected_kind = _GRAPH_ARTIFACT_SUFFIXES.get(path.suffix.lower())
    try:
        current = path.resolve(strict=True)
    except (OSError, RuntimeError):
        current = None
    if (
        expires_at <= now
        or expected_kind != media_kind
        or bound_model_id != model_id
        or bound_session_id != session_id
        or not path.is_file()
        or current != path
        or not _path_within_artifact_root(path)
    ):
        raise ValueError(
            "graph artifact reference does not belong to this model/session"
        )
    # BAGEL's common image loader accepts either a path or file URI, but
    # Lance passes this value directly to PIL/decord.  Both Lance loaders need
    # a normal filesystem path, so keep the validated absolute path here.
    return str(path)


def _prepare_graph_messages(
    messages: list[Any], *, model_id: str, session_id: str
) -> list[Any]:
    """Resolve opaque chained-media references for the selected route."""

    prepared: list[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            prepared.append(message)
            continue
        row = dict(message)
        content = row.get("content")
        if not isinstance(content, list):
            prepared.append(row)
            continue
        prepared_content = []
        for raw_part in content:
            if not isinstance(raw_part, dict):
                prepared_content.append(raw_part)
                continue
            part = dict(raw_part)
            artifact_id = str(part.pop("omni_artifact_id", "") or "").strip()
            if artifact_id:
                part_type = str(part.get("type") or "")
                if part_type not in {"image_url", "video_url"}:
                    raise ValueError(
                        "graph artifact references are only valid for image/video parts"
                    )
                media_kind = part_type.removesuffix("_url")
                node = part.get(part_type)
                node = dict(node) if isinstance(node, dict) else {}
                node["url"] = _resolve_graph_artifact_ref(
                    artifact_id,
                    media_kind=media_kind,
                    model_id=model_id,
                    session_id=session_id,
                )
                part[part_type] = node
            prepared_content.append(part)
        row["content"] = prepared_content
        prepared.append(row)
    return prepared


def _response_artifact_paths(value: Any) -> list[str]:
    """Extract decoder paths from the deliberately narrow response schema."""

    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in {"{", "["}:
            try:
                return _response_artifact_paths(json.loads(stripped))
            except json.JSONDecodeError:
                pass
        return [stripped] if stripped else []
    if isinstance(value, (list, tuple)):
        paths: list[str] = []
        for item in value:
            paths.extend(_response_artifact_paths(item))
        return paths
    if isinstance(value, dict):
        paths = []
        for key in (
            "path",
            "output_path",
            "image_path",
            "video_path",
            "image_url",
            "video_url",
        ):
            if key in value:
                paths.extend(_response_artifact_paths(value[key]))
        return paths
    return []


def _ndjson_output_media(
    chunk: Dict[str, Any], *, model_id: str, session_id: str
) -> list[Dict[str, Any]]:
    if chunk.get("kind") != "wait":
        return []
    data = chunk.get("data")
    if not isinstance(data, dict):
        return []
    parts = []
    seen = set()
    # Older image/video graphs wrap decoder results in response_json, while
    # explicit world-model graphs expose their typed wait output directly.
    for key in ("response_json", "image_response", "video_response"):
        if key not in data:
            continue
        for path in _response_artifact_paths(data[key]):
            if path in seen:
                continue
            seen.add(path)
            part = _register_graph_artifact(
                path, model_id=model_id, session_id=session_id
            )
            if part is not None:
                parts.append(part)
    return parts


async def _iter_ndjson_lines(content: Any) -> AsyncIterator[bytes]:
    """Read NDJSON records without aiohttp's per-line size limit.

    ``StreamReader.__aiter__`` delegates to ``readline()`` and rejects a line
    once it exceeds the reader high-water mark (normally 64 KiB). Graph audio
    frames can legitimately be much larger because Entry serializes normalized
    PCM as a JSON array. Reading transport chunks and splitting them locally
    preserves streaming while allowing those records through.
    """

    pending = bytearray()
    async for block in content.iter_any():
        if not block:
            continue
        pending.extend(block)
        while True:
            newline = pending.find(b"\n")
            if newline < 0:
                break
            line = bytes(pending[:newline]).strip()
            del pending[: newline + 1]
            if line:
                yield line
    line = bytes(pending).strip()
    if line:
        yield line


def _ndjson_output_audio(chunk: Dict[str, Any]) -> Optional[Tuple[bytes, int]]:
    """Convert one graph wait frame's normalized PCM into mono s16le."""

    if chunk.get("kind") != "wait":
        return None
    data = chunk.get("data")
    if not isinstance(data, dict):
        return None
    audio = data.get("audio")
    if isinstance(audio, dict) and audio.get("data") is not None:
        fmt = str(audio.get("format") or "pcm_s16le")
        if fmt != "pcm_s16le":
            raise ValueError(f"unsupported graph audio format {fmt!r}")
        sample_rate = int(audio.get("sample_rate") or data.get("sample_rate") or 24000)
        if sample_rate <= 0:
            raise ValueError("graph audio sample_rate must be positive")
        try:
            pcm = base64.b64decode(str(audio["data"]), validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("graph audio data must be valid base64 PCM") from exc
        return pcm, sample_rate
    if data.get("audio_parts") is None:
        return None
    sample_rate = int(data.get("sample_rate") or 24000)
    if sample_rate <= 0:
        raise ValueError("graph audio sample_rate must be positive")
    parts = data["audio_parts"]
    # Entry's JSON adapter turns a single tensor into one flat sample list.
    # Keep nested lists working for graph implementations that return several
    # PCM parts in one wait frame.
    if isinstance(parts, (list, tuple)) and (
        not parts or isinstance(parts[0], (int, float))
    ):
        parts = [parts]
    elif not isinstance(parts, (list, tuple)):
        parts = [parts]
    output = []
    for part in parts:
        samples = np.asarray(part, dtype=np.float32).reshape(-1)
        output.append((np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return b"".join(output), sample_rate


# Compatibility name retained for the ASR adapter tests and external imports.
_asr_output_text = _ndjson_output_text


def _openai_text_chunk(model_id: str, text: str, *, finish: bool = False) -> bytes:
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {} if finish else {"content": text},
                "finish_reason": "stop" if finish else None,
            }
        ],
    }
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")


def _openai_media_chunk(model_id: str, part: Dict[str, Any]) -> bytes:
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {"content": [part]},
                "finish_reason": None,
            }
        ],
    }
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")


def _openai_action_chunk(model_id: str, action: Dict[str, Any]) -> bytes:
    return _openai_media_chunk(
        model_id,
        {"type": "action", "action": action},
    )


async def _stream_asr_completion(
    target_url: str,
    payload: Dict[str, Any],
    model_id: str,
) -> AsyncIterator[bytes]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    emitted_text = ""
    try:
        request_body = _build_asr_request(payload)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=request_body) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    yield _openai_error_sse(
                        f"ASR backend status={resp.status}: {body}",
                        error_type="backend_error",
                        code="backend_error",
                    )
                    return
                async for raw_line in resp.content:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        yield _openai_error_sse(
                            f"invalid ASR NDJSON chunk: {exc}",
                            error_type="backend_error",
                            code="invalid_backend_response",
                        )
                        return
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("kind") == "error":
                        yield _openai_error_sse(
                            str(chunk.get("data") or "ASR request failed"),
                            error_type="backend_error",
                            code="backend_error",
                        )
                        return
                    text_delta = _ndjson_output_text(chunk, emitted_text)
                    if text_delta:
                        emitted_text += text_delta
                        yield _openai_text_chunk(model_id, text_delta)
        yield _openai_text_chunk(model_id, "", finish=True)
        yield b"data: [DONE]\n\n"
    except ValueError as exc:
        yield _openai_error_sse(
            str(exc), error_type="invalid_request_error", code="invalid_asr_request"
        )
    except aiohttp.ClientError as exc:
        yield _openai_error_sse(
            f"ASR backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _request_asr_completion(
    target_url: str,
    payload: Dict[str, Any],
    model_id: str,
) -> Tuple[int, Dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    emitted_text = ""
    request_body = _build_asr_request(payload)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=request_body) as resp:
            if resp.status != 200:
                return resp.status, _openai_error_payload(
                    f"ASR backend status={resp.status}: {await resp.text()}",
                    error_type="backend_error",
                    code="backend_error",
                )
            async for raw_line in resp.content:
                line = raw_line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if isinstance(chunk, dict):
                    if chunk.get("kind") == "error":
                        return 502, _openai_error_payload(
                            str(chunk.get("data") or "ASR request failed"),
                            error_type="backend_error",
                            code="backend_error",
                        )
                    emitted_text += _ndjson_output_text(chunk, emitted_text)
    return 200, {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": emitted_text},
                "finish_reason": "stop",
            }
        ],
    }


async def _stream_graph_completion(
    target_url: str,
    payload: Dict[str, Any],
    model_id: str,
) -> AsyncIterator[bytes]:
    """Translate Entry graph NDJSON into OpenAI-compatible text/audio SSE."""

    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    emitted_text = ""
    emitted_action = False
    try:
        request_body = _build_graph_request(payload)
        session_id = str(request_body["meta"]["session_id"])
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=request_body) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    yield _openai_error_sse(
                        f"graph backend status={resp.status}: {body}",
                        error_type="backend_error",
                        code="backend_error",
                    )
                    return
                async for raw_line in _iter_ndjson_lines(resp.content):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        yield _openai_error_sse(
                            f"invalid graph NDJSON chunk: {exc}",
                            error_type="backend_error",
                            code="invalid_backend_response",
                        )
                        return
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("kind") == "error":
                        yield _openai_error_sse(
                            str(chunk.get("data") or "graph request failed"),
                            error_type="backend_error",
                            code="backend_error",
                        )
                        return
                    text_delta = _ndjson_output_text(chunk, emitted_text)
                    if text_delta:
                        emitted_text += text_delta
                        yield _openai_text_chunk(model_id, text_delta)
                    audio_delta = _ndjson_output_audio(chunk)
                    if audio_delta is not None:
                        pcm, sample_rate = audio_delta
                        if pcm:
                            yield _openai_audio_chunk(
                                model_id,
                                pcm,
                                mime_type="audio/pcm",
                                sample_rate=sample_rate,
                                channels=1,
                                bit_depth=16,
                            )
                    for media_part in _ndjson_output_media(
                        chunk, model_id=model_id, session_id=session_id
                    ):
                        yield _openai_media_chunk(model_id, media_part)
                    action = _ndjson_output_action(chunk)
                    if action is not None:
                        if emitted_action:
                            raise StreamProtocolError(
                                "graph returned more than one action chunk"
                            )
                        emitted_action = True
                        yield _openai_action_chunk(model_id, action)
        yield _openai_text_chunk(model_id, "", finish=True)
        yield b"data: [DONE]\n\n"
    except ValueError as exc:
        yield _openai_error_sse(
            str(exc),
            error_type="invalid_request_error",
            code="invalid_graph_request",
        )
    except aiohttp.ClientError as exc:
        yield _openai_error_sse(
            f"graph backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _request_graph_completion(
    target_url: str,
    payload: Dict[str, Any],
    model_id: str,
) -> Tuple[int, Dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    emitted_text = ""
    media_parts: list[Dict[str, Any]] = []
    action: Optional[Dict[str, Any]] = None
    request_body = _build_graph_request(payload)
    session_id = str(request_body["meta"]["session_id"])
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=request_body) as resp:
            if resp.status != 200:
                return resp.status, _openai_error_payload(
                    f"graph backend status={resp.status}: {await resp.text()}",
                    error_type="backend_error",
                    code="backend_error",
                )
            async for raw_line in _iter_ndjson_lines(resp.content):
                line = raw_line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("kind") == "error":
                    return 502, _openai_error_payload(
                        str(chunk.get("data") or "graph request failed"),
                        error_type="backend_error",
                        code="backend_error",
                    )
                emitted_text += _ndjson_output_text(chunk, emitted_text)
                media_parts.extend(
                    _ndjson_output_media(
                        chunk, model_id=model_id, session_id=session_id
                    )
                )
                candidate = _ndjson_output_action(chunk)
                if candidate is not None:
                    if action is not None:
                        raise StreamProtocolError(
                            "graph returned more than one action chunk"
                        )
                    action = candidate
    content: Any = emitted_text
    if media_parts:
        content = []
        if emitted_text:
            content.append({"type": "text", "text": emitted_text})
        content.extend(media_parts)
    if action is not None:
        if not isinstance(content, list):
            content = ([{"type": "text", "text": content}] if content else [])
        content.append({"type": "action", "action": action})
    return 200, {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


async def _stream_vla_completion(
    target_url: str,
    payload: Dict[str, Any],
    model: ModelDefinition,
) -> AsyncIterator[bytes]:
    """Translate graph NDJSON into one structured action content part."""

    try:
        request_body = _build_vla_request(payload, model)
    except ValueError as exc:
        yield _openai_error_sse(
            str(exc), error_type="invalid_request_error", code="invalid_vla_request"
        )
        return

    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    try:
        emitted = False
        finish_seen = False
        frame_number = 0
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=request_body) as resp:
                if resp.status != 200:
                    yield _openai_error_sse(
                        f"VLA backend status={resp.status}: {await resp.text()}",
                        error_type="backend_error",
                        code="backend_error",
                    )
                    return
                async for raw_line in _iter_ndjson_lines(resp.content):
                    line = raw_line.strip()
                    if not line:
                        continue
                    frame_number += 1
                    chunk = validate_frame(json.loads(line), line_number=frame_number)
                    if finish_seen:
                        raise StreamProtocolError(
                            "VLA graph returned a frame after finish"
                        )
                    if chunk.get("kind") == "error":
                        raise StreamProtocolError(
                            str(chunk.get("data") or "VLA request failed")
                        )
                    if chunk.get("kind") == "finish":
                        finish_seen = True
                        continue
                    action = _ndjson_output_action(chunk)
                    if action is not None:
                        if emitted:
                            raise StreamProtocolError(
                                "VLA graph returned more than one action chunk"
                            )
                        emitted = True
                        yield _openai_action_chunk(model.model_id, action)
        if not finish_seen:
            raise StreamProtocolError("VLA graph completed without a finish frame")
        if not emitted:
            raise StreamProtocolError("VLA graph completed without an action_response")
        yield _openai_text_chunk(model.model_id, "", finish=True)
        yield b"data: [DONE]\n\n"
    except (json.JSONDecodeError, StreamProtocolError) as exc:
        yield _openai_error_sse(
            f"invalid VLA backend response: {exc}",
            error_type="backend_error",
            code="invalid_backend_response",
        )
    except aiohttp.ClientError as exc:
        yield _openai_error_sse(
            f"VLA backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _request_vla_completion(
    target_url: str,
    payload: Dict[str, Any],
    model: ModelDefinition,
) -> Tuple[int, Dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    request_body = _build_vla_request(payload, model)
    action: Optional[Dict[str, Any]] = None
    finish_seen = False
    frame_number = 0
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=request_body) as resp:
            if resp.status != 200:
                return resp.status, _openai_error_payload(
                    f"VLA backend status={resp.status}: {await resp.text()}",
                    error_type="backend_error",
                    code="backend_error",
                )
            async for raw_line in _iter_ndjson_lines(resp.content):
                line = raw_line.strip()
                if not line:
                    continue
                frame_number += 1
                try:
                    chunk = validate_frame(json.loads(line), line_number=frame_number)
                except json.JSONDecodeError as exc:
                    raise StreamProtocolError(
                        f"invalid VLA NDJSON chunk: {exc}"
                    ) from exc
                if finish_seen:
                    raise StreamProtocolError("VLA graph returned a frame after finish")
                if chunk.get("kind") == "error":
                    return 502, _openai_error_payload(
                        str(chunk.get("data") or "VLA request failed"),
                        error_type="backend_error",
                        code="backend_error",
                    )
                if chunk.get("kind") == "finish":
                    finish_seen = True
                    continue
                candidate = _ndjson_output_action(chunk)
                if candidate is not None:
                    if action is not None:
                        raise StreamProtocolError(
                            "VLA graph returned more than one action chunk"
                        )
                    action = candidate
    if not finish_seen:
        raise StreamProtocolError("VLA graph completed without a finish frame")
    if action is None:
        return 502, _openai_error_payload(
            "VLA graph completed without an action_response",
            error_type="backend_error",
            code="invalid_backend_response",
        )
    return 200, {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model.model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "action", "action": action}],
                },
                "finish_reason": "stop",
            }
        ],
    }


def _route_issue_to_error(
    issue: CatalogIssue, model_id: str
) -> Tuple[int, str, str, Optional[str]]:
    code = issue.code
    if code == "missing_model":
        return 400, issue.message, "invalid_request_error", "model"
    if code == "unknown_model":
        return 404, issue.message, "invalid_request_error", "model"
    if code in {"missing_service_binding", "unknown_service"}:
        return 503, issue.message, "service_unavailable_error", "model"
    if code == "service_not_running":
        return 503, issue.message, "service_unavailable_error", "model"
    if code == "service_status_unavailable":
        return 503, issue.message, "service_unavailable_error", "model"
    return (
        500,
        f"routing failed for model '{model_id}': {issue.message}",
        "server_error",
        None,
    )


async def _fetch_backend_models() -> Tuple[int, Dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=10)
    entry_url = catalog_backend.entry_url
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(f"{entry_url}/v1/models") as resp:
                payload = await resp.json(content_type=None)
                return resp.status, payload
    except Exception as exc:
        return (
            502,
            {
                "error": {
                    "message": f"model discovery failed: {exc}",
                    "type": "api_connection_error",
                }
            },
        )


async def _catalog_models_payload() -> Dict[str, Any]:
    catalog = await catalog_backend.get_catalog(force_reload=False)
    return {
        "object": "list",
        "data": catalog.get("models") or [],
        "instance_id": catalog.get("fingerprint", ""),
        "catalog": {
            "roots": catalog.get("roots") or [],
            "files": catalog.get("files") or [],
            "issues": len(catalog.get("issues") or []),
            "auto_reload": bool(catalog.get("auto_reload", True)),
            "status_ttl_seconds": catalog.get("status_ttl_seconds", 0),
        },
    }


async def _stream_openai_completion(
    target_url: str, payload: Dict[str, Any]
) -> AsyncIterator[bytes]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    try:
                        parsed = json.loads(body)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, dict) and "error" in parsed:
                        yield (
                            "data: "
                            + json.dumps(parsed, ensure_ascii=False)
                            + "\n\ndata: [DONE]\n\n"
                        ).encode("utf-8")
                    else:
                        yield _openai_error_sse(
                            f"backend status={resp.status}: {body}",
                            error_type="backend_error",
                            code="backend_error",
                        )
                    return

                async for chunk in resp.content.iter_any():
                    if chunk:
                        yield chunk
    except aiohttp.ClientError as exc:
        yield _openai_error_sse(
            f"backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _request_openai_completion(
    target_url: str, payload: Dict[str, Any]
) -> Tuple[int, bytes, str]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=payload) as resp:
            body = await resp.read()
            return resp.status, body, resp.content_type or "application/json"


async def _request_interrupt(
    target_url: str, body: Dict[str, Any]
) -> Tuple[int, list[str]]:
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=body) as resp:
            lines = []
            async for raw in resp.content:
                lines.append(raw.decode("utf-8", errors="replace"))
            return resp.status, lines


def _build_interrupt_request(session_id: str) -> Dict[str, Any]:
    return {
        "name": "interrupt_or_abort",
        "meta": {"session_id": session_id},
        "input_params": {"interrupt": True},
    }


@app.get("/api/models")
@app.get("/v1/models")
async def api_models() -> JSONResponse:
    payload = await _catalog_models_payload()
    if payload["data"]:
        return JSONResponse(payload)
    status, backend_payload = await _fetch_backend_models()
    return JSONResponse(backend_payload, status_code=status)


@app.get("/api/health")
async def health() -> JSONResponse:
    backend_ok = False
    entry_url = catalog_backend.entry_url
    detail: Dict[str, Any] = {"entry_url": entry_url}
    try:
        timeout = aiohttp.ClientTimeout(total=1.5)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(f"{entry_url}/health") as resp:
                backend_ok = resp.status == 200
                if backend_ok:
                    detail["backend"] = await resp.json()
    except Exception as e:
        detail["error"] = str(e)

    catalog = await catalog_backend.get_catalog(force_reload=False)
    detail["catalog"] = {
        "models": len(catalog.get("models") or []),
        "services": len(catalog.get("services") or []),
        "issues": len(catalog.get("issues") or []),
        "fingerprint": catalog.get("fingerprint", ""),
    }
    return JSONResponse({"ok": True, "backend_ok": backend_ok, **detail})


async def _set_entry_url(entry_url: str) -> JSONResponse:
    try:
        normalized = await catalog_backend.set_entry_url(entry_url)
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    catalog = await catalog_backend.get_catalog(force_reload=True)
    return JSONResponse(
        {
            "ok": bool(catalog.get("models")),
            "entry_url": normalized,
            "catalog": catalog,
        }
    )


@app.get("/api/entry")
async def api_entry(entry_url: Optional[str] = None) -> JSONResponse:
    # GET query form works through ingress layers that reject PUT/POST. With no
    # query this remains the read-only discovery endpoint used by older UIs.
    if entry_url is None:
        return JSONResponse({"entry_url": catalog_backend.entry_url})
    return await _set_entry_url(entry_url)


@app.post("/api/entry")
@app.put("/api/entry")
async def api_set_entry(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        entry_url = (
            str(payload.get("entry_url") or "") if isinstance(payload, dict) else ""
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return await _set_entry_url(entry_url)


@app.get("/api/catalog")
async def api_catalog(force_reload: bool = False) -> JSONResponse:
    payload = await catalog_backend.get_catalog(force_reload=force_reload)
    return JSONResponse(payload)


@app.get("/api/catalog/status")
async def api_catalog_status(
    refresh: bool = False, reload: bool = False
) -> JSONResponse:
    payload = await catalog_backend.get_status(
        refresh_probe=refresh, force_reload=reload
    )
    return JSONResponse(payload)


@app.post("/api/catalog/refresh")
@app.get("/api/catalog/refresh")
async def api_catalog_refresh() -> JSONResponse:
    payload = await catalog_backend.refresh()
    return JSONResponse(payload)


def _realtime_transport_endpoint(model: ModelDefinition) -> str:
    realtime = model.extra.get("realtime")
    if not isinstance(realtime, dict) or not realtime.get("enabled"):
        raise ValueError(f"model '{model.model_id}' does not support realtime")
    transport = realtime.get("transport")
    endpoint = (
        transport.get("endpoint")
        if isinstance(transport, dict)
        else realtime.get("endpoint")
    )
    endpoint = str(endpoint or "").strip()
    parsed = urlparse(endpoint)
    if (
        not endpoint.startswith("/")
        or endpoint.startswith("//")
        or parsed.scheme
        or parsed.netloc
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"model '{model.model_id}' has an invalid realtime endpoint"
        )
    return endpoint


async def _realtime_proxy_target(
    model_id: str,
    query: Dict[str, str],
    *,
    client_namespace: str = "",
) -> str:
    """Resolve a catalog-owned realtime route without trusting a client URL."""

    requested_model_id = str(model_id or "").strip()
    model, service, _status, issue = await catalog_backend.resolve_model_route(
        requested_model_id
    )
    decoded_model_id = unquote(requested_model_id)
    if (
        issue is not None
        and issue.code == "unknown_model"
        and decoded_model_id != requested_model_id
    ):
        # Some reverse proxies encode an already URL-encoded query value. The
        # ASGI query parser removes the outer layer, leaving e.g. ``Qwen%2F...``.
        # Decode at most one additional layer and still require an exact
        # catalog match; the client never supplies a backend URL.
        model, service, _status, issue = await catalog_backend.resolve_model_route(
            decoded_model_id
        )
    if issue or model is None or service is None:
        message = (
            issue.message
            if issue is not None
            else "realtime route not found"
        )
        raise ValueError(message)
    endpoint = _realtime_transport_endpoint(model)
    target = f"{service.base_url.rstrip('/')}{endpoint}"
    if not _is_proxy_target_allowed(target):
        raise ValueError("realtime backend is blocked by the proxy allowlist")
    session_id = str(query.get("session_id") or "").strip()
    if client_namespace and session_id:
        await _bind_session_service(
            session_id,
            model.model_id,
            service.service_id,
            client_namespace,
        )
    forwarded = {
        key: value
        for key, value in query.items()
        if key in {"session_id", "generation_id"} and value
    }
    client_profile = str(query.get("client_profile") or "").strip().lower()
    if client_profile in {"desktop", "mobile"}:
        forwarded["client_profile"] = client_profile
    vad_profile = str(query.get("vad_profile") or "").strip().lower().replace("-", "_")
    if vad_profile in {"auto", "standard", "noise_resistant"}:
        forwarded["vad_profile"] = vad_profile
    forwarded["model"] = model.model_id
    return f"{target}?{urlencode(forwarded)}"


@app.websocket("/api/realtime")
async def api_realtime(websocket: WebSocket) -> None:
    """Same-origin WebSocket bridge to the selected Entry realtime endpoint.

    Browsers must never be asked to connect to an Entry's server-side
    ``127.0.0.1`` or container-only address. HTTP chat already travels through
    this WebUI process; realtime uses the same routing and allowlist here.
    """

    await websocket.accept()
    model_id = str(websocket.query_params.get("model") or "").strip()
    if not model_id:
        await websocket.send_json(
            {"type": "error", "message": "model is required", "fatal": True}
        )
        await websocket.close(code=1008, reason="model is required")
        return
    client_namespace = str(websocket.query_params.get("client_id") or "").strip()
    session_id = str(websocket.query_params.get("session_id") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{16,128}", client_namespace):
        await websocket.send_json(
            {"type": "error", "message": "valid client_id is required", "fatal": True}
        )
        await websocket.close(code=1008, reason="valid client_id is required")
        return
    if not session_id:
        await websocket.send_json(
            {"type": "error", "message": "session_id is required", "fatal": True}
        )
        await websocket.close(code=1008, reason="session_id is required")
        return
    try:
        target = await _realtime_proxy_target(
            model_id,
            dict(websocket.query_params),
            client_namespace=client_namespace,
        )
    except Exception as exc:
        await websocket.send_json(
            {"type": "error", "message": str(exc), "fatal": True}
        )
        await websocket.close(code=1008, reason="realtime route rejected")
        return

    timeout = aiohttp.ClientTimeout(
        total=None,
        connect=float(os.environ.get("OMNI_WEBUI_REALTIME_CONNECT_TIMEOUT", "10")),
        sock_connect=float(
            os.environ.get("OMNI_WEBUI_REALTIME_CONNECT_TIMEOUT", "10")
        ),
    )
    max_message_size = int(
        os.environ.get("OMNI_WEBUI_REALTIME_MAX_MESSAGE_BYTES", str(24 * 1024 * 1024))
    )
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(
                target,
                heartbeat=20.0,
                max_msg_size=max_message_size,
                autoclose=True,
                autoping=True,
            ) as backend_ws:
                async def browser_to_backend() -> None:
                    while True:
                        message = await websocket.receive()
                        kind = message.get("type")
                        if kind == "websocket.disconnect":
                            await backend_ws.close()
                            return
                        text_payload = message.get("text")
                        bytes_payload = message.get("bytes")
                        if text_payload is not None:
                            await backend_ws.send_str(text_payload)
                        elif bytes_payload is not None:
                            await backend_ws.send_bytes(bytes_payload)

                async def backend_to_browser() -> None:
                    async for message in backend_ws:
                        if message.type == aiohttp.WSMsgType.TEXT:
                            await websocket.send_text(message.data)
                        elif message.type == aiohttp.WSMsgType.BINARY:
                            await websocket.send_bytes(message.data)
                        elif message.type in {
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.ERROR,
                        }:
                            return

                upstream = asyncio.create_task(
                    browser_to_backend(), name="webui-realtime-upstream"
                )
                downstream = asyncio.create_task(
                    backend_to_browser(), name="webui-realtime-downstream"
                )
                done, pending = await asyncio.wait(
                    {upstream, downstream}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if task.cancelled():
                        continue
                    exception = task.exception()
                    if exception is not None:
                        raise exception
    except WebSocketDisconnect:
        return
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        logger.warning("Realtime backend connection failed for %s: %s", model_id, exc)
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": f"realtime backend connection failed: {exc}",
                    "fatal": True,
                }
            )
        except Exception:
            pass
    except Exception as exc:
        logger.warning("Realtime WebSocket proxy failed for %s: %s", model_id, exc)
        try:
            await websocket.send_json(
                {"type": "error", "message": str(exc), "fatal": True}
            )
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/api/chat")
@app.post("/v1/chat/completions")
async def api_chat(request: Request):
    try:
        raw_payload = await request.json()
    except Exception:
        return _openai_error_response(
            "request body must be valid JSON",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_json",
        )

    log_openai_request(logger, raw_payload, endpoint=request.url.path)

    if not isinstance(raw_payload, dict):
        return _openai_error_response(
            "request body must be a JSON object",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_json",
        )

    forbidden = _check_forbidden_route_fields(raw_payload)
    if forbidden:
        return _openai_error_response(
            f"client must not provide routing field '{forbidden}'",
            status_code=400,
            error_type="invalid_request_error",
            code="forbidden_route_field",
            param=forbidden,
        )

    payload = _merge_extra_body(raw_payload)

    model_id = str(payload.get("model") or "").strip()
    if not model_id:
        return _openai_error_response(
            "model is required",
            status_code=400,
            error_type="invalid_request_error",
            code="missing_model",
            param="model",
        )

    messages = payload.get("messages")
    if not isinstance(messages, list):
        return _openai_error_response(
            "messages must be an array",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_messages",
            param="messages",
        )

    model, service, status, issue = await catalog_backend.resolve_model_route(model_id)
    if issue or not model or not service:
        issue_obj = issue or CatalogIssue(
            level="error",
            code="routing_failed",
            message=f"routing failed for model '{model_id}'",
        )
        status_code, message, error_type, param = _route_issue_to_error(
            issue_obj, model_id
        )
        return _openai_error_response(
            message,
            status_code=status_code,
            error_type=error_type,
            code=issue_obj.code,
            param=param,
        )

    if _is_realtime_only_service(service):
        return _openai_error_response(
            f"model '{model_id}' is realtime-only; use its WebSocket realtime endpoint",
            status_code=400,
            error_type="invalid_request_error",
            code="realtime_only",
            param="model",
        )

    # ``graph_name`` is routing metadata, not a user-controlled model
    # parameter.  The browser echoes request defaults, so accept that exact
    # value while rejecting attempts to select a different graph.  Task/mode
    # are likewise pinned to the selected catalog model.
    if _is_graph_route(service):
        trusted_graph_name = str(
            model.request_defaults.get("graph_name") or "send_request"
        ).strip()
        supplied_graph_name = str(payload.get("graph_name") or "").strip()
        if supplied_graph_name and supplied_graph_name != trusted_graph_name:
            return _openai_error_response(
                "graph_name is selected by the model catalog",
                status_code=400,
                error_type="invalid_request_error",
                code="forbidden_route_field",
                param="graph_name",
            )

    payload = _apply_request_defaults(payload, service=service, model=model)
    if _is_graph_route(service):
        payload["graph_name"] = trusted_graph_name
        for key in ("task", "mode"):
            if key in model.request_defaults:
                payload[key] = model.request_defaults[key]
    session_id = _extract_session_id(payload)
    if session_id:
        try:
            await _bind_session_service(
                session_id,
                model.model_id,
                service.service_id,
                _client_namespace(request),
            )
        except SessionOwnershipError as exc:
            return _openai_error_response(
                str(exc),
                status_code=409,
                error_type="invalid_request_error",
                code="session_ownership_conflict",
                param="metadata.session_id",
            )

    stream = bool(payload.get("stream", False))
    if _is_tts_service(service):
        target_url = f"{service.base_url}/v1/audio/speech"
        if stream:
            return StreamingResponse(
                _stream_tts_completion(target_url, payload, model.model_id),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            status_code, audio, content_type = await _request_tts_audio(
                target_url, payload
            )
        except ValueError as exc:
            return _openai_error_response(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_tts_request",
            )
        except aiohttp.ClientError as exc:
            return _openai_error_response(
                f"TTS backend request failed: {exc}",
                status_code=502,
                error_type="api_connection_error",
                code="api_connection_error",
            )
        if status_code != 200:
            return Response(
                content=audio, status_code=status_code, media_type=content_type
            )
        audio_url = "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "audio_url",
                                    "audio_url": {"url": audio_url},
                                }
                            ],
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        )
    if _is_asr_service(service):
        target_url = f"{service.base_url}/request"
        if stream:
            return StreamingResponse(
                _stream_asr_completion(target_url, payload, model.model_id),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            status_code, result = await _request_asr_completion(
                target_url, payload, model.model_id
            )
        except ValueError as exc:
            return _openai_error_response(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_asr_request",
            )
        except (aiohttp.ClientError, json.JSONDecodeError, StreamProtocolError) as exc:
            return _openai_error_response(
                f"ASR backend request failed: {exc}",
                status_code=502,
                error_type="api_connection_error",
                code="api_connection_error",
            )
        return JSONResponse(result, status_code=status_code)
    if _is_vla_service(service):
        target_url = f"{service.base_url}/request"
        if stream:
            return StreamingResponse(
                _stream_vla_completion(target_url, payload, model),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            status_code, result = await _request_vla_completion(
                target_url, payload, model
            )
        except ValueError as exc:
            return _openai_error_response(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_vla_request",
            )
        except (aiohttp.ClientError, json.JSONDecodeError, StreamProtocolError) as exc:
            return _openai_error_response(
                f"VLA backend request failed: {exc}",
                status_code=502,
                error_type="api_connection_error",
                code="api_connection_error",
            )
        return JSONResponse(result, status_code=status_code)
    if _is_graph_service(service):
        target_url = f"{service.base_url}/request"
        if stream:
            return StreamingResponse(
                _stream_graph_completion(target_url, payload, model.model_id),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            status_code, result = await _request_graph_completion(
                target_url, payload, model.model_id
            )
        except ValueError as exc:
            return _openai_error_response(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_graph_request",
            )
        except (aiohttp.ClientError, json.JSONDecodeError) as exc:
            return _openai_error_response(
                f"graph backend request failed: {exc}",
                status_code=502,
                error_type="api_connection_error",
                code="api_connection_error",
            )
        return JSONResponse(result, status_code=status_code)

    target_url = f"{service.base_url}/v1/chat/completions"

    if stream:
        return StreamingResponse(
            _stream_openai_completion(target_url, payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        status_code, body, content_type = await _request_openai_completion(
            target_url, payload
        )
    except aiohttp.ClientError as exc:
        return _openai_error_response(
            f"backend connection failed: {exc}",
            status_code=502,
            error_type="api_connection_error",
            code="api_connection_error",
        )

    return Response(content=body, status_code=status_code, media_type=content_type)


@app.post("/v1/audio/transcriptions")
async def api_audio_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
) -> Response:
    """Adapt OpenAI multipart transcription requests to an ASR graph Entry."""

    model_id = model.strip()
    if not model_id:
        return _openai_error_response(
            "model is required",
            status_code=400,
            error_type="invalid_request_error",
            code="missing_model",
            param="model",
        )
    if response_format != "json":
        return _openai_error_response(
            "only response_format=json is supported",
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_response_format",
            param="response_format",
        )
    if prompt is not None and prompt.strip():
        return _openai_error_response(
            "prompt is not supported by the configured ASR backends",
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_prompt",
            param="prompt",
        )

    normalized_language = (language or "").strip()
    if not normalized_language or normalized_language.lower() == "auto":
        return _openai_error_response(
            "language is required because the configured ASR backends do not "
            "support automatic language detection",
            status_code=400,
            error_type="invalid_request_error",
            code="missing_language",
            param="language",
        )

    resolved_model, service, _status, issue = (
        await catalog_backend.resolve_model_route(model_id)
    )
    if issue or not resolved_model or not service:
        issue_obj = issue or CatalogIssue(
            level="error",
            code="routing_failed",
            message=f"routing failed for model '{model_id}'",
        )
        status_code, message, error_type, param = _route_issue_to_error(
            issue_obj, model_id
        )
        return _openai_error_response(
            message,
            status_code=status_code,
            error_type=error_type,
            code=issue_obj.code,
            param=param,
        )
    if not _is_asr_service(service):
        return _openai_error_response(
            f"model '{model_id}' is not an ASR model",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_asr_model",
            param="model",
        )

    try:
        audio = await file.read(MAX_ASR_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(audio) > MAX_ASR_UPLOAD_BYTES:
        return _openai_error_response(
            f"audio file exceeds the {MAX_ASR_UPLOAD_BYTES}-byte upload limit",
            status_code=413,
            error_type="invalid_request_error",
            code="audio_file_too_large",
            param="file",
        )
    if not audio:
        return _openai_error_response(
            "audio file is empty",
            status_code=400,
            error_type="invalid_request_error",
            code="empty_audio",
            param="file",
        )
    mime_type = (file.content_type or "audio/wav").split(";", 1)[0].strip()
    audio_url = (
        f"data:{mime_type};base64," + base64.b64encode(audio).decode("ascii")
    )
    payload: Dict[str, Any] = {
        "model": resolved_model.model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": audio_url}}
                ],
            }
        ],
        "stream": False,
        "task": "transcribe",
        "language": normalized_language,
        "sampling_params": {
            "temperature": float(temperature),
        },
        "input_extra_infos": {},
    }
    try:
        status_code, result = await _request_asr_completion(
            f"{service.base_url}/request", payload, resolved_model.model_id
        )
    except ValueError as exc:
        return _openai_error_response(
            str(exc),
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_asr_request",
        )
    except (aiohttp.ClientError, json.JSONDecodeError, StreamProtocolError) as exc:
        return _openai_error_response(
            f"ASR backend request failed: {exc}",
            status_code=502,
            error_type="api_connection_error",
            code="api_connection_error",
        )
    if status_code != 200:
        return JSONResponse(result, status_code=status_code)
    try:
        transcript = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return _openai_error_response(
            "ASR backend response has no transcript",
            status_code=502,
            error_type="backend_error",
            code="invalid_backend_response",
        )
    return JSONResponse({"text": str(transcript)})


@app.post("/api/interrupt")
async def api_interrupt(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            {"ok": False, "error": "request body must be valid JSON"}, status_code=400
        )

    if not isinstance(payload, dict):
        return JSONResponse(
            {"ok": False, "error": "request body must be a JSON object"},
            status_code=400,
        )

    forbidden = _check_forbidden_route_fields(payload)
    if forbidden:
        return JSONResponse(
            {"ok": False, "error": f"forbidden routing field: {forbidden}"},
            status_code=400,
        )

    session_id = _extract_session_id(payload)
    model_id = str(payload.get("model") or "").strip()

    client_namespace = _client_namespace(request)
    service_id = await _get_bound_service_id(session_id, client_namespace)
    model: Optional[ModelDefinition] = None
    service: Optional[ServiceDefinition] = None

    if service_id:
        service = await catalog_backend.get_service(service_id)

    if service is None and model_id:
        model, service, _status, issue = await catalog_backend.resolve_model_route(
            model_id
        )
        if issue or not service:
            message = (
                issue.message if issue else f"unable to resolve model '{model_id}'"
            )
            return JSONResponse({"ok": False, "error": message}, status_code=503)
        service_id = service.service_id

    if service is None:
        return JSONResponse(
            {
                "ok": False,
                "error": "unable to determine interrupt target service; provide session_id from active chat",
            },
            status_code=400,
        )

    if session_id:
        try:
            if model is not None:
                await _bind_session_service(
                    session_id, model.model_id, service.service_id, client_namespace
                )
            elif service_id:
                await _bind_session_service(
                    session_id, "", service_id, client_namespace
                )
        except SessionOwnershipError as exc:
            return JSONResponse(
                {"ok": False, "error": str(exc)}, status_code=409
            )

    body = _build_interrupt_request(session_id)
    target_url = f"{service.base_url}/request"

    try:
        status_code, lines = await _request_interrupt(target_url, body)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    return JSONResponse(
        {"ok": status_code == 200, "service_id": service.service_id, "lines": lines}
    )


_DEFAULT_TIMELINE_URL = f"{BACKEND_URL}/timeline"


@app.get("/api/timeline")
async def api_timeline(url: Optional[str] = None) -> JSONResponse:
    target = (url or "").strip()
    for _ in range(3):
        decoded = unquote(target)
        if decoded == target:
            break
        target = decoded
    if target.startswith("/"):
        target = f"{BACKEND_URL}{target}"
    if not target:
        target = _DEFAULT_TIMELINE_URL
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(target, allow_redirects=False) as resp:
                text = await resp.text()
                try:
                    data = json.loads(text)
                except Exception:
                    data = {"success": False, "raw": text}
                return JSONResponse(
                    {
                        "ok": resp.status == 200,
                        "status": resp.status,
                        "url": target,
                        "data": data,
                    }
                )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)


@app.get("/api/timeline/request")
async def api_timeline_request(
    trace_id: str = "", url: Optional[str] = None
) -> JSONResponse:
    trace_id = trace_id.strip()
    target = (url or "").strip()
    for _ in range(3):
        decoded = unquote(target)
        if decoded == target:
            break
        target = decoded
    if target.startswith("/"):
        target = f"{BACKEND_URL}{target}"
    if not target:
        target = f"{_DEFAULT_TIMELINE_URL}/request"
    target = target.rstrip("/")
    if not target.endswith("/request"):
        target = f"{target}/request"
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "request timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(
                target,
                params={"trace_id": trace_id},
                allow_redirects=False,
            ) as resp:
                text = await resp.text()
                try:
                    data = json.loads(text)
                except Exception:
                    data = {"success": False, "raw": text}
                return JSONResponse(
                    {
                        "ok": resp.status == 200 and bool(data.get("success")),
                        "status": resp.status,
                        "url": str(resp.url),
                        "data": data,
                    }
                )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/timeline/profile")
async def api_timeline_profile(request: Request) -> JSONResponse:
    body = await request.json()
    output_path = None
    if str(body.get("action") or "").lower() == "stop":
        output_dir = "/tmp/omni_flow_timeline_profiles"
        output_path = str(
            Path(output_dir)
            / f"timeline-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}.json"
        )
        body["output_path"] = output_path
    target = str(body.pop("url", "") or "").strip()
    for _ in range(3):
        decoded = unquote(target)
        if decoded == target:
            break
        target = decoded
    if target.startswith("/"):
        target = f"{BACKEND_URL}{target}"
    if not target:
        target = _DEFAULT_TIMELINE_URL
    target = target.rstrip("/")
    if not target.endswith("/profile"):
        target = f"{target}/profile"
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = aiohttp.ClientTimeout(total=30)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(target, json=body, allow_redirects=False) as resp:
                text = await resp.text()
                try:
                    data = json.loads(text)
                except Exception:
                    data = {"success": False, "raw": text}
                if output_path:
                    data["output_path"] = output_path
                    data["output_dir"] = str(Path(output_path).parent)
                return JSONResponse(
                    {
                        "ok": resp.status == 200 and bool(data.get("success")),
                        "status": resp.status,
                        "url": target,
                        "data": data,
                    }
                )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)


@app.get("/api/timeline/default")
async def api_timeline_default() -> JSONResponse:
    return JSONResponse({"url": _DEFAULT_TIMELINE_URL})


def _function_trace_files() -> list[Path]:
    """Return regular JSON files contained by the configured trace root."""
    if not FUNCTION_TRACE_DIR.is_dir():
        return []
    files: list[Path] = []
    for path in FUNCTION_TRACE_DIR.glob("*.json"):
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(FUNCTION_TRACE_DIR)
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            files.append(resolved)
    return sorted(files)


def _function_trace_capture_target(url: str) -> str:
    """Build the fixed capture route from the active Connect URL."""
    target = url.strip()
    for _ in range(3):
        decoded = unquote(target)
        if decoded == target:
            break
        target = decoded
    if not target:
        target = catalog_backend.entry_url
    elif target.startswith("/"):
        target = f"{catalog_backend.entry_url.rstrip('/')}{target}"
    target = target.rstrip("/")
    fixed_path = "/function-trace/capture"
    if not target.endswith(fixed_path):
        target = f"{target}{fixed_path}"
    return target


def _read_function_trace(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(
        payload.get("traceEvents"), list
    ):
        raise ValueError("traceEvents must be an array")
    metadata: dict[str, Any] = {}
    metadata_count = 0
    process_role = ""
    for event in payload["traceEvents"]:
        if not isinstance(event, dict) or event.get("ph") != "M":
            continue
        if event.get("name") == "trace_metadata":
            metadata_count += 1
            args = event.get("args")
            if isinstance(args, dict):
                metadata = dict(args)
        elif event.get("name") == "process_name":
            process_args = event.get("args")
            process_name = (
                str(process_args.get("name") or "")
                if isinstance(process_args, dict)
                else ""
            )
            if process_name.startswith("omni-flow-"):
                process_role = process_name.removeprefix("omni-flow-")
    # Per-process recorder files contain exactly one trace_metadata event.
    # This also prevents an already merged output from being merged a second time.
    if metadata_count != 1 or not metadata.get("trace_id"):
        raise ValueError("expected one per-process trace_metadata event")
    if process_role:
        metadata.setdefault("role", process_role)
    return payload, metadata


def _trace_id_from_file(path: Path, metadata: dict[str, Any]) -> str:
    trace_id = str(metadata.get("trace_id") or "")
    if trace_id:
        return trace_id
    # Files are <trace_id>.<role>.<pid>.json.  rsplit preserves dots in trace_id.
    parts = path.name.rsplit(".", 3)
    return parts[0] if len(parts) == 4 else ""


def _is_visible_trace_event(event: dict[str, Any]) -> bool:
    if event.get("ph") != "X":
        return True
    try:
        return float(event.get("dur") or 0) > 0
    except (TypeError, ValueError):
        return False


def _load_function_trace(trace_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not _FUNCTION_TRACE_ID_RE.fullmatch(trace_id):
        raise ValueError("invalid function trace id")
    events: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for path in _function_trace_files():
        try:
            payload, metadata = _read_function_trace(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("[webui] skip invalid function trace %s: %s", path, exc)
            continue
        if _trace_id_from_file(path, metadata) != trace_id:
            continue
        file_events = [
            event for event in payload["traceEvents"] if isinstance(event, dict)
        ]
        events.extend(event for event in file_events if _is_visible_trace_event(event))
        sources.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "event_count": len(file_events),
                "role": str(metadata.get("role") or path.name.rsplit(".", 3)[-3]),
                "dropped_events": int(metadata.get("dropped_events") or 0),
            }
        )
    if not sources:
        raise FileNotFoundError(trace_id)
    return {"traceEvents": events, "displayTimeUnit": "ms"}, sources


@app.get("/api/function-traces")
async def api_function_traces() -> JSONResponse:
    grouped: dict[str, dict[str, Any]] = {}
    invalid_files = 0
    for path in _function_trace_files():
        try:
            payload, metadata = _read_function_trace(path)
            trace_id = _trace_id_from_file(path, metadata)
            if not _FUNCTION_TRACE_ID_RE.fullmatch(trace_id):
                raise ValueError("invalid trace id")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            invalid_files += 1
            logger.warning("[webui] skip invalid function trace %s: %s", path, exc)
            continue
        stat = path.stat()
        item = grouped.setdefault(
            trace_id,
            {
                "trace_id": trace_id,
                "roles": set(),
                "pids": set(),
                "files": 0,
                "event_count": 0,
                "size_bytes": 0,
                "modified_at": 0.0,
                "dropped_events": 0,
            },
        )
        role = str(metadata.get("role") or path.name.rsplit(".", 3)[-3])
        if role:
            item["roles"].add(role)
        for event in payload["traceEvents"]:
            if isinstance(event, dict) and event.get("pid") is not None:
                item["pids"].add(str(event["pid"]))
        item["files"] += 1
        item["event_count"] += len(payload["traceEvents"])
        item["size_bytes"] += stat.st_size
        item["modified_at"] = max(item["modified_at"], stat.st_mtime)
        item["dropped_events"] += int(metadata.get("dropped_events") or 0)
    traces = []
    for item in grouped.values():
        item["roles"] = sorted(item["roles"])
        item["processes"] = len(item.pop("pids"))
        traces.append(item)
    traces.sort(key=lambda item: item["modified_at"], reverse=True)
    return JSONResponse(
        {
            "ok": True,
            "trace_dir": str(FUNCTION_TRACE_DIR),
            "traces": traces,
            "invalid_files": invalid_files,
        }
    )


@app.post("/api/function-traces/capture")
async def api_function_trace_capture(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    action = str((body or {}).get("action") or "arm").strip().lower()
    if action not in {"arm", "cancel"}:
        return JSONResponse(
            {"ok": False, "error": "action must be arm or cancel"}, status_code=400
        )
    target = _function_trace_capture_target(str((body or {}).get("url") or ""))
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {"ok": False, "error": "function trace target is blocked"}, status_code=403
        )
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                target, json={"action": action}, allow_redirects=False
            ) as response:
                data = await response.json(content_type=None)
                return JSONResponse(
                    {
                        "ok": response.status == 200 and bool(data.get("success")),
                        "status": response.status,
                        "url": target,
                        "data": data,
                    },
                    status_code=200 if response.status == 200 else 502,
                )
    except Exception as exc:
        return JSONResponse(
            {"ok": False, "error": str(exc), "url": target}, status_code=502
        )


@app.get("/api/function-traces/capture")
async def api_function_trace_capture_status(url: Optional[str] = None) -> JSONResponse:
    target = _function_trace_capture_target(url or "")
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {"ok": False, "error": "function trace target is blocked"}, status_code=403
        )
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(target, allow_redirects=False) as response:
                data = await response.json(content_type=None)
                return JSONResponse(
                    {
                        "ok": response.status == 200 and bool(data.get("success")),
                        "status": response.status,
                        "url": target,
                        "data": data,
                    },
                    status_code=200 if response.status == 200 else 502,
                )
    except Exception as exc:
        return JSONResponse(
            {"ok": False, "error": str(exc), "url": target}, status_code=502
        )


@app.get("/api/function-traces/{trace_id}")
async def api_function_trace(trace_id: str, download: bool = False) -> Response:
    try:
        payload, sources = _load_function_trace(trace_id)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except FileNotFoundError:
        return JSONResponse(
            {"ok": False, "error": "function trace not found"}, status_code=404
        )
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    headers = {
        "Cache-Control": "no-store",
        "X-Omni-Trace-Sources": str(len(sources)),
    }
    if download:
        headers["Content-Disposition"] = (
            f'attachment; filename="{trace_id}.merged.json"'
        )
    return Response(body, media_type="application/json", headers=headers)


@app.get("/api/artifacts/{token}/{filename}")
async def api_graph_artifact(token: str, filename: str) -> Response:
    """Serve only files previously observed in a graph response."""

    if not re.fullmatch(r"[0-9a-f]{32}", token):
        return JSONResponse({"error": "artifact not found"}, status_code=404)
    now = time.time()
    with _GRAPH_ARTIFACTS_LOCK:
        _prune_graph_artifacts(now)
        record = _GRAPH_ARTIFACTS.get(token)
    if record is None:
        return JSONResponse({"error": "artifact not found"}, status_code=404)
    path, expires_at, _model_id, _session_id = record
    if path.name != filename:
        return JSONResponse({"error": "artifact not found"}, status_code=404)
    try:
        current = path.resolve(strict=True)
    except (OSError, RuntimeError):
        current = None
    if (
        expires_at <= now
        or current != path
        or not path.is_file()
        or not _path_within_artifact_root(path)
        or path.suffix.lower() not in _GRAPH_ARTIFACT_SUFFIXES
    ):
        with _GRAPH_ARTIFACTS_LOCK:
            _GRAPH_ARTIFACTS.pop(token, None)
        return JSONResponse({"error": "artifact not found"}, status_code=404)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            # The opaque token is the read capability. Avoid sharing browser
            # caches and prevent the resource from being embedded cross-site.
            "Cache-Control": "private, max-age=60",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...), kind: str = Form("file")
) -> JSONResponse:
    suffix = Path(file.filename or "").suffix or _suffix_for_kind(kind)
    name = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}{suffix}"
    target = UPLOAD_DIR / name
    with target.open("wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return JSONResponse(
        {
            "ok": True,
            "name": name,
            "path": str(target),
            "url": f"file://{target}",
            "served_url": f"uploads/{name}",
            "kind": kind,
        }
    )


def _suffix_for_kind(kind: str) -> str:
    return {
        "image": ".png",
        "audio": ".wav",
        "video": ".mp4",
    }.get(kind, "")


def _build_gradio_app():
    try:
        import gradio as gr
    except ImportError:
        return None

    gradio_model = os.environ.get("OMNI_WEBUI_GRADIO_MODEL", "").strip()

    async def _chat(message, history, session_id_state):
        nonlocal gradio_model
        if not session_id_state:
            session_id_state = str(uuid.uuid4())
        msgs = []
        for h in history or []:
            if isinstance(h, dict) and h.get("role") and h.get("content"):
                msgs.append(h)
        msgs.append({"role": "user", "content": message})
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            if not gradio_model:
                async with sess.get(f"{BACKEND_URL}/v1/models") as models_resp:
                    models_body = await models_resp.json(content_type=None)
                models = models_body.get("data") or []
                if not models:
                    yield "[error] backend returned no models", session_id_state
                    return
                gradio_model = str(models[0]["id"])
            payload = {
                "model": gradio_model,
                "messages": msgs,
                "max_tokens": 256,
                "temperature": 0.7,
                "stream": False,
                "metadata": {"session_id": session_id_state},
            }
            async with sess.post(
                f"{BACKEND_URL}/v1/chat/completions", json=payload
            ) as resp:
                result = await resp.json(content_type=None)
        if result.get("error"):
            error = result["error"]
            yield f"[error] {error.get('message', error)}", session_id_state
            return
        message = (result.get("choices") or [{}])[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        yield str(content), session_id_state

    with gr.Blocks(title="omni_flow (debug)") as demo:
        gr.Markdown("### omni_flow Gradio fallback (text-only, for debug)")
        sid = gr.State("")
        gr.ChatInterface(_chat, additional_inputs=[sid], additional_outputs=[sid])
    return demo


_GRADIO_FALLBACK_ENABLED = str(
    os.environ.get("OMNI_WEBUI_ENABLE_GRADIO", "")
).strip().lower() in {"1", "true", "yes", "on"}
_gradio_demo = _build_gradio_app() if _GRADIO_FALLBACK_ENABLED else None
if _gradio_demo is not None:
    import gradio as gr  # noqa: E402

    app = gr.mount_gradio_app(app, _gradio_demo, path="/gradio")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OMNI_WEBUI_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
