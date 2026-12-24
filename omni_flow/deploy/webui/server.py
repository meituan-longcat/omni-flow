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
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple
from urllib.parse import unquote, urlencode, urljoin, urlparse

from .catalog import CatalogIssue, ModelDefinition, ServiceDefinition
from .catalog.entry_backend import EntryCatalogBackend
from .security import (
    extract_auth_token,
    is_auth_valid,
    is_cross_site_request,
    is_target_allowed,
    parse_allowlist,
    parse_bool_env,
    resolve_fixed_path_target,
    validate_origin_url,
)

from omni_flow.utils.client import http as native_http
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket
from fastapi.websockets import WebSocketDisconnect
from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.utils import logging
from omni_flow.compute_flow.entry.openai_shim import log_openai_request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles


logger = logging.getLogger(__name__)

from omni_flow.deploy.webui.defaults import (
    CLIENT_NAMESPACE_HEADER as _CLIENT_NAMESPACE_HEADER,
    DEFAULT_ALLOW_ENTRY_SWITCH,
    DEFAULT_AUDIO_FETCH_TIMEOUT_S,
    DEFAULT_AUDIO_MAX_REDIRECTS,
    DEFAULT_BACKEND_URL,
    DEFAULT_ENTRY_TIMEOUT_S,
    DEFAULT_MAX_ASR_UPLOAD_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_PROFILER_DIR,
    DEFAULT_PROXY_ALLOWED_HOSTS,
    DEFAULT_REALTIME_CONNECT_TIMEOUT_S,
    DEFAULT_REALTIME_MAX_MESSAGE_BYTES,
    DEFAULT_REALTIME_WS_HEARTBEAT_S,
    DEFAULT_SESSION_BINDING_MAX_ENTRIES,
    DEFAULT_SESSION_BINDING_TTL_S,
    DEFAULT_TIMELINE_PROFILE_DIR,
    DEFAULT_WEBUI_PORT,
    MIN_SESSION_BINDING_MAX_ENTRIES,
    MIN_SESSION_BINDING_TTL_S,
)

BACKEND_URL = os.environ.get("OMNI_BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")
MAX_ASR_UPLOAD_BYTES = max(
    1,
    int(
        os.environ.get(
            "OMNI_WEBUI_MAX_ASR_UPLOAD_BYTES", str(DEFAULT_MAX_ASR_UPLOAD_BYTES)
        )
    ),
)

WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
UPLOAD_DIR = WEBUI_DIR / "uploads"
REPO_ROOT = WEBUI_DIR.parent.parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

PROFILER_DIR = Path(os.environ.get(
    "OMNI_WEBUI_PROFILER_DIR", DEFAULT_PROFILER_DIR
)).expanduser().resolve()

catalog_backend = EntryCatalogBackend(
    backend_url=BACKEND_URL,
    timeout_seconds=float(os.environ.get("OMNI_WEBUI_ENTRY_TIMEOUT", str(DEFAULT_ENTRY_TIMEOUT_S))),
)

_DEFAULT_PROXY_ALLOWED_HOSTS = list(DEFAULT_PROXY_ALLOWED_HOSTS)
_backend_host = (urlparse(catalog_backend.entry_url).hostname or "").strip().lower()
if _backend_host and _backend_host not in _DEFAULT_PROXY_ALLOWED_HOSTS:
    _DEFAULT_PROXY_ALLOWED_HOSTS.append(_backend_host)
_PROXY_ALLOWED_HOSTS = parse_allowlist(
    os.environ.get("OMNI_WEBUI_PROXY_ALLOWED_HOSTS"),
    default=_DEFAULT_PROXY_ALLOWED_HOSTS,
)
_RAW_ENTRY_ALLOWED_HOSTS = (os.environ.get("OMNI_WEBUI_ENTRY_ALLOWED_HOSTS") or "").strip()
_ENTRY_ALLOWED_HOSTS: Optional[list[str]] = (
    parse_allowlist(_RAW_ENTRY_ALLOWED_HOSTS) if _RAW_ENTRY_ALLOWED_HOSTS else None
)
_ALLOW_ENTRY_SWITCH = parse_bool_env(
    "OMNI_WEBUI_ALLOW_ENTRY_SWITCH", default=DEFAULT_ALLOW_ENTRY_SWITCH
)
_AUTH_TOKEN = (os.environ.get("OMNI_WEBUI_AUTH_TOKEN") or "").strip()
_MUTATING_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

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
_ROUTE_FORBIDDEN_EXTRA_FIELDS = _ROUTE_FORBIDDEN_FIELDS

_SESSION_SERVICE_BINDINGS: Dict[Tuple[str, str], Dict[str, Any]] = {}
_SESSION_BINDINGS_LOCK = asyncio.Lock()
_ACTIVE_SESSION_CANCELS: Dict[Tuple[str, str], set[asyncio.Event]] = {}
_ACTIVE_SESSION_CANCELS_LOCK = asyncio.Lock()
MAX_UPLOAD_BYTES = max(
    1,
    int(os.environ.get("OMNI_WEBUI_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES))),
)
_SESSION_BINDING_TTL_SECONDS = max(
    MIN_SESSION_BINDING_TTL_S,
    int(os.environ.get("OMNI_WEBUI_SESSION_STICKY_TTL_SECONDS", str(DEFAULT_SESSION_BINDING_TTL_S))),
)
_SESSION_BINDING_MAX_ENTRIES = max(
    MIN_SESSION_BINDING_MAX_ENTRIES,
    int(os.environ.get("OMNI_WEBUI_SESSION_MAX_BINDINGS", str(DEFAULT_SESSION_BINDING_MAX_ENTRIES))),
)


class SessionOwnershipError(ValueError):
    """A WebUI client attempted to reuse another client's backend session."""

app = FastAPI(title="omni_flow webui")


@app.middleware("http")
async def disable_webui_cache(request: Request, call_next):
    path = request.url.path
    method = request.method.upper()
    is_api_route = path.startswith("/api/") or path.startswith("/v1/")
    if is_api_route:
        if method in _MUTATING_HTTP_METHODS and is_cross_site_request(request.headers):
            return JSONResponse(
                {"ok": False, "error": "Cross-site state-changing request rejected"},
                status_code=403,
            )
        is_public_probe = (
            method == "GET"
            and (
                path == "/api/health"
                or (path == "/api/entry" and "entry_url" not in request.query_params)
                or path.startswith("/api/artifacts/")
            )
        )
        if _AUTH_TOKEN and not is_public_probe:
            provided = extract_auth_token(request.headers)
            if not is_auth_valid(provided, _AUTH_TOKEN):
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "WebUI authentication required",
                        "auth_required": True,
                    },
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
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
    return is_target_allowed(target, _PROXY_ALLOWED_HOSTS)


def _is_entry_target_allowed(target: str) -> bool:
    if not _is_proxy_target_allowed(target):
        return False
    if _ENTRY_ALLOWED_HOSTS is not None:
        return is_target_allowed(target, _ENTRY_ALLOWED_HOSTS)
    return True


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


async def _register_session_cancel(
    session_id: str, client_namespace: str
) -> Optional[Tuple[Tuple[str, str], asyncio.Event]]:
    key = _session_binding_key(session_id, client_namespace)
    if not key[1]:
        return None
    event = asyncio.Event()
    async with _ACTIVE_SESSION_CANCELS_LOCK:
        _ACTIVE_SESSION_CANCELS.setdefault(key, set()).add(event)
    return key, event


async def _unregister_session_cancel(
    token: Optional[Tuple[Tuple[str, str], asyncio.Event]]
) -> None:
    if token is None:
        return
    key, event = token
    async with _ACTIVE_SESSION_CANCELS_LOCK:
        bucket = _ACTIVE_SESSION_CANCELS.get(key)
        if bucket is not None:
            bucket.discard(event)
            if not bucket:
                _ACTIVE_SESSION_CANCELS.pop(key, None)


async def _trigger_session_cancels(session_id: str, client_namespace: str) -> int:
    key = _session_binding_key(session_id, client_namespace)
    if not key[1]:
        return 0
    async with _ACTIVE_SESSION_CANCELS_LOCK:
        events = list(_ACTIVE_SESSION_CANCELS.get(key, ()))
    for ev in events:
        ev.set()
    return len(events)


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
    return service.extra.get("_entry_api") == "openai_audio_transcriptions"


def _is_tts_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "openai_audio_speech"


def _is_graph_service(service: ServiceDefinition) -> bool:
    return _is_graph_route(service)


def _is_vla_service(service: ServiceDefinition) -> bool:
    return _is_graph_route(service)


def _is_graph_route(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "openai_chat"


def _is_realtime_only_service(service: ServiceDefinition) -> bool:
    return service.extra.get("_entry_api") == "openai_realtime"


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
    timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    request_body = _build_tts_request(payload)
    async with native_http.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=request_body, allow_redirects=False) as resp:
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
        timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
        request_body = _build_tts_request(payload, stream=True)
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=request_body, allow_redirects=False) as resp:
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
    except native_http.ClientError as exc:
        yield _openai_error_sse(
            f"TTS backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _request_standard_transcription(
    target_url: str, payload: Dict[str, Any]
) -> Tuple[int, Dict[str, Any]]:
    """Send chat-attached audio to the backend's OpenAI transcription route."""

    source = ""
    for message in payload.get("messages", []):
        for part in message.get("content", []) if isinstance(message, dict) else []:
            if isinstance(part, dict) and part.get("type") == "audio_url":
                node = part.get("audio_url")
                source = str(node.get("url") or "") if isinstance(node, dict) else ""
                if source:
                    break
        if source:
            break
    if not source:
        raise ValueError("ASR request requires an audio_url input")
    mime = "audio/wav"
    if source.startswith("data:"):
        header, encoded = source.split(",", 1)
        if ";base64" not in header:
            raise ValueError("audio data URL must use base64 encoding")
        mime = header[5:].split(";", 1)[0] or mime
        audio = base64.b64decode(encoded, validate=True)
    else:
        parsed = urlparse(source)
        if parsed.scheme == "file":
            upload_root = UPLOAD_DIR.resolve()
            candidate = Path(unquote(parsed.path)).resolve()
            if not candidate.is_relative_to(upload_root) or not candidate.is_file():
                raise ValueError("file:// audio_url must reference a file under WebUI uploads")
            audio = await asyncio.to_thread(candidate.read_bytes)
        elif parsed.scheme in {"http", "https"} and _is_proxy_target_allowed(source):
            audio, mime = await _fetch_allowed_audio(source, default_mime=mime)
        else:
            raise ValueError("audio_url must be a data URL or an allowed local URL")
    if not audio:
        raise ValueError("audio file is empty")
    if len(audio) > MAX_ASR_UPLOAD_BYTES:
        raise ValueError(f"audio file exceeds {MAX_ASR_UPLOAD_BYTES}-byte limit")
    form = native_http.FormData()
    form.add_field("file", audio, filename="audio.wav", content_type=mime)
    form.add_field("model", str(payload.get("model") or ""))
    language = str(payload.get("language") or "").strip()
    if language and language.lower() != "auto":
        form.add_field("language", language)
    temperature = payload.get("temperature")
    if temperature is None and isinstance(payload.get("sampling_params"), dict):
        temperature = payload["sampling_params"].get("temperature")
    if temperature is not None:
        form.add_field("temperature", str(temperature))
    timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    async with native_http.ClientSession(timeout=timeout) as session:
        async with session.post(target_url, data=form, allow_redirects=False) as response:
            result = await response.json(content_type=None)
            return response.status, result


async def _fetch_allowed_audio(source: str, *, default_mime: str) -> Tuple[bytes, str]:
    timeout = native_http.ClientTimeout(
        total=DEFAULT_AUDIO_FETCH_TIMEOUT_S, sock_connect=10
    )
    current_url = source
    async with native_http.ClientSession(timeout=timeout) as session:
        for _ in range(DEFAULT_AUDIO_MAX_REDIRECTS + 1):
            if not _is_proxy_target_allowed(current_url):
                raise ValueError("audio_url redirect target is blocked by proxy allowlist")
            async with session.get(current_url, allow_redirects=False) as response:
                if response.status in {301, 302, 303, 307, 308}:
                    location = str(response.headers.get("Location") or "").strip()
                    if not location:
                        raise ValueError("audio_url redirect missing Location header")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                content = getattr(response, "content", None)
                if content is not None and hasattr(content, "iter_any"):
                    async for chunk in content.iter_any():
                        total += len(chunk)
                        if total > MAX_ASR_UPLOAD_BYTES:
                            raise ValueError(
                                f"audio file exceeds {MAX_ASR_UPLOAD_BYTES}-byte limit"
                            )
                        chunks.append(chunk)
                    audio = b"".join(chunks)
                else:
                    audio = await response.read()
                    if len(audio) > MAX_ASR_UPLOAD_BYTES:
                        raise ValueError(
                            f"audio file exceeds {MAX_ASR_UPLOAD_BYTES}-byte limit"
                        )
                mime = response.headers.get("Content-Type", default_mime).split(";", 1)[0]
                return audio, mime
    raise ValueError("audio_url exceeded maximum redirect hops")


async def _proxy_audio_transcription(
    target_url: str,
    *,
    audio: bytes,
    filename: str,
    mime_type: str,
    model: str,
    language: str,
    temperature: float,
) -> Tuple[int, bytes, str]:
    form = native_http.FormData()
    form.add_field("file", audio, filename=filename, content_type=mime_type)
    form.add_field("model", model)
    form.add_field("language", language)
    form.add_field("response_format", "json")
    form.add_field("temperature", str(temperature))
    timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    async with native_http.ClientSession(timeout=timeout) as session:
        async with session.post(target_url, data=form, allow_redirects=False) as response:
            return (
                response.status,
                await response.read(),
                response.headers.get("Content-Type", "application/json"),
            )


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
    timeout = native_http.ClientTimeout(total=10)
    entry_url = catalog_backend.entry_url
    target = f"{entry_url}/v1/models"
    if not _is_proxy_target_allowed(target):
        return (
            403,
            {
                "error": {
                    "message": "Entry target blocked by allowlist",
                    "type": "invalid_request_error",
                }
            },
        )
    try:
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.get(target, allow_redirects=False) as resp:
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
    target_url: str,
    payload: Dict[str, Any],
) -> AsyncIterator[bytes]:
    timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    try:
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.post(target_url, json=payload, allow_redirects=False) as resp:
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
    except native_http.ClientError as exc:
        yield _openai_error_sse(
            f"backend connection failed: {exc}",
            error_type="api_connection_error",
            code="api_connection_error",
        )


async def _cancelable_stream(
    stream: AsyncIterator[bytes],
    cancel_token: Optional[Tuple[Tuple[str, str], asyncio.Event]],
) -> AsyncIterator[bytes]:
    cancel_event = cancel_token[1] if cancel_token is not None else None
    stream_iter = stream.__aiter__()
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return
            next_task = asyncio.create_task(stream_iter.__anext__())
            if cancel_event is None:
                try:
                    chunk = await next_task
                except StopAsyncIteration:
                    return
            else:
                cancel_task = asyncio.create_task(cancel_event.wait())
                done, pending = await asyncio.wait(
                    {next_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if cancel_task in done and cancel_event.is_set():
                    return
                try:
                    chunk = next_task.result()
                except StopAsyncIteration:
                    return
            yield chunk
    finally:
        aclose = getattr(stream_iter, "aclose", None)
        if callable(aclose):
            await aclose()
        await _unregister_session_cancel(cancel_token)


async def _request_openai_completion(
    target_url: str, payload: Dict[str, Any]
) -> Tuple[int, bytes, str]:
    timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    async with native_http.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=payload, allow_redirects=False) as resp:
            body = await resp.read()
            return resp.status, body, resp.content_type or "application/json"


@app.get("/api/models")
@app.get("/v1/models")
async def api_models() -> JSONResponse:
    payload = await _catalog_models_payload()
    if payload["data"]:
        return JSONResponse(payload)
    status, backend_payload = await _fetch_backend_models()
    return JSONResponse(backend_payload, status_code=status)


@app.get("/api/health")
async def health(request: Request) -> JSONResponse:
    if _AUTH_TOKEN and not is_auth_valid(extract_auth_token(request.headers), _AUTH_TOKEN):
        return JSONResponse({"ok": True, "auth_required": True})
    backend_ok = False
    entry_url = catalog_backend.entry_url
    detail: Dict[str, Any] = {"entry_url": entry_url}
    target = f"{entry_url}/health"
    if not _is_proxy_target_allowed(target):
        detail["error"] = "Entry target blocked by allowlist"
        return JSONResponse({"ok": True, "backend_ok": False, **detail})
    try:
        timeout = native_http.ClientTimeout(total=1.5)
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.get(target, allow_redirects=False) as resp:
                backend_ok = resp.status == 200
                if backend_ok:
                    detail["backend"] = await resp.json(content_type=None)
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
        candidate = EntryCatalogBackend.normalize_entry_url(entry_url)
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    current_entry = getattr(catalog_backend, "entry_url", "").rstrip("/")
    if not _ALLOW_ENTRY_SWITCH and candidate != current_entry:
        return JSONResponse(
            {
                "error": "Changing Entry URL at runtime is disabled (OMNI_WEBUI_ALLOW_ENTRY_SWITCH=0)"
            },
            status_code=403,
        )
    if not _is_entry_target_allowed(candidate):
        return JSONResponse(
            {"error": "Entry target blocked by allowlist"}, status_code=403
        )
    try:
        normalized = await catalog_backend.set_entry_url(candidate)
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
    if entry_url is None:
        return JSONResponse(
            {
                "entry_url": catalog_backend.entry_url,
                "allow_entry_switch": _ALLOW_ENTRY_SWITCH,
                "auth_required": bool(_AUTH_TOKEN),
            }
        )
    return JSONResponse(
        {"error": "Use POST or PUT /api/entry to change entry_url"},
        status_code=405,
        headers={"Allow": "GET, POST, PUT"},
    )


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
    if _AUTH_TOKEN:
        ws_headers = getattr(websocket, "headers", None) or {}
        provided_token = extract_auth_token(
            ws_headers, websocket.query_params, allow_query=True
        )
        if not is_auth_valid(provided_token, _AUTH_TOKEN):
            await websocket.send_json(
                {
                    "type": "error",
                    "message": "WebUI authentication required",
                    "fatal": True,
                }
            )
            await websocket.close(code=1008, reason="authentication required")
            return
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

    timeout = native_http.ClientTimeout(
        total=None,
        connect=float(
            os.environ.get(
                "OMNI_WEBUI_REALTIME_CONNECT_TIMEOUT", str(DEFAULT_REALTIME_CONNECT_TIMEOUT_S)
            )
        ),
        sock_connect=float(
            os.environ.get(
                "OMNI_WEBUI_REALTIME_CONNECT_TIMEOUT", str(DEFAULT_REALTIME_CONNECT_TIMEOUT_S)
            )
        ),
    )
    max_message_size = int(
        os.environ.get(
            "OMNI_WEBUI_REALTIME_MAX_MESSAGE_BYTES", str(DEFAULT_REALTIME_MAX_MESSAGE_BYTES)
        )
    )
    try:
        async with native_http.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(
                target,
                heartbeat=DEFAULT_REALTIME_WS_HEARTBEAT_S,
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
                        if message.type == native_http.WSMsgType.TEXT:
                            await websocket.send_text(message.data)
                        elif message.type == native_http.WSMsgType.BINARY:
                            await websocket.send_bytes(message.data)
                        elif message.type in {
                            native_http.WSMsgType.CLOSE,
                            native_http.WSMsgType.CLOSED,
                            native_http.WSMsgType.ERROR,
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
    except (native_http.ClientError, asyncio.TimeoutError) as exc:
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
        except native_http.ClientError as exc:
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
        try:
            status_code, result = await _request_standard_transcription(
                f"{service.base_url}/v1/audio/transcriptions", payload
            )
        except ValueError as exc:
            return _openai_error_response(
                str(exc),
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_asr_request",
            )
        except (native_http.ClientError, json.JSONDecodeError, StreamProtocolError) as exc:
            return _openai_error_response(
                f"ASR backend request failed: {exc}",
                status_code=502,
                error_type="api_connection_error",
                code="api_connection_error",
            )
        if status_code != 200:
            return JSONResponse(result, status_code=status_code)
        text = str(result.get("text") or "")
        completion = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model.model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
        }
        if stream:
            async def transcription_events() -> AsyncIterator[bytes]:
                yield _openai_text_chunk(model.model_id, text)
                yield _openai_text_chunk(model.model_id, "", finish=True)
                yield b"data: [DONE]\n\n"
            return StreamingResponse(
                transcription_events(), media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(completion)
    target_url = f"{service.base_url}/v1/chat/completions"

    if stream:
        cancel_token = await _register_session_cancel(session_id, _client_namespace(request))
        return StreamingResponse(
            _cancelable_stream(_stream_openai_completion(target_url, payload), cancel_token),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    cancel_token = await _register_session_cancel(session_id, _client_namespace(request))
    try:
        if cancel_token is None:
            status_code, body, content_type = await _request_openai_completion(
                target_url, payload
            )
        else:
            req_task = asyncio.create_task(_request_openai_completion(target_url, payload))
            cancel_task = asyncio.create_task(cancel_token[1].wait())
            done, pending = await asyncio.wait(
                {req_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if cancel_task in done and cancel_token[1].is_set():
                return _openai_error_response(
                    "request interrupted by client",
                    status_code=499,
                    error_type="request_cancelled",
                    code="interrupted",
                )
            status_code, body, content_type = req_task.result()
    except native_http.ClientError as exc:
        return _openai_error_response(
            f"backend connection failed: {exc}",
            status_code=502,
            error_type="api_connection_error",
            code="api_connection_error",
        )
    finally:
        await _unregister_session_cancel(cancel_token)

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
    try:
        status_code, body, content_type = await _proxy_audio_transcription(
            f"{service.base_url}/v1/audio/transcriptions",
            audio=audio,
            filename=file.filename or "audio.wav",
            mime_type=mime_type,
            model=resolved_model.model_id,
            language=normalized_language,
            temperature=float(temperature),
        )
        return Response(
            content=body,
            status_code=status_code,
            media_type=content_type.split(";", 1)[0],
        )
    except native_http.ClientError as exc:
        return _openai_error_response(
            f"ASR backend request failed: {exc}",
            status_code=502,
            error_type="api_connection_error",
            code="api_connection_error",
        )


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

    cancelled_count = await _trigger_session_cancels(session_id, client_namespace)
    return JSONResponse(
        {
            "ok": True,
            "service_id": service.service_id,
            "session_id": session_id,
            "cancelled_requests": cancelled_count,
        }
    )


_DEFAULT_TIMELINE_URL = f"{BACKEND_URL}/timeline"
_TIMELINE_PROFILE_DIR = Path(
    os.environ.get("OMNI_WEBUI_TIMELINE_PROFILE_DIR", DEFAULT_TIMELINE_PROFILE_DIR)
)


def _resolve_entry_base(entry_url: Optional[str] = None) -> str:
    raw = (entry_url or "").strip()
    for _ in range(3):
        decoded = unquote(raw)
        if decoded == raw:
            break
        raw = decoded
    raw = raw.strip()
    if not raw:
        return catalog_backend.entry_url.rstrip("/")
    return validate_origin_url(raw, allow_port_shorthand=False)


async def _proxy_entry_resource_get(
    path: str,
    *,
    entry_url: Optional[str] = None,
    require_schema: Optional[str] = None,
    unavailable_error: Optional[str] = None,
    timeout_s: float = 10.0,
) -> JSONResponse:
    try:
        base = _resolve_entry_base(entry_url)
    except ValueError:
        return JSONResponse({"ok": False, "error": "Entry target blocked by proxy allowlist"}, status_code=403)
    target = base + path
    if not _is_proxy_target_allowed(target):
        return JSONResponse({"ok": False, "error": "Entry target blocked by proxy allowlist"}, status_code=403)
    try:
        async with native_http.ClientSession(timeout=native_http.ClientTimeout(total=timeout_s)) as session:
            async with session.get(target, allow_redirects=False) as response:
                data = await response.json(content_type=None)
                schema_ok = require_schema is None or (isinstance(data, dict) and data.get("schema") == require_schema)
                ok = response.status == 200 and isinstance(data, dict) and schema_ok and data.get("success") is True
                if not ok and unavailable_error:
                    return JSONResponse({"ok": False, "error": unavailable_error, "entry_url": base}, status_code=502)
                return JSONResponse(
                    {"ok": ok, "entry_url": base, "data": data},
                    status_code=200 if ok else 502,
                    headers={"Cache-Control": "no-store"},
                )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


async def _proxy_entry_resource_post(
    request: Request,
    path: str,
    *,
    ok_statuses: Tuple[int, ...] = (200,),
    default_error: str = "request failed",
    timeout_s: float = 10.0,
) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"ok": False, "error": "request body must be an object"}, status_code=400)
    try:
        base = _resolve_entry_base(payload.pop("entry_url", None))
    except ValueError:
        return JSONResponse({"ok": False, "error": "Entry target blocked by proxy allowlist"}, status_code=403)
    target = base + path
    if not _is_proxy_target_allowed(target):
        return JSONResponse({"ok": False, "error": "Entry target blocked by proxy allowlist"}, status_code=403)
    try:
        async with native_http.ClientSession(timeout=native_http.ClientTimeout(total=timeout_s)) as session:
            async with session.post(target, json=payload, allow_redirects=False) as response:
                data = await response.json(content_type=None)
                ok = response.status in ok_statuses and isinstance(data, dict) and data.get("success") is True
                status = response.status if ok else (response.status if 400 <= response.status < 600 else 502)
                return JSONResponse(
                    {
                        "ok": ok,
                        "entry_url": base,
                        "data": data,
                        "error": None if ok else (data.get("error") if isinstance(data, dict) else default_error),
                    },
                    status_code=status,
                    headers={"Cache-Control": "no-store"},
                )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/resources")
async def api_resources(entry_url: Optional[str] = None) -> JSONResponse:
    """Thin proxy to any reachable Entry's native resource monitor."""
    return await _proxy_entry_resource_get(
        "/resources/snapshot",
        entry_url=entry_url,
        require_schema="resources/v1",
        unavailable_error="Entry resource monitor unavailable",
    )


@app.post("/api/resources/convert")
async def api_resources_convert(request: Request) -> JSONResponse:
    """Submit a dynamic role conversion plan to any reachable Entry."""
    return await _proxy_entry_resource_post(
        request,
        "/resources/convert",
        ok_statuses=(200, 202),
        default_error="conversion failed",
        timeout_s=15.0,
    )


@app.get("/api/resources/operations")
async def api_resources_operations(entry_url: Optional[str] = None) -> JSONResponse:
    """Query active/recent resource conversion operations via any reachable Entry."""
    return await _proxy_entry_resource_get("/resources/operations", entry_url=entry_url)


@app.post("/api/resources/operations/control")
async def api_resources_operations_control(request: Request) -> JSONResponse:
    """Control an active resource conversion (force_teardown / abort) via Entry."""
    return await _proxy_entry_resource_post(
        request, "/resources/operations", default_error="operation control failed"
    )


@app.get("/api/resources/scheduling")
async def api_resources_scheduling_get(entry_url: Optional[str] = None) -> JSONResponse:
    """Read active cluster scheduling / load-vs-affinity configuration from Entry."""
    return await _proxy_entry_resource_get("/resources/scheduling", entry_url=entry_url)


@app.post("/api/resources/scheduling")
async def api_resources_scheduling_post(request: Request) -> JSONResponse:
    """Update cluster scheduling / load-vs-affinity configuration via Entry."""
    return await _proxy_entry_resource_post(
        request, "/resources/scheduling", default_error="scheduling update failed"
    )


@app.get("/api/resources/cluster-policy")
async def api_resources_cluster_policy_get(entry_url: Optional[str] = None) -> JSONResponse:
    """Read active cluster pool & ratio allocation policy from Entry."""
    return await _proxy_entry_resource_get("/resources/cluster_policy", entry_url=entry_url)


@app.post("/api/resources/cluster-policy")
async def api_resources_cluster_policy_post(request: Request) -> JSONResponse:
    """Update cluster allocation mode (manual / ratio_auto), grace window, and group quotas via Entry."""
    return await _proxy_entry_resource_post(
        request, "/resources/cluster_policy", default_error="cluster policy update failed"
    )


@app.get("/api/resources/versions")
async def api_resources_versions_get(entry_url: Optional[str] = None) -> JSONResponse:
    """Read cluster multi-version rolling-update status via Entry."""
    return await _proxy_entry_resource_get("/resources/versions", entry_url=entry_url)


@app.post("/api/resources/versions/transition")
async def api_resources_versions_transition(request: Request) -> JSONResponse:
    """Transition or purge a registered service version via Entry."""
    return await _proxy_entry_resource_post(
        request, "/resources/versions/transition", default_error="version transition failed"
    )


def _timeline_profile_file(name: str) -> Optional[Path]:
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    if not (name.endswith(".json") or name.endswith(".txt")):
        return None
    root = _TIMELINE_PROFILE_DIR.resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


def _parse_json_object_response(text: str, status: int) -> Dict[str, Any]:
    try:
        parsed = json.loads(text)
    except Exception:
        return {
            "success": False,
            "error": f"upstream returned non-JSON response (http {status})",
        }
    if not isinstance(parsed, dict):
        return {
            "success": False,
            "error": f"upstream returned unexpected JSON payload (http {status})",
        }
    return parsed


@app.get("/api/timeline")
async def api_timeline(url: Optional[str] = None) -> JSONResponse:
    entry_base = _resolve_entry_base()
    try:
        target = resolve_fixed_path_target(
            url,
            entry_base=entry_base,
            endpoint_path="/timeline",
            accepted_paths=("/", "/timeline"),
        )
    except ValueError:
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": str(url or ""),
            },
            status_code=403,
        )
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = native_http.ClientTimeout(total=10)
    try:
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.get(target, allow_redirects=False) as resp:
                text = await resp.text()
                data = _parse_json_object_response(text, resp.status)
                return JSONResponse(
                    {
                        "ok": resp.status == 200 and data.get("success") is not False,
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
    entry_base = _resolve_entry_base()
    trace_id = trace_id.strip()
    try:
        target = resolve_fixed_path_target(
            url,
            entry_base=entry_base,
            endpoint_path="/timeline/request",
            accepted_paths=("/", "/timeline", "/timeline/request"),
        )
    except ValueError:
        return JSONResponse(
            {
                "ok": False,
                "error": "request timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": str(url or ""),
            },
            status_code=403,
        )
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "request timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = native_http.ClientTimeout(total=10)
    try:
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.get(
                target,
                params={"trace_id": trace_id},
                allow_redirects=False,
            ) as resp:
                text = await resp.text()
                data = _parse_json_object_response(text, resp.status)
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
    entry_base = _resolve_entry_base()
    try:
        body = await request.json()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"invalid JSON: {exc}"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "request body must be an object"}, status_code=400)
    output_path = None
    if str(body.get("action") or "").lower() == "stop":
        output_dir = str(_TIMELINE_PROFILE_DIR)
        output_path = str(
            Path(output_dir)
            / f"timeline-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}.json"
        )
        body["output_path"] = output_path
    raw_url = str(body.pop("url", "") or "").strip()
    try:
        target = resolve_fixed_path_target(
            raw_url,
            entry_base=entry_base,
            endpoint_path="/timeline/profile",
            accepted_paths=("/", "/timeline", "/timeline/profile"),
        )
    except ValueError:
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": raw_url,
            },
            status_code=403,
        )
    if not _is_proxy_target_allowed(target):
        return JSONResponse(
            {
                "ok": False,
                "error": "timeline target is blocked by OMNI_WEBUI_PROXY_ALLOWED_HOSTS",
                "url": target,
            },
            status_code=403,
        )
    timeout = native_http.ClientTimeout(total=30)
    try:
        async with native_http.ClientSession(timeout=timeout) as sess:
            async with sess.post(target, json=body, allow_redirects=False) as resp:
                text = await resp.text()
                data = _parse_json_object_response(text, resp.status)
                if output_path:
                    data["output_path"] = output_path
                    data["output_dir"] = str(Path(output_path).parent)
                    data["download_url"] = f"api/timeline/profile/download/{Path(output_path).name}"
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


@app.get("/api/timeline/profile/download/{filename}")
async def api_timeline_profile_download(filename: str):
    path = await asyncio.to_thread(_timeline_profile_file, filename)
    if path is None:
        return JSONResponse({"error": "timeline report not found"}, status_code=404)
    return FileResponse(path, filename=path.name, media_type="application/json")


@app.get("/api/timeline/default")
async def api_timeline_default() -> JSONResponse:
    return JSONResponse({"url": f"{_resolve_entry_base()}/timeline"})

@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...), kind: str = Form("file")
) -> JSONResponse:
    raw_suffix = Path(file.filename or "").suffix
    suffix = raw_suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,12}", raw_suffix) else _suffix_for_kind(kind)
    name = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}{suffix}"
    target = UPLOAD_DIR / name
    total_bytes = 0
    chunks: list[bytes] = []
    try:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    {"ok": False, "error": f"upload exceeds {MAX_UPLOAD_BYTES}-byte limit"},
                    status_code=413,
                )
            chunks.append(chunk)
    finally:
        await file.close()
    await asyncio.to_thread(target.write_bytes, b"".join(chunks))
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


from .video_api import install_video_routes
import sys

install_video_routes(app, sys.modules[__name__])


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
        timeout = native_http.ClientTimeout(total=None, sock_read=None, sock_connect=10)
        async with native_http.ClientSession(timeout=timeout) as sess:
            if not gradio_model:
                async with sess.get(f"{BACKEND_URL}/v1/models", allow_redirects=False) as models_resp:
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
                f"{BACKEND_URL}/v1/chat/completions", json=payload, allow_redirects=False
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


def _profiler_trace_files():
    root = PROFILER_DIR.resolve()
    files = {}
    if root.is_dir():
        for path in root.rglob("*"):
            if not (path.name.endswith(".json") or path.name.endswith(".json.gz")):
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            relative = str(path.relative_to(root))
            trace_id = hashlib.sha256(relative.encode()).hexdigest()[:24]
            files[trace_id] = (resolved, relative)
    return files


@app.get("/api/profiler/traces")
async def api_profiler_traces():
    def listing():
        rows = []
        for trace_id, (path, relative) in _profiler_trace_files().items():
            try:
                stat = path.stat()
            except OSError:
                continue
            rows.append({"id": trace_id, "name": relative,
                         "size": stat.st_size, "modified": stat.st_mtime})
        return sorted(rows, key=lambda row: row["modified"], reverse=True)
    return {"traces": await asyncio.to_thread(listing), "directory": str(PROFILER_DIR)}


@app.get("/api/profiler/traces/{trace_id}")
async def api_profiler_trace(trace_id: str):
    item = (await asyncio.to_thread(_profiler_trace_files)).get(trace_id)
    if item is None:
        return JSONResponse({"error": "trace not found"}, status_code=404)
    path, _ = item
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.post("/api/profiler/control")
async def api_profiler_control(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON"}, status_code=400)
    if not isinstance(body, dict) or body.get("action") not in ("start", "stop"):
        return JSONResponse({"ok": False, "error": "action must be start or stop"}, status_code=400)
    action = body["action"]
    try:
        base = _resolve_entry_base(body.get("url"))
    except ValueError:
        return JSONResponse({"ok": False, "error": "invalid Entry URL"}, status_code=400)
    parsed = urlparse(base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
        return JSONResponse({"ok": False, "error": "invalid Entry URL"}, status_code=400)
    target = base + "/profiler"
    if not _is_proxy_target_allowed(target):
        return JSONResponse({"ok": False, "error": "Entry target blocked by proxy allowlist"}, status_code=403)
    session_id = body.get("session")
    if action == "start" and not session_id:
        session_id = "profiler-" + uuid.uuid4().hex
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", session_id):
        return JSONResponse({"ok": False, "error": "valid session is required"}, status_code=400)
    options = {"action": action, "session": session_id}
    if action == "start":
        duration = body.get("duration_s", 10)
        activities = body.get("activities", ["CPU", "GPU"])
        if type(duration) not in (int, float) or not 0 < duration <= 120:
            return JSONResponse({"ok": False, "error": "duration_s must be > 0 and <= 120"}, status_code=400)
        if not isinstance(activities, list) or not activities or any(a not in ("CPU", "GPU", "NPU") for a in activities):
            return JSONResponse({"ok": False, "error": "activities must contain CPU, GPU, and/or NPU"}, status_code=400)
        options = {**options, "duration_s": duration, "activities": activities,
                   "with_stack": False, "record_shapes": False,
                   "output_dir": str(PROFILER_DIR),
                   "profile_prefix": "webui-" + uuid.uuid4().hex}
    try:
        async with native_http.ClientSession(timeout=native_http.ClientTimeout(total=270)) as session:
            async with session.post(target, json=options, allow_redirects=False) as response:
                data = await response.json(content_type=None)
                ok = response.status == 200 and isinstance(data, dict) and data.get("success") is True
                return JSONResponse({"ok": ok, "data": data, "directory": str(PROFILER_DIR)},
                                    status_code=200 if ok else 502)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OMNI_WEBUI_PORT", str(DEFAULT_WEBUI_PORT)))
    uvicorn.run(app, host="0.0.0.0", port=port)
