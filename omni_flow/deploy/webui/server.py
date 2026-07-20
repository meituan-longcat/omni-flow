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
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple
from urllib.parse import unquote, urlparse

from .catalog import CatalogBackend, CatalogIssue, ModelDefinition, ServiceDefinition

import aiohttp
from fastapi import FastAPI, File, Form, Request, UploadFile
from omni_flow.utils import logging
from omni_flow.utils.openai_shim import log_openai_request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles


logger = logging.getLogger(__name__)

BACKEND_URL = os.environ.get("OMNI_BACKEND_URL", "http://127.0.0.1:8181").rstrip("/")

WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
UPLOAD_DIR = WEBUI_DIR / "uploads"
REPO_ROOT = WEBUI_DIR.parent.parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_CATALOG_ROOTS = [REPO_ROOT / "omni_flow" / "examples"]
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

catalog_backend = CatalogBackend(
    repo_root=REPO_ROOT,
    default_roots=DEFAULT_CATALOG_ROOTS,
    backend_url=BACKEND_URL,
)

_DEFAULT_PROXY_ALLOWED_HOSTS = ["127.0.0.1", "localhost", "::1"]
_backend_host = (urlparse(BACKEND_URL).hostname or "").strip().lower()
if _backend_host:
    _DEFAULT_PROXY_ALLOWED_HOSTS.append(_backend_host)
_PROXY_ALLOWED_HOSTS = [
    item.strip().lower()
    for item in (os.environ.get("OMNI_WEBUI_PROXY_ALLOWED_HOSTS") or ",".join(_DEFAULT_PROXY_ALLOWED_HOSTS)).split(",")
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

app = FastAPI(title="omni_flow webui")


@app.middleware("http")
async def disable_webui_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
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
    payload = _openai_error_payload(message, error_type=error_type, code=code, param=param)
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode("utf-8")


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
        _SESSION_SERVICE_BINDINGS[key] = {
            "service_id": service_id,
            "model_id": model_id,
            "updated_at": now,
        }
        _prune_session_bindings_unlocked(now)


async def _get_bound_service_id(
    session_id: str, client_namespace: str = ""
) -> str:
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


def _route_issue_to_error(issue: CatalogIssue, model_id: str) -> Tuple[int, str, str, Optional[str]]:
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
    return 500, f"routing failed for model '{model_id}': {issue.message}", "server_error", None


async def _fetch_backend_models() -> Tuple[int, Dict[str, Any]]:
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(f"{BACKEND_URL}/v1/models") as resp:
                payload = await resp.json(content_type=None)
                return resp.status, payload
    except Exception as exc:
        return (
            502,
            {"error": {"message": f"model discovery failed: {exc}", "type": "api_connection_error"}},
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


async def _stream_openai_completion(target_url: str, payload: Dict[str, Any]) -> AsyncIterator[bytes]:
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
                        yield ("data: " + json.dumps(parsed, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode("utf-8")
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


async def _request_openai_completion(target_url: str, payload: Dict[str, Any]) -> Tuple[int, bytes, str]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(target_url, json=payload) as resp:
            body = await resp.read()
            return resp.status, body, resp.content_type or "application/json"


async def _request_interrupt(target_url: str, body: Dict[str, Any]) -> Tuple[int, list[str]]:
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
    detail: Dict[str, Any] = {"backend_url": BACKEND_URL}
    try:
        timeout = aiohttp.ClientTimeout(total=1.5)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(f"{BACKEND_URL}/health") as resp:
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


@app.get("/api/catalog")
async def api_catalog(force_reload: bool = False) -> JSONResponse:
    payload = await catalog_backend.get_catalog(force_reload=force_reload)
    return JSONResponse(payload)


@app.get("/api/catalog/status")
async def api_catalog_status(refresh: bool = False, reload: bool = False) -> JSONResponse:
    payload = await catalog_backend.get_status(refresh_probe=refresh, force_reload=reload)
    return JSONResponse(payload)


@app.post("/api/catalog/refresh")
@app.get("/api/catalog/refresh")
async def api_catalog_refresh() -> JSONResponse:
    payload = await catalog_backend.refresh()
    return JSONResponse(payload)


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
        status_code, message, error_type, param = _route_issue_to_error(issue_obj, model_id)
        return _openai_error_response(
            message,
            status_code=status_code,
            error_type=error_type,
            code=issue_obj.code,
            param=param,
        )

    payload = _apply_request_defaults(payload, service=service, model=model)
    session_id = _extract_session_id(payload)
    if session_id:
        await _bind_session_service(
            session_id,
            model.model_id,
            service.service_id,
            _client_namespace(request),
        )

    stream = bool(payload.get("stream", False))
    target_url = f"{service.base_url}/v1/chat/completions"

    if stream:
        return StreamingResponse(
            _stream_openai_completion(target_url, payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        status_code, body, content_type = await _request_openai_completion(target_url, payload)
    except aiohttp.ClientError as exc:
        return _openai_error_response(
            f"backend connection failed: {exc}",
            status_code=502,
            error_type="api_connection_error",
            code="api_connection_error",
        )

    return Response(content=body, status_code=status_code, media_type=content_type)


@app.post("/api/interrupt")
async def api_interrupt(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "request body must be valid JSON"}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"ok": False, "error": "request body must be a JSON object"}, status_code=400)

    forbidden = _check_forbidden_route_fields(payload)
    if forbidden:
        return JSONResponse({"ok": False, "error": f"forbidden routing field: {forbidden}"}, status_code=400)

    session_id = _extract_session_id(payload)
    model_id = str(payload.get("model") or "").strip()

    client_namespace = _client_namespace(request)
    service_id = await _get_bound_service_id(session_id, client_namespace)
    model: Optional[ModelDefinition] = None
    service: Optional[ServiceDefinition] = None

    if service_id:
        service = await catalog_backend.get_service(service_id)

    if service is None and model_id:
        model, service, _status, issue = await catalog_backend.resolve_model_route(model_id)
        if issue or not service:
            message = issue.message if issue else f"unable to resolve model '{model_id}'"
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
        if model is not None:
            await _bind_session_service(
                session_id, model.model_id, service.service_id, client_namespace
            )
        elif service_id:
            await _bind_session_service(
                session_id, "", service_id, client_namespace
            )

    body = _build_interrupt_request(session_id)
    target_url = f"{service.base_url}/request"

    try:
        status_code, lines = await _request_interrupt(target_url, body)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    return JSONResponse({"ok": status_code == 200, "service_id": service.service_id, "lines": lines})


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


@app.get("/api/timeline/default")
async def api_timeline_default() -> JSONResponse:
    return JSONResponse({"url": _DEFAULT_TIMELINE_URL})


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), kind: str = Form("file")) -> JSONResponse:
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
            async with sess.post(f"{BACKEND_URL}/v1/chat/completions", json=payload) as resp:
                result = await resp.json(content_type=None)
        if result.get("error"):
            error = result["error"]
            yield f"[error] {error.get('message', error)}", session_id_state
            return
        message = ((result.get("choices") or [{}])[0].get("message") or {})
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


_gradio_demo = _build_gradio_app()
if _gradio_demo is not None:
    import gradio as gr  # noqa: E402

    app = gr.mount_gradio_app(app, _gradio_demo, path="/gradio")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OMNI_WEBUI_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
