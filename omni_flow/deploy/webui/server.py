"""FastAPI + Gradio bridge to the omni_flow streaming backend.

Routes
------
GET  /                → custom HTML/JS single-page UI (text/audio/image/video → streaming text+audio)
POST /api/chat        → proxy to backend /request (name=send_request), pass-through NDJSON stream
POST /api/interrupt   → proxy to backend /request (name=interrupt_or_abort) for the same session_id
POST /api/upload      → save uploaded file under uploads/, return its absolute path
GET  /api/health      → reports backend reachability
GET  /gradio          → optional Gradio fallback UI (text-only)

Backend URL is read from env ``OMNI_BACKEND_URL`` (default ``http://127.0.0.1:8181``).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import aiohttp
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles


BACKEND_URL = os.environ.get("OMNI_BACKEND_URL", "http://127.0.0.1:8181").rstrip("/")
WEBUI_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBUI_DIR / "static"
UPLOAD_DIR = WEBUI_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="omni_flow webui")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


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
    return JSONResponse({"ok": True, "backend_ok": backend_ok, **detail})


# ── Chat (NDJSON pass-through) ────────────────────────────────────────────────


def _build_send_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Map the browser's lightweight body to the backend's full envelope.

    Browser sends::

        {
          "session_id": "...",
          "messages": [...],
          "sampling_params": {...}
        }

    Backend expects ``input_params.input_request`` to contain OpenAI-style
    messages plus sampling_params. See
    ``omni_flow/examples/deepseek_v2_llm_only/entry.py:33-146`` and
    ``omni_flow/compute_flow/llm/preprocess.py:_parse_request``.
    """
    session_id = payload.get("session_id") or str(uuid.uuid4())
    messages = payload.get("messages") or []
    sampling_params = payload.get("sampling_params") or {"max_new_tokens": 512}
    input_request: Dict[str, Any] = {
        "messages": messages,
        "sampling_params": sampling_params,
    }
    if payload.get("raw_text"):
        input_request["raw_text"] = True
    if payload.get("step") is not None:
        input_request["step"] = payload["step"]
    return {
        "name": "send_request",
        "meta": {"session_id": session_id},
        "input_params": {"input_request": input_request},
    }


def _build_interrupt_request(session_id: str) -> Dict[str, Any]:
    return {
        "name": "interrupt_or_abort",
        "meta": {"session_id": session_id},
        "input_params": {"interrupt": True},
    }


async def _proxy_ndjson(body: Dict[str, Any]) -> AsyncIterator[bytes]:
    """Forward POST /request and stream NDJSON lines back unchanged."""
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(
                f"{BACKEND_URL}/request",
                json=body,
                headers={"Content-Type": "application/json"},
            ) as resp:
                if resp.status != 200:
                    err = await resp.text()
                    yield (
                        json.dumps(
                            {"kind": "error", "data": f"backend status={resp.status} body={err}"}
                        )
                        + "\n"
                    ).encode("utf-8")
                    return
                async for raw_line in resp.content:
                    if raw_line:
                        yield raw_line
    except aiohttp.ClientError as e:
        yield (
            json.dumps({"kind": "error", "data": f"backend connection failed: {e}"})
            + "\n"
        ).encode("utf-8")


@app.post("/api/chat")
async def api_chat(request: Request) -> StreamingResponse:
    payload = await request.json()
    body = _build_send_request(payload)
    return StreamingResponse(
        _proxy_ndjson(body),
        media_type="application/x-ndjson",
        headers={"X-Session-Id": body["meta"]["session_id"]},
    )


@app.post("/api/interrupt")
async def api_interrupt(request: Request) -> JSONResponse:
    payload = await request.json()
    session_id = payload.get("session_id")
    if not session_id:
        return JSONResponse({"ok": False, "error": "missing session_id"}, status_code=400)
    body = _build_interrupt_request(session_id)
    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(f"{BACKEND_URL}/request", json=body) as resp:
                # Interrupt route is also NDJSON; we just collect the first
                # finish frame and report ok.
                lines = []
                async for raw in resp.content:
                    lines.append(raw.decode("utf-8", errors="replace"))
                return JSONResponse({"ok": resp.status == 200, "lines": lines})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


# ── Upload ────────────────────────────────────────────────────────────────────


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), kind: str = Form("file")) -> JSONResponse:
    """Save uploaded blob and return paths usable by the backend.

    sglang ``process_content_for_template_format`` accepts ``image_url`` /
    ``audio_url`` / ``video_url`` whose ``url`` field can be:
      * http(s):// — fetched by sglang
      * file:///abs/path — read from local FS (the backend process must
        share the same FS as the UI, true here since we run on the same host)
      * data:<mime>;base64,... — inlined

    We default to ``file://`` because uploaded media can be large and we want
    to avoid re-encoding to base64 on every turn.
    """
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
            "served_url": f"/uploads/{name}",
            "kind": kind,
        }
    )


def _suffix_for_kind(kind: str) -> str:
    return {
        "image": ".png",
        "audio": ".wav",
        "video": ".mp4",
    }.get(kind, "")


# ── Optional Gradio fallback UI ───────────────────────────────────────────────


def _build_gradio_app():
    """Lightweight Gradio chat (text-only) for sanity checks. Mounted at /gradio.

    Kept tiny on purpose: full multimodal + streaming audio playback lives in
    the custom HTML/JS UI at ``/``. This page is mainly so users can verify
    the backend pipe without touching the browser audio stack.
    """
    try:
        import gradio as gr
    except ImportError:
        return None

    async def _chat(message, history, session_id_state):
        if not session_id_state:
            session_id_state = str(uuid.uuid4())
        msgs = []
        for h in history or []:
            if isinstance(h, dict) and h.get("role") and h.get("content"):
                msgs.append(h)
        msgs.append({"role": "user", "content": message})
        body = _build_send_request(
            {
                "session_id": session_id_state,
                "messages": msgs,
                "sampling_params": {"max_new_tokens": 256, "temperature": 0.7},
            }
        )
        acc = ""
        async for raw in _proxy_ndjson(body):
            for line in raw.decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("kind") == "wait":
                    chunk = (obj.get("data") or {}).get("output_text")
                    if chunk:
                        acc += str(chunk)
                        yield acc, session_id_state
                elif obj.get("kind") == "finish":
                    full = (obj.get("data") or {}).get("full_output_text")
                    if full:
                        acc = full
                    yield acc, session_id_state
                    return
                elif obj.get("kind") == "error":
                    yield acc + f"\n[error] {obj.get('data')}", session_id_state
                    return

    with gr.Blocks(title="omni_flow (debug)") as demo:
        gr.Markdown("### omni_flow Gradio fallback (text-only, for debug)")
        sid = gr.State("")
        chat = gr.ChatInterface(_chat, additional_inputs=[sid], additional_outputs=[sid])
    return demo


_gradio_demo = _build_gradio_app()
if _gradio_demo is not None:
    import gradio as gr  # noqa: E402

    app = gr.mount_gradio_app(app, _gradio_demo, path="/gradio")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OMNI_WEBUI_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
