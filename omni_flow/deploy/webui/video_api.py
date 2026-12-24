"""Interactive video bridge over the Entry OpenAI Chat endpoint."""

import asyncio
import json
from pathlib import Path
import uuid

from omni_flow.utils.client import http as native_http
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from omni_flow.examples.solar_h3_pipeline.contracts import GRAPH_NAME, SCHEMA, VideoRequest
from omni_flow.examples.lingbot_world_v2_pipeline.contracts import (
    GRAPH_NAME as LINGBOT_GRAPH_NAME,
    CONTROL_GRAPH_NAME as LINGBOT_CONTROL_GRAPH_NAME,
    VideoRequest as LingBotVideoRequest,
)

VIDEO_GRAPHS = {GRAPH_NAME: (VideoRequest, "update_video_camera"),
                LINGBOT_GRAPH_NAME: (LingBotVideoRequest, LINGBOT_CONTROL_GRAPH_NAME)}


async def _iter_sse_lines(content):
    """Split arbitrarily chunked OpenAI SSE without StreamReader's line limit."""

    pending = b""
    async for chunk in content.iter_any():
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            yield line
    if pending:
        yield pending


def event_from_frame(frame):
    data = frame.get("data")
    if not isinstance(data, dict) or not ({"video_event", "video_started"} & set(data)):
        return None
    event = data.get("video_event", data.get("video_started"))
    if isinstance(event, str):
        event = json.loads(event)
    if not isinstance(event, dict) or event.get("schema") != SCHEMA:
        raise ValueError("invalid video event schema")
    return event


class VideoEventValidator:
    def __init__(self, generation_id):
        self.generation_id = generation_id
        self.sequence = self.frames = 0
        self.started = self.completed = False

    def accept(self, event):
        if event.get("generation_id") != self.generation_id:
            raise ValueError("video generation identity changed")
        if self.completed:
            raise ValueError("video data after completion")
        kind = event.get("type")
        if kind == "started":
            if self.started:
                raise ValueError("duplicate video start")
            self.started = True
        elif not self.started:
            raise ValueError("video event before start")
        elif kind == "segment":
            if event.get("sequence_no") != self.sequence or event.get("frame_start") != self.frames:
                raise ValueError("video segment order/frame offset differs")
            count = event.get("frame_count")
            if type(count) is not int or count < 1 or not isinstance(event.get("data"), str):
                raise ValueError("invalid video segment")
            self.frames += count
            self.sequence += 1
        elif kind == "completed":
            if self.sequence == 0 or event.get("frame_count") != self.frames or event.get("segment_count") != self.sequence:
                raise ValueError("incomplete video terminal summary")
            self.completed = True
        elif kind != "progress":
            raise ValueError("unknown video event type")


def install_video_routes(app, host):
    async def route(request):
        body = await request.json()
        if not isinstance(body, dict) or host._check_forbidden_route_fields(body):
            raise ValueError("invalid video request/routing fields")
        model_id, session_id = body.get("model"), body.get("session_id")
        if not isinstance(session_id, str) or not 1 <= len(session_id) <= 128:
            raise ValueError("session_id must contain 1–128 characters")
        model, service, _, issue = await host.catalog_backend.resolve_model_route(model_id)
        if issue or model is None or service is None:
            raise ValueError(issue.message if issue else "video service unavailable")
        graph_name = model.request_defaults.get("graph_name")
        if not host._is_graph_route(service) or graph_name not in VIDEO_GRAPHS:
            raise ValueError("selected model does not support streaming video")
        await host._bind_session_service(session_id, model.model_id, service.service_id,
                                         host._client_namespace(request))
        target = service.base_url.rstrip("/") + "/v1/chat/completions"
        allow_check = getattr(host, "_is_proxy_target_allowed", None)
        if callable(allow_check) and not allow_check(target):
            raise ValueError("video backend is blocked by proxy allowlist")
        return body, session_id, target, graph_name

    async def stream_response(target, session_id, video, graph_name, model_id):
        validator = VideoEventValidator(video.generation_id)
        finish = False
        line_number = 0
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": str(video.to_dict().get("prompt") or "")}],
            "graph_name": graph_name,
            "metadata": {"session_id": session_id},
            "omni_input": video.to_dict(),
            "timeout": 86400,
            "stream": True,
        }
        timeout = native_http.ClientTimeout(total=None, sock_connect=10, sock_read=1800)
        try:
            async with native_http.ClientSession(timeout=timeout) as client:
                async with client.post(target, json=payload, allow_redirects=False) as response:
                    if response.status != 200:
                        raise ValueError(f"video backend HTTP {response.status}: {(await response.text())[:512]}")
                    async for line in _iter_sse_lines(response.content):
                        text = line.decode() if isinstance(line, bytes) else str(line)
                        text = text.strip()
                        if not text or text.startswith(":"):
                            continue
                        if text.startswith("data:"):
                            text = text[5:].strip()
                        if text == "[DONE]":
                            finish = True
                            continue
                        line_number += 1
                        message = json.loads(text)
                        if "error" in message:
                            raise ValueError(str(message["error"]))
                        choice = (message.get("choices") or [{}])[0]
                        content = (choice.get("delta") or {}).get("content")
                        event = None
                        for part in content if isinstance(content, list) else []:
                            if isinstance(part, dict) and part.get("type") == "omni_event" and part.get("name") in {"video_event", "video_started"}:
                                event = part.get("data")
                        if event is not None:
                            validator.accept(event)
                            yield (json.dumps(event) + "\n").encode()
            if not finish:
                raise ValueError("video backend disconnected without finish")
            yield (json.dumps({"schema": SCHEMA, "type": "finish",
                               "generation_id": video.generation_id}) + "\n").encode()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield (json.dumps({"schema": SCHEMA, "type": "error",
                               "generation_id": video.generation_id, "message": str(exc)}) + "\n").encode()
        finally:
            if not finish:
                pass

    @app.post("/api/video/stream")
    async def video_stream(request: Request):
        try:
            body, session_id, target, graph_name = await route(request)
            raw = body.get("input_request")
            if not isinstance(raw, dict) or raw.get("condition_path"):
                raise ValueError("WebUI accepts uploaded first images and cameras only")
            for name in ("image", "camera"):
                if not raw.get(name):
                    continue
                path = Path(raw[name]).resolve(strict=True)
                if not path.is_relative_to(host.UPLOAD_DIR.resolve()) or path.stat().st_size > 32 * 1024**2:
                    raise ValueError("video input must be an upload of at most 32 MiB")
            if graph_name == LINGBOT_GRAPH_NAME:
                if not raw.get("interactive") or raw.get("camera"):
                    raise ValueError("LingBot WebUI currently supports interactive camera only")
                video = LingBotVideoRequest.parse({
                    **{key: value for key, value in raw.items() if key != "camera"},
                    "action_path": "",
                })
            else:
                video = VideoRequest.parse(raw)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return StreamingResponse(stream_response(target, session_id, video, graph_name, str(body["model"])),
                                 media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/video/control")
    async def video_control(request: Request):
        try:
            body, session_id, target, graph_name = await route(request)
            command = body.get("camera_command")
            if not isinstance(command, dict):
                raise ValueError("camera_command must be an object")
            payload = {
                "model": body["model"],
                "messages": [{"role": "user", "content": "camera control"}],
                "graph_name": VIDEO_GRAPHS[graph_name][1],
                "metadata": {"session_id": f"video-control-{uuid.uuid4().hex}"},
                "omni_input": {"camera_command": command},
                "timeout": 10,
                "stream": True,
            }
            async with native_http.ClientSession(timeout=native_http.ClientTimeout(total=10)) as client:
                async with client.post(target, json=payload, allow_redirects=False) as response:
                    if response.status != 200:
                        raise ValueError(f"camera backend HTTP {response.status}")
                    ack, finish = None, False
                    async for line in _iter_sse_lines(response.content):
                        text = line.decode() if isinstance(line, bytes) else str(line)
                        text = text.strip()
                        if text.startswith("data:"):
                            text = text[5:].strip()
                        if text == "[DONE]":
                            finish = True
                            continue
                        if not text:
                            continue
                        event = json.loads(text)
                        if "error" in event:
                            raise ValueError(str(event["error"]))
                        choice = (event.get("choices") or [{}])[0]
                        content = (choice.get("delta") or {}).get("content")
                        for part in content if isinstance(content, list) else []:
                            if isinstance(part, dict) and part.get("type") == "omni_event" and part.get("name") == "camera_ack":
                                ack = part.get("data")
                    if not finish or not isinstance(ack, dict):
                        raise ValueError("camera update did not finish")
            return JSONResponse(ack)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
