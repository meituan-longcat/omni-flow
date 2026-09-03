"""Shared OpenAI compatibility helpers for Omni-Flow HTTP entries."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from aiohttp import web

MediaLoader = Callable[[str], Optional[Dict[str, Any]]]


def log_openai_request(logger: Any, payload: Any, *, endpoint: str) -> None:
    """Log the complete request, including prompts, media references and parameters."""
    try:
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:
        serialized = repr(payload)
    logger.debug("[openai-request] endpoint=%s payload=%s", endpoint, serialized)


def openai_error(message: str, status: int = 400) -> web.Response:
    """Return an OpenAI-compatible invalid request response."""
    return web.json_response(
        {"error": {"message": message, "type": "invalid_request_error", "code": None}},
        status=status,
    )


def build_models_response(
    models: Mapping[str, Mapping[str, Any]], instance_id: str
) -> web.Response:
    """Build the common OpenAI model-list response from entry model metadata."""
    created = int(time.time())
    return web.json_response(
        {
            "object": "list",
            "instance_id": instance_id,
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": "omni-flow",
                    "family": config.get("family", model_id),
                    "family_label": config.get("family_label", model_id),
                    "task": config.get("task", "dialog"),
                    "task_label": config.get("task_label", "Dialog"),
                    "mode": config.get("mode", "default"),
                    "mode_label": config.get("mode_label", "Default"),
                    "parameters": config.get("parameters", []),
                    "capabilities": {
                        "input_modalities": config.get("input_modalities", ["text"]),
                        "output_modalities": config.get("output_modalities", ["text"]),
                        "streaming": True,
                        "interrupt": True,
                    },
                }
                for model_id, config in models.items()
            ],
        }
    )


class OpenAIStreamResponse(web.StreamResponse):
    """Configurable internal-NDJSON to OpenAI Chat Completions adapter."""

    def __init__(
        self,
        *,
        request_id: str,
        model: str,
        stream: bool,
        output_text_keys: Sequence[str] = ("output_text",),
        text_frame_kinds: Sequence[str] = ("wait",),
        media_fields: Sequence[str] = (),
        media_frame_kinds: Sequence[str] = ("finish",),
        media_loader: Optional[MediaLoader] = None,
        reasoning_tags: bool = False,
        emit_ack: bool = False,
    ):
        super().__init__(
            status=200,
            headers={
                "Content-Type": "text/event-stream" if stream else "application/json",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        self.request_id = request_id
        self.model = model
        self.openai_stream = stream
        self.created = int(time.time())
        self.output_text_keys = tuple(output_text_keys)
        self.text_frame_kinds = frozenset(text_frame_kinds)
        self.media_fields = tuple(media_fields)
        self.media_frame_kinds = frozenset(media_frame_kinds)
        self.media_loader = media_loader
        self.reasoning_tags = reasoning_tags
        self.emit_ack = emit_ack
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.media_parts: list[Dict[str, Any]] = []
        self.text_buffer = ""
        self.in_reasoning = reasoning_tags
        self.error: Optional[str] = None
        self.finish_sent = False

    def _chunk(
        self, delta: Dict[str, Any], finish_reason: Optional[str] = None
    ) -> Dict[str, Any]:
        return {
            "id": self.request_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }

    async def _emit_sse(self, payload: Dict[str, Any]) -> None:
        encoded = ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode(
            "utf-8"
        )
        await super().write(encoded)

    @staticmethod
    def _normalize_text(value: Any) -> str:
        if isinstance(value, list):
            return "".join(str(item) for item in value)
        return "" if value is None else str(value)

    def _output_text(self, payload: Mapping[str, Any]) -> str:
        for key in self.output_text_keys:
            text = self._normalize_text(payload.get(key))
            if text:
                return text
        return ""

    async def _emit_text_segment(self, segment: str) -> None:
        if not segment:
            return
        if self.in_reasoning:
            self.reasoning_parts.append(segment)
            delta = {"reasoning_content": segment}
        else:
            self.text_parts.append(segment)
            delta = {"content": segment}
        if self.openai_stream:
            await self._emit_sse(self._chunk(delta))

    async def _emit_text(self, text: str, *, final: bool = False) -> None:
        if not self.reasoning_tags:
            await self._emit_text_segment(text)
            return

        self.text_buffer += text
        while self.text_buffer:
            tag_start = self.text_buffer.find("<")
            if tag_start < 0:
                if final:
                    segment, self.text_buffer = self.text_buffer, ""
                else:
                    keep = min(len(self.text_buffer), len("</recaption>") - 1)
                    segment = self.text_buffer[:-keep] if keep else self.text_buffer
                    self.text_buffer = self.text_buffer[-keep:] if keep else ""
                    if not segment:
                        return
            elif tag_start:
                segment = self.text_buffer[:tag_start]
                self.text_buffer = self.text_buffer[tag_start:]
            else:
                tag_end = self.text_buffer.find(">")
                if tag_end < 0 and not final:
                    return
                if tag_end < 0:
                    segment, self.text_buffer = self.text_buffer, ""
                else:
                    tag = self.text_buffer[: tag_end + 1]
                    self.text_buffer = self.text_buffer[tag_end + 1 :]
                    if tag == "<think>":
                        self.in_reasoning = True
                        continue
                    if tag in ("</think>", "<recaption>", "</recaption>"):
                        self.in_reasoning = False
                        continue
                    segment = tag
            await self._emit_text_segment(segment)

    async def _emit_media(self, payload: Mapping[str, Any]) -> None:
        if not self.media_loader:
            return
        for key in self.media_fields:
            value = payload.get(key)
            if not value:
                continue
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, list) and len(item) == 1:
                    item = item[0]
                part = self.media_loader(str(item))
                if part and part not in self.media_parts:
                    self.media_parts.append(part)
                    if self.openai_stream:
                        await self._emit_sse(self._chunk({"content": [part]}))

    async def _handle_frame(self, kind: str, payload: Any) -> None:
        if kind == "ack" and self.emit_ack:
            if self.openai_stream:
                await self._emit_sse(
                    self._chunk({"role": "assistant", "content": ""})
                )
            return
        if not isinstance(payload, dict):
            return
        if kind in self.text_frame_kinds:
            await self._emit_text(self._output_text(payload))
        if kind in self.media_frame_kinds:
            await self._emit_media(payload)

    async def write(self, data: bytes) -> None:
        for raw_line in data.decode("utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                frame = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            kind = str(frame.get("kind") or "")
            payload = frame.get("data") or {}
            if kind == "error":
                self.error = str(payload)
                if self.openai_stream:
                    await self._emit_sse(
                        {"error": {"message": self.error, "type": "server_error"}}
                    )
                continue
            await self._handle_frame(kind, payload)

    def _build_message(self) -> Dict[str, Any]:
        text = "".join(self.text_parts)
        content: Any = text
        if self.media_parts:
            content = ([{"type": "text", "text": text}] if text else []) + self.media_parts
        message: Dict[str, Any] = {"role": "assistant", "content": content}
        if self.reasoning_parts:
            message["reasoning_content"] = "".join(self.reasoning_parts)
        return message

    async def write_eof(self, data: bytes = b"") -> None:
        if self.finish_sent:
            return
        self.finish_sent = True
        if self.reasoning_tags:
            await self._emit_text("", final=True)

        if self.openai_stream:
            await self._emit_sse(
                self._chunk({}, "stop" if self.error is None else "error")
            )
            await super().write(b"data: [DONE]\n\n")
        else:
            response: Dict[str, Any] = {
                "id": self.request_id,
                "object": "chat.completion",
                "created": self.created,
                "model": self.model,
                "choices": [
                    {
                        "index": 0,
                        "message": self._build_message(),
                        "finish_reason": "stop",
                    }
                ],
            }
            if self.error:
                response = {
                    "error": {"message": self.error, "type": "server_error"}
                }
            await super().write(json.dumps(response, ensure_ascii=False).encode("utf-8"))

        await super().write_eof(data)
