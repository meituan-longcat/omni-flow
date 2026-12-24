"""Serving-backend adapters used by the generic benchmark runner."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from omni_flow.utils.client.tokens import completion_tokens

BACKENDS = (
    "openai",
    "openai-audio",
)
DEFAULT_URLS = {
    "openai": "http://127.0.0.1:8181/v1/chat/completions",
    "openai-audio": "http://127.0.0.1:8181/v1/audio/transcriptions",
}




def default_url(backend: str) -> str:
    """Resolve the CI-owned endpoint for local OmniFlow services."""

    return os.environ.get("OMNI_CI_SERVICE_ENDPOINT", DEFAULT_URLS[backend])


@dataclass
class StreamEvent:
    text: str = ""
    reasoning: str = ""
    token_delta: int | None = None
    tokens: int | None = None
    replace_text: bool = False
    error: bool = False
    finished: bool = False
    terminal: bool = False


def requires_served_model(backend: str) -> bool:
    return True


def make_payload(
    backend: str,
    model: str | None,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    timeout: float,
    *,
    graph_name: str = "send_request",
    task: str | None = None,
    mode: str | None = None,
    output_modalities: list[str] | None = None,
    request_layout: str = "input_request",
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if graph_name != "send_request":
        payload["graph_name"] = graph_name
    if task:
        payload["task"] = task
    if mode:
        payload["mode"] = mode
    if output_modalities:
        payload["modalities"] = list(output_modalities)
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = dict(chat_template_kwargs)
    return payload


def parse_event(backend: str, line: str) -> StreamEvent:
    if line.startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]":
        return StreamEvent(finished=True, terminal=True)
    obj = json.loads(line)
    if obj.get("error") is not None:
        return StreamEvent(error=True)
    tokens = completion_tokens(obj.get("usage"))
    choices = obj.get("choices") or []
    if not choices:
        return StreamEvent(tokens=tokens)
    choice = choices[0] or {}
    content = (choice.get("delta") or {}).get("content")
    finish_reason = choice.get("finish_reason")
    return StreamEvent(
        text=content if isinstance(content, str) else "",
        reasoning=(choice.get("delta") or {}).get("reasoning_content") or "",
        tokens=tokens,
        error=finish_reason == "error",
        finished=finish_reason is not None,
    )


def iter_sse_lines(lines, *, errors="replace"):
    """Yield the existing single-line OpenAI SSE data-frame representation.

    The transport owns deadlines/EOF. Protocol consumers share parse_event;
    heartbeat and standard transport metadata never become model output.
    """
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors=errors).strip()
        if line and not line.startswith((":", "event:", "id:", "retry:")):
            yield line
