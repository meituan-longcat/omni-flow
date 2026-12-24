"""Strict dependency-light HTTP client helpers for VLA examples."""

from __future__ import annotations


import json
from collections.abc import Iterable, Mapping
from typing import Any

from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError

from .contracts import ActionResponse, VLAContractError, decode_graph_object


import threading
from omni_flow.utils.client.sync_http import open_response

_SYNC_CLIENT_LOCK = threading.Lock()
_SYNC_CLIENT = None


def _get_native_sync_http_client():
    global _SYNC_CLIENT
    client = _SYNC_CLIENT
    if client is not None:
        return client
    with _SYNC_CLIENT_LOCK:
        if _SYNC_CLIENT is None:
            import omni_flow_client_native as _native_client
            cls = getattr(_native_client, "NativeSyncHttpClient", None)
            _SYNC_CLIENT = cls(64) if cls is not None else False
        return _SYNC_CLIENT


def parse_action_response_stream(
    lines: Iterable[bytes | str],
) -> list[dict[str, Any]]:
    """Validate the OpenAI SSE stream and require a physical action response."""
    responses: list[dict[str, Any]] = []
    finished = False
    seen = False
    for frame_number, raw in enumerate(lines, start=1):
        try:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            if finished:
                raise StreamProtocolError("[DONE] must terminate the action stream")
            seen = True
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                finished = True
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise StreamProtocolError("action stream event must be an object")
            if event.get("error") is not None:
                raise StreamProtocolError(f"server error: {event['error']}")
            for choice in event.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                for part in content if isinstance(content, list) else []:
                    if not isinstance(part, dict) or part.get("type") != "action":
                        continue
                    response = decode_graph_object(part.get("action"), field_name="action")
                    ActionResponse.from_graph_value(response)
                    responses.append(response)
        except (UnicodeDecodeError, json.JSONDecodeError, VLAContractError, AttributeError, TypeError) as exc:
            raise StreamProtocolError(
                f"event {frame_number} contains an invalid action_response: {exc}"
            ) from exc
    if not seen:
        raise StreamProtocolError("empty action stream")
    if not finished:
        raise StreamProtocolError("OpenAI VLA stream ended without [DONE]")
    if not responses:
        raise StreamProtocolError("OmniFlow VLA stream produced no action_response")
    return responses


def build_action_chat_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    params = payload.get("input_params") or {}
    body = params.get("input_request") if isinstance(params, Mapping) else None
    if not isinstance(body, Mapping):
        raise ValueError("VLA request requires input_params.input_request")
    observation = body.get("observation")
    if not isinstance(observation, Mapping):
        raise ValueError("VLA request requires an observation")
    content = [{"type": "text", "text": str(observation.get("task") or "")}]
    for image in (observation.get("images") or {}).values():
        content.append({"type": "image_url", "image_url": {"url": image}})
    chat: dict[str, Any] = {
        "model": body.get("model"),
        "messages": [{"role": "user", "content": content}],
        "state": observation.get("state"),
        "graph_name": payload.get("name", "predict_action"),
        "stream": True,
    }
    for key in ("unnorm_key", "seed", "reset", "inference"):
        if key in body:
            chat[key] = body[key]
    meta = payload.get("meta")
    if isinstance(meta, Mapping) and meta.get("session_id"):
        chat["metadata"] = {"session_id": meta["session_id"]}
    return chat


def post_action_request(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float,
) -> list[dict[str, Any]]:
    """POST one VLA request and fail closed on an incomplete response."""

    if timeout <= 0:
        raise ValueError("VLA request timeout must be > 0")
    chat = build_action_chat_payload(payload)
    client = _get_native_sync_http_client()
    if client:
        body = json.dumps(chat, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers_json = json.dumps({
            "content-type": "application/json",
            "accept": "text/event-stream",
        })
        status, _resp_headers_json, resp_bytes, _s, _h, _d = client.request(
            url, "POST", body, headers_json, float(timeout), True
        )
        if not 200 <= status < 300:
            err_text = resp_bytes[:4096].decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {status}: {err_text}")
        return parse_action_response_stream(resp_bytes.splitlines(keepends=True))
    request = (url, chat)
    with open_response(*request, timeout=timeout) as response:
        return parse_action_response_stream(response)


__all__ = ["parse_action_response_stream", "post_action_request"]
