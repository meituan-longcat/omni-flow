"""Shared OpenAI Chat client framing and graph-envelope conversion."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable



def discover_model(endpoint: str) -> str:
    from omni_flow.utils.client.batch import discover_model as discover
    return discover(endpoint)


def graph_envelope_to_chat(payload: dict[str, Any], endpoint: str, *,
                           model: str | None = None) -> dict[str, Any]:
    """Convert a graph fixture; batch callers bind ``model`` once before dispatch.

    Discovery without an explicit model is for one-shot clients only. No global
    cache is retained, so a new client can bind a restarted/reconfigured service.
    """

    params = payload.get("input_params") or {}
    request = params.get("input_request") if isinstance(params, dict) else None
    if not isinstance(request, dict):
        request = dict(params) if isinstance(params, dict) else {}
    result = dict(request)
    result["omni_input"] = dict(request)
    result.setdefault("messages", [{"role": "user", "content": ""}])
    result["model"] = str(result.get("model") or model or discover_model(endpoint))
    result["stream"] = True
    result["stream_options"] = {"include_usage": True}
    result["graph_name"] = str(payload.get("name") or "send_request")
    meta = payload.get("meta")
    if isinstance(meta, dict) and meta.get("session_id"):
        result["metadata"] = {"session_id": str(meta["session_id"])}
    if payload.get("timeout") is not None:
        result["timeout"] = payload["timeout"]
    return result


def _materialize_data_url(url: str, *, media_dir: str | None = None) -> str:
    header, encoded = url.split(",", 1)
    mime = header[5:].split(";", 1)[0]
    suffix = mimetypes.guess_extension(mime) or ".bin"
    payload = base64.b64decode(encoded)
    # The client owns these files. A caller can keep them within its artifact
    # lifecycle instead of leaving references to process-global temporary files.
    output_dir = media_dir or os.environ.get("OMNI_FLOW_RESPONSE_MEDIA_DIR")
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix="omni-flow-response-", suffix=suffix, delete=False,
        dir=output_dir or None,
    )
    with handle:
        handle.write(payload)
    return handle.name


def iter_native_frames(lines: Iterable[bytes], *, media_dir: str | None = None) -> Iterable[bytes]:
    """Project Rust-validated Chat SSE into local result frames.

    The final ``finish`` summarizes the OpenAI response; it does not assert a
    graph physical-completion ACK and must not use the NDJSON stream validator.
    """

    from omni_flow.utils.client.http import _native
    validator = _native().NativeOpenAIStreamValidator()
    text_parts: list[str] = []
    terminal_fields: dict[str, Any] = {}
    usage = None
    physical_finish_seen = False
    for raw in lines:
        payload = validator.observe(raw.decode("utf-8", errors="strict"))
        if payload is None:
            continue
        event = json.loads(payload)
        choice = (event.get("choices") or [{}])[0]
        content = (choice.get("delta") or {}).get("content")
        data: dict[str, Any] = {}
        audio = (choice.get("delta") or {}).get("audio")
        if isinstance(audio, dict) and audio:
            data["audio"] = audio
        if event.get("usage") is not None:
            usage = event["usage"]
            data["usage"] = usage
        reasoning = (choice.get("delta") or {}).get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            data["reasoning_content"] = reasoning
        if isinstance(content, str) and content:
            text_parts.append(content)
            data["output_text"] = content
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "action":
                    data["action_response"] = part.get("action")
                if part.get("type") == "omni_event" and part.get("name"):
                    name = str(part["name"])
                    if name == "__system_finish__":
                        if physical_finish_seen or part.get("data") != []:
                            raise ValueError("invalid or duplicate physical SYSTEM_FINISH marker")
                        physical_finish_seen = True
                    data[name] = part.get("data")
                for kind, field in (("image_url", "response_json"), ("video_url", "video_response")):
                    if part.get("type") == kind:
                        node = part.get(kind)
                        url = str(node.get("url") or "") if isinstance(node, dict) else ""
                        data[field] = _materialize_data_url(url, media_dir=media_dir) if url.startswith("data:") else url
        # Non-text outputs are graph results too. Preserve their last value
        # in the normalized terminal frame instead of discarding media when
        # the wire terminator contains only [DONE].
        terminal_fields.update({key: value for key, value in data.items()
                                if key not in {"output_text", "reasoning_content", "usage"}})
        # A native proof belongs to the normalized terminal frame only.
        data.pop("__system_finish__", None)
        # Empty text deltas may still carry actually generated tokens. Keep
        # them distinct from a usage-only terminal/reporting chunk.
        if data and (isinstance(content, str) or content or reasoning or audio):
            yield (json.dumps({"kind": "wait", "data": data}) + "\n").encode()
    validator.finish()
    data = {**terminal_fields, "full_output_text": "".join(text_parts)}
    if usage is not None:
        data["usage"] = usage
    yield (json.dumps({"kind": "finish", "data": data}) + "\n").encode()


def validate_openai_sse_stdout(stdout: str, *, received_at_ms=None):
    """Validate Chat SSE using the shared client decoder, preserving receipt times.

    Frames below are internal benchmark observations, never a change to HTTP.
    Missing token usage remains unknown rather than counting SSE chunks as tokens.
    """
    line_number = 0
    frames, errors = [], []

    def lines():
        nonlocal line_number
        for line_number, line in enumerate(stdout.splitlines(), start=1):
            yield line.encode("utf-8")

    try:
        for encoded in iter_native_frames(lines()):
            frame = json.loads(encoded)
            frame.update(index=len(frames), line_number=line_number,
                         received_at_ms=(received_at_ms[line_number - 1]
                                         if received_at_ms is not None and line_number <= len(received_at_ms)
                                         else None))
            frames.append(frame)
            if frame["kind"] == "error":
                errors.append(f"stream contains error frame: {frame['data']}")
    except (ValueError, TypeError, AttributeError) as error:
        errors.append(f"invalid OpenAI SSE: {error}")
    return ({"mode": "openai-sse", "applicable": True, "passed": not errors,
             "frame_count": len(frames), "frames": frames}, errors)
