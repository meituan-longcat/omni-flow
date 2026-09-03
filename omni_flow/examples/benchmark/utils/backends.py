"""Serving-backend adapters used by the generic benchmark runner."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        output_token_delta_count,
        token_ids,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from omni_flow.compute_flow.entry.stream_protocol import (
        output_token_delta_count,
        token_ids,
    )

BACKENDS = (
    "omniflow",
    "longcat-lion-chunk",
    "sglang",
    "sglang-omni",
    "vllm-omni",
)
DEFAULT_URLS = {
    "omniflow": "http://127.0.0.1:8181/request",
    "longcat-lion-chunk": "127.0.0.1:26386",
    "sglang": "http://127.0.0.1:30000/v1/chat/completions",
    "sglang-omni": "http://127.0.0.1:8000/v1/chat/completions",
    "vllm-omni": "http://127.0.0.1:8091/v1/chat/completions",
}


def default_url(backend: str) -> str:
    """Resolve the CI-owned FIFO endpoint for native OmniFlow requests."""

    if backend == "omniflow":
        return os.environ.get("OMNI_CI_SERVICE_ENDPOINT", DEFAULT_URLS[backend])
    return DEFAULT_URLS[backend]


@dataclass
class StreamEvent:
    text: str = ""
    token_delta: int | None = None
    tokens: int | None = None
    replace_text: bool = False
    error: bool = False
    finished: bool = False
    terminal: bool = False


def requires_served_model(backend: str) -> bool:
    return backend not in {"omniflow", "longcat-lion-chunk"}


def make_payload(
    backend: str,
    model: str | None,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    timeout: float,
    *,
    omniflow_graph: str = "send_request",
    omniflow_task: str | None = None,
    omniflow_mode: str | None = None,
    omniflow_output_modalities: list[str] | None = None,
    omniflow_layout: str = "input_request",
) -> dict[str, Any]:
    if backend == "omniflow":
        request_body: dict[str, Any] = {
            "messages": messages,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                # Accuracy datasets must stop at the model's EOS.  Several
                # serving examples default to ignore_eos=True for fixed-
                # length throughput tests; inheriting that default makes an
                # otherwise correct answer continue into repeated dialogue.
                "ignore_eos": False,
            },
        }
        if omniflow_task:
            request_body["task"] = omniflow_task
        if omniflow_mode:
            request_body["mode"] = omniflow_mode
        if omniflow_output_modalities:
            request_body["modalities"] = list(omniflow_output_modalities)
        if omniflow_layout == "input_request":
            request_body["input_extra_infos"] = {}
            input_params = {"input_request": request_body}
        elif omniflow_layout == "direct":
            input_params = request_body
        else:
            raise ValueError(f"unknown OmniFlow input layout: {omniflow_layout}")
        return {
            "name": omniflow_graph,
            "meta": {"session_id": f"vlm-benchmark-{uuid.uuid4().hex}"},
            "timeout": timeout,
            "input_params": input_params,
        }
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
    }


def parse_event(backend: str, line: str) -> StreamEvent:
    if backend == "omniflow":
        obj = json.loads(line)
        kind, data = str(obj.get("kind") or ""), obj.get("data")
        if not isinstance(data, dict):
            return StreamEvent(error=kind == "error")
        if kind == "wait":
            return StreamEvent(
                text=str(data.get("output_text") or ""),
                token_delta=output_token_delta_count(data, text_fallback=True),
            )
        if kind == "finish":
            tokens = token_ids(
                data.get("full_output_tokens"),
                field="finish.data.full_output_tokens",
            )
            return StreamEvent(
                text=str(data.get("full_output_text") or ""),
                tokens=len(tokens) if "full_output_tokens" in data else None,
                replace_text=True,
                finished=True,
                terminal=True,
            )
        return StreamEvent(error=kind == "error")

    if line.startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]":
        return StreamEvent(finished=True, terminal=True)
    obj = json.loads(line)
    tokens = (obj.get("usage") or {}).get("completion_tokens")
    tokens = tokens if isinstance(tokens, int) else None
    choices = obj.get("choices") or []
    if not choices:
        return StreamEvent(tokens=tokens)
    choice = choices[0] or {}
    content = (choice.get("delta") or {}).get("content")
    return StreamEvent(
        text=content if isinstance(content, str) else "",
        token_delta=1 if isinstance(content, str) and content else None,
        tokens=tokens,
        finished=choice.get("finish_reason") is not None,
    )


def post_lines(url: str, payload: dict[str, Any], timeout: float):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    response = urllib.request.urlopen(request, timeout=timeout + 30)
    try:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                yield response.status, line
    finally:
        response.close()


def discover_served_model(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    models_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, "/v1/models", "", "")
    )
    try:
        with urllib.request.urlopen(models_url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("data") or []
        model = models[0].get("id") if models else None
        if not isinstance(model, str) or not model:
            raise ValueError("response contains no model ID")
        return model
    except Exception as error:  # noqa: BLE001
        raise SystemExit(
            f"could not discover served model from {models_url}: {error}; "
            "pass --served-model explicitly"
        ) from error
