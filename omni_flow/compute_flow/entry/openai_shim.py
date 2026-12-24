"""Administrative/startup OpenAI metadata helpers; no inference response owner."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Mapping

from omni_flow.compute_flow.entry.http_adapter import web


def log_openai_request(logger: Any, payload: Any, *, endpoint: str) -> None:
    """Log the complete request, including prompts, media references and parameters."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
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
