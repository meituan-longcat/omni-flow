"""Strict dependency-light HTTP client helpers for VLA examples."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any

from omni_flow.compute_flow.entry.stream_protocol import (
    StreamProtocolError,
    parse_stream,
)

from .contracts import ActionResponse, VLAContractError, decode_graph_object


def parse_action_response_stream(
    lines: Iterable[bytes | str],
) -> list[dict[str, Any]]:
    """Validate a complete graph stream and return its action responses.

    Generic NDJSON validation owns UTF-8/JSON/frame/terminal semantics.  This
    VLA boundary additionally requires at least one canonical
    ``action_response`` object so an empty or finish-only stream cannot be
    mistaken for a successful control tick.
    """

    frames = parse_stream(lines)
    responses: list[dict[str, Any]] = []
    for frame_number, frame in enumerate(frames, start=1):
        data = frame["data"]
        if "action_response" not in data:
            continue
        try:
            response = decode_graph_object(
                data["action_response"], field_name="action_response"
            )
            ActionResponse.from_graph_value(response)
        except VLAContractError as exc:
            raise StreamProtocolError(
                f"frame {frame_number} contains an invalid action_response: {exc}"
            ) from exc
        responses.append(response)
    if not responses:
        raise StreamProtocolError(
            "OmniFlow VLA stream produced no action_response"
        )
    return responses


def post_action_request(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float,
) -> list[dict[str, Any]]:
    """POST one VLA request and fail closed on an incomplete response."""

    if timeout <= 0:
        raise ValueError("VLA request timeout must be > 0")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_action_response_stream(response)


__all__ = ["parse_action_response_stream", "post_action_request"]
