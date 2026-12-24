# SPDX-License-Identifier: Apache-2.0
"""Resolve diffusion frames before generic Compute tensor publication."""
from __future__ import annotations
import json
from collections.abc import Mapping
from typing import Any
from .output import OutputFrame, StreamFrameKind


def resolve_single_final_tensor(
    tensor_store: Any, frame: OutputFrame
) -> tuple[Any, Any]:
    """Resolve the one owned tensor carried by a terminal model frame."""

    if not isinstance(frame, OutputFrame):
        raise TypeError("graph projection requires an OutputFrame")
    if frame.kind is not StreamFrameKind.FINAL or len(frame.handles) != 1:
        raise ValueError("graph projection requires one final tensor handle")
    handle = frame.handles[0]
    resolve = getattr(tensor_store, "resolve", None)
    if not callable(resolve):
        raise TypeError("graph projection requires a tensor store")
    tensor = resolve(handle)
    if not callable(getattr(tensor, "detach", None)):
        raise TypeError("final frame handle did not resolve to a tensor")
    return handle, tensor.detach().contiguous()


def publish_single_latent_frame_steps(
    *,
    tensor_store: Any,
    meta: Any,
    frame: OutputFrame,
    prepared_outputs: Mapping[str, Any],
    tensor_key: str = "latents",
    decode_metadata: Any | None = None,
):
    """Publish one final latent tensor and return the standard handle envelope."""
    from omni_flow.compute_flow.diffusion.runtime.tensor_outputs import (
        build_graph_tensor_reference,
        publish_graph_tensors,
        summarize_graph_tensor,
    )

    _handle, latent = resolve_single_final_tensor(tensor_store, frame)
    summary = summarize_graph_tensor(latent)
    shared, shapes = yield from publish_graph_tensors.steps(
        prepared_outputs=prepared_outputs,
        tensors={tensor_key: latent},
    )
    latent_handle = build_graph_tensor_reference(
        session_id=meta.session_id,
        request_id=meta.gc_id,
        shared=shared,
        shapes=shapes,
    )
    payload = {
        "latent_handle": json.dumps(latent_handle, ensure_ascii=False),
        "latents_summary": json.dumps(summary, ensure_ascii=False),
        **shared,
    }
    if decode_metadata is not None:
        payload["decode_metadata_json"] = json.dumps(decode_metadata)
    return payload
