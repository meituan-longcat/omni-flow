"""Detokenize and unnormalize vanilla OpenVLA actions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.decoder.action_decoder import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
    register_action_decoder_hook,
    transform_action_tensor,
)


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _mapping(value: Any) -> dict[str, Any]:
    value = _one(value)
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("OpenVLA decode context must be an object")
    return dict(value)


@register_action_decoder_hook("openvla")
class OpenVLAActionDecoderHook(ActionDecoderHook):
    model_family = "openvla"

    def normalize_request(self, meta, input_params):
        del meta
        payload = _one(input_params.get("action_payload"))
        if payload is None:
            return None
        tokens = torch.as_tensor(payload, dtype=torch.long).reshape(-1)
        context = _mapping(input_params.get("decode_context"))
        expected = int(context["action_dim"])
        if int(tokens.numel()) != expected:
            raise ValueError(f"OpenVLA expected {expected} action tokens, got {tokens.numel()}")
        metadata = input_params.get("inference_metadata")
        metadata = _mapping(metadata) if metadata is not None else {}
        return ActionDecoderRequest(tokens, context=context, metadata=metadata)

    def batch_key(self, request):
        return (
            tuple(request.payload.shape),
            int(request.context["vocab_size"]),
            int(request.context["n_action_bins"]),
        )

    def collate(self, requests):
        return ActionDecoderBatch(
            tensors={"tokens": torch.stack([item.payload for item in requests]).to(self.device)},
            metadata={"requests": list(requests)},
        )

    def decode_batch(self, batch):
        request = batch.metadata["requests"][0]
        context = request.context
        vocab_size = int(context["vocab_size"])
        n_bins = int(context["n_action_bins"])
        indices = (vocab_size - batch.tensors["tokens"] - 1).clamp_(0, n_bins - 2)
        bins = torch.linspace(-1, 1, n_bins, dtype=torch.float64, device=self.device)
        centers = (bins[:-1] + bins[1:]) / 2.0
        # Keep the deterministic post-processing in float64, matching the
        # reference NumPy implementation used by OpenVLA.predict_action().
        return centers[indices]

    def split(self, output, batch):
        results = []
        for normalized, request in zip(output, batch.metadata["requests"]):
            stats = request.context["action_stats"]
            actions = transform_action_tensor(
                normalized,
                mode="quantiles",
                stats=stats,
                inverse=True,
            )
            actions = actions.unsqueeze(0)
            metadata = dict(request.metadata)
            metadata.update({"decoder": "openvla-token", "unnorm_key": request.context["unnorm_key"]})
            results.append(ActionDecoderOutput(actions=actions, model="openvla", metadata=metadata))
        return results


__all__ = ["OpenVLAActionDecoderHook"]
