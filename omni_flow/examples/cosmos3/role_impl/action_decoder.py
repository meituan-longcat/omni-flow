"""Cosmos3 action output hook."""

from __future__ import annotations

import json
from collections.abc import Mapping

import torch

from omni_flow.compute_flow.decoder.action_decoder import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
    register_action_decoder_hook,
)


def _one(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _mapping(value):
    value = _one(value)
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value) if isinstance(value, Mapping) else {}


@register_action_decoder_hook("cosmos3")
class Cosmos3ActionDecoderHook(ActionDecoderHook):
    model_family = "cosmos3"

    def normalize_request(self, meta, input_params):
        del meta
        value = _one(
            input_params.get("action_payload", input_params.get("normalized_actions"))
        )
        if value is None:
            return None
        tensor = torch.as_tensor(value)
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim != 2 or not tensor.numel() or not torch.isfinite(tensor).all():
            raise ValueError("Cosmos3 action output must be a finite non-empty [T,D]")
        context = _mapping(input_params.get("decode_context"))
        metadata = _mapping(input_params.get("inference_metadata"))
        raw_dim = int(context.get("raw_action_dim") or tensor.shape[-1])
        if not 0 < raw_dim <= int(tensor.shape[-1]):
            raise ValueError(f"invalid raw_action_dim={raw_dim}")
        context["raw_action_dim"] = raw_dim
        return ActionDecoderRequest(tensor, context=context, metadata=metadata)

    def batch_key(self, request):
        return tuple(request.payload.shape), int(request.context["raw_action_dim"])

    def collate(self, requests):
        return ActionDecoderBatch(
            tensors={
                "actions": torch.stack([item.payload for item in requests]).to(
                    self.device, self.dtype
                )
            },
            metadata={"requests": list(requests)},
        )

    def decode_batch(self, batch):
        raw_dim = int(batch.metadata["requests"][0].context["raw_action_dim"])
        return batch.tensors["actions"][..., :raw_dim]

    def split(self, output, batch):
        return [
            ActionDecoderOutput(
                actions=actions,
                model="cosmos3",
                metadata={
                    **request.metadata,
                    "domain": request.context.get("domain_name"),
                },
            )
            for actions, request in zip(output, batch.metadata["requests"])
        ]


__all__ = ["Cosmos3ActionDecoderHook"]
