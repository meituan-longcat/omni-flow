"""SmolVLA action finalization behind Compute Flow's decoder hook."""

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


def _unwrap(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    value = _unwrap(value)
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return dict(value)


def _unnormalize(actions: torch.Tensor, context: Mapping[str, Any]) -> torch.Tensor:
    mode = str(context.get("normalization_mode") or "identity").lower()
    stats = context.get("action_stats")
    return transform_action_tensor(
        actions,
        mode=mode,
        stats=stats if isinstance(stats, Mapping) else None,
        inverse=True,
    )


def _pi_aloha_encode_actions(actions: torch.Tensor) -> torch.Tensor:
    """Convert SmolVLA's normalized angular action convention to ALOHA."""

    if int(actions.shape[-1]) < 14:
        raise ValueError("SmolVLA ALOHA action transform requires at least 14 dims")
    actions = actions.clone()
    actions[..., [1, 2, 8, 9]] *= -1
    angular_min, angular_max = 0.4, 1.5
    aloha_min, aloha_max = -0.6213, 1.4910
    for index in (6, 13):
        angular = actions[..., index] * (angular_max - angular_min) + angular_min
        actions[..., index] = (angular - aloha_min) / (aloha_max - aloha_min)
    return actions


@register_action_decoder_hook("smolvla")
class SmolVLAActionDecoderHook(ActionDecoderHook):
    """Crop, embodiment-transform and unnormalize a SmolVLA action chunk."""

    model_family = "smolvla"

    def normalize_request(self, meta, input_params):
        del meta
        payload = input_params.get("action_payload")
        if payload is None:
            payload = input_params.get("normalized_actions")
        payload = _unwrap(payload)
        if payload is None:
            return None
        tensor = torch.as_tensor(payload)
        if tensor.ndim == 3:
            if int(tensor.shape[0]) != 1:
                raise ValueError("one SmolVLA decoder request must have batch size 1")
            tensor = tensor[0]
        if tensor.ndim != 2 or int(tensor.shape[0]) <= 0:
            raise ValueError(
                "SmolVLA action payload must be non-empty [H,Dmax], got "
                f"{tuple(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("SmolVLA action payload contains non-finite values")
        context = _mapping(input_params.get("decode_context"), name="decode_context")
        metadata = _mapping(
            input_params.get("inference_metadata"), name="inference_metadata"
        )
        action_dim = int(context.get("action_dim") or tensor.shape[-1])
        if action_dim <= 0 or action_dim > int(tensor.shape[-1]):
            raise ValueError(
                f"invalid SmolVLA action_dim={action_dim} for payload {tuple(tensor.shape)}"
            )
        context["action_dim"] = action_dim
        return ActionDecoderRequest(tensor, context=context, metadata=metadata)

    def batch_key(self, request):
        return (
            tuple(request.payload.shape),
            str(request.payload.dtype),
            int(request.context["action_dim"]),
            bool(request.context.get("adapt_to_pi_aloha", False)),
        )

    def collate(self, requests):
        if not requests:
            raise ValueError("SmolVLA decoder batch cannot be empty")
        actions = torch.stack([item.payload for item in requests], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        return ActionDecoderBatch(
            tensors={"normalized_actions": actions},
            metadata={"requests": list(requests)},
        )

    def decode_batch(self, batch):
        requests = batch.metadata["requests"]
        action_dim = int(requests[0].context["action_dim"])
        return batch.tensors["normalized_actions"][..., :action_dim]

    def split(self, output, batch):
        if not torch.is_tensor(output) or output.ndim != 3:
            raise TypeError("SmolVLA decoder output must be [B,H,D]")
        results = []
        for actions, request in zip(output.unbind(0), batch.metadata["requests"]):
            context = request.context
            if bool(context.get("adapt_to_pi_aloha", False)):
                actions = _pi_aloha_encode_actions(actions)
            actions = _unnormalize(actions, context)
            metadata = dict(request.metadata)
            metadata.update(
                {
                    "decoder": "smolvla",
                    "normalization_mode": str(
                        context.get("normalization_mode") or "identity"
                    ),
                }
            )
            if context.get("unnorm_key") is not None:
                metadata["unnorm_key"] = str(context["unnorm_key"])
            results.append(
                ActionDecoderOutput(
                    actions=actions,
                    model="smolvla",
                    metadata=metadata,
                )
            )
        return results


__all__ = ["SmolVLAActionDecoderHook"]
