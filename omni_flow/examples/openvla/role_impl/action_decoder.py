"""Detokenize and unnormalize vanilla OpenVLA actions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.decoder.action_decoder import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
    parse_optional_json_mapping,
    register_action_decoder_hook,
    transform_action_tensor,
    unwrap_singleton as _one,
)


def _mapping(value: Any) -> dict[str, Any]:
    return parse_optional_json_mapping(
        value, name="OpenVLA decode context", allow_none=False
    )


@register_action_decoder_hook("openvla")
class OpenVLAActionDecoderHook(ActionDecoderHook):
    model_family = "openvla"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._centers_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._stats_cache: dict[
            tuple[str, tuple[float, ...], tuple[float, ...], tuple[bool, ...] | None],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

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
        cache_key = (n_bins, str(self.device))
        centers = self._centers_cache.get(cache_key)
        if centers is None:
            bins = torch.linspace(-1, 1, n_bins, dtype=torch.float64, device=self.device)
            centers = (bins[:-1] + bins[1:]) / 2.0
            self._centers_cache[cache_key] = centers
        # Keep the deterministic post-processing in float64, matching the
        # reference NumPy implementation used by OpenVLA.predict_action().
        return centers[indices]

    def split(self, output, batch):
        results = []
        for normalized, request in zip(output, batch.metadata["requests"]):
            stats = request.context["action_stats"]
            unnorm_key = str(request.context["unnorm_key"])
            q01_raw = stats["q01"]
            q99_raw = stats["q99"]
            mask_raw = stats.get("mask")
            skey = (
                unnorm_key,
                tuple(float(v) for v in q01_raw),
                tuple(float(v) for v in q99_raw),
                None if mask_raw is None else tuple(bool(v) for v in mask_raw),
            )
            cached = self._stats_cache.get(skey)
            if cached is None:
                q01_t = torch.tensor(q01_raw, dtype=torch.float64, device=normalized.device)
                q99_t = torch.tensor(q99_raw, dtype=torch.float64, device=normalized.device)
                mask_t = (
                    torch.ones_like(q01_t, dtype=torch.bool)
                    if mask_raw is None
                    else torch.tensor(mask_raw, dtype=torch.bool, device=normalized.device)
                )
                cached = (q01_t, q99_t, mask_t)
                self._stats_cache[skey] = cached
            q01_t, q99_t, mask_t = cached
            val = normalized.to(dtype=torch.float64)
            actions = torch.where(mask_t, 0.5 * (val + 1.0) * (q99_t - q01_t) + q01_t, val).unsqueeze(0)
            metadata = dict(request.metadata)
            metadata.update({"decoder": "openvla-token", "unnorm_key": request.context["unnorm_key"]})
            results.append(ActionDecoderOutput(actions=actions, model="openvla", metadata=metadata))
        return results


__all__ = ["OpenVLAActionDecoderHook"]
