"""Cosmos3 action-conditioning hook for Compute Flow's common encoder."""

from __future__ import annotations

import json
from collections.abc import Mapping

import torch

from omni_flow.compute_flow.diffusion_v2.world_model import action_tensor
from omni_flow.compute_flow.encoder.action_encoder import (
    ActionEncoderBatch,
    ActionEncoderHook,
    ActionEncoderResult,
    register_action_encoder_hook,
)

from .action_common import resolve_domain_id


def _one(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _params(options):
    value = _one(options.get("diffusion_params"))
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value) if isinstance(value, Mapping) else {}


@register_action_encoder_hook("cosmos3")
class Cosmos3ActionEncoderHook(ActionEncoderHook):
    """Pad raw actions to 64 channels and attach masks/domain IDs.

    The learned domain-aware projection remains inside the GEN transformer: it
    must be re-applied to noisy action latents on every denoising step. This
    hook owns only request-stable conditioning preparation.
    """

    model_family = "cosmos3"

    def prepare(self, payload, options):
        params = _params(options)
        chunk = int(params.get("action_chunk_size") or 0) or None
        action, raw_dim = action_tensor(
            payload, max_dim=64, expected_length=chunk, pad=True
        )
        domain = resolve_domain_id(
            params.get("domain_name"), domain_id=params.get("domain_id")
        )
        return action, raw_dim, domain

    def collate(self, prepared):
        if not prepared:
            raise ValueError("Cosmos3 action batch cannot be empty")
        max_length = max(int(item[0].shape[0]) for item in prepared)
        actions = torch.zeros(
            len(prepared), max_length, 64, device=self.device, dtype=self.dtype
        )
        masks = torch.zeros(
            len(prepared), max_length, 1, device=self.device, dtype=self.dtype
        )
        lengths = torch.tensor(
            [item[0].shape[0] for item in prepared], dtype=torch.long
        )
        raw_dims = torch.tensor(
            [item[1] for item in prepared], device=self.device, dtype=torch.int32
        )
        domains = torch.tensor(
            [item[2] for item in prepared], device=self.device, dtype=torch.long
        )
        for index, (value, _, _) in enumerate(prepared):
            length = int(value.shape[0])
            actions[index, :length].copy_(value.to(self.device, self.dtype))
            masks[index, :length] = 1
        return ActionEncoderBatch(
            tensors={
                "actions": actions,
                "action_mask": masks,
                "action_domain_id": domains,
                "raw_action_dim": raw_dims,
            },
            lengths=lengths,
        )

    def graph_key(self, batch):
        return tuple(batch.tensors["actions"].shape)

    def graph_forward(self, tensors):
        return (
            tensors["actions"] * tensors["action_mask"],
            tensors["action_mask"],
            tensors["action_domain_id"],
            tensors["raw_action_dim"],
        )

    def forward(self, batch):
        return self.graph_forward(batch.tensors)

    def split(self, output, batch):
        actions, masks, domains, raw_dims = output
        results = []
        for index, length_value in enumerate(batch.lengths):
            length = int(length_value)
            results.append(
                ActionEncoderResult(
                    embedding=actions[index, :length],
                    token_count=length,
                    auxiliary={
                        "action_mask": masks[index, :length],
                        "action_domain_id": domains[index : index + 1],
                        "raw_action_dim": raw_dims[index : index + 1],
                    },
                )
            )
        return results


__all__ = ["Cosmos3ActionEncoderHook"]
