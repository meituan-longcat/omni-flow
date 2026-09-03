"""BAGEL vision specialization for Compute Flow's batched encoder role."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from safetensors import safe_open

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)

from .source import bagel_configs


@dataclass(frozen=True)
class _PreparedVision:
    patches: torch.Tensor
    position_ids: torch.Tensor


class _VisionStage(torch.nn.Module):
    def __init__(self, vit_model, connector, position_embedding):
        super().__init__()
        self.vit_model = vit_model
        self.connector = connector
        self.vit_pos_embed = position_embedding

    def forward(self, patches, positions, lengths):
        cu = torch.nn.functional.pad(torch.cumsum(lengths, dim=0), (1, 0)).int()
        encoded = self.vit_model(
            packed_pixel_values=patches,
            packed_flattened_position_ids=positions,
            cu_seqlens=cu,
            max_seqlen=int(lengths.max().item()),
        )
        return self.connector(encoded) + self.vit_pos_embed(positions)


@register_vision_encoder_hook("bagel")
class BagelVisionEncoderHook(VisionEncoderHook):
    model_family = "bagel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .bagel_preprocessing import (
            ImageTransform,
            flattened_position_ids,
            patchify,
            pil_image_to_rgb,
        )
        from .bagel_embeddings import MLPconnector, PositionEmbedding
        from .bagel_vision import SiglipVisionModel

        self._patchify = patchify
        self._pil_img2rgb = pil_image_to_rgb
        self._position_ids = flattened_position_ids
        self._vae_resize = ImageTransform(1024, 512, 16).resize_transform
        self._vit_transform = ImageTransform(980, 224, 14)
        _llm, vit_config, _vae, bagel_config = bagel_configs(
            self.model_path, self.config
        )

        def build_stage():
            vit_model = SiglipVisionModel(vit_config)
            vit_model.vision_model.embeddings.convert_conv2d_to_linear(
                vit_config, meta=False
            )
            connector = MLPconnector(
                vit_config.hidden_size,
                bagel_config.llm_config.hidden_size,
                bagel_config.connector_act,
            )
            position = PositionEmbedding(
                bagel_config.vit_max_num_patch_per_side,
                bagel_config.llm_config.hidden_size,
            )
            return _VisionStage(vit_model, connector, position).to(dtype=self.dtype)

        checkpoint = os.path.join(self.model_path, "ema.safetensors")
        prefixes = ("vit_model.", "connector.", "vit_pos_embed.")

        def load_weights(stage):
            state = {}
            with safe_open(checkpoint, framework="pt", device="cpu") as stream:
                for name in stream.keys():
                    if name.startswith(prefixes):
                        state[name] = stream.get_tensor(name)
            incompatible = stage.load_state_dict(state, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "BAGEL vision checkpoint mismatch: "
                    f"missing={incompatible.missing_keys} "
                    f"unexpected={incompatible.unexpected_keys}"
                )

        self.stage = self.load_managed_model(
            build_model=build_stage,
            load_weights=load_weights,
            postprocess=lambda stage: stage.to(
                device=self.device, dtype=self.dtype
            ).eval().requires_grad_(False),
            weight_root=f"{self.model_path}::bagel_vision",
            target_device=self.device,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVision:
        count = options.get("vision_count", 1)
        if isinstance(count, list):
            count = count[-1] if count else 0
        if int(count or 0) == 0:
            return _PreparedVision(torch.empty((0, 0)), torch.empty(0, dtype=torch.long))
        image = self._pil_img2rgb(load_image(payload))
        # Generation/editing first uses the VAE resize and feeds that same
        # resized image into SigLIP, matching InterleaveInferencer.
        image = self._vae_resize(image)
        pixels = self._vit_transform(image)
        h, w = pixels.shape[-2:]
        positions = self._position_ids(h, w, 14, 70)
        return _PreparedVision(self._patchify(pixels, 14), positions)

    def collate(self, prepared: Sequence[_PreparedVision]) -> VisionEncoderBatch:
        lengths = torch.tensor([item.patches.shape[0] for item in prepared], dtype=torch.int32)
        nonempty = [item for item in prepared if item.patches.numel()]
        if nonempty:
            patches = torch.cat([item.patches for item in nonempty], dim=0).to(
                self.device, self.dtype
            )
            positions = torch.cat([item.position_ids for item in nonempty], dim=0).to(
                self.device
            )
        else:
            patches = torch.empty((0, 14 * 14 * 3), device=self.device, dtype=self.dtype)
            positions = torch.empty(0, device=self.device, dtype=torch.long)
        return VisionEncoderBatch(
            tensors={"patches": patches, "positions": positions},
            token_lengths=lengths.to(self.device),
        )

    def forward(self, batch: VisionEncoderBatch):
        if int(batch.token_lengths.sum().item()) == 0:
            return torch.empty((0, self.stage.connector.fc2.out_features), device=self.device, dtype=self.dtype)
        positive = batch.token_lengths[batch.token_lengths > 0]
        return self.stage(
            batch.tensors["patches"], batch.tensors["positions"], positive
        )

    def split(self, output: Any, batch: VisionEncoderBatch):
        lengths = batch.token_lengths.cpu().tolist()
        values = split_by_lengths(output, lengths)
        return [
            VisionEncoderResult(
                embedding=declare_output(value.cpu(), device="cpu"),
                token_count=int(length),
            )
            for value, length in zip(values, lengths)
        ]


__all__ = ["BagelVisionEncoderHook"]
