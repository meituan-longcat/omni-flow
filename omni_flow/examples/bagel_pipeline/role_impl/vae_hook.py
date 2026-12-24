"""BAGEL VAE encoder specialization for Compute Flow."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from omni_flow.compute_flow.encoder.vae_encoder.base import (
    VaeEncoderBatch,
    VaeEncoderHook,
    VaeEncoderResult,
)
from omni_flow.compute_flow.encoder.vae_encoder.registry import register_vae_encoder_hook
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.utils.modeling import iter_safetensor_weights

from .source import (
    bagel_vae_config,
    build_bagel_vae,
    load_bagel_vae_weights,
    prepare_bagel_vae,
)


@dataclass(frozen=True)
class _PreparedVae:
    pixels: torch.Tensor
    seed: int


class _BagelVaeProjector(nn.Module):
    """Small generation projection split from the BAGEL transformer."""

    def __init__(
        self,
        hidden_size: int = 3584,
        max_latent_size: int = 64,
        scale_factor: float = 0.3611,
        shift_factor: float = 0.1159,
    ):
        super().__init__()
        from .bagel_embeddings import PositionEmbedding, TimestepEmbedder

        self.vae2llm = nn.Linear(64, hidden_size)
        self.time_embedder = TimestepEmbedder(hidden_size)
        self.latent_pos_embed = PositionEmbedding(max_latent_size, hidden_size)
        self.scale_factor = float(scale_factor)
        self.shift_factor = float(shift_factor)

    def forward(
        self,
        patches: torch.Tensor,
        noise: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        posterior = patches
        mean, logvar = torch.chunk(posterior, 2, dim=1)
        latent = mean + torch.exp(0.5 * logvar) * noise
        # Match AutoEncoder.encode exactly, without its order-dependent
        # torch.randn_like call.
        latent = self.scale_factor * (latent - self.shift_factor)
        batch, channels, latent_h, latent_w = latent.shape
        if channels != 16 or latent_h % 2 or latent_w % 2:
            raise ValueError(
                "BAGEL VAE latent must be [B,16,2H,2W], got "
                f"{tuple(latent.shape)}"
            )
        token_h, token_w = latent_h // 2, latent_w // 2
        patchified = latent.reshape(batch, channels, token_h, 2, token_w, 2)
        patchified = torch.einsum("bchpwq->bhwpqc", patchified).reshape(
            batch, token_h * token_w, 64
        )
        timestep = self.time_embedder(
            torch.zeros(batch, device=latent.device, dtype=torch.float32)
        )[:, None, :]
        positions = self.latent_pos_embed(position_ids)[None, :, :]
        embedding = self.vae2llm(patchified) + timestep + positions
        return embedding


@register_vae_encoder_hook("bagel")
class BagelVaeEncoderHook(VaeEncoderHook):
    media_payload_type = "bytes"
    model_family = "bagel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .bagel_preprocessing import ImageTransform, pil_image_to_rgb

        self._pil_img2rgb = pil_image_to_rgb
        self.transform = ImageTransform(1024, 512, 16)
        self.vae_config = bagel_vae_config()
        self.vae = self.load_managed_model(
            build_model=lambda: build_bagel_vae(dtype=self.dtype),
            load_weights=lambda model: load_bagel_vae_weights(
                model, self.model_path
            ),
            postprocess=lambda model: prepare_bagel_vae(
                model, device=self.device, dtype=self.dtype
            ),
            weight_root=f"{self.model_path}::bagel_vae",
            target_device=self.device,
        )
        self.sample_mode = str(
            self.config.get("latent_sample_mode", "sample")
        ).lower()
        if self.sample_mode not in {"sample", "mean"}:
            raise ValueError("latent_sample_mode must be 'sample' or 'mean'")
        latent_channels = int(self.vae_config.z_channels)
        latent_patch_size = 2
        patch_dim = latent_channels * latent_patch_size**2
        if patch_dim != 64:
            raise ValueError(
                f"BAGEL checkpoint expects 64-D latent patches, got {patch_dim}"
            )

        def build_projector():
            return _BagelVaeProjector(
                scale_factor=float(self.vae.scale_factor),
                shift_factor=float(self.vae.shift_factor),
            ).to(dtype=self.dtype)

        def load_projector(module):
            checkpoint = os.path.join(self.model_path, "ema.safetensors")
            weights = dict(
                iter_safetensor_weights(
                    checkpoint,
                    prefixes=("vae2llm.", "time_embedder.", "latent_pos_embed."),
                )
            )
            incompatible = module.load_state_dict(weights, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "BAGEL VAE projector checkpoint mismatch: "
                    f"missing={incompatible.missing_keys} "
                    f"unexpected={incompatible.unexpected_keys}"
                )

        self.projector = self.load_managed_model(
            build_model=build_projector,
            load_weights=load_projector,
            postprocess=lambda module: module.to(
                device=self.device, dtype=self.dtype
            ).eval().requires_grad_(False),
            weight_root=f"{self.model_path}::bagel_vae_projector",
            target_device=self.device,
        )

    @staticmethod
    def _seed(options: Mapping[str, Any]) -> int:
        value = options.get("seed")
        extras = options.get("input_extra_infos") or {}
        if isinstance(extras, str):
            try:
                extras = json.loads(extras)
            except (TypeError, ValueError):
                extras = {}
        if value is None and isinstance(extras, Mapping):
            value = extras.get("seed")
        diffusion = options.get("diffusion_params") or {}
        if isinstance(diffusion, str):
            try:
                diffusion = json.loads(diffusion)
            except (TypeError, ValueError):
                diffusion = {}
        if value is None and isinstance(diffusion, Mapping):
            value = diffusion.get("seed")
        try:
            return int(value) if value is not None else 42
        except (TypeError, ValueError):
            return 42

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVae:
        count = options.get("vae_count", 1)
        while isinstance(count, list) and len(count) == 1:
            count = count[0]
        if int(count or 0) == 0:
            return _PreparedVae(torch.empty((0, 0, 0)), self._seed(options))
        image = self.transform.resize_transform(self._pil_img2rgb(load_image(payload)))
        return _PreparedVae(self.transform(image), self._seed(options))

    def _group_tensors(
        self, prepared: Sequence[_PreparedVae]
    ) -> dict[str, torch.Tensor]:
        pixels = torch.stack([item.pixels for item in prepared], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        latent_shape = (
            16,
            int(pixels.shape[-2]) // 8,
            int(pixels.shape[-1]) // 8,
        )
        noise = (
            torch.zeros(
                (len(prepared), *latent_shape),
                device=self.device,
                dtype=self.dtype,
            )
            if self.sample_mode == "mean"
            else torch.stack(
                [
                    self.device_adapter.randn(
                        latent_shape, seed=item.seed, dtype=self.dtype
                    )
                    for item in prepared
                ],
                dim=0,
            )
        )
        token_h = int(pixels.shape[-2]) // 16
        token_w = int(pixels.shape[-1]) // 16
        position_ids = (
            torch.arange(token_h, device=self.device)[:, None] * 64
            + torch.arange(token_w, device=self.device)[None, :]
        ).reshape(-1)
        return {"pixels": pixels, "noise": noise, "position_ids": position_ids}

    def collate(self, prepared: Sequence[_PreparedVae]) -> VaeEncoderBatch:
        lengths = torch.tensor(
            [int(item.pixels.numel() > 0) for item in prepared], dtype=torch.int32
        )
        nonempty = [item.pixels for item in prepared if item.pixels.numel()]
        if not nonempty:
            shapes = []
            tensors = {}
            active = []
        else:
            shapes = [tuple(item.shape[-2:]) for item in nonempty]
            active = [item for item in prepared if item.pixels.numel()]
            tensors = self._group_tensors(active) if len(set(shapes)) == 1 else {}
        return VaeEncoderBatch(
            tensors=tensors,
            lengths=lengths.to(self.device),
            metadata={
                "active": active,
                "shapes": shapes,
                "homogeneous": len(set(shapes)) <= 1,
            },
        )

    def _encode_project(self, tensors: Mapping[str, torch.Tensor]):
        posterior = self.vae.encoder(tensors["pixels"])
        with self.accelerator_autocast(
            dtype=self.dtype, enabled=self.device.type != "cpu"
        ):
            return self.projector(
                posterior,
                tensors["noise"],
                tensors["position_ids"],
            )

    def forward(self, batch: VaeEncoderBatch):
        active = batch.metadata["active"]
        if not active:
            return []
        if batch.metadata["homogeneous"]:
            return self._encode_project(batch.tensors)
        grouped: dict[tuple[int, ...], list[tuple[int, _PreparedVae]]] = {}
        for index, item in enumerate(active):
            grouped.setdefault(tuple(item.pixels.shape), []).append((index, item))
        outputs: list[torch.Tensor | None] = [None] * len(active)
        for members in grouped.values():
            embeddings = self._encode_project(
                self._group_tensors([item for _, item in members])
            )
            for row, (index, _) in enumerate(members):
                outputs[index] = embeddings[row]
        if any(value is None for value in outputs):
            raise RuntimeError("failed to restore BAGEL mixed-resolution VAE batch")
        return outputs

    def graph_key(self, batch: VaeEncoderBatch):
        if not batch.metadata.get("homogeneous") or not batch.tensors:
            return None
        return (
            self.model_family,
            self.sample_mode,
            tuple(
                (name, tuple(value.shape), str(value.dtype))
                for name, value in sorted(batch.tensors.items())
            ),
        )

    def graph_forward(self, tensors: dict[str, torch.Tensor]):
        return self._encode_project(tensors)

    def split(self, output: Any, batch: VaeEncoderBatch):
        results = []
        active = 0
        shapes = batch.metadata["shapes"]
        if isinstance(output, torch.Tensor):
            active_outputs = list(output.unbind(0))
        else:
            active_outputs = list(output)
        for enabled in batch.lengths.cpu().tolist():
            if not enabled:
                results.append(
                    VaeEncoderResult(
                        embeddings=torch.empty((0, 0, 0)),
                        spatial_shapes=torch.zeros((1, 2), dtype=torch.int32),
                        token_count=0,
                    )
                )
                continue
            height, width = shapes[active]
            embedding = active_outputs[active]
            grid = torch.tensor([[height // 16, width // 16]], dtype=torch.int32)
            if int(embedding.shape[0]) != int(grid.prod().item()):
                raise RuntimeError(
                    "BAGEL projected VAE token/grid mismatch: "
                    f"tokens={embedding.shape[0]} grid={grid.tolist()}"
                )
            results.append(
                VaeEncoderResult(
                    embeddings=embedding,
                    spatial_shapes=grid,
                    token_count=int(embedding.shape[0]),
                )
            )
            active += 1
        return results


__all__ = ["BagelVaeEncoderHook"]
