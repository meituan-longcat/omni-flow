"""Native Wan VAE roles for Cosmos3 video conditioning and output."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F
from PIL import Image

from omni_flow.compute_flow.decoder.vae_decoder import (
    VaeDecoderBatch,
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
    configure_vae_memory_format,
)
from omni_flow.compute_flow.encoder.vae_encoder import (
    VaeEncoderBatch,
    VaeEncoderHook,
    VaeEncoderResult,
    register_vae_encoder_hook,
)
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.video_io import load_video_frames
from omni_flow.compute_flow.utils.modeling import (
    build_wan_autoencoder,
    load_module_from_safetensors,
)


def _one(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _params(options: Mapping[str, Any]) -> dict[str, Any]:
    value = _one(options.get("diffusion_params"))
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value) if isinstance(value, Mapping) else {}


def _resize_crop(image: Image.Image, height: int, width: int) -> torch.Tensor:
    image = torch.frombuffer(
        bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8
    ).reshape(image.height, image.width, 3).permute(2, 0, 1)[None].float()
    source_height, source_width = image.shape[-2:]
    scale = max(width / source_width, height / source_height)
    resized_height = math.ceil(scale * source_height)
    resized_width = math.ceil(scale * source_width)
    image = F.interpolate(
        image,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    top = round((resized_height - height) / 2)
    left = round((resized_width - width) / 2)
    image = image[:, :, top : top + height, left : left + width]
    return image.round().clamp_(0, 255).div_(127.5).sub_(1.0)[0]


def _load_condition_frames(source: Any, mode: str) -> list[Image.Image]:
    """Decode an I2V image without routing it through a video codec.

    FFmpeg accepts a JPEG path as a one-frame video, but its YUV round-trip is
    not pixel preserving.  Cosmos3 conditions the VAE on the original RGB
    image, so that apparently harmless fallback measurably changes the latent.
    """
    if mode == "image_to_video":
        return [load_image(source)]
    if isinstance(source, Image.Image):
        return [load_image(source)]
    if isinstance(source, (list, tuple)):
        return list(load_video_frames(source))
    try:
        return list(load_video_frames(source))
    except (TypeError, ValueError, FileNotFoundError):
        return [load_image(source)]


@dataclass(frozen=True)
class _PreparedVideo:
    pixels: torch.Tensor
    params: Mapping[str, Any]


class _WanWeightsMixin:
    def _load_vae(self):
        root = Path(self.model_path)
        config_path = root / "vae" / "config.json"
        checkpoint = root / "vae" / "diffusion_pytorch_model.safetensors"

        def build():
            return build_wan_autoencoder(config_path)

        def load(module):
            return load_module_from_safetensors(module, checkpoint, strict=True)

        return self.load_managed_model(
            build_model=build,
            load_weights=load,
            postprocess=lambda module: module.to(device=self.device, dtype=self.dtype)
            .eval()
            .requires_grad_(False),
            weight_root=f"{checkpoint}::cosmos3_wan_vae",
            target_device=self.device,
        )

    def _latent_stats(self):
        config = self.vae.config
        mean = torch.tensor(
            config.latents_mean, device=self.device, dtype=self.dtype
        ).view(1, -1, 1, 1, 1)
        std = torch.tensor(
            config.latents_std, device=self.device, dtype=self.dtype
        ).view(1, -1, 1, 1, 1)
        return mean, std


@register_vae_encoder_hook("cosmos3")
class Cosmos3VaeEncoderHook(_WanWeightsMixin, VaeEncoderHook):
    model_family = "cosmos3"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vae = self._load_vae()
        if bool(self.config.get("vae_enable_tiling", False)):
            tile_height = int(self.config.get("vae_tile_sample_min_height", 512))
            tile_width = int(self.config.get("vae_tile_sample_min_width", 512))
            stride_height = int(self.config.get("vae_tile_sample_stride_height", 384))
            stride_width = int(self.config.get("vae_tile_sample_stride_width", 384))
            if (
                min(tile_height, tile_width, stride_height, stride_width) <= 0
                or stride_height > tile_height
                or stride_width > tile_width
            ):
                raise ValueError(
                    "Cosmos3 VAE tile sizes must be positive and strides must "
                    "not exceed their tile dimensions"
                )
            self.vae.enable_tiling(
                tile_sample_min_height=tile_height,
                tile_sample_min_width=tile_width,
                tile_sample_stride_height=stride_height,
                tile_sample_stride_width=stride_width,
            )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVideo:
        params = _params(options)
        height = int(params.get("height", 480))
        width = int(params.get("width", 832))
        num_frames = int(params.get("num_frames", 121))
        source = _one(payload)
        frames = _load_condition_frames(source, str(params.get("mode", "")))
        frames = list(frames[:num_frames])
        if not frames:
            raise ValueError("Cosmos3 condition video contains no frames")
        # The official pipeline encodes a full-length conditioning clip.  For
        # I2V that clip is the input image repeated across every pixel frame;
        # shorter V2V clips likewise repeat-pad their final frame.  Encoding a
        # single frame changes even latent frame 0 because Wan's temporal
        # convolutions see a different boundary context.
        resized = [_resize_crop(frame, height, width) for frame in frames]
        if len(resized) < num_frames:
            resized.extend([resized[-1]] * (num_frames - len(resized)))
        pixels = torch.stack(resized, dim=1)
        return _PreparedVideo(pixels=pixels, params=params)

    def collate(self, prepared: Sequence[_PreparedVideo]) -> VaeEncoderBatch:
        shapes = {tuple(item.pixels.shape) for item in prepared}
        tensors = {}
        if len(shapes) == 1:
            tensors["pixels"] = torch.stack([item.pixels for item in prepared]).to(
                self.device, self.dtype, non_blocking=True
            )
        return VaeEncoderBatch(
            tensors=tensors,
            lengths=torch.ones(len(prepared), dtype=torch.int32),
            metadata={"prepared": list(prepared), "homogeneous": len(shapes) == 1},
        )

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        # Diffusers intentionally runs Wan VAE encode without autocast.
        latent = self.vae.encode(pixels.to(self.dtype)).latent_dist.mode()
        mean = torch.tensor(self.vae.config.latents_mean, dtype=self.dtype)
        inv_std = 1.0 / torch.tensor(
            self.vae.config.latents_std, dtype=self.dtype
        )
        mean = mean.to(self.device).view(1, -1, 1, 1, 1)
        inv_std = inv_std.to(self.device).view(1, -1, 1, 1, 1)
        return ((latent - mean) * inv_std).to(self.dtype)

    def forward(self, batch: VaeEncoderBatch):
        if batch.metadata["homogeneous"]:
            return self._encode(batch.tensors["pixels"])
        return [
            self._encode(item.pixels[None].to(self.device, self.dtype))[0]
            for item in batch.metadata["prepared"]
        ]

    def split(self, output, batch: VaeEncoderBatch):
        rows = list(output.unbind(0)) if torch.is_tensor(output) else list(output)
        results = []
        for latent in rows:
            _, t, h, w = latent.shape
            flattened = declare_output(
                latent.permute(1, 2, 3, 0).reshape(-1, 48).contiguous(),
                device=self.device,
            )
            results.append(
                VaeEncoderResult(
                    embeddings=flattened,
                    spatial_shapes=torch.tensor([[t, h, w]], dtype=torch.int32),
                    token_count=int(flattened.shape[0]),
                    metadata={"latent_grid": [int(t), int(h), int(w)]},
                )
            )
        return results


class Cosmos3VaeDecoderRole(_WanWeightsMixin, VaeDecoderRole):
    flatten_inputs = True

    def _initialize_decoder(self):
        self.vae = self._load_vae()
        configure_vae_memory_format(
            self.vae,
            self.backend_params.get("vae_memory_format", "contiguous"),
            owner_name=type(self).__name__,
        )

    def _normalize_decode_request(self, meta, input_params):
        request = super()._normalize_decode_request(meta, input_params)
        latent = request.latent
        metadata = request.metadata
        if latent.ndim == 2 and latent.shape[-1] == 48:
            grid = metadata.get("latent_grid")
            if not isinstance(grid, (list, tuple)) or len(grid) != 3:
                raise ValueError("Cosmos3 flattened latent requires latent_grid")
            t, h, w = (int(item) for item in grid)
            if latent.shape[0] != t * h * w:
                raise ValueError("Cosmos3 latent length does not match latent_grid")
            latent = latent.reshape(t, h, w, 48)
        if latent.ndim != 4 or latent.shape[-1] != 48:
            raise ValueError("Cosmos3 latent must be [T,H,W,48]")
        return VaeDecoderRequest(latent=latent, metadata=metadata)

    def _collate_decode_requests(self, requests):
        batch = super()._collate_decode_requests(requests)
        latent = batch.tensors.pop("latents")
        batch.tensors["vae_latents"] = latent.permute(0, 4, 1, 2, 3).contiguous()
        return batch

    def _decode_batch(self, batch: VaeDecoderBatch):
        mean, std = self._latent_stats()
        latent = batch.tensors["vae_latents"] * std + mean
        with self.device_adapter.autocast(
            dtype=self.dtype, enabled=self.device.type != "cpu"
        ):
            return self.vae.decode(latent).sample

    def _split_decode_batch(self, output, batch, metas):
        import imageio.v2 as imageio

        results = []
        for decoded, request, meta in zip(
            output.unbind(0), batch.metadata["requests"], metas
        ):
            stem = f"{meta.session_id or 'sess'}_{(meta.gc_id or 'request')[-8:]}"
            path = os.path.join(self.output_dir, f"{stem}.mp4")
            os.makedirs(self.output_dir, exist_ok=True)
            frames = (
                decoded.float()
                .add(1)
                .mul(127.5)
                .clamp(0, 255)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .cpu()
                .numpy()
            )
            imageio.mimsave(
                path,
                frames,
                fps=float(request.metadata.get("fps", 24.0)),
                format="mp4",
                codec="libx264",
            )
            results.append(VaeDecoderOutput(path=path, output_name="video_url"))
        return results


__all__ = ["Cosmos3VaeDecoderRole", "Cosmos3VaeEncoderHook"]
