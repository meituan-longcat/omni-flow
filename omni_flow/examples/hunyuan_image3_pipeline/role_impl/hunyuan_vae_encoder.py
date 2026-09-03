"""HunyuanImage-3 specialization for the shared VAE encoder role."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

from omni_flow.compute_flow.encoder.vae_encoder.base import (
    VaeEncoderBatch,
    VaeEncoderHook,
    VaeEncoderResult,
)
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vae_encoder.registry import (
    register_vae_encoder_hook,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.utils import logging

from .hunyuan_vae import (
    build_hunyuan_patch_embed,
    build_hunyuan_vae,
    load_hunyuan_patch_embed_weights,
    load_hunyuan_vae_weights,
    prepare_hunyuan_patch_embed,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PreparedImage:
    pixels: torch.Tensor
    seed: int


@dataclass(frozen=True)
class _PreparedRequest:
    images: tuple[_PreparedImage, ...]


@register_vae_encoder_hook("hunyuan_image3", "hunyuan-image3")
class HunyuanImage3VaeEncoderHook(VaeEncoderHook):
    """Encoder-only VAE + patch projection with resolution-aware batching.

    Requests of the same resized resolution are executed as one device batch.
    Mixed-resolution admissions are grouped internally and restored to their
    original request order. The homogeneous tensor path is CUDA-graph ready;
    the shared runner owns capture, replay verification and eager fallback.
    """

    model_family = "hunyuan_image3"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        def prepare_vae(model):
            # HF ``torch_dtype="auto"`` loads these VAE weights as bf16.
            model.to(device=self.device, dtype=self.dtype).eval()
            model.requires_grad_(False)

        self.vae = self.load_managed_model(
            build_model=lambda: build_hunyuan_vae(self.model_path, only_encoder=True),
            load_weights=lambda model: load_hunyuan_vae_weights(
                model, self.model_path, only_encoder=True
            ),
            postprocess=prepare_vae,
            # Keep the VAE encoder's shared-weight namespace separate from the
            # Hunyuan LLM/DiT checkpoint.  They live in the same model directory
            # but expose unrelated parameter sets.
            weight_root=f"{self.model_path}::hunyuan_image3_vae_encoder",
            target_device=self.device,
        )
        self.patch_embed = self.load_managed_model(
            build_model=lambda: build_hunyuan_patch_embed(self.model_path),
            load_weights=lambda model: load_hunyuan_patch_embed_weights(
                model, self.model_path
            ),
            postprocess=lambda model: prepare_hunyuan_patch_embed(
                model, device=self.device, dtype=self.dtype
            ),
            weight_root=f"{self.model_path}::hunyuan_vae_patch_embed",
            target_device=self.device,
        )
        self.enable_tiling = bool(self.config.get("vae_enable_tiling", True))
        self.encode_fp16 = bool(self.config.get("vae_encode_fp16", True))
        self.sample_mode = str(self.config.get("latent_sample_mode", "sample")).lower()
        if self.sample_mode not in {"sample", "mean"}:
            raise ValueError("latent_sample_mode must be 'sample' or 'mean'")
        if self.enable_tiling and hasattr(self.vae, "enable_spatial_tiling"):
            self.vae.enable_spatial_tiling(True)

        self.latent_channels = int(self.vae.config.latent_channels)
        self.ffactor_spatial = int(self.vae.config.ffactor_spatial)
        self.patch_size = int(self.patch_embed.patch_size)
        self.hidden_size = int(self.patch_embed.hidden_size)
        self._mini_image_processor = None

    def _target_size(self, width: int, height: int) -> tuple[int, int] | None:
        processor = self._mini_image_processor
        if processor is None:
            try:
                from .modeling.hunyuan_image3_chat import MiniImageProcessor

                processor = MiniImageProcessor(self.model_path)
                self._mini_image_processor = processor
            except Exception as exc:
                logger.warning(
                    "could not build HunyuanImage3 VAE resolution groups: %s",
                    exc,
                )
                self._mini_image_processor = False
                return None
        if processor is False:
            return None
        try:
            target_width, target_height = processor.vae_reso_group.get_target_size(
                int(width), int(height)
            )
            return int(target_width), int(target_height)
        except Exception as exc:
            logger.warning(
                "HunyuanImage3 VAE target-size lookup failed for %dx%d: %s",
                width,
                height,
                exc,
            )
            return None

    @staticmethod
    def _seed(options: Mapping[str, Any]) -> int:
        extras = options.get("input_extra_infos") or {}
        if isinstance(extras, str):
            try:
                extras = json.loads(extras)
            except Exception:
                extras = {}
        if not isinstance(extras, Mapping):
            extras = {}
        seed = extras.get("seed")
        diffusion_params = options.get("diffusion_params") or {}
        if seed is None and isinstance(diffusion_params, Mapping):
            seed = diffusion_params.get("seed")
        try:
            return int(seed) if seed is not None else 42
        except (TypeError, ValueError):
            return 42

    def _resize(self, image, target_size: Any):
        from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.image_processor import (
            resize_and_crop,
        )

        if target_size not in (None, "auto"):
            try:
                height_text, width_text = str(target_size).lower().split("x")
                target_height = max(16, int(height_text) // 16 * 16)
                target_width = max(16, int(width_text) // 16 * 16)
                return resize_and_crop(
                    image, (target_width, target_height), crop_type="center"
                )
            except (TypeError, ValueError):
                logger.warning("invalid VAE target_size=%r; using auto", target_size)

        target = self._target_size(image.width, image.height)
        if target is None:
            target = (
                max(16, image.width // 16 * 16),
                max(16, image.height // 16 * 16),
            )
        return resize_and_crop(image, target, crop_type="center")

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedRequest:
        sources = list(payload) if isinstance(payload, (list, tuple)) else [payload]
        sources = [source for source in sources if source is not None]
        if not sources:
            raise ValueError("HunyuanImage3 VAE encoder received no images")
        seed = self._seed(options)
        target_size = options.get("target_size", "auto")
        prepared: list[_PreparedImage] = []
        for source in sources:
            image = self._resize(load_image(source), target_size)
            array = np.asarray(image, dtype=np.uint8).copy()
            pixels = (
                torch.from_numpy(array).float().permute(2, 0, 1) / 127.5 - 1.0
            ).contiguous()
            prepared.append(_PreparedImage(pixels=pixels, seed=seed))
        return _PreparedRequest(tuple(prepared))

    def _group_tensors(
        self,
        images: Sequence[_PreparedImage],
        noises: Sequence[torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        pixels = torch.stack([item.pixels for item in images], dim=0)
        pixels = pixels.unsqueeze(2).to(
            device=self.device, dtype=torch.float32, non_blocking=True
        )
        batch_size, _, _, height, width = pixels.shape
        latent_shape = (
            batch_size,
            self.latent_channels,
            1,
            height // self.ffactor_spatial,
            width // self.ffactor_spatial,
        )
        if self.sample_mode == "mean":
            noise = torch.zeros(latent_shape, device=self.device, dtype=torch.float32)
        else:
            if noises is None:
                raise ValueError("sample-mode Hunyuan VAE batching requires request noise")
            noise_rows = list(noises)
            if len(noise_rows) != len(images):
                raise ValueError(
                    f"Hunyuan VAE noise count {len(noise_rows)} != image count "
                    f"{len(images)}"
                )
            noise = torch.stack(noise_rows, dim=0)

        time_embed = getattr(self.patch_embed, "time_embed", None)
        if time_embed is None:
            logger.warning("patch_embed.time_embed is missing; using a zero condition")
            timestep = torch.zeros(
                batch_size, self.hidden_size, device=self.device, dtype=self.dtype
            )
        else:
            timestep = time_embed(
                torch.zeros(batch_size, device=self.device, dtype=torch.float32)
            ).to(dtype=self.dtype)
        return {"images": pixels, "noise": noise, "timestep": timestep}

    def _request_noises(
        self, prepared: Sequence[_PreparedRequest]
    ) -> list[torch.Tensor]:
        """Draw one advancing random stream per request, matching HF.

        The official implementation creates one generator for each request and
        passes it through every conditional-image VAE sample. Re-seeding each
        image gives equal-shaped source images identical posterior noise, which
        changes multi-image conditioning even though single-image tests pass.
        """
        if self.sample_mode == "mean":
            return []

        def draw(device: torch.device) -> list[torch.Tensor]:
            # Match the posterior parameter dtype used by HF sampling.
            noise_dtype = torch.float16 if self.encode_fp16 else torch.float32
            rows: list[torch.Tensor] = []
            for request in prepared:
                seed = request.images[0].seed
                generator = torch.Generator(device=device).manual_seed(int(seed))
                for image in request.images:
                    # CUDA RNG depends on the 5-D batch-of-one shape used by HF.
                    shape = (
                        1,
                        self.latent_channels,
                        1,
                        int(image.pixels.shape[-2]) // self.ffactor_spatial,
                        int(image.pixels.shape[-1]) // self.ffactor_spatial,
                    )
                    rows.append(
                        torch.randn(
                            shape,
                            generator=generator,
                            device=device,
                            dtype=noise_dtype,
                        ).squeeze(0)
                    )
            return rows

        try:
            return draw(self.device)
        except (RuntimeError, TypeError, NotImplementedError):
            return [row.to(self.device) for row in draw(torch.device("cpu"))]

    def collate(self, prepared: Sequence[_PreparedRequest]) -> VaeEncoderBatch:
        if not prepared:
            raise ValueError("HunyuanImage3 VAE collate requires an input")
        flattened = [image for request in prepared for image in request.images]
        noises = self._request_noises(prepared)
        lengths = torch.tensor(
            [len(request.images) for request in prepared], dtype=torch.int64
        )
        shapes = {tuple(image.pixels.shape) for image in flattened}
        tensors = (
            self._group_tensors(flattened, noises) if len(shapes) == 1 else {}
        )
        spatial_shapes = [
            (
                int(image.pixels.shape[-2]) // self.ffactor_spatial // self.patch_size,
                int(image.pixels.shape[-1]) // self.ffactor_spatial // self.patch_size,
            )
            for image in flattened
        ]
        return VaeEncoderBatch(
            tensors=tensors,
            lengths=lengths,
            metadata={
                "images": flattened,
                "noises": noises,
                "homogeneous": len(shapes) == 1,
                "spatial_shapes": spatial_shapes,
            },
        )

    def _project(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        autocast_enabled = self.device.type in {"cuda", "npu"} and self.encode_fp16
        with self.accelerator_autocast(
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            encoded = self.vae.encode(tensors["images"])
            distribution = getattr(encoded, "latent_dist", None)
            if distribution is None and isinstance(encoded, tuple) and encoded:
                distribution = encoded[0]
            if not hasattr(distribution, "mean"):
                raise TypeError("HunyuanImage3 VAE encode returned no distribution")
            noise = tensors["noise"].to(dtype=distribution.mean.dtype)
            if tuple(noise.shape) != tuple(distribution.mean.shape):
                raise ValueError(
                    "VAE noise/latent shape mismatch: "
                    f"{tuple(noise.shape)} != {tuple(distribution.mean.shape)}"
                )
            latent = distribution.mean
            if self.sample_mode == "sample":
                latent = latent + distribution.std * noise

            shift_factor = getattr(self.vae, "shift_factor", None)
            scaling_factor = getattr(self.vae, "scaling_factor", None)
            if shift_factor is not None:
                latent = latent - float(shift_factor)
            if scaling_factor is not None:
                latent = latent * float(scaling_factor)
            if latent.dim() == 5:
                latent = latent.squeeze(2)
            sequence, _, _ = self.patch_embed(
                latent.to(dtype=self.dtype), tensors["timestep"]
            )
        return sequence

    def forward(self, batch: VaeEncoderBatch):
        if batch.metadata["homogeneous"]:
            return self._project(batch.tensors)

        images: list[_PreparedImage] = batch.metadata["images"]
        noises: list[torch.Tensor] = batch.metadata["noises"]
        grouped: dict[tuple[int, ...], list[tuple[int, _PreparedImage]]] = {}
        for index, image in enumerate(images):
            grouped.setdefault(tuple(image.pixels.shape), []).append((index, image))
        outputs: list[torch.Tensor | None] = [None] * len(images)
        for members in grouped.values():
            sequence = self._project(
                self._group_tensors(
                    [image for _, image in members],
                    [noises[index] for index, _ in members],
                )
            )
            for row, (index, _) in enumerate(members):
                outputs[index] = sequence[row]
        if any(output is None for output in outputs):
            raise RuntimeError("failed to restore a mixed-resolution VAE batch")
        return outputs

    def graph_key(self, batch: VaeEncoderBatch) -> tuple[Any, ...] | None:
        if not batch.metadata.get("homogeneous"):
            return None
        return (
            self.model_family,
            self.sample_mode,
            self.enable_tiling,
            tuple(
                (name, tuple(value.shape), str(value.dtype))
                for name, value in sorted(batch.tensors.items())
            ),
        )

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._project(tensors)

    def split(self, output: Any, batch: VaeEncoderBatch) -> List[VaeEncoderResult]:
        image_outputs = (
            list(output) if isinstance(output, list) else list(output.unbind(0))
        )
        spatial_shapes = batch.metadata["spatial_shapes"]
        if len(image_outputs) != len(spatial_shapes):
            raise ValueError(
                f"VAE output count {len(image_outputs)} != image count "
                f"{len(spatial_shapes)}"
            )
        for image_output, (token_height, token_width) in zip(
            image_outputs, spatial_shapes
        ):
            expected_tokens = int(token_height) * int(token_width)
            if int(image_output.numel() // self.hidden_size) != expected_tokens:
                raise ValueError(
                    "projected VAE token/grid mismatch: "
                    f"tokens={image_output.numel() // self.hidden_size} "
                    f"grid={token_height}x{token_width}"
                )
        results: list[VaeEncoderResult] = []
        offset = 0
        for image_count in batch.lengths.tolist():
            count = int(image_count)
            rows = image_outputs[offset : offset + count]
            grids = spatial_shapes[offset : offset + count]
            offset += count
            latents = torch.cat(
                [row.reshape(-1, self.hidden_size) for row in rows], dim=0
            )
            spatial = torch.tensor(grids, dtype=torch.int32, device="cpu")
            results.append(
                VaeEncoderResult(
                    embeddings=declare_output(latents, device=self.device),
                    spatial_shapes=spatial,
                    token_count=int(latents.shape[0]),
                    metadata={"image_count": count},
                )
            )
        return results


__all__ = ["HunyuanImage3VaeEncoderHook"]
