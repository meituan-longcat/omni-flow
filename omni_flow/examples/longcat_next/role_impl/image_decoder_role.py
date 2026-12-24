"""LongCat Next image-token specialization for the common VAE decoder role."""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder.vae_decoder import (
    ImageDecoderBatch,
    ImageDecoderOutput,
    ImageDecoderRequest,
    ImageDecoderRole,
)
from omni_flow.compute_flow.utils.modeling import load_module_from_safetensors
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def load_image_decoder_config(config_path: str):
    """Read the decoder's config sections without instantiating the encoder.

    The checkpoint's remote full-model config also constructs a CLIP config
    for a custom vision encoder. Transformers 5.6 validates that unrelated
    config before the decoder can read its own parameters.
    """
    from transformers import PretrainedConfig

    raw, _ = PretrainedConfig.get_config_dict(config_path)
    quantizer = PretrainedConfig(**raw["visual_quantizer_config"])
    quantizer.feature_decoder_config = PretrainedConfig(
        **raw["visual_quantizer_config"]["feature_decoder_config"]
    )
    decoder_raw = raw["visual_decoder_config"]
    decoder = PretrainedConfig(**decoder_raw)
    for name in ("image_decoder_config", "transformer_config", "vae_config", "scheduler_config"):
        setattr(decoder, name, PretrainedConfig(**decoder_raw.get(name, {})))
    return PretrainedConfig(
        visual_quantizer_config=quantizer, visual_decoder_config=decoder,
    )


class LongcatNextImageDecoderRole(ImageDecoderRole):
    """Decode LongCat VQ tokens through its visual decoder and refiner VAE.

    Actor lifecycle, device selection, shared-memory input resolution and PNG
    persistence are inherited from :class:`ImageDecoderRole`. This example
    owns the discrete-token protocol, checkpoint layout, codebook lookup and
    refiner/VAE semantics.
    """

    default_output_name = "image_file"
    # Preserve the example's graph-visible relative path contract.
    default_output_dir = ""

    def _initialize_decoder(self) -> None:
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.image_refiner import (
            ImageRefinerContainer,
            RefinerImageProcessor,
            RefinerPipeline,
            de_transform,
        )
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.modular_longcat_next_visual import (
            VisionTransformerDecoder,
        )
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.refiner_modules import (
            FlowMatchEulerDiscreteScheduler,
        )
        from omni_flow.examples.longcat_next.encoder.navit_vq_model import (
            VisualQuantizer,
        )
        if not self.model_path:
            raise ValueError(
                "image_decoder.backend_params.model_path or "
                "OMNI_FLOW_MODEL_ROOT is required"
            )
        config_path = str(
            self.backend_params.get("config_path")
            or os.path.join(self.model_path, "nmm_infer")
        )
        image_model_path = str(
            self.backend_params.get("image_model_path") or self.model_path
        )
        decoder_path = str(
            self.backend_params.get("image_decoder_path")
            or os.path.join(
                self.model_path, "image_decoder/image_decoder.safetensors"
            )
        )

        self.hf_config = load_image_decoder_config(config_path)

        def prepare(module):
            module.to(device=self.device, dtype=self.dtype).eval()

        quantizer = self.load_managed_model(
            build_model=lambda: VisualQuantizer(
                self.hf_config.visual_quantizer_config
            ),
            load_weights=lambda model: load_module_from_safetensors(
                model,
                image_model_path,
                prefix="model.visual_tokenizer.visual_bridge_model.quantizer.",
                strict=True,
            ),
            postprocess=prepare,
            weight_root=image_model_path,
            target_device=self.device,
        )
        self.quantizer = quantizer
        self.codebooks = tuple(quantizer.quantize.codebooks)
        self.codebook_sizes = tuple(
            int(getattr(codebook, "n_embed", codebook.embed.shape[0]))
            for codebook in self.codebooks
        )

        decoder_config = self.hf_config.visual_decoder_config
        self.image_decoder = self.load_managed_model(
            build_model=lambda: VisionTransformerDecoder(
                decoder_config.image_decoder_config
            ),
            load_weights=lambda model: load_module_from_safetensors(
                model,
                decoder_path,
                prefix="image_decoder.",
                strict=True,
            ),
            postprocess=prepare,
            weight_root=decoder_path,
            target_device=self.device,
        )
        image_refiner = self.load_managed_model(
            build_model=lambda: ImageRefinerContainer(decoder_config),
            load_weights=lambda model: load_module_from_safetensors(
                model,
                decoder_path,
                prefix="image_refiner.",
                strict=True,
            ),
            postprocess=prepare,
            weight_root=decoder_path,
            target_device=self.device,
        )
        scheduler_config = decoder_config.scheduler_config
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=scheduler_config.num_train_timesteps,
            dynamic_time_shift=scheduler_config.dynamic_time_shift,
        )
        self.refiner_pipeline = RefinerPipeline(
            vae=image_refiner.vae,
            transformer=image_refiner.base_transformer,
            scheduler=scheduler,
            cond_proj=image_refiner.cond_proj,
        )
        self.refiner_pipeline.set_progress_bar_config(disable=True)
        self._de_transform = de_transform
        self._refiner_image_processor = RefinerImageProcessor
        self._default_refiner_seed = int(
            self.backend_params.get("refiner_seed", 42)
        )
        self._default_refiner_steps = int(
            self.backend_params.get("refiner_steps", 28)
        )
        self._default_text_guidance = float(
            self.backend_params.get("refiner_text_guidance_scale", 1.5)
        )
        self._default_image_guidance = float(
            self.backend_params.get("refiner_image_guidance_scale", 1.5)
        )
        logger.info(
            "LongCat image decoder initialized device=%s dtype=%s decoder=%s",
            self.device,
            self.dtype,
            type(self.image_decoder).__name__,
        )

    @staticmethod
    def _request_options(input_params: Mapping[str, Any]) -> Mapping[str, Any]:
        raw = input_params.get("mm_infos")
        if isinstance(raw, list):
            raw = raw[0] if raw else "{}"
        if isinstance(raw, str):
            try:
                decoded = json.loads(raw)
            except (TypeError, ValueError):
                return {}
            return decoded if isinstance(decoded, Mapping) else {}
        return raw if isinstance(raw, Mapping) else {}

    @staticmethod
    def _float_pair(value: Any, *, name: str) -> tuple[float, float]:
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{name} must contain exactly two numbers")
        return float(value[0]), float(value[1])

    def _normalize_decode_request(
        self, meta, input_params: Mapping[str, Any]
    ) -> ImageDecoderRequest | None:
        del meta
        options = self._request_options(input_params)
        multi_tokens = input_params.get("image_tokens")
        if not bool(options.get("gen_image", False)) or multi_tokens is None:
            return None
        multi_tokens = torch.as_tensor(multi_tokens, device=self.device)
        if multi_tokens.ndim != 2 or int(multi_tokens.shape[0]) == 0:
            raise ValueError(
                "LongCat image_tokens must be a non-empty [N, codebooks] tensor"
            )
        tokens = multi_tokens[multi_tokens[:, 0] >= 0].to(torch.long)
        token_w = int(options.get("token_w", 0) or 0)
        token_h = int(options.get("token_h", 0) or 0)
        if token_h <= 0 or token_w <= 0:
            raise ValueError("LongCat image decode requires positive token_h/token_w")
        expected_tokens = token_h * token_w
        if tuple(tokens.shape) != (expected_tokens, len(self.codebooks)):
            raise ValueError(
                "LongCat image token/grid mismatch: "
                f"tokens={tuple(tokens.shape)} expected="
                f"({expected_tokens}, {len(self.codebooks)}) for "
                f"token_h={token_h} token_w={token_w}"
            )
        for index, size in enumerate(self.codebook_sizes):
            column = tokens[:, index]
            if int(column.min()) < 0 or int(column.max()) >= size:
                raise ValueError(
                    f"LongCat codebook {index} token outside [0, {size}): "
                    f"min={int(column.min())} max={int(column.max())}"
                )
        metadata = {
            "token_h": token_h,
            "token_w": token_w,
            "seed": int(options.get("refiner_seed", self._default_refiner_seed)),
            "steps": int(options.get("refiner_steps", self._default_refiner_steps)),
            "text_guidance": float(
                options.get(
                    "refiner_text_guidance_scale", self._default_text_guidance
                )
            ),
            "image_guidance": float(
                options.get(
                    "refiner_image_guidance_scale", self._default_image_guidance
                )
            ),
            "cfg_range": self._float_pair(
                options.get("refiner_cfg_range", (0.0, 1.0)),
                name="refiner_cfg_range",
            ),
        }
        if metadata["steps"] <= 0:
            raise ValueError("LongCat refiner_steps must be positive")
        return ImageDecoderRequest(payload=tokens, metadata=metadata)

    def _decode_bucket_key(
        self, request: ImageDecoderRequest
    ) -> tuple[Any, ...]:
        metadata = request.metadata
        return (
            tuple(request.payload.shape),
            int(metadata["token_h"]),
            int(metadata["token_w"]),
            int(metadata["steps"]),
            float(metadata["text_guidance"]),
            float(metadata["image_guidance"]),
            tuple(metadata["cfg_range"]),
        )

    def _collate_decode_requests(
        self, requests: Sequence[ImageDecoderRequest]
    ) -> ImageDecoderBatch:
        if not requests:
            raise ValueError("LongCat image decoder batch cannot be empty")
        tokens = torch.stack(
            [request.payload for request in requests], dim=0
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        return ImageDecoderBatch(
            tensors={"image_tokens": tokens},
            metadata={"requests": list(requests)},
        )

    def _decode_batch(self, batch: ImageDecoderBatch):
        tokens = batch.tensors["image_tokens"]
        requests = batch.metadata["requests"]
        batch_size = int(tokens.shape[0])

        quant_features = None
        for index, codebook in enumerate(self.codebooks):
            feature = codebook.embed[tokens[..., index].to(codebook.embed.device)]
            quant_features = (
                feature if quant_features is None else quant_features + feature
            )
        quant_features = quant_features.to(self.device, dtype=self.dtype)

        token_h = int(requests[0].metadata["token_h"])
        token_w = int(requests[0].metadata["token_w"])
        merge = int(self.image_decoder.spatial_merge_size)
        grid = (1, token_h * merge, token_w * merge)
        decoder_output = self.image_decoder(
            quant_features.reshape(-1, quant_features.shape[-1]).contiguous(),
            [grid] * batch_size,
            return_pixel_features=False,
        )
        decoded = decoder_output.get("images") or []
        if len(decoded) != batch_size:
            raise RuntimeError(
                "LongCat coarse decoder returned "
                f"{len(decoded)} images for batch size {batch_size}"
            )

        image_mean = (0.48145466, 0.4578275, 0.40821073)
        image_std = (0.26862954, 0.26130258, 0.27577711)
        ref_images = torch.stack([
            self._refiner_image_processor.normalize(
                self._de_transform(
                    image,
                    mean=image_mean,
                    std=image_std,
                    rescale_factor=1 / 255,
                )
            ).squeeze(0).to(self.device)
            for image in decoded
        ])
        generators = [
            torch.Generator(device=self.device).manual_seed(
                int(request.metadata["seed"])
            )
            for request in requests
        ]
        metadata = requests[0].metadata
        return self.refiner_pipeline._denoise_once(
            cond_tokens=quant_features,
            ref_img=ref_images,
            num_inference_steps=int(metadata["steps"]),
            generator=generators,
            output_type="pil",
            text_guidance_scale=float(metadata["text_guidance"]),
            image_guidance_scale=float(metadata["image_guidance"]),
            cfg_range=tuple(metadata["cfg_range"]),
            enable_processor_bar=False,
        )

    def _split_decode_batch(self, output, batch, metas):
        del batch
        images = list(output)
        if len(images) != len(metas):
            raise RuntimeError(
                f"LongCat refiner returned {len(images)} images for "
                f"{len(metas)} requests"
            )
        return [
            ImageDecoderOutput(
                image=image,
                filename=(meta.gc_id.split("-")[-1]
                          if meta.gc_id else meta.session_id),
            )
            for image, meta in zip(images, metas)
        ]


__all__ = ["LongcatNextImageDecoderRole"]
