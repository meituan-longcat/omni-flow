"""Dynamic-batching Qwen3-Omni vision and audio encoder hooks."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import (
    load_audio,
    load_audio_with_rate,
)
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
    AudioReferenceArtifact,
    pad_last_dim,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import (
    register_audio_encoder_hook,
)
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import (
    load_image,
    load_image_rgb_array,
)
from omni_flow.compute_flow.ops.audio import DeviceAudioMelFrontend
from omni_flow.compute_flow.ops.transfer import PinnedTransferRing
from omni_flow.compute_flow.ops.vision import patchify_spatial_temporal_images
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.encoder.vision_encoder.video_io import (
    SGLangQwenVideoPreprocessor,
    qwen_media_options,
    qwen_video_source_and_options,
)


from omni_flow.examples.qwen3_omni.role_impl.layout import DEEPSTACK_EMBEDS_KEY
IMAGE_GRID_THW_KEY = "image_grid_thw"
VIDEO_GRID_THW_KEY = "video_grid_thw"
SECOND_PER_GRID_TS_KEY = "second_per_grid_ts"
AUDIO_FEATURE_LENGTHS_KEY = "audio_feature_lengths"


def _root_config(model_path: str) -> dict[str, Any]:
    with (Path(model_path) / "config.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def _load_prefixed_module(
    module: torch.nn.Module,
    *,
    model_path: str,
    prefix: str,
    device: torch.device,
) -> torch.nn.Module:
    """Compatibility loader for non-encoder Qwen3-Omni components.

    Encoder towers use their shard-aware local loaders below.  Code2Wav still
    has an exact Transformers module layout and shares this selective loader.
    """

    from omni_flow.compute_flow.utils.modeling import load_module_from_safetensors

    parameter = next(module.parameters(), None)
    if parameter is not None and parameter.is_meta:
        module.to_empty(device=device)
    load_module_from_safetensors(
        module, model_path, prefix=prefix, strict=True, device="cpu"
    )
    return module.requires_grad_(False).eval()


def _one_grid(value: Any) -> torch.Tensor:
    grid = torch.as_tensor(value, dtype=torch.long).reshape(-1, 3).cpu()
    if grid.shape[0] != 1:
        raise ValueError("one graph vision frame must contain exactly one image/video")
    return grid


def _visual_token_count(grid: torch.Tensor, spatial_merge_size: int) -> int:
    divisor = int(spatial_merge_size) ** 2
    raw = int(grid.prod().item())
    if raw % divisor:
        raise ValueError(f"visual grid size {raw} is not divisible by {divisor}")
    return raw // divisor


@dataclass
class _PreparedVisual:
    modality: str
    pixels: torch.Tensor | None
    grid: torch.Tensor
    second_per_grid_ts: torch.Tensor | None = None
    raw_rgb: torch.Tensor | None = None
    target_hw: tuple[int, int] | None = None


@register_vision_encoder_hook("qwen3_omni", "qwen3-omni")
class Qwen3OmniVisionEncoderHook(VisionEncoderHook):
    model_family = "qwen3_omni"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformers import AutoProcessor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeVisionEncoderConfig,
        )

        from omni_flow.compute_flow.utils.modeling import TensorParallelContext
        from omni_flow.examples.qwen3_omni.role_impl.modeling.encoders import (
            Qwen3OmniVisionEncoder,
        )
        from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
            load_qwen3_vl_vision_weights,
        )

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=bool(self.config.get("trust_remote_code", True)),
        )
        self.video_preprocessor = SGLangQwenVideoPreprocessor.create()
        raw = _root_config(self.model_path)["thinker_config"]["vision_config"]
        vision_config = Qwen3OmniMoeVisionEncoderConfig(**raw)
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        tp_context = self.model_parallel_context

        self.model = self.load_managed_model(
            build_model=lambda: Qwen3OmniVisionEncoder(
                vision_config,
                context=tp_context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            ),
            load_weights=lambda model: load_qwen3_vl_vision_weights(
                model, self.model_path
            ),
            postprocess=lambda model: model.requires_grad_(False).eval(),
            weight_root=f"{self.model_path}::qwen3_omni_vision",
            target_device=self.device,
        )
        self.spatial_merge_size = int(self.model.spatial_merge_size)
        self.deepstack_layers = len(self.model.deepstack_visual_indexes)
        image_proc = getattr(self.processor, "image_processor", None)
        self._patch_size = int(
            getattr(image_proc, "patch_size", getattr(vision_config, "patch_size", 16))
        )
        self._temporal_patch_size = int(
            getattr(
                image_proc,
                "temporal_patch_size",
                getattr(vision_config, "temporal_patch_size", 2),
            )
        )
        self._merge_size = int(getattr(image_proc, "merge_size", self.spatial_merge_size))
        size_cfg = getattr(image_proc, "size", None) or {}
        self._min_pixels = int(
            getattr(image_proc, "min_pixels", None)
            or (size_cfg.get("shortest_edge") if isinstance(size_cfg, Mapping) else None)
            or 3136
        )
        self._max_pixels = int(
            getattr(image_proc, "max_pixels", None)
            or (size_cfg.get("longest_edge") if isinstance(size_cfg, Mapping) else None)
            or 12845056
        )
        mean = tuple(
            float(v) for v in (getattr(image_proc, "image_mean", None) or (0.5, 0.5, 0.5))
        )
        std = tuple(
            float(v) for v in (getattr(image_proc, "image_std", None) or (0.5, 0.5, 0.5))
        )
        self._gpu_image_preprocess = (
            bool(self.config.get("gpu_image_preprocess", True))
            and self.device.type != "cpu"
            and image_proc is not None
        )
        if self._gpu_image_preprocess:
            self._img_scale_gpu = torch.tensor(
                [1.0 / (255.0 * s) for s in std], dtype=torch.float32, device=self.device
            ).view(1, 3, 1, 1)
            self._img_bias_gpu = torch.tensor(
                [-m / s for m, s in zip(mean, std)], dtype=torch.float32, device=self.device
            ).view(1, 3, 1, 1)
        self._vision_pin_ring = PinnedTransferRing.for_device(
            self.device,
            dtype=torch.uint8,
            slots=4,
            initial_capacity=4 * 1024 * 1024,
        )
        if self.device.type == "cuda" and hasattr(
            self.model, "enable_runtime_optimizations"
        ):
            enable_cg = bool(self.config.get("enable_cuda_graph", False))
            buckets = self.config.get("cuda_graph_token_buckets")
            opt_kwargs: dict[str, Any] = {
                "enable_cuda_graph": enable_cg,
            }
            if buckets:
                opt_kwargs["graph_buckets"] = tuple(int(v) for v in buckets)
            max_segs = self.config.get("cuda_graph_max_segments")
            if max_segs:
                opt_kwargs["max_segments"] = int(max_segs)
            self.model.enable_runtime_optimizations(**opt_kwargs)

    @staticmethod
    def _options(options: Mapping[str, Any]) -> dict[str, Any]:
        return qwen_media_options(options)

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVisual:
        modality = str(options.get("modality", "image")).lower()
        kwargs = self._options(options)
        if modality == "image" and isinstance(payload, Mapping):
            kwargs.update(self._options(payload))
            payload = (
                payload.get("url")
                or payload.get("image_url")
                or payload.get("path")
                or payload.get("data")
            )
        if modality == "video":
            payload, kwargs = qwen_video_source_and_options(payload, kwargs)
            # Qwen's published evaluation protocol samples videos at 2 fps.
            # A deterministic frame cap is also required for C=32 CI: without
            # it, long Video-MME clips can expand one request into hundreds of
            # frames and make the packed vision batch allocate tens of GiB.
            config = getattr(self, "config", {})
            if "nframes" not in kwargs:
                kwargs.setdefault("fps", float(config.get("video_fps", 2.0)))
                kwargs.setdefault(
                    "max_frames", int(config.get("video_max_frames", 20))
                )
        if modality == "image":
            if getattr(self, "_gpu_image_preprocess", False) and not any(
                k not in ("min_pixels", "max_pixels") for k in kwargs
            ):
                rgb_arr = load_image_rgb_array(payload)
                height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                factor = self._patch_size * self._merge_size
                min_px = int(kwargs.get("min_pixels") or self._min_pixels)
                max_px = int(kwargs.get("max_pixels") or self._max_pixels)
                h_bar = max(factor, round(height / factor) * factor)
                w_bar = max(factor, round(width / factor) * factor)
                if h_bar * w_bar > max_px:
                    beta = math.sqrt((height * width) / max_px)
                    h_bar = max(factor, math.floor(height / beta / factor) * factor)
                    w_bar = max(factor, math.floor(width / beta / factor) * factor)
                elif h_bar * w_bar < min_px:
                    beta = math.sqrt(min_px / max(1, height * width))
                    h_bar = math.ceil(height * beta / factor) * factor
                    w_bar = math.ceil(width * beta / factor) * factor
                raw_rgb = torch.from_numpy(rgb_arr)
                grid = torch.tensor(
                    [[1, h_bar // self._patch_size, w_bar // self._patch_size]],
                    dtype=torch.long,
                )
                return _PreparedVisual(
                    modality=modality,
                    pixels=None,
                    grid=grid,
                    second_per_grid_ts=None,
                    raw_rgb=raw_rgb,
                    target_hw=(h_bar, w_bar),
                )
            processed = self.processor(
                text=[getattr(self.processor, "image_token", "<|image_pad|>")],
                images=[load_image(payload)],
                return_tensors="pt",
                **kwargs,
            )
            pixels = processed["pixel_values"]
            grid = processed["image_grid_thw"]
        elif modality == "video":
            processed = self.video_preprocessor.process(
                self.processor, payload, kwargs
            )
            pixels = processed.get("pixel_values_videos", processed.get("pixel_values"))
            grid = processed["video_grid_thw"]
        else:
            raise ValueError(f"unsupported visual modality {modality!r}")
        seconds = None
        if modality == "video":
            timing = processed.get("video_second_per_grid", processed.get("second_per_grid_ts"))
            if timing is None:
                raise ValueError("video processor must return temporal grid spacing")
            seconds = torch.as_tensor(timing, dtype=torch.float32).reshape(-1).cpu()
            if seconds.numel() != 1 or not torch.isfinite(seconds).all() or not (seconds > 0).all():
                raise ValueError("one video requires one finite positive temporal grid spacing")
        return _PreparedVisual(
            modality=modality,
            pixels=torch.as_tensor(pixels).cpu().contiguous(),
            grid=_one_grid(grid),
            second_per_grid_ts=seconds,
        )

    def _preprocess_gpu_images_batched(
        self, image_items: Sequence[_PreparedVisual]
    ) -> torch.Tensor:
        patch = self._patch_size
        merge = self._merge_size
        temporal_patch = self._temporal_patch_size
        patch_dim = 3 * temporal_patch * patch * patch
        patch_chunks: list[torch.Tensor | None] = [None] * len(image_items)
        batched_enabled = os.environ.get(
            "OMNI_FLOW_VISION_BATCHED_RESIZE", "1"
        ).strip().lower() not in ("0", "false", "no", "off")

        groups: dict[tuple[int, ...], list[int]] = {}
        for idx, item in enumerate(image_items):
            if item.raw_rgb is not None and item.target_hw is not None:
                oh, ow = int(item.raw_rgb.shape[0]), int(item.raw_rgb.shape[1])
                rh, rw = int(item.target_hw[0]), int(item.target_hw[1])
                group_key = (oh, ow, rh, rw) if batched_enabled else (oh, ow, rh, rw, idx)
                groups.setdefault(group_key, []).append(idx)
            else:
                patch_chunks[idx] = item.pixels.to(
                    self.device, dtype=self.dtype, non_blocking=True
                )

        with torch.inference_mode():
            for key, indices in groups.items():
                oh, ow, rh, rw = int(key[0]), int(key[1]), int(key[2]), int(key[3])
                bs = len(indices)
                raw_list = [image_items[i].raw_rgb for i in indices]
                if bs == 1 and self.device.type == "cpu":
                    x_u8 = raw_list[0].unsqueeze(0)
                elif self.device.type != "cpu" and self._vision_pin_ring is not None:
                    total_bytes = bs * oh * ow * 3
                    with self._vision_pin_ring.lease(total_bytes) as slot:
                        host_batch = slot.buffer[:total_bytes].view(bs, oh, ow, 3)
                        for row_idx, raw in enumerate(raw_list):
                            host_batch[row_idx].copy_(raw)
                        x_u8 = slot.to_device(host_batch, self.device)
                else:
                    x_u8 = torch.stack(raw_list, dim=0).to(
                        device=self.device, non_blocking=(self.device.type != "cpu")
                    )

                pixels = x_u8.permute(0, 3, 1, 2).to(torch.float32)
                if oh != rh or ow != rw:
                    pixels = F.interpolate(
                        pixels,
                        size=(rh, rw),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                pixels = pixels.clamp_(0.0, 255.0)
                pixels = pixels * self._img_scale_gpu + self._img_bias_gpu
                pixels = patchify_spatial_temporal_images(
                    pixels,
                    patch_size=patch,
                    merge_size=merge,
                    temporal_patch_size=temporal_patch,
                ).to(dtype=self.dtype)
                for row_idx, orig_idx in enumerate(indices):
                    patch_chunks[orig_idx] = pixels[row_idx]

        resolved = [chunk for chunk in patch_chunks if chunk is not None]
        return (
            resolved[0].contiguous()
            if len(resolved) == 1
            else torch.cat(resolved, dim=0).contiguous()
        )

    def collate(self, prepared: Sequence[_PreparedVisual]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("vision collate requires at least one item")
        tensors: dict[str, torch.Tensor] = {}
        image_items = [item for item in prepared if item.modality == "image"]
        video_items = [item for item in prepared if item.modality == "video"]
        if image_items:
            if any(item.raw_rgb is not None for item in image_items):
                tensors["pixel_values"] = self._preprocess_gpu_images_batched(
                    image_items
                )
            else:
                tensors["pixel_values"] = torch.cat(
                    [item.pixels for item in image_items], dim=0
                ).to(self.device, dtype=self.dtype, non_blocking=True)
            tensors["image_grid_thw"] = torch.cat(
                [item.grid for item in image_items], dim=0
            ).to(self.device)
        if video_items:
            tensors["pixel_values_videos"] = torch.cat(
                [item.pixels for item in video_items], dim=0
            ).to(self.device, dtype=self.dtype, non_blocking=True)
            tensors["video_grid_thw"] = torch.cat(
                [item.grid for item in video_items], dim=0
            ).to(self.device)
        lengths = torch.tensor(
            [
                _visual_token_count(item.grid, self.spatial_merge_size)
                for item in prepared
            ],
            dtype=torch.long,
        )
        return VisionEncoderBatch(
            tensors=tensors,
            token_lengths=lengths,
            metadata={"prepared": list(prepared)},
        )

    def forward(self, batch: VisionEncoderBatch) -> dict[str, torch.Tensor]:
        output: dict[str, Any] = {}
        with torch.inference_mode():
            for modality, pixel_key, grid_key, embed_key, deep_key in (
                (
                    "image",
                    "pixel_values",
                    "image_grid_thw",
                    "image_embeds",
                    "deepstack_visual_embeds_image",
                ),
                (
                    "video",
                    "pixel_values_videos",
                    "video_grid_thw",
                    "video_embeds",
                    "deepstack_visual_embeds_video",
                ),
            ):
                if pixel_key not in batch.tensors:
                    continue
                positions, cos, sin, sequence_lengths = self.model.position_inputs(
                    batch.tensors[grid_key]
                )
                encoded = self.model(
                    batch.tensors[pixel_key], positions, cos, sin, sequence_lengths
                )
                width = int(self.model.out_hidden_size)
                output[embed_key] = encoded[:, :width]
                output[deep_key] = encoded[:, width:]
        return output

    @staticmethod
    def _packed_deepstack(
        value: Any, token_count: int, like: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (list, tuple)) and value:
            return torch.cat([torch.as_tensor(item) for item in value], dim=-1)
        return like.new_empty((token_count, 0))

    def split(
        self, output: dict[str, torch.Tensor], batch: VisionEncoderBatch
    ) -> list[VisionEncoderResult]:
        prepared: list[_PreparedVisual] = batch.metadata["prepared"]
        by_modality: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for modality, emb_key, deep_key in (
            ("image", "image_embeds", "deepstack_visual_embeds_image"),
            ("video", "video_embeds", "deepstack_visual_embeds_video"),
        ):
            indices = [
                i for i, item in enumerate(prepared) if item.modality == modality
            ]
            if not indices:
                continue
            lengths = [int(batch.token_lengths[i]) for i in indices]
            embeddings = split_by_lengths(output[emb_key], lengths)
            packed_deep = self._packed_deepstack(
                output.get(deep_key), sum(lengths), output[emb_key]
            )
            deep_parts = split_by_lengths(packed_deep, lengths)
            by_modality[modality] = list(zip(embeddings, deep_parts))

        cursors = {"image": 0, "video": 0}
        results: list[VisionEncoderResult] = []
        for index, item in enumerate(prepared):
            cursor = cursors[item.modality]
            embedding, deepstack = by_modality[item.modality][cursor]
            cursors[item.modality] += 1
            grid_key = (
                IMAGE_GRID_THW_KEY if item.modality == "image" else VIDEO_GRID_THW_KEY
            )
            auxiliary = {
                grid_key: item.grid,
            }
            if item.modality == "video":
                if item.second_per_grid_ts is None:
                    raise ValueError("prepared video is missing temporal grid spacing")
                auxiliary[SECOND_PER_GRID_TS_KEY] = item.second_per_grid_ts
            results.append(
                VisionEncoderResult(
                    embedding=declare_output(embedding, device=self.device),
                    token_count=int(batch.token_lengths[index]),
                    auxiliary={
                        **auxiliary,
                        DEEPSTACK_EMBEDS_KEY: declare_output(
                            deepstack, device=self.device
                        ),
                    },
                    metadata={"modality": item.modality},
                )
            )
        return results


@register_audio_encoder_hook("qwen3_omni", "qwen3-omni")
class Qwen3OmniAudioEncoderHook(AudioEncoderHook):
    model_family = "qwen3_omni"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformers import AutoProcessor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoderConfig,
        )

        from omni_flow.compute_flow.utils.modeling import TensorParallelContext
        from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import (
            _load_audio_tower_weights,
        )
        from omni_flow.examples.qwen3_omni.role_impl.modeling.encoders import (
            Qwen3OmniAudioEncoder,
        )

        processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=bool(self.config.get("trust_remote_code", True)),
        )
        self.feature_extractor = getattr(processor, "feature_extractor", None)
        if self.feature_extractor is None:
            audio_processor = getattr(processor, "audio_processor", None)
            self.feature_extractor = getattr(audio_processor, "feature_extractor", None)
        if self.feature_extractor is None:
            raise RuntimeError(
                "Qwen3-Omni processor exposes no audio feature extractor"
            )
        self.sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000))
        raw = _root_config(self.model_path)["thinker_config"]["audio_config"]
        audio_config = Qwen3OmniMoeAudioEncoderConfig(**raw)
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        tp_context = self.model_parallel_context
        self.model = self.load_managed_model(
            build_model=lambda: Qwen3OmniAudioEncoder(
                audio_config,
                context=tp_context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            ),
            load_weights=lambda model: _load_audio_tower_weights(
                model, self.model_path
            ),
            postprocess=lambda model: model.requires_grad_(False).eval(),
            weight_root=f"{self.model_path}::qwen3_omni_audio",
            target_device=self.device,
        )
        self.audio_config = audio_config
        env_gpu_resample = os.environ.get("OMNI_FLOW_AUDIO_GPU_RESAMPLE")
        if env_gpu_resample is not None:
            gpu_resample_cfg = env_gpu_resample.strip().lower() in ("1", "true", "yes", "on")
        else:
            gpu_resample_cfg = bool(self.config.get("gpu_resample", False))
        self._mel_frontend = DeviceAudioMelFrontend(
            device=self.device,
            dtype=self.dtype,
            sample_rate=self.sample_rate,
            n_fft=getattr(self.feature_extractor, "n_fft", None),
            hop_length=getattr(self.feature_extractor, "hop_length", None),
            mel_filters=getattr(self.feature_extractor, "mel_filters", None),
            enable_device_mel=bool(self.config.get("gpu_mel_frontend", True)),
            enable_device_resample=gpu_resample_cfg,
        )
        self._gpu_mel_enabled = self._mel_frontend.enabled
        self._gpu_resample_enabled = self._mel_frontend.resample_enabled
        if self.device.type == "cuda" and hasattr(
            self.model, "enable_runtime_optimizations"
        ):
            enable_cg = bool(self.config.get("enable_cuda_graph", False))
            buckets = self.config.get("cuda_graph_token_buckets")
            opt_kwargs = {
                "enable_cuda_graph": enable_cg,
                "use_channels_last": bool(self.config.get("conv_channels_last", True)),
            }
            if buckets:
                opt_kwargs["graph_buckets"] = tuple(int(v) for v in buckets)
            self.model.enable_runtime_optimizations(**opt_kwargs)

    def compile_specs(self):
        from omni_flow.compute_flow.encoder.audio_encoder.compile import (
            AudioEncoderCompileSpec,
        )

        parameter = next(self.model.parameters())
        tokens = int(self.config.get("compile_transformer_tokens", 13))
        hidden = torch.zeros(
            tokens,
            int(self.audio_config.d_model),
            device=parameter.device,
            dtype=parameter.dtype,
        )
        eager = self.model.forward_packed_transformer
        expected_shape = (tokens, int(self.audio_config.d_model))
        return (
            AudioEncoderCompileSpec(
                name="qwen3_omni.audio_encoder.packed_transformer",
                target=eager,
                example_args=(hidden, (tokens,)),
                install=lambda forward: self.model.install_packed_transformer(
                    self._shape_dispatched_packed_transformer(
                        eager,
                        forward,
                        expected_shape=expected_shape,
                        expected_lengths=(tokens,),
                    )
                ),
                compatible_with_device_graph=False,
                # This numerical region issues collectives when TP is enabled.
                # Cross-rank capture/teardown needs its own coordinated contract.
                tensor_graph_safe=not self.model_parallel_context.enabled,
                install_tensor_graph=self.model.install_packed_transformer,
            ),
        )

    @staticmethod
    def _shape_dispatched_packed_transformer(
        eager_forward,
        compiled_forward,
        *,
        expected_shape: tuple[int, int],
        expected_lengths: tuple[int, ...],
    ):
        """Keep variable packed layouts out of a startup-specialized graph.

        ``sequence_lengths`` is a Python tuple whose length and values change
        with every audio batch.  TorchDynamo specializes those values even
        when tensor dynamic shapes are enabled, so passing arbitrary batches
        to the compiled callable causes expensive runtime recompilation.  The
        startup graph is valid only for its exact probe layout; all other
        layouts deliberately use the eager implementation.
        """

        def forward(hidden_states: torch.Tensor, sequence_lengths):
            if (
                tuple(hidden_states.shape) == expected_shape
                and tuple(sequence_lengths) == expected_lengths
            ):
                return compiled_forward(hidden_states, sequence_lengths)
            return eager_forward(hidden_states, sequence_lengths)

        return forward

    def prepare(
        self, payload: Any, options: Mapping[str, Any]
    ) -> dict[str, Any]:
        del options
        if getattr(self, "_gpu_resample_enabled", False):
            audio, source_rate = load_audio_with_rate(
                payload, default_sample_rate=self.sample_rate
            )
            return {
                "waveform": torch.from_numpy(audio),
                "sample_rate": int(source_rate),
            }
        audio = load_audio(payload, sample_rate=self.sample_rate)
        if getattr(self, "_gpu_mel_enabled", False):
            return {"waveform": torch.from_numpy(audio)}
        extracted = self.feature_extractor(
            audio,
            sampling_rate=self.sample_rate,
            return_attention_mask=True,
            return_tensors="pt",
            padding="longest",
        )
        features = torch.as_tensor(extracted["input_features"])[0]
        mask = extracted.get("feature_attention_mask", extracted.get("attention_mask"))
        if mask is None:
            mask = torch.ones(features.shape[-1], dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask)[0].bool()
        return {"input_features": features, "feature_attention_mask": mask}

    def collate(self, prepared: Sequence[dict[str, Any]]) -> AudioEncoderBatch:
        if prepared and "waveform" in prepared[0]:
            with torch.inference_mode():
                raw_waveforms = [item["waveform"] for item in prepared]
                sample_rates = [
                    int(item.get("sample_rate", self.sample_rate)) for item in prepared
                ]
                packed, lengths_list = self._mel_frontend.extract_batched(
                    raw_waveforms,
                    sample_rates,
                )
            lengths = torch.tensor(lengths_list, dtype=torch.long)
            return AudioEncoderBatch(
                tensors={
                    "input_features": packed,
                    "feature_lens": lengths.to(self.device),
                },
                lengths=lengths,
            )
        features, _ = pad_last_dim([item["input_features"] for item in prepared])
        masks, _ = pad_last_dim(
            [item["feature_attention_mask"] for item in prepared], value=0
        )
        lengths = masks.sum(dim=-1).long()
        packed = features.permute(0, 2, 1)[masks.bool()].permute(1, 0).contiguous()
        return AudioEncoderBatch(
            tensors={
                "input_features": packed.to(self.device, dtype=self.dtype),
                "feature_lens": lengths.to(self.device),
            },
            lengths=lengths,
        )

    def forward(self, batch: AudioEncoderBatch) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            try:
                encoded = self.model(**batch.tensors, feature_lens_cpu=batch.lengths)
            except TypeError:
                encoded = self.model(**batch.tensors)
        hidden = (
            encoded.last_hidden_state
            if hasattr(encoded, "last_hidden_state")
            else encoded[0]
        )
        return {
            "audio_embeds": hidden,
            "audio_output_lengths": self._output_lengths(batch.lengths),
        }

    @staticmethod
    def _output_lengths(lengths: torch.Tensor) -> torch.Tensor:
        remainder = lengths % 100
        features = (remainder - 1) // 2 + 1
        return ((features - 1) // 2 + 1 - 1) // 2 + 1 + (lengths // 100) * 13

    def split(
        self, output: dict[str, torch.Tensor], batch: AudioEncoderBatch
    ) -> list[AudioEncoderResult]:
        lengths = [int(item) for item in output["audio_output_lengths"].tolist()]
        embeddings = split_by_lengths(output["audio_embeds"], lengths)
        return [
            AudioEncoderResult(
                embedding=embedding,
                token_count=length,
                reference_artifact=AudioReferenceArtifact(
                    tensors={
                        AUDIO_FEATURE_LENGTHS_KEY: torch.tensor(
                            [int(batch.lengths[index])], dtype=torch.long
                        )
                    },
                    kind="qwen3_omni_audio_layout",
                    token_count=length,
                ),
            )
            for index, (embedding, length) in enumerate(zip(embeddings, lengths))
        ]


__all__ = [
    "AUDIO_FEATURE_LENGTHS_KEY",
    "DEEPSTACK_EMBEDS_KEY",
    "IMAGE_GRID_THW_KEY",
    "Qwen3OmniAudioEncoderHook",
    "Qwen3OmniVisionEncoderHook",
    "SECOND_PER_GRID_TS_KEY",
    "VIDEO_GRID_THW_KEY",
]
