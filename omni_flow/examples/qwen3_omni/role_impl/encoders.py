"""Dynamic-batching Qwen3-Omni vision and audio encoder hooks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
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
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.encoder.vision_encoder.video_io import (
    SGLangQwenVideoPreprocessor,
    qwen_media_options,
)


DEEPSTACK_EMBEDS_KEY = "input_deepstack_embeds"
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
    pixels: torch.Tensor
    grid: torch.Tensor
    second_per_grid_ts: torch.Tensor | None = None


@register_vision_encoder_hook("qwen3_omni", "qwen3-omni")
class Qwen3OmniVisionEncoderHook(VisionEncoderHook):
    model_family = "qwen3_omni"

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
        tp_context = TensorParallelContext.from_torch_distributed()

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
            # Qwen's published evaluation protocol samples videos at 2 fps.
            # A deterministic frame cap is also required for C=32 CI: without
            # it, long Video-MME clips can expand one request into hundreds of
            # frames and make the packed vision batch allocate tens of GiB.
            config = getattr(self, "config", {})
            kwargs.setdefault("fps", float(config.get("video_fps", 2.0)))
            kwargs.setdefault(
                "max_frames", int(config.get("video_max_frames", 20))
            )
        if modality == "image":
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
        return _PreparedVisual(
            modality=modality,
            pixels=torch.as_tensor(pixels).cpu().contiguous(),
            grid=_one_grid(grid),
            second_per_grid_ts=(
                torch.as_tensor(processed["second_per_grid_ts"], dtype=torch.float32)
                .reshape(-1)
                .cpu()
                if "second_per_grid_ts" in processed
                else None
            ),
        )

    def collate(self, prepared: Sequence[_PreparedVisual]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("vision collate requires at least one item")
        tensors: dict[str, torch.Tensor] = {}
        image_items = [item for item in prepared if item.modality == "image"]
        video_items = [item for item in prepared if item.modality == "video"]
        if image_items:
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
                auxiliary[SECOND_PER_GRID_TS_KEY] = (
                    item.second_per_grid_ts
                    if item.second_per_grid_ts is not None
                    else torch.tensor([1.0], dtype=torch.float32)
                )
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
        tp_context = TensorParallelContext.from_torch_distributed()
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
    ) -> dict[str, torch.Tensor]:
        del options
        audio = load_audio(payload, sample_rate=self.sample_rate)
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

    def collate(self, prepared: Sequence[dict[str, torch.Tensor]]) -> AudioEncoderBatch:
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
