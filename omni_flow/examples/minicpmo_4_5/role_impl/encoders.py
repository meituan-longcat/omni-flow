"""Independent dynamically-batched vision and audio towers for MiniCPM-o 4.5."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
    pad_last_dim,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import (
    register_audio_encoder_hook,
)
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileSpec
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
from omni_flow.compute_flow.encoder.vision_encoder.video_io import load_video_frames
from omni_flow.examples.minicpmo_4_5.role_impl.official import (
    official_component,
    official_config,
)
from omni_flow.examples.minicpmo_4_5.role_impl.weights import load_module_prefix
from omni_flow.examples.minicpmo_4_5.role_impl.weights import iter_prefixed_weights

from omni_flow.compute_flow.utils.modeling import (
    ParallelModule,
    TensorParallelContext,
    load_parameter,
    load_parameter_part,
)
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.encoders import (
    MiniCPMAudioProjector,
    MiniCPMResampler,
    MiniCPMWhisperEncoder,
    parallelize_siglip_tower,
)


def _components():
    return (official_component,)


def _config(model_path: str):
    return official_config(model_path)


def _load_video_frames(payload: Any, *, max_frames: int) -> list[Any]:
    # Apply the cap during decode so C32 does not retain every PIL frame of a
    # long Video-MME clip before immediately discarding all but 64 of them.
    return load_video_frames(
        payload,
        max_frames=max_frames,
        min_frames=1,
        frame_factor=1,
    )


@dataclass
class _PreparedVisual:
    pixels: list[torch.Tensor]
    target_sizes: torch.Tensor


@dataclass
class _PreparedAudio:
    features: list[torch.Tensor]
    feature_lengths: list[int]


class _WhisperAttentionCompat(torch.nn.Module):
    """Adapt the official MiniCPM Whisper layer across Transformers APIs.

    MiniCPM-o's checkpoint code expects the pre-5.x three-value attention
    result.  Transformers 5.x returns two values and renamed the cache keyword.
    This adapter changes only that call contract; attention math, weights and
    the official encoder stack remain untouched.
    """

    def __init__(self, attention: torch.nn.Module) -> None:
        super().__init__()
        self.attention = attention
        parameters = inspect.signature(attention.forward).parameters
        self._plural_cache_keyword = "past_key_values" in parameters

    def forward(self, *args, **kwargs):
        if self._plural_cache_keyword and "past_key_value" in kwargs:
            kwargs["past_key_values"] = kwargs.pop("past_key_value")
        result = self.attention(*args, **kwargs)
        if not isinstance(result, tuple):
            result = (result,)
        if len(result) >= 3:
            return result
        attention_weights = result[1] if len(result) > 1 else None
        return (
            result[0],
            attention_weights,
            kwargs.get("past_key_values", kwargs.get("past_key_value")),
        )


def _install_whisper_attention_compat(encoder: torch.nn.Module) -> None:
    for layer in encoder.layers:
        if not isinstance(layer.self_attn, _WhisperAttentionCompat):
            layer.self_attn = _WhisperAttentionCompat(layer.self_attn)


def _load_parallel_prefix(
    module,
    model_path: str,
    prefix: str,
    *,
    missing_k_bias: bool = False,
    resampler: bool = False,
) -> None:
    targets = dict(module.named_parameters())
    loaded: set[str] = set()
    packed: dict[str, set[int]] = {}
    for checkpoint_name, value in iter_prefixed_weights(model_path, (prefix,)):
        source_name = checkpoint_name[len(prefix) :]
        name = source_name
        part = None
        for source, index in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
            marker = f".self_attn.{source}."
            if marker in name:
                name = name.replace(marker, ".self_attn.qkv.")
                part = index
                break
        name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
        if resampler:
            name = name.replace("attn.in_proj_", "attn.qkv.")
            name = name.replace("attn.out_proj.", "attn.proj.")
            if name == "proj":
                name = "proj.weight"
                value = value.transpose(0, 1).contiguous()
        target = targets.get(name)
        if target is None:
            raise KeyError(f"unexpected MiniCPM encoder weight {checkpoint_name!r}")
        if part is None:
            load_parameter(target, value)
            loaded.add(name)
        else:
            load_parameter_part(target, value, part_index=part)
            pieces = packed.setdefault(name, set())
            pieces.add(part)
            required = (
                {0, 2} if missing_k_bias and name.endswith("qkv.bias") else {0, 1, 2}
            )
            if pieces == required:
                loaded.add(name)
    missing = sorted(set(targets) - loaded)
    if missing:
        raise RuntimeError(f"failed loading {prefix}: missing={missing[:20]}")


class _MiniCPMVisionModels(ParallelModule):
    def __init__(
        self,
        tower_class,
        config,
        *,
        context,
        attention_backend,
        device,
        dtype,
    ):
        super().__init__(context=context)
        self.vpm = tower_class(config.vision_config)
        if config.drop_vision_last_layer:
            self.vpm.encoder.layers = self.vpm.encoder.layers[:-1]
        parallelize_siglip_tower(
            self.vpm,
            config.vision_config,
            context=self.tp_context,
            attention_backend=attention_backend,
            device=device,
            dtype=dtype,
        )
        setattr(self.vpm, "embed_dim", self.vpm.embeddings.embed_dim)
        self.resampler = MiniCPMResampler(
            num_queries=config.query_num,
            embed_dim=config.hidden_size,
            num_heads=config.hidden_size // 128,
            kv_dim=self.vpm.embed_dim,
            context=self.tp_context,
            device=device,
            dtype=dtype,
        )


@register_vision_encoder_hook("minicpmo_4_5", "minicpmo-4.5")
class MiniCPMO45VisionEncoderHook(VisionEncoderHook):
    """SigLIP + adaptive resampler, without allocating the language model."""

    model_family = "minicpmo_4_5"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        component = _components()[0]
        SiglipVisionTransformer = component(self.model_path, "SiglipVisionTransformer")
        cfg = _config(self.model_path)
        cfg.vision_config._attn_implementation = str(
            self.config.get("attn_implementation", "eager")
        )
        from transformers import AutoImageProcessor

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_path, trust_remote_code=True, use_fast=False
        )
        context = self.model_parallel_context
        attention_backend = str(self.config.get("attention_backend", "sdpa"))

        def build_models():
            return _MiniCPMVisionModels(
                SiglipVisionTransformer,
                cfg,
                context=context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            )

        def load_models(models):
            _load_parallel_prefix(models.vpm, self.model_path, "vpm.")
            _load_parallel_prefix(
                models.resampler,
                self.model_path,
                "resampler.",
                resampler=True,
            )

        models = self.load_managed_model(
            build_model=build_models,
            load_weights=load_models,
            postprocess=lambda model: model.to(device=self.device, dtype=self.dtype)
            .eval()
            .requires_grad_(False),
            weight_root=f"{self.model_path}::minicpmo_vision",
            target_device=self.device,
        )
        self.vpm = models.vpm
        self.resampler = models.resampler
        self.query_num = int(cfg.query_num)
        self.vision_batch_size = max(
            1, int(self.config.get("vision_batch_size", cfg.vision_batch_size))
        )
        self.max_video_frames = max(1, int(self.config.get("max_video_frames", 64)))

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVisual:
        modality = str(options.get("modality", "image"))
        images = (
            [load_image(payload)]
            if modality == "image"
            else _load_video_frames(payload, max_frames=self.max_video_frames)
        )
        processed = self.processor.preprocess(
            images=images,
            max_slice_nums=(
                1 if modality == "video" else options.get("max_slice_nums")
            ),
            return_tensors="pt",
        )
        pixels = [
            torch.as_tensor(item).cpu().contiguous()
            for item in processed["pixel_values"][0]
        ]
        target_sizes = torch.as_tensor(
            processed["tgt_sizes"][0], dtype=torch.int32
        ).reshape(-1, 2)
        if len(pixels) != target_sizes.shape[0]:
            raise RuntimeError(
                "MiniCPM-o visual processor returned inconsistent slice metadata"
            )
        return _PreparedVisual(pixels=pixels, target_sizes=target_sizes)

    def collate(self, prepared: Sequence[_PreparedVisual]) -> VisionEncoderBatch:
        flat_pixels = [pixel for item in prepared for pixel in item.pixels]
        owners = [len(item.pixels) for item in prepared]
        target_sizes = torch.cat([item.target_sizes for item in prepared], dim=0)
        max_length = max(int(pixel.shape[-1]) for pixel in flat_pixels)
        patch_width = int(flat_pixels[0].shape[-2])
        pixels = torch.zeros(
            (len(flat_pixels), 3, patch_width, max_length),
            dtype=self.dtype,
            device=self.device,
        )
        for index, pixel in enumerate(flat_pixels):
            pixels[index, ..., : pixel.shape[-1]].copy_(
                pixel.to(device=self.device, dtype=self.dtype)
            )
        lengths = torch.tensor(
            [count * self.query_num for count in owners], dtype=torch.long
        )
        return VisionEncoderBatch(
            tensors={"pixel_values": pixels, "tgt_sizes": target_sizes.to(self.device)},
            token_lengths=lengths,
            metadata={"slice_counts": owners},
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        pixels = batch.tensors["pixel_values"]
        target_sizes = batch.tensors["tgt_sizes"]
        patch_counts = target_sizes.prod(-1)
        mask = (
            torch.arange(int(patch_counts.max()), device=self.device)[None, :]
            < patch_counts[:, None]
        )
        outputs = []
        for start in range(0, pixels.shape[0], self.vision_batch_size):
            end = min(start + self.vision_batch_size, pixels.shape[0])
            vision = self.vpm(
                pixels[start:end],
                patch_attention_mask=mask[start:end].unsqueeze(1),
                tgt_sizes=target_sizes[start:end],
            )
            hidden = (
                vision if isinstance(vision, torch.Tensor) else vision.last_hidden_state
            )
            outputs.append(hidden)
        return self.resampler(torch.cat(outputs, dim=0), target_sizes).flatten(0, 1)

    def split(
        self, output: torch.Tensor, batch: VisionEncoderBatch
    ) -> list[VisionEncoderResult]:
        lengths = [int(value) for value in batch.token_lengths]
        return [
            VisionEncoderResult(
                embedding=declare_output(part, device=self.device),
                token_count=length,
            )
            for part, length in zip(split_by_lengths(output, lengths), lengths)
        ]


@register_audio_encoder_hook("minicpmo_4_5", "minicpmo-4.5")
class MiniCPMO45AudioEncoderHook(AudioEncoderHook):
    """Whisper APM + projection + pooling, independent from the Thinker."""

    model_family = "minicpmo_4_5"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        component = _components()[0]
        cfg = _config(self.model_path)
        from transformers import AutoFeatureExtractor

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000))
        # Match MiniCPM-o's official init_audio_module choice: every non-eager
        # root implementation uses SDPA for Whisper (FlashAttention is invalid
        # for this encoder's 4-D streaming mask).
        cfg.audio_config._attn_implementation = str(
            self.config.get("attn_implementation", "sdpa")
        )
        context = self.model_parallel_context
        self.apm = self.load_managed_model(
            build_model=lambda: MiniCPMWhisperEncoder(
                cfg.audio_config,
                context=context,
                device=self.device,
                dtype=self.dtype,
            ),
            load_weights=lambda model: _load_parallel_prefix(
                model,
                self.model_path,
                "apm.",
                missing_k_bias=True,
            ),
            postprocess=lambda model: model.eval().requires_grad_(False),
            weight_root=f"{self.model_path}::minicpmo_audio",
            target_device=self.device,
        )
        audio_output_dim = int(cfg.audio_config.encoder_ffn_dim // 4)
        self.projector = self.load_managed_model(
            build_model=lambda: MiniCPMAudioProjector(
                audio_output_dim,
                cfg.hidden_size,
                context=context,
                device=self.device,
                dtype=self.dtype,
            ),
            load_weights=lambda model: _load_parallel_prefix(
                model, self.model_path, "audio_projection_layer."
            ),
            postprocess=lambda model: model.eval().requires_grad_(False),
            weight_root=f"{self.model_path}::minicpmo_audio_projector",
            target_device=self.device,
        )
        self.pool = torch.nn.AvgPool1d(cfg.audio_pool_step, stride=cfg.audio_pool_step)
        self.pool.to(device=self.device)
        self.pool_step = int(cfg.audio_pool_step)
        self.chunk_length = float(cfg.audio_chunk_length)
        self.max_audio_seconds_per_chunk = float(
            self.config.get("max_audio_seconds_per_chunk", 30.0)
        )
        self.audio_config = cfg.audio_config

    @torch.inference_mode()
    def compile_specs(self):
        parameter = next(self.apm.parameters())
        tokens = int(self.config.get("compile_transformer_tokens", 50))
        examples = []
        for batch in (1, 2):
            # Conv output is [B, D, T], transposed before the transformer.
            # Match its strides and warm singleton/batched Dynamo guards.
            hidden = torch.zeros(
                batch, int(self.audio_config.d_model), tokens,
                device=parameter.device, dtype=parameter.dtype,
            ).transpose(1, 2)
            mask = torch.zeros(
                batch, 1, tokens, tokens, device=parameter.device, dtype=parameter.dtype
            )
            examples.append((hidden, mask))
        eager = self.apm.forward_transformer
        return (
            AudioEncoderCompileSpec(
                name="minicpmo_4_5.audio_apm.transformer",
                target=eager,
                example_args=examples[0],
                additional_example_args=tuple(examples[1:]),
                install=self.apm.install_transformer,
                compatible_with_device_graph=False,
            ),
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedAudio:
        del options
        waveform = load_audio(payload, sample_rate=self.sample_rate)
        waveform = torch.as_tensor(waveform).float().reshape(-1).cpu().numpy()
        chunk_samples = max(1, int(self.max_audio_seconds_per_chunk * self.sample_rate))
        wave_chunks = [
            waveform[start : start + chunk_samples]
            for start in range(0, len(waveform), chunk_samples)
        ]
        if not wave_chunks:
            wave_chunks = [waveform]
        features: list[torch.Tensor] = []
        feature_lengths: list[int] = []
        for chunk in wave_chunks:
            extracted = self.feature_extractor(
                chunk,
                sampling_rate=self.sample_rate,
                return_attention_mask=True,
                return_tensors="pt",
                padding="longest",
            )
            raw_features = extracted.get(
                "input_features", extracted.get("audio_features")
            )
            if raw_features is None:
                raise RuntimeError(
                    "MiniCPM-o feature extractor returned no audio features"
                )
            item = torch.as_tensor(raw_features)[0].cpu()
            mask = extracted.get(
                "feature_attention_mask", extracted.get("attention_mask")
            )
            raw_length = (
                int(torch.as_tensor(mask)[0].sum())
                if mask is not None
                else item.shape[-1]
            )
            features.append(item[..., :raw_length].contiguous())
            feature_lengths.append(raw_length)
        return _PreparedAudio(features=features, feature_lengths=feature_lengths)

    def collate(self, prepared: Sequence[_PreparedAudio]) -> AudioEncoderBatch:
        flat_features = [feature for item in prepared for feature in item.features]
        features, _ = pad_last_dim(flat_features)
        lengths = torch.tensor(
            [length for item in prepared for length in item.feature_lengths],
            dtype=torch.long,
        )
        return AudioEncoderBatch(
            tensors={"features": features.to(self.device, dtype=self.dtype)},
            lengths=lengths.to(self.device),
            metadata={"chunk_counts": [len(item.features) for item in prepared]},
        )

    @staticmethod
    def _subsequent_chunk_mask(
        size: int, chunk_size: int, device: torch.device
    ) -> torch.Tensor:
        indices = torch.arange(size, device=device)
        ends = torch.clamp((indices // chunk_size + 1) * chunk_size, max=size)
        return indices.unsqueeze(0) < ends.unsqueeze(1)

    def forward(self, batch: AudioEncoderBatch) -> tuple[torch.Tensor, torch.Tensor]:
        features = batch.tensors["features"]
        max_seq_len = (features.shape[-1] - 1) // 2 + 1
        indexes = torch.arange(max_seq_len, device=self.device)[None, :]
        # Keep the exact OpenBMB offline mask contract: the comparison uses
        # pre-CNN feature lengths even though the mask axes are post-CNN.
        padding = indexes >= batch.lengths[:, None]
        mask_bool = padding[:, None, None, :].expand(-1, 1, max_seq_len, -1)
        if self.chunk_length > 0:
            chunk = max(1, int(self.chunk_length * 50))
            causal = self._subsequent_chunk_mask(max_seq_len, chunk, self.device)
            mask_bool = torch.logical_or(
                mask_bool, torch.logical_not(causal)[None, None]
            )
        mask = torch.zeros(mask_bool.shape, dtype=self.dtype, device=self.device)
        mask.masked_fill_(mask_bool, float("-inf"))
        audio = self.apm(features, attention_mask=mask)
        audio = self.projector(audio).transpose(1, 2)
        audio = self.pool(audio).transpose(1, 2)
        cnn_lengths = (batch.lengths - 1) // 2 + 1
        output_lengths = (cnn_lengths - self.pool_step) // self.pool_step + 1
        return audio, output_lengths.clamp_min(0)

    def split(
        self, output: tuple[torch.Tensor, torch.Tensor], batch: AudioEncoderBatch
    ) -> list[AudioEncoderResult]:
        embeds, lengths = output
        chunk_embeddings = [
            embeds[index, : int(length)].contiguous()
            for index, length in enumerate(lengths.tolist())
        ]
        results = []
        cursor = 0
        for count in batch.metadata["chunk_counts"]:
            embedding = torch.cat(chunk_embeddings[cursor : cursor + count], dim=0)
            cursor += count
            results.append(
                AudioEncoderResult(
                    embedding=embedding,
                    token_count=int(embedding.shape[0]),
                    metadata={"audio_chunk_count": int(count)},
                )
            )
        return results


__all__ = ["MiniCPMO45AudioEncoderHook", "MiniCPMO45VisionEncoderHook"]
