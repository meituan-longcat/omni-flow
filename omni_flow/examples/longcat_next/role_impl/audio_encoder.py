"""LongcatNext specialization for the common audio-encoder runtime."""

from __future__ import annotations

import base64
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import (
    register_audio_encoder_hook,
)
from omni_flow.compute_flow.utils.modeling import (
    TensorParallelContext,
    load_parameter,
    load_parameter_part,
    load_safetensor_state_dict,
)
from omni_flow.data_flow.client.media import materialize_media_file
from omni_flow.utils.logging import getLogger

logger = getLogger(__name__)


@dataclass(frozen=True)
class _PreparedAudio:
    features: torch.Tensor
    encoder_lengths: list[int]
    bridge_lengths: list[int]


def _load_audio_tokenizer(model, checkpoint: str) -> None:
    state = load_safetensor_state_dict(checkpoint, prefix="model.audio_tokenizer.")
    targets = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    loaded: set[str] = set()
    packed: dict[str, set[int]] = {}
    for source_name, value in state.items():
        name = source_name
        part = None
        for source, index in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
            marker = f".self_attn.{source}."
            if marker in name:
                name = name.replace(marker, ".self_attn.qkv.")
                part = index
                break
        name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
        target = targets.get(name)
        if target is None:
            buffer = buffers.get(name)
            if buffer is not None:
                if tuple(buffer.shape) != tuple(value.shape):
                    raise ValueError(
                        f"Longcat audio buffer shape mismatch for {name}: "
                        f"{tuple(value.shape)} != {tuple(buffer.shape)}"
                    )
                buffer.copy_(value.to(device=buffer.device, dtype=buffer.dtype))
                continue
            if source_name.startswith(
                (
                    "audio_decoder.",
                    "audio_flow_matching_decoder.",
                    "audio_bridge_model.proj_decoder.",
                )
            ):
                continue
            raise KeyError(f"unexpected Longcat audio weight {source_name!r}")
        if part is None:
            load_parameter(target, value)
            loaded.add(name)
        else:
            load_parameter_part(target, value, part_index=part)
            pieces = packed.setdefault(name, set())
            pieces.add(part)
            required = {0, 2} if name.endswith("qkv.bias") else {0, 1, 2}
            if pieces == required:
                loaded.add(name)
    missing = sorted(set(targets) - loaded)
    if missing:
        raise KeyError(f"Longcat audio checkpoint is missing weights: {missing}")


@register_audio_encoder_hook("longcat_next", "longcat-next")
class LongcatNextAudioEncoderHook(AudioEncoderHook):
    """Longcat audio tokenizer/embedder; actor mechanics stay in compute_flow."""

    media_payload_type = "bytes"
    model_family = "longcat_next"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        from omni_flow.examples.longcat_next.encoder.configuration_omni import (
            OmniConfig,
        )
        from omni_flow.examples.longcat_next.encoder.audio_modeling_omni import (
            LongcatAudioTokenizer,
        )
        from omni_flow.examples.longcat_next.encoder.processor_omni import (
            OmniAudioProcessor,
        )

        audio_weights_path = str(
            self.config.get("audio_tokenizer_path") or self.model_path
        )
        config_path = str(
            self.config.get("config_path") or os.path.join(self.model_path, "nmm_infer")
        )
        if not os.path.isfile(os.path.join(config_path, "config.json")):
            config_path = self.model_path
        hf_config = OmniConfig.from_pretrained(config_path)
        self.hf_config = hf_config
        tp_context = self.model_parallel_context
        attention_backend = str(self.config.get("attention_backend", "sdpa"))

        def prepare(model):
            model.to(device=self.device, dtype=self.dtype).eval()

        self.audio_tokenizer = self.load_managed_model(
            build_model=lambda: LongcatAudioTokenizer(
                hf_config,
                context=tp_context,
                attention_backend=attention_backend,
                encoder_only=True,
            ),
            load_weights=lambda model: _load_audio_tokenizer(model, audio_weights_path),
            postprocess=prepare,
            weight_root=audio_weights_path,
            target_device=self.device,
        )

        audio_cfg = hf_config.audio_config

        def load_embedding_weights(model):
            embed_state = load_safetensor_state_dict(
                self.model_path, prefix="model.embed_tokens."
            )
            layer_state = {}
            offset = hf_config.audio_offset
            for index, code_dim in enumerate(audio_cfg.vq_config.codebook_sizes):
                layer_state[f"{index}.weight"] = embed_state["weight"][
                    offset : offset + code_dim
                ]
                offset += code_dim
            model.load_state_dict(layer_state, strict=True)

        self.audio_embed_layers = self.load_managed_model(
            build_model=lambda: torch.nn.ModuleList(
                [
                    torch.nn.Embedding(code_dim, hf_config.hidden_size)
                    for code_dim in audio_cfg.vq_config.codebook_sizes
                ]
            ),
            load_weights=load_embedding_weights,
            postprocess=prepare,
            weight_root=self.model_path,
            target_device=self.device,
        )
        self.audio_processor = OmniAudioProcessor(audio_cfg)

        logger.info(
            "[LongcatNextAudioEncoderHook] initialized model=%s audio_model=%s "
            "config=%s device=%s dtype=%s",
            self.model_path,
            audio_weights_path,
            config_path,
            self.device,
            self.dtype,
        )

    @staticmethod
    def _resolve_audio_to_path(payload: Any) -> str:
        if isinstance(payload, Mapping):
            payload = payload.get("path") or payload.get("url")
        if not isinstance(payload, str):
            raise TypeError(f"unsupported audio payload type: {type(payload)}")
        value = payload.strip()
        if value.startswith("data:"):
            header, _, encoded = value.partition(",")
            suffix = next(
                (
                    candidate
                    for candidate in (".wav", ".mp3", ".m4a", ".flac", ".ogg")
                    if candidate[1:] in header.lower()
                ),
                ".wav",
            )
            handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            handle.write(base64.b64decode(encoded))
            handle.close()
            return handle.name
        if value.startswith(("http://", "https://")):
            with urllib.request.urlopen(value, timeout=30) as response:
                data = response.read()
            suffix = os.path.splitext(value.split("?", 1)[0])[1] or ".wav"
            handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            handle.write(data)
            handle.close()
            return handle.name
        if value.startswith("file://"):
            value = value[len("file://") :]
        if not os.path.exists(value):
            raise FileNotFoundError(f"LongcatNext audio file not found: {value!r}")
        return value

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedAudio:
        del options
        from omni_flow.examples.longcat_next.encoder.audio_encoder_helper import (
            preprocess_audio_from_path,
        )

        if isinstance(payload, (bytes, bytearray, memoryview)):
            with materialize_media_file(payload) as path:
                features, encoder_lengths, bridge_lengths = preprocess_audio_from_path(
                    path, self.audio_processor, self.hf_config
                )
        else:
            features, encoder_lengths, bridge_lengths = preprocess_audio_from_path(
                self._resolve_audio_to_path(payload),
                self.audio_processor,
                self.hf_config,
            )
        return _PreparedAudio(
            features.contiguous(),
            [int(value) for value in encoder_lengths],
            [int(value) for value in bridge_lengths],
        )

    def collate(self, prepared: Sequence[_PreparedAudio]) -> AudioEncoderBatch:
        if not prepared:
            raise ValueError("LongcatNext audio batch cannot be empty")
        feature_dim = int(prepared[0].features.shape[-1])
        if any(int(item.features.shape[-1]) != feature_dim for item in prepared):
            raise ValueError("LongcatNext audio feature dimensions must match")
        max_frames = max(int(item.features.shape[1]) for item in prepared)
        segment_count = sum(int(item.features.shape[0]) for item in prepared)
        features = prepared[0].features.new_zeros(
            (segment_count, max_frames, feature_dim)
        )
        encoder_lengths: list[int] = []
        bridge_lengths: list[int] = []
        segment_counts: list[int] = []
        offset = 0
        for item in prepared:
            count, frames = int(item.features.shape[0]), int(item.features.shape[1])
            features[offset : offset + count, :frames].copy_(item.features)
            offset += count
            segment_counts.append(count)
            encoder_lengths.extend(item.encoder_lengths)
            bridge_lengths.extend(item.bridge_lengths)
        token_lengths = torch.tensor(
            [sum(item.bridge_lengths) for item in prepared], dtype=torch.long
        )
        return AudioEncoderBatch(
            tensors={
                "audio_pixels": features.to(self.device),
                "encoder_lengths": torch.tensor(
                    encoder_lengths, dtype=torch.long, device=self.device
                ),
                "bridge_lengths": torch.tensor(
                    bridge_lengths, dtype=torch.long, device=self.device
                ),
            },
            lengths=token_lengths,
            metadata={"segment_counts": segment_counts},
        )

    def forward(self, batch: AudioEncoderBatch) -> torch.Tensor:
        from omni_flow.examples.longcat_next.encoder.audio_encoder_helper import (
            compute_audio_emb,
        )

        return compute_audio_emb(
            batch.tensors["audio_pixels"],
            batch.tensors["encoder_lengths"],
            batch.tensors["bridge_lengths"],
            self.audio_tokenizer,
            self.audio_embed_layers,
            self.device,
        )

    def split(
        self, output: torch.Tensor, batch: AudioEncoderBatch
    ) -> list[AudioEncoderResult]:
        lengths = [int(value) for value in batch.lengths.tolist()]
        if sum(lengths) != int(output.shape[0]):
            raise ValueError(
                f"LongcatNext audio output has {output.shape[0]} rows but "
                f"bridge lengths sum to {sum(lengths)}"
            )
        return [
            AudioEncoderResult(embedding=chunk, token_count=length)
            for chunk, length in zip(output.split(lengths, dim=0), lengths)
        ]


__all__ = ["LongcatNextAudioEncoderHook"]
