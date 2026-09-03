"""Fish reference-audio encoder using the common audio_encoder contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioReferenceArtifact,
    pad_last_dim,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import (
    register_audio_encoder_hook,
)
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileSpec


@dataclass
class _FishReference:
    waveform: torch.Tensor
    transcript: str
    reference_hash: str
    cache_key: str


@register_audio_encoder_hook(
    "fish_speech_reference", "fish_speech_s2_pro_reference"
)
class FishSpeechReferenceEncoderHook(AudioEncoderHook):
    model_family = "fish_speech_s2_pro_reference"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        codec: Any = None,
        weight_manager=None,
    ) -> None:
        super().__init__(
            model_path,
            device=device,
            dtype=dtype,
            config=config,
            weight_manager=weight_manager,
        )
        self.codec = codec or self._load_codec()
        self.sample_rate = int(self.config.get("sample_rate", self.codec.sample_rate))
        self.frame_length = int(self.config.get("frame_length", self.codec.frame_length))
        self.model_revision = str(self.config.get("model_revision", model_path))
        self.pad_multiple = int(self.config.get("pad_multiple", self.frame_length))

    def compile_specs(self):
        candidates = [
            (name, module)
            for name, module in self.codec.encoder.named_modules()
            if type(module).__name__ == "WindowLimitedTransformer"
        ]
        if not candidates:
            return ()
        _name, transformer = candidates[-1]
        parameter = next(transformer.parameters())
        tokens = int(self.config.get("compile_transformer_tokens", 16))
        hidden = torch.zeros(
            1,
            int(transformer.config.dim),
            tokens,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        return (
            AudioEncoderCompileSpec(
                name="fish_speech.reference_encoder.transformer",
                target=transformer.forward,
                example_args=(hidden,),
                install=lambda compiled: setattr(transformer, "forward", compiled),
                compatible_with_device_graph=False,
            ),
        )

    def _load_codec(self) -> Any:
        from .codec import (
            build_fish_codec,
            fish_codec_weight_root,
            load_fish_codec_weights,
            prepare_fish_codec,
        )

        return self.load_managed_model(
            build_model=lambda: build_fish_codec(decoder_only=False),
            load_weights=lambda model: load_fish_codec_weights(
                model, self.model_path, decoder_only=False
            ),
            postprocess=lambda model: prepare_fish_codec(model, self.device),
            weight_root=fish_codec_weight_root(self.model_path),
            target_device=self.device,
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _FishReference:
        waveform = np.asarray(
            load_audio(payload, sample_rate=self.sample_rate), dtype=np.float32
        ).reshape(-1)
        transcript = str(
            options.get("ref_text", options.get("text", options.get("transcript", "")))
        )
        digest = hashlib.blake2b(waveform.tobytes(), digest_size=20).hexdigest()
        cache_payload = {
            "reference_hash": digest,
            "transcript": transcript,
            "model_revision": self.model_revision,
            "sample_rate": self.sample_rate,
            "frame_length": self.frame_length,
        }
        cache_key = hashlib.blake2b(
            json.dumps(cache_payload, sort_keys=True).encode("utf-8"), digest_size=20
        ).hexdigest()
        return _FishReference(
            torch.from_numpy(waveform), transcript, digest, cache_key
        )

    def collate(self, prepared: Sequence[_FishReference]) -> AudioEncoderBatch:
        waveforms, lengths = pad_last_dim(
            [item.waveform for item in prepared], multiple=self.pad_multiple
        )
        return AudioEncoderBatch(
            tensors={
                "waveforms": waveforms.to(self.device, dtype=torch.float32),
                "audio_lengths": lengths.to(self.device),
            },
            lengths=lengths,
            metadata={"items": list(prepared)},
        )

    def forward(self, batch: AudioEncoderBatch) -> Any:
        return self.codec.encode(
            batch.tensors["waveforms"], batch.tensors["audio_lengths"]
        )

    def split(self, output: Any, batch: AudioEncoderBatch):
        codes = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(codes, torch.Tensor) or codes.ndim != 3:
            raise RuntimeError("Fish codec.encode must return [B, C, T] indices")
        artifacts = []
        for row, sample_len, item in zip(
            codes, batch.lengths.tolist(), batch.metadata["items"]
        ):
            frames = min(
                int(row.shape[-1]),
                (int(sample_len) + self.frame_length - 1) // self.frame_length,
            )
            value = row[:, :frames].detach().cpu().long().contiguous()
            artifacts.append(
                AudioReferenceArtifact(
                    tensors={"fish_vq_codes": value},
                    kind="fish_speech_s2_pro_vq_codes",
                    token_count=frames,
                    frame_count=frames,
                    cache_key=item.cache_key,
                    reference_hash=item.reference_hash,
                    model_revision=self.model_revision,
                    metadata={
                        "sample_rate": self.sample_rate,
                        "frame_length": self.frame_length,
                        "num_codebooks": int(value.shape[0]),
                        "ref_text": item.transcript,
                    },
                )
            )
        return artifacts
