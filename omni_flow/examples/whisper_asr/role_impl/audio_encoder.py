"""Whisper large-v3 and large-v3-turbo batched encoder adapter."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context

import json
from pathlib import Path
from typing import Any, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import register_audio_encoder_hook
from omni_flow.compute_flow.utils.modeling import (
    PackedSequenceMetadata,
    materialize_packed_sequence_metadata,
)


def _checkpoint_encoder_shards(model_path: Path) -> list[Path]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
        filenames = {
            filename
            for name, filename in weight_map.items()
            if name.startswith("model.encoder.")
        }
        return [model_path / filename for filename in sorted(filenames)]
    return sorted(model_path.glob("*.safetensors"))


def _load_whisper_encoder_weights(encoder, model_path: str) -> None:
    """Stream ``model.encoder`` into fused, shard-aware runtime parameters."""

    from safetensors import safe_open
    from omni_flow.compute_flow.utils.modeling import (
        load_parameter,
        load_parameter_part,
    )

    root = Path(model_path)
    prefix = "model.encoder."
    targets = dict(encoder.named_parameters())
    expected = set(targets)
    loaded: set[str] = set()
    packed_parts: dict[str, set[int]] = {}
    shards = _checkpoint_encoder_shards(root)
    if not shards:
        raise FileNotFoundError(f"no safetensors checkpoint found under {model_path!r}")
    with torch.no_grad():
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as stream:
                for checkpoint_name in stream.keys():
                    if not checkpoint_name.startswith(prefix):
                        continue
                    name = checkpoint_name[len(prefix) :]
                    part_index = None
                    for source, index in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
                        marker = f".self_attn.{source}."
                        if marker in name:
                            name = name.replace(marker, ".self_attn.qkv.")
                            part_index = index
                            break
                    name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
                    target = targets.get(name)
                    if target is None:
                        raise KeyError(
                            f"unexpected Whisper encoder weight {checkpoint_name!r}"
                        )
                    value = stream.get_tensor(checkpoint_name)
                    if part_index is None:
                        load_parameter(target, value)
                        loaded.add(name)
                    else:
                        load_parameter_part(target, value, part_index=part_index)
                        parts = packed_parts.setdefault(name, set())
                        parts.add(part_index)
                        required = (
                            {0, 2} if name.endswith("qkv.bias") else {0, 1, 2}
                        )
                        if parts == required:
                            loaded.add(name)
    missing = sorted(expected - loaded)
    if missing:
        raise KeyError(f"Whisper encoder checkpoint is missing weights: {missing}")
    encoder.requires_grad_(False).eval()


def _load_whisper_encoder(
    model_path: str, device: torch.device, dtype: torch.dtype
) -> torch.nn.Module:
    """Compatibility loader that builds only the local ParallelWhisperEncoder."""

    from transformers import WhisperConfig
    from omni_flow.compute_flow.utils.modeling import TensorParallelContext
    from omni_flow.examples.whisper_asr.role_impl.modeling.audio_encoder import (
        ParallelWhisperEncoder,
    )

    prefix = "model.encoder."
    del prefix
    encoder = ParallelWhisperEncoder(
        WhisperConfig.from_pretrained(model_path),
        context=tensor_parallel_context(),
        device=device,
        dtype=dtype,
    )
    _load_whisper_encoder_weights(encoder, model_path)
    return encoder


@register_audio_encoder_hook("whisper", "whisper-large-v3", "whisper-large-v3-turbo")
class WhisperAudioEncoderHook(AudioEncoderHook):
    media_payload_type = "bytes"
    model_family = "whisper"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformers import AutoFeatureExtractor, WhisperConfig
        from omni_flow.compute_flow.utils.modeling import TensorParallelContext
        from omni_flow.examples.whisper_asr.role_impl.modeling.audio_encoder import (
            ParallelWhisperEncoder,
        )

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_path,
            trust_remote_code=bool(self.config.get("trust_remote_code", False)),
        )
        encoder_config = WhisperConfig.from_pretrained(self.model_path)
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        tp_context = self.model_parallel_context

        def build_encoder() -> ParallelWhisperEncoder:
            return ParallelWhisperEncoder(
                encoder_config,
                context=tp_context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            )

        self.encoder = self.load_managed_model(
            build_model=build_encoder,
            load_weights=lambda model: _load_whisper_encoder_weights(
                model, self.model_path
            ),
            postprocess=lambda model: model.requires_grad_(False).eval(),
            weight_root=f"{self.model_path}::whisper_encoder",
            target_device=self.device,
        )
        self.sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000))
        self.capture_batch_sizes = {
            int(item)
            for item in self.config.get("cuda_graph_batch_sizes", [1, 2, 4, 8, 16])
        }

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
            padding="max_length",
            truncation=True,
        )
        features = extracted.input_features[0]
        mask = getattr(extracted, "attention_mask", None)
        mask = (
            torch.ones(features.shape[-1], dtype=torch.long)
            if mask is None
            else mask[0]
        )
        return {"input_features": features, "attention_mask": mask}

    def collate(self, prepared: Sequence[dict[str, torch.Tensor]]) -> AudioEncoderBatch:
        features = torch.stack([item["input_features"] for item in prepared]).to(
            device=self.device, dtype=self.dtype
        )
        masks = torch.stack([item["attention_mask"] for item in prepared]).to(
            device=self.device, dtype=torch.long
        )
        fixed_encoder_tokens = int(features.shape[-1] // 2)
        sequence_metadata = materialize_packed_sequence_metadata(
            (fixed_encoder_tokens,) * int(features.shape[0]),
            token_count=fixed_encoder_tokens * int(features.shape[0]),
            device=features.device,
        )
        return AudioEncoderBatch(
            tensors={
                "input_features": features,
                **sequence_metadata.to_graph_tensors(),
            },
            lengths=masks.sum(dim=-1),
            metadata={
                "fixed_encoder_tokens": fixed_encoder_tokens,
                "sequence_lengths": sequence_metadata.sequence_lengths,
            },
        )

    def _forward_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        sequence_lengths: tuple[int, ...],
    ) -> torch.Tensor:
        sequence_metadata = PackedSequenceMetadata.from_graph_tensors(
            sequence_lengths,
            tensors,
        )
        output = self.encoder(
            input_features=tensors["input_features"],
            sequence_metadata=sequence_metadata,
        )
        return (
            output.last_hidden_state
            if hasattr(output, "last_hidden_state")
            else output[0]
        )

    def forward(self, batch: AudioEncoderBatch) -> torch.Tensor:
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        return self._forward_tensors(batch.tensors, self._active_sequence_lengths)

    def graph_forward(self, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        sequence_lengths = getattr(self, "_active_sequence_lengths", ())
        if not sequence_lengths:
            raise RuntimeError("Whisper graph forward has no sequence lengths")
        return self._forward_tensors(tensors, sequence_lengths)

    def graph_key(self, batch: AudioEncoderBatch) -> tuple[Any, ...] | None:
        features = batch.tensors["input_features"]
        if features.shape[0] not in self.capture_batch_sizes:
            return None
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        return ("whisper", tuple(features.shape), features.dtype)

    def split(
        self, output: torch.Tensor, batch: AudioEncoderBatch
    ) -> List[AudioEncoderResult]:
        if output.shape[0] != batch.size:
            raise RuntimeError("Whisper encoder output batch dimension mismatch")
        token_count = int(output.shape[1])
        return [
            AudioEncoderResult(embedding=output[index], token_count=token_count)
            for index in range(batch.size)
        ]


__all__ = ["WhisperAudioEncoderHook"]
