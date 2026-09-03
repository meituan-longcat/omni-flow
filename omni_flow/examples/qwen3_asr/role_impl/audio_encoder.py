"""Qwen3-ASR 0.6B/1.7B batched audio tower adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
    pad_last_dim,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import register_audio_encoder_hook
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileSpec


def qwen3_asr_audio_token_lengths(input_lengths: Any) -> torch.Tensor:
    """Qwen3-ASR output length after windowing and three stride-2 stages."""

    lengths = torch.as_tensor(input_lengths, dtype=torch.long)
    remainder = lengths % 100
    features = (remainder - 1) // 2 + 1
    return ((features - 1) // 2 + 1 - 1) // 2 + 1 + (lengths // 100) * 13


def qwen3_asr_num_audio_tokens(num_mel_frames: int) -> int:
    return int(qwen3_asr_audio_token_lengths([num_mel_frames])[0].item())


def _checkpoint_audio_shards(model_path: Path) -> list[Path]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
        names = {
            filename
            for name, filename in weight_map.items()
            if name.startswith("thinker.audio_tower.")
        }
        return [model_path / name for name in sorted(names)]
    return sorted(model_path.glob("*.safetensors"))


def _load_audio_tower_weights(audio_tower, model_path: str) -> None:
    """Stream Qwen3-ASR weights into fused, shard-aware runtime parameters."""

    from safetensors import safe_open
    from omni_flow.compute_flow.utils.modeling import (
        load_parameter,
        load_parameter_part,
    )

    root = Path(model_path)
    prefix = "thinker.audio_tower."
    targets = dict(audio_tower.named_parameters())
    expected = set(targets)
    loaded: set[str] = set()
    packed_parts: dict[str, set[int]] = {}
    shards = _checkpoint_audio_shards(root)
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
                            f"unexpected Qwen3-ASR audio weight {checkpoint_name!r}"
                        )
                    value = stream.get_tensor(checkpoint_name)
                    if part_index is None:
                        load_parameter(target, value)
                        loaded.add(name)
                    else:
                        load_parameter_part(target, value, part_index=part_index)
                        parts = packed_parts.setdefault(name, set())
                        parts.add(part_index)
                        if parts == {0, 1, 2}:
                            loaded.add(name)
    missing = sorted(expected - loaded)
    if missing:
        raise KeyError(f"Qwen3-ASR audio checkpoint is missing weights: {missing}")
    audio_tower.requires_grad_(False).eval()


@register_audio_encoder_hook("qwen3-asr", "qwen3-asr-0.6b", "qwen3-asr-1.7b")
class Qwen3ASRAudioEncoderHook(AudioEncoderHook):
    """Variable-length Qwen3-ASR tower using its required mask path."""

    model_family = "qwen3-asr"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from transformers import AutoFeatureExtractor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoderConfig,
        )
        from omni_flow.compute_flow.utils.modeling import TensorParallelContext
        from omni_flow.examples.qwen3_asr.role_impl.modeling.audio_encoder import (
            Qwen3ASRAudioEncoder,
        )

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        with (Path(self.model_path) / "config.json").open(encoding="utf-8") as stream:
            raw_config = json.load(stream)
        try:
            raw_audio_config = raw_config["thinker_config"]["audio_config"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Qwen3-ASR config under {self.model_path!r} has no thinker audio_config"
            ) from exc
        audio_config = Qwen3OmniMoeAudioEncoderConfig(**raw_audio_config)
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        tp_context = TensorParallelContext.from_torch_distributed()

        def build_audio_tower() -> Qwen3ASRAudioEncoder:
            return Qwen3ASRAudioEncoder(
                audio_config,
                context=tp_context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            )

        self.audio_tower = self.load_managed_model(
            build_model=build_audio_tower,
            load_weights=lambda model: _load_audio_tower_weights(
                model, self.model_path
            ),
            postprocess=lambda model: model.requires_grad_(False).eval(),
            weight_root=f"{self.model_path}::qwen3_asr_audio_tower",
            target_device=self.device,
        )
        self.sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000))
        self.audio_config = audio_config

    def compile_specs(self):
        parameter = next(self.audio_tower.parameters())
        tokens = int(self.config.get("compile_transformer_tokens", 13))
        hidden = torch.zeros(
            tokens,
            int(self.audio_config.d_model),
            device=parameter.device,
            dtype=parameter.dtype,
        )
        eager = self.audio_tower.forward_packed_transformer
        return (
            AudioEncoderCompileSpec(
                name="qwen3_asr.audio_tower.packed_transformer",
                target=eager,
                example_args=(hidden, (tokens,)),
                install=self.audio_tower.install_packed_transformer,
                compatible_with_device_graph=False,
            ),
        )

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
        features, _ = pad_last_dim([item["input_features"] for item in prepared])
        masks, _ = pad_last_dim([item["attention_mask"] for item in prepared])
        masks = masks.to(dtype=torch.long)
        lengths = masks.sum(dim=-1)
        features = features.to(device=self.device, dtype=self.dtype)
        masks = masks.to(device=self.device)
        # Match the SGLang reference: remove padding and retain feature_lens so
        # the tower recovers every request boundary from the packed timeline.
        packed = features.permute(0, 2, 1)[masks.bool()].permute(1, 0).contiguous()
        return AudioEncoderBatch(
            tensors={
                "input_features": packed,
                "feature_lens": lengths.to(self.device),
            },
            lengths=lengths,
        )

    def forward(self, batch: AudioEncoderBatch) -> torch.Tensor:
        output = self.audio_tower(
            batch.tensors["input_features"],
            feature_lens=batch.tensors["feature_lens"],
        )
        return (
            output.last_hidden_state
            if hasattr(output, "last_hidden_state")
            else output[0]
        )

    def split(
        self, output: torch.Tensor, batch: AudioEncoderBatch
    ) -> List[AudioEncoderResult]:
        token_lengths = qwen3_asr_audio_token_lengths(batch.lengths).tolist()
        if sum(token_lengths) != int(output.shape[0]):
            raise RuntimeError(
                "Qwen3-ASR output length mismatch: "
                f"expected={sum(token_lengths)} actual={output.shape[0]}"
            )
        results: List[AudioEncoderResult] = []
        offset = 0
        for length in token_lengths:
            end = offset + int(length)
            results.append(
                AudioEncoderResult(
                    embedding=output[offset:end], token_count=int(length)
                )
            )
            offset = end
        return results


__all__ = [
    "Qwen3ASRAudioEncoderHook",
    "qwen3_asr_audio_token_lengths",
    "qwen3_asr_num_audio_tokens",
]
