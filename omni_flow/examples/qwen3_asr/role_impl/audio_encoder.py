"""Qwen3-ASR 0.6B/1.7B batched audio tower adapter."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import paired_adapter_call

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
from omni_flow.compute_flow.encoder.output import declare_output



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
    media_payload_type = "bytes"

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
        tp_context = self.model_parallel_context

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
        self.forced_aligner = None
        aligner_config = self.config.get("forced_aligner") or {}
        if not isinstance(aligner_config, Mapping):
            raise TypeError("forced_aligner must be a mapping")
        if aligner_config.get("enabled", False):
            from .ctc import Qwen3ForcedAligner

            model_path = aligner_config.get("model_path")
            if not isinstance(model_path, str) or not model_path.strip():
                raise ValueError("forced_aligner.model_path must name its independent checkpoint")
            self.forced_aligner = Qwen3ForcedAligner.from_pretrained(
                model_path, device=self.device, dtype=self.dtype,
                attention_backend=str(aligner_config.get("attention_backend", "sdpa")),
                max_audio_seconds=float(aligner_config.get("max_audio_seconds", 300)),
                korean_dict_path=aligner_config.get("korean_dict_path"),
                sglang_params=aligner_config.get("sglang_params"),
            )

        else:
            # With the optional aligner enabled, its private SGLang runtime
            # arrives at this barrier after both audio towers and its model
            # have loaded. Without it, the audio role must still signal its
            # resident weights before the ASR engine profiles remaining HBM.
            from omni_flow.compute_flow.utils.kv_pool_barrier import wait
            wait()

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
                # This numerical region issues collectives when TP is enabled.
                # Cross-rank capture/teardown needs its own coordinated contract.
                tensor_graph_safe=not self.model_parallel_context.enabled,
                install_tensor_graph=self.audio_tower.install_packed_transformer,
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
            # WhisperFeatureExtractor defaults to a 30-second window, but
            # this tower packs variable-length audio. Keep the full waveform
            # so long requests (including TTS judge inputs) retain their tail.
            truncation=False,
        )
        features = extracted.input_features[0]
        mask = getattr(extracted, "attention_mask", None)
        mask = (
            torch.ones(features.shape[-1], dtype=torch.long)
            if mask is None
            else mask[0]
        )
        return {
            "input_features": features,
            "attention_mask": mask,
            # The independent aligner must encode the same complete waveform;
            # ASR tower embeddings cannot be substituted for its own features.
            "alignment_audio": torch.as_tensor(audio, dtype=torch.float32).contiguous(),
        }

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
            metadata={"alignment_audio": [item["alignment_audio"] for item in prepared]},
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
        for index, length in enumerate(token_lengths):
            end = offset + int(length)
            results.append(
                AudioEncoderResult(
                    embedding=declare_output(
                        output[offset:end], device=output.device
                    ),
                    token_count=int(length),
                    auxiliary={"alignment_audio": batch.metadata["alignment_audio"][index]},
                )
            )
            offset = end
        return results

    @resource_program
    def _align(self, inputs: Mapping[str, Any], *, resource_context) -> Mapping[str, Any]:
        """Run the optional example-owned NAR aligner after final ASR text."""

        from .ctc_request import encode_timestamps, unwrap_single

        requested = unwrap_single(inputs.get("return_timestamps"))
        if isinstance(requested, torch.Tensor) and requested.numel() == 1:
            requested = requested.item()
        if not isinstance(requested, bool):
            raise TypeError("return_timestamps must be a boolean")
        if not requested:
            return {"timestamps": None}
        if self.forced_aligner is None:
            raise ValueError(
                "return_timestamps requires audio_encoder.backend_params."
                "forced_aligner.enabled=true and a ForcedAligner model_path"
            )
        audio = unwrap_single(inputs.get("alignment_audio"))
        text = unwrap_single(inputs.get("full_output_text"))
        language = unwrap_single(inputs.get("alignment_language"))
        if not isinstance(audio, torch.Tensor) or audio.ndim != 1:
            raise ValueError("Qwen3 alignment requires exactly one mono waveform")
        if not isinstance(text, str) or not isinstance(language, str):
            raise ValueError("Qwen3 alignment requires final text and its language")
        aligned = yield paired_adapter_call(self.forced_aligner, "align", audio, text, language, resource_context=resource_context)
        # Official results use seconds; OmniFlow's ASR timestamp API uses ms.
        # Do not invent a confidence score or evenly-spaced fallback.
        timestamps = [
            {
                "content": item["text"],
                "start_time": round(item["start_time"] * 1000),
                "end_time": round(item["end_time"] * 1000),
            }
            for item in aligned
        ]
        return {"timestamps": encode_timestamps(timestamps)}

    align_async = _align.asynchronous


__all__ = [
    "Qwen3ASRAudioEncoderHook",
    "qwen3_asr_audio_token_lengths",
    "qwen3_asr_num_audio_tokens",
]
