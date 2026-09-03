"""Batched Llama-MoE ASR audio encoder adapter for OmniFlow."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
)
from omni_flow.compute_flow.encoder.audio_encoder.registry import register_audio_encoder_hook
from omni_flow.compute_flow.encoder.audio_encoder.compile import AudioEncoderCompileSpec

T_AUDIO_START_DEFAULT = 134
T_AUDIO_END_DEFAULT = 135
T_USER_DEFAULT = 99
T_ASSISTANT_DEFAULT = 100

PROMPT_ZH = "将这个语音的语音内容识别出来。注意输出文本需为口语格式。"
PROMPT_EN = "Please recognize the speech content of this audio."


def _load_embed_table(checkpoint_dir: str, dtype: torch.dtype) -> torch.Tensor:
    from safetensors import safe_open

    target_keys = ("model.embed_tokens.weight", "embed_tokens.weight")
    for checkpoint in sorted(Path(checkpoint_dir).glob("*.safetensors")):
        with safe_open(checkpoint, framework="pt", device="cpu") as stream:
            keys = set(stream.keys())
            for key in target_keys:
                if key in keys:
                    return stream.get_tensor(key).to(dtype=dtype)
    raise FileNotFoundError(f"embed_tokens.weight not found under {checkpoint_dir!r}")


def _normalize_prompt_ids(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    elif isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)):
        raise TypeError("prompt_ids must be a list, tensor, or JSON list")
    return [int(item) for item in value]


@register_audio_encoder_hook(
    "llama-moe-asr",
    "llama_moe_asr",
    "longcat-asr",
)
class LlamaMoEASRAudioEncoderHook(AudioEncoderHook):
    """DFSMN/Transformer/VGGTF tower with true variable-length batching.

    Feature extraction runs once for the padded waveform batch. The adaptor
    retains ``[batch, time, hidden]`` and a valid-token mask, allowing split to
    restore request boundaries before adding the model's prompt embeddings.
    """

    model_family = "llama-moe-asr"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if self.device.type == "npu":
            try:
                import torch_npu  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Llama-MoE ASR configured for NPU but torch_npu is unavailable"
                ) from exc

        from transformers import AutoTokenizer

        from omni_flow.examples.llama_moe_asr.encoder.adaptor import (
            AdaptorConfig,
            LongCatSAdaptor,
        )
        from omni_flow.examples.llama_moe_asr.encoder.fbank import (
            DFSMNFeatureProcessor,
        )
        from omni_flow.compute_flow.utils.modeling import TensorParallelContext

        audio_dir = str(
            self.config.get("audio_dir") or os.path.join(self.model_path, "audio")
        )
        hidden_size = int(self.config.get("hidden_size", 2048))
        emb_mult = float(self.config.get("emb_mult", 1.0))
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        tp_context = TensorParallelContext.from_torch_distributed()

        with open(
            os.path.join(audio_dir, "wav_preprocessor_config.json"),
            encoding="utf-8",
        ) as stream:
            processor_config = json.load(stream)
        self.audio_processor = DFSMNFeatureProcessor(**processor_config)
        self.feature_device = torch.device(
            str(self.config.get("feature_device", self.device))
        )
        self.audio_processor.to(self.feature_device)

        adaptor_config = AdaptorConfig(
            hidden_size=hidden_size,
            adaptor_config_path=os.path.join(audio_dir, "adaptor_config.json"),
            audio_encoder_path=os.path.join(audio_dir, "audio_encoder.pt"),
            audio_projector_path=os.path.join(audio_dir, "audio_projector.pt"),
        )

        def build_audio_adaptor() -> LongCatSAdaptor:
            return LongCatSAdaptor(
                adaptor_config,
                emb_mult=emb_mult,
                context=tp_context,
                attention_backend=attention_backend,
                device=self.device,
                dtype=self.dtype,
            )

        def prepare_audio_adaptor(model: LongCatSAdaptor) -> None:
            model.to(device=self.device, dtype=self.dtype).eval()

        self.audio_adaptor = self.load_managed_model(
            build_model=build_audio_adaptor,
            load_weights=lambda model: model.load_weights(),
            postprocess=prepare_audio_adaptor,
            weight_root=f"{audio_dir}::audio_adaptor",
            target_device=self.device,
        )

        self.embed_table = _load_embed_table(self.model_path, self.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        self.t_audio_start = int(
            self.config.get("audio_start_token_id", T_AUDIO_START_DEFAULT)
        )
        self.t_audio_end = int(
            self.config.get("audio_end_token_id", T_AUDIO_END_DEFAULT)
        )
        self.t_user = int(self.config.get("user_token_id", T_USER_DEFAULT))
        self.t_assistant = int(
            self.config.get("assistant_token_id", T_ASSISTANT_DEFAULT)
        )
        self.sample_rate = int(self.config.get("sample_rate", 16000))
        self.capture_batch_sizes = {
            int(item)
            for item in self.config.get("cuda_graph_batch_sizes", [1, 2, 4, 8, 16])
        }
        self.feature_buckets = sorted(
            {
                int(item)
                for item in self.config.get("cuda_graph_feature_buckets", [])
                if int(item) > 0
            }
        )

    def compile_specs(self):
        parameter = next(self.audio_adaptor.parameters())
        frames = int(self.config.get("compile_feature_frames", 32))
        encoder_config = self.audio_adaptor.config.encoder_config
        feature_dim = int(
            self.config.get(
                "compile_feature_dim",
                encoder_config.get(
                    "feat_dim",
                    encoder_config.get("input_size", encoder_config.get("input_dim", 1200)),
                ),
            )
        )
        features = torch.zeros(
            1, frames, feature_dim, device=parameter.device, dtype=parameter.dtype
        )
        mask = torch.ones(1, frames, device=parameter.device, dtype=torch.bool)
        eager = self.audio_adaptor.forward
        return (
            AudioEncoderCompileSpec(
                name="llama_moe_asr.audio_adaptor.forward",
                target=eager,
                example_args=(features, mask),
                install=lambda compiled: setattr(
                    self.audio_adaptor, "forward", compiled
                ),
                compatible_with_device_graph=False,
            ),
        )

    def _default_prompt_ids(self, language: str) -> list[int]:
        prompt = PROMPT_EN if language.lower().startswith("en") else PROMPT_ZH
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> dict[str, Any]:
        waveform = torch.from_numpy(
            load_audio(payload, sample_rate=self.sample_rate)
        ).float()
        if waveform.ndim != 1 or waveform.numel() == 0:
            raise ValueError("Llama-MoE ASR requires non-empty mono audio")
        if waveform.abs().max().item() > 1.5:
            waveform = waveform / 32768.0

        prompt_ids = _normalize_prompt_ids(options.get("prompt_ids"))
        language = str(options.get("lang") or options.get("language") or "zh")
        if prompt_ids is None:
            prompt_ids = self._default_prompt_ids(language)
        return {"waveform": waveform, "prompt_ids": prompt_ids}

    def _feature_bucket(self, length: int) -> int | None:
        return next((item for item in self.feature_buckets if item >= length), None)

    def collate(self, prepared: Sequence[dict[str, Any]]) -> AudioEncoderBatch:
        if not prepared:
            raise ValueError("Llama-MoE ASR cannot collate an empty batch")

        waveform_lengths = torch.tensor(
            [item["waveform"].numel() for item in prepared], dtype=torch.int32
        )
        waveforms = torch.nn.utils.rnn.pad_sequence(
            [item["waveform"] for item in prepared], batch_first=True
        ).to(self.feature_device)
        feature_lengths_input = waveform_lengths.to(self.feature_device)
        features, feature_lengths = self.audio_processor(
            waveforms, feature_lengths_input
        )
        features = features.to(self.device)
        feature_lengths = feature_lengths.to(self.device)

        feature_time = int(features.shape[1])
        bucket = self._feature_bucket(feature_time)
        if bucket is not None and bucket > feature_time:
            features = F.pad(features, (0, 0, 0, bucket - feature_time))
        time_positions = torch.arange(features.shape[1], device=self.device).unsqueeze(
            0
        )
        attention_mask = time_positions < feature_lengths.unsqueeze(1)

        return AudioEncoderBatch(
            tensors={
                "input_features": features,
                "attention_mask": attention_mask,
            },
            lengths=feature_lengths.detach().cpu().long(),
            metadata={
                "prompt_ids": [item["prompt_ids"] for item in prepared],
                "graph_eligible": bucket is not None,
            },
        )

    def _forward_tensors(
        self, tensors: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.audio_adaptor(
            tensors["input_features"], tensors["attention_mask"]
        )
        return output.last_hidden_state, output.attention_mask

    def forward(self, batch: AudioEncoderBatch) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_tensors(batch.tensors)

    def graph_forward(
        self, tensors: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_tensors(tensors)

    def graph_key(self, batch: AudioEncoderBatch) -> tuple[Any, ...] | None:
        features = batch.tensors["input_features"]
        if (
            self.device.type != "cuda"
            or features.shape[0] not in self.capture_batch_sizes
            or not batch.metadata.get("graph_eligible", False)
        ):
            return None
        return (
            self.model_family,
            tuple(features.shape),
            features.dtype,
        )

    def _add_prompt_embeddings(
        self, audio_embeddings: torch.Tensor, prompt_ids: Sequence[int]
    ) -> torch.Tensor:
        header_ids = [self.t_user, *prompt_ids, self.t_audio_start]
        footer_ids = [self.t_audio_end, self.t_assistant]
        all_ids = header_ids + footer_ids
        if min(all_ids) < 0 or max(all_ids) >= self.embed_table.shape[0]:
            raise ValueError(
                "Llama-MoE ASR prompt/special token id exceeds embedding table"
            )

        header = self.embed_table.index_select(
            0, torch.tensor(header_ids, dtype=torch.long)
        ).to(device=self.device, dtype=self.dtype)
        footer = self.embed_table.index_select(
            0, torch.tensor(footer_ids, dtype=torch.long)
        ).to(device=self.device, dtype=self.dtype)
        return torch.cat([header, audio_embeddings.to(self.dtype), footer], dim=0)

    def split(
        self,
        output: tuple[torch.Tensor, torch.Tensor],
        batch: AudioEncoderBatch,
    ) -> list[AudioEncoderResult]:
        embeddings, attention_mask = output
        if embeddings.shape[:2] != attention_mask.shape:
            raise RuntimeError(
                "Llama-MoE ASR adaptor output and mask shapes are inconsistent"
            )
        if embeddings.shape[0] != batch.size:
            raise RuntimeError("Llama-MoE ASR adaptor output batch dimension mismatch")

        results: list[AudioEncoderResult] = []
        prompt_ids = batch.metadata["prompt_ids"]
        for index in range(batch.size):
            acoustic = embeddings[index][attention_mask[index].bool()]
            full_embedding = self._add_prompt_embeddings(acoustic, prompt_ids[index])
            results.append(
                AudioEncoderResult(
                    embedding=full_embedding,
                    token_count=int(full_embedding.shape[0]),
                    metadata={"acoustic_token_count": int(acoustic.shape[0])},
                )
            )
        return results


__all__ = [
    "LlamaMoEASRAudioEncoderHook",
    "PROMPT_EN",
    "PROMPT_ZH",
]
