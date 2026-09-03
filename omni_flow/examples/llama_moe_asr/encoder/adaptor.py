"""Batch-only Llama-MoE ASR audio encoder and projector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from omni_flow.compute_flow.utils.modeling import ParallelModule
from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelContext,
)

from omni_flow.examples.llama_moe_asr.encoder.encoder import (
    AudioDFSMNConfig,
    AudioDFSMNEncoder,
    AudioEncoderModelOutput,
    AudioTransformerConfig,
    AudioTransformerEncoder,
    AudioVGGTFConfig,
    VGGTFEncoder,
)


@dataclass
class AdaptorConfig:
    hidden_size: int
    adaptor_config_path: str
    audio_encoder_path: str
    audio_projector_path: str
    connector_type: str = field(init=False)
    encoder_type: str = field(init=False)
    encoder_config: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        with open(self.adaptor_config_path, encoding="utf-8") as stream:
            raw = json.load(stream)
        self.connector_type = str(raw.get("connector_type", "mlp"))
        self.encoder_type = str(raw.get("audio_encoder_type", "dfsmn"))
        self.encoder_config = {
            key.removeprefix("audio_encoder_"): value
            for key, value in raw.items()
            if key.startswith("audio_encoder_") and key != "audio_encoder_type"
        }


def _build_audio_encoder(
    config: AdaptorConfig,
    *,
    context: TensorParallelContext,
    attention_backend: str,
    device=None,
    dtype=None,
) -> nn.Module:
    if config.encoder_type == "dfsmn":
        return AudioDFSMNEncoder(
            AudioDFSMNConfig(**config.encoder_config), context=context
        )
    if config.encoder_type == "transformer":
        encoder_config = dict(config.encoder_config)
        encoder_config["attention_backend"] = attention_backend
        return AudioTransformerEncoder(
            AudioTransformerConfig(**encoder_config),
            context=context,
            device=device,
            dtype=dtype,
        )
    if config.encoder_type == "vggtf":
        return VGGTFEncoder(
            AudioVGGTFConfig(**config.encoder_config),
            context=context,
            attention_backend=attention_backend,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"unsupported audio encoder type {config.encoder_type!r}")


class LongCatSAdaptor(ParallelModule):
    """Run one encoder and projector call for an entire padded batch."""

    def __init__(
        self,
        config: AdaptorConfig,
        emb_mult: float = 1.0,
        *,
        context: TensorParallelContext | None = None,
        attention_backend: str = "sdpa",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(context=context)
        self.config = config
        self.emb_mult = float(emb_mult)
        self.audio_encoder = _build_audio_encoder(
            config,
            context=self.tp_context,
            attention_backend=attention_backend,
            device=device,
            dtype=dtype,
        )

        output_size = self.audio_encoder.output_embedding_dim
        if config.connector_type == "linear":
            self.audio_encoder_projector = RowParallelLinear(
                output_size,
                config.hidden_size,
                context=self.tp_context,
                device=device,
                dtype=dtype,
            )
        elif config.connector_type == "mlp":
            self.audio_encoder_projector = nn.Sequential(
                ColumnParallelLinear(
                    output_size,
                    config.hidden_size,
                    context=self.tp_context,
                    device=device,
                    dtype=dtype,
                ),
                nn.GELU(),
                RowParallelLinear(
                    config.hidden_size,
                    config.hidden_size,
                    context=self.tp_context,
                    input_is_parallel=True,
                    device=device,
                    dtype=dtype,
                ),
            )
        else:
            raise ValueError(f"unsupported connector type {config.connector_type!r}")

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> AudioEncoderModelOutput:
        """Encode ``[B,T,F]`` once and retain all request boundaries."""

        encoder_dtype = next(self.audio_encoder.parameters()).dtype
        encoder_output = self.audio_encoder(
            input_features.to(dtype=encoder_dtype), attention_mask
        )
        embeddings = (
            self.audio_encoder_projector(encoder_output.last_hidden_state)
            * self.emb_mult
        )
        return AudioEncoderModelOutput(embeddings, encoder_output.attention_mask)

    @staticmethod
    def _checkpoint_name(name: str) -> str:
        return (
            name.replace(".self_attn.in_proj_weight", ".self_attn.qkv.weight")
            .replace(".self_attn.in_proj_bias", ".self_attn.qkv.bias")
            .replace(".self_attn.out_proj.", ".self_attn.proj.")
            .replace(".qkv_proj.", ".self_attn.qkv.")
            .replace(".o_proj.", ".self_attn.proj.")
        )

    def load_weights(self, weights=None, *, strict: bool = True, name_mapper=None):
        if weights is not None:
            return super().load_weights(
                weights, strict=strict, name_mapper=name_mapper
            )
        encoder_path = Path(self.config.audio_encoder_path)
        projector_path = Path(self.config.audio_projector_path)
        if not encoder_path.is_file():
            raise FileNotFoundError(f"audio encoder weights not found: {encoder_path}")
        if not projector_path.is_file():
            raise FileNotFoundError(
                f"audio projector weights not found: {projector_path}"
            )

        encoder_state = torch.load(encoder_path, map_location="cpu", weights_only=True)
        projector_state = torch.load(
            projector_path, map_location="cpu", weights_only=True
        )
        combined = [
            ("audio_encoder." + self._checkpoint_name(name), value)
            for name, value in encoder_state.items()
        ]
        combined.extend(
            ("audio_encoder_projector." + name, value)
            for name, value in projector_state.items()
        )
        return super().load_weights(combined, strict=True)


__all__ = ["AdaptorConfig", "LongCatSAdaptor"]
