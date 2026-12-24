"""Decoder-only Qwen3-TTS speech tokenizer model and weight callbacks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    ModuleLoadReport,
    load_module_from_safetensors,
)


class Qwen3TTS12HzSpeechDecoder(nn.Module):
    """The 12 Hz tokenizer branch required for audio-code decoding.

    The official tokenizer model also constructs the Mimi encoder. Generated
    codec tokens need only ``decoder.*``; keeping that boundary explicit avoids
    loading 225 unused encoder tensors in the standalone decoder actor.
    """

    def __init__(self, config: Any, *, attention_implementation: str | None = None):
        super().__init__()
        from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2
        from omni_flow.examples.qwen3_tts.compat import patch_tokenizer_decoder_mask_api

        patch_tokenizer_decoder_mask_api(modeling_qwen3_tts_tokenizer_v2)
        Qwen3TTSTokenizerV2Decoder = modeling_qwen3_tts_tokenizer_v2.Qwen3TTSTokenizerV2Decoder

        self.config = config
        decoder_kwargs = {}
        if attention_implementation:
            decoder_kwargs["attn_implementation"] = attention_implementation
        self.decoder = Qwen3TTSTokenizerV2Decoder._from_config(
            config.decoder_config, **decoder_kwargs
        )
        self.output_sample_rate = int(config.output_sample_rate)
        self.decode_upsample_rate = int(config.decode_upsample_rate)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def get_model_type(self) -> str:
        return str(self.config.model_type)

    def get_output_sample_rate(self) -> int:
        return self.output_sample_rate

    def get_input_sample_rate(self) -> int:
        return int(self.config.input_sample_rate)

    def get_decode_upsample_rate(self) -> int:
        return self.decode_upsample_rate

    def get_encode_downsample_rate(self) -> int:
        return int(self.config.encode_downsample_rate)

    def decode(
        self,
        audio_codes: torch.Tensor,
        return_dict: bool | None = None,
    ):
        audio_lengths = (audio_codes[..., 0] > -1).sum(1)
        audio_lengths = audio_lengths * self.decode_upsample_rate
        codes = torch.clamp(audio_codes, min=0)
        values = self.decoder.chunked_decode(codes.transpose(1, 2)).squeeze(1)
        audio_values = [value[:length] for value, length in zip(values, audio_lengths)]
        if return_dict is False:
            return (audio_values,)
        return SimpleNamespace(audio_values=audio_values)


def load_qwen3_tts_tokenizer_config(tokenizer_path: str):
    from transformers import AutoConfig

    from omni_flow.examples.qwen3_tts.compat import (
        apply_qwen_tts_transformers_compatibility_patches,
    )

    apply_qwen_tts_transformers_compatibility_patches()
    from qwen_tts.core import Qwen3TTSTokenizerV2Config

    try:
        AutoConfig.register(
            "qwen3_tts_tokenizer_12hz", Qwen3TTSTokenizerV2Config
        )
    except ValueError:
        # Registration is process-global and may already have been performed
        # by the official qwen_tts facade.
        pass
    config = AutoConfig.from_pretrained(tokenizer_path)
    if config.model_type != "qwen3_tts_tokenizer_12hz":
        raise ValueError(
            "the common Qwen3-TTS decoder currently supports the 12 Hz "
            f"tokenizer, got {config.model_type!r}"
        )
    return config


def build_qwen3_tts_speech_decoder(
    config: Any, *, attention_implementation: str | None = None
) -> Qwen3TTS12HzSpeechDecoder:
    return Qwen3TTS12HzSpeechDecoder(
        config, attention_implementation=attention_implementation
    )


def load_qwen3_tts_speech_decoder_weights(
    model: Qwen3TTS12HzSpeechDecoder, tokenizer_path: str
) -> ModuleLoadReport:
    return load_module_from_safetensors(
        model.decoder,
        tokenizer_path,
        prefix="decoder.",
        strict=True,
    )


def prepare_qwen3_tts_speech_decoder(
    model: Qwen3TTS12HzSpeechDecoder,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> None:
    model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)


def wrap_qwen3_tts_tokenizer(model: Qwen3TTS12HzSpeechDecoder):
    """Expose the decoder-only model through the official tokenizer facade."""

    from qwen_tts import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer()
    tokenizer.model = model
    tokenizer.feature_extractor = None
    tokenizer.config = model.config
    tokenizer.device = next(model.parameters()).device
    return tokenizer


__all__ = [
    "Qwen3TTS12HzSpeechDecoder",
    "build_qwen3_tts_speech_decoder",
    "load_qwen3_tts_speech_decoder_weights",
    "load_qwen3_tts_tokenizer_config",
    "prepare_qwen3_tts_speech_decoder",
    "wrap_qwen3_tts_tokenizer",
]
