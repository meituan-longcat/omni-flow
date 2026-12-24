"""Multimodal processor for externally encoded Whisper audio."""

from __future__ import annotations

from typing import Any, Optional

import torch
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
)
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.whisper import normalize_language_to_code

from .whisper import WhisperForConditionalGeneration


def build_whisper_decoder_prefix(
    *, tokenizer, hf_config, language: Any, task: Any, timestamps: Any
) -> list[int]:
    """Build the real decoder prefix used for hashing and model prefill."""

    language = normalize_language_to_code(language) or "en"
    task = str(task or "transcribe").strip().lower()
    if task not in {"transcribe", "translate"}:
        raise ValueError("Whisper task must be 'transcribe' or 'translate'")

    def token_id(token: str) -> int:
        value = tokenizer.convert_tokens_to_ids(token)
        if value is None or int(value) < 0:
            raise ValueError(f"Whisper tokenizer does not define {token!r}")
        return int(value)

    decoder_start = int(getattr(hf_config, "decoder_start_token_id", 50258))
    timestamp_token = "<|0.00|>" if timestamps else "<|notimestamps|>"
    return [
        decoder_start,
        token_id(f"<|{language}|>"),
        token_id(f"<|{task}|>"),
        token_id(timestamp_token),
    ]


class WhisperPrecomputedEncoderProcessor(BaseMultimodalProcessor):
    """Build the decoder prefix without running a feature extractor."""

    models = [WhisperForConditionalGeneration]

    @staticmethod
    def _pop_sampling_param(request_obj, key: str):
        params = getattr(request_obj, "sampling_params", None) or {}
        return params.pop(key, None)


    async def process_mm_data_async(
        self,
        image_data,
        audio_data,
        input_text,
        request_obj,
        **kwargs,
    ) -> Optional[MultimodalProcessorOutput]:
        del image_data, kwargs
        if not audio_data:
            return None
        if len(audio_data) != 1:
            raise ValueError(
                f"Whisper expects exactly one encoder output, got {len(audio_data)}"
            )
        item = audio_data[0]
        if not isinstance(item, dict) or item.get("format") != "precomputed_embedding":
            raise TypeError("split Whisper accepts only precomputed encoder embeddings")
        states = item.get("feature")
        if states is None:
            raise ValueError("precomputed Whisper input is missing 'feature'")
        if not isinstance(states, torch.Tensor):
            states = torch.as_tensor(states)
        if states.ndim != 2:
            raise ValueError(
                f"precomputed Whisper states must have shape [T,D], got {states.shape}"
            )

        decoder_prefix = build_whisper_decoder_prefix(
            tokenizer=self._tokenizer,
            hf_config=self.hf_config,
            language=self._pop_sampling_param(request_obj, "language"),
            task=self._pop_sampling_param(request_obj, "task"),
            timestamps=self._pop_sampling_param(
                request_obj, "timestamp_granularities"
            ),
        )
        layout_expanded = bool(item.get("kv_layout_expanded", False))
        output_ids = decoder_prefix
        if layout_expanded:
            output_ids = (
                input_text.flatten().tolist()
                if isinstance(input_text, torch.Tensor)
                else list(input_text or [])
            )
            encoder_len = int(states.shape[0])
            if len(output_ids) != encoder_len + len(decoder_prefix):
                raise ValueError(
                    "expanded Whisper input length mismatch: "
                    f"got {len(output_ids)}, expected "
                    f"{encoder_len + len(decoder_prefix)}"
                )
            if output_ids[encoder_len:] != decoder_prefix:
                raise ValueError(
                    "expanded Whisper input does not end with the decoder prefix"
                )
            pad_token_id = int(item.get("encoder_pad_token_id", 0))
            if any(token_id != pad_token_id for token_id in output_ids[:encoder_len]):
                raise ValueError("expanded Whisper encoder positions use invalid dummy IDs")

        return MultimodalProcessorOutput(
            input_ids=output_ids,
            mm_items=[
                MultimodalDataItem(
                    feature=states,
                    modality=Modality.AUDIO,
                    model_specific_data={
                        "kv_layout_expanded": layout_expanded,
                    },
                )
            ],
        )
