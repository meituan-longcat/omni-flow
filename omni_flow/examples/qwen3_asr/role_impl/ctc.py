# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Text slot preparation and timestamp repair adapted from:
# https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_forced_aligner.py
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Example-owned Qwen3 forced alignment behind OmniFlow's alignment endpoint.

Despite the endpoint/module name this is NOT CTC: the independent checkpoint
predicts discrete time classes at transcript slots in one thinker forward.
"""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import paired_adapter_call

import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .ctc_request import SUPPORTED_ALIGNMENT_LANGUAGES, normalize_language

AUDIO_PREFIX = "<|audio_start|><|audio_pad|><|audio_end|>"
TIMESTAMP_PAIR = "<timestamp><timestamp>"
SAMPLE_RATE = 16000


def transcript_text(text: str) -> str:
    """Remove an optional official ASR language header and terminal tokens."""

    if "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]
    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)+\s*$", "", text)
    return text.strip()


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(start <= code <= end for start, end in (
        (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF),
        (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF),
        (0xF900, 0xFAFF),
    ))


def _clean(token: str) -> str:
    return "".join(
        ch for ch in token
        if ch == "'" or unicodedata.category(ch).startswith(("L", "N"))
    )


class Qwen3TimestampProcessor:
    """Match upstream word/character units, independently of model BPE tokens."""

    def __init__(self, korean_dict_path: str | None = None) -> None:
        self.korean_dict_path = korean_dict_path
        self._korean_tokenizer = None

    def words(self, text: str, language: str) -> list[str]:
        language = normalize_language(language)
        if language == "Japanese":
            import nagisa

            raw = nagisa.tagging(text).words
            return [word for token in raw if (word := _clean(token))]
        if language == "Korean":
            if self._korean_tokenizer is None:
                from soynlp.tokenizer import LTokenizer

                if not self.korean_dict_path:
                    raise ValueError("Korean alignment requires forced_aligner.korean_dict_path (upstream korean_dict_jieba.dict)")
                dictionary = Path(self.korean_dict_path)
                with dictionary.open(encoding="utf-8") as stream:
                    scores = {line.split()[0]: 1.0 for line in stream if line.strip()}
                self._korean_tokenizer = LTokenizer(scores=scores)
            return [
                word for token in self._korean_tokenizer.tokenize(text)
                if (word := _clean(token))
            ]
        # Upstream cleans each whitespace segment before splitting CJK chars.
        # Consequently "a-b" becomes "ab", while "你好world" becomes 你, 好, world.
        result: list[str] = []
        for segment in text.split():
            buffer: list[str] = []
            for ch in _clean(segment):
                if _is_cjk(ch):
                    if buffer:
                        result.append("".join(buffer))
                        buffer.clear()
                    result.append(ch)
                else:
                    buffer.append(ch)
            if buffer:
                result.append("".join(buffer))
        return result

    def encode(self, text: str, language: str) -> tuple[list[str], str]:
        words = self.words(transcript_text(text), language)
        prompt = AUDIO_PREFIX + "".join(word + TIMESTAMP_PAIR for word in words)
        return words, prompt


def fix_timestamps(values: Sequence[float]) -> list[int]:
    """Upstream longest-nondecreasing-subsequence repair, including tie rules."""

    data = list(values)
    if not data:
        return []
    size = len(data)
    lengths = [1] * size
    parents = [-1] * size
    for i in range(1, size):
        for j in range(i):
            if data[j] <= data[i] and lengths[j] + 1 > lengths[i]:
                lengths[i] = lengths[j] + 1
                parents[i] = j
    normal = [False] * size
    index = lengths.index(max(lengths))
    while index != -1:
        normal[index] = True
        index = parents[index]
    result = data.copy()
    i = 0
    while i < size:
        if normal[i]:
            i += 1
            continue
        end = i
        while end < size and not normal[end]:
            end += 1
        left = result[i - 1] if i else None
        right = result[end] if end < size else None
        count = end - i
        for k in range(i, end):
            if left is None:
                result[k] = right
            elif right is None:
                result[k] = left
            elif count <= 2:
                result[k] = left if k - (i - 1) <= end - k else right
            else:
                result[k] = left + (right - left) * (k - i + 1) / (count + 1)
        i = end
    return [int(value) for value in result]


class Qwen3ForcedAligner:
    """Official time-slot inference with an independent SGLang checkpoint."""

    def __init__(
        self, model: Any, *,
        max_audio_seconds: float = 300.0,
        text_processor: Qwen3TimestampProcessor | None = None,
    ) -> None:
        self.model = model
        self.text_processor = text_processor or Qwen3TimestampProcessor()
        self.max_audio_seconds = float(max_audio_seconds)
        if not math.isfinite(self.max_audio_seconds) or not 0 < self.max_audio_seconds <= 300:
            raise ValueError("max_audio_seconds must be in (0, 300]")
        config = model.config
        thinker = config.thinker_config
        if "forced_aligner" not in str(thinker.model_type):
            raise ValueError("forced_aligner.model_path must be a ForcedAligner checkpoint, not ASR")
        self.timestamp_token_id = int(config.timestamp_token_id)
        self.timestamp_segment_time = float(config.timestamp_segment_time)
        if not math.isfinite(self.timestamp_segment_time) or self.timestamp_segment_time <= 0:
            raise ValueError("invalid checkpoint timestamp_segment_time")
        self.classify_num = int(thinker.classify_num)
        if self.classify_num <= 0:
            raise ValueError("invalid checkpoint classify_num")

    @classmethod
    def from_pretrained(
        cls, model_path: str, *, device: torch.device, dtype: torch.dtype,
        attention_backend: str = "sdpa", max_audio_seconds: float = 300.0,
        korean_dict_path: str | None = None, sglang_params: dict | None = None,
    ) -> "Qwen3ForcedAligner":
        from .forced_aligner_runtime import Qwen3AlignerRuntime

        model = Qwen3AlignerRuntime(
            model_path, device=device, dtype=dtype,
            attention_backend=attention_backend, sglang_params=sglang_params,
        )
        try:
            return cls(
                model, max_audio_seconds=max_audio_seconds,
                text_processor=Qwen3TimestampProcessor(korean_dict_path),
            )
        except Exception:
            model.close()
            raise

    @resource_program
    @torch.inference_mode()
    def align(self, audio: torch.Tensor, text: str, language: str, *, resource_context=None) -> list[dict[str, Any]]:
        language = normalize_language(language)
        if language not in SUPPORTED_ALIGNMENT_LANGUAGES:
            raise ValueError(f"Qwen3-ForcedAligner does not support {language}")
        if audio.ndim != 1 or audio.numel() == 0:
            raise ValueError("forced alignment requires nonempty mono 16 kHz audio")
        if audio.numel() / SAMPLE_RATE > self.max_audio_seconds:
            raise ValueError(
                f"forced alignment supports at most {self.max_audio_seconds:g}s per clip; "
                "segment audio and transcribe each segment before alignment"
            )
        waveform = audio.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not np.isfinite(waveform).all():
            raise ValueError("audio contains non-finite samples")
        words, prompt = self.text_processor.encode(text, language)
        if not words:
            return []
        classes = yield paired_adapter_call(self.model, "predict", prompt, waveform, expected_slots=2 * len(words), resource_context=resource_context)
        if classes.shape != (2 * len(words),):
            raise ValueError("ForcedAligner must return two time classes per unit")
        if classes.is_floating_point() or bool(((classes < 0) | (classes >= self.classify_num)).any()):
            raise ValueError("ForcedAligner returned invalid time classes")
        times_ms = (classes * self.timestamp_segment_time).cpu().tolist()
        fixed = fix_timestamps(times_ms)
        # Preserve the official seconds-based result inside the model wrapper.
        return [
            {
                "text": word,
                "start_time": round(fixed[2 * i] / 1000.0, 3),
                "end_time": round(fixed[2 * i + 1] / 1000.0, 3),
            }
            for i, word in enumerate(words)
        ]

    align_async = align.asynchronous

