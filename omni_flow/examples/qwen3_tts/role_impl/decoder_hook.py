"""Qwen3-TTS speech-tokenizer decoder hook."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.decoder import DecoderGraphBucket
from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderGraphSpec,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    codes_codebook_first,
    pcm_tensor,
)


@dataclass
class _QwenDecoderState:
    retained_codes: list[torch.Tensor] = field(default_factory=list)
    overlap_frames: int = 25
    total_frames: int = 0


@register_audio_decoder_hook(
    "qwen3_tts", "qwen3-tts", "qwen3_tts_0_6b", "qwen3_tts_1_7b"
)
class Qwen3TTSAudioDecoderHook(AudioDecoderHook):
    """True list-batched decode through the official speech tokenizer."""

    model_family = "qwen3_tts"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        tokenizer: Any = None,
        weight_manager=None,
    ) -> None:
        super().__init__(
            model_path,
            device=device,
            dtype=dtype,
            config=config,
            weight_manager=weight_manager,
        )
        self.num_codebooks = int(self.config.get("num_codebooks", 16))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.overlap_frames = int(self.config.get("codec_left_context_frames", 25))
        self.graph_batch_sizes = tuple(
            int(value)
            for value in self.config.get("cuda_graph_batch_sizes", (1,))
        )
        self.graph_window_frames = tuple(
            int(value)
            for value in self.config.get("cuda_graph_window_frames", (25, 50))
        )
        self.tokenizer = tokenizer or self._load_tokenizer()
        self.model = getattr(self.tokenizer, "model", None)
        self.decode_upsample_rate = int(
            self.model.get_decode_upsample_rate() if self.model is not None else 0
        )

    def _load_tokenizer(self) -> Any:
        from omni_flow.examples.qwen3_tts.compat import (
            apply_qwen_tts_transformers_compatibility_patches,
        )

        apply_qwen_tts_transformers_compatibility_patches()
        try:
            import qwen_tts  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-TTS decoder requires the official qwen-tts package; "
                "install runtime dependencies first, then run "
                "`python -m pip install --no-deps qwen-tts==0.1.1`"
            ) from exc
        tokenizer_path = self.config.get("tokenizer_path") or os.path.join(
            self.model_path, "speech_tokenizer"
        )
        from .speech_decoder import (
            build_qwen3_tts_speech_decoder,
            load_qwen3_tts_speech_decoder_weights,
            load_qwen3_tts_tokenizer_config,
            prepare_qwen3_tts_speech_decoder,
            wrap_qwen3_tts_tokenizer,
        )

        decoder_config = load_qwen3_tts_tokenizer_config(tokenizer_path)
        attention = self.config.get("attn_implementation")
        model = self.load_managed_model(
            build_model=lambda: build_qwen3_tts_speech_decoder(
                decoder_config,
                attention_implementation=str(attention) if attention else None,
            ),
            load_weights=lambda value: load_qwen3_tts_speech_decoder_weights(
                value, tokenizer_path
            ),
            postprocess=lambda value: prepare_qwen3_tts_speech_decoder(
                value, device=self.device, dtype=self.dtype
            ),
            weight_root=str(tokenizer_path),
            target_device=self.device,
        )
        return wrap_qwen3_tts_tokenizer(model)

    def create_state(self, context: Mapping[str, Any]) -> _QwenDecoderState:
        return _QwenDecoderState(
            overlap_frames=int(
                context.get("codec_left_context_frames", self.overlap_frames)
            )
        )

    def batch_key(self, chunk: CodecChunk, state: _QwenDecoderState):
        del chunk, state
        return (self.model_family, self.num_codebooks, str(self.dtype))

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_QwenDecoderState]
    ) -> AudioDecoderBatch:
        codes: list[torch.Tensor] = []
        current_codes: list[torch.Tensor] = []
        left_context: list[int] = []
        new_frames: list[int] = []
        for chunk, state in zip(chunks, states):
            current = codes_codebook_first(
                chunk.codes, expected_codebooks=self.num_codebooks
            )
            retained = (
                torch.cat(state.retained_codes, dim=1) if state.retained_codes else None
            )
            if retained is not None and retained.shape[1] > state.overlap_frames:
                retained = retained[:, -state.overlap_frames :]
            context_frames = 0 if retained is None else int(retained.shape[1])
            window = (
                current if retained is None else torch.cat((retained, current), dim=1)
            )
            codes.append(window)
            current_codes.append(current)
            left_context.append(context_frames)
            new_frames.append(int(current.shape[1]))

        lengths = torch.tensor([item.shape[1] for item in codes], dtype=torch.long)
        max_len = int(lengths.max().item())
        padded = torch.stack(
            [F.pad(item, (0, max_len - item.shape[1])) for item in codes], dim=0
        ).to(self.device, non_blocking=True)
        return AudioDecoderBatch(
            tensors={"codes": padded, "lengths": lengths.to(self.device)},
            size=len(chunks),
            metadata={
                "codes": codes,
                "current_codes": current_codes,
                "left_context": left_context,
                "new_frames": new_frames,
            },
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> tuple[list[Any], int]:
        items = [
            {"audio_codes": codes.transpose(0, 1).contiguous().to(self.device)}
            for codes in batch.metadata["codes"]
        ]
        wavs, sample_rate = self.tokenizer.decode(items)
        if len(wavs) != batch.size:
            raise RuntimeError(
                f"Qwen3-TTS decoder returned {len(wavs)} outputs for batch {batch.size}"
            )
        return list(wavs), int(sample_rate)

    def _graph_key(self, batch_size: int, frames: int, dtype: torch.dtype):
        return DecoderGraphBucket(
            self.model_family,
            "audio_codec",
            batch_size,
            variant=(self.num_codebooks, frames, str(dtype)),
        )

    def graph_key(self, batch: AudioDecoderBatch):
        if self.model is None:
            return None
        codes = batch.tensors["codes"]
        return self._graph_key(batch.size, int(codes.shape[2]), codes.dtype)

    def graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if self.model is None or self.device.type != "cuda":
            return ()
        specs = []
        for batch_size in self.graph_batch_sizes:
            if batch_size < 1 or batch_size > max_batch_size:
                continue
            for frames in self.graph_window_frames:
                if frames < 1:
                    continue
                codes = torch.zeros(
                    batch_size,
                    self.num_codebooks,
                    frames,
                    dtype=torch.long,
                    device=self.device,
                )
                specs.append(
                    AudioDecoderGraphSpec(
                        self._graph_key(batch_size, frames, codes.dtype),
                        {"codes": codes},
                    )
                )
        return tuple(specs)

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        # The official facade performs only this tensor region plus dynamic
        # Python length slicing. Keep the latter in split() outside the graph.
        return self.model.decoder.chunked_decode(tensors["codes"]).squeeze(1)

    def split(
        self, output: torch.Tensor | tuple[list[Any], int], batch: AudioDecoderBatch
    ) -> list[AudioDecoderResult]:
        if isinstance(output, torch.Tensor):
            wavs = list(output)
            sample_rate = self.sample_rate
            graph_output = True
        else:
            wavs, sample_rate = output
            graph_output = False
        results = []
        for wav, codes, context_frames, new_frames in zip(
            wavs,
            batch.metadata["codes"],
            batch.metadata["left_context"],
            batch.metadata["new_frames"],
        ):
            pcm = pcm_tensor(wav)
            if graph_output:
                start = int(context_frames) * self.decode_upsample_rate
                length = int(new_frames) * self.decode_upsample_rate
            else:
                total_frames = max(int(codes.shape[1]), 1)
                start = round(context_frames / total_frames * pcm.numel())
                length = round(new_frames / total_frames * pcm.numel())
            results.append(
                AudioDecoderResult(
                    pcm=pcm[start : start + length].cpu(),
                    sample_rate=sample_rate or self.sample_rate,
                    metadata={
                        "codec_frames": new_frames,
                        "context_frames": context_frames,
                    },
                )
            )
        return results

    def apply_result(
        self,
        state: _QwenDecoderState,
        chunk: CodecChunk,
        result: AudioDecoderResult,
    ) -> None:
        del result
        current = codes_codebook_first(
            chunk.codes, expected_codebooks=self.num_codebooks
        )
        state.total_frames += int(current.shape[1])
        if state.overlap_frames <= 0:
            state.retained_codes.clear()
            return
        retained = (
            torch.cat((*state.retained_codes, current), dim=1)
            if state.retained_codes
            else current
        )
        state.retained_codes = [retained[:, -state.overlap_frames :].contiguous()]

    def abort(self, state: _QwenDecoderState) -> None:
        state.retained_codes.clear()
