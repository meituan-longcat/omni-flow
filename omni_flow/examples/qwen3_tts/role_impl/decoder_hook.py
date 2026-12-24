"""Qwen3-TTS speech-tokenizer decoder hook."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderGraphSpec,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    SlidingCodeWindow,
    build_codec_graph_capture_specs,
    codec_graph_key,
    pcm_tensor,
)


@dataclass
class _QwenDecoderState:
    overlap_frames: int = 16
    window: SlidingCodeWindow = field(init=False)

    def __post_init__(self) -> None:
        self.window = SlidingCodeWindow(left_context_frames=self.overlap_frames)

    @property
    def total_frames(self) -> int:
        return self.window.total_frames

    @property
    def retained_codes(self) -> list[torch.Tensor]:
        return self.window.retained_codes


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
        self.overlap_frames = int(self.config.get("codec_left_context_frames", 16))
        self.graph_batch_sizes = tuple(sorted({
            int(value)
            for value in self.config.get("cuda_graph_batch_sizes", (1,))
        }))
        self.graph_window_frames = tuple(
            int(value)
            for value in self.config.get("cuda_graph_window_frames", (25, 41))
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

    def _graph_batch_bucket_size(self, live_batch_size: int) -> int | None:
        return next(
            (size for size in self.graph_batch_sizes if size >= live_batch_size),
            None,
        )

    def _chunk_codes_codebook_first(self, value: Any) -> torch.Tensor:
        """Convert the explicit cross-role [T, Q] contract to [Q, T].

        Shape inference cannot distinguish the axes of a square [16, 16]
        chunk. Qwen Talker always supplies time-first codec tokens.
        """
        codes = torch.as_tensor(value, dtype=torch.long)
        if codes.ndim == 3 and codes.shape[0] == 1:
            codes = codes.squeeze(0)
        if codes.ndim != 2:
            raise ValueError(f"codec tokens must be rank 2, got {tuple(codes.shape)}")
        if codes.shape[1] != self.num_codebooks:
            raise ValueError(
                "Qwen3-TTS codec chunks must use time-first [T, Q] layout with "
                f"Q={self.num_codebooks}, got {tuple(codes.shape)}"
            )
        return codes.transpose(0, 1).detach().to(device="cpu").contiguous()

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_QwenDecoderState]
    ) -> AudioDecoderBatch:
        codes: list[torch.Tensor] = []
        current_codes: list[torch.Tensor] = []
        left_context: list[int] = []
        new_frames: list[int] = []
        for chunk, state in zip(chunks, states):
            current = self._chunk_codes_codebook_first(chunk.codes)
            window, context_frames = state.window.build_window(current)
            codes.append(window)
            current_codes.append(current)
            left_context.append(context_frames)
            new_frames.append(int(current.shape[1]))

        max_len = max(int(item.shape[1]) for item in codes)
        padded = torch.stack(
            [F.pad(item, (0, max_len - item.shape[1])) for item in codes], dim=0
        ).to(self.device, non_blocking=True)
        graph_batch_size = self._graph_batch_bucket_size(len(chunks))
        if (
            self.model is not None
            and max_len in self.graph_window_frames
            and graph_batch_size is not None
            and graph_batch_size > len(chunks)
        ):
            padded = torch.cat(
                (
                    padded,
                    padded.new_zeros(
                        graph_batch_size - len(chunks),
                        self.num_codebooks,
                        max_len,
                    ),
                ),
                dim=0,
            )
        return AudioDecoderBatch(
            # Keep the runtime tensor contract identical to graph_capture_specs().
            # Per-request lengths remain in metadata and are handled by split().
            tensors={"codes": padded},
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
        return codec_graph_key(
            self.model_family,
            num_codebooks=self.num_codebooks,
            batch_size=batch_size,
            frames=frames,
            dtype=dtype,
        )

    def graph_key(self, batch: AudioDecoderBatch):
        if self.model is None:
            return None
        codes = batch.tensors["codes"]
        return self._graph_key(int(codes.shape[0]), int(codes.shape[2]), codes.dtype)

    def graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if self.model is None:
            return ()
        return build_codec_graph_capture_specs(
            model_family=self.model_family,
            num_codebooks=self.num_codebooks,
            device=self.device,
            batch_sizes=self.graph_batch_sizes,
            frame_sizes=self.graph_window_frames,
            max_batch_size=max_batch_size,
        )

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
        else:
            wavs, sample_rate = output
        results = []
        for wav, codes, context_frames, new_frames in zip(
            wavs,
            batch.metadata["codes"],
            batch.metadata["left_context"],
            batch.metadata["new_frames"],
        ):
            pcm = pcm_tensor(wav)
            if self.decode_upsample_rate > 0:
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
        state.window.commit(self._chunk_codes_codebook_first(chunk.codes))

    def abort(self, state: _QwenDecoderState) -> None:
        state.window.clear()
