"""Fish Speech S2-Pro streaming DAC decoder hook."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderGraphSpec,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.decoder.audio_decoder.overlap import StreamingOverlapBuffer
from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    SlidingCodeWindow,
    build_codec_graph_capture_specs,
    codec_graph_key,
    codes_codebook_first,
    pcm_tensor,
)


@dataclass
class _FishDecoderState:
    code_start_token: int = 0
    total_tokens: int = 0
    emitted_tokens: int = 0
    overlap_tokens: int = 20
    overlap: StreamingOverlapBuffer | None = None
    window: SlidingCodeWindow = field(init=False)

    def __post_init__(self) -> None:
        self.window = SlidingCodeWindow(left_context_frames=self.overlap_tokens)

    @property
    def retained_codes(self) -> list[torch.Tensor]:
        return self.window.retained_codes


@register_audio_decoder_hook(
    "fish_speech_s2_pro", "fish-speech-s2-pro", "fish_speech", "s2_pro"
)
class FishSpeechS2ProAudioDecoderHook(AudioDecoderHook):
    model_family = "fish_speech_s2_pro"

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        config: Mapping[str, Any] | None = None,
        codec: Any = None,
        weight_manager=None,
    ) -> None:
        super().__init__(
            model_path,
            device=device,
            dtype=dtype,
            config=config,
            weight_manager=weight_manager,
        )
        self.num_codebooks = int(self.config.get("num_codebooks", 10))
        self.overlap_tokens = int(self.config.get("stream_overlap_tokens", 20))
        self.crossfade_samples = int(self.config.get("stream_crossfade_samples", 512))
        self.enable_cuda_graph = bool(self.config.get("enable_cuda_graph", False))
        self.graph_batch_sizes = tuple(
            sorted(
                {
                    int(value)
                    for value in self.config.get("cuda_graph_batch_sizes", (1, 2, 4, 8))
                }
            )
        )
        self.graph_frame_sizes = tuple(
            sorted(
                {
                    int(value)
                    for value in self.config.get(
                        "cuda_graph_frame_sizes", (40, 45, 65)
                    )
                }
            )
        )
        self.codec = codec or self._load_codec()
        self.frame_length = int(
            self.config.get("frame_length", self.codec.frame_length)
        )
        self.sample_rate = int(self.config.get("sample_rate", self.codec.sample_rate))

    def _load_codec(self) -> Any:
        from .codec import (
            build_fish_codec,
            fish_codec_weight_root,
            load_fish_codec_weights,
            prepare_fish_codec,
        )

        return self.load_managed_model(
            build_model=lambda: build_fish_codec(decoder_only=True),
            load_weights=lambda model: load_fish_codec_weights(
                model, self.model_path, decoder_only=True
            ),
            postprocess=lambda model: prepare_fish_codec(model, self.device),
            weight_root=fish_codec_weight_root(self.model_path),
            target_device=self.device,
        )

    def create_state(self, context: Mapping[str, Any]) -> _FishDecoderState:
        overlap_tokens = int(context.get("stream_overlap_tokens", self.overlap_tokens))
        crossfade = int(context.get("stream_crossfade_samples", self.crossfade_samples))
        return _FishDecoderState(
            overlap=StreamingOverlapBuffer(crossfade),
            overlap_tokens=overlap_tokens,
        )

    def batch_key(self, chunk: CodecChunk, state: _FishDecoderState):
        current = codes_codebook_first(
            chunk.codes,
            expected_codebooks=self.num_codebooks,
            allow_semantic_row=True,
        )
        window_frames = min(state.total_tokens, state.overlap_tokens) + current.shape[1]
        return (
            self.model_family,
            self.num_codebooks,
            window_frames,
            str(self.dtype),
        )

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_FishDecoderState]
    ) -> AudioDecoderBatch:
        windows: list[torch.Tensor] = []
        left_context: list[int] = []
        new_frames: list[int] = []
        for chunk, state in zip(chunks, states):
            current = codes_codebook_first(
                chunk.codes,
                expected_codebooks=self.num_codebooks,
                allow_semantic_row=True,
            )
            current_codec = (
                current[1:] if current.shape[0] == self.num_codebooks + 1 else current
            )
            window, context_frames = state.window.build_window(current_codec)
            windows.append(window)
            left_context.append(context_frames)
            new_frames.append(int(current_codec.shape[1]))

        frame_sizes = {int(item.shape[1]) for item in windows}
        if len(frame_sizes) != 1:
            raise RuntimeError("Fish decoder batch contains incompatible frame lengths")
        frames = frame_sizes.pop()
        codes = torch.stack(windows, dim=0).to(self.device, non_blocking=True)
        return AudioDecoderBatch(
            tensors={"codes": codes},
            size=len(chunks),
            metadata={
                "left_context": left_context,
                "new_frames": new_frames,
                "frames": frames,
            },
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> torch.Tensor:
        return self.codec.from_indices(batch.tensors["codes"])

    def graph_key(self, batch: AudioDecoderBatch):
        if not self.enable_cuda_graph:
            return None
        return self._graph_key(
            batch.size,
            int(batch.metadata["frames"]),
            batch.tensors["codes"].dtype,
        )

    def _graph_key(self, batch_size: int, frames: int, dtype: torch.dtype):
        return codec_graph_key(
            self.model_family,
            num_codebooks=self.num_codebooks,
            batch_size=batch_size,
            frames=frames,
            dtype=dtype,
        )

    def cuda_graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if not self.enable_cuda_graph:
            return ()
        return build_codec_graph_capture_specs(
            model_family=self.model_family,
            num_codebooks=self.num_codebooks,
            device=self.device,
            batch_sizes=self.graph_batch_sizes,
            frame_sizes=self.graph_frame_sizes,
            max_batch_size=max_batch_size,
        )

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.codec.from_indices(tensors["codes"])

    def split(self, output: Any, batch: AudioDecoderBatch) -> list[AudioDecoderResult]:
        audio = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(audio, torch.Tensor) or audio.shape[0] != batch.size:
            raise RuntimeError("Fish codec must return a batch-first tensor")
        results = []
        for row, context_frames, new_frames in zip(
            audio, batch.metadata["left_context"], batch.metadata["new_frames"]
        ):
            pcm = pcm_tensor(row)
            start = int(context_frames * self.frame_length)
            length = int(new_frames * self.frame_length)
            results.append(
                AudioDecoderResult(
                    pcm=pcm[start : start + length],
                    sample_rate=self.sample_rate,
                    metadata={
                        "codec_frames": new_frames,
                        "context_frames": context_frames,
                    },
                )
            )
        return results

    def apply_result(
        self,
        state: _FishDecoderState,
        chunk: CodecChunk,
        result: AudioDecoderResult,
    ) -> None:
        codes = codes_codebook_first(
            chunk.codes,
            expected_codebooks=self.num_codebooks,
            allow_semantic_row=True,
        )
        codec_codes = codes[1:] if codes.shape[0] == self.num_codebooks + 1 else codes
        state.window.commit(codec_codes)
        state.total_tokens = state.window.total_frames
        state.emitted_tokens = state.total_tokens
        state.code_start_token = max(0, state.total_tokens - state.overlap_tokens)
        assert state.overlap is not None
        result.pcm = state.overlap.push(result.pcm, final=chunk.is_final).cpu()

    def finalize(self, state: _FishDecoderState) -> AudioDecoderResult | None:
        assert state.overlap is not None
        tail = state.overlap.flush()
        if tail is None or tail.numel() == 0:
            return None
        return AudioDecoderResult(tail.cpu(), self.sample_rate, {"flushed_tail": True})

    def abort(self, state: _FishDecoderState) -> None:
        state.window.clear()
        if state.overlap is not None:
            state.overlap.clear()
