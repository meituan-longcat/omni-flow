"""Fish Speech S2-Pro streaming DAC decoder hook."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder import DecoderGraphBucket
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
    codes_codebook_first,
    pcm_tensor,
)


@dataclass
class _FishDecoderState:
    retained_codes: list[torch.Tensor] = field(default_factory=list)
    code_start_token: int = 0
    total_tokens: int = 0
    emitted_tokens: int = 0
    overlap_tokens: int = 20
    overlap: StreamingOverlapBuffer | None = None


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
            retained = (
                torch.cat(state.retained_codes, dim=1) if state.retained_codes else None
            )
            if retained is not None and retained.shape[1] > state.overlap_tokens:
                retained = retained[:, -state.overlap_tokens :]
            context_frames = 0 if retained is None else int(retained.shape[1])
            window = (
                current_codec
                if retained is None
                else torch.cat((retained, current_codec), dim=1)
            )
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
        return DecoderGraphBucket(
            self.model_family,
            "audio_codec",
            batch_size,
            variant=(self.num_codebooks, frames, str(dtype)),
        )

    def cuda_graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if not self.enable_cuda_graph or self.device.type != "cuda":
            return ()
        specs = []
        for batch_size in self.graph_batch_sizes:
            if batch_size < 1 or batch_size > max_batch_size:
                continue
            for frames in self.graph_frame_sizes:
                if frames < 1:
                    continue
                tensors = {
                    "codes": torch.zeros(
                        batch_size,
                        self.num_codebooks,
                        frames,
                        dtype=torch.long,
                        device=self.device,
                    )
                }
                key = self._graph_key(batch_size, frames, tensors["codes"].dtype)
                specs.append(AudioDecoderGraphSpec(key, tensors))
        return tuple(specs)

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
        state.retained_codes.append(codec_codes)
        state.total_tokens += int(codec_codes.shape[1])
        state.emitted_tokens = state.total_tokens
        retained = torch.cat(state.retained_codes, dim=1)
        state.retained_codes = (
            [retained[:, -state.overlap_tokens :].contiguous()]
            if state.overlap_tokens
            else []
        )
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
        state.retained_codes.clear()
        if state.overlap is not None:
            state.overlap.clear()
