"""Streaming Qwen3-Omni Code2Wav hook for the common audio decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder import DecoderGraphBucket
from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderGraphSpec,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    DecoderCompileSpec,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    codes_codebook_first,
    pcm_tensor,
)
@dataclass
class _Code2WavState:
    retained: torch.Tensor | None = None
    left_context_frames: int = 25
    total_frames: int = 0


@register_audio_decoder_hook("qwen3_omni", "qwen3-omni")
class Qwen3OmniCode2WavHook(AudioDecoderHook):
    """Exact-window list batching with request-owned causal left context."""

    model_family = "qwen3_omni"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from omni_flow.examples.qwen3_omni.decoder.code2wav import (
            build_code2wav_model,
            load_code2wav_config,
            load_code2wav_weights,
            prepare_code2wav_model,
        )

        self.num_codebooks = int(self.config.get("num_codebooks", 16))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.left_context_frames = int(
            self.config.get("codec_left_context_frames", 25)
        )
        self.compile_batch_size = int(self.config.get("compile_batch_size", 1))
        self.compile_window_frames = int(
            self.config.get(
                "compile_window_frames",
                self.left_context_frames
                + int(self.config.get("codec_chunk_frames", 25)),
            )
        )
        self.graph_batch_sizes = tuple(
            int(value)
            for value in self.config.get("cuda_graph_batch_sizes", (1,))
        )
        self.graph_window_frames = tuple(
            int(value)
            for value in self.config.get(
                "cuda_graph_window_frames",
                (self.compile_window_frames,),
            )
        )
        if self.compile_batch_size < 1 or self.compile_window_frames < 1:
            raise ValueError("Code2Wav compile probe dimensions must be positive")
        model_config = load_code2wav_config(self.model_path)
        self.model = self.load_managed_model(
            build_model=lambda: build_code2wav_model(
                model_config, device=self.device, dtype=self.dtype
            ),
            load_weights=lambda model: load_code2wav_weights(
                model, self.model_path
            ),
            postprocess=prepare_code2wav_model,
            weight_root=f"{self.model_path}::qwen3_omni_code2wav",
            target_device=self.device,
        )
        self.total_upsample = int(self.model.total_upsample)

    def compile_specs(self):
        eager_forward = self.model.forward
        codes = torch.zeros(
            self.compile_batch_size,
            self.num_codebooks,
            self.compile_window_frames,
            dtype=torch.long,
            device=self.device,
        )
        return (
            DecoderCompileSpec(
                name="qwen3_omni.code2wav.forward",
                target=eager_forward,
                example_args=(codes,),
                install=lambda forward: setattr(
                    self.model,
                    "forward",
                    self._shape_dispatched_forward(eager_forward, forward),
                ),
                mutable_module_state=False,
                compatible_with_device_graph=False,
            ),
        )

    def _shape_dispatched_forward(self, eager_forward, compiled_forward):
        expected = (
            self.compile_batch_size,
            self.num_codebooks,
            self.compile_window_frames,
        )

        def forward(codes: torch.Tensor):
            if tuple(codes.shape) == expected:
                return compiled_forward(codes)
            return eager_forward(codes)

        return forward

    def create_state(self, context: Mapping[str, Any]) -> _Code2WavState:
        return _Code2WavState(
            left_context_frames=max(
                0,
                int(
                    context.get(
                        "codec_left_context_frames", self.left_context_frames
                    )
                ),
            )
        )

    @staticmethod
    def _current(chunk: CodecChunk, num_codebooks: int) -> torch.Tensor:
        return codes_codebook_first(
            chunk.codes, expected_codebooks=num_codebooks
        )

    def batch_key(self, chunk: CodecChunk, state: _Code2WavState):
        current = self._current(chunk, self.num_codebooks)
        context = 0 if state.retained is None else int(state.retained.shape[1])
        return (
            self.model_family,
            self.num_codebooks,
            context + int(current.shape[1]),
            str(self.dtype),
        )

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_Code2WavState]
    ) -> AudioDecoderBatch:
        windows: list[torch.Tensor] = []
        currents: list[torch.Tensor] = []
        contexts: list[int] = []
        for chunk, state in zip(chunks, states):
            current = self._current(chunk, self.num_codebooks)
            retained = state.retained
            if retained is not None and retained.shape[1] > state.left_context_frames:
                retained = retained[:, -state.left_context_frames :]
            context = 0 if retained is None else int(retained.shape[1])
            window = (
                current
                if retained is None
                else torch.cat((retained, current), dim=1)
            )
            windows.append(window)
            currents.append(current)
            contexts.append(context)
        lengths = {int(window.shape[1]) for window in windows}
        if len(lengths) != 1:
            raise RuntimeError(
                f"Code2Wav batch key admitted unequal windows: {sorted(lengths)}"
            )
        codes = torch.stack(windows, dim=0).to(
            self.device, dtype=torch.long, non_blocking=True
        )
        return AudioDecoderBatch(
            tensors={"codes": codes},
            size=len(chunks),
            metadata={
                "windows": windows,
                "currents": currents,
                "contexts": contexts,
                "new_frames": [int(item.shape[1]) for item in currents],
                "chunk_metadata": [dict(chunk.metadata) for chunk in chunks],
            },
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> torch.Tensor:
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        return self.model(batch.tensors["codes"])

    def _graph_key(self, batch_size: int, frames: int, dtype: torch.dtype):
        return DecoderGraphBucket(
            self.model_family,
            "audio_codec",
            batch_size,
            variant=(self.num_codebooks, frames, str(dtype)),
        )

    def graph_key(self, batch: AudioDecoderBatch):
        codes = batch.tensors["codes"]
        return self._graph_key(batch.size, int(codes.shape[2]), codes.dtype)

    def graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if self.device.type != "cuda":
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
        return self.model(tensors["codes"])

    def split(
        self, output: torch.Tensor, batch: AudioDecoderBatch
    ) -> list[AudioDecoderResult]:
        if int(output.shape[0]) != batch.size:
            raise RuntimeError(
                f"Code2Wav returned {output.shape[0]} rows for batch {batch.size}"
            )
        results = []
        for index, (new_frames, context_frames) in enumerate(
            zip(batch.metadata["new_frames"], batch.metadata["contexts"])
        ):
            pcm = pcm_tensor(output[index])
            sample_count = int(new_frames) * self.total_upsample
            results.append(
                AudioDecoderResult(
                    pcm=pcm[-sample_count:].cpu().contiguous(),
                    sample_rate=self.sample_rate,
                    metadata={
                        **dict(batch.metadata["chunk_metadata"][index]),
                        "codec_frames": int(new_frames),
                        "context_frames": int(context_frames),
                        "total_upsample": self.total_upsample,
                    },
                )
            )
        return results

    def apply_result(
        self,
        state: _Code2WavState,
        chunk: CodecChunk,
        result: AudioDecoderResult,
    ) -> None:
        del result
        current = self._current(chunk, self.num_codebooks)
        full = (
            current
            if state.retained is None
            else torch.cat((state.retained, current), dim=1)
        )
        state.total_frames += int(current.shape[1])
        if state.left_context_frames:
            state.retained = full[:, -state.left_context_frames :].contiguous()
        else:
            state.retained = None

    def abort(self, state: _Code2WavState) -> None:
        state.retained = None


__all__ = ["Qwen3OmniCode2WavHook"]
