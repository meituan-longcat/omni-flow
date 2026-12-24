"""Streaming Qwen3-Omni Code2Wav hook for the common audio decoder."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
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
from omni_flow.compute_flow.ops.audio import quantize_pcm16
from omni_flow.compute_flow.ops.transfer import AsyncD2HSlot, SyncD2HStaging

logger = logging.getLogger(__name__)


@dataclass
class _PendingPcm:
    slot: Any
    samples: int
    metadata: dict[str, Any]


def _gpu_pcm16_enabled() -> bool:
    flag = os.environ.get("OMNI_FLOW_DECODER_GPU_PCM16")
    if flag is not None:
        return flag.strip().lower() in ("1", "true", "yes", "on")
    try:
        return int(os.environ.get("OMNI_FLOW_DECODER_INLINE_PCM16_MAX_SAMPLES", "0")) > 0
    except ValueError:
        return False


class _PinnedPcmSlot:
    """Audio PCM wrapper over Compute Flow's hardware-agnostic ``AsyncD2HSlot``."""

    def __init__(self, samples: int, device: torch.device, *, dtype: torch.dtype = torch.float32) -> None:
        self._slot = AsyncD2HSlot(samples, device, dtype=dtype)

    @property
    def buffer(self) -> torch.Tensor:
        return self._slot.buffer

    @property
    def capacity(self) -> int:
        return self._slot.capacity

    def ensure_capacity(self, samples: int, *, dtype: torch.dtype | None = None) -> None:
        self._slot.ensure_capacity(samples, dtype=dtype)

    def copy_from(self, pcm: torch.Tensor) -> None:
        self._slot.copy_from(
            pcm,
            transform=quantize_pcm16 if _gpu_pcm16_enabled() else None,
            fallback_dtype=torch.float32,
        )

    def query(self) -> bool:
        return self._slot.query()

    def synchronize(self) -> None:
        self._slot.synchronize()


@dataclass
class _Code2WavState:
    retained: torch.Tensor | None = None
    left_context_frames: int = 25
    total_frames: int = 0
    slot_id: int | None = None
    pending_pcm: _PendingPcm | None = None


@register_audio_decoder_hook("qwen3_omni", "qwen3-omni")
class Qwen3OmniCode2WavHook(AudioDecoderHook):
    """Stateful incremental Code2Wav hook with CodecStatePool, CUDA Graphs, and async pinned D2H.

    Falls back seamlessly to stateless sliding-window decoding on CPU, custom
    mock models, or if the GPU CodecStatePool is temporarily exhausted.
    """

    model_family = "qwen3_omni"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from omni_flow.examples.qwen3_omni.decoder import (
            CodecStatePool,
            Qwen3OmniIncrementalCodec,
            build_code2wav_model,
            load_code2wav_config,
            load_code2wav_max_positions,
            load_code2wav_weights,
            prepare_code2wav_model,
        )

        self.num_codebooks = int(self.config.get("num_codebooks", 16))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.left_context_frames = int(
            self.config.get("codec_left_context_frames", 25)
        )
        self.codec_chunk_frames = int(self.config.get("codec_chunk_frames", 25))
        self.compile_batch_size = int(self.config.get("compile_batch_size", 1))
        self.compile_window_frames = int(
            self.config.get(
                "compile_window_frames",
                self.left_context_frames + self.codec_chunk_frames,
            )
        )
        self.graph_batch_sizes = tuple(
            sorted(
                {
                    int(value)
                    for value in self.config.get("cuda_graph_batch_sizes", (1, 2, 4, 8, 12, 16, 24, 32))
                    if int(value) >= 1
                }
            )
        )
        self.graph_window_frames = tuple(
            int(value)
            for value in self.config.get(
                "cuda_graph_window_frames",
                (self.compile_window_frames,),
            )
        )
        self.enable_incremental_codec = bool(
            self.config.get("enable_incremental_codec", True)
        )
        self.enable_output_overlap = bool(
            self.config.get("enable_output_overlap", True)
        )
        self._max_pinned_slots = max(
            2, int(self.config.get("output_overlap_pinned_slots", 64))
        )
        self._pinned_free: list[_PinnedPcmSlot] = []
        self._pinned_retired: list[_PinnedPcmSlot] = []
        self._pinned_quarantined: list[_PinnedPcmSlot] = []
        self._pinned_created = 0
        self._sync_d2h_buf: torch.Tensor | None = None
        self._h2d_codes_buf: torch.Tensor | None = None
        self._h2d_slots_buf: torch.Tensor | None = None

        if self.compile_batch_size < 1 or self.compile_window_frames < 1:
            raise ValueError("Code2Wav compile probe dimensions must be positive")
        model_config = load_code2wav_config(self.model_path)
        max_positions = int(
            self.config.get(
                "max_positions",
                load_code2wav_max_positions(self.model_path, default=65536),
            )
        )
        self.model = self.load_managed_model(
            build_model=lambda: build_code2wav_model(
                model_config, device=self.device, dtype=self.dtype
            ),
            load_weights=lambda model: load_code2wav_weights(
                model, self.model_path
            ),
            postprocess=lambda model: prepare_code2wav_model(
                model, max_positions=max_positions
            ),
            weight_root=f"{self.model_path}::qwen3_omni_code2wav",
            target_device=self.device,
        )
        self.total_upsample = int(self.model.total_upsample)

        self.incremental_codec: Qwen3OmniIncrementalCodec | None = None
        self.codec_pool: CodecStatePool | None = None
        self._max_incremental_chunk_frames = 0
        self.incremental_graph_frames: tuple[int, ...] = ()
        if (
            self.enable_incremental_codec
            and self.device.type == "cuda"
            and Qwen3OmniIncrementalCodec.supports(self.model)
        ):
            self.incremental_codec = Qwen3OmniIncrementalCodec(self.model)
            max_pool_slots = max(
                int(self.config.get("codec_state_pool_slots", 64)),
                max(self.graph_batch_sizes, default=1),
            )
            capture_slots = max(max(self.graph_batch_sizes, default=1), 16)
            default_inc_frames = tuple(
                sorted(
                    {
                        int(v)
                        for v in (
                            self.config.get("cuda_graph_incremental_frames")
                            or (
                                self.codec_chunk_frames,
                                *[
                                    f
                                    for f in self.graph_window_frames
                                    if 1 <= f <= self.codec_chunk_frames
                                ],
                            )
                        )
                        if int(v) >= 1
                    }
                )
            )
            self.incremental_graph_frames = default_inc_frames
            max_chunk_for_ring = max(
                int(self.config.get("incremental_max_chunk_frames", 64)),
                self.codec_chunk_frames,
                max(default_inc_frames, default=25),
            )
            ring_frames = self.incremental_codec.spec.retained_context + max_chunk_for_ring
            self._max_incremental_chunk_frames = max_chunk_for_ring
            self.codec_pool = CodecStatePool(
                self.incremental_codec.spec,
                num_slots=max_pool_slots,
                capture_slots=capture_slots,
                ring_frames=ring_frames,
                device=self.device,
                dtype=self.dtype,
            )
            logger.info(
                "Initialized Code2Wav CodecStatePool: slots=%d capture_slots=%d "
                "ring_frames=%d paged_attn=%s bytes_per_slot=%.2f MiB",
                max_pool_slots,
                capture_slots,
                ring_frames,
                self.incremental_codec.is_paged_attention,
                self.codec_pool.bytes_per_slot / (1024 * 1024),
            )

    def can_begin_inline(self, context: Mapping[str, Any]) -> bool:
        del context
        return True

    def compile_specs(self):
        if getattr(self, "incremental_codec", None) is not None:
            return ()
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
        pool = getattr(self, "codec_pool", None)
        slot_id = pool.acquire() if pool is not None else None
        return _Code2WavState(
            left_context_frames=max(
                0,
                int(
                    context.get(
                        "codec_left_context_frames", self.left_context_frames
                    )
                ),
            ),
            slot_id=slot_id,
        )

    @staticmethod
    def _current(chunk: CodecChunk, num_codebooks: int) -> torch.Tensor:
        raw = chunk.codes
        if (
            isinstance(raw, torch.Tensor)
            and raw.device.type == "cpu"
            and raw.dtype == torch.long
            and raw.ndim == 2
        ):
            if raw.shape[0] == num_codebooks:
                return raw if raw.is_contiguous() else raw.contiguous()
            if raw.shape[1] == num_codebooks:
                return raw.transpose(0, 1).contiguous()
        return codes_codebook_first(raw, expected_codebooks=num_codebooks)

    def _use_incremental_for_chunk(
        self, chunk: CodecChunk, state: _Code2WavState
    ) -> bool:
        pool = getattr(self, "codec_pool", None)
        if pool is None or getattr(self, "incremental_codec", None) is None:
            return False
        if state.slot_id is None:
            return False
        # Verify the chunk frame count fits in the ring buffer.
        max_chunk = getattr(self, "_max_incremental_chunk_frames", 0)
        if chunk.frame_count is not None and int(chunk.frame_count) > max_chunk:
            return False
        return True

    def batch_key(self, chunk: CodecChunk, state: _Code2WavState):
        current = self._current(chunk, self.num_codebooks)
        new_frames = int(current.shape[1])
        if (
            self._use_incremental_for_chunk(chunk, state)
            and new_frames <= self._max_incremental_chunk_frames
        ):
            phase = "first" if state.total_frames == 0 else "next"
            return (
                self.model_family,
                "inc",
                phase,
                self.num_codebooks,
                new_frames,
                str(self.dtype),
            )
        context = 0 if state.retained is None else int(state.retained.shape[1])
        return (
            self.model_family,
            self.num_codebooks,
            context + new_frames,
            str(self.dtype),
        )

    def _stage_codes_h2d(
        self,
        rows: Sequence[torch.Tensor],
        padded_batch: int,
        frames: int,
    ) -> torch.Tensor:
        """Stage [B_raw, Q, T] CPU code tensors into a [B_pad, Q, T] device tensor."""
        raw_size = len(rows)
        if self.device.type != "cuda":
            stacked = torch.stack(rows, dim=0).to(device=self.device, dtype=torch.long)
            if padded_batch > raw_size:
                pad_rows = torch.zeros(
                    (padded_batch - raw_size, self.num_codebooks, frames),
                    dtype=torch.long,
                    device=self.device,
                )
                stacked = torch.cat((stacked, pad_rows), dim=0)
            return stacked

        needed = padded_batch * self.num_codebooks * frames
        buf = getattr(self, "_h2d_codes_buf", None)
        if buf is None or buf.numel() < needed:
            with torch.inference_mode(False):
                buf = torch.empty(
                    max(needed, 16 * self.num_codebooks * 64),
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=True,
                )
            self._h2d_codes_buf = buf
        host_view = buf[:needed].view(padded_batch, self.num_codebooks, frames)
        for idx, row in enumerate(rows):
            host_view[idx].copy_(row)
        if padded_batch > raw_size:
            host_view[raw_size:].zero_()
        return host_view.to(self.device, non_blocking=True)

    def _stage_slots_h2d(self, slot_ids: Sequence[int]) -> torch.Tensor:
        count = len(slot_ids)
        if self.device.type != "cuda":
            return torch.tensor(slot_ids, dtype=torch.long, device=self.device)
        buf = getattr(self, "_h2d_slots_buf", None)
        if buf is None or buf.numel() < count:
            with torch.inference_mode(False):
                buf = torch.empty(
                    max(count, 64),
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=True,
                )
            self._h2d_slots_buf = buf
        host_view = buf[:count]
        for idx, slot in enumerate(slot_ids):
            host_view[idx] = int(slot)
        return host_view.to(self.device, non_blocking=True)

    def _select_padded_batch_size(
        self, raw_size: int, frames: int, *, incremental: bool
    ) -> int:
        if self.device.type != "cuda" or not self.graph_batch_sizes:
            return raw_size
        captured_frames = (
            getattr(self, "incremental_graph_frames", ())
            if incremental
            else self.graph_window_frames
        )
        if frames not in captured_frames or raw_size in self.graph_batch_sizes:
            return raw_size
        padded = next(
            (bs for bs in self.graph_batch_sizes if bs >= raw_size),
            None,
        )
        return padded if padded is not None else raw_size

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_Code2WavState]
    ) -> AudioDecoderBatch:
        raw_size = len(chunks)
        currents = [self._current(chunk, self.num_codebooks) for chunk in chunks]
        new_frames_list = [int(item.shape[1]) for item in currents]

        use_inc = all(
            self._use_incremental_for_chunk(chunk, state)
            and nf <= self._max_incremental_chunk_frames
            for chunk, state, nf in zip(chunks, states, new_frames_list)
        )
        if use_inc:
            phases = {state.total_frames == 0 for state in states}
            lengths = set(new_frames_list)
            if len(phases) != 1 or len(lengths) != 1:
                raise RuntimeError(
                    f"Incremental Code2Wav batch mixed phases={phases} lengths={sorted(lengths)}"
                )
            first_decode = next(iter(phases))
            frames = next(iter(lengths))
            padded_size = self._select_padded_batch_size(
                raw_size, frames, incremental=True
            )
            pool = self.codec_pool
            assert pool is not None
            if padded_size - raw_size > len(pool.scratch_slots):
                padded_size = raw_size
            codes = self._stage_codes_h2d(currents, padded_size, frames)
            slot_ids = [int(state.slot_id) for state in states]
            if padded_size > raw_size:
                pad_count = padded_size - raw_size
                slot_ids.extend(pool.scratch_slots[:pad_count])
            slot_index = self._stage_slots_h2d(slot_ids)
            slot_tensor_key = "first_slot_index" if first_decode else "next_slot_index"
            return AudioDecoderBatch(
                tensors={"codes": codes, slot_tensor_key: slot_index},
                size=raw_size,
                metadata={
                    "incremental": True,
                    "first_decode": first_decode,
                    "currents": currents,
                    "contexts": [
                        min(state.total_frames, pool.retained_frames)
                        for state in states
                    ],
                    "new_frames": new_frames_list,
                    "chunk_metadata": [dict(chunk.metadata) for chunk in chunks],
                    "states": list(states),
                    "chunks": list(chunks),
                },
            )

        windows: list[torch.Tensor] = []
        contexts: list[int] = []
        for current, state in zip(currents, states):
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
            contexts.append(context)
        lengths = {int(window.shape[1]) for window in windows}
        if len(lengths) != 1:
            raise RuntimeError(
                f"Code2Wav batch key admitted unequal windows: {sorted(lengths)}"
            )
        window_frames = next(iter(lengths))
        padded_size = self._select_padded_batch_size(
            raw_size, window_frames, incremental=False
        )
        codes = self._stage_codes_h2d(windows, padded_size, window_frames)
        return AudioDecoderBatch(
            tensors={"codes": codes},
            size=raw_size,
            metadata={
                "incremental": False,
                "windows": windows,
                "currents": currents,
                "contexts": contexts,
                "new_frames": new_frames_list,
                "chunk_metadata": [dict(chunk.metadata) for chunk in chunks],
                "states": list(states),
                "chunks": list(chunks),
            },
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> torch.Tensor:
        if batch.metadata.get("incremental"):
            assert self.incremental_codec is not None and self.codec_pool is not None
            first_decode = bool(batch.metadata["first_decode"])
            slot_key = "first_slot_index" if first_decode else "next_slot_index"
            return self.incremental_codec.decode_slots(
                batch.tensors["codes"],
                self.codec_pool,
                batch.tensors[slot_key],
                first_decode=first_decode,
            )
        return self.model(batch.tensors["codes"])

    def _graph_key(
        self,
        batch_size: int,
        frames: int,
        dtype: torch.dtype,
        *,
        mode: str | None = None,
    ):
        if mode is None:
            variant = (self.num_codebooks, frames, str(dtype))
        else:
            variant = (mode, self.num_codebooks, frames, str(dtype))
        return DecoderGraphBucket(
            self.model_family,
            "audio_codec",
            batch_size,
            variant=variant,
        )

    def graph_key(self, batch: AudioDecoderBatch):
        codes = batch.tensors["codes"]
        if batch.metadata.get("incremental"):
            mode = "inc_first" if batch.metadata.get("first_decode") else "inc_next"
            return self._graph_key(
                int(codes.shape[0]), int(codes.shape[2]), codes.dtype, mode=mode
            )
        return self._graph_key(int(codes.shape[0]), int(codes.shape[2]), codes.dtype)

    def graph_capture_specs(
        self, max_batch_size: int
    ) -> Sequence[AudioDecoderGraphSpec]:
        if self.device.type != "cuda":
            return ()
        specs = []
        pool = getattr(self, "codec_pool", None)
        inc_codec = getattr(self, "incremental_codec", None)
        if pool is not None and inc_codec is not None:
            for batch_size in self.graph_batch_sizes:
                if (
                    batch_size < 1
                    or batch_size > max_batch_size
                    or batch_size > len(pool.scratch_slots)
                ):
                    continue
                scratch_ids = torch.tensor(
                    pool.scratch_slots[:batch_size],
                    dtype=torch.long,
                    device=self.device,
                )
                for frames in self.incremental_graph_frames:
                    if frames < 1 or frames > self._max_incremental_chunk_frames:
                        continue
                    codes = torch.zeros(
                        batch_size,
                        self.num_codebooks,
                        frames,
                        dtype=torch.long,
                        device=self.device,
                    )
                    for mode, slot_key in (
                        ("inc_first", "first_slot_index"),
                        ("inc_next", "next_slot_index"),
                    ):
                        specs.append(
                            AudioDecoderGraphSpec(
                                self._graph_key(
                                    batch_size, frames, codes.dtype, mode=mode
                                ),
                                {
                                    "codes": codes.clone(),
                                    slot_key: scratch_ids.clone(),
                                },
                            )
                        )
            return tuple(specs)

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
        if "first_slot_index" in tensors:
            assert self.incremental_codec is not None and self.codec_pool is not None
            return self.incremental_codec.decode_slots(
                tensors["codes"],
                self.codec_pool,
                tensors["first_slot_index"],
                first_decode=True,
            )
        if "next_slot_index" in tensors:
            assert self.incremental_codec is not None and self.codec_pool is not None
            return self.incremental_codec.decode_slots(
                tensors["codes"],
                self.codec_pool,
                tensors["next_slot_index"],
                first_decode=False,
            )
        return self.model(tensors["codes"])

    def reset_after_graph_capture(self) -> None:
        pool = getattr(self, "codec_pool", None)
        if pool is not None:
            pool.zero_scratch_slots()

    def _should_pipeline(
        self, pcm: torch.Tensor, chunk: CodecChunk, state: _Code2WavState
    ) -> bool:
        del state
        return (
            bool(getattr(self, "enable_output_overlap", False))
            and pcm.device.type != "cpu"
            and not chunk.is_final
            and chunk.sequence_no > 0
            and pcm.numel() > 0
        )

    def _reap_retired_slots(self) -> None:
        retired = getattr(self, "_pinned_retired", None)
        if not retired:
            return
        still_retired = []
        for slot in retired:
            try:
                complete = slot.query()
            except Exception:
                self._pinned_quarantined.append(slot)
                continue
            (self._pinned_free if complete else still_retired).append(slot)
        self._pinned_retired = still_retired

    def _acquire_slot(self, samples: int) -> _PinnedPcmSlot | None:
        self._reap_retired_slots()
        free = self._pinned_free
        for idx in range(len(free) - 1, -1, -1):
            if free[idx].capacity >= samples:
                return free.pop(idx)
        if free:
            slot = free.pop()
            slot.ensure_capacity(samples)
            return slot
        if self._pinned_created >= self._max_pinned_slots:
            return None
        slot = _PinnedPcmSlot(samples, self.device)
        self._pinned_created += 1
        return slot

    def _flush_pending(self, state: _Code2WavState) -> AudioDecoderResult | None:
        pending = state.pending_pcm
        if pending is None:
            return None
        pending.slot.synchronize()
        pcm = pending.slot.buffer[: pending.samples].clone().contiguous()
        state.pending_pcm = None
        self._pinned_free.append(pending.slot)
        return AudioDecoderResult(
            pcm=pcm, sample_rate=self.sample_rate, metadata=pending.metadata
        )

    def _sync_d2h_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Copy device tensor to CPU via Compute Flow's shared ``SyncD2HStaging``."""
        staging = getattr(self, "_sync_d2h_staging", None)
        if staging is None:
            staging = SyncD2HStaging(self.device, min_capacity=16 * 48000)
            self._sync_d2h_staging = staging
        return staging.copy(
            tensor,
            transform=quantize_pcm16 if _gpu_pcm16_enabled() else None,
            fallback_dtype=torch.float32,
        )

    @staticmethod
    def _merge_pcm_results(
        previous: AudioDecoderResult, current: AudioDecoderResult
    ) -> AudioDecoderResult:
        prev_pcm, curr_pcm = previous.pcm, current.pcm
        if prev_pcm.dtype != curr_pcm.dtype:
            if prev_pcm.dtype == torch.int16 or curr_pcm.dtype == torch.int16:
                prev_pcm = quantize_pcm16(prev_pcm)
                curr_pcm = quantize_pcm16(curr_pcm)
            else:
                prev_pcm = prev_pcm.to(dtype=torch.float32)
                curr_pcm = curr_pcm.to(dtype=torch.float32)
        current.pcm = torch.cat((prev_pcm, curr_pcm)).contiguous()
        prev_frames = previous.metadata.get("codec_frames")
        curr_frames = current.metadata.get("codec_frames")
        if isinstance(prev_frames, int) and isinstance(curr_frames, int):
            current.metadata["codec_frames"] = prev_frames + curr_frames
        return current

    def _transfer_pcm_pipelined(
        self,
        pcm: torch.Tensor,
        state: _Code2WavState,
        chunk: CodecChunk,
        metadata: dict[str, Any],
    ) -> AudioDecoderResult:
        slot = self._acquire_slot(int(pcm.numel()))
        if slot is None and state.pending_pcm is not None:
            previous = self._flush_pending(state)
            slot = self._acquire_slot(int(pcm.numel()))
        else:
            previous = None
        if slot is None:
            current = AudioDecoderResult(
                pcm=self._sync_d2h_tensor(pcm).reshape(-1),
                sample_rate=self.sample_rate,
                metadata=metadata,
            )
            return (
                current
                if previous is None
                else self._merge_pcm_results(previous, current)
            )
        try:
            slot.copy_from(pcm)
            if previous is None:
                previous = self._flush_pending(state)
        except Exception:
            self._pinned_retired.append(slot)
            raise
        state.pending_pcm = _PendingPcm(slot, int(pcm.numel()), metadata)
        if previous is not None:
            return previous
        return AudioDecoderResult(
            pcm=torch.empty(0, dtype=torch.float32),
            sample_rate=self.sample_rate,
            metadata={"output_deferred": True},
        )

    def split(
        self, output: torch.Tensor, batch: AudioDecoderBatch
    ) -> list[AudioDecoderResult]:
        if int(output.shape[0]) < batch.size:
            raise RuntimeError(
                f"Code2Wav returned {output.shape[0]} rows for batch {batch.size}"
            )
        new_frames_list = [int(v) for v in batch.metadata["new_frames"]]
        contexts = batch.metadata["contexts"]
        chunk_metadata = batch.metadata["chunk_metadata"]
        states: Sequence[_Code2WavState] | None = batch.metadata.get("states")
        chunks: Sequence[CodecChunk] | None = batch.metadata.get("chunks")
        incremental = bool(batch.metadata.get("incremental", False))

        live = output[: batch.size]
        # Incremental mode already emits exact new-frame samples (with first-chunk
        # left_pad trimmed exactly like full-sequence Code2Wav); stateless mode
        # slices the trailing new_frames * total_upsample samples.
        can_pipeline = (
            states is not None
            and chunks is not None
            and live.device.type != "cpu"
            and bool(getattr(self, "enable_output_overlap", False))
        )

        # Fast path: if every row in the batch is pipelined, launch async D2H
        # directly from GPU rows without any batch-wide synchronous copy.
        if can_pipeline and all(
            self._should_pipeline(live[i], chunks[i], states[i])
            for i in range(batch.size)
        ):
            results: list[AudioDecoderResult] = []
            for idx in range(batch.size):
                new_frames = new_frames_list[idx]
                row = live[idx]
                if not incremental:
                    sample_count = new_frames * self.total_upsample
                    row = row.reshape(-1)[-sample_count:]
                else:
                    row = row.reshape(-1)
                metadata = {
                    **dict(chunk_metadata[idx]),
                    "codec_frames": new_frames,
                    "context_frames": int(contexts[idx]),
                    "total_upsample": self.total_upsample,
                }
                results.append(
                    self._transfer_pcm_pipelined(row, states[idx], chunks[idx], metadata)
                )
            return results

        # Mixed or synchronous path (e.g., first chunks for TTFA, final chunks,
        # or CPU/unit-test batches).
        if incremental:
            live_cpu = self._sync_d2h_tensor(live)
        else:
            max_samples = max(
                (nf * self.total_upsample for nf in new_frames_list), default=0
            )
            if max_samples > 0 and live.ndim >= 2:
                live_cpu = self._sync_d2h_tensor(live[..., -max_samples:])
            else:
                live_cpu = self._sync_d2h_tensor(live)

        results = []
        for idx in range(batch.size):
            new_frames = new_frames_list[idx]
            row_cpu = live_cpu[idx]
            if row_cpu.dtype == torch.int16:
                pcm = row_cpu.detach().reshape(-1)
            else:
                pcm = pcm_tensor(row_cpu)
            if not incremental:
                sample_count = new_frames * self.total_upsample
                pcm = pcm[-sample_count:].contiguous()
            else:
                pcm = pcm.contiguous()
            metadata = {
                **dict(chunk_metadata[idx]),
                "codec_frames": new_frames,
                "context_frames": int(contexts[idx]),
                "total_upsample": self.total_upsample,
            }
            current = AudioDecoderResult(
                pcm=pcm,
                sample_rate=self.sample_rate,
                metadata=metadata,
            )
            if states is not None and states[idx].pending_pcm is not None:
                previous = self._flush_pending(states[idx])
                if previous is not None:
                    current = self._merge_pcm_results(previous, current)
            results.append(current)
        return results

    def apply_result(
        self,
        state: _Code2WavState,
        chunk: CodecChunk,
        result: AudioDecoderResult,
    ) -> None:
        del result
        current = self._current(chunk, self.num_codebooks)
        state.total_frames += int(current.shape[1])
        if state.slot_id is not None and getattr(self, "codec_pool", None) is not None:
            # Incremental path keeps all causal state in GPU CodecStatePool.
            return
        full = (
            current
            if state.retained is None
            else torch.cat((state.retained, current), dim=1)
        )
        if state.left_context_frames:
            state.retained = full[:, -state.left_context_frames :].contiguous()
        else:
            state.retained = None

    def finalize(self, state: _Code2WavState) -> AudioDecoderResult | None:
        pending_res = self._flush_pending(state) if state.pending_pcm is not None else None
        self._release_slot(state)
        state.retained = None
        return pending_res

    def _release_slot(self, state: _Code2WavState) -> None:
        slot_id = state.slot_id
        if slot_id is not None:
            state.slot_id = None
            pool = getattr(self, "codec_pool", None)
            if pool is not None:
                pool.release(slot_id)

    def abort(self, state: _Code2WavState) -> None:
        state.retained = None
        self._release_slot(state)
        pending, state.pending_pcm = state.pending_pcm, None
        if pending is not None and hasattr(self, "_pinned_retired"):
            self._pinned_retired.append(pending.slot)


__all__ = ["Qwen3OmniCode2WavHook"]
