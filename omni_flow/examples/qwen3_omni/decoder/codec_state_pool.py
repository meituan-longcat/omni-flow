"""Per-stream Code2Wav GPU state pool: causal conv histories, transconv overlaps, and KV rings."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import torch

from omni_flow.compute_flow.ops.transfer import DeviceIndexStager


@dataclass(frozen=True, kw_only=True)
class CodecStateSpec:
    """Layout of one stream's incremental Code2Wav state."""

    conv_histories: tuple[tuple[str, int, int], ...]
    transconv_overlaps: tuple[tuple[str, int, int], ...]
    num_layers: int
    num_key_value_heads: int
    head_dim: int
    retained_context: int


@dataclass(frozen=True, kw_only=True)
class RingAddresses:
    """Per-step ring buffer write/window addresses for the pre-transformer KV cache."""

    frame_positions: torch.Tensor
    write_rows: torch.Tensor
    window_rows: torch.Tensor
    window_lengths: torch.Tensor


def ring_addresses(
    slot_index: torch.Tensor,
    start_positions: torch.Tensor,
    new_frames: int,
    ring_frames: int,
    retained_frames: int,
) -> RingAddresses:
    """Compute ring-buffer write rows and sliding-window page table rows."""
    from .kernels import ring_step_addresses

    frame_positions, write_rows, window_rows, window_lengths = ring_step_addresses(
        slot_index, start_positions, new_frames, ring_frames, retained_frames
    )
    return RingAddresses(
        frame_positions=frame_positions,
        write_rows=write_rows,
        window_rows=window_rows,
        window_lengths=window_lengths,
    )


class CodecStatePool:
    """Pre-allocated GPU state pool indexed by per-stream slot IDs.

    Slots ``[0, num_slots)`` serve active streams; slots
    ``[num_slots, num_slots + capture_slots)`` are dedicated scratch slots used
    during CUDA Graph capture and for padded dummy rows so active stream states
    are never corrupted by graph padding or warmup.
    """

    def __init__(
        self,
        spec: CodecStateSpec,
        *,
        num_slots: int,
        capture_slots: int,
        ring_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if num_slots < 1:
            raise ValueError("num_slots must be >= 1")
        if capture_slots < 1:
            raise ValueError("capture_slots must be >= 1")
        if ring_frames <= spec.retained_context:
            raise ValueError(
                f"ring_frames ({ring_frames}) must exceed retained_context ({spec.retained_context})"
            )
        total_slots = num_slots + capture_slots
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_slots = int(num_slots)
        self.capture_slots = int(capture_slots)
        self.total_slots = total_slots
        self.ring_frames = int(ring_frames)
        self.retained_frames = int(spec.retained_context)
        self.scratch_slots = tuple(range(self.num_slots, total_slots))
        self._free_slots: list[int] = list(reversed(range(self.num_slots)))
        self._in_use: set[int] = set()
        self._lock = threading.Lock()

        with torch.inference_mode(False):
            self.histories = {
                state_key: torch.zeros(
                    total_slots, length, channels, device=self.device, dtype=dtype
                )
                for state_key, channels, length in spec.conv_histories
                if length > 0
            }
            self.overlaps = {
                state_key: torch.zeros(
                    total_slots, length, channels, device=self.device, dtype=dtype
                )
                for state_key, channels, length in spec.transconv_overlaps
                if length > 0
            }
            ring_width = spec.num_key_value_heads * spec.head_dim
            self.keys = [
                torch.zeros(
                    total_slots * self.ring_frames,
                    ring_width,
                    device=self.device,
                    dtype=dtype,
                )
                for _ in range(spec.num_layers)
            ]
            self.values = [torch.zeros_like(ring) for ring in self.keys]
            self.frame_positions = torch.zeros(
                total_slots, device=self.device, dtype=torch.long
            )
            self._index_stager = DeviceIndexStager(
                self.device,
                initial_capacity=max(self.capture_slots, 64),
                dtype=torch.long,
            )

        self.bytes_per_slot = dtype.itemsize * (
            sum(pool[0].numel() for pool in self.histories.values())
            + sum(pool[0].numel() for pool in self.overlaps.values())
            + 2 * spec.num_layers * self.ring_frames * ring_width
        )

    def available_size(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def acquire(self) -> int | None:
        with self._lock:
            if not self._free_slots:
                return None
            slot = self._free_slots.pop()
            self._in_use.add(slot)
            return slot

    def release(self, slot: int) -> None:
        with self._lock:
            if slot not in self._in_use:
                return
            self._in_use.remove(slot)
            self._free_slots.append(slot)

    def stage_index(self, slots: list[int] | tuple[int, ...]) -> torch.Tensor:
        """Copy slot IDs to device using a reusable pinned staging buffer."""
        return self._index_stager.stage(slots)

    def zero_slots(self, slots: torch.Tensor) -> None:
        """Zero histories, overlaps, KV rings, and frame positions for given slots."""
        if slots.numel() == 0:
            return
        for pool in (*self.histories.values(), *self.overlaps.values()):
            pool.index_fill_(0, slots, 0)
        for ring in (*self.keys, *self.values):
            ring.view(self.total_slots, self.ring_frames, ring.shape[1]).index_fill_(
                0, slots, 0
            )
        self.frame_positions.index_fill_(0, slots, 0)

    def zero_scratch_slots(self) -> None:
        scratch = torch.tensor(
            self.scratch_slots, dtype=torch.long, device=self.device
        )
        self.zero_slots(scratch)


__all__ = ["CodecStatePool", "CodecStateSpec", "RingAddresses", "ring_addresses"]
