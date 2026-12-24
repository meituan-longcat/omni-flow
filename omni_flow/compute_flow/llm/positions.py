"""Device-side position construction for model input adapters."""
from collections.abc import Sequence
from typing import Any

import torch

from omni_flow.compute_flow.ops.transfer import PinnedTransferRing


def write_position_rows_(
    destination: torch.Tensor,
    bases: Sequence[int],
    *,
    start: int,
    row_offset: int,
    length: int,
) -> None:
    """Write ``bases[axis] + start + row`` without a host tensor transfer.

    Bases are host integer metadata; destination owns the output lifetime and
    stream. CPU and accelerator backends use the same tensor operations. This
    neither synchronizes the stream nor creates a request/device-value cache.
    """
    if destination.ndim != 2 or destination.shape[1] != len(bases):
        raise ValueError("position destination must match the base axis count")
    if destination.dtype not in (torch.int32, torch.int64):
        raise ValueError("position destination must use an integer dtype")
    if row_offset < 0 or length < 0 or row_offset + length > destination.shape[0]:
        raise ValueError("position rows exceed the destination")
    if length == 0:
        return
    rows = destination[row_offset:row_offset + length]
    for axis, base in enumerate(bases):
        first = int(base) + int(start)
        column = rows[:, axis]
        if length == 1:
            column.fill_(first)
        else:
            torch.arange(first, first + length, out=column)


def write_batch_decode_position_rows_(
    owner: Any,
    destination: torch.Tensor,
    reqs: Sequence[Any],
    seq_lens: Sequence[int],
    *,
    base_key: str,
    axes: int = 3,
) -> bool:
    """Vectorized batched decode position fill using a shared pinned H2D ring.

    Writes ``[base[axis] + (seq_len - 1 - prefill_len) for axis in range(axes)]``
    into ``destination[:len(reqs)]`` in one async H2D copy instead of issuing
    ``axes * B`` per-row fill kernels. Returns ``False`` if any request lacks a
    valid base or negative decode offset so callers fall back to per-row hooks.
    """
    if (
        not isinstance(destination, torch.Tensor)
        or destination.ndim != 2
        or destination.shape[1] != axes
        or not reqs
    ):
        return False
    batch_size = len(reqs)
    if batch_size != len(seq_lens) or batch_size > destination.shape[0]:
        return False
    rows: list[list[int]] = []
    for req, seq_len in zip(reqs, seq_lens):
        raw = getattr(req, "input_extra_infos", None)
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        info = raw.get("omni_flow") if isinstance(raw, dict) else None
        if not isinstance(info, dict):
            return False
        prefill_len = int(info.get("prefill_len", 0) or 0)
        raw_base = info.get(base_key)
        if isinstance(raw_base, torch.Tensor):
            raw_base = raw_base.reshape(-1).tolist()
        if not isinstance(raw_base, (list, tuple)) or len(raw_base) != axes:
            return False
        generated_offset = int(seq_len) - 1 - prefill_len
        if generated_offset < 0:
            return False
        rows.append([int(raw_base[axis]) + generated_offset for axis in range(axes)])
    host_rows = torch.tensor(rows, dtype=destination.dtype)
    from omni_flow.compute_flow.utils.device import get_device_backend
    if destination.device.type == "cpu" or not get_device_backend(destination.device).supports_pinned_memory():
        destination[:batch_size].copy_(host_rows)
        return True
    cache_attr = "_omni_batch_pos_pin_rings"
    rings = getattr(owner, cache_attr, None)
    if rings is None:
        rings = {}
        setattr(owner, cache_attr, rings)
    ring_key = (destination.dtype, axes)
    ring = rings.get(ring_key)
    if ring is None:
        ring = PinnedTransferRing(
            dtype=destination.dtype,
            slots=8,
            initial_capacity=max(64, batch_size) * axes,
            pinned=True,
        )
        rings[ring_key] = ring
    total_elems = batch_size * axes
    backend = get_device_backend(destination.device)
    with ring.lease(total_elems) as slot:
        view = slot.buffer[:total_elems].view(batch_size, axes)
        view.copy_(host_rows)
        destination[:batch_size].copy_(view, non_blocking=True)
        stream = backend.current_stream(destination.device)
        if stream is not None:
            slot.record_stream(stream, device=destination.device)
    return True
