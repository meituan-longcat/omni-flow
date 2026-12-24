"""Triton kernels and channels-last convolution helpers for Qwen3-Omni Code2Wav."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.ops.audio.snake_beta import (
    SnakeBetaCoefficients,
    SnakeBetaParameters,
    fused_bias_snake_beta,
    run_fused_snake_beta,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False

CHANNEL_BLOCK = 64
NO_PAD_SLOT = -1
VECTOR_BYTES = 16
THREADS_PER_PROGRAM = 256


def channels_last_strides(weight: torch.Tensor) -> torch.Tensor:
    """Return a (C_out, C_in, k) weight tensor with channels-last memory strides."""
    return weight.transpose(1, 2).contiguous().transpose(1, 2)


def channels_last_weight(
    conv: torch.nn.Conv1d | torch.nn.ConvTranspose1d,
) -> torch.Tensor:
    return channels_last_strides(conv.weight.data)


def channels_last_conv1d(
    hidden_states: torch.Tensor,
    conv: torch.nn.Conv1d,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    length: int,
) -> torch.Tensor:
    """Conv1d over (B, L_padded, C_in) returning (B, length, C_out) via channels-last cuDNN."""
    dilation = conv.dilation[0]
    stride = conv.stride[0]
    assert stride == 1 or (dilation == 1 and conv.groups == 1)
    if stride > 1:
        batch_size, padded_length, channels = hidden_states.shape
        assert padded_length % stride == 0
        phases = hidden_states.view(
            batch_size, padded_length // stride, stride * channels
        )
        output = F.conv2d(
            phases.transpose(1, 2).unsqueeze(2),
            weight.unsqueeze(2),
            bias,
            groups=conv.groups,
        )
        return output.squeeze(2).transpose(1, 2)[:, :length].contiguous()
    if dilation == 1:
        output = F.conv2d(
            hidden_states.transpose(1, 2).unsqueeze(2),
            weight.unsqueeze(2),
            bias,
            groups=conv.groups,
        )
        return output.squeeze(2).transpose(1, 2)
    batch_size, _, channels = hidden_states.shape
    output = F.conv2d(
        hidden_states.view(batch_size, -1, dilation, channels).permute(0, 3, 1, 2),
        weight.unsqueeze(3),
        bias,
        groups=conv.groups,
    )
    return (
        output.permute(0, 2, 3, 1)
        .reshape(batch_size, -1, output.shape[1])[:, :length]
        .contiguous()
    )


def channels_last_conv_transpose1d(
    hidden_states: torch.Tensor,
    conv: torch.nn.ConvTranspose1d,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """ConvTranspose1d over (B, L, C_in) returning (B, L_out, C_out)."""
    return (
        F.conv_transpose2d(
            hidden_states.transpose(1, 2).unsqueeze(2),
            weight.unsqueeze(2),
            bias,
            stride=(1, conv.stride[0]),
            padding=(0, conv.padding[0]),
            output_padding=(0, conv.output_padding[0]),
            groups=conv.groups,
            dilation=(1, conv.dilation[0]),
        )
        .squeeze(2)
        .transpose(1, 2)
    )


if HAS_TRITON:


    @triton.jit
    def ring_step_rows_kernel(
        start_position_ptr,
        slot_index_ptr,
        frame_positions_ptr,
        write_row_ptr,
        page_table_ptr,
        window_length_ptr,
        fresh_frames,
        ring_frames,
        retained_frames,
        FRESH_BLOCK: tl.constexpr,
        RING_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        start_position = tl.load(start_position_ptr + row).to(tl.int64)
        slot_row = tl.load(slot_index_ptr + row).to(tl.int64) * ring_frames
        fresh = tl.arange(0, FRESH_BLOCK)
        is_fresh = fresh < fresh_frames
        abs_pos = start_position + fresh
        tl.store(
            frame_positions_ptr + row * fresh_frames + fresh,
            abs_pos,
            mask=is_fresh,
        )
        tl.store(
            write_row_ptr + row * fresh_frames + fresh,
            slot_row + abs_pos % ring_frames,
            mask=is_fresh,
        )
        window_start = tl.maximum(start_position - retained_frames, 0)
        ring_idx = tl.arange(0, RING_BLOCK)
        tl.store(
            page_table_ptr + row * ring_frames + ring_idx,
            (slot_row + (window_start + ring_idx) % ring_frames).to(tl.int32),
            mask=ring_idx < ring_frames,
        )
        tl.store(
            window_length_ptr + row,
            (start_position - window_start + fresh_frames).to(tl.int32),
        )

    @triton.jit
    def history_exchange_kernel(
        padded_ptr,
        history_pool_ptr,
        slot_index_ptr,
        history_samples,
        new_samples,
        tail_samples,
        channels,
        padded_row_stride,
        padded_sample_stride,
        padded_channel_stride,
        pool_slot_stride,
        pool_sample_stride,
        pool_channel_stride,
        pad_slot,
        IS_COLD: tl.constexpr,
        IS_SHIFT: tl.constexpr,
        HISTORY_BLOCK: tl.constexpr,
        TAIL_BLOCK: tl.constexpr,
        CHANNEL_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        channel = tl.program_id(1) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
        channel_mask = channel < channels
        slot = tl.load(slot_index_ptr + row).to(tl.int64)
        sample = tl.arange(0, HISTORY_BLOCK)
        history_mask = (sample < history_samples)[:, None] & channel_mask[None, :]
        pool_mask = history_mask & (slot != pad_slot)
        padded_base = (
            padded_ptr
            + row * padded_row_stride
            + channel[None, :] * padded_channel_stride
        )
        pool_base = (
            history_pool_ptr
            + slot * pool_slot_stride
            + channel[None, :] * pool_channel_stride
        )
        source = sample + new_samples
        from_new = (source >= history_samples)[:, None] & history_mask
        newest = tl.load(
            padded_base + source[:, None] * padded_sample_stride,
            mask=from_new,
            other=0,
        )
        if IS_COLD:
            old = tl.zeros(
                [HISTORY_BLOCK, CHANNEL_BLOCK], dtype=padded_ptr.dtype.element_ty
            )
            new_history = newest
        else:
            old = tl.load(
                pool_base + sample[:, None] * pool_sample_stride,
                mask=pool_mask,
                other=0,
            )
            if IS_SHIFT:
                kept = tl.load(
                    pool_base + source[:, None] * pool_sample_stride,
                    mask=pool_mask & (source < history_samples)[:, None],
                    other=0,
                )
                new_history = tl.where(from_new, newest, kept)
                tl.debug_barrier()
            else:
                new_history = newest
        tl.store(
            padded_base + sample[:, None] * padded_sample_stride,
            old,
            mask=history_mask,
        )
        tl.store(
            pool_base + sample[:, None] * pool_sample_stride,
            new_history,
            mask=pool_mask,
        )
        tail = tl.arange(0, TAIL_BLOCK)
        tl.store(
            padded_base
            + (history_samples + new_samples + tail)[:, None] * padded_sample_stride,
            tl.zeros([TAIL_BLOCK, CHANNEL_BLOCK], dtype=padded_ptr.dtype.element_ty),
            mask=(tail < tail_samples)[:, None] & channel_mask[None, :],
        )

    @triton.jit
    def overlap_exchange_kernel(
        output_ptr,
        overlap_pool_ptr,
        slot_index_ptr,
        overlap_samples,
        emitted_samples,
        channels,
        output_row_stride,
        output_sample_stride,
        output_channel_stride,
        pool_slot_stride,
        pool_sample_stride,
        pool_channel_stride,
        pad_slot,
        IS_COLD: tl.constexpr,
        OVERLAP_BLOCK: tl.constexpr,
        CHANNEL_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        channel = tl.program_id(1) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
        channel_mask = channel < channels
        slot = tl.load(slot_index_ptr + row).to(tl.int64)
        sample = tl.arange(0, OVERLAP_BLOCK)
        mask = (sample < overlap_samples)[:, None] & channel_mask[None, :]
        pool_mask = mask & (slot != pad_slot)
        output_base = (
            output_ptr
            + row * output_row_stride
            + channel[None, :] * output_channel_stride
        )
        pool_base = (
            overlap_pool_ptr
            + slot * pool_slot_stride
            + channel[None, :] * pool_channel_stride
        )
        tail = tl.load(
            output_base + (emitted_samples + sample)[:, None] * output_sample_stride,
            mask=mask,
            other=0,
        )
        if not IS_COLD:
            previous = tl.load(
                pool_base + sample[:, None] * pool_sample_stride,
                mask=pool_mask,
                other=0,
            )
            head = tl.load(
                output_base + sample[:, None] * output_sample_stride,
                mask=mask,
                other=0,
            )
            tl.store(
                output_base + sample[:, None] * output_sample_stride,
                (head.to(tl.float32) + previous.to(tl.float32)).to(head.dtype),
                mask=mask,
            )
        tl.store(
            pool_base + sample[:, None] * pool_sample_stride,
            tail,
            mask=pool_mask,
        )

    @triton.jit(do_not_specialize=["length"])
    def clamped_single_output_conv_kernel(
        padded_ptr,
        padded_batch_stride,
        weight_ptr,
        weight_channel_stride,
        weight_tap_stride,
        bias_ptr,
        out_ptr,
        length,
        CHANNELS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK_POSITIONS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
    ):
        batch = tl.program_id(1).to(tl.int64)
        positions = tl.program_id(0) * BLOCK_POSITIONS + tl.arange(0, BLOCK_POSITIONS)
        channels = tl.arange(0, BLOCK_CHANNELS)
        is_position = positions < length
        padded_row = padded_ptr + batch * padded_batch_stride
        products = tl.zeros((BLOCK_POSITIONS, BLOCK_CHANNELS), dtype=tl.float32)
        for tap in tl.static_range(TAPS):
            for channel_start in tl.static_range(0, CHANNELS, BLOCK_CHANNELS):
                values = tl.load(
                    padded_row
                    + (positions + tap)[:, None] * CHANNELS
                    + (channel_start + channels)[None, :],
                    mask=is_position[:, None],
                    other=0,
                ).to(tl.float32)
                weights = tl.load(
                    weight_ptr
                    + (channel_start + channels) * weight_channel_stride
                    + tap * weight_tap_stride
                ).to(tl.float32)
                products += values * weights[None, :]
        summed = tl.sum(products, axis=1) + tl.load(bias_ptr).to(tl.float32)
        clamped = tl.clamp(summed, -1.0, 1.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(
            out_ptr + batch * length + positions,
            clamped.to(out_ptr.dtype.element_ty),
            mask=is_position,
        )



def ring_step_addresses(
    slot_index: torch.Tensor,
    start_positions: torch.Tensor,
    new_frames: int,
    ring_frames: int,
    retained_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (frame_positions, write_rows, window_rows_i32, window_lengths_i32) in one kernel."""
    batch_size = int(start_positions.shape[0])
    if HAS_TRITON and slot_index.is_cuda:
        frame_positions = start_positions.new_empty(batch_size * new_frames)
        write_rows = start_positions.new_empty(batch_size * new_frames)
        page_table = start_positions.new_empty(
            batch_size, ring_frames, dtype=torch.int32
        )
        window_lengths = start_positions.new_empty(batch_size, dtype=torch.int32)
        ring_step_rows_kernel[(batch_size,)](
            start_positions,
            slot_index,
            frame_positions,
            write_rows,
            page_table,
            window_lengths,
            new_frames,
            ring_frames,
            retained_frames,
            FRESH_BLOCK=triton.next_power_of_2(max(new_frames, 1)),
            RING_BLOCK=triton.next_power_of_2(max(ring_frames, 1)),
        )
        return frame_positions, write_rows, page_table, window_lengths
    device = slot_index.device
    frame_offsets = torch.arange(new_frames, device=device, dtype=torch.long)
    frame_positions = start_positions[:, None] + frame_offsets
    slot_rows = slot_index[:, None] * ring_frames
    window_starts = (start_positions - retained_frames).clamp(min=0)
    window_positions = window_starts[:, None] + torch.arange(
        ring_frames, device=device, dtype=torch.long
    )
    return (
        frame_positions.reshape(-1),
        (slot_rows + frame_positions % ring_frames).reshape(-1),
        (slot_rows + window_positions % ring_frames).to(torch.int32),
        (start_positions - window_starts + new_frames).to(torch.int32),
    )


def history_exchange(
    padded: torch.Tensor,
    history_pool: torch.Tensor,
    slot_index: torch.Tensor,
    new_samples: int,
    is_cold: bool,
    pad_slot: int = NO_PAD_SLOT,
) -> None:
    """In-place causal conv history fill & pool update for (B, hist + new + tail, C)."""
    rows, padded_samples, channels = padded.shape
    history_samples = int(history_pool.shape[1])
    tail_samples = padded_samples - history_samples - new_samples
    if HAS_TRITON and padded.is_cuda:
        history_exchange_kernel[(rows, triton.cdiv(channels, CHANNEL_BLOCK))](
            padded,
            history_pool,
            slot_index,
            history_samples,
            new_samples,
            tail_samples,
            channels,
            *padded.stride(),
            *history_pool.stride(),
            pad_slot,
            IS_COLD=is_cold,
            IS_SHIFT=new_samples < history_samples,
            HISTORY_BLOCK=triton.next_power_of_2(max(history_samples, 1)),
            TAIL_BLOCK=triton.next_power_of_2(max(tail_samples, 1)),
            CHANNEL_BLOCK=CHANNEL_BLOCK,
            num_warps=4,
        )
        return
    valid_mask = slot_index != pad_slot
    if is_cold:
        padded[:, :history_samples].zero_()
    else:
        gathered = history_pool[slot_index.clamp(min=0)]
        padded[:, :history_samples] = torch.where(
            valid_mask[:, None, None], gathered, torch.zeros_like(gathered)
        )
    if tail_samples > 0:
        padded[:, history_samples + new_samples :].zero_()
    updated = padded[:, new_samples : new_samples + history_samples].clone()
    if valid_mask.all():
        history_pool[slot_index] = updated
    elif valid_mask.any():
        history_pool[slot_index[valid_mask]] = updated[valid_mask]


def overlap_exchange(
    output: torch.Tensor,
    overlap_pool: torch.Tensor,
    slot_index: torch.Tensor,
    emitted_samples: int,
    is_cold: bool,
    pad_slot: int = NO_PAD_SLOT,
) -> None:
    """In-place transposed-conv overlap add & tail save for (B, emitted + overlap, C)."""
    rows, _, channels = output.shape
    overlap_samples = int(overlap_pool.shape[1])
    if HAS_TRITON and output.is_cuda:
        overlap_exchange_kernel[(rows, triton.cdiv(channels, CHANNEL_BLOCK))](
            output,
            overlap_pool,
            slot_index,
            overlap_samples,
            emitted_samples,
            channels,
            *output.stride(),
            *overlap_pool.stride(),
            pad_slot,
            IS_COLD=is_cold,
            OVERLAP_BLOCK=triton.next_power_of_2(max(overlap_samples, 1)),
            CHANNEL_BLOCK=CHANNEL_BLOCK,
            num_warps=4,
        )
        return
    valid_mask = slot_index != pad_slot
    tail = output[:, emitted_samples : emitted_samples + overlap_samples].clone()
    if not is_cold:
        prev = overlap_pool[slot_index.clamp(min=0)]
        prev = torch.where(valid_mask[:, None, None], prev, torch.zeros_like(prev))
        output[:, :overlap_samples] = (
            output[:, :overlap_samples].float() + prev.float()
        ).to(output.dtype)
    if valid_mask.all():
        overlap_pool[slot_index] = tail
    elif valid_mask.any():
        overlap_pool[slot_index[valid_mask]] = tail[valid_mask]


def clamped_single_output_conv(
    padded: torch.Tensor, conv: torch.nn.Conv1d, length: int
) -> torch.Tensor:
    """Stride-1 undilated conv from (B, length + k - 1, C) to clamped (B, 1, length)."""
    batch_size, padded_length, channels = padded.shape
    taps = conv.kernel_size[0]
    assert (
        conv.out_channels == 1
        and conv.stride == (1,)
        and conv.dilation == (1,)
        and conv.groups == 1
    )
    assert padded_length == length + taps - 1
    if (
        HAS_TRITON
        and padded.is_cuda
        and padded.stride(2) == 1
        and padded.stride(1) == channels
    ):
        output = padded.new_empty(batch_size, 1, length)
        block_channels = channels & -channels
        block_positions = (
            THREADS_PER_PROGRAM
            * (VECTOR_BYTES // padded.element_size())
            // block_channels
        )
        clamped_single_output_conv_kernel[
            (triton.cdiv(length, block_positions), batch_size)
        ](
            padded,
            padded.stride(0),
            conv.weight,
            conv.weight.stride(1),
            conv.weight.stride(2),
            conv.bias,
            output,
            length,
            CHANNELS=channels,
            TAPS=taps,
            BLOCK_POSITIONS=block_positions,
            BLOCK_CHANNELS=block_channels,
            num_warps=THREADS_PER_PROGRAM // 32,
        )
        return output
    out = channels_last_conv1d(padded, conv, conv.weight, conv.bias, length)
    return out.transpose(1, 2).clamp(min=-1.0, max=1.0)


__all__ = [
    "HAS_TRITON",
    "NO_PAD_SLOT",
    "SnakeBetaCoefficients",
    "SnakeBetaParameters",
    "channels_last_conv1d",
    "channels_last_conv_transpose1d",
    "channels_last_strides",
    "channels_last_weight",
    "clamped_single_output_conv",
    "fused_bias_snake_beta",
    "history_exchange",
    "overlap_exchange",
    "ring_step_addresses",
    "run_fused_snake_beta",
]
