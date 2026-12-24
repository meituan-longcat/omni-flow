"""Engine-agnostic Ascend NPU causal 1-D depthwise conv operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

PAD_SLOT_ID = -1


def _normalize_activation(activation: bool | str | None) -> str | None:
    if isinstance(activation, bool):
        return "silu" if activation else None
    if activation is not None and activation not in ("silu", "swish"):
        raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")
    return activation


def _is_width_major(conv_state: torch.Tensor, dim: int, width: int) -> bool:
    return (
        conv_state.ndim == 3
        and conv_state.shape[1] == width - 1
        and conv_state.shape[2] == dim
    )


def _read_state_slot(
    conv_state: torch.Tensor, slot: int, width_major: bool
) -> torch.Tensor:
    row = conv_state[slot]
    return row.transpose(0, 1) if width_major else row


def _write_state_slot(
    conv_state: torch.Tensor,
    slot: int,
    new_state: torch.Tensor,
    width_major: bool,
) -> None:
    val = new_state.to(conv_state.dtype)
    if width_major:
        conv_state[slot].copy_(val.transpose(0, 1))
    else:
        conv_state[slot, :, -val.shape[-1] :].copy_(val)


def _ascend_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    cache_seqlens: torch.Tensor | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    intermediate_conv_window: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data: bool = False,
    *,
    parent_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    replay_payload=None,
) -> torch.Tensor:
    del cache_seqlens, validate_data, parent_indices, replay_payload
    act = _normalize_activation(activation)
    unsqueeze = x.dim() == 2
    x3 = x.unsqueeze(-1) if unsqueeze else x
    batch, dim, seqlen = x3.shape
    width = int(weight.shape[1])
    hist_len = width - 1
    width_major = _is_width_major(conv_state, dim, width)

    if out is None:
        out3 = x3.new_zeros(x3.shape)
    elif out.dim() == 2:
        out3 = out.unsqueeze(-1)
    else:
        out3 = out

    if batch == 0 or seqlen == 0:
        return out3.squeeze(-1) if unsqueeze else out3

    device = x3.device
    in_idx = (
        torch.arange(batch, dtype=torch.long, device=device)
        if conv_state_indices is None
        else conv_state_indices.to(dtype=torch.long, device=device)
    )
    valid = in_idx >= 0
    if pad_slot_id is not None:
        valid = valid & (in_idx != int(pad_slot_id))
    safe_in = torch.where(valid, in_idx, torch.zeros_like(in_idx))

    if hist_len > 0:
        gathered = conv_state.index_select(0, safe_in)
        hist = (
            gathered.transpose(1, 2).contiguous()
            if width_major
            else gathered[:, :, -hist_len:].contiguous()
        )
    else:
        hist = x3.new_empty((batch, dim, 0))

    window = torch.cat([hist, x3.contiguous()], dim=-1)
    w_conv = weight.float().unsqueeze(1)
    b_conv = bias.float() if bias is not None else None
    y = F.conv1d(window.float(), w_conv, bias=b_conv, groups=dim)
    if act is not None:
        y = F.silu(y)
    out3.copy_(torch.where(valid[:, None, None], y.to(out3.dtype), out3))

    def _scatter_states(dst_slots: torch.Tensor, values_bdh: torch.Tensor) -> None:
        vals = values_bdh.to(conv_state.dtype)
        if width_major:
            conv_state.index_copy_(0, dst_slots, vals.transpose(1, 2).contiguous())
        else:
            conv_state[:, :, -hist_len:].index_copy_(0, dst_slots, vals.contiguous())

    if hist_len > 0:
        step_windows = None
        if intermediate_conv_window is not None:
            step_windows = (
                window.unfold(-1, hist_len, 1)[:, :, 1 : 1 + seqlen, :]
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            intermediate_conv_window.copy_(
                torch.where(
                    valid[:, None, None, None],
                    step_windows.to(intermediate_conv_window.dtype),
                    intermediate_conv_window,
                )
            )
        if output_state_indices is not None:
            out_idx = output_state_indices.to(dtype=torch.long, device=device)
            if out_idx.ndim == 2:
                if step_windows is None:
                    step_windows = (
                        window.unfold(-1, hist_len, 1)[:, :, 1 : 1 + seqlen, :]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                dst_mask = valid[:, None].expand_as(out_idx) & (out_idx >= 0)
                if pad_slot_id is not None:
                    dst_mask = dst_mask & (out_idx != int(pad_slot_id))
                sel = torch.nonzero(dst_mask.reshape(-1), as_tuple=False).reshape(-1)
                _scatter_states(
                    out_idx.reshape(-1).index_select(0, sel),
                    step_windows.reshape(batch * seqlen, dim, hist_len).index_select(0, sel),
                )
            else:
                dst_mask = valid & (out_idx >= 0)
                if pad_slot_id is not None:
                    dst_mask = dst_mask & (out_idx != int(pad_slot_id))
                sel = torch.nonzero(dst_mask, as_tuple=False).reshape(-1)
                _scatter_states(
                    out_idx.index_select(0, sel),
                    window[:, :, -hist_len:].index_select(0, sel),
                )
        else:
            if num_accepted_tokens is None:
                next_states = window[:, :, -hist_len:]
            else:
                adv = num_accepted_tokens.to(dtype=torch.long, device=device).clamp(1, seqlen)
                offsets = torch.arange(hist_len, dtype=torch.long, device=device)[None, :]
                gather_idx = (adv[:, None] + offsets)[:, None, :].expand(batch, dim, hist_len)
                next_states = window.gather(-1, gather_idx)
            sel = torch.nonzero(valid, as_tuple=False).reshape(-1)
            _scatter_states(in_idx.index_select(0, sel), next_states.index_select(0, sel))
    return out3.squeeze(-1) if unsqueeze else out3


def _ascend_causal_conv1d_prefill_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    activation: bool | str | None,
    pad_slot_id: int,
) -> torch.Tensor:
    act = _normalize_activation(activation)
    dim, cu_seqlen = x.shape
    width = int(weight.shape[1])
    hist_len = width - 1
    width_major = _is_width_major(conv_states, dim, width)
    out = torch.empty((cu_seqlen, dim), dtype=x.dtype, device=x.device).T
    if cu_seqlen == 0:
        return out

    qsl = [int(v) for v in query_start_loc.tolist()]
    batch = len(qsl) - 1
    slots = (
        list(range(batch))
        if cache_indices is None
        else [int(v) for v in cache_indices.tolist()]
    )
    init_flags = (
        [False] * batch
        if has_initial_state is None
        else [bool(v) for v in has_initial_state.tolist()]
    )
    w_conv = weight.float().unsqueeze(1)
    b_conv = bias.float() if bias is not None else None

    for seq_idx in range(batch):
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        if end <= start:
            continue
        slot = slots[seq_idx]
        valid_slot = slot >= 0 and (pad_slot_id is None or slot != pad_slot_id)
        if valid_slot and init_flags[seq_idx] and hist_len > 0:
            state_row = _read_state_slot(conv_states, slot, width_major)
            hist = state_row[:, -hist_len:].contiguous()
        else:
            hist = x.new_zeros((dim, hist_len))
        x_seq = x[:, start:end].contiguous()
        window = torch.cat([hist, x_seq], dim=-1)
        y_seq = F.conv1d(
            window.float().unsqueeze(0), w_conv, bias=b_conv, groups=dim
        ).squeeze(0)
        if act is not None:
            y_seq = F.silu(y_seq)
        out[:, start:end].copy_(y_seq.to(out.dtype))
        if valid_slot and hist_len > 0:
            _write_state_slot(conv_states, slot, window[:, -hist_len:], width_major)
    return out


def _ascend_causal_conv1d_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: bool | str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data: bool = False,
    *,
    prefill_metadata=None,
) -> torch.Tensor:
    del validate_data, prefill_metadata
    return _ascend_causal_conv1d_prefill_impl(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation,
        pad_slot_id,
    )


def _ascend_causal_conv1d_prefill_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: bool | str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    *,
    prefill_metadata=None,
    key_dim: int,
    l2norm_head_dim: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prefill_metadata
    out = _ascend_causal_conv1d_prefill_impl(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation,
        pad_slot_id,
    )
    rows = out.T.contiguous()
    q = rows[:, :key_dim].contiguous()
    k = rows[:, key_dim : 2 * key_dim].contiguous()
    v = rows[:, 2 * key_dim :].contiguous()
    if l2norm_head_dim is not None:
        q_h = q.float().unflatten(-1, (-1, l2norm_head_dim))
        q = F.normalize(q_h, p=2, dim=-1, eps=1e-6).flatten(-2).to(q.dtype)
        k_h = k.float().unflatten(-1, (-1, l2norm_head_dim))
        k = F.normalize(k_h, p=2, dim=-1, eps=1e-6).flatten(-2).to(k.dtype)
    return q, k, v
