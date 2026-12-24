"""Engine-agnostic Ascend NPU Gated Delta Net (GDN) operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.defaults import NPU_GDN_CHUNK_SIZE as _CHUNK_SIZE


@dataclass(frozen=True)
class GdnPrefillOutput:
    out: torch.Tensor
    final_state: torch.Tensor | None
    h: torch.Tensor | None = None


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def _expand_heads(x: torch.Tensor, num_v_heads: int, head_dim_axis: int) -> torch.Tensor:
    num_heads = x.shape[head_dim_axis]
    if num_heads == num_v_heads:
        return x
    repeat = num_v_heads // num_heads
    return x.repeat_interleave(repeat, dim=head_dim_axis)


def _invert_unit_lower_tri(strict_lower: torch.Tensor) -> torch.Tensor:
    """Compute (I + strict_lower)^(-1) via recursive block Schur complement.

    Avoids Neumann/repeated-squaring intermediate blowup (C(63, 31) ~ 9e17 in
    float32) by solving small diagonal blocks (<= 8) with exact forward
    substitution and combining blocks with A_10 = -A_11 @ L_10 @ A_00.
    """
    size = strict_lower.shape[-1]
    if size <= 1:
        return torch.ones_like(strict_lower)
    if size <= 8:
        eye = torch.eye(size, dtype=strict_lower.dtype, device=strict_lower.device)
        inv = eye.expand_as(strict_lower).clone()
        for row_idx in range(1, size):
            row = strict_lower[..., row_idx, :row_idx]
            inv[..., row_idx, :row_idx] = -torch.matmul(
                row.unsqueeze(-2), inv[..., :row_idx, :row_idx]
            ).squeeze(-2)
        return inv
    mid = size // 2
    a00 = _invert_unit_lower_tri(strict_lower[..., :mid, :mid])
    a11 = _invert_unit_lower_tri(strict_lower[..., mid:, mid:])
    l10 = strict_lower[..., mid:, :mid]
    a10 = -torch.matmul(torch.matmul(a11, l10), a00)
    zeros = torch.zeros(
        (*strict_lower.shape[:-2], mid, size - mid),
        dtype=strict_lower.dtype,
        device=strict_lower.device,
    )
    return torch.cat(
        [torch.cat([a00, zeros], dim=-1), torch.cat([a10, a11], dim=-1)], dim=-2
    )


def _chunked_gdn_sequence(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    g_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    state_kv: torch.Tensor,
    scale: float,
    checkpoint_every: int = 0,
    checkpoint_out: torch.Tensor | None = None,
    checkpoint_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact chunked WY GDN over one sequence.

    Inputs are float32:
      q_seq: [HV, L, K], k_seq: [HV, L, K], v_seq: [HV, L, V],
      g_seq: [HV, L], beta_seq: [HV, L], state_kv: [HV, K, V].
    Returns (out [HV, L, V], final_state_kv [HV, K, V]).
    """
    seq_len = q_seq.shape[1]
    out = torch.empty_like(v_seq)
    state = state_kv
    ckpt_idx = checkpoint_start
    chunk_size = _CHUNK_SIZE
    if checkpoint_every > 0 and checkpoint_every < chunk_size:
        chunk_size = checkpoint_every

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start
        q_c = q_seq[:, start:end, :]
        k_c = k_seq[:, start:end, :]
        v_c = v_seq[:, start:end, :]
        g_c = g_seq[:, start:end]
        beta_c = beta_seq[:, start:end]

        g_cum = g_c.cumsum(dim=-1)
        diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        tril_mask = torch.ones((c_len, c_len), dtype=torch.bool, device=q_c.device).tril()
        strict_mask = tril_mask.tril(diagonal=-1)
        decay_tril = torch.exp(diff.masked_fill(~tril_mask, 0.0)) * tril_mask.to(diff.dtype)
        decay_strict = decay_tril * strict_mask.to(diff.dtype)

        k_beta = k_c * beta_c.unsqueeze(-1)
        kk = torch.matmul(k_beta, k_c.transpose(-1, -2))
        inv = _invert_unit_lower_tri(decay_strict * kk)

        exp_g = torch.exp(g_cum)
        w_mat = torch.matmul(inv, k_beta * exp_g.unsqueeze(-1))
        u_mat = torch.matmul(inv, v_c * beta_c.unsqueeze(-1))
        v_new = u_mat - torch.matmul(w_mat, state)

        o_inter = torch.matmul(q_c * exp_g.unsqueeze(-1), state)
        attn = decay_tril * torch.matmul(q_c, k_c.transpose(-1, -2))
        out[:, start:end, :] = (o_inter + torch.matmul(attn, v_new)) * scale

        g_end = g_cum[:, -1]
        k_decay = k_c * torch.exp(g_end.unsqueeze(-1) - g_cum).unsqueeze(-1)
        state = state * torch.exp(g_end)[:, None, None] + torch.matmul(
            k_decay.transpose(-1, -2), v_new
        )
        if (
            checkpoint_out is not None
            and checkpoint_every > 0
            and end % checkpoint_every == 0
        ):
            checkpoint_out[ckpt_idx].copy_(state.transpose(-1, -2).to(checkpoint_out.dtype))
            ckpt_idx += 1
    return out, state


def _ascend_gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
    initial_state: Any,
    cu_seqlens: torch.Tensor,
    qk_l2norm: bool = False,
    output_final_state: bool = True,
    output_h: bool = False,
    state_checkpoints: Any = None,
) -> GdnPrefillOutput:
    if output_h:
        raise NotImplementedError("Ascend gdn_chunk_prefill does not emit output_h")
    is_4d = q.ndim == 4
    q3 = q.squeeze(0) if is_4d else q
    k3 = k.squeeze(0) if is_4d else k
    v3 = v.squeeze(0) if is_4d else v
    g2 = g.squeeze(0) if g.ndim == 3 else g
    b2 = beta.squeeze(0) if beta.ndim == 3 else beta

    total_tokens, num_q_heads, head_dim = q3.shape
    num_v_heads, head_v_dim = v3.shape[1], v3.shape[2]
    effective_scale = (head_dim ** -0.5) if scale is None else float(scale)

    q_f = _expand_heads(q3.float(), num_v_heads, 1)
    k_f = _expand_heads(k3.float(), num_v_heads, 1)
    if qk_l2norm:
        q_f = _l2_normalize(q_f)
        k_f = _l2_normalize(k_f)
    v_f = v3.float()
    g_f = g2.float()
    beta_f = b2.float()

    qsl = [int(x) for x in cu_seqlens.tolist()]
    num_seqs = len(qsl) - 1
    out3 = torch.empty((total_tokens, num_v_heads, head_v_dim), dtype=q.dtype, device=q.device)

    indexed = (
        not isinstance(initial_state, torch.Tensor)
        and hasattr(initial_state, "pool")
        and hasattr(initial_state, "read_indices")
        and hasattr(initial_state, "write_indices")
    )
    if indexed:
        pool = initial_state.pool
        read_ids = [int(x) for x in initial_state.read_indices.tolist()]
        write_ids = [int(x) for x in initial_state.write_indices.tolist()]
        final_state: torch.Tensor | None = pool
    else:
        final_state = (
            torch.empty(
                (num_seqs, num_v_heads, head_v_dim, head_dim),
                dtype=initial_state.dtype,
                device=initial_state.device,
            )
            if output_final_state
            else None
        )

    ckpt_every = 0
    ckpt_buf = None
    ckpt_starts = None
    if state_checkpoints is not None:
        ckpt_every = int(state_checkpoints.every_n_tokens)
        ckpt_buf = state_checkpoints.states
        ckpt_starts = [int(x) for x in state_checkpoints.cu_starts.tolist()]

    for seq_idx in range(num_seqs):
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        if indexed:
            r_slot = read_ids[seq_idx]
            w_slot = write_ids[seq_idx]
            if start == end and r_slot < 0 and w_slot < 0:
                continue
            if r_slot >= 0:
                h0 = pool[r_slot].float().transpose(-1, -2).contiguous()
            else:
                h0 = torch.zeros(
                    (num_v_heads, head_dim, head_v_dim),
                    dtype=torch.float32,
                    device=q.device,
                )
        else:
            h0 = initial_state[seq_idx].float().transpose(-1, -2).contiguous()

        if end > start:
            o_seq, h_end = _chunked_gdn_sequence(
                q_f[start:end].transpose(0, 1).contiguous(),
                k_f[start:end].transpose(0, 1).contiguous(),
                v_f[start:end].transpose(0, 1).contiguous(),
                g_f[start:end].transpose(0, 1).contiguous(),
                beta_f[start:end].transpose(0, 1).contiguous(),
                h0,
                effective_scale,
                checkpoint_every=ckpt_every,
                checkpoint_out=ckpt_buf,
                checkpoint_start=0 if ckpt_starts is None else ckpt_starts[seq_idx],
            )
            out3[start:end].copy_(o_seq.transpose(0, 1).to(out3.dtype))
        else:
            h_end = h0

        if indexed:
            if w_slot >= 0:
                pool[w_slot].copy_(h_end.transpose(-1, -2).to(pool.dtype))
        elif final_state is not None:
            final_state[seq_idx].copy_(h_end.transpose(-1, -2).to(final_state.dtype))

    out = out3.unsqueeze(0) if is_4d else out3
    return GdnPrefillOutput(
        out=out,
        final_state=final_state,
        h=None,
    )


def _ascend_gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: float | None = None,
    output_state_indices: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    batch, steps, num_q_heads, head_dim = q.shape
    num_v_heads, head_v_dim = v.shape[2], v.shape[3]
    effective_scale = (head_dim ** -0.5) if scale is None else float(scale)
    out = torch.zeros((batch, steps, num_v_heads, head_v_dim), dtype=q.dtype, device=q.device)
    if batch == 0:
        return out

    q_f = _expand_heads(q.float(), num_v_heads, 2)
    k_f = _expand_heads(k.float(), num_v_heads, 2)
    if use_qk_l2norm:
        q_f = _l2_normalize(q_f)
        k_f = _l2_normalize(k_f)
    q_f = q_f * effective_scale
    v_f = v.float()
    g_f = -torch.exp(A_log.float())[None, None, :] * F.softplus(
        a.float() + dt_bias.float()[None, None, :]
    )
    beta_f = torch.sigmoid(b.float())

    device = q.device
    in_idx = initial_state_indices.to(dtype=torch.long, device=device)
    valid = in_idx >= 0
    safe_in = torch.where(valid, in_idx, torch.zeros_like(in_idx))
    state = initial_state.index_select(0, safe_in).float()

    for step_idx in range(steps):
        decay = torch.exp(g_f[:, step_idx])[:, :, None, None]
        state = state * decay
        k_step = k_f[:, step_idx]
        v_step = v_f[:, step_idx]
        q_step = q_f[:, step_idx]
        beta_step = beta_f[:, step_idx][:, :, None]
        k_proj = torch.matmul(state, k_step.unsqueeze(-1)).squeeze(-1)
        delta = (v_step - k_proj) * beta_step
        state = state + delta.unsqueeze(-1) * k_step.unsqueeze(-2)
        o_step = torch.matmul(state, q_step.unsqueeze(-1)).squeeze(-1)
        out[:, step_idx] = torch.where(
            valid[:, None, None], o_step.to(out.dtype), out[:, step_idx]
        )

    out_idx = (
        in_idx
        if output_state_indices is None
        else output_state_indices.to(dtype=torch.long, device=device)
    )
    write_valid = valid & (out_idx >= 0)
    sel = torch.nonzero(write_valid, as_tuple=False).reshape(-1)
    initial_state.index_copy_(
        0,
        out_idx.index_select(0, sel),
        state.index_select(0, sel).to(initial_state.dtype),
    )
    return out
