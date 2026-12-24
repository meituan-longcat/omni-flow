"""Engine-agnostic Ascend NPU QSA indexer and cache operators."""

from __future__ import annotations

import torch


def _select_rope_positions(
    pos_axes: torch.Tensor,
    half: int,
    sections: tuple[int, ...] | None,
    interleaved: bool,
) -> torch.Tensor:
    """Resolve per-half-dim RoPE position indices from [..., 3] axes."""
    device = pos_axes.device
    if sections is None:
        return pos_axes[..., 0].unsqueeze(-1).expand(*pos_axes.shape[:-1], half)
    half_offsets = torch.arange(half, dtype=torch.long, device=device)
    if interleaved:
        s1, s2 = int(sections[1]), int(sections[2])
        axis = torch.zeros_like(half_offsets)
        axis = torch.where((half_offsets % 3 == 1) & (half_offsets < 3 * s1), torch.ones_like(axis), axis)
        axis = torch.where((half_offsets % 3 == 2) & (half_offsets < 3 * s2), torch.full_like(axis, 2), axis)
    else:
        s0, s1 = int(sections[0]), int(sections[1])
        axis = torch.where(
            half_offsets < s0,
            torch.zeros_like(half_offsets),
            torch.where(half_offsets < s0 + s1, torch.ones_like(half_offsets), torch.full_like(half_offsets, 2)),
        )
    return pos_axes.to(torch.long).index_select(-1, axis)


def _apply_neox_rope(
    x_f: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    pos_axes: torch.Tensor,
    sections: tuple[int, ...] | None,
    interleaved: bool,
) -> torch.Tensor:
    rotary_dim = int(cos_sin_cache.shape[-1])
    half = rotary_dim // 2
    sel_pos = _select_rope_positions(pos_axes, half, sections, interleaved)
    dim_idx = torch.arange(half, dtype=torch.long, device=x_f.device)
    cos = cos_sin_cache[sel_pos, dim_idx].float()
    sin = cos_sin_cache[sel_pos, half + dim_idx].float()
    while cos.ndim < x_f.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    first = x_f[..., :half]
    second = x_f[..., half:rotary_dim]
    rot_first = first * cos - second * sin
    rot_second = second * cos + first * sin
    if rotary_dim == x_f.shape[-1]:
        return torch.cat([rot_first, rot_second], dim=-1)
    return torch.cat([rot_first, rot_second, x_f[..., rotary_dim:]], dim=-1)


def _ascend_qsa_prepare_metadata(
    seq_lens: torch.Tensor,
    query_lengths: torch.Tensor | int,
    total_tokens: int,
    qsa_page_table: torch.Tensor,
    qsa_page_size: int,
    recent_page_table: torch.Tensor,
    recent_page_size: int,
    compress_ratio: int,
    *,
    enable_pdl: bool,
    draft_logical_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del enable_pdl
    device = seq_lens.device
    batch = int(seq_lens.shape[0])
    if draft_logical_positions is not None:
        draft_logical_positions.fill_(-9223372036854775808)
    if total_tokens == 0 or batch == 0:
        return (
            torch.empty((total_tokens,), dtype=torch.int64, device=device),
            torch.empty((total_tokens,), dtype=torch.int32, device=device),
            torch.empty((total_tokens,), dtype=torch.int64, device=device),
            torch.empty((total_tokens,), dtype=torch.int64, device=device),
            torch.empty((total_tokens,), dtype=torch.int32, device=device),
        )

    if isinstance(query_lengths, int):
        qlens = torch.full((batch,), int(query_lengths), dtype=torch.long, device=device)
    else:
        qlens = query_lengths[:batch].to(dtype=torch.long, device=device)
    qlens = qlens.clamp_min(0)
    requests = torch.repeat_interleave(
        torch.arange(batch, dtype=torch.int32, device=device), qlens
    )
    req_long = requests.to(torch.long)
    num_emitted = int(requests.shape[0])
    if num_emitted == 0:
        positions = torch.empty((0,), dtype=torch.int64, device=device)
    else:
        starts = torch.cumsum(qlens, dim=0) - qlens
        tok_offsets = (
            torch.arange(num_emitted, dtype=torch.long, device=device)
            - starts.index_select(0, req_long)
        )
        bases = seq_lens[:batch].to(dtype=torch.long, device=device) - qlens
        positions = (bases.index_select(0, req_long) + tok_offsets).to(torch.int64)
    complete_blocks = (positions.add(1).clamp_min(0) // compress_ratio).to(torch.int32)

    valid = positions >= 0
    safe_pos = positions.clamp_min(0)

    qsa_cols = (safe_pos // qsa_page_size).clamp_max(max(qsa_page_table.shape[1] - 1, 0))
    qsa_pages = qsa_page_table[req_long, qsa_cols].to(torch.int64)
    qsa_locs = torch.where(
        valid & (qsa_pages > 0),
        qsa_pages * qsa_page_size + (safe_pos % qsa_page_size),
        torch.zeros_like(positions),
    )

    rec_cols = (safe_pos // recent_page_size).clamp_max(max(recent_page_table.shape[1] - 1, 0))
    rec_pages = recent_page_table[req_long, rec_cols].to(torch.int64)
    recent_locs = torch.where(
        valid & (rec_pages > 0),
        rec_pages * recent_page_size + (safe_pos % recent_page_size),
        torch.zeros_like(positions),
    )
    return positions, requests, qsa_locs, recent_locs, complete_blocks


def _ascend_qsa_compress_and_store(
    token_k: torch.Tensor,
    logical_positions: torch.Tensor,
    request_indices: torch.Tensor,
    recent_locs: torch.Tensor,
    raw_cache: torch.Tensor,
    position_values: torch.Tensor,
    position_cache: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_epsilon: float,
    cos_sin_cache: torch.Tensor,
    qsa_locs: torch.Tensor,
    compressed_cache: torch.Tensor,
    recent_page_size: int,
    compress_ratio: int,
    compressed_token_page_size: int,
    *,
    sections: tuple[int, ...] | None = None,
    interleaved: bool = False,
    write_mask: torch.Tensor | None = None,
    draft_raw_cache: torch.Tensor | None = None,
    draft_logical_positions: torch.Tensor | None = None,
    draft_position_cache: torch.Tensor | None = None,
    enable_pdl: bool = False,
    query: torch.Tensor | None = None,
    query_norm_weight: torch.Tensor | None = None,
    query_norm_epsilon: float | None = None,
    num_query_heads: int | None = None,
    stage_verify_buffers=None,
    stage_draft: bool = False,
) -> torch.Tensor | None:
    del enable_pdl
    rows = int(logical_positions.shape[0])
    head_dim = int(token_k.shape[-1])
    query_output: torch.Tensor | None = None
    if query is not None:
        assert query_norm_weight is not None and query_norm_epsilon is not None and num_query_heads is not None
        if rows == 0:
            query_output = torch.empty(
                (0, int(num_query_heads), head_dim), dtype=query.dtype, device=query.device
            )
        else:
            q_f = query.view(rows, int(num_query_heads), head_dim).float()
            inv_rms = torch.rsqrt(q_f.square().mean(dim=-1, keepdim=True) + float(query_norm_epsilon))
            q_norm = q_f * inv_rms * query_norm_weight.float().view(1, 1, head_dim)
            q_rot = _apply_neox_rope(q_norm, cos_sin_cache, position_values, sections, interleaved)
            query_output = q_rot.to(query.dtype)

    if rows == 0:
        return query_output

    has_draft = (
        draft_raw_cache is not None
        and draft_logical_positions is not None
        and draft_position_cache is not None
    )
    boundary_mask = (
        ((logical_positions + 1) % compress_ratio == 0)
        & (qsa_locs > 0)
        & (recent_locs > 0)
    )
    if write_mask is not None:
        boundary_mask = boundary_mask & write_mask.bool()
    b_rows = torch.nonzero(boundary_mask, as_tuple=False).reshape(-1)
    if b_rows.numel() > 0:
        b_pos = logical_positions.index_select(0, b_rows).to(torch.long)
        b_req = request_indices.index_select(0, b_rows).to(torch.long)
        b_rec = recent_locs.index_select(0, b_rows).to(torch.long)
        b_qsa = qsa_locs.index_select(0, b_rows).to(torch.long)
        b_pages = b_rec // recent_page_size
        acc = torch.zeros(
            (b_rows.numel(), head_dim), dtype=torch.float32, device=token_k.device
        )
        req_all = request_indices.to(torch.long)
        pos_all = logical_positions.to(torch.long)
        for member in range(compress_ratio):
            offset = compress_ratio - 1 - member
            src = b_rows - offset
            expected = b_pos - offset
            safe_src = src.clamp_min(0)
            from_cur = (
                (src >= 0)
                & (req_all.index_select(0, safe_src) == b_req)
                & (pos_all.index_select(0, safe_src) == expected)
            )
            slot = expected % compress_ratio
            cur_vals = token_k.index_select(0, safe_src)[:, 0].float()
            cached_vals = raw_cache[b_pages, slot, 0].float()
            if has_draft:
                from_draft = (
                    (expected >= 0)
                    & (~from_cur)
                    & (draft_logical_positions[b_req, slot] == expected)
                )
                draft_vals = draft_raw_cache[b_req, slot, 0].float()
                vals = torch.where(
                    from_cur.unsqueeze(-1),
                    cur_vals,
                    torch.where(from_draft.unsqueeze(-1), draft_vals, cached_vals),
                )
            else:
                vals = torch.where(from_cur.unsqueeze(-1), cur_vals, cached_vals)
            acc = acc + vals
        pooled = acc / float(compress_ratio)
        inv_rms = torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + float(norm_epsilon))
        normed = pooled * inv_rms * norm_weight.float().unsqueeze(0)

        head_src = b_rows - (compress_ratio - 1)
        head_exp = b_pos - (compress_ratio - 1)
        safe_head_src = head_src.clamp_min(0)
        from_cur_head = (
            (head_src >= 0)
            & (req_all.index_select(0, safe_head_src) == b_req)
            & (pos_all.index_select(0, safe_head_src) == head_exp)
        )
        cur_hpos = position_values.index_select(0, safe_head_src)
        cached_hpos = position_cache.index_select(0, b_pages)
        if has_draft:
            head_slot = head_exp % compress_ratio
            from_draft_head = (
                (head_exp >= 0)
                & (~from_cur_head)
                & (draft_logical_positions[b_req, head_slot] == head_exp)
            )
            draft_hpos = draft_position_cache.index_select(0, b_req)
            head_pos = torch.where(
                from_cur_head.unsqueeze(-1),
                cur_hpos,
                torch.where(from_draft_head.unsqueeze(-1), draft_hpos, cached_hpos),
            )
        else:
            head_pos = torch.where(from_cur_head.unsqueeze(-1), cur_hpos, cached_hpos)
        rotated = _apply_neox_rope(normed, cos_sin_cache, head_pos, sections, interleaved)
        comp_pages = b_qsa // compressed_token_page_size
        comp_rows = (b_qsa % compressed_token_page_size) // compress_ratio
        compressed_cache[comp_pages, comp_rows, 0] = rotated.to(compressed_cache.dtype)

    if stage_verify_buffers is not None:
        staged_k, staged_positions, staged_logical, staged_recent = stage_verify_buffers
        count = int(staged_k.shape[0])
        start = rows - count
        staged_k.copy_(token_k[start:, 0].to(staged_k.dtype))
        staged_positions.copy_(position_values[start:, :3])
        staged_logical.copy_(logical_positions[start:])
        staged_recent.copy_(recent_locs[start:])
    elif stage_draft and has_draft:
        sel = torch.nonzero(recent_locs > 0, as_tuple=False).reshape(-1)
        s_req = request_indices.index_select(0, sel).to(torch.long)
        s_pos = logical_positions.index_select(0, sel).to(torch.long)
        s_slot = s_pos % compress_ratio
        draft_raw_cache[s_req, s_slot, 0] = token_k.index_select(0, sel)[:, 0].to(
            draft_raw_cache.dtype
        )
        draft_logical_positions[s_req, s_slot] = s_pos.to(draft_logical_positions.dtype)
        s0 = torch.nonzero(s_slot == 0, as_tuple=False).reshape(-1)
        draft_position_cache[:, :3].index_copy_(
            0,
            s_req.index_select(0, s0),
            position_values.index_select(0, sel.index_select(0, s0))[:, :3],
        )

    return query_output


def _ascend_qsa_recent_write(
    token_k: torch.Tensor,
    logical_positions: torch.Tensor,
    request_indices: torch.Tensor,
    recent_locs: torch.Tensor,
    position_values: torch.Tensor,
    raw_cache: torch.Tensor,
    position_cache: torch.Tensor,
    recent_page_size: int,
    compress_ratio: int,
    *,
    write_mask: torch.Tensor | None = None,
    request_limit: int | None = None,
    enable_pdl: bool = False,
) -> None:
    del enable_pdl
    rows = int(logical_positions.shape[0])
    if rows == 0:
        return
    valid = recent_locs > 0
    if write_mask is not None:
        valid = valid & write_mask.bool()
    if request_limit is not None:
        valid = valid & (request_indices < int(request_limit))
    if rows > compress_ratio:
        future_valid = valid[compress_ratio:]
        same_page = (
            recent_locs[compress_ratio:] // recent_page_size
            == recent_locs[:-compress_ratio] // recent_page_size
        )
        same_req = request_indices[compress_ratio:] == request_indices[:-compress_ratio]
        next_pos = (
            logical_positions[compress_ratio:]
            == logical_positions[:-compress_ratio] + compress_ratio
        )
        shadowed = future_valid & same_page & same_req & next_pos
        valid = valid.clone()
        valid[:-compress_ratio] = valid[:-compress_ratio] & (~shadowed)
    sel = torch.nonzero(valid, as_tuple=False).reshape(-1)
    if sel.numel() == 0:
        return
    sel_pages = (recent_locs.index_select(0, sel).to(torch.long)) // recent_page_size
    sel_pos = logical_positions.index_select(0, sel).to(torch.long)
    sel_slots = sel_pos % compress_ratio
    raw_cache[sel_pages, sel_slots, 0] = token_k.index_select(0, sel)[:, 0].to(raw_cache.dtype)
    s0 = torch.nonzero(sel_slots == 0, as_tuple=False).reshape(-1)
    position_cache[:, :3].index_copy_(
        0,
        sel_pages.index_select(0, s0),
        position_values.index_select(0, sel.index_select(0, s0))[:, :3],
    )


def _ascend_qsa_selected_slots(
    selected_blocks: torch.Tensor,
    complete_blocks: torch.Tensor,
    logical_positions: torch.Tensor,
    request_indices: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    compress_ratio: int,
    token_topk: int,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    del enable_pdl
    rows = int(selected_blocks.shape[0])
    width = token_topk + compress_ratio - 1
    device = selected_blocks.device
    out = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    if rows == 0:
        return out

    comp = complete_blocks.to(torch.long).unsqueeze(1)
    pos = logical_positions.to(torch.long).unsqueeze(1)
    req = request_indices.to(torch.long).unsqueeze(1)
    pt_max_col = max(int(page_table.shape[1]) - 1, 0)

    blocks_long = selected_blocks.to(torch.long)
    block_ok = (blocks_long >= 0) & (blocks_long < comp)
    members = torch.arange(compress_ratio, dtype=torch.long, device=device)
    expanded = (blocks_long.unsqueeze(-1) * compress_ratio + members.view(1, 1, -1)).reshape(rows, -1)
    expanded_ok = block_ok.unsqueeze(-1).expand(-1, -1, compress_ratio).reshape(rows, -1)
    take = min(token_topk, expanded.shape[1])
    tok_ids = expanded[:, :take]
    tok_valid = expanded_ok[:, :take] & (tok_ids >= 0) & (tok_ids <= pos)
    safe_tok = tok_ids.clamp_min(0)
    tok_cols = (safe_tok // page_size).clamp_max(pt_max_col)
    tok_pages = page_table[req, tok_cols].to(torch.long)
    tok_slots = torch.where(
        tok_valid & (tok_pages > 0),
        (tok_pages * page_size + (safe_tok % page_size)).to(torch.int32),
        torch.full((rows, take), -1, dtype=torch.int32, device=device),
    )
    out[:, :take] = tok_slots

    if compress_ratio > 1:
        suf_offsets = torch.arange(compress_ratio - 1, dtype=torch.long, device=device).unsqueeze(0)
        suf_tok = comp * compress_ratio + suf_offsets
        suf_valid = (suf_tok >= 0) & (suf_tok <= pos)
        safe_suf = suf_tok.clamp_min(0)
        suf_cols = (safe_suf // page_size).clamp_max(pt_max_col)
        suf_pages = page_table[req, suf_cols].to(torch.long)
        suf_slots = torch.where(
            suf_valid & (suf_pages > 0),
            (suf_pages * page_size + (safe_suf % page_size)).to(torch.int32),
            torch.full((rows, compress_ratio - 1), -1, dtype=torch.int32, device=device),
        )
        out[:, token_topk : token_topk + compress_ratio - 1] = suf_slots
    return out
