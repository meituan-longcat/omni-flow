"""Engine-agnostic Ascend NPU QSA indexer and sparse attention operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.defaults import NPU_QSA_SPARSE_ATTN_ROW_CHUNK as _SPARSE_ATTN_ROW_CHUNK


def _ascend_qsa_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int | None,
    enable_pdl: bool,
) -> torch.Tensor:
    del queries_per_request, enable_pdl
    rows = int(query.shape[0])
    num_blocks = int(page_table.shape[1]) * int(page_size)
    logits = torch.full(
        (rows, num_blocks), float("-inf"), dtype=torch.float32, device=query.device
    )
    if rows == 0 or num_blocks == 0:
        return logits

    reqs = [int(v) for v in request_indices.tolist()]
    comp = [int(v) for v in complete_blocks.tolist()]
    k_flat = key_cache.squeeze(1)
    pt_long = page_table.to(torch.long)

    row_idx = 0
    while row_idx < rows:
        req = reqs[row_idx]
        end_idx = row_idx + 1
        max_blocks = min(comp[row_idx], num_blocks)
        while end_idx < rows and reqs[end_idx] == req:
            max_blocks = max(max_blocks, min(comp[end_idx], num_blocks))
            end_idx += 1
        if max_blocks > 0:
            block_ids = torch.arange(max_blocks, dtype=torch.long, device=query.device)
            pages = pt_long[req, block_ids // page_size]
            slots = pages * page_size + (block_ids % page_size)
            keys = k_flat.index_select(0, slots).float()
            q_group = query[row_idx:end_idx].float()
            dots = torch.matmul(q_group, keys.transpose(0, 1))
            scores = F.relu(dots).sum(dim=1)
            logits[row_idx:end_idx, :max_blocks] = scores
        row_idx = end_idx
    return logits


def _ascend_qsa_block_topk_select(
    logits: torch.Tensor,
    topk: int,
    *,
    lengths: torch.Tensor,
    enable_pdl: bool,
) -> torch.Tensor:
    del enable_pdl
    rows, cols = logits.shape
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    if rows == 0 or cols == 0:
        return out
    col_ids = torch.arange(cols, dtype=torch.long, device=logits.device).unsqueeze(0)
    valid = col_ids < lengths.to(torch.long).unsqueeze(1)
    masked = logits.float().masked_fill(~valid, float("-inf"))
    k_eff = min(topk, cols)
    _, indices = torch.topk(masked, k=k_eff, dim=-1, largest=True, sorted=False)
    valid_sel = indices < lengths.to(torch.long).unsqueeze(1)
    out[:, :k_eff] = torch.where(valid_sel, indices.to(torch.int32), out[:, :k_eff])
    return out


def _ascend_qsa_block_topk_stream(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    enable_pdl: bool,
) -> torch.Tensor:
    del max_partial_bytes
    logits = _ascend_qsa_block_scores(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        queries_per_request=queries_per_request,
        enable_pdl=enable_pdl,
    )
    return _ascend_qsa_block_topk_select(
        logits,
        block_topk,
        lengths=complete_blocks,
        enable_pdl=enable_pdl,
    )


def _ascend_qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int | None,
    metadata_capacity_rows: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
) -> torch.Tensor:
    del max_seqlen_q, metadata_capacity_rows
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = int(k_cache.shape[1])
    value_dim = int(v_cache.shape[2])
    out = torch.zeros((num_tokens, num_q_heads, value_dim), dtype=q.dtype, device=q.device)
    if num_tokens == 0 or selected_slots.shape[1] == 0:
        return out

    group_size = num_q_heads // num_kv_heads
    k_mult = 1.0 if k_scale is None else float(k_scale)
    v_mult = 1.0 if v_scale is None else float(v_scale)
    eff_scale = float(scale) * k_mult

    for start in range(0, num_tokens, _SPARSE_ATTN_ROW_CHUNK):
        end = min(start + _SPARSE_ATTN_ROW_CHUNK, num_tokens)
        slots_chunk = selected_slots[start:end].to(torch.long)
        valid = slots_chunk > 0
        safe_slots = torch.where(valid, slots_chunk, torch.ones_like(slots_chunk))
        flat_slots = safe_slots.reshape(-1)
        c_rows, budget = slots_chunk.shape

        k_sel = k_cache.index_select(0, flat_slots).view(
            c_rows, budget, num_kv_heads, head_dim
        ).float()
        v_sel = v_cache.index_select(0, flat_slots).view(
            c_rows, budget, num_kv_heads, value_dim
        ).float()
        q_chunk = q[start:end].view(
            c_rows, num_kv_heads, group_size, head_dim
        ).float()

        # [c_rows, kv_heads, group_size, budget]
        k_t = k_sel.permute(0, 2, 3, 1)
        k_t = torch.where(valid[:, None, None, :], k_t, torch.zeros_like(k_t))
        scores = torch.matmul(q_chunk, k_t) * eff_scale
        mask = valid[:, None, None, :]
        has_any = valid.any(dim=-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(has_any[:, None, None, None], probs, torch.zeros_like(probs))

        v_p = v_sel.permute(0, 2, 1, 3)
        v_p = torch.where(valid[:, None, :, None], v_p, torch.zeros_like(v_p))
        ctx = torch.matmul(probs, v_p) * v_mult
        out[start:end].copy_(ctx.reshape(c_rows, num_q_heads, value_dim).to(out.dtype))
    return out
