# SPDX-License-Identifier: Apache-2.0
"""FA3 segment planning (zero-sync CPU spans) and ephemeral prefix KV cache."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Optional

import torch

from .varlen_kv_pack import (
    pack_varlen_extend_only_kv,
    pack_varlen_prefix_extend_kv,
)

EXTEND_BLOCK_SPANS_CPU_KEY = "extend_block_spans_cpu"


from omni_flow.compute_flow.defaults import DEFAULT_FA3_PREFIX_KV_CACHE_MAX_MB


def fa3_prefix_kv_cache_enabled() -> bool:
    raw = os.environ.get("OMNI_FLOW_FA3_PREFIX_KV_CACHE", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def fa3_prefix_kv_cache_max_bytes() -> int:
    raw = os.environ.get(
        "OMNI_FLOW_FA3_PREFIX_KV_CACHE_MAX_MB", str(DEFAULT_FA3_PREFIX_KV_CACHE_MAX_MB)
    ).strip()
    try:
        mb = int(raw)
    except ValueError:
        mb = DEFAULT_FA3_PREFIX_KV_CACHE_MAX_MB
    return max(0, mb) * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FA3SegmentSpec:
    """Packed query/key index ranges for one FA3 varlen call (causal or full)."""

    q_slice: Optional[tuple[int, int]]
    q_idx: Optional[torch.Tensor]
    k_slice: Optional[tuple[int, int]]
    k_idx: Optional[torch.Tensor]
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


def build_fa3_spans_from_cpu_metadata(
    spans_info: Any,
    q_lens_cpu: list[int],
    p_lens_cpu: list[int],
    block_ids_ptr: int,
) -> Optional[tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[int], list[int], int]]:
    """Build (full_q_spans, causal_q_spans, cu_q_all, cu_k_all, max_k_all) without GPU->CPU sync."""
    if not isinstance(spans_info, dict):
        return None
    total_q = sum(q_lens_cpu)
    if int(spans_info.get("total", -1)) != total_q:
        return None
    expected_ptr = spans_info.get("data_ptr")
    if expected_ptr is not None and int(expected_ptr) != int(block_ids_ptr):
        return None
    raw_spans = spans_info.get("spans")
    if raw_spans is None:
        return None

    normalized: list[tuple[int, int, int]] = []
    prev_end = 0
    for item in raw_spans:
        if len(item) != 3:
            return None
        start, end, bid = int(item[0]), int(item[1]), int(item[2])
        if not (0 <= prev_end <= start < end <= total_q) or bid < 0:
            return None
        if normalized and normalized[-1][1] == start and normalized[-1][2] == bid:
            prev_s, _prev_e, prev_bid = normalized[-1]
            normalized[-1] = (prev_s, end, prev_bid)
        else:
            normalized.append((start, end, bid))
        prev_end = end

    full_q_spans: list[tuple[int, int, int, int]] = []
    causal_q_spans: list[tuple[int, int, int, int]] = []
    cu_q_all = [0]
    cu_k_all = [0]
    q_off = 0
    k_off = 0
    max_k_all = 0
    span_idx = 0
    num_spans = len(normalized)
    for p_len, q_len in zip(p_lens_cpu, q_lens_cpu, strict=True):
        q_end_seq = q_off + q_len
        cu_q_all.append(cu_q_all[-1] + q_len)
        cu_k_all.append(cu_k_all[-1] + p_len + q_len)
        if p_len + q_len > max_k_all:
            max_k_all = p_len + q_len
        cursor = q_off
        seen_pos_blocks: set[int] = set()
        while span_idx < num_spans and normalized[span_idx][0] < q_end_seq:
            start, end, bid = normalized[span_idx]
            if start < q_off or end > q_end_seq or bid in seen_pos_blocks:
                return None
            seen_pos_blocks.add(bid)
            if cursor < start:
                causal_q_spans.append((cursor, start, k_off, k_off + p_len + (start - q_off)))
            full_q_spans.append((start, end, k_off, k_off + p_len + (end - q_off)))
            cursor = end
            span_idx += 1
        if cursor < q_end_seq:
            causal_q_spans.append((cursor, q_end_seq, k_off, k_off + p_len + q_len))
        q_off = q_end_seq
        k_off += p_len + q_len
    if span_idx != num_spans:
        return None
    return full_q_spans, causal_q_spans, cu_q_all, cu_k_all, max_k_all


def build_fa3_spans_from_block_ids(
    block_ids: torch.Tensor,
    q_lens_cpu: list[int],
    p_lens_cpu: list[int],
) -> Optional[tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[int], list[int], int]]:
    """Scan block_ids on CPU into disjoint full/causal segments for FA3 varlen."""
    b_cpu = block_ids.detach().cpu()
    full_q_spans: list[tuple[int, int, int, int]] = []
    causal_q_spans: list[tuple[int, int, int, int]] = []
    cu_q_all = [0]
    cu_k_all = [0]
    q_off = 0
    k_off = 0
    max_k_all = 0
    for p_len, q_len in zip(p_lens_cpu, q_lens_cpu, strict=True):
        cu_q_all.append(cu_q_all[-1] + q_len)
        cu_k_all.append(cu_k_all[-1] + p_len + q_len)
        if p_len + q_len > max_k_all:
            max_k_all = p_len + q_len
        seg = b_cpu[q_off : q_off + q_len]
        if q_len > 0:
            if q_len == 1:
                boundaries = [0, 1]
            else:
                diffs = torch.nonzero(seg[1:] != seg[:-1], as_tuple=False).reshape(-1).tolist()
                boundaries = [0] + [diff + 1 for diff in diffs] + [q_len]
            seen_pos_blocks: set[int] = set()
            for r0, r1 in zip(boundaries[:-1], boundaries[1:]):
                bid = int(seg[r0].item())
                if bid >= 0:
                    if bid in seen_pos_blocks:
                        return None
                    seen_pos_blocks.add(bid)
                    full_q_spans.append((q_off + r0, q_off + r1, k_off, k_off + p_len + r1))
                else:
                    causal_q_spans.append((q_off + r0, q_off + r1, k_off, k_off + p_len + r1))
        q_off += q_len
        k_off += p_len + q_len
    return full_q_spans, causal_q_spans, cu_q_all, cu_k_all, max_k_all


def build_fa3_spans_from_route_mask(
    route_mask: torch.Tensor,
    q_lens_cpu: list[int],
    p_lens_cpu: list[int],
) -> Optional[tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[int], list[int], int]]:
    """Scan route_mask on CPU; valid for FA3 split when each sequence has <= 1 contiguous True block."""
    r_cpu = route_mask.detach().to(dtype=torch.bool, device="cpu")
    full_q_spans: list[tuple[int, int, int, int]] = []
    causal_q_spans: list[tuple[int, int, int, int]] = []
    cu_q_all = [0]
    cu_k_all = [0]
    q_off = 0
    k_off = 0
    max_k_all = 0
    for p_len, q_len in zip(p_lens_cpu, q_lens_cpu, strict=True):
        cu_q_all.append(cu_q_all[-1] + q_len)
        cu_k_all.append(cu_k_all[-1] + p_len + q_len)
        if p_len + q_len > max_k_all:
            max_k_all = p_len + q_len
        seg = r_cpu[q_off : q_off + q_len]
        if q_len > 0:
            if q_len == 1:
                boundaries = [0, 1]
            else:
                diffs = torch.nonzero(seg[1:] != seg[:-1], as_tuple=False).reshape(-1).tolist()
                boundaries = [0] + [diff + 1 for diff in diffs] + [q_len]
            true_runs = 0
            for r0, r1 in zip(boundaries[:-1], boundaries[1:]):
                if bool(seg[r0].item()):
                    true_runs += 1
                    if true_runs > 1:
                        # Multiple disjoint routed runs attend to each other; cannot split into 1 full span.
                        return None
                    full_q_spans.append((q_off + r0, q_off + r1, k_off, k_off + p_len + r1))
                else:
                    causal_q_spans.append((q_off + r0, q_off + r1, k_off, k_off + p_len + r1))
        q_off += q_len
        k_off += p_len + q_len
    return full_q_spans, causal_q_spans, cu_q_all, cu_k_all, max_k_all


def pack_fa3_segment_spec(
    spans: list[tuple[int, int, int, int]],
    device: torch.device | str,
) -> Optional[FA3SegmentSpec]:
    """Pack a list of (qs, qe, ks, ke) spans into contiguous slices or index tensors."""
    if not spans:
        return None
    q_idx_parts: list[torch.Tensor] = []
    k_idx_parts: list[torch.Tensor] = []
    cu_q_s = [0]
    cu_k_s = [0]
    max_q = 0
    max_k = 0
    q_contiguous = True
    k_contiguous = True
    prev_qe = spans[0][0]
    prev_ke = spans[0][2]
    for qs, qe, ks, ke in spans:
        ql = qe - qs
        kl = ke - ks
        if qs != prev_qe:
            q_contiguous = False
        if ks != prev_ke:
            k_contiguous = False
        prev_qe = qe
        prev_ke = ke
        q_idx_parts.append(torch.arange(qs, qe, dtype=torch.int64))
        k_idx_parts.append(torch.arange(ks, ke, dtype=torch.int64))
        cu_q_s.append(cu_q_s[-1] + ql)
        cu_k_s.append(cu_k_s[-1] + kl)
        if ql > max_q:
            max_q = ql
        if kl > max_k:
            max_k = kl
    q_slice = (spans[0][0], spans[-1][1]) if q_contiguous else None
    k_slice = (spans[0][2], spans[-1][3]) if k_contiguous else None
    q_idx = None if q_slice is not None else torch.cat(q_idx_parts).to(device=device, non_blocking=True)
    k_idx = None if k_slice is not None else torch.cat(k_idx_parts).to(device=device, non_blocking=True)
    return FA3SegmentSpec(
        q_slice=q_slice,
        q_idx=q_idx,
        k_slice=k_slice,
        k_idx=k_idx,
        cu_seqlens_q=torch.tensor(cu_q_s, dtype=torch.int32, device=device),
        cu_seqlens_k=torch.tensor(cu_k_s, dtype=torch.int32, device=device),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
    )


class PrefixKVCache:
    """Ephemeral per-layer varlen prefix+extend KV cache for iterative skip-KV-write steps.

    Invalidated automatically whenever any KV write or req_to_token update occurs,
    and explicitly cleared at the end of fused denoising segments to guarantee zero
    VRAM leaks or stale reads across requests.
    """

    def __init__(self) -> None:
        self._cache_key: Optional[tuple] = None
        self._layers: dict[int, tuple[torch.Tensor, torch.Tensor, tuple]] = {}
        self._bytes: int = 0
        self.kv_write_epoch: int = 0
        self.req_to_token_epoch: int = 0

    def clear(self) -> None:
        self._cache_key = None
        if self._layers:
            self._layers.clear()
        self._bytes = 0

    def notify_kv_write(self) -> None:
        self.kv_write_epoch += 1
        if self._layers:
            self.clear()

    def notify_req_to_token_updated(self) -> None:
        self.req_to_token_epoch += 1
        if self._layers:
            self.clear()

    def prepare_key(self, cache_key: Optional[tuple]) -> None:
        if self._layers and (cache_key is None or cache_key != self._cache_key):
            self.clear()

    def get_or_pack(
        self,
        *,
        layer_id: int,
        cache_key: Optional[tuple],
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        k_3d: torch.Tensor,
        v_3d: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_indptr: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        total_k: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cache_key is not None and fa3_prefix_kv_cache_enabled():
            if self._cache_key != cache_key:
                self.clear()
                self._cache_key = cache_key
            layer_sig = (
                int(k_buf.data_ptr()),
                int(v_buf.data_ptr()),
                int(k_3d.shape[1]),
                int(k_3d.shape[2]),
                k_3d.dtype,
                k_3d.device,
            )
            cached = self._layers.get(layer_id)
            if cached is not None and cached[2] == layer_sig:
                k_out, v_out, _ = cached
                return pack_varlen_extend_only_kv(
                    k_3d,
                    v_3d,
                    k_out,
                    v_out,
                    cu_seqlens_q,
                    kv_indptr,
                    cu_seqlens_k,
                    max_seqlen_q,
                )
            if cached is not None:
                old_k, old_v, _ = self._layers.pop(layer_id)
                old_bytes = int(old_k.numel() * old_k.element_size()) + int(
                    old_v.numel() * old_v.element_size()
                )
                self._bytes = max(0, self._bytes - old_bytes)
            from omni_flow.compute_flow.utils.device import is_current_stream_capturing
            is_capturing = is_current_stream_capturing(k_3d.device)
            layer_bytes = 2 * int(total_k) * int(k_3d.shape[1]) * int(k_3d.shape[2]) * int(k_3d.element_size())
            max_bytes = fa3_prefix_kv_cache_max_bytes()
            if not is_capturing and max_bytes > 0 and (self._bytes + layer_bytes) <= max_bytes:
                k_out, v_out = pack_varlen_prefix_extend_kv(
                    k_buf,
                    v_buf,
                    k_3d,
                    v_3d,
                    kv_indices,
                    cu_seqlens_q,
                    kv_indptr,
                    cu_seqlens_k,
                    total_k,
                    max_seqlen_k,
                )
                self._layers[layer_id] = (k_out, v_out, layer_sig)
                self._bytes += layer_bytes
                return k_out, v_out
        return pack_varlen_prefix_extend_kv(
            k_buf,
            v_buf,
            k_3d,
            v_3d,
            kv_indices,
            cu_seqlens_q,
            kv_indptr,
            cu_seqlens_k,
            total_k,
            max_seqlen_k,
        )


__all__ = (
    "EXTEND_BLOCK_SPANS_CPU_KEY",
    "FA3SegmentSpec",
    "PrefixKVCache",
    "build_fa3_spans_from_block_ids",
    "build_fa3_spans_from_cpu_metadata",
    "build_fa3_spans_from_route_mask",
    "fa3_prefix_kv_cache_enabled",
    "fa3_prefix_kv_cache_max_bytes",
    "pack_fa3_segment_spec",
)
