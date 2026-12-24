"""Shared page-slot to token/block-table projection for LLM serving backends.

Cross-engine requests from Omni Flow carry page-level ``slots`` only. This
module projects those admitted page grants into the numerical coordinates each
engine consumes:

- SGLang: vectorized token-level locations (``out_cache_loc``, prefix indices,
  and SWA ``full_to_swa_index_mapping`` updates), replacing per-token Python
  loops while preserving strict bounds/padding validation and atomic failure.
- TokenSpeed: page-level ``int32`` block tables without unnecessary per-token
  expansion.

No MM allocation, waiting, publication, or release occurs here.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Mapping, Sequence, Tuple

import torch


@dataclass(frozen=True)
class PageLayoutInterpreter:
    """Compute-Flow interpreter mapping Data Flow pure `L1Block(P)` pages to
    engine-local physical coordinates under dense (`dcp_stride == 1`) or
    per-page DCP/KVP ownership (`page_stripe = {stride: D, first: r}`,
    `logical_page_tokens == compute_page_tokens == P`).

    Each logical page `k` has canonical widened slot `c_k = s_k * D + (k % D)`
    where `s_k` is the local physical slot on rank `k % D`.
    """

    compute_page_tokens: int
    dcp_stride: int = 1
    dcp_first: int = 0
    interleave_size: int = 1

    def __post_init__(self) -> None:
        for name, value in (
            ("compute_page_tokens", self.compute_page_tokens),
            ("dcp_stride", self.dcp_stride),
            ("interleave_size", self.interleave_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"PageLayoutInterpreter.{name} must be a positive integer, got {value!r}")
        if isinstance(self.dcp_first, bool) or not isinstance(self.dcp_first, int) or not 0 <= self.dcp_first < self.dcp_stride:
            raise ValueError(f"PageLayoutInterpreter.dcp_first must be in [0, {self.dcp_stride}), got {self.dcp_first!r}")
        if self.dcp_stride > 1 and self.compute_page_tokens % self.interleave_size != 0:
            raise ValueError(
                f"compute_page_tokens ({self.compute_page_tokens}) must be divisible by "
                f"interleave_size ({self.interleave_size})"
            )

    @classmethod
    def from_layout(
        cls,
        *,
        compute_page_tokens: int,
        page_stripe: Mapping[str, Any] | None = None,
        dcp_stride: int | None = None,
        dcp_first: int | None = None,
        interleave_size: int | None = None,
    ) -> "PageLayoutInterpreter":
        """Resolve the interpreter from backend compute page geometry and
        Data Flow `page_stripe` (`{"stride": D, "first": r}` or `None` for dense)."""
        if page_stripe is not None:
            stride = int(page_stripe.get("stride", 1))
            first = int(page_stripe.get("first", 0))
            interleave = int(compute_page_tokens) if stride > 1 else 1
        else:
            stride = 1 if dcp_stride is None else int(dcp_stride)
            first = 0 if dcp_first is None else int(dcp_first)
            interleave = (
                int(compute_page_tokens)
                if (interleave_size is None and stride > 1)
                else (1 if interleave_size is None else int(interleave_size))
            )
        return cls(
            compute_page_tokens=int(compute_page_tokens),
            dcp_stride=stride,
            dcp_first=first,
            interleave_size=interleave,
        )

    @property
    def kind(self) -> str:
        if self.dcp_stride == 1:
            return "dense_page"
        return "striped_page"

    @property
    def logical_page_tokens(self) -> int:
        return self.compute_page_tokens

    @property
    def physical_rows_per_page(self) -> int:
        return self.compute_page_tokens

    def widened_index_capacity(self, num_pages: int, *, dummy_pages: int = 1) -> int:
        return (int(num_pages) + int(dummy_pages)) * self.compute_page_tokens * self.dcp_stride

    def physical_token_capacity(self, num_pages: int, *, dummy_pages: int = 1) -> int:
        return (int(num_pages) + int(dummy_pages)) * self.physical_rows_per_page

    def local_row_in_page(self, canonical_token: int) -> int | None:
        """Map a canonical token offset inside `[0, logical_page_tokens)` to this
        rank's physical row offset inside `[0, physical_rows_per_page)`,
        or `None` if owned by another DCP rank."""
        if not 0 <= canonical_token < self.logical_page_tokens:
            raise ValueError(f"canonical_token {canonical_token} outside [0, {self.logical_page_tokens})")
        if self.dcp_stride == 1:
            return canonical_token
        block = canonical_token // self.interleave_size
        if block % self.dcp_stride != self.dcp_first:
            return None
        return (block // self.dcp_stride) * self.interleave_size + (canonical_token % self.interleave_size)

    def canonical_token_in_page(self, physical_row: int) -> int:
        """Inverse of `local_row_in_page`."""
        limit = self.physical_rows_per_page
        if not 0 <= physical_row < limit:
            raise ValueError(f"physical_row {physical_row} outside [0, {limit})")
        if self.dcp_stride == 1:
            return physical_row
        block = physical_row // self.interleave_size
        return (block * self.dcp_stride + self.dcp_first) * self.interleave_size + (physical_row % self.interleave_size)

    def owns_page(self, page_index: int) -> bool:
        return self.dcp_stride <= 1 or (int(page_index) % self.dcp_stride) == self.dcp_first

    def encode_canonical_slot(self, local_slot: int) -> int:
        if self.dcp_stride <= 1:
            return int(local_slot)
        return int(local_slot) * self.dcp_stride + self.dcp_first

    def decode_local_slot(self, canonical_slot: int) -> int | None:
        if self.dcp_stride <= 1:
            return int(canonical_slot)
        if int(canonical_slot) % self.dcp_stride != self.dcp_first:
            return None
        return int(canonical_slot) // self.dcp_stride

    def virtual_blocks_for_slot(
        self,
        slot: int,
        *,
        one_based: bool = True,
        virtual_dcp: bool = False,
    ) -> Tuple[int, ...]:
        """Map one admitted canonical page slot (`c_k = s_k * D + r` when striped)
        to its engine block ID (`v_k = 1 + c_k - D` for 1-based TokenSpeed KVP)."""
        if isinstance(slot, bool) or not isinstance(slot, int) or slot < 1:
            raise ValueError(f"slot must be a positive integer, got {slot!r}")
        if virtual_dcp and self.dcp_stride > 1:
            if one_based:
                if slot < self.dcp_stride:
                    raise ValueError(f"striped canonical slot {slot} < dcp_stride {self.dcp_stride}")
                return (1 + slot - self.dcp_stride,)
            return (slot,)
        return (slot,) if one_based else (slot,)

    def page_stripe_dict(self) -> dict[str, int] | None:
        """Emit Data Flow `page_stripe` dict (or `None` for dense)."""
        if self.dcp_stride <= 1:
            return None
        return {"stride": self.dcp_stride, "first": self.dcp_first}


def validate_slot_offset(offset: Any) -> int:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("native slot token offset must be a nonnegative integer")
    return offset


def physical_slot_base(
    slot: Any,
    page_size: int,
    offset: int,
    reserved_tokens: int,
) -> int:
    """Validate an explicit page slot coordinate before projecting its page."""
    validate_slot_offset(offset)
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
        raise ValueError("native slot must be a nonnegative integer")
    base = slot * page_size + offset
    if base < reserved_tokens:
        raise ValueError("native slot references reserved padding")
    return base


class SlotProjector:
    """Engine-agnostic projector from page-level grants to engine coordinates.

    Owns only a small cached ``arange(page_size)`` offset tensor on its compute
    device; holds no MM grants, request state, or allocator authority.
    """

    def __init__(self, *, page_size: int, device: Any) -> None:
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError(f"SlotProjector requires a positive integer page_size, got {page_size!r}")
        self.page_size = page_size
        self.device = torch.device(device)
        self._offsets: torch.Tensor | None = None
        self._h2d_ring = None
        self._lock = threading.Lock()

    def _to_device_int64(self, values: Sequence[int]) -> torch.Tensor:
        from omni_flow.compute_flow.utils.device import get_device_backend
        if self.device.type == "cpu" or not get_device_backend(self.device).supports_pinned_memory():
            return torch.tensor(values, dtype=torch.int64, device=self.device)
        n = len(values)
        if n == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        ring = self._h2d_ring
        if ring is None:
            with self._lock:
                ring = self._h2d_ring
                if ring is None:
                    from omni_flow.compute_flow.ops.transfer import PinnedTransferRing

                    ring = PinnedTransferRing(
                        dtype=torch.int64, slots=4, initial_capacity=max(256, n), pinned=True
                    )
                    self._h2d_ring = ring
        src = torch.as_tensor(values, dtype=torch.int64)
        with ring.lease(n) as slot:
            host_view = slot.buffer[:n]
            host_view.copy_(src)
            gpu_tensor = host_view.to(device=self.device, non_blocking=True)
            slot.record_stream(device=self.device)
        return gpu_tensor

    def _page_offsets(self) -> torch.Tensor:
        offsets = self._offsets
        if offsets is None or offsets.device != self.device:
            with self._lock:
                offsets = self._offsets
                if offsets is None or offsets.device != self.device:
                    offsets = torch.arange(self.page_size, dtype=torch.int64, device=self.device)
                    self._offsets = offsets
        return offsets

    def expand_prefix_indices(
        self,
        slots: Sequence[int],
        prefix_len: int,
        *,
        offset: int = 0,
        reserved_tokens: int = 0,
        index_capacity: int | None = None,
    ) -> torch.Tensor:
        """Vectorized expansion of ``[0, prefix_len)`` page grants into token indices."""
        if isinstance(prefix_len, bool) or not isinstance(prefix_len, int) or prefix_len < 0:
            raise ValueError("external prefix requires a nonnegative integer length")
        validate_slot_offset(offset)
        if prefix_len == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        page_size = self.page_size
        page_count = (prefix_len + page_size - 1) // page_size
        if page_count > len(slots):
            raise ValueError("external prefix length exceeds supplied native slots")
        bases = [
            physical_slot_base(slot, page_size, offset, reserved_tokens)
            for slot in slots[:page_count]
        ]
        if index_capacity is not None:
            last_idx = page_count - 1
            last_len = prefix_len - last_idx * page_size
            for idx, base in enumerate(bases):
                span = last_len if idx == last_idx else page_size
                if base + span > index_capacity:
                    raise ValueError("external prefix lies outside physical pool")
        if page_size == 1:
            return self._to_device_int64(bases)
        pages = self._to_device_int64(bases)
        return (pages[:, None] + self._page_offsets()).reshape(-1)[:prefix_len]

    def expand_token_ranges(
        self,
        slot_tables: Sequence[Sequence[int]],
        starts: Sequence[int],
        ends: Sequence[int],
        offsets: Sequence[int],
        *,
        reserved_tokens: int,
        index_capacity: int,
    ) -> torch.Tensor:
        """Vectorized expansion of batched ``[start, end)`` ranges from page slots.

        Validates every page in the batch before creating device tensors.
        Complexity is O(total_pages) in Python rather than O(total_tokens).
        """
        page_size = self.page_size
        batch_len = len(slot_tables)
        if len(starts) != batch_len or len(ends) != batch_len or len(offsets) != batch_len:
            raise ValueError("slot projection inputs must have equal batch lengths")

        if batch_len == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)

        # Fast path for decode batches (every request appends <= 1 token) or
        # page_size == 1: single pass without intermediate page arrays.
        if page_size == 1 or (
            int(ends[0]) - int(starts[0]) <= 1
            and all(int(end) - int(start) <= 1 for start, end in zip(starts, ends))
        ):
            indices: list[int] = []
            append = indices.append
            for slots, raw_start, raw_end, raw_offset in zip(
                slot_tables, starts, ends, offsets, strict=True
            ):
                start = int(raw_start)
                end = int(raw_end)
                if start < 0 or end < start:
                    raise ValueError("invalid external token range")
                if (end + page_size - 1) // page_size > len(slots):
                    raise RuntimeError(
                        "native slot grant exhausted; async admission must extend it before compute"
                    )
                offset = (
                    raw_offset
                    if (type(raw_offset) is int and raw_offset >= 0)
                    else validate_slot_offset(raw_offset)
                )
                if start == end:
                    continue
                if page_size == 1:
                    for position in range(start, end):
                        base = physical_slot_base(slots[position], 1, offset, reserved_tokens)
                        if not reserved_tokens <= base < index_capacity:
                            raise ValueError(
                                "native slot references padding or lies outside physical pool"
                            )
                        append(base)
                else:
                    slot = slots[start // page_size]
                    if type(slot) is int and slot >= 0:
                        base = slot * page_size + offset
                        if base < reserved_tokens:
                            raise ValueError("native slot references reserved padding")
                    else:
                        base = physical_slot_base(slot, page_size, offset, reserved_tokens)
                    index = base + (start % page_size)
                    if not reserved_tokens <= index < index_capacity:
                        raise ValueError(
                            "native slot references padding or lies outside physical pool"
                        )
                    append(index)
            return self._to_device_int64(indices)

        # General extend path: validate at page granularity, expand once on tensor.
        page_bases: list[int] = []
        # (start_in_expanded_pages, end_in_expanded_pages) per non-empty row
        row_slices: list[Tuple[int, int]] = []
        all_aligned = True
        total_tokens = 0

        for slots, raw_start, raw_end, raw_offset in zip(
            slot_tables, starts, ends, offsets, strict=True
        ):
            start, end = int(raw_start), int(raw_end)
            if start < 0 or end < start:
                raise ValueError("invalid external token range")
            required = (end + page_size - 1) // page_size
            if required > len(slots):
                raise RuntimeError(
                    "native slot grant exhausted; async admission must extend it before compute"
                )
            offset = validate_slot_offset(raw_offset)
            if start == end:
                continue
            first_page = start // page_size
            last_page = (end - 1) // page_size
            head_rem = start - first_page * page_size
            tail_rem = end - last_page * page_size  # in 1..=page_size
            if head_rem != 0 or tail_rem != page_size:
                all_aligned = False
            base_cursor = len(page_bases) * page_size
            for page_idx in range(first_page, last_page + 1):
                base = physical_slot_base(slots[page_idx], page_size, offset, reserved_tokens)
                lo_rem = head_rem if page_idx == first_page else 0
                hi_rem = tail_rem if page_idx == last_page else page_size
                if base + lo_rem < reserved_tokens or base + hi_rem > index_capacity:
                    raise ValueError(
                        "native slot references padding or lies outside physical pool"
                    )
                page_bases.append(base)
            row_len = end - start
            row_slices.append((base_cursor + head_rem, base_cursor + head_rem + row_len))
            total_tokens += row_len

        if total_tokens == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)

        pages_tensor = self._to_device_int64(page_bases)
        expanded = (pages_tensor[:, None] + self._page_offsets()).reshape(-1)
        if all_aligned:
            return expanded
        if len(row_slices) == 1:
            lo, hi = row_slices[0]
            return expanded[lo:hi].contiguous()
        return torch.cat([expanded[lo:hi] for lo, hi in row_slices], dim=0)

    def expand_window_mapping(
        self,
        full_slot_tables: Sequence[Sequence[int]],
        window_slot_tables: Sequence[Sequence[int]],
        starts: Sequence[int],
        ends: Sequence[int],
        full_offsets: Sequence[int],
        *,
        window: int,
        reserved_tokens: int,
        full_physical_capacity: int,
        swa_physical_capacity: int,
        swa_page_size: int | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        """Vectorized expansion of SWA full->window token index mapping pairs.

        Supports decoupled Full storage pages (``self.page_size``) and finer
        SWA window pages (``swa_page_size``) when Full and SWA pools use
        distinct page sizes.

        Validates the complete batch atomically before allocating device tensors.
        """
        full_page = self.page_size
        win_page = full_page if swa_page_size is None else int(swa_page_size)
        if win_page <= 0 or full_page % win_page != 0:
            raise ValueError(
                f"full page_size ({full_page}) must be a positive multiple of swa_page_size ({win_page})"
            )
        ratio = full_page // win_page
        source_bases: list[int] = []
        target_bases: list[int] = []

        for full_slots, swa_slots, raw_start, raw_end, raw_offset in zip(
            full_slot_tables, window_slot_tables, starts, ends, full_offsets, strict=True
        ):
            start, end = int(raw_start), int(raw_end)
            if start < 0 or end < start:
                raise ValueError("invalid external token range")
            full_offset = validate_slot_offset(raw_offset)
            if any(
                isinstance(slot, bool)
                or not isinstance(slot, int)
                or slot < 0
                or (slot + 1) * win_page > swa_physical_capacity
                for slot in swa_slots
            ):
                raise ValueError("window grant lies outside the numerical physical pool")
            begin_page = max(0, start - window) // win_page
            end_page = (end + win_page - 1) // win_page
            if end_page <= begin_page:
                continue
            ring_len = len(swa_slots)
            if end_page - begin_page > ring_len:
                raise RuntimeError(
                    "native SWA grant cannot cover the scheduled window and forward"
                )
            required_full = (end_page + ratio - 1) // ratio
            if required_full > len(full_slots):
                raise RuntimeError(
                    "native slot grant exhausted; async admission must extend it before compute"
                )
            for position in range(begin_page, end_page):
                full_idx = position // ratio
                sub_idx = position % ratio
                full_base = (
                    physical_slot_base(
                        full_slots[full_idx], full_page, full_offset, reserved_tokens
                    )
                    + sub_idx * win_page
                )
                if full_base + win_page > full_physical_capacity:
                    raise ValueError("window prefix references an invalid full native slot")
                swa_slot = swa_slots[position % ring_len]
                source_bases.append(full_base)
                target_bases.append(swa_slot * win_page)

        if not source_bases:
            return None, None
        if win_page == 1:
            return (
                torch.tensor(source_bases, dtype=torch.int64, device=self.device),
                torch.tensor(target_bases, dtype=torch.int64, device=self.device),
            )
        offsets = (
            self._page_offsets()
            if win_page == full_page
            else torch.arange(win_page, dtype=torch.int64, device=self.device)
        )
        src_pages = torch.tensor(source_bases, dtype=torch.int64, device=self.device)
        dst_pages = torch.tensor(target_bases, dtype=torch.int64, device=self.device)
        return (
            (src_pages[:, None] + offsets).reshape(-1),
            (dst_pages[:, None] + offsets).reshape(-1),
        )

    def project_block_table(
        self,
        slot_tables: Sequence[Sequence[int]],
        *,
        max_blocks: int | None = None,
        padding_slot: int = 0,
        dtype: torch.dtype = torch.int32,
        min_valid_slot: int = 1,
        max_valid_slot: int | None = None,
        storage_to_compute_ratio: int = 1,
        one_based_expansion: bool = False,
        truncate_expanded: bool = False,
        block_offset: int = 0,
        canonical_dcp_stride: int = 1,
    ) -> torch.Tensor:
        """Project page-level grants directly into a 2D block table (TokenSpeed).

        Performs zero per-token expansion. When ``storage_to_compute_ratio > 1``
        (e.g. a 128-token logical page backed by two 64-token engine compute
        blocks), each logical ``slot`` deterministically expands into
        ``M = storage_to_compute_ratio`` contiguous engine block IDs:
        ``[1 + (slot - 1) * M, 1 + slot * M)`` when ``one_based_expansion=True``
        (TokenSpeed CacheArena with single null block 0), or ``[slot * M, slot * M + M)``
        otherwise. Each row is padded with ``padding_slot`` to ``max_blocks``.
        When ``truncate_expanded=True`` and ``max_blocks`` is narrower than the
        full slot expansion (e.g. a trailing partially-filled logical page),
        expansion stops cleanly at ``max_blocks`` compute sub-blocks instead of
        dropping the trailing logical slot.
        """
        if isinstance(storage_to_compute_ratio, bool) or not isinstance(storage_to_compute_ratio, int) or storage_to_compute_ratio <= 0:
            raise ValueError(f"storage_to_compute_ratio must be a positive integer, got {storage_to_compute_ratio!r}")
        if isinstance(block_offset, bool) or not isinstance(block_offset, int) or block_offset < 0:
            raise ValueError(f"block_offset must be a non-negative integer, got {block_offset!r}")
        if isinstance(canonical_dcp_stride, bool) or not isinstance(canonical_dcp_stride, int) or canonical_dcp_stride <= 0:
            raise ValueError(f"canonical_dcp_stride must be a positive integer, got {canonical_dcp_stride!r}")
        effective_min_slot = max(min_valid_slot, canonical_dcp_stride) if canonical_dcp_stride > 1 else min_valid_slot
        batch_size = len(slot_tables)
        ratio = storage_to_compute_ratio
        resolved_max = (
            max((len(row) * ratio for row in slot_tables), default=0)
            if max_blocks is None
            else int(max_blocks)
        )
        if resolved_max < 0:
            raise ValueError(f"max_blocks must be non-negative, got {resolved_max}")
        table = torch.full(
            (batch_size, resolved_max),
            int(padding_slot),
            dtype=dtype,
            device="cpu",
        )
        for row_idx, slots in enumerate(slot_tables):
            if not truncate_expanded and len(slots) * ratio > resolved_max:
                raise ValueError(
                    f"request row {row_idx} has {len(slots) * ratio} engine blocks, exceeding max_blocks={resolved_max}"
                )
            out_col = 0
            for col_idx, slot in enumerate(slots):
                if out_col >= resolved_max:
                    break
                if isinstance(slot, bool) or not isinstance(slot, int) or slot < effective_min_slot:
                    raise ValueError("native block table slot references padding or is invalid")
                if max_valid_slot is not None and slot > max_valid_slot:
                    raise ValueError("native block table slot exceeds physical pool capacity")
                if canonical_dcp_stride > 1:
                    # Canonical widened slot c_k = s_k * D + r (with s_k >= 1, 0 <= r < D)
                    # maps to 1-based virtual block v_k = 1 + (s_k - 1) * D + r = 1 + c_k - D
                    # when ratio == 1, or expands each rank-local sub-block when ratio > 1.
                    local_slot = slot // canonical_dcp_stride
                    stripe_rank = slot % canonical_dcp_stride
                    if ratio == 1:
                        v_block = (
                            1 + block_offset + (local_slot - 1) * canonical_dcp_stride + stripe_rank
                            if one_based_expansion
                            else local_slot * canonical_dcp_stride + stripe_rank + block_offset
                        )
                        table[row_idx, out_col] = v_block
                        out_col += 1
                    else:
                        base_block = (
                            1 + block_offset + ((local_slot - 1) * ratio) * canonical_dcp_stride + stripe_rank
                            if one_based_expansion
                            else (local_slot * ratio) * canonical_dcp_stride + stripe_rank + block_offset
                        )
                        for sub in range(ratio):
                            if out_col >= resolved_max:
                                break
                            table[row_idx, out_col] = base_block + sub * canonical_dcp_stride
                            out_col += 1
                elif ratio == 1:
                    table[row_idx, out_col] = slot + block_offset
                    out_col += 1
                else:
                    base_block = (
                        1 + block_offset + (slot - 1) * ratio
                        if one_based_expansion
                        else slot * ratio + block_offset
                    )
                    for sub in range(ratio):
                        if out_col >= resolved_max:
                            break
                        table[row_idx, out_col] = base_block + sub
                        out_col += 1
        return table.to(device=self.device, non_blocking=(self.device.type != "cpu"))


__all__ = [
    "PageLayoutInterpreter",
    "SlotProjector",
    "physical_slot_base",
    "validate_slot_offset",
]
