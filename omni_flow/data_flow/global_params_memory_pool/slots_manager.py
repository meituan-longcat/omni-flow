"""
slots_manager.py — Multi-Tier Paged Memory Pool with Hot/Cold Migration
=======================================================================

Overview
--------
This module implements a **multi-tier GPU/CPU/SSD paged-memory pool** that manages
KV-cache blocks for large language model inference.  Storage is organised into
up to three levels:

  L1 — GPU  (VRAM)   : live compute slots, NHD block-stack layout
  L2 — CPU  (RAM)    : offloaded KV cache, universal layout
  L3 — SSD  (Disk)   : long-term backing store, universal layout

Key subsystems
--------------
1. **TinyLFU** (Count-Min Sketch)
   Lightweight, space-efficient frequency counter inspired by
   ``kvbm-logical/src/tinylfu.rs``.  Decays counters periodically so that
   recent accesses outweigh old ones.

2. **MultiTierLRU** (4-tier frequency-aware LRU)
   Organises eviction candidates across 4 frequency buckets (cold → hot)
   so that rarely-used pages are evicted before hot ones.  Modelled after
   ``kvbm-logical/src/pools/inactive/backends/multi_lru.rs``.

3. **SlotRef** (req_id-grained reference tracking)
   Each slot carries a ``compute_ref_ids: Set[str]`` — the set of request IDs
   currently holding a compute reference on this slot (non-evictable while
   non-empty).  Using a set instead of a plain counter makes references
   idempotent (duplicate add has no effect) and enables safe targeted release
   via ``discard(req_id)``; incorrect over-release cannot drive the count
   negative.  Three additional ``Set[str]`` fields track async I/O in-flight
   state at **task_id** granularity:
     • ``loading_task_ids``   — tasks writing data into this slot (offload → tier)
     • ``offloading_task_ids`` — tasks evicting this slot to a lower tier
     • ``uploading_task_ids`` — tasks reading this slot back to a higher tier
   A slot may only be reclaimed when ``compute_ref_ids`` is empty *and* all
   three I/O sets are empty.  Using sets (rather than booleans) prevents one
   task from accidentally clearing another task's in-flight marker.

4. **LevelStorage** (single-tier slot pool)
   Manages a flat array of slots for one storage tier.  Key methods:

   * ``match_and_evict``  — find/allocate slots for a batch of page_ids,
     driving cold-first eviction if free capacity is exhausted.
   * ``offload``          — move pages from a higher tier (L1) into this
     tier (L2/L3) with optional zero-copy layout conversion via the
     KVBM CUDA kernels.
   * ``match_and_upload`` — locate pages in this tier and schedule an
     async upload back to L1, again with optional zero-copy conversion.

   Layout conversion (NHD block-stack ↔ universal) uses:
     • **CUDA path** (preferred): calls ``kvbm_kernels_launch_universal_from_block``
       / ``kvbm_kernels_launch_block_from_universal`` with the *destination*
       buffer pointer, so no intermediate GPU allocation is ever made.
     • **PyTorch path** (fallback): ``_block_to_universal_torch`` /
       ``_universal_to_block_torch`` + a single ``copy_`` into the target buffer.
     • **Safe fallback**: ``convert_l1_tensor_to_universal`` /
       ``convert_universal_to_l1_tensor`` with an intermediate tensor.

5. **Heartbeat mechanism**
   ``_evict_and_wait`` supports a ``heartbeat_fn(waited_seconds)`` callback
   that is invoked every ``heartbeat_interval`` seconds during a blocking
   stall.  This prevents upper-layer connections (e.g. ZMQ) from timing out
   while the manager waits for a slot to become evictable.  If
   ``heartbeat_fn`` raises an exception the wait is immediately aborted.

6. **SlotsManager** (top-level orchestrator)
   Coordinates all LevelStorage instances, drives cross-tier migration
   (via ``_offload`` and ``match_or_alloc``), maintains CUDA streams for
   async I/O, and optionally registers pages with a remote meta-server.

Public API
----------
  SlotsManager.match_or_alloc(page_ids, alloc_num, …, req_id)
      → (matched_page_ids, ret_slots [, tensor_map])
      Matches existing pages or allocates new slots.  Every returned slot has
      *req_id* added to its ``compute_ref_ids``.

  SlotsManager.publish(slot_ids, page_ids, …)
      Registers page_ids in slot_ids (builds the page_id→slot mapping).
      Does NOT release any compute references; callers must explicitly call
      ``free_slots(slots, req_id)`` after publish if they hold a reference.

  SlotsManager.free_slots(slots, req_id)      ← req_id is REQUIRED
      Discards *req_id* from each slot's ``compute_ref_ids``.

  SlotsManager.free_page_ids(page_ids, req_id) ← req_id is REQUIRED
      Discards *req_id* from each matching slot's ``compute_ref_ids``.

  SlotsManager.search_for_transfer(search_info, task_id=None)
      Returns (tensor_map, level_storage_slot, task_id).
      *task_id* must be passed to the matching free_for_transfer call.

  SlotsManager.free_for_transfer(level_storage_slot, task_id)
      Clears the uploading_task_ids entry for *task_id* in each affected slot.
  SlotsManager.get_frequency_stats()
  SlotsManager.get_stats()
  SlotsManager.stop()

Reference counting contract
---------------------------
  1. **Acquire**: ``match_or_alloc(…, req_id=rid)`` — adds *rid* to every
     returned slot's ``compute_ref_ids``.
  2. **Release**: ``free_slots(slots, rid)`` or ``free_page_ids(page_ids, rid)``
     — discards *rid*; when the set becomes empty the slot is evictable.
  3. **publish** is a *mapping-only* call — it never touches references.
     After publish, internal callers that allocated with ``_INTERNAL_REQ_ID``
     must call ``free_slots(new_slots, _INTERNAL_REQ_ID)``.
  4. ``_INTERNAL_REQ_ID`` is the sentinel used by all internal / non-request
     allocations (offload, copy-on-write, append, preload, get_global_params).

Tensor shape conventions
-------------------------
  L1 (GPU, NHD block-stack) : (page_size, no, nh, hd)   [one slot]
  L2/L3 (universal)         : (nh, 1, no, page_size, hd) [flat view]

  where:
    nh  = number of attention heads
    hd  = head dimension
    no  = outer dim (e.g. 2 for K and V)
    nt  = tokens per page (= page_size)
    nl  = number of layers covered by one slot (usually 1)
"""

import ctypes as _ctypes
from contextlib import contextmanager
from functools import partial
import threading
import time
import copy
import uuid
from collections import defaultdict, OrderedDict
from typing import Callable, Optional, Dict, Tuple, List, Any, Union, Set
from dataclasses import dataclass, field
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
import torch

from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
    need_layout_conversion,
    BlockLayout,
    convert_l1_tensor_to_universal,
    convert_universal_to_l1_tensor,
    memcpy_batch_async,
    vectorized_copy_kernel,
    blocks_to_universal_kernel,
    universal_to_blocks_kernel,
    infer_nhd_dims_from_tensor,
    _NullContext,
    # private helpers used for zero-copy kernel calls
    _KernelLib,
    _torch_dtype_to_kvbm_int,
    _block_to_universal_torch,
    _universal_to_block_torch,
    _make_device_ptr_tensor,
)

from omni_flow.utils import logging
logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.slots_manager")


# ---------------------------------------------------------------------------
# Frequency-tier thresholds (shared by TinyLFU & MultiTierLRU)
# ---------------------------------------------------------------------------

_FREQ_TIER_THRESHOLDS = (1, 5, 20)   # boundaries for 4 tiers: 0 (cold) … 3 (hot)

# 内部操作（如 occupy_slots / publish 释放）使用的虚拟 req_id。
# 如果上层调用者未传 req_id（如 copy-on-write 等内部流程），则用此值十袋。
_INTERNAL_REQ_ID: str = "__internal__"


def _normalize_seq_to_tuple(x):
    """递归把嵌套的 list/tuple 全部转成 tuple，用于跨进程 JSON 序列化丢失 tuple
    类型信息后的归一化比较。

    例如 search_for_transfer 收到的 ``sub_slice_tuple`` 来自远端 batch_copy 的
    JSON 反序列化，原本的 ``(PAGE_MEMORY_DEFAULT_KEY,)`` 被退化成
    ``['__OMNI_FLOW_FULL__']`` (list)，与本地 ``key_slice`` (tuple) ``==`` 比较
    一定 False。该函数把两边都归一化成 tuple-of-tuple 后再比较。
    """
    if isinstance(x, (list, tuple)):
        return tuple(_normalize_seq_to_tuple(e) for e in x)
    return x


# ===========================================================================
# TinyLFU — Count-Min Sketch frequency tracker
# ===========================================================================

class TinyLFU:
    """
    Lightweight frequency counter using a Count-Min Sketch (4 hash functions).

    Tracks how often each ``page_id`` is accessed; used to decide which
    frequency tier a page belongs to.  All counters are periodically halved
    (decayed) to favour recent accesses over historical ones.

    Inspired by ``kvbm-logical/src/tinylfu.rs``.

    **Performance optimizations vs naive implementation**:

    1. **bytearray backing**: ``bytearray`` uses ~8× less memory than
       ``List[int]`` and is faster to iterate during decay (C-level loop).
    2. **Batch increment**: ``increment_batch(page_ids)`` takes a single
       lock for N increments instead of N locks, reducing contention when
       a whole prefix of pages is accessed at once.
    3. **Decay threshold scales with width** (like kvbm's
       ``capacity * 10``): larger sketches decay less often, avoiding
       expensive O(width) sweeps.
    4. **Lockless estimate**: ``estimate_no_lock()`` for callers that
       already hold the parent LevelStorage lock (avoids double locking).

    Parameters
    ----------
    width:
        Number of counters per hash row.  Larger values reduce hash
        collisions at the cost of more memory.
    decay_interval:
        Total number of increment() calls after which all counters are
        halved.  None = auto (width // 4), matching kvbm's capacity*10 ratio.
    """

    def __init__(self, width: int = 65536, decay_interval: Optional[int] = None):
        self._width = width
        # Auto-scale decay interval with sketch size (kvbm uses capacity*10)
        self._decay_interval = decay_interval if decay_interval is not None else max(width // 4, 1000)
        self._increment_count = 0
        # bytearray: 4 independent rows of byte counters (saturation at 255)
        # 8× more memory-efficient than List[int] and C-level decay loop
        self._table: List[bytearray] = [bytearray(width) for _ in range(4)]
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def increment(self, page_id: int) -> None:
        """Record one access to *page_id*, and possibly trigger decay."""
        with self._lock:
            self._increment_one(page_id)
            self._increment_count += 1
            if self._increment_count >= self._decay_interval:
                self._decay()
                self._increment_count = 0

    def increment_batch(self, page_ids: List[int]) -> None:
        """Record accesses for multiple page_ids under a single lock.

        Reduces lock contention when processing a whole prefix batch
        (e.g. during match_or_alloc for a long prefix).
        """
        if not page_ids:
            return
        with self._lock:
            for page_id in page_ids:
                self._increment_one(page_id)
            self._increment_count += len(page_ids)
            if self._increment_count >= self._decay_interval:
                self._decay()
                self._increment_count = 0

    def estimate(self, page_id: int) -> int:
        """Return the estimated access frequency (minimum of 4 counters)."""
        with self._lock:
            return self._estimate_no_lock(page_id)

    def estimate_no_lock(self, page_id: int) -> int:
        """Estimate without acquiring the lock.

        Safe when the caller already holds the parent LevelStorage lock
        and no concurrent decay is possible (single-threaded update path).
        """
        return self._estimate_no_lock(page_id)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _increment_one(self, page_id: int) -> None:
        """Increment counters for one page_id (must hold self._lock)."""
        for seed in range(4):
            idx = self._hash(page_id, seed)
            if self._table[seed][idx] < 255:
                self._table[seed][idx] += 1

    def _estimate_no_lock(self, page_id: int) -> int:
        return min(self._table[seed][self._hash(page_id, seed)] for seed in range(4))

    def _hash(self, key: int, seed: int) -> int:
        """FNV-inspired integer hash, reduced modulo *width*."""
        h = key ^ (seed * 0x9e3779b9)
        h ^= h >> 16
        h *= 0x45d9f3b
        h ^= h >> 16
        return h % self._width

    def _decay(self) -> None:
        """Halve every counter to age out stale access patterns.

        bytearray allows a simple list-comprehension decay which is
        significantly faster than looping over List[int].
        """
        for i in range(4):
            row = self._table[i]
            # In-place right-shift: bytearray slicing is O(n) but avoids
            # Python-level per-element loop overhead
            self._table[i] = bytearray(b >> 1 for b in row)


# ===========================================================================
# MultiTierLRU — frequency-aware 4-tier LRU
# ===========================================================================

class MultiTierLRU:
    """
    4-tier frequency-aware LRU eviction backend.

    Pages are placed in one of four tiers based on their TinyLFU frequency:

    +-------+------------------+---------------------------------------+
    | Tier  | Condition        | Eviction priority                     |
    +=======+==================+=======================================+
    |   0   | freq < 1         | First to evict  (cold / new)          |
    |   1   | 1 ≤ freq < 5     | Second to evict                       |
    |   2   | 5 ≤ freq < 20    | Third to evict                        |
    |   3   | freq ≥ 20        | Last to evict   (hot)                 |
    +-------+------------------+---------------------------------------+

    Within each tier pages are ordered by last-access time (standard LRU).
    Inspired by ``kvbm-logical/src/pools/inactive/backends/multi_lru.rs``.
    """

    def __init__(self):
        # Each tier is an OrderedDict acting as an LRU (page_id → last_access_time)
        self._tiers: List[OrderedDict] = [OrderedDict() for _ in range(4)]
        self._page_to_tier: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def touch(self, page_id: int, freq: int, last_access_time: float) -> None:
        """Insert or update *page_id*, placing it in the correct frequency tier."""
        new_tier = self._tier_for_freq(freq)
        old_tier = self._page_to_tier.get(page_id)
        if old_tier is not None and old_tier != new_tier:
            self._tiers[old_tier].pop(page_id, None)
        self._page_to_tier[page_id] = new_tier
        self._tiers[new_tier][page_id] = last_access_time
        self._tiers[new_tier].move_to_end(page_id)

    def evict_candidates(self, n: int) -> List[int]:
        """
        Return up to *n* page_ids as eviction candidates (cold-first, LRU within tier).
        Does **not** remove them; the caller must call :meth:`remove` after deciding.

        Uses ``islice`` on the OrderedDict iterator for early exit without
        materializing the full tier — O(n) instead of O(tier_size) when n is small.
        """
        from itertools import islice
        candidates: List[int] = []
        remaining = n
        for tier in self._tiers:
            if not tier:
                continue
            chunk = list(islice(tier, remaining))
            candidates.extend(chunk)
            remaining -= len(chunk)
            if remaining <= 0:
                break
        return candidates

    def remove(self, page_id: int) -> None:
        """Remove *page_id* from all tiers (no-op if absent)."""
        tier = self._page_to_tier.pop(page_id, None)
        if tier is not None:
            self._tiers[tier].pop(page_id, None)

    def __contains__(self, page_id: int) -> bool:
        return page_id in self._page_to_tier

    def __len__(self) -> int:
        return len(self._page_to_tier)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _tier_for_freq(self, freq: int) -> int:
        """Map a raw frequency count to a tier index (0 = coldest)."""
        for i, threshold in enumerate(_FREQ_TIER_THRESHOLDS):
            if freq < threshold:
                return i
        return 3


# ===========================================================================
# SlotRef — per-slot reference tracking
# ===========================================================================

@dataclass
class SlotRef:
    """
    Reference-counting record for one paged-memory slot.

    A slot can only be reclaimed (evicted) when *all* of the following hold:

    * ``compute_ref_ids``  is empty — not currently used by an inference request
    * ``loading_task_ids`` is empty — not being populated by an offload callback
    * ``offloading_task_ids`` is empty — not being written to a lower tier
    * ``uploading_task_ids`` is empty — not being read back from a lower tier

    Using ``Set[str]`` instead of ``bool`` for I/O-in-flight flags has the same
    benefits as for ``compute_ref_ids``:
      1. **安全并发**：多个任务可以同时持有引用，互不干扰；
      2. **幂等释放**：``discard(task_id)`` 不会因重复释放出现计数为负；
      3. **防止误清除**：一个任务的完成不会意外清除另一个任务的 in-flight 标记。
    """
    slot_id: int
    page_id: Optional[int] = None
    # 以 req_id 为粒度记录当前持有 compute 引用的请求集合。
    # 相比旧版的 compute_ref_count:int，使用 Set[str] 有三项优势：
    #   1. 幂等性：同一 req_id 重复申请不会累加计数（set.add 天然去重）。
    #   2. 安全释放：按 req_id discard，无论种入多少次都完整释放，不会出现计数为负。
    #   3. 可审计：可直接查看当前是哪些请求占用当前 slot。
    compute_ref_ids: Set[str] = field(default_factory=set)
    last_access_time: float = 0.0
    # I/O-in-flight 标记改为 Set[str]（task_id 粒度），同 compute_ref_ids 的设计理念。
    # loading_task_ids:   offload 写入（高层→本层）进行中的 task_id 集合。
    # offloading_task_ids: 本层 slot 被驱逐到低层时的 task_id 集合。
    # uploading_task_ids:  本层数据被上传到高层（L2/L3→L1）时的 task_id 集合。
    loading_task_ids: Set[str] = field(default_factory=set)
    offloading_task_ids: Set[str] = field(default_factory=set)
    uploading_task_ids: Set[str] = field(default_factory=set)

    def can_evict(self) -> bool:
        """Return ``True`` iff this slot has no outstanding references or in-flight I/O."""
        return not (
            len(self.compute_ref_ids) > 0
            or len(self.loading_task_ids) > 0
            or len(self.offloading_task_ids) > 0
            or len(self.uploading_task_ids) > 0
        )


# ===========================================================================
# _ZeroCopyLayoutConverter — zero-copy layout conversion helpers
# ===========================================================================

class _ZeroCopyLayoutConverter:
    """
    Stateless helper that performs layout conversion between the L1 NHD
    block-stack format and the universal format used by L2/L3.

    All methods are class-level (no instance state).  They are called by
    :class:`LevelStorage` during ``offload`` and ``match_and_upload``.

    Layout summary
    --------------
    L1 (NHD block-stack): shape ``(nt, no, nh, hd)`` per slot
    Universal (L2/L3)   : shape ``(nh, 1, no, nt, hd)`` per slot (flat view)

    where nt = page_size, no = outer dim (e.g. 2 for K/V),
          nh = n_heads, hd = head_dim, nl = 1 (layers per slot).

    Conversion strategy
    -------------------
    1. **CUDA kernel path** (zero-copy, preferred when GPU tensor + compiled .so)
       Calls ``kvbm_kernels_launch_universal_from_block`` (offload) or
       ``kvbm_kernels_launch_block_from_universal`` (upload) with the
       *destination* buffer data pointer so the kernel writes directly into
       the target tensor — no extra GPU allocation needed.

    2. **PyTorch path** (single extra allocation, fallback)
       Uses ``_block_to_universal_torch`` / ``_universal_to_block_torch`` and
       then ``copy_()`` into the target tensor.

    3. **Safe fallback** (may allocate intermediate tensor)
       Falls back to ``convert_l1_tensor_to_universal`` /
       ``convert_universal_to_l1_tensor`` for edge cases where the tensor
       shapes do not satisfy the preconditions above.
    """

    # ------------------------------------------------------------------
    # offload direction: L1 NHD block-stack → L2/L3 universal
    # ------------------------------------------------------------------

    @classmethod
    def block_to_universal(
        cls,
        l1_tensor: torch.Tensor,
        l2_tensor: torch.Tensor,
        l1_snl: List[List[str]],
        page_size: int,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Convert one L1 block-stack tensor into the pre-allocated *l2_tensor*.

        Returns ``True`` if conversion succeeded in-place (l2_tensor updated).
        Returns ``False`` if the caller must fall back to the safe path.

        Steps
        -----
        1. Infer (nh, hd) from l1_tensor shape.
        2. Verify size/dtype compatibility with l2_tensor.
        3. Try CUDA kernel → PyTorch → return False on failure.
        """
        no = len(l1_snl[0])    # outer dim (K/V count)
        nt = page_size
        nl = 1

        try:
            # Direct shape inference from l1_tensor: shape must be (nt, no, nh, hd)
            # We do NOT use infer_nhd_dims_from_tensor here because it uses a
            # heuristic that ignores 'no' and computes nh_guess = no*nh (wrong).
            l1_shape = l1_tensor.shape
            if len(l1_shape) != 4:
                return False  # unexpected shape
            _nt, _no, nh, hd = l1_shape
            if _nt != nt or _no != no:
                # shape does not match expected (nt, no, nh, hd)
                return False

            expected_numel = nh * nl * no * nt * hd

            if not (l2_tensor.is_contiguous()
                    and l2_tensor.numel() == expected_numel
                    and l2_tensor.dtype == l1_tensor.dtype):
                return False   # shape mismatch — let caller use safe fallback

            # Build per-outer-dim block views: list of (nt, nh, hd) tensors
            l1_cont = l1_tensor.reshape(nt, no, nh, hd)
            block_list = [l1_cont[:, o, :, :].contiguous() for o in range(no)]

            # Universal output view (shares storage with l2_tensor — zero-copy)
            univ_out = l2_tensor.reshape(nh, nl, no, nt, hd)

            # --- Attempt CUDA kernel path ---
            if cls._try_cuda_block_to_universal(
                    block_list, univ_out, nh, nl, no, nt, hd,
                    l1_tensor.dtype, stream):
                return True

            # --- PyTorch fallback path ---
            ctx = (torch.cuda.stream(stream)
                   if isinstance(stream, torch.cuda.Stream) else _NullContext())
            with ctx:
                tmp = _block_to_universal_torch(
                    block_list, nh, nl, no, nt, hd, BlockLayout.NHD, stream)
                univ_out.copy_(tmp, non_blocking=True)
            return True

        except Exception as exc:
            logger.debug(
                f"[block_to_universal] shape inference / conversion failed ({exc}); "
                "caller should use safe fallback"
            )
            return False

    @staticmethod
    def _try_cuda_block_to_universal(
        block_list: List[torch.Tensor],
        univ_out: torch.Tensor,
        nh: int, nl: int, no: int, nt: int, hd: int,
        dtype: torch.dtype,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Call ``kvbm_kernels_launch_universal_from_block`` if the compiled .so
        is available and the tensors are on CUDA.

        The kernel writes directly into *univ_out*'s storage — zero extra
        GPU allocation.

        Returns ``True`` on success, ``False`` otherwise.
        """
        lib = _KernelLib.get()
        if not (lib.available
                and all(t.is_cuda for t in block_list)
                and univ_out.is_cuda
                and not lib.kvbm_kernels_is_stub_build()):
            return False

        n_blk = len(block_list)
        # Pointer tables must be in device-accessible memory; plain ctypes arrays on the
        # host heap cannot be read by GPU threads (causes cudaErrorIllegalAddress).
        _device = block_list[0].device
        _block_ptrs_dev = _make_device_ptr_tensor(
            [t.data_ptr() for t in block_list], _device)
        _univ_ptrs_dev  = _make_device_ptr_tensor(
            [univ_out.data_ptr()], _device)
        _stream_val = _ctypes.c_uint64(
            stream.cuda_stream if stream is not None
            else torch.cuda.current_stream().cuda_stream)

        ret = lib.kvbm_kernels_launch_universal_from_block(
            _ctypes.cast(_ctypes.c_void_p(_univ_ptrs_dev.data_ptr()),  _ctypes.POINTER(_ctypes.c_void_p)),
            _ctypes.cast(_ctypes.c_void_p(_block_ptrs_dev.data_ptr()), _ctypes.POINTER(_ctypes.c_void_p)),
            _ctypes.c_size_t(1),          # n_universal_tensors
            _ctypes.c_size_t(nh),
            _ctypes.c_size_t(nl),
            _ctypes.c_size_t(no),
            _ctypes.c_size_t(nt),
            _ctypes.c_size_t(hd),
            _ctypes.c_int(_torch_dtype_to_kvbm_int(dtype)),
            _ctypes.c_int(int(BlockLayout.NHD)),
            _stream_val,
        )
        if ret == 0:
            return True
        logger.warning(
            f"[kvbm] kvbm_kernels_launch_universal_from_block returned {ret}; "
            "will fall back to PyTorch"
        )
        return False

    # ------------------------------------------------------------------
    # upload direction: L2/L3 universal → L1 NHD block-stack
    # ------------------------------------------------------------------

    @classmethod
    def universal_to_block(
        cls,
        l2_tensor: torch.Tensor,
        l1_tensor: torch.Tensor,
        l1_snl: List[List[str]],
        page_size: int,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Convert one L2 universal tensor into the pre-allocated *l1_tensor*.

        Returns ``True`` if conversion succeeded in-place (l1_tensor updated).
        Returns ``False`` if the caller must fall back to the safe path.
        """
        no = len(l1_snl[0])
        nt = page_size
        nl = 1

        try:
            # Direct shape inference from l1_tensor: shape must be (nt, no, nh, hd)
            # We do NOT use infer_nhd_dims_from_tensor here because it ignores 'no'.
            l1_shape = l1_tensor.shape
            if len(l1_shape) != 4:
                return False
            _nt, _no, nh, hd = l1_shape
            if _nt != nt or _no != no:
                return False

            expected_numel = nh * nl * no * nt * hd

            if not (l2_tensor.is_contiguous()
                    and l2_tensor.numel() == expected_numel
                    and l2_tensor.dtype == l1_tensor.dtype):
                return False

            # Universal input view
            univ_in = l2_tensor.reshape(nh, nl, no, nt, hd).contiguous()

            # --- Attempt CUDA kernel path ---
            if cls._try_cuda_universal_to_block(
                    univ_in, l1_tensor, nh, nl, no, nt, hd,
                    l1_tensor.dtype, stream):
                return True

            # --- PyTorch fallback path ---
            blocks = universal_to_blocks_kernel(
                univ_in, nh, nl, no, nt, hd,
                layout=BlockLayout.NHD, stream=stream,
            )
            ctx = (torch.cuda.stream(stream)
                   if isinstance(stream, torch.cuda.Stream) else _NullContext())
            with ctx:
                l1_view = l1_tensor.reshape(nt, no, nh, hd)
                for o, blk in enumerate(blocks):
                    l1_view[:, o, :, :].copy_(blk.reshape(nt, nh, hd),
                                              non_blocking=True)
            return True

        except Exception as exc:
            logger.debug(
                f"[universal_to_block] shape inference / conversion failed ({exc}); "
                "caller should use safe fallback"
            )
            return False

    @staticmethod
    def _try_cuda_universal_to_block(
        univ_in: torch.Tensor,
        l1_tensor: torch.Tensor,
        nh: int, nl: int, no: int, nt: int, hd: int,
        dtype: torch.dtype,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Call ``kvbm_kernels_launch_block_from_universal`` with per-outer-dim
        block pointers derived from *l1_tensor*.

        Because the per-outer-dim slices of ``l1_tensor`` are not contiguous
        (they are strided views along dim 1), the kernel writes into temporary
        contiguous buffers which are then ``copy_``'d back into *l1_tensor*.
        This still avoids a full-tensor temporary allocation.

        Returns ``True`` on success, ``False`` otherwise.
        """
        lib = _KernelLib.get()
        if not (lib.available
                and l1_tensor.is_cuda
                and univ_in.is_cuda
                and not lib.kvbm_kernels_is_stub_build()):
            return False

        l1_view = l1_tensor.reshape(nt, no, nh, hd)
        out_blocks = [l1_view[:, o, :, :].contiguous() for o in range(no)]

        n_blk = len(out_blocks)
        # Pointer tables must be in device-accessible memory (see layout_kernels._make_device_ptr_tensor).
        _device = univ_in.device
        _blk_ptrs_dev  = _make_device_ptr_tensor(
            [t.data_ptr() for t in out_blocks], _device)
        _univ_ptrs_dev = _make_device_ptr_tensor(
            [univ_in.data_ptr()], _device)
        _stream_val = _ctypes.c_uint64(
            stream.cuda_stream if stream is not None
            else torch.cuda.current_stream().cuda_stream)

        ret = lib.kvbm_kernels_launch_block_from_universal(
            _ctypes.cast(_ctypes.c_void_p(_univ_ptrs_dev.data_ptr()), _ctypes.POINTER(_ctypes.c_void_p)),
            _ctypes.cast(_ctypes.c_void_p(_blk_ptrs_dev.data_ptr()),  _ctypes.POINTER(_ctypes.c_void_p)),
            _ctypes.c_size_t(1),
            _ctypes.c_size_t(nh),
            _ctypes.c_size_t(nl),
            _ctypes.c_size_t(no),
            _ctypes.c_size_t(nt),
            _ctypes.c_size_t(hd),
            _ctypes.c_int(_torch_dtype_to_kvbm_int(dtype)),
            _ctypes.c_int(int(BlockLayout.NHD)),
            _stream_val,
        )
        if ret == 0:
            # Write kernel outputs back into l1_tensor (strided slices)
            ctx = (torch.cuda.stream(stream)
                   if isinstance(stream, torch.cuda.Stream) else _NullContext())
            with ctx:
                for o, blk in enumerate(out_blocks):
                    l1_view[:, o, :, :].copy_(blk, non_blocking=True)
            return True

        logger.warning(
            f"[kvbm] kvbm_kernels_launch_block_from_universal returned {ret}; "
            "will fall back to PyTorch"
        )
        return False


# ===========================================================================
# LevelStorage — single-tier slot pool
# ===========================================================================

class LevelStorage:
    """
    Single-tier paged-memory slot manager with hot/cold eviction.

    Each ``LevelStorage`` owns a flat array of ``page_count`` slots and is
    responsible for:

    * Tracking which ``page_id`` is mapped to which slot.
    * Driving hot/cold eviction via TinyLFU + MultiTierLRU.
    * Executing async tensor copies (offload / upload) with optional KVBM
      kernel-based layout conversion.

    **Layout conversion** is enabled automatically when the tier is a GPU
    (L1) storage and its :class:`~PagedMemory` objects carry a non-trivial
    ``slice_names_list``.  In that case:

    * ``offload`` converts NHD block-stack → universal before writing to L2.
    * ``match_and_upload`` converts universal → NHD block-stack before
      writing back to L1.

    Both paths use :class:`_ZeroCopyLayoutConverter` which prefers the CUDA
    kernel path (zero extra allocation) and falls back gracefully to PyTorch
    or a safe intermediate-tensor path.
    """

    def __init__(
        self,
        name: str,
        page_count: int,
        page_size: int,
        device: str,
        storage_level: str,
        tinylfu_width: int = 65536,
        tinylfu_decay: int = 10000,
    ) -> None:
        self.name = name
        self.page_count = page_count
        self.page_size = page_size
        self.device = device
        self.storage_level = storage_level
        self.total_slots = page_count

        # Synchronisation
        self._lock = threading.Lock()
        self._slot_available_cond = threading.Condition(self._lock)

        # 跨 role 两阶段 page_count 协商状态（见 memory_pool.sync_global_params_page_count）。
        # 所有同 (name, device) 的成员都登记到 pending_members 后，page_count 才被锁定为
        # min(pending_members.values())，并把 expected_member_count 个成员一并唤醒。
        # Why: 老的单阶段语义里第一个调用者拿了自己的 proposed 就返回，后到方 SHRINK
        # 已经太晚 —— prefill scheduler 已经按更大的 page_count 算 max_total_num_tokens，
        # 写到 KV pool 的 slot/page 索引会越过 decode 实际 buffer 范围。
        self._sync_pending_members: Dict[str, int] = {}
        self._sync_expected_member_count: int = 0
        self._sync_finalized: bool = False
        self._sync_cond = threading.Condition(self._lock)

        # 各卡的显式分片身份（与 paged_memory_list 一一对应，下标对齐）。
        # 跨卡数据同步（同进程性能优化）按各卡数据身份分组——身份直接读
        # paged_memory_list[i].layout_meta（slice_names_list 即 head 身份），无需
        # 额外的并行结构：
        #   - TP（head 不同）：各卡持不同 head 的不同数据，同进程直拷绝不跨组。
        #   - PD/副本（head 相同）：同一份逻辑数据的多卡副本，同进程可组内直拷。
        # CP（不同卡不同 page）不在此声明——由 page_id→slot 账本天然承载，哪张卡
        # 注册了某 page，该 page 就属于它。
        # 需要注意：PD 副本组内的每个 slot 只有*一张*卡持有真数据（写者），
        # 跨卡镜像必须以写者卡为主源；`slot_writer_device` 记录该信息，替代旧
        # `_paged_memory_is_pd_mirror` 的一刀切推断，但保留 owner 选择的必要性。

        # Slot bookkeeping
        self.free_slots: List[int] = list(range(self.total_slots))
        self.slot_refs: Dict[int, SlotRef] = {
            i: SlotRef(slot_id=i) for i in range(self.total_slots)
        }
        self.page_id_to_slot: Dict[int, int] = {}
        # Tracks which slots have page_id == None (free or unbound)
        self.page_id_is_none_slots: Dict[int, None] = {
            i: None for i in range(self.total_slots)
        }
        # BUG-PD-CROSS-DEV: per-slot writer device tracking.
        # data_identity_groups()/`_groupwise_slot_copy` correctly identify
        # which cards are in the same mirror group, but PD publish only
        # writes real KV to *one* card in that group. Without recording
        # which card is the writer, COW/PREFIX-SYNC would fall back to
        # owner=0 and peer-copy device 0's stale bytes over the real KV.
        # Maps slot_id -> paged_memory_list index of the card that wrote it.
        self.slot_writer_device: Dict[int, int] = {}

        # Paged memory
        self.paged_memory_list: List[PagedMemory] = []
        self.paged_memory_info: List[Tuple[List[str], List[str]]] = []
        self.group_layout_id = None

        # Hot/cold frequency tracking
        self._tinylfu = TinyLFU(width=tinylfu_width, decay_interval=tinylfu_decay)
        self._multi_lru = MultiTierLRU()

        # True when this tier is GPU-resident (L1) and may need layout conversion
        self._is_gpu_level = (
            storage_level == "l1"
            or str(device).startswith("cuda")
            or isinstance(device, int)
        )

        # Deferred upload-completion cleanup. ``match_and_upload`` must keep a
        # source slot's ``uploading_task_ids`` set until the async H2D copy
        # actually finishes on the GPU — clearing it when the callback returns
        # exposes a use-after-evict window (a concurrent eviction could
        # overwrite the source slot while the copy still reads from it). A
        # lazily-started daemon polls the CUDA event (non-blocking) and clears
        # the flag on real completion, mirroring kvbm's transfer poller.
        self._upload_done_lock = threading.Lock()
        self._upload_done_pending: List[Tuple[Any, List[int], str]] = []
        self._upload_done_thread: Optional[threading.Thread] = None

    # ==================================================================
    # Deferred upload-completion (non-blocking CUDA-event poller)
    # ==================================================================

    def _enqueue_upload_completion(
        self, event: Any, slot_ids: List[int], task_id: str
    ) -> None:
        """Clear ``uploading_task_ids[task_id]`` on *slot_ids* once *event*
        completes. Non-blocking: hands the work to a background poller so the
        upload callback never stalls the caller waiting on the GPU."""
        with self._upload_done_lock:
            self._upload_done_pending.append((event, list(slot_ids), task_id))
            if self._upload_done_thread is None:
                self._upload_done_thread = threading.Thread(
                    target=self._upload_completion_loop,
                    name=f"{self.name}-upload-done",
                    daemon=True,
                )
                self._upload_done_thread.start()

    def _upload_completion_loop(self) -> None:
        while True:
            with self._upload_done_lock:
                pending = self._upload_done_pending
                self._upload_done_pending = []
            if not pending:
                time.sleep(0.001)
                continue
            still: List[Tuple[Any, List[int], str]] = []
            for event, slot_ids, task_id in pending:
                done = event is None
                if not done:
                    try:
                        done = event.query()
                    except Exception:
                        done = True  # event unusable → don't leak the flag
                if done:
                    with self._lock:
                        for sid in slot_ids:
                            ref = self.slot_refs.get(sid)
                            if ref is not None:
                                ref.uploading_task_ids.discard(task_id)
                else:
                    still.append((event, slot_ids, task_id))
            if still:
                with self._upload_done_lock:
                    self._upload_done_pending[0:0] = still
                time.sleep(0.0005)

    # ==================================================================
    # Paged memory registration
    # ==================================================================

    def add_paged_memory(
        self,
        paged_memory: PagedMemory,
    ) -> None:
        """Register a :class:`PagedMemory` object with this storage tier.

        All ``PagedMemory`` objects in one tier share the same slot array,
        so their ``page_count`` and ``page_size`` must match.

        各卡的数据身份（head / device）直接读 ``paged_memory.layout_meta`` 与
        ``paged_memory.device``，无需额外参数：head（``slice_names_list``）相同的卡
        持有同一份逻辑数据（PD 副本），不同的卡是 TP 分片。CP（不同卡不同 page）
        由各卡注册的 page_id→slot 账本天然承载，同样无需声明。
        """
        if paged_memory.layout_meta.sliding_window_size <= 0:
            if paged_memory.page_count != self.page_count:
                raise ValueError(
                    f"Page count mismatch {self.name} {paged_memory.device} "
                    f"{paged_memory.layout_meta.sub_names_list} {paged_memory.layout_meta.slice_names_list}. "
                    f"Expected {self.page_count}, got {paged_memory.page_count}"
                )
            if paged_memory.layout_meta.page_size != self.page_size:
                raise ValueError(
                    f"Page size mismatch {self.name} {paged_memory.device} "
                    f"{paged_memory.layout_meta.sub_names_list} {paged_memory.layout_meta.slice_names_list}. "
                    f"Expected {self.page_size}, got {paged_memory.layout_meta.page_size}"
                )
        if self.paged_memory_list:
            assert len(self.paged_memory_list[0].storage_level) == \
                   len(paged_memory.storage_level)

        with self._lock:
            self.paged_memory_list.append(paged_memory)
            self.paged_memory_info.append(
                (paged_memory.layout_meta.sub_names_list, paged_memory.layout_meta.slice_names_list))

    def clear_paged_memory(self) -> None:
        """Unregister a :class:`PagedMemory` object from this storage tier."""
        with self._lock:
            self.paged_memory_list = []
            self.paged_memory_info = []
            self.group_layout_id = None

    @staticmethod
    def _data_identity(paged_memory: PagedMemory):
        """一张卡的数据身份键：``slice_names_list``（head 身份）规范化。

        两张卡身份键相等 ⇔ 持有同一组 head ⇒ 同一份逻辑数据的多卡副本（可组内
        直拷）；不等 ⇒ TP（不同 head，绝不跨卡）。device 不入键——不同 device 上
        head 相同才是「同一份数据的副本」的全部意义。
        """
        snl = paged_memory.layout_meta.slice_names_list
        if not snl:
            return ()
        return tuple(tuple(dim) for dim in snl)

    def data_identity_groups(self) -> List[List[int]]:
        """把本 tier 的各卡按数据身份（head）分组，直接读 paged_memory_list。

        返回 group 列表，每个 group 是 ``paged_memory_list`` 中的下标列表。同组
        持有同一份逻辑数据（PD 副本），同进程跨卡直拷只在组**内**进行；不同组是
        TP（不同 head），绝不跨组。CP（不同卡不同 page）不影响分组——由
        page_id→slot 账本承载。取代旧 ``_paged_memory_is_pd_mirror`` 的一刀切。
        """
        groups: Dict[Any, List[int]] = {}
        order: List[Any] = []
        for idx, pm in enumerate(self.paged_memory_list):
            key = self._data_identity(pm)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(idx)
        return [groups[key] for key in order]

    def get_group_layout_id(self, return_layout_meta: bool = False):
        if self.group_layout_id is None:
            self.group_layout_id = LayoutMeta.compute_group_layout_id([mem.layout_meta for mem in self.paged_memory_list])
        if not return_layout_meta:
            return self.group_layout_id
        else:
            return self.group_layout_id, [mem.layout_meta for mem in self.paged_memory_list]
    # ==================================================================
    # Layout conversion helpers
    # ==================================================================

    def _get_l1_slice_names_list(self) -> Optional[List[List[str]]]:
        """Return the ``slice_names_list`` from the first GPU PagedMemory,
        or ``None`` if this tier does not need layout conversion."""
        if not self._is_gpu_level:
            return None
        for pm in self.paged_memory_list:
            if pm.layout_meta.slice_names_list and need_layout_conversion(pm.layout_meta.slice_names_list):
                return pm.layout_meta.slice_names_list
        return None

    # ==================================================================
    # Hot/cold frequency tracking
    # ==================================================================

    def _touch_page(self, page_id: int, last_access_time: float) -> None:
        """Update TinyLFU + MultiTierLRU for a page access.
        **Must be called while holding ``_lock``.**"""
        if page_id is None:
            return
        # 本 sketch 只在 _touch_page 内被改动，而所有 _touch_page 调用方都已持
        # LevelStorage._lock（直接持有，或经 _slot_available_cond —— 它就是
        # Condition(self._lock)）。parent 锁已串行化全部访问，再取 _tinylfu._lock
        # 纯属冗余，故热读写路径直接走无锁内部方法，省掉每次访问一次加/解锁。
        # 对照 kvbm tinylfu.rs 的 relaxed 原子无锁计数思路。
        tlfu = self._tinylfu
        tlfu._increment_one(page_id)
        tlfu._increment_count += 1
        if tlfu._increment_count >= tlfu._decay_interval:
            tlfu._decay()
            tlfu._increment_count = 0
        freq = tlfu._estimate_no_lock(page_id)
        self._multi_lru.touch(page_id, freq, last_access_time)

    # ==================================================================
    # Eviction helpers
    # ==================================================================

    @staticmethod
    @contextmanager
    def _released_cond(cond: "threading.Condition"):
        """Temporarily release *cond* while the caller performs IO, then
        re-acquire it on exit (even if an exception is raised inside the block).

        使用场景：持 Condition 锁的代码需要执行一次耗时外部调用（Redis RTT、
        HTTP 请求等）又不能阻塞其它等待同一锁的线程。本辅助用结构化的
        ``with`` 语法替换容易写错的手动 ``release()`` / ``acquire()`` 对。

        调用方必须在进入 with 块前确认自己持有 *cond*。
        """
        cond.release()
        try:
            yield
        finally:
            cond.acquire()

    def _evict_candidates_ordered(
        self,
        n: int,
        except_page_ids: List[int],
        prefer_evict_page_ids: Optional[set],
    ) -> Tuple[List[int], List[int]]:
        """
        Return up to *n* pages as eviction candidates, split into two groups:

        * ``free_page_ids``    — pages in *prefer_evict_page_ids* (already
          backed at a lower tier) → can be freed immediately, no I/O.
        * ``offload_page_ids`` — all other candidates → need offload write.

        Parameters
        ----------
        n:
            Number of additional slots needed.
        except_page_ids:
            Page IDs that must **not** be evicted.
        prefer_evict_page_ids:
            Page IDs whose content is already safe in a lower tier;
            these are freed without triggering an offload write (lineage-aware
            fast path).
        """
        except_set = set(except_page_ids) if except_page_ids else set()
        prefer_set = prefer_evict_page_ids or set()

        candidates = self._multi_lru.evict_candidates(n * 5)

        free_page_ids: List[int] = []
        offload_page_ids: List[int] = []

        for page_id in candidates:
            if page_id in except_set:
                continue
            if page_id not in self.page_id_to_slot:
                continue
            slot_id = self.page_id_to_slot[page_id]
            if not self.slot_refs[slot_id].can_evict():
                continue

            if page_id in prefer_set:
                free_page_ids.append(page_id)
            else:
                offload_page_ids.append(page_id)

            if len(free_page_ids) + len(offload_page_ids) >= n:
                break

        return free_page_ids, offload_page_ids

    def _evict_and_wait(
        self,
        num_new_slots: int,
        timeout: Optional[float] = None,
        blocking: bool = True,
        except_page_ids: List[int] = [],
        prefer_evict_page_ids: Optional[set] = None,
        meta_server_can_evict_fn: Optional[Callable] = None,
        heartbeat_fn: Optional[Callable] = None,
        heartbeat_interval: float = 1.0,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Allocate *num_new_slots* new slots, evicting pages as necessary.

        The method is split into three phases:

        1. **Free from prefer set** — pages already backed at a lower tier
           are evicted without I/O (lineage-aware fast path).
        2. **Approve and mark for offload** — remaining candidates are
           optionally confirmed by *meta_server_can_evict_fn* and marked
           with ``offloading=True``.
        3. **Block / heartbeat wait** — if no candidate is available, enter
           a Condition wait loop.  Every *heartbeat_interval* seconds the
           optional *heartbeat_fn(waited_seconds)* is called so that upper
           layers (e.g. ZMQ) know the manager is still alive.

        **Performance note (inspired by kvbm-logical BlockManager)**:
        ``meta_server_can_evict_fn`` involves a Redis round-trip and must NOT
        be called while holding ``_slot_available_cond``.  The implementation
        follows kvbm's split-lock pattern:

          1. Collect candidates **under lock** (pure in-memory, μs-level).
          2. Pre-mark candidates with ``offloading_task_ids`` under lock so
             concurrent threads cannot pick the same slot.
          3. Release lock, call meta-server (ms-level Redis RTT).
          4. Re-acquire lock to finalise approved slots or roll back rejections.

        Parameters
        ----------
        num_new_slots:
            How many additional slots are needed.
        timeout:
            Hard deadline for the blocking wait (seconds).  ``None`` = wait
            forever.
        blocking:
            If ``False`` and no slots are immediately available, raise
            :class:`RuntimeError` instead of waiting.
        except_page_ids:
            Page IDs that must not be selected for eviction.
        prefer_evict_page_ids:
            Page IDs that are already safe in a lower tier.
        meta_server_can_evict_fn:
            Callable ``(name, page_ids, n) → approved_page_ids`` that
            confirms which pages may be evicted with the meta server.
        heartbeat_fn:
            Optional ``(waited_seconds: float) → None`` callback invoked
            during the blocking wait.  If it raises, the wait is aborted.
        heartbeat_interval:
            Target interval (seconds) between heartbeat calls.

        Returns
        -------
        alloc_slots:
            Slots ready to use immediately (no pending I/O).
        evict_slots:
            Slots that need an offload write before reuse.
        evict_page_ids:
            Page IDs corresponding to *evict_slots*.
        evict_task_ids:
            Dict[slot_id, task_id] 对应每个 evict_slot 的 offloading task_id。
            调用方在驱逐完成吏（occupy_slots 或 offload callback）必须调用
            ``slot_ref.offloading_task_ids.discard(task_id)`` 清除标记。
        """
        start_time = time.time() if timeout else None
        alloc_slots: List[int] = self.free_slots[:num_new_slots]
        self.free_slots = self.free_slots[num_new_slots:]
        evict_slots: List[int] = []
        evict_page_ids: List[int] = []
        # slot_id → task_id 映射，用于调用方在 occupy_slots 后显式 discard
        _evict_task_ids: Dict[int, str] = {}

        try:
            while num_new_slots > len(alloc_slots) + len(evict_slots):
                n_need = num_new_slots - len(alloc_slots) - len(evict_slots)
                got_count = 0

                # ── Phase 1: fast-free pages already backed (no offload) ──
                free_page_ids, offload_page_ids = self._evict_candidates_ordered(
                    n_need,
                    except_page_ids=except_page_ids,
                    prefer_evict_page_ids=prefer_evict_page_ids,
                )

                for page_id in free_page_ids:
                    if page_id not in self.page_id_to_slot:
                        continue
                    slot_id = self.page_id_to_slot[page_id]
                    if not self.slot_refs[slot_id].can_evict():
                        continue
                    # DIAG: fast-free evict — 这是最常见的 page_id→slot 映射消失点
                    logger.info(
                        f"[evict_fast_free][{self.name}] EVICT page_id={page_id} "
                        f"slot={slot_id} (freeing for new alloc, map_size_before={len(self.page_id_to_slot)})"
                    )
                    del self.page_id_to_slot[page_id]
                    self.slot_refs[slot_id] = SlotRef(slot_id=slot_id)
                    self.page_id_is_none_slots[slot_id] = None
                    self.slot_writer_device.pop(slot_id, None)
                    self._multi_lru.remove(page_id)
                    alloc_slots.append(slot_id)
                    got_count += 1
                    if len(alloc_slots) + len(evict_slots) >= num_new_slots:
                        break

                if len(alloc_slots) + len(evict_slots) >= num_new_slots:
                    break

                # ── Phase 2: approve and mark candidates for offload ──
                # 参考 kvbm-logical BlockManager 的分段锁策略：
                #   Step A (持锁): 收集候选、预打 offloading 标记防止并发竞争同一 slot
                #   Step B (出锁): 调用 meta_server_can_evict_fn（Redis RTT，毫秒级）
                #   Step C (重入锁): 确认批准的 slot，回滚被拒绝的 slot 的标记
                still_need = n_need - got_count
                if offload_page_ids and still_need > 0:
                    pid_to_slot = {
                        pid: self.page_id_to_slot[pid]
                        for pid in offload_page_ids
                        if pid in self.page_id_to_slot
                    }
                    candidates = list(pid_to_slot.keys())[:still_need * 5]

                    if meta_server_can_evict_fn is not None:
                        # Step A: 预打 offloading 标记（持锁内），防止并发线程抢走这些 slot
                        _pre_task_id = uuid.uuid4().hex
                        for page_id in candidates:
                            sid = pid_to_slot[page_id]
                            self.slot_refs[sid].offloading_task_ids.add(_pre_task_id)

                        # Step B: 出锁调用 Redis（耗时操作，不阻塞其他 slot 申请）。
                        # ``_released_cond`` 是一个 context manager：进入时 release
                        # self._slot_available_cond，退出时无论是否异常都 re-acquire，
                        # 用结构化语义替代手动 release/acquire。任何中途 return/raise
                        # 都会正确归还锁，避免悬空。
                        approved: List[int] = []
                        try:
                            with self._released_cond(self._slot_available_cond):
                                remaining = list(candidates)
                                remaining_n = still_need
                                while remaining_n > 0 and remaining:
                                    batch = remaining[:remaining_n * 5]
                                    remaining = remaining[remaining_n * 5:]
                                    ok = meta_server_can_evict_fn(
                                        self.name, batch, remaining_n)
                                    if not ok:
                                        break
                                    approved.extend(ok)
                                    remaining_n -= len(ok)
                        finally:
                            # Step C: 无论 Redis 调用成功还是抛异常，都必须清理 Step A
                            # 预打的 _pre_task_id 标记，否则这批候选 slot 会因残留
                            # offloading 标记永久不可驱逐。被批准的 slot 会在下方
                            # 重新打上独立的 _evict_task_id 标记。
                            for page_id in candidates:
                                sid = pid_to_slot[page_id]
                                if sid in self.slot_refs:
                                    self.slot_refs[sid].offloading_task_ids.discard(_pre_task_id)
                        candidates = [p for p in approved if p in pid_to_slot]
                    else:
                        candidates = candidates[:still_need]

                    # 生成本次 evict 批次的 task_id，标记这批 slot 正在被驱逐（offloading 中）
                    _evict_task_id = uuid.uuid4().hex
                    for page_id in candidates[:still_need]:
                        slot_id = pid_to_slot.get(page_id)
                        if slot_id is None:
                            continue
                        # 二次确认 can_evict：出锁期间可能被其他线程占用
                        if not self.slot_refs[slot_id].can_evict():
                            continue
                        self.slot_refs[slot_id].offloading_task_ids.add(_evict_task_id)
                        _evict_task_ids[slot_id] = _evict_task_id
                        evict_slots.append(slot_id)
                        evict_page_ids.append(page_id)
                        got_count += 1
                        # DIAG: offload-evict 决策（实际摘除 page_id→slot 映射会在后续发生）
                        logger.info(
                            f"[evict_offload][{self.name}] MARK page_id={page_id} "
                            f"slot={slot_id} task_id={_evict_task_id}"
                        )

                # ── Phase 3: blocking wait with heartbeat ──
                if got_count == 0:
                    if not blocking:
                        raise RuntimeError(
                            f"Cannot allocate {num_new_slots} slots — "
                            f"available: {len(self.free_slots)}"
                        )

                    wait_interval = min(heartbeat_interval, 1.0)
                    while True:
                        if timeout is not None:
                            elapsed = time.time() - start_time
                            remaining_timeout = timeout - elapsed
                            if remaining_timeout <= 0:
                                raise RuntimeError(
                                    f"Timeout waiting for {num_new_slots} slots "
                                    f"after {elapsed:.1f}s"
                                )
                            wait_this_round = min(wait_interval, remaining_timeout)
                        else:
                            wait_this_round = wait_interval

                        logger.debug(
                            f"[{self.name}] Blocking wait for {num_new_slots} slots "
                            f"(avail={len(self.free_slots)}), interval={wait_this_round:.2f}s"
                        )
                        notified = self._slot_available_cond.wait(
                            timeout=wait_this_round)

                        if notified:
                            break   # condition signalled — re-evaluate at top of loop

                        # Timed out on this sub-interval: fire heartbeat
                        waited_so_far = (
                            time.time() - start_time if start_time is not None else 0.0)
                        if heartbeat_fn is not None:
                            try:
                                heartbeat_fn(waited_so_far)
                            except Exception as hb_exc:
                                raise RuntimeError(
                                    f"[_evict_and_wait] heartbeat_fn raised after "
                                    f"{waited_so_far:.1f}s: {hb_exc}"
                                ) from hb_exc

                        if timeout is not None and time.time() - start_time >= timeout:
                            raise RuntimeError(
                                f"Timeout waiting for {num_new_slots} slots"
                            )
                        break   # re-evaluate eviction candidates
        except BaseException:
            # 异常逃逸前回滚，避免容量永久缩水 / slot 永久不可驱逐：
            #   1. alloc_slots 已从 self.free_slots 摘出（含 fast-free 重置为空的 slot），
            #      全部退回 free_slots；
            #   2. evict_slots 上已打的 _evict_task_ids 标记逐一 discard。
            # 本方法在持有 self._slot_available_cond 锁的上下文中执行（condition.wait
            # 要求持锁），故此处直接改 free_slots / slot_refs 无需再加锁。
            if alloc_slots:
                self.free_slots = alloc_slots + self.free_slots
            for _sid, _tid in _evict_task_ids.items():
                if _sid in self.slot_refs:
                    self.slot_refs[_sid].offloading_task_ids.discard(_tid)
            raise

        logger.debug(
            f"[{self.name}] Allocated {num_new_slots} slots "
            f"(avail={len(self.free_slots)})"
        )
        return alloc_slots, evict_slots, evict_page_ids, _evict_task_ids

    # ==================================================================
    # Core allocation: match_and_evict
    # ==================================================================

    def match_and_evict(
        self,
        page_ids: List[int],
        alloc_num: int,
        last_access_times: List[float],
        is_first: bool,
        is_last: bool,
        cur_time: float,
        req_id: str,
        except_page_ids: List[int] = [],
        prefer_evict_page_ids: Optional[set] = None,
        meta_server_can_evict_fn: Optional[Callable] = None,
        blocking: bool = True,
        timeout: Optional[float] = None,
        heartbeat_fn: Optional[Callable] = None,
        heartbeat_interval: float = 1.0,
    ) -> Tuple:
        """
        Match *page_ids* against existing slots and allocate slots for misses.

        Parameters
        ----------
        page_ids:
            Page IDs to look up.  Hits are returned directly; misses get
            freshly evicted slots.
        alloc_num:
            Additional empty slots to allocate (beyond the misses).
        last_access_times:
            Per-page access timestamps (only used for non-L1 tiers).
        is_first:
            True for the L1 (GPU) tier; triggers compute reference counting.
        is_last:
            True for the deepest tier; requires *meta_server_can_evict_fn*.
        cur_time:
            Current wall-clock time.
        except_page_ids:
            Pages that must not be evicted.
        prefer_evict_page_ids:
            Pages already backed at a lower tier (lineage-aware fast path).
        meta_server_can_evict_fn:
            Callback for the deepest tier.
        blocking, timeout, heartbeat_fn, heartbeat_interval:
            Forwarded to :meth:`_evict_and_wait`.

        Returns
        -------
        Tuple of:
            ret_slots, not_find_page_ids, need_offload_slots,
            need_offload_page_ids, need_offload_last_access_time
        """
        if is_first:
            assert last_access_times is None or len(last_access_times) == 0, \
                f"l1 last_access_times should be empty, got {last_access_times}"
        else:
            assert alloc_num == 0, \
                f"non-L1 tier alloc_num must be 0, got {alloc_num}"
        if is_last:
            assert meta_server_can_evict_fn is not None, \
                "is_last=True requires meta_server_can_evict_fn"

        ret_slots: List[Optional[int]] = []
        not_find_page_ids: Dict[int, int] = {}

        with self._slot_available_cond:
            for result_idx, page_id in enumerate(page_ids):
                assert page_id is not None
                if page_id in self.page_id_to_slot:
                    slot_id = self.page_id_to_slot[page_id]
                    if is_first:
                        self.slot_refs[slot_id].compute_ref_ids.add(req_id)
                        self.slot_refs[slot_id].last_access_time = cur_time
                        self._touch_page(page_id, cur_time)
                    else:
                        new_time = max(
                            self.slot_refs[slot_id].last_access_time,
                            last_access_times[result_idx],
                        )
                        self.slot_refs[slot_id].last_access_time = new_time
                        self._touch_page(page_id, new_time)
                    ret_slots.append(slot_id)
                else:
                    not_find_page_ids[page_id] = result_idx
                    ret_slots.append(None)
            # BUG-45 FIX: 把 per-page-id 的 lookup hit/MISS INFO 日志合并为
            # 一条循环结束后的汇总日志。
            # 原因：page_size=1 + prefill_len ≈ 1k 时，循环内每页 1 条 INFO log
            # 经 ray actor stdout 转发，每条 ~几百微秒；3 倍 sub_names_list +
            # kv_cache 一次 generate alloc 写 5000+ 行 log，占用 3+ 秒 GIL，
            # 把同 session 的下一帧 generate 卡在 seq-pending 直到 cancel。
            _dataflow_logger.debug(
                f"[match_and_evict][{self.name}] summary req_id={req_id} "
                f"is_first={is_first} total={len(page_ids)} "
                f"hit={len(page_ids) - len(not_find_page_ids)} "
                f"miss={len(not_find_page_ids)} alloc_num={alloc_num}"
            )

            alloc_slots, evict_slots, evict_page_ids, evict_task_ids = self._evict_and_wait(
                len(not_find_page_ids) + alloc_num,
                blocking=blocking,
                timeout=timeout,
                except_page_ids=except_page_ids,
                prefer_evict_page_ids=prefer_evict_page_ids,
                meta_server_can_evict_fn=(
                    meta_server_can_evict_fn if is_last else None),
                heartbeat_fn=heartbeat_fn,
                heartbeat_interval=heartbeat_interval,
            )

            alloc_iter = iter(alloc_slots)
            for page_id, result_idx in not_find_page_ids.items():
                slot_id = next(alloc_iter)
                ret_slots[result_idx] = slot_id
                # L1 tier: 为页缺失的替代槽也写入 req_id 引用，与命中槽保持一致
                if is_first:
                    self.slot_refs[slot_id].compute_ref_ids.add(req_id)
            for extra_slot in alloc_iter:
                self.slot_refs[extra_slot].compute_ref_ids = {req_id}
                ret_slots.append(extra_slot)

            need_offload_last_access_time = [
                self.slot_refs[sid].last_access_time for sid in evict_slots
            ]

        return (
            ret_slots,
            not_find_page_ids,
            evict_slots,
            evict_page_ids,
            need_offload_last_access_time,
            evict_task_ids,   # Dict[slot_id, task_id]，调用方需显式 discard offloading_task_ids
        )

    # ==================================================================
    # Data movement: offload (higher tier → this tier)
    # ==================================================================

    def offload(
        self,
        page_ids: List[int],
        slots: List[int],
        last_access_times: List[float],
        pre_paged_memories: List[PagedMemory],
        cur_slots: List[int],
        stream: Optional[torch.cuda.Stream],
        pre_storage: Optional['LevelStorage'] = None,
    ) -> Callable:
        """
        Write pages from a higher tier (*pre_paged_memories*) into this tier.

        If *pre_storage* is a GPU (L1) tier with a ``slice_names_list``,
        the data is converted from NHD block-stack → universal layout via
        the KVBM kernel (CUDA path) or PyTorch (fallback).  No intermediate
        GPU allocation is made on the CUDA path.

        After the async tensor copies are enqueued, a ``callback_func`` is
        returned.  Calling it with the wait-stream finalises the slot
        registration in ``page_id_to_slot``.

        Parameters
        ----------
        page_ids:
            Page IDs being offloaded.
        slots:
            Target slot IDs in *this* tier.
        last_access_times:
            Access timestamps for each page.
        pre_paged_memories:
            Source :class:`PagedMemory` list (L1 tensors).
        cur_slots:
            Source slot IDs in the higher tier.
        stream:
            CUDA stream for async copies.
        pre_storage:
            Higher-tier :class:`LevelStorage` (used to determine whether
            layout conversion is needed).

        Returns
        -------
        callback_func:
            Must be called once the stream is synchronised.
        """
        # ── Mark slots as loading (under lock) ──
        # 生成本次 offload 任务的 task_id，标记这批目标 slot 正在接收数据（loading 中）
        _load_task_id = uuid.uuid4().hex
        with self._slot_available_cond:
            for page_id, slot_id, last_access_time in zip(
                    page_ids, slots, last_access_times):
                slot_ref = self.slot_refs[slot_id]
                if slot_ref.page_id is not None:
                    self.page_id_to_slot.pop(slot_ref.page_id, None)
                # 保留旧 SlotRef 的 uploading_task_ids：
                # 当同一 slot 正在被 match_and_upload 读取（upload 到 L1），同时又收到一个
                # offload 写入请求时，若直接重建 SlotRef 会丢失 uploading 标记，导致 upload
                # 的 callback 无法正确 discard，该 slot 可能在数据传输未完成时被再次驱逐。
                # 将旧 uploading_task_ids 合并到新 SlotRef，确保 callback 仍能找到并 discard。
                prev_uploading = set(slot_ref.uploading_task_ids)
                self.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id, page_id=page_id,
                    last_access_time=last_access_time,
                    loading_task_ids={_load_task_id},
                    uploading_task_ids=prev_uploading,
                )
                self.page_id_is_none_slots[slot_id] = None
                # 旧 slot 内容已被 offload，物理 buffer 即将被新 page 覆盖；
                # owner 标记必须清掉，否则下次 publish 不带 writer_device_index
                # 时仍会按陈旧 owner 选主源。
                self.slot_writer_device.pop(slot_id, None)

        # ── Build tensor maps ──
        l1_tensor_map = PagedMemory.gen_page_memory_map(
            pre_paged_memories, cur_slots)
        l2_tensor_map = PagedMemory.gen_page_memory_map(
            self.paged_memory_list, slots)

        _cuda_available = torch.cuda.is_available()
        sync_event = torch.cuda.Event() if _cuda_available else None

        # Determine whether L1→L2 layout conversion is needed
        l1_snl = (pre_storage._get_l1_slice_names_list()
                  if pre_storage is not None else None)
        need_layout = l1_snl is not None

        # ── Collect tensor pairs for batch copy ──
        src_batch: List[torch.Tensor] = []
        dst_batch: List[torch.Tensor] = []

        for tensor_name, l1_tensor_list in l1_tensor_map.items():
            if tensor_name not in l2_tensor_map:
                logger.error(f"[offload] tensor '{tensor_name}' not found in L2 map")
                continue
            l2_tensor_list = l2_tensor_map[tensor_name]
            if len(l2_tensor_list) != 1:
                logger.error(
                    f"[offload] expected 1 L2 tensor for '{tensor_name}', "
                    f"got {len(l2_tensor_list)}"
                )
                continue

            l1_tensor = l1_tensor_list[0]
            l2_tensor = l2_tensor_list[0]

            if need_layout:
                # ── Zero-copy block-stack → universal (CUDA kernel or PyTorch) ──
                converted = _ZeroCopyLayoutConverter.block_to_universal(
                    l1_tensor, l2_tensor, l1_snl, self.page_size, stream)

                if not converted:
                    # ── Safe fallback: intermediate universal tensor ──
                    l1_universal = convert_l1_tensor_to_universal(
                        l1_tensor, l1_snl, self.page_size,
                        block_layout=BlockLayout.NHD, stream=None,
                    )
                    try:
                        src = l1_universal.reshape(l2_tensor.shape)
                    except RuntimeError:
                        logger.warning(
                            f"[offload] shape mismatch "
                            f"{l1_universal.shape} vs {l2_tensor.shape}; "
                            "using direct copy"
                        )
                        src = l1_tensor
                    src_batch.append(src.contiguous())
                    dst_batch.append(l2_tensor)
                # If converted == True, the CUDA kernel or copy_ already wrote
                # to l2_tensor; nothing more to enqueue for this tensor.
            else:
                src_batch.append(l1_tensor.contiguous())
                dst_batch.append(l2_tensor)

        # ── Batch copy (vectorized CUDA kernel or CPU copy_) ──
        if src_batch:
            vectorized_copy_kernel(src_batch, dst_batch, stream=stream)

        _is_real_stream = isinstance(stream, torch.cuda.Stream)
        if _is_real_stream and sync_event is not None:
            with torch.cuda.stream(stream):
                sync_event.record()

        # ── Callback: finalise slot registration after stream sync ──
        def callback_func(wait_stream: Optional[torch.cuda.Stream]):
            if (isinstance(wait_stream, torch.cuda.Stream)
                    and _is_real_stream and sync_event is not None):
                wait_stream.wait_event(sync_event)
            with self._lock:
                for page_id, dst_slot_id in zip(page_ids, slots):
                    # offload 写入完成：更新 L2/L3 目标槽的 loading 标记和映射
                    self.slot_refs[dst_slot_id].loading_task_ids.discard(_load_task_id)
                    self.page_id_to_slot[page_id] = dst_slot_id
                    self.page_id_is_none_slots.pop(dst_slot_id, None)
                    self._touch_page(page_id, time.time())

        return callback_func

    # ==================================================================
    # Occupy / release helpers
    # ==================================================================

    def occupy_slots(
        self,
        slots: List[int],
        last_access_time: float,
        req_id: str = _INTERNAL_REQ_ID,
    ) -> None:
        """Mark *slots* as occupied with ``page_id=None``."""
        with self._lock:
            for slot_id in slots:
                if slot_id in self.slot_refs:
                    slot_ref = self.slot_refs[slot_id]
                    if slot_ref.page_id is not None:
                        del self.page_id_to_slot[slot_ref.page_id]
                    self.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id, page_id=None,
                        compute_ref_ids={req_id},
                        last_access_time=last_access_time,
                    )
                    self.page_id_is_none_slots[slot_id] = None
                    # 分配给新调用方；旧 writer 归属失效。
                    self.slot_writer_device.pop(slot_id, None)

    def occupy_slots_by_page_ids(
        self,
        slots: List[int],
        page_ids: List[int],
        last_access_time: float,
        req_id: str = _INTERNAL_REQ_ID,
    ) -> None:
        """Assign *page_ids* to *slots* and mark them as compute-referenced."""
        with self._lock:
            for slot_id, page_id in zip(slots, page_ids):
                if slot_id in self.slot_refs:
                    slot_ref = self.slot_refs[slot_id]
                    if slot_ref.page_id is not None:
                        del self.page_id_to_slot[slot_ref.page_id]
                    self.page_id_is_none_slots.pop(slot_id, None)
                    self.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id, page_id=page_id,
                        compute_ref_ids={req_id},
                        last_access_time=last_access_time,
                    )
                    self.page_id_to_slot[page_id] = slot_id
                    self._touch_page(page_id, last_access_time)

    # ==================================================================
    # Data movement: upload (this tier → higher tier / L1)
    # ==================================================================

    def match_and_upload(
        self,
        page_ids: List[int],
        slots: List[int],
        l1_paged_memories: List[PagedMemory],
        stream: Optional[torch.cuda.Stream],
        l1_storage: Optional['LevelStorage'] = None,
        prefix_match: bool = False,
    ) -> Tuple[List[Optional[int]], Optional[Callable]]:
        """
        Match *page_ids* stored in this tier and upload them to L1 GPU slots.

        If *l1_storage* has a ``slice_names_list``, the universal data is
        converted back to NHD block-stack layout via the KVBM kernel (CUDA
        path) or PyTorch (fallback).

        Parameters
        ----------
        page_ids:
            Page IDs to look up in this tier.
        slots:
            Target L1 slot IDs for matched pages.
        l1_paged_memories:
            L1 :class:`PagedMemory` list (destination tensors).
        stream:
            CUDA stream for async copies.
        l1_storage:
            L1 :class:`LevelStorage` (used to detect layout conversion need).
        prefix_match:
            If ``True``, stop at the first miss (prefix-only lookup).

        Returns
        -------
        (match_page_ids, callback_func):
            *match_page_ids* mirrors *page_ids* but replaces hits with the
            source slot ID and misses with ``None``.
            *callback_func* is ``None`` if there were no hits.
        """
        match_page_ids: List[Optional[int]] = [None] * len(page_ids)
        source_slots: List[int] = []
        target_slots: List[int] = []
        cur_time = time.time()

        l1_snl = (l1_storage._get_l1_slice_names_list()
                  if l1_storage is not None else None)
        need_layout = l1_snl is not None

        # 生成本次 upload 任务的 task_id，标记这批 source slot 正在被上传（uploading 中）
        _upload_task_id = uuid.uuid4().hex
        with self._lock:
            for result_idx, page_id in enumerate(page_ids):
                if page_id in self.page_id_to_slot:
                    slot_id = self.page_id_to_slot[page_id]
                    source_slots.append(slot_id)
                    target_slots.append(slots[result_idx])
                    match_page_ids[result_idx] = slot_id
                    self.slot_refs[slot_id].uploading_task_ids.add(_upload_task_id)
                    self.slot_refs[slot_id].last_access_time = cur_time
                    self._touch_page(page_id, cur_time)
                else:
                    if prefix_match:
                        break

        if not source_slots:
            return match_page_ids, None

        _cuda_available = torch.cuda.is_available()
        sync_event = torch.cuda.Event() if _cuda_available else None

        l1_tensor_map = PagedMemory.gen_page_memory_map(
            l1_paged_memories, target_slots)
        l2_tensor_map = PagedMemory.gen_page_memory_map(
            self.paged_memory_list, source_slots)

        src_batch: List[torch.Tensor] = []
        dst_batch: List[torch.Tensor] = []

        for tensor_name, l1_tensor_list in l1_tensor_map.items():
            if tensor_name not in l2_tensor_map:
                logger.error(f"[upload] tensor '{tensor_name}' not found in L2 map")
                continue
            l2_tensor_list = l2_tensor_map[tensor_name]
            if len(l2_tensor_list) != 1:
                logger.error(
                    f"[upload] expected 1 L2 tensor for '{tensor_name}', "
                    f"got {len(l2_tensor_list)}"
                )
                continue

            l2_tensor = l2_tensor_list[0]

            for l1_tensor in l1_tensor_list:
                if need_layout:
                    # ── Zero-copy universal → block-stack (CUDA kernel or PyTorch) ──
                    converted = _ZeroCopyLayoutConverter.universal_to_block(
                        l2_tensor, l1_tensor, l1_snl, self.page_size, stream)

                    if not converted:
                        # ── Safe fallback: intermediate block tensor ──
                        try:
                            l2_universal = l2_tensor.reshape(
                                -1, 1, len(l1_snl[0]), self.page_size,
                                l2_tensor.shape[-1] if l2_tensor.dim() >= 2 else 1,
                            )
                            l2_as_block = convert_universal_to_l1_tensor(
                                l2_universal, l1_snl, self.page_size,
                                block_layout=BlockLayout.NHD, stream=None,
                            )
                            src_t = l2_as_block.reshape(l1_tensor.shape).contiguous()
                        except (RuntimeError, ValueError):
                            logger.warning(
                                "[upload] Layout back-conversion failed; using direct copy"
                            )
                            src_t = l2_tensor
                        src_batch.append(src_t)
                        dst_batch.append(l1_tensor)
                else:
                    src_batch.append(l2_tensor.contiguous())
                    dst_batch.append(l1_tensor)

        if src_batch:
            vectorized_copy_kernel(src_batch, dst_batch, stream=stream)

        _is_real_stream = isinstance(stream, torch.cuda.Stream)
        if _is_real_stream and sync_event is not None:
            with torch.cuda.stream(stream):
                sync_event.record()

        def callback_func(wait_stream: Optional[torch.cuda.Stream]):
            if (isinstance(wait_stream, torch.cuda.Stream)
                    and _is_real_stream and sync_event is not None):
                wait_stream.wait_event(sync_event)
            if _is_real_stream and sync_event is not None:
                # H2D 仍可能在途：wait_event 只是让 consumer stream 排队等待，
                # 并不代表拷贝已完成。若此刻就清 uploading 标记，source slot 可能
                # 被并发 evict 覆写，破坏上传数据。交给后台 poller 等 event 真正
                # 完成再清（非阻塞）。
                self._enqueue_upload_completion(
                    sync_event,
                    [s for s in match_page_ids if s is not None],
                    _upload_task_id,
                )
            else:
                # 无真实 stream（CPU/同步路径）：拷贝已同步完成，立即清标记。
                with self._lock:
                    for slot_id in match_page_ids:
                        if slot_id is not None:
                            self.slot_refs[slot_id].uploading_task_ids.discard(_upload_task_id)

        return match_page_ids, callback_func

    # ==================================================================
    # Publish (compute ref → cache ref)
    # ==================================================================

    def publish(
        self,
        slot_ids: Union[List[int], int],
        page_ids: Union[List[int], int],
        meta_server_public_fn: Optional[Callable] = None,
        writer_device_index: Optional[int] = None,
    ) -> None:
        """
        Register *page_ids* in *slot_ids*.

        Publish 仅建立 page_id → slot 映射，不再隔式释放 compute 引用。
        如果 slot 有占用者（如 append_to_global_parameters 内部分配），
        调用方应在 publish 后显式调用 free_slots(req_id) 释放引用。

        BUG-PD-CROSS-DEV: writer_device_index 记录本次 publish 把真数据写在了
        paged_memory_list 的哪张卡上。PD 副本组内每个 slot 只有一张卡持有真
        字节，COW/PREFIX-SYNC 必须以该卡为主源；缺失时后续同步会把设备 0 的
        零字节反向覆盖真 KV。TP/单卡场景可省略——组内单成员时 owner 无意义。
        """
        if isinstance(slot_ids, int):
            slot_ids = [slot_ids]
        if isinstance(page_ids, int):
            page_ids = [page_ids]

        # BUG-45 FIX: per-call entry / per-slot REGISTERED / NOOP 三条 INFO log
        # 在 page_size=1 时每次 publish 都打 2~3 行，吞掉同 session 下一帧 generate
        # 的时间预算（详情见 match_and_evict 处同 BUG-45 注释）。降级为 debug；
        # 错误（page_id mismatch）仍走 ERROR。
        _registered_count = 0
        _noop_count = 0
        with self._lock:
            for slot_id, page_id in zip(slot_ids, page_ids):
                if slot_id not in self.slot_refs:
                    logger.warning(f"publish: slot {slot_id} not found")
                    continue
                ref = self.slot_refs[slot_id]
                if ref.page_id is None:
                    ref.page_id = page_id
                    self.page_id_to_slot[page_id] = slot_id
                    self.page_id_is_none_slots.pop(slot_id, None)
                    self._touch_page(page_id, ref.last_access_time)
                    if writer_device_index is not None:
                        self.slot_writer_device[slot_id] = writer_device_index
                    _registered_count += 1
                elif ref.page_id != page_id:
                    logger.error(
                        f"publish: slot {slot_id} has page_id={ref.page_id}, "
                        f"expected {page_id}"
                    )
                    continue
                else:
                    _noop_count += 1
        if _registered_count + _noop_count > 0:
            _dataflow_logger.debug(
                f"[publish][{self.name}] summary slots={len(slot_ids)} "
                f"registered={_registered_count} noop={_noop_count} "
                f"has_meta_fn={meta_server_public_fn is not None} "
                f"map_size={len(self.page_id_to_slot)}"
            )

        if meta_server_public_fn is not None:
            try:
                meta_server_public_fn(
                    param_name=self.name,
                    layout_id=self.get_group_layout_id(),
                    page_ids=page_ids,
                )
                logger.debug(
                    f"[{self.name}] Published {len(page_ids)} page_ids via meta_server"
                )
            except Exception as exc:
                logger.error(
                    f"[{self.name}] meta_server_public_fn failed: {exc}"
                )

    # ==================================================================
    # Compute reference management
    # ==================================================================

    def _release_compute_ref_for_slot(self, slot_id: int, req_id: str) -> None:
        """Internal: discard *req_id* from one slot's compute_ref_ids.
        Must be called with self._lock held.
        """
        if slot_id not in self.slot_refs:
            return
        ref = self.slot_refs[slot_id]
        ref.compute_ref_ids.discard(req_id)
        if not ref.compute_ref_ids:
            self._slot_available_cond.notify_all()

    def free_compute_refs(self, slots: List[int], req_id: str) -> None:
        """Remove *req_id* from compute_ref_ids for each slot in *slots*."""
        with self._lock:
            for slot_id in slots:
                self._release_compute_ref_for_slot(slot_id, req_id)

    def free_compute_refs_by_page_ids(self, page_ids: List[int], req_id: str) -> None:
        """Remove *req_id* from compute_ref_ids for each page in *page_ids*."""
        with self._lock:
            for page_id in page_ids:
                if page_id in self.page_id_to_slot:
                    self._release_compute_ref_for_slot(
                        self.page_id_to_slot[page_id], req_id)

    def free_all_compute_refs_by_req_id(self, req_id: str) -> int:
        """Bulk release: 扫描本层所有 slot_refs，清除 *req_id* 的 compute ref。

        仅作兜底使用（例如调用方已经丢失 page_ids 信息且必须避免泄漏）。
        常规路径应优先使用 :meth:`free_compute_refs` /
        :meth:`free_compute_refs_by_page_ids`，它们是 O(k)。

        Returns:
            实际清除的 slot 数量（用于 debug/监控）。
        """
        cleared = 0
        with self._lock:
            for slot_id, ref in self.slot_refs.items():
                if req_id in ref.compute_ref_ids:
                    ref.compute_ref_ids.discard(req_id)
                    cleared += 1
                    if not ref.compute_ref_ids:
                        self._slot_available_cond.notify_all()
        return cleared

    # ==================================================================
    # Transfer helpers (search / free)
    # ==================================================================

    def search_for_transfer(
        self,
        page_ids: List[int],
        task_id: Optional[str] = None,
    ) -> Dict[int, int]:
        """
        Mark matching pages as *uploading* and return {page_id: slot_id}.

        Parameters
        ----------
        task_id:
            调用方传入的任务 ID，用于识别本次传输任务。若为 ``None``，将自动生成。
            同一任务的 :meth:`free_for_transfer` 调用必须使用相同的 ``task_id``。
        """
        if task_id is None:
            task_id = uuid.uuid4().hex
        page_slot_map: Dict[int, int] = {}
        with self._lock:
            for page_id in page_ids:
                if page_id in self.page_id_to_slot:
                    slot_id = self.page_id_to_slot[page_id]
                    self.slot_refs[slot_id].uploading_task_ids.add(task_id)
                    page_slot_map[page_id] = slot_id
        return page_slot_map

    def free_for_transfer(
        self,
        slot_ids: List[int],
        task_id: Optional[str] = None,
    ) -> None:
        """
        Clear the *uploading* task flag for each slot in *slot_ids*.

        Parameters
        ----------
        task_id:
            与 :meth:`search_for_transfer` 配对的任务 ID。若为 ``None``，不清除任何标记。
        """
        if task_id is None:
            return
        with self._lock:
            for slot_id in slot_ids:
                if slot_id in self.slot_refs:
                    self.slot_refs[slot_id].uploading_task_ids.discard(task_id)

    # ==================================================================
    # Statistics
    # ==================================================================

    def get_frequency_stats(self) -> Dict[str, Any]:
        """Return hot/cold distribution across frequency tiers."""
        with self._lock:
            tier_counts = [len(t) for t in self._multi_lru._tiers]
        return {
            "name": self.name,
            "storage_level": self.storage_level,
            "tier_counts": tier_counts,
            "total_tracked": sum(tier_counts),
        }


# ===========================================================================
# SlotsManager — top-level orchestrator
# ===========================================================================

class SlotsManager:
    """
    Multi-tier paged-memory pool orchestrator.

    Coordinates up to three :class:`LevelStorage` instances (L1 GPU, L2 CPU,
    L3 SSD) and drives cross-tier migration:

    * ``match_or_alloc``  — locate page_ids across all tiers; upload from
      lower tiers to L1 on a hit; allocate new slots on a miss.
    * ``_offload``        — internal method that drives cold-first eviction
      and queues offload writes from L1 → L2 → L3.
    * ``publish``         — convert compute refs to cache refs (evictable).
    * ``free_slots``      — release compute refs by slot ID.
    * ``free_page_ids``   — release compute refs by page ID.

    CUDA streams
    ------------
    Two dedicated streams are created when CUDA is available:

    * ``_upload_stream``  — L2/L3 → L1 async DMA
    * ``_offload_stream`` — L1 → L2/L3 async DMA

    Meta-server integration
    -----------------------
    Optional callbacks let the manager consult a remote meta-server:

    * ``meta_server_can_evict_fn(name, page_ids, n) → approved_ids``
    * ``meta_server_public_fn(param_name, layout_id, page_ids)``
    * ``meta_server_get_fn(page_ids, slots, name, info, tensor_map)``
    """

    def __init__(
        self,
        name: str,
        storage_level: str,
        meta_server_can_evict_fn: Optional[Callable] = None,
        meta_server_get_fn: Optional[Callable] = None,
        meta_server_public_fn: Optional[Callable] = None,
        register_interval: float = 1.0,
    ):
        """
        Parameters
        ----------
        name:
            Human-readable identifier for this pool.
        storage_level:
            Primary storage level string (e.g. ``"l1"``).
        meta_server_can_evict_fn:
            Confirm eviction with the meta server before writing to lower tier.
        meta_server_get_fn:
            Fetch pages from a remote meta server (used as a final cache tier).
        meta_server_public_fn:
            Publish page registrations to the meta server.
        register_interval:
            Seconds between periodic registration broadcasts (0 to disable).
        """
        self.name = name
        self.storage_level = storage_level
        self.storages: List[LevelStorage] = []
        # 同进程跨卡数据同步由各卡数据身份（head / slice_names_list）分组驱动：
        # LevelStorage.data_identity_groups() 直接读 paged_memory_list，把持有同一份
        # 逻辑数据的卡（head 相同）分到一组，同进程直拷只在组内进行（见
        # _groupwise_slot_copy）。TP（不同 head）自成不同组绝不跨组；CP（不同卡不同
        # page）由 page_id→slot 账本承载，不影响分组。不再用旧的运行时一刀切推断
        # （已删除的 _paged_memory_is_pd_mirror）。
        self.meta_server_can_evict_fn = meta_server_can_evict_fn
        self.meta_server_public_fn = meta_server_public_fn
        self.meta_server_get_fn = meta_server_get_fn
        self._lock = threading.Lock()

        # ── Per-page-id upload deduplication (参考 kvbm presence marker 机制) ──
        # 问题：多个并发请求对同一 page_id 同时触发 upload (L2→L1)，造成重复 I/O 和 slot 浪费。
        # kvbm 方案：Presence Marker + Bounded Spin-Wait
        #   - block 进入 Registered 状态时打 presence marker
        #   - 其他请求先检查 marker：存在 → spin-wait，不存在 → 重新分配
        #
        # Python 等价实现：_upload_in_flight: Dict[page_id, threading.Event]
        #   - 第一个请求：创建 Event(未set)，将 page_id 加入字典，执行真正的 upload
        #   - 后续请求：发现字典中已有该 page_id，等待 Event.wait(timeout)
        #   - 第一个请求完成后：set Event，其他等待者唤醒后直接从 L1 查询（已在 page_id_to_slot 中）
        # 效果：N 个并发请求 → 1 次真实 I/O + N-1 次内存查询（零重复搬运）
        self._upload_in_flight: Dict[int, threading.Event] = {}
        self._upload_in_flight_lock = threading.Lock()

        # ── Lease fast-path: 记录已被精确释放的 req_id，避免 lease 退出时
        #    再做 O(slot 总数) 的 free_all_by_req_id 扫描。
        # 有界 LRU（OrderedDict 作 set 用）——不使用 set() 是为了 FIFO 驱逐。
        # 仅用作 best-effort 提示：命中 → 跳过扫描；未命中 → 正常走 free_all_by_req_id。
        self._released_req_ids: OrderedDict = OrderedDict()
        self._released_req_ids_cap = 4096
        self._released_req_ids_lock = threading.Lock()

        # CUDA streams (created only when CUDA is available)
        self.main_stream: Optional[torch.cuda.Stream] = None
        self._upload_stream: Optional[torch.cuda.Stream] = None
        self._offload_stream: Optional[torch.cuda.Stream] = None
        if torch.cuda.is_available():
            self.main_stream = torch.cuda.default_stream()
            self._upload_stream  = torch.cuda.Stream()
            self._offload_stream = torch.cuda.Stream()

        # Periodic meta-server registration thread
        self.register_interval = register_interval
        self._stop_event = threading.Event()
        self._register_thread: Optional[threading.Thread] = None
        if meta_server_public_fn is not None and register_interval > 0:
            self._register_thread = threading.Thread(
                target=self._register_loop,
                daemon=True,
                name=f"SlotsManager-Register-{name}",
            )
            self._register_thread.start()

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def stop(self) -> None:
        """Stop the background registration thread gracefully."""
        self._stop_event.set()
        if self._register_thread is not None:
            self._register_thread.join(timeout=5)
            self._register_thread = None

    # ==================================================================
    # Meta-server registration (background thread)
    # ==================================================================

    def _register_loop(self) -> None:
        """Background thread: broadcast occupied slots to meta-server periodically."""
        while not self._stop_event.wait(timeout=self.register_interval):
            try:
                self._register_all_slots()
            except Exception as exc:
                logger.error(
                    f"[SlotsManager-{self.name}] register loop error: {exc}",
                    exc_info=True,
                )

    def _register_all_slots(self) -> None:
        """Snapshot each storage's page_id_to_slot and call meta_server_public_fn.

        TODO(perf): 当前为周期全量广播——持 storage._lock 做 keys() 快照后
        整张表 RPC 发送。规模放大（N 万级 slot）时：
          1. 锁窗口 O(N)，可能短暂延迟并发 match_or_alloc；
          2. 网络/server 侧处理 O(N)，带宽浪费（多数页面无变化）。

        优化方向：在 LevelStorage 内部维护 ``_dirty_page_ids: Set[int]`` 和
        ``_removed_page_ids: Set[int]``，在所有 ``page_id_to_slot[..] =`` /
        ``del page_id_to_slot[..]`` 的写入点同步更新；注册线程只推送 delta
        并清空 dirty 集。涉及 15+ 写入点和 meta_server API 扩展（需要支持
        增量 publish/unpublish），本次未实施以控制改动面。
        """
        if self.meta_server_public_fn is None or not self.storages:
            return
        for storage in self.storages:
            with storage._lock:
                page_ids = list(storage.page_id_to_slot.keys())
            if not page_ids:
                continue
            try:
                self.meta_server_public_fn(
                    param_name=self.name,
                    layout_id=storage.get_group_layout_id(),
                    page_ids=page_ids,
                )
                logger.debug(
                    f"[SlotsManager-{self.name}] registered "
                    f"{len(page_ids)} pages in {storage.storage_level}"
                )
            except Exception as exc:
                logger.error(
                    f"[SlotsManager-{self.name}] registration failed "
                    f"for {storage.storage_level}: {exc}",
                    exc_info=True,
                )

    # ==================================================================
    # Internal cross-tier eviction
    # ==================================================================

    def _offload(
        self,
        page_ids: List[int],
        alloc_num: int = 0,
        blocking: bool = True,
        timeout: Optional[float] = None,
        req_id: str = _INTERNAL_REQ_ID,
    ) -> Tuple[List[int], Dict[int, int]]:
        """
        Match *page_ids* in L1 and evict cold pages to lower tiers as needed.

        Algorithm
        ---------
        1. Walk ``self.storages`` from L1 → L3, calling
           :meth:`LevelStorage.match_and_evict` at each level.
        2. Collect which slots need to be offloaded to each lower tier.
        3. Walk in reverse, calling :meth:`LevelStorage.offload` and
           :meth:`LevelStorage.occupy_slots` to complete the data movement.

        Lineage-aware eviction
        ~~~~~~~~~~~~~~~~~~~~~~
        At each tier the set of page_ids already present in all *lower* tiers
        is passed as ``prefer_evict_page_ids``.  This allows the tier to free
        those slots without triggering an additional offload write.

        Returns
        -------
        (first_ret_slots, first_not_find_page_ids_map)
        """
        cur_time = time.time()
        first_ret_slots: List[int] = []
        first_not_find_page_ids_map: Dict[int, int] = {}
        first_not_find_page_ids: List[int] = []

        loop_alloc_num = alloc_num
        loop_page_ids = page_ids
        loop_slots: Optional[List[int]] = None
        loop_last_access_time: Optional[List[float]] = None
        offload_task_info: List[Tuple] = []
        # 收集各层 (storage, evict_task_ids) 供 offload 完成后统一 discard
        # evict_task_ids: Dict[slot_id, task_id]，标记被驱逐但尚未清除的 offloading 标记
        _all_evict_task_ids: List[Tuple["LevelStorage", Dict[int, str]]] = []

        with self._lock:
            accumulated_page_ids: set = set()

            for idx, storage in enumerate(self.storages):
                pre_storage = self.storages[idx - 1] if idx > 0 else None
                next_storage = self.storages[idx + 1] \
                    if idx < len(self.storages) - 1 else None
                is_first = pre_storage is None
                is_last  = next_storage is None

                meta_server_can_evict_fn = (
                    self.meta_server_can_evict_fn if is_last else None)
                if meta_server_can_evict_fn is not None:
                    meta_server_can_evict_fn = partial(
                        meta_server_can_evict_fn, layout_ids=[self.storages[0].get_group_layout_id()])
                (alloc_slots,
                 not_find_page_ids,
                 need_offload_slots,
                 need_offload_page_ids,
                 need_offload_last_access_time,
                 _cur_evict_task_ids) = storage.match_and_evict(
                    loop_page_ids, loop_alloc_num, loop_last_access_time,
                    is_first, is_last, cur_time, req_id,
                    meta_server_can_evict_fn=meta_server_can_evict_fn,
                    except_page_ids=first_not_find_page_ids,
                    prefer_evict_page_ids=(
                        accumulated_page_ids if accumulated_page_ids else None),
                    blocking=blocking,
                    timeout=timeout,
                )
                # 记录本层 evict_task_ids，供后续统一 discard offloading 标记
                if _cur_evict_task_ids:
                    _all_evict_task_ids.append((storage, _cur_evict_task_ids))

                accumulated_page_ids.update(storage.page_id_to_slot.keys())
                loop_alloc_num = 0

                if is_first:
                    first_ret_slots = copy.deepcopy(alloc_slots)
                    first_not_find_page_ids_map = copy.deepcopy(not_find_page_ids)
                    first_not_find_page_ids = list(not_find_page_ids.keys())
                else:
                    not_find_idx = sorted(not_find_page_ids.values())
                    offload_task_info.append((
                        idx,
                        pre_storage,
                        [loop_page_ids[i] for i in not_find_idx],
                        [loop_slots[i]    for i in not_find_idx],
                        [loop_last_access_time[i] for i in not_find_idx],
                        storage,
                        [alloc_slots[i]   for i in not_find_idx],
                    ))

                loop_page_ids = need_offload_page_ids
                loop_slots    = need_offload_slots
                loop_last_access_time = need_offload_last_access_time
                if not loop_page_ids:
                    break

        # ── 锁外执行 offload 写 + CUDA enqueue ──
        # 参考 dynamo-main/lib/kvbm-logical 的分段锁原则：
        # offload 的 kernel launch / stream.record_event 可达数十毫秒级别
        # python-GIL 占用，若持 self._lock 会串行化所有 match_or_alloc、free_*
        # 等操作。offloading_task_ids 标记在 match_and_evict 的持锁阶段已预先
        # 打上（Step A），标记本身即提供并发隔离——本层不会被其它线程再次
        # 选为驱逐候选，因此锁外 enqueue 安全。
        try:
            for (idx, pre_storage, pids, srcs, times, dst_storage,
                 dst_slots) in reversed(offload_task_info):
                callback = dst_storage.offload(
                    pids, dst_slots, times,
                    pre_storage.paged_memory_list if pre_storage else [],
                    srcs, self._offload_stream,
                    pre_storage=pre_storage,
                )
                callback(self._offload_stream)
                if idx == 1:
                    # offload L1→L2 完成：L1 slot 重置为空 slot（page_id=None）
                    # occupy_slots 会重建 SlotRef，但我们仍需显式 discard 保证语义闭环
                    pre_storage.occupy_slots(srcs, cur_time)
        finally:
            # ── 统一 discard 所有层的 offloading_task_ids 标记 ──
            # 无论 offload 写 / callback / occupy_slots 是否抛异常，只要打过
            # offloading 标记就必须在这里清除，防止 slot 永久不可驱逐。
            # discard 需要操作各 storage.slot_refs——各 LevelStorage 自带 _lock，
            # 这里只需持对应 storage._lock 即可，无需再持 SlotsManager._lock。
            for evict_storage, evict_task_ids in _all_evict_task_ids:
                with evict_storage._lock:
                    for slot_id, task_id in evict_task_ids.items():
                        if slot_id in evict_storage.slot_refs:
                            evict_storage.slot_refs[slot_id].offloading_task_ids.discard(task_id)

        return first_ret_slots, first_not_find_page_ids_map

    # ==================================================================
    # Public: match_or_alloc
    # ==================================================================

    def _groupwise_slot_copy(
        self,
        src_slot: int,
        dst_slot: int,
        owner_idx: int = 0,
    ) -> Tuple[int, int]:
        """把 *src_slot* 的字节按数据身份分组拷到 *dst_slot*。统一取代旧的
        COW 末页拷贝与 PREFIX-SYNC 前缀镜像两处分散逻辑。

        统一规则（一套方法覆盖所有部署形态，无模式特化）：
          **对每个数据身份组（持有同一份逻辑数据的卡），以该组 owner 卡的
          ``src_slot`` 为主源，写到该组内每张卡的 ``dst_slot``。**

          - 各卡 head 不同（TP）：每张卡自成一组（size==1），退化为「device i 的
            src_slot → device i 的 dst_slot」（同卡自拷），绝不跨卡。
          - 多卡同 head（PD 副本）：owner 卡的 src 拷到组内各卡的 dst（同进程性能
            优化，让另一卡免走 transfer_engine 直接读到本进程刚写的字节）。
          - CP（不同卡不同 page）：不同卡各持各的 page，本就不会出现在同一次
            src/dst 的同组里，规则自然不跨卡。

        ``src_slot == dst_slot`` 即原地组内同步（PREFIX-SYNC）：单成员组 data_ptr
        相同自动跳过，多成员组由 owner 拷给同组其它卡。

        Parameters
        ----------
        owner_idx:
            ``paged_memory_list`` 下标，标明 *src_slot* 真数据写在哪张卡。仅在该卡
            所属的数据身份组内用作主源；其余组各自以组首卡为主源。

        Returns
        -------
        (copy_count, cross_dev_count) 供日志/测试断言。
        """
        groups = self.storages[0].data_identity_groups()
        copy_count = 0
        cross_dev_count = 0

        dst_map = PagedMemory.gen_page_memory_map(
            self.storages[0].paged_memory_list, [dst_slot])
        src_map = PagedMemory.gen_page_memory_map(
            self.storages[0].paged_memory_list, [src_slot])

        # 跨设备 peer copy 需要在目标设备的 stream 上入队并 fence，
        # 否则跨进程 reader(sglang worker)读 IPC 共享 buffer 时可能读到部分写入的 KV。
        # 单纯的 self._upload_stream.synchronize() 只 drain 源设备 stream,
        # 不保证目标设备的 copy engine 已完成 peer 写入。
        # 每个目标设备用一个 per-device copy stream + event，event.synchronize()
        # 只等本次 copy 完成，不阻塞目标设备上无关的推理 kernel。
        dst_streams: Dict[int, torch.cuda.Stream] = {}
        dst_events: List[torch.cuda.Event] = []

        ctx = (torch.cuda.stream(self._upload_stream)
               if self._upload_stream is not None else _NullContext())
        with ctx:
            for (sub_t, _dst_sid, slice_t), dst_list in dst_map.items():
                src_key = (sub_t, src_slot, slice_t)
                if src_key not in src_map:
                    continue
                src_list = src_map[src_key]
                if not src_list or not dst_list:
                    continue
                for group in groups:
                    # 组内主源：owner 卡若在本组用 owner，否则用组首卡。
                    owner_in_group = owner_idx if owner_idx in group else group[0]
                    if owner_in_group >= len(src_list):
                        owner_in_group = group[0]
                    if owner_in_group >= len(src_list):
                        continue
                    primary = src_list[owner_in_group]
                    for member in group:
                        if member >= len(dst_list):
                            continue
                        _dst = dst_list[member]
                        if _dst.data_ptr() == primary.data_ptr():
                            continue
                        same_dev = _dst.device == primary.device
                        if same_dev:
                            _dst.copy_(primary, non_blocking=True)
                        else:
                            # 在目标设备的专用 copy stream 上入队 peer copy。
                            dst_dev_idx = _dst.device.index
                            copy_stream = dst_streams.get(dst_dev_idx)
                            if copy_stream is None:
                                with torch.cuda.device(dst_dev_idx):
                                    copy_stream = torch.cuda.Stream()
                                dst_streams[dst_dev_idx] = copy_stream
                            with torch.cuda.device(dst_dev_idx), \
                                 torch.cuda.stream(copy_stream):
                                _dst.copy_(primary, non_blocking=True)
                                ev = torch.cuda.Event()
                                ev.record(copy_stream)
                                dst_events.append(ev)
                        copy_count += 1
                        if not same_dev:
                            cross_dev_count += 1
        if self._upload_stream is not None:
            self._upload_stream.synchronize()
        # host 阻塞直到每个跨设备 peer copy 完成(仅等被 record 的 event，
        # 不 drain 目标设备的推理流)。ZMQ RPC reply 在此之后才返回，
        # 保证跨进程 reader 看到完整的 KV。
        for ev in dst_events:
            ev.synchronize()
        return copy_count, cross_dev_count

    def match_or_alloc(
        self,
        page_ids: List[int],
        alloc_num: int = 0,
        blocking: bool = True,
        timeout: Optional[float] = None,
        last_page_need_copy: bool = False,
        return_tensor: bool = False,
        return_alloc_info: bool = False,
        sub_names_list: Optional[List[List[str]]] = None,
        req_id: str = _INTERNAL_REQ_ID,
        copy_slot_keep_old_page_id: bool = True,
    ) -> Tuple:
        """
        Find or allocate L1 slots for *page_ids*.

        Steps
        -----
        1. Run :meth:`_offload` to match/evict pages at each storage tier.
        2. For pages not found in L1, search lower tiers and upload to L1
           (with layout conversion if L1 has ``slice_names_list``).
        3. Optionally query the remote meta-server for still-missing pages.
        4. Return the final slot assignment.

        Parameters
        ----------
        page_ids:
            Ordered list of KV-cache page IDs required by an inference request.
        alloc_num:
            Additional empty slots to allocate (for new tokens).
        blocking:
            Whether to wait if slots are exhausted.
        timeout:
            Maximum wait time in seconds.
        last_page_need_copy:
            If the last page is a prefix hit that must be copied before
            write (copy-on-write semantics).
        return_tensor:
            If ``True``, also return the tensor map for all returned slots.
        return_alloc_info:
            If ``True``, include allocation info in the tensor map.
        sub_names_list:
            Filter tensor names when *return_tensor* is ``True``.

        Returns
        -------
        (matched_page_ids, ret_slots)  or
        (matched_page_ids, ret_slots, tensor_map)  when *return_tensor* / *return_alloc_info*.
        """
        cur_time = time.time()
        if last_page_need_copy:
            alloc_num += 1

        # ── Per-page-id upload dedup，先于 _offload（approach A）──
        # 参考 kvbm presence marker + bounded spin-wait 机制：
        #   - 第一个到达的请求持有该 page_id 的 in-flight Event（未 set），执行真实 upload
        #   - 后续并发请求发现 Event 存在则作为 waiter，等 owner 完成后直接复用其 L1 slot
        #
        # 关键：dedup **必须先于 _offload**。若某 page_id 已有 owner 正在 upload，
        # 本请求作为 waiter 不能让 _offload 为它再分配 orphan slot——否则等待结束后
        # ret_slots 仍指向那个空 orphan，导致 tensor_map 读到垃圾数据、且白白驱逐了
        # 一个冷页换来一个永远用不上的 slot。因此先把 waiter 页从 _offload 输入中剔除，
        # 等 owner 完成后用其注册在 page_id_to_slot 里的真实 slot 回填 ret_slots。
        wait_events: Dict[int, threading.Event] = {}   # page_id → owner 的 Event
        wait_positions: Dict[int, int] = {}            # page_id → 在 page_ids 中的位置
        offload_positions: List[int] = []              # 传给 _offload 的原始位置
        offload_page_ids: List[int] = []
        if page_ids:
            with self._upload_in_flight_lock:
                for idx, pid in enumerate(page_ids):
                    evt = self._upload_in_flight.get(pid)
                    if evt is not None and pid not in wait_events:
                        wait_events[pid] = evt
                        wait_positions[pid] = idx
                    else:
                        offload_positions.append(idx)
                        offload_page_ids.append(pid)

        sub_ret_slots, sub_not_find = self._offload(
            page_ids=offload_page_ids, alloc_num=alloc_num,
            blocking=blocking, timeout=timeout,
            req_id=req_id,
        )

        # 把 _offload 结果回填到与 page_ids 对齐的 ret_slots（waiter 位置暂留 None，
        # 等待结束后用 owner slot 填上）；alloc_num 尾部 slot 追加到末尾。
        ret_slots: List[Optional[int]] = [None] * (len(page_ids) + alloc_num)
        not_find_page_ids_map: Dict[int, int] = {}
        for sub_idx, orig_idx in enumerate(offload_positions):
            ret_slots[orig_idx] = sub_ret_slots[sub_idx]
        for j in range(alloc_num):
            ret_slots[len(page_ids) + j] = sub_ret_slots[len(offload_page_ids) + j]
        for pid, sub_idx in sub_not_find.items():
            not_find_page_ids_map[pid] = offload_positions[sub_idx]

        l1_storage = self.storages[0] if self.storages else None

        # Step 2: 等待 owner 已在 upload 的 page_ids，完成后用 owner 注册在
        # page_id_to_slot 里的真实 L1 slot 回填 ret_slots（而非保留 orphan）。
        #
        # 超时策略（避免惊群）：
        #   1. 第一轮 bounded wait（_UPLOAD_WAIT_TIMEOUT）。
        #   2. 超时后若 owner 仍持有同一 Event（慢 I/O），继续 unbounded wait——
        #      owner 总会在 finally set()，不重跑上传、不惊群。
        #   3. owner 退出后若 page 仍未落 L1（upload 失败/被再次驱逐），本请求
        #      接管：记入 fallback_pids，由后续 _offload 分配 slot 升格为 owner。
        fallback_pids: List[int] = []
        if wait_events:
            _UPLOAD_WAIT_TIMEOUT = 30.0
            l1 = self.storages[0] if self.storages else None
            for wait_pid, evt in wait_events.items():
                orig_idx = wait_positions[wait_pid]
                if not evt.wait(timeout=_UPLOAD_WAIT_TIMEOUT):
                    logger.warning(
                        f"[{self.name}] upload dedup wait timeout for page_id={wait_pid}"
                    )
                    with self._upload_in_flight_lock:
                        still_owner = self._upload_in_flight.get(wait_pid) is evt
                    if still_owner:
                        # owner 仍在跑，继续等到它 finally set()，不惊群。
                        evt.wait()
                # 到此 owner 必已退出（finally 总会 set Event）。检查 L1。
                if l1 is not None and wait_pid in l1.page_id_to_slot:
                    slot_id = l1.page_id_to_slot[wait_pid]
                    with l1._lock:
                        l1.slot_refs[slot_id].compute_ref_ids.add(req_id)
                    ret_slots[orig_idx] = slot_id
                else:
                    # owner 失败：本请求接管该 page 的 upload。
                    fallback_pids.append(wait_pid)

        # Step 3: 接管 owner 失败的 waiter 页——补一次 _offload 为它们分配 slot。
        if fallback_pids:
            fb_ret, fb_not_find = self._offload(
                page_ids=fallback_pids, alloc_num=0,
                blocking=blocking, timeout=timeout,
                req_id=req_id,
            )
            for sub_idx, pid in enumerate(fallback_pids):
                ret_slots[wait_positions[pid]] = fb_ret[sub_idx]
            for pid in fb_not_find:
                not_find_page_ids_map[pid] = wait_positions[pid]

        # Step 4: 剩余 not_find 全部由本请求负责 upload。为我们新注册的 page_id
        # 打 presence marker，让并发同页请求 dedup 到本请求。waiter 已在 Step 0
        # 排除，所以这里基本都是 own；own_pids 只收录"本请求创建的 Event"，
        # finally 仅 set/pop 我们自己的 marker，绝不误碰别人的。
        own_pids: List[int] = []
        if not_find_page_ids_map:
            with self._upload_in_flight_lock:
                for pid in not_find_page_ids_map:
                    if pid not in self._upload_in_flight:
                        self._upload_in_flight[pid] = threading.Event()
                        own_pids.append(pid)
                    # else: 极罕见竞态——另一请求刚成为同页 owner。本请求仍上传到
                    #       自己的 slot（occupy 幂等覆盖 page_id_to_slot），但不接管
                    #       它的 Event，避免误 set/pop 别人的 marker。

        not_find_idx = sorted(not_find_page_ids_map.values())
        upload_slots = [ret_slots[i] for i in not_find_idx]
        upload_page_ids = [page_ids[i] for i in not_find_idx]

        try:
            for storage in self.storages[1:]:
                match_page_ids, callback_func = storage.match_and_upload(
                    upload_page_ids, upload_slots,
                    self.storages[0].paged_memory_list,
                    self._upload_stream,
                    l1_storage=l1_storage,
                )
                if callback_func is not None:
                    callback_func(self._upload_stream)

                pid_to_slot = dict(zip(upload_page_ids, upload_slots))
                match_slots: List[int] = []
                for matched_pid in match_page_ids:
                    if matched_pid is None:
                        continue
                    slot_id = pid_to_slot.get(matched_pid)
                    if slot_id is None:
                        continue
                    not_find_page_ids_map.pop(matched_pid, None)
                    match_slots.append(slot_id)

                if match_slots:
                    matched_pids = [p for p in match_page_ids if p is not None]
                    self.storages[0].occupy_slots_by_page_ids(
                        match_slots, matched_pids, cur_time)

                not_find_idx    = sorted(not_find_page_ids_map.values())
                upload_slots    = [ret_slots[i] for i in not_find_idx]
                upload_page_ids = [page_ids[i]  for i in not_find_idx]
        finally:
            # Step 3: upload 完成（成功或异常），set Event 唤醒所有等待者，并清理字典
            if own_pids:
                with self._upload_in_flight_lock:
                    for pid in own_pids:
                        evt = self._upload_in_flight.pop(pid, None)
                        if evt is not None:
                            evt.set()

        # ── Optionally query remote meta-server ──
        if self.meta_server_get_fn is not None and upload_page_ids:
            match_page_ids, callback_func = self.meta_server_get_fn(
                upload_page_ids, upload_slots, self.name,
                self.storages[0].paged_memory_info,
                PagedMemory.gen_page_memory_map(
                    self.storages[0].paged_memory_list, upload_slots,
                    sub_names_list=None,
                ),
                layout_ids=[self.storages[0].get_group_layout_id()],
            )
            if callback_func is not None:
                callback_func(self._upload_stream)

            pid_to_slot = dict(zip(upload_page_ids, upload_slots))
            match_slots = []
            for matched_pid in match_page_ids:
                if matched_pid is None:
                    continue
                slot_id = pid_to_slot.get(matched_pid)
                if slot_id is None:
                    continue
                not_find_page_ids_map.pop(matched_pid, None)
                match_slots.append(slot_id)

            if match_slots:
                matched_pids = [p for p in match_page_ids if p is not None]
                self.storages[0].occupy_slots_by_page_ids(
                    match_slots, matched_pids, cur_time)

                # 远端拉取成功的 page 已物理落到本地 L1，把本节点登记为这些 page
                # 的 provider，让后续别的节点也能从这里拉到。不传 session_id —
                # session 元数据由原 publisher 维护，避免拉取者引入不一致。
                if self.meta_server_public_fn is not None:
                    try:
                        self.meta_server_public_fn(
                            param_name=self.name,
                            layout_id=self.storages[0].get_group_layout_id(),
                            page_ids=matched_pids,
                        )
                    except Exception as exc:
                        logger.warning(
                            f"[{self.name}] publish-after-pull failed: {exc}"
                        )

            not_find_idx    = sorted(not_find_page_ids_map.values())
            upload_slots    = [ret_slots[i] for i in not_find_idx]
            upload_page_ids = [page_ids[i]  for i in not_find_idx]

        # ── Build final matched_page_ids / evict_slots ──
        matched_page_ids: List[int] = []
        for idx, page_id in enumerate(page_ids):
            if page_id in not_find_page_ids_map:
                break
            matched_page_ids.append(page_id)

        alloc_num_slots = ret_slots[-alloc_num:] if alloc_num > 0 else []
        evict_slots = (
            ret_slots[len(matched_page_ids):-alloc_num]
            if alloc_num > 0
            else ret_slots[len(matched_page_ids):]
        )
        ret_slots = ret_slots[:len(matched_page_ids)]

        if evict_slots:
            logger.warning(
                f"[{self.name}] prefix match error — freeing {len(evict_slots)} stale slots"
            )
            # evict_slots 是 match_or_alloc 计错前缀时分配的，用 req_id 释放
            self.storages[0].free_compute_refs(evict_slots, req_id)
            extra_slots, _ = self._offload(
                page_ids=[], alloc_num=len(evict_slots),
                blocking=blocking, timeout=timeout,
                req_id=req_id,
            )
            alloc_num_slots.extend(extra_slots)

        # ── Copy-on-write for last page ──
        if last_page_need_copy and page_ids:
            if len(matched_page_ids) == len(page_ids):
                release_slot = ret_slots[-1]
                copy_slot    = alloc_num_slots[0]
                alloc_num_slots = alloc_num_slots[1:]
                ret_slots = ret_slots[:-1] + [copy_slot]

                # 把 release_slot 的字节按 mirror group 拷到 copy_slot。
                # _groupwise_slot_copy 内部统一处理 TP/CP/PD：
                #   - TP/CP（每卡自成一组）：device i 的 release_slot → device i 的
                #     copy_slot，各卡自拷，绝不跨卡（取代旧 BUG-TP-CROSS-SHARD 的
                #     逐对 zip 分支）。
                #   - PD 镜像（多卡一组）：owner 卡为主源广播到组内各卡。owner 由
                #     发布时记录的 slot_writer_device 决定——PD 副本组只有一张卡
                #     真正写了字节，其余卡的 slot 是待覆盖的目标；如果 owner 兜底
                #     到 0，会用零字节覆盖真 KV（BUG-PD-CROSS-DEV）。
                _owner_idx = self.storages[0].slot_writer_device.get(release_slot, 0)
                _num_devs = len(self.storages[0].paged_memory_list)
                if _owner_idx >= _num_devs:
                    _owner_idx = 0
                _copy_done, _cross_dev_done = self._groupwise_slot_copy(
                    src_slot=release_slot, dst_slot=copy_slot, owner_idx=_owner_idx,
                )
                # copy_slot 继承 release_slot 的 writer 归属，供后续 PREFIX-SYNC 用。
                self.storages[0].slot_writer_device[copy_slot] = _owner_idx

                _dataflow_logger.debug(
                    f"[COW][{self.name}] release_slot={release_slot} owner_dev={_owner_idx} "
                    f"-> copy_slot={copy_slot} "
                    f"copy_count={_copy_done} cross_dev={_cross_dev_done}"
                )
                # copy-on-write: release_slot 的内容已复制到 copy_slot，释放其引用
                self.storages[0].free_compute_refs([release_slot], req_id)

                copy_page_id = page_ids[-1]
                if copy_slot_keep_old_page_id:
                    # 读场景（get_global_params / alloc_for_read）：copy_slot 承载的
                    # 就是"page_ids[-1] 的最新副本"，绑到旧 page_id 可以让并发读复用
                    # 该副本。compute_ref 同时建立，防止驱逐。
                    self.storages[0].occupy_slots_by_page_ids(
                        [copy_slot], [copy_page_id], cur_time, req_id=req_id)
                else:
                    # BUG-27 FIX: 写场景（append_to_global_parameters / alloc_global_params_by_page_ids）:
                    # 调用方接下来会写入新数据并 publish 为 new_page_id。copy_slot 不应保留
                    # "page_ids[-1]" 的绑定——否则：
                    #   1) 其他 req 通过旧 page_id 读到 copy_slot 会读到被新数据污染的内容
                    #   2) 后续 publish(copy_slot, new_page_id) 因 ref.page_id!=new_page_id
                    #      被 publish 内部 error continue 丢弃，新 page_id 不进 page_id_to_slot
                    #      map，后续 match_and_evict 查 new_page_id 将 MISS。
                    # 修复：只登记 compute_ref 防驱逐，page_id 保持 None，由调用方后续 publish
                    # 建立正确的 new_page_id → copy_slot 映射。
                    with self.storages[0]._lock:
                        _ref = self.storages[0].slot_refs.get(copy_slot)
                        if _ref is not None:
                            # match_or_alloc 内部分配 copy_slot 时 page_id 应为 None；
                            # 防御性清理以防未来改动引入残留
                            if _ref.page_id is not None:
                                self.storages[0].page_id_to_slot.pop(_ref.page_id, None)
                                _ref.page_id = None
                            _ref.compute_ref_ids.add(req_id)
                            _ref.last_access_time = cur_time
                            self.storages[0].page_id_is_none_slots[copy_slot] = None
                    logger.debug(
                        f"[{self.name}] match_or_alloc: copy_slot={copy_slot} "
                        f"kept unbound (page_id=None) for write path, req_id={req_id}"
                    )
            else:
                # 无全匹配时，明余的 copy slot 直接释放
                self.storages[0].free_compute_refs([alloc_num_slots[-1]], req_id)
                alloc_num_slots = alloc_num_slots[:-1]

        ret_slots.extend(alloc_num_slots)

        if last_page_need_copy and page_ids:
            alloc_num -= 1

        assert len(ret_slots) == len(page_ids) + alloc_num, (
            f"[{self.name}] slot count mismatch: "
            f"{len(ret_slots)} != {len(page_ids)} + {alloc_num}"
        )

        # PREFIX-SYNC（同进程跨卡数据同步）：对命中的 prefix slot，在 mirror group
        # 内把 owner 卡的字节同步到组内其它卡，让同进程另一 device 直接读到，免走
        # transfer_engine。统一走 _groupwise_slot_copy，不区分模式——
        #   - 任意「不同卡持有相同逻辑数据」的组（不限于 PD）都在组内同步；
        #   - 各卡自成一组（TP 不同 head / CP 不同 page）时组内仅一员，src==dst 且
        #     data_ptr 相同，自动跳过，零副作用。
        # 因此无需任何 has_pd_mirror 之类的特化判断。
        if matched_page_ids:
            prefix_slots = ret_slots[:len(matched_page_ids)]
            num_devs = len(self.storages[0].paged_memory_list)
            owners = [
                min(self.storages[0].slot_writer_device.get(s, 0), num_devs - 1)
                for s in prefix_slots
            ]
            px_copy = 0
            px_cross = 0
            for s, owner_idx in zip(prefix_slots, owners):
                c, x = self._groupwise_slot_copy(src_slot=s, dst_slot=s, owner_idx=owner_idx)
                px_copy += c
                px_cross += x
            if prefix_slots:
                logger.info(
                    f"[PREFIX-SYNC][{self.name}] slots={prefix_slots} owners={owners} "
                    f"copy_count={px_copy} cross_dev={px_cross}"
                )

        if return_tensor or return_alloc_info:
            tensor_map = PagedMemory.gen_page_memory_map(
                self.storages[0].paged_memory_list, ret_slots,
                sub_names_list=sub_names_list,
                return_alloc_info=return_alloc_info,
            )
            return matched_page_ids, ret_slots, tensor_map

        return matched_page_ids, ret_slots

    # ==================================================================
    # Public: publish / free
    # ==================================================================

    def publish(
        self,
        slot_ids: Union[List[int], int],
        page_ids: Union[List[int], int],
        session_id: str = None,
        prefix_len: int = None,
        end_len: int = None,
        writer_device_key: Optional[Union[str, int]] = None,
    ) -> None:

        meta_server_public_fn = None
        if self.meta_server_public_fn is not None:
            assert session_id is not None and prefix_len is not None and end_len is not None
            meta_server_public_fn = partial(self.meta_server_public_fn, session_id=session_id, start_len=prefix_len, end_len=end_len, page_size=self.page_size)
        """Publish slots to cache (release compute refs in L1)."""
        # BUG-PD-CROSS-DEV: 把 client 传来的 writer device 描述符翻译成
        # paged_memory_list 下标，交给 LevelStorage.publish 落到
        # slot_writer_device。COW/PREFIX-SYNC 会按 slot 查询这个 owner，
        # 避免设备 0 的零字节反向覆盖真正持有 KV 的那张卡。
        writer_device_index = self._resolve_writer_device_index(writer_device_key)
        self.storages[0].publish(
            slot_ids, page_ids,
            meta_server_public_fn=meta_server_public_fn,
            writer_device_index=writer_device_index,
        )

    def _resolve_writer_device_index(
        self, hint: Optional[Union[str, int]]
    ) -> Optional[int]:
        """把 client 传过来的 writer device 描述符翻译成 paged_memory_list 下标。

        - ``None`` → 返回 None（调用方不知道，保持旧行为，COW/PREFIX-SYNC 兜底
          到 owner=0）
        - ``int`` → 直接当作下标（要求调用方确知索引；越界返回 None）
        - ``"device:<N>"`` / ``"cuda:<N>"`` / ``"cuda"`` → 物理 device ordinal，
          在 ``paged_memory_list[i].device`` 里匹配（device 注册时通常是
          ``"cuda:N"`` 字符串，也兼容 ``torch.device`` 对象）。
        - 匹配不上 → 返回 None。
        """
        if hint is None:
            return None
        paged_list = self.storages[0].paged_memory_list
        if isinstance(hint, int):
            return hint if 0 <= hint < len(paged_list) else None
        if not isinstance(hint, str):
            return None
        s = hint.strip().lower()
        if s.startswith("device:"):
            try:
                phys = int(s.split(":", 1)[1])
            except ValueError:
                return None
        elif s.startswith("cuda:"):
            try:
                phys = int(s.split(":", 1)[1])
            except ValueError:
                return None
        elif s == "cuda":
            phys = 0
        else:
            return None
        for i, pm in enumerate(paged_list):
            dev = pm.device
            if isinstance(dev, torch.device):
                if dev.type == "cuda" and (dev.index or 0) == phys:
                    return i
            elif isinstance(dev, str):
                d = dev.strip().lower()
                if d == f"cuda:{phys}" or d == f"device:{phys}":
                    return i
                if phys == 0 and d == "cuda":
                    return i
            elif isinstance(dev, int):
                if dev == phys:
                    return i
        return None

    def _mark_req_id_released(self, req_id: Optional[str]) -> None:
        """Best-effort: record *req_id* as having been precisely released.

        ``lease.__exit__`` consults this set to skip the O(N) fallback scan
        when a precise free already ran.
        """
        if req_id is None:
            return
        with self._released_req_ids_lock:
            # Move to end for LRU semantics; evict oldest when over cap.
            if req_id in self._released_req_ids:
                self._released_req_ids.move_to_end(req_id)
            else:
                self._released_req_ids[req_id] = None
                while len(self._released_req_ids) > self._released_req_ids_cap:
                    self._released_req_ids.popitem(last=False)

    def _was_req_id_released(self, req_id: Optional[str]) -> bool:
        if req_id is None:
            return False
        with self._released_req_ids_lock:
            return req_id in self._released_req_ids

    def free_slots(self, slots: List[int], req_id: str) -> None:
        """Release compute reference *req_id* for each slot in *slots*.

        Discards *req_id* from each slot's ``compute_ref_ids``.
        """
        self.storages[0].free_compute_refs(slots, req_id)
        self._mark_req_id_released(req_id)

    def free_page_ids(self, page_ids: List[int], req_id: str) -> None:
        """Release compute reference *req_id* for each page_id in *page_ids*.

        Discards *req_id* from each matching slot's ``compute_ref_ids``.
        """
        self.storages[0].free_compute_refs_by_page_ids(page_ids, req_id)
        self._mark_req_id_released(req_id)

    def free_all_by_req_id(self, req_id: str) -> int:
        """兜底释放：扫描 L1 storage 所有 slot，清除 *req_id* 的引用。

        用于异常路径下 page_ids 不可得、但必须保证 *req_id* 不留下任何悬挂
        引用的场景（如预加载 worker 中 page_ids 查询失败）。

        常规流程应使用 :meth:`free_slots` / :meth:`free_page_ids`；这里是
        O(slot 总数) 的兜底扫描，仅应在异常回收路径调用。

        Returns:
            实际清除引用的 slot 数量。
        """
        return self.storages[0].free_all_compute_refs_by_req_id(req_id)

    @contextmanager
    def lease(self, req_id: str):
        """RAII 风格租约：退出 with 块时自动 free_all_by_req_id(req_id)。

        参考 dynamo-main/lib/kvbm-logical/src/pools/inactive/mod.rs 的
        ``return_fn`` 模式——通过确定性的生命周期管理避免"忘记释放"。

        典型用法::

            req_id = uuid.uuid4().hex
            with slots_manager.lease(req_id):
                result = self.get_global_params(..., req_id=req_id, ...)
                # 即使这里抛异常、或调用方 continue 跳出，
                # with 块退出时也会自动兜底释放所有以 req_id 占用的引用。

        注意：lease 仅作为安全网。调用方若已知精确 page_ids/slots，
        应继续调用 free_page_ids/free_slots 来精确释放；此时 lease 退出
        时会通过 _released_req_ids 快速路径跳过 O(slot 总数) 的兜底扫描。
        """
        try:
            yield req_id
        finally:
            try:
                # Fast-path: 如果已经通过 free_slots/free_page_ids 精确释放过，
                # 跳过 O(N) 扫描。对高并发 alloc 场景下 lease 退出不再阻塞分配。
                if self._was_req_id_released(req_id):
                    logger.debug(
                        f"[lease] req_id={req_id} fast-path skip (precise free done)"
                    )
                    return
                cleared = self.free_all_by_req_id(req_id)
                if cleared:
                    logger.debug(
                        f"[lease] req_id={req_id} auto-released {cleared} slot(s)"
                    )
            except Exception as _e:
                logger.error(
                    f"[lease] auto-release failed for req_id={req_id}: {_e}",
                    exc_info=True,
                )

    # ==================================================================
    # Public: transfer helpers
    # ==================================================================

    def search_for_transfer(
        self,
        search_info: Dict[str, Any],
        task_id: Optional[str] = None,
    ) -> Tuple[Dict, Dict, str]:
        """
        Find tensors for *search_info* across all tiers and mark them as
        *uploading* to prevent concurrent eviction.

        Parameters
        ----------
        task_id:
            标识本次传输任务的 ID，用于配对后续 :meth:`free_for_transfer` 调用。
            若为 ``None``，将自动生成。

        Returns
        -------
        (ret_tensor_map, ret_level_storage_slot, task_id)
            *task_id* 是本次传输任务的标识符，必须传入配对的 :meth:`free_for_transfer`。
        """
        if task_id is None:
            task_id = uuid.uuid4().hex
        ret_tensor_map: Dict[int, Dict] = defaultdict(dict)
        ret_level_storage_slot: Dict[str, List[int]] = defaultdict(list)
        page_ids_set = set(search_info.keys())

        for storage in self.storages:
            page_slot_map = storage.search_for_transfer(list(page_ids_set), task_id=task_id)
            ret_level_storage_slot[storage.storage_level] = list(
                page_slot_map.values())

            for page_id, slot_id in page_slot_map.items():
                assert page_id in search_info
                # JSON 序列化把所有 tuple 退化成 list，归一化后再比较；同时也保护
                # 调用方本地直接传 list 的情况。本地 ``key_slice`` 来自
                # PagedMemory.gen_page_memory_map（始终是 tuple），归一化后等价。
                sub_names_tuple = _normalize_seq_to_tuple(
                    search_info[page_id]["sub_names_tuple"]
                )
                sub_slice_tuple = _normalize_seq_to_tuple(
                    search_info[page_id]["sub_slice_tuple"]
                )
                # 每个 PagedMemory 的 sub_name_tensor_map 用本 PagedMemory 自己
                # 注册时的笛卡尔积 key（如 history_input_embs 的 ('history_input_embs',)
                # 或 kv_cache 第 0 层的 ('kv_buffer', '0')）。直接把跨 LayoutMeta
                # union 出来的 sub_names_tuple 当 sub_names_list 喂给 get_slice_tensor
                # 会被再做一次跨 PagedMemory 的笛卡尔积，命中率极低。
                # 解法：传 sub_names_list=None，让每个 PagedMemory 用自身的
                # sub_name_combinations。slice_names_list 同样传 None，对应
                # gen_page_memory_map 产出的 key_slice = (PAGE_MEMORY_DEFAULT_KEY,)。
                # sender 端 _global_params_search_and_copy 也应用 ('__OMNI_FLOW_FULL__',)
                # 作 sub_slice_tuple，两侧才能对齐。
                tensor_map = PagedMemory.gen_page_memory_map(
                    storage.paged_memory_list, [slot_id],
                    sub_names_list=None,
                )
                for (key_sub, key_slot, key_slice), tensor_list in tensor_map.items():
                    assert sub_slice_tuple == key_slice, (
                        f"sub_slice_tuple mismatch: {sub_slice_tuple} vs {key_slice}"
                    )
                    assert key_slot == slot_id
                    if not tensor_list:
                        continue
                    # TP>=2 时同 slot 下 paged_memory_list 每张卡各返回一个 tensor,
                    # sender (memory_pool._global_params_search_and_copy) 已按 rank 独立
                    # 编码 data_ptr,这里同样按 rank 展开,让 batch_copy 时 rank i 对
                    # rank i 精确 lookup。key 从 2 元组 (sub, slice) 扩为 3 元组
                    # (sub, slice, rank) —— 与 sender wire format 严格对齐。
                    for rank, t in enumerate(tensor_list):
                        ret_tensor_map[page_id][(key_sub, key_slice, rank)] = t
                page_ids_set.discard(page_id)

            if not page_ids_set:
                break

        return ret_tensor_map, ret_level_storage_slot, task_id

    def free_for_transfer(
        self,
        level_storage_slot: Dict[str, List[int]],
        task_id: Optional[str] = None,
    ) -> None:
        """
        Clear *uploading* task flags after a transfer is complete.

        Parameters
        ----------
        task_id:
            与 :meth:`search_for_transfer` 配对的任务 ID。
        """
        for storage in self.storages:
            if storage.storage_level in level_storage_slot:
                storage.free_for_transfer(
                    level_storage_slot[storage.storage_level],
                    task_id=task_id,
                )

    # ==================================================================
    # Statistics
    # ==================================================================

    def get_frequency_stats(self) -> List[Dict[str, Any]]:
        """Return hot/cold tier distribution for all storage levels."""
        return [storage.get_frequency_stats() for storage in self.storages]

    @property
    def page_size(self) -> int:
        if self.storages:
            return self.storages[0].page_size
        return 0

    def get_stats(self) -> Dict[str, Any]:
        """Return a detailed snapshot of pool utilisation and reference counts.

        Lock-hold time is reduced to a primitive snapshot; all aggregation
        (sums, counts) runs outside ``storage._lock`` so concurrent
        match_or_alloc / publish are not blocked by O(N) arithmetic.
        """
        stats: Dict[str, Any] = {"name": self.name, "storages": []}
        for storage in self.storages:
            # 内联 tier_counts 计算避免在持有 storage._lock 时再调用
            # storage.get_frequency_stats()——后者也获取同一把非重入锁 -> 死锁。
            with storage._lock:
                # Phase 1: 仅做 O(N) 的 list 快照；不做聚合。
                compute_ref_counts = [
                    len(r.compute_ref_ids) for r in storage.slot_refs.values()
                ]
                evictable_flags = [r.can_evict() for r in storage.slot_refs.values()]
                tier_counts = [len(t) for t in storage._multi_lru._tiers]
                total_slots = storage.total_slots
                free_slot_count = len(storage.free_slots)
                storage_level = storage.storage_level
            # Phase 2: 聚合在锁外完成。
            total_compute_refs = sum(compute_ref_counts)
            evictable_count = sum(evictable_flags)
            stats["storages"].append({
                "storage_level":    storage_level,
                "total_slots":      total_slots,
                "free_slots":       free_slot_count,
                "used_slots":       total_slots - free_slot_count,
                "total_compute_refs": total_compute_refs,
                "evictable_count":  evictable_count,
                "frequency_tiers":  tier_counts,
            })
        return stats
