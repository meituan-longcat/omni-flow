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
     • **PyTorch path** (fallback): metadata-driven reshape/permute plus a
       single ``copy_`` into the target buffer. Shape mismatches fail before
       any destination write; dimensions are never guessed from a tensor.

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
  L1 page: ``(T, *mid_shape, *slice_shape, *post_shape)``
  Codec view: ``(T, no, nh, hd)``
  L2/L3 universal view: ``(nh, 1, no, T, hd)``

  where:
    no = product(mid_shape), nh = product(slice_shape),
    hd = product(post_shape), T = page_size.

  Example: Qwen KV uses ``(T, 1, 8, 128)``.  The axes come from
  ``LayoutMeta``; physical tensor rank or convenient K/V examples are not an
  inference contract.
"""

import ctypes as _ctypes
import os
from contextlib import contextmanager
from functools import partial
from math import prod
import threading
import time
import uuid
from collections import defaultdict, OrderedDict, deque
from typing import Callable, Optional, Dict, Tuple, List, Any, Union, Set
from dataclasses import dataclass, field
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
import torch

from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
from omni_flow.data_flow.global_params_memory_pool.transfer_plan import (
    TransferOp,
    TransferPlan,
    build_transfer_plan,
    logical_memory_key,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TRANSFER_DIAGNOSTICS_TASK_KEY,
    TransferBatchDiagnostics,
    TransferAdmissionBusy,
    TransferDeadlineExceeded,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferState,
    TransferTask,
    WatermarkOffloadController,
    WatermarkPolicy,
    WatermarkSnapshot,
    transfer_diagnostics_enabled,
)
from omni_flow.data_flow.global_params_memory_pool.upload_presence import (
    PageKey as UploadPageKey,
    UploadOutcome,
    UploadOutcomeStatus,
    UploadPresenceRegistry,
)
from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
    need_layout_conversion,
    BlockLayout,
    memcpy_batch_async,
    memcpy_batch_by_ptr_async,
    vectorized_copy_kernel,
    universal_to_blocks_kernel,
    _NullContext,
    # private helpers used for zero-copy kernel calls
    _KernelLib,
    _torch_dtype_to_kvbm_int,
    _block_to_universal_torch,
    _make_device_ptr_tensor,
    _wait_for_cuda_stream_dependencies,
)

from omni_flow.utils import logging
logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.slots_manager")


def _provider_conflict_monotonic() -> float:
    return time.monotonic()


def _sleep_provider_conflict_retry(delay: float) -> None:
    time.sleep(delay)


def _transfer_diagnostic_from_context(context) -> Optional[TransferBatchDiagnostics]:
    if context is None:
        return None
    task = getattr(context, "task", None)
    metadata = getattr(task, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    diagnostic = metadata.get(TRANSFER_DIAGNOSTICS_TASK_KEY)
    return (
        diagnostic
        if isinstance(diagnostic, TransferBatchDiagnostics)
        else None
    )


def _storage_page_nbytes(storage) -> int:
    """Compute bytes per logical page without materializing tensor views."""

    total = 0
    for memory in getattr(storage, "paged_memory_list", ()):
        layout = memory.layout_meta
        sub_name_shape = getattr(
            memory,
            "sub_name_shape",
            tuple(len(values) for values in layout.sub_names_list),
        )
        slice_shape = getattr(
            memory,
            "slice_shape",
            tuple(len(values) for values in layout.slice_names_list),
        )
        element_size_bytes = getattr(memory, "element_size_bytes", None)
        if element_size_bytes is None:
            dtype = layout.dtype
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype.replace("torch.", ""))
            element_size_bytes = torch.empty((), dtype=dtype).element_size()
        total += (
            prod(sub_name_shape)
            * int(layout.page_size)
            * prod(layout.mid_shape)
            * prod(slice_shape)
            * prod(layout.post_shape)
            * int(element_size_bytes)
        )
    return max(0, int(total))


def _fixed_staging_upload_wave_pages(storage, staging_pool) -> int:
    """Bound one physical upload wave by a fixed staging-device arena.

    A TP/layout conversion can retain both its native wire representation and
    canonical permutation representation until the remote batch is fenced.
    Conservatively charge twice the complete physical L1 page footprint and
    round each page independently to staging chunks.  The calculation uses
    layout metadata only; queued upload intents never capture requester tensor
    views, slots, or raw addresses.

    The caller deliberately bypasses this helper when no staging pool exists,
    preserving the legacy single physical batch.  A missing/incomplete schema
    fails closed to one page so the actual planner reports any oversize page
    without first creating a multi-page self-wait.
    """

    if staging_pool is None:
        return 1
    page_nbytes = _storage_page_nbytes(storage)
    chunk_bytes = max(
        1, int(getattr(staging_pool, "chunk_bytes", 0) or 0))
    chunk_count = max(
        0, int(getattr(staging_pool, "chunk_count", 0) or 0))
    if page_nbytes <= 0 or chunk_count <= 0:
        return 1
    chunks_per_page = max(
        1,
        (2 * int(page_nbytes) + chunk_bytes - 1) // chunk_bytes,
    )
    capacity_pages = max(1, chunk_count // chunks_per_page)
    configured_cap = int(os.environ.get(
        "OMNI_FLOW_REMOTE_STAGING_MAX_PAGES_PER_WAVE", "0"
    ))
    if configured_cap > 0:
        capacity_pages = min(capacity_pages, configured_cap)
    return max(1, capacity_pages)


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

    def iter_candidates(self):
        """Yield candidates cold-first without imposing a scan window.

        Callers still decide whether a tracked page is currently evictable.
        Keeping the traversal lazy lets an allocator skip an arbitrary number
        of pinned cold pages and stop as soon as it has enough usable victims,
        without materialising the complete LRU on the common path.

        The owning ``LevelStorage`` lock must remain held for the duration of
        iteration, just as it does for :meth:`evict_candidates`.
        """
        for tier in self._tiers:
            yield from tier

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


@dataclass
class _IncomingSlotSnapshot:
    """Metadata needed to roll back one destination-slot reservation."""

    slot_id: int
    old_ref: SlotRef
    old_valid_locations: Optional[Set[int]]
    was_page_id_none: bool
    was_free: bool


class _TransferCompletionUnknownError(RuntimeError):
    """A launched transfer has no trustworthy physical completion result.

    The allocator may roll back logical/request ownership, but it must retain
    the I/O marker that quarantines every address which could still be touched.
    Presence waiters therefore need a typed UNKNOWN result rather than a
    generic retryable failure.
    """


class _TransferFenceError(_TransferCompletionUnknownError):
    """The executor cannot prove that in-flight DMA has stopped.

    Callers must leave both endpoints quarantined instead of rolling slots back
    into an allocator that could reuse their storage.
    """


class _LayoutSchemaChangedError(RuntimeError):
    """A transfer was prepared against a superseded PagedMemory schema."""


class _ProviderMetadataRejectedError(RuntimeError):
    """Redis ACKed an ensure-absent request but rejected some page victims."""


class OffloadTimeoutError(TimeoutError):
    """An offload timed out after allocator state was made safe again."""

    def __init__(
        self, message: str, *, expected_backpressure: bool = False,
    ) -> None:
        self.expected_backpressure = bool(expected_backpressure)
        super().__init__(message)


class _AlternateProviderBackpressureError(TransferDeadlineExceeded):
    """The strict commit could not retain another live complete provider."""


def _is_alternate_provider_backpressure(
    error: Optional[BaseException],
) -> bool:
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _AlternateProviderBackpressureError):
            return True
        current = current.__cause__ or current.__context__
    return False


class PartialResidencyError(RuntimeError):
    """A canonical L1 page does not cover the requested physical locations.

    ``retryable`` is true only when a fresh remote metadata lookup completed
    safely but did not yet expose a complete provider set.  Local topology
    incompatibility by itself is permanent and therefore is not retryable.
    """

    def __init__(
        self,
        *,
        page_id: Optional[int],
        slot_id: int,
        target_locations: Set[int],
        valid_locations: Set[int],
        retryable: bool,
        detail: str,
    ) -> None:
        self.page_id = page_id
        self.slot_id = int(slot_id)
        self.target_locations = frozenset(int(i) for i in target_locations)
        self.valid_locations = frozenset(int(i) for i in valid_locations)
        self.retryable = bool(retryable)
        super().__init__(
            f"partial L1 residency page_id={page_id} slot={slot_id} "
            f"target_locations={sorted(self.target_locations)} "
            f"valid_locations={sorted(self.valid_locations)} "
            f"retryable={self.retryable}: {detail}"
        )


@dataclass
class _ProviderMetadataCall:
    """One ordered call executed by the provider metadata reconciler."""

    callback: Callable[[], Any]
    description: str
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Optional[BaseException] = None


class _RemoteUploadCompletionUnknownError(_TransferCompletionUnknownError):
    """A remote writer may have started but did not report a safe terminal."""


def _is_safe_upload_timeout(error: Optional[BaseException]) -> bool:
    """Recognize wrapped timeouts, excluding an unknown physical completion."""

    seen = set()
    saw_timeout = False
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _TransferCompletionUnknownError):
            return False
        if isinstance(current, TimeoutError):
            saw_timeout = True
        current = current.__cause__ or current.__context__
    return saw_timeout


def _parse_bool_config(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in {
        "0", "1", "false", "true", "no", "yes", "off", "on",
    }:
        raise ValueError(f"{name} must be a boolean")
    return normalized in {"1", "true", "yes", "on"}


@dataclass
class _RequestTxnLockEntry:
    """One transient same-request serialization entry."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0


@dataclass(frozen=True)
class _LayoutTransferSpec:
    """Exact L1 block axes derived from one ``LayoutMeta``.

    A PagedMemory page has physical shape ``[T, *mid, *slice, *post]``.
    SGLang's current KV registration uses ``mid=(1,)``, ``slice=(num_heads,)``
    and ``post=(head_dim,)``; for example Qwen is ``[64, 1, 8, 128]``.
    The old converter treated ``len(slice_names_list[0])`` as the outer axis
    and therefore rejected that real layout (``1 != 8``).  Keep the complete
    metadata in the codec so no tensor axis is inferred from a convenient
    rank-4 example.
    """

    page_size: int
    mid_shape: Tuple[int, ...]
    slice_shape: Tuple[int, ...]
    post_shape: Tuple[int, ...]
    num_outer: int
    num_heads: int
    head_dim: int
    l1_shape: Tuple[int, ...]

    @classmethod
    def from_paged_memory(
        cls, paged_memory: PagedMemory,
    ) -> "_LayoutTransferSpec":
        meta = paged_memory.layout_meta
        page_size = int(meta.page_size)
        mid_shape = tuple(int(value) for value in (meta.mid_shape or ()))
        slice_shape = tuple(
            len(row) for row in (meta.slice_names_list or ()))
        post_shape = tuple(int(value) for value in (meta.post_shape or ()))
        all_dims = (page_size, *mid_shape, *slice_shape, *post_shape)
        if any(value <= 0 for value in all_dims):
            raise RuntimeError(
                f"invalid layout dimensions for tier transfer: {all_dims}"
            )
        num_outer = int(prod(mid_shape)) if mid_shape else 1
        num_heads = int(prod(slice_shape)) if slice_shape else 1
        head_dim = int(prod(post_shape)) if post_shape else 1
        return cls(
            page_size=page_size,
            mid_shape=mid_shape,
            slice_shape=slice_shape,
            post_shape=post_shape,
            num_outer=num_outer,
            num_heads=num_heads,
            head_dim=head_dim,
            l1_shape=all_dims,
        )


@dataclass(frozen=True)
class _LayoutSchemaSnapshot:
    """One atomic view of a LevelStorage's registered tensor schema."""

    paged_memories: Tuple[PagedMemory, ...]
    layout_metas: Tuple[LayoutMeta, ...]
    valid_locations: frozenset[int]
    group_layout_id: str
    epoch: int


class _AcquisitionJournal:
    """Call-scoped journal for slot/ref/I/O acquisitions.

    ``match_or_alloc`` is a transaction from the allocator's point of view:
    an exception must release only resources acquired by that invocation.  In
    particular, ``req_id`` may already own a cache hit before the call starts,
    so a broad ``free_all_compute_refs_by_req_id`` rollback is incorrect.

    Entries are intentionally retained after their normal release/commit.
    Rollback operations are idempotent and inspect the current ``SlotRef``;
    this keeps the hot path small while still covering exceptions raised late
    in COW, residency completion, or tensor-map construction.
    """

    _IO_FIELDS = {
        "loading": "loading_task_ids",
        "offloading": "offloading_task_ids",
        "uploading": "uploading_task_ids",
    }

    def __init__(self) -> None:
        self._compute_refs: List[Tuple[Any, int, str]] = []
        self._compute_keys: Set[Tuple[int, int, str]] = set()
        self._fresh_reservations: List[Tuple[Any, int]] = []
        self._fresh_keys: Set[Tuple[int, int]] = set()
        self._io_markers: List[Tuple[Any, int, str, str]] = []
        self._io_keys: Set[Tuple[int, int, str, str]] = set()
        self._quarantined_io_keys: Set[Tuple[int, int, str, str]] = set()
        # Meta eviction approval is currently destructive: the Redis callback
        # removes this provider from cprov while the tier cascade is still in
        # planning. Keep compensations in the same call-scoped journal so a
        # later planning/copy/fence failure cannot leave a still-resident page
        # invisible in Redis. Callbacks run after local rollback, allowing
        # them to reconcile against final slot maps.
        self._metadata_rollback_callbacks: List[Callable[[], None]] = []
        self._active = True

    def acquire_compute_ref_locked(
        self, storage: Any, slot_id: int, req_id: str,
    ) -> bool:
        """Add and journal a ref iff it was absent before this call.

        The caller must hold ``storage._lock`` (or its condition lock).
        Returns whether this invocation added the membership.
        """

        ref = storage.slot_refs[slot_id]
        if req_id in ref.compute_ref_ids:
            return False
        ref.compute_ref_ids.add(req_id)
        key = (id(storage), slot_id, req_id)
        if key not in self._compute_keys:
            self._compute_keys.add(key)
            self._compute_refs.append((storage, slot_id, req_id))
        return True

    def record_compute_ref_locked(
        self, storage: Any, slot_id: int, req_id: str,
    ) -> None:
        """Journal a membership just installed by an atomic SlotRef replace."""

        key = (id(storage), slot_id, req_id)
        if key not in self._compute_keys:
            self._compute_keys.add(key)
            self._compute_refs.append((storage, slot_id, req_id))

    def record_fresh_reservations_locked(
        self, storage: Any, slot_ids: List[int],
    ) -> None:
        """Record slots removed from ``free_slots`` by this call."""

        for slot_id in slot_ids:
            key = (id(storage), slot_id)
            if key not in self._fresh_keys:
                self._fresh_keys.add(key)
                self._fresh_reservations.append((storage, slot_id))

    def record_io_marker_locked(
        self, storage: Any, slot_id: int, kind: str, task_id: str,
    ) -> None:
        if kind not in self._IO_FIELDS:
            raise ValueError(f"unknown I/O marker kind: {kind}")
        key = (id(storage), slot_id, kind, task_id)
        if key not in self._io_keys:
            self._io_keys.add(key)
            self._io_markers.append((storage, slot_id, kind, task_id))

    def quarantine_io_marker(
        self, storage: Any, slot_id: int, kind: str, task_id: str,
    ) -> None:
        """Keep a lease during rollback when transfer completion is unknown."""

        self._quarantined_io_keys.add(
            (id(storage), slot_id, kind, task_id))

    def record_metadata_rollback(self, callback: Callable[[], None]) -> None:
        """Register an idempotent control-plane compensation for this call."""

        if not callable(callback):
            raise TypeError("metadata rollback callback must be callable")
        self._metadata_rollback_callbacks.append(callback)

    @staticmethod
    def _return_idle_unbound_locked(storage: Any, slot_id: int) -> None:
        ref = storage.slot_refs.get(slot_id)
        if (ref is not None and ref.page_id is None and ref.can_evict()
                and slot_id not in storage.free_slots):
            storage.page_id_is_none_slots[slot_id] = None
            storage.slot_valid_locations.pop(slot_id, None)
            storage.free_slots.append(slot_id)

    def rollback(self) -> None:
        if not self._active:
            return
        self._active = False

        by_storage: Dict[int, Dict[str, Any]] = {}
        for storage, slot_id, kind, task_id in self._io_markers:
            entry = by_storage.setdefault(
                id(storage), {"storage": storage, "io": [], "refs": [], "fresh": []})
            entry["io"].append((slot_id, kind, task_id))
        for storage, slot_id, req_id in self._compute_refs:
            entry = by_storage.setdefault(
                id(storage), {"storage": storage, "io": [], "refs": [], "fresh": []})
            entry["refs"].append((slot_id, req_id))
        for storage, slot_id in self._fresh_reservations:
            entry = by_storage.setdefault(
                id(storage), {"storage": storage, "io": [], "refs": [], "fresh": []})
            entry["fresh"].append(slot_id)

        # A stable order avoids lock-order inversions if rollback ever grows to
        # cover a resource spanning more than one storage at once.
        for _storage_id in sorted(by_storage):
            entry = by_storage[_storage_id]
            storage = entry["storage"]
            with storage._slot_available_cond:
                for slot_id, kind, task_id in entry["io"]:
                    key = (id(storage), slot_id, kind, task_id)
                    if key in self._quarantined_io_keys:
                        continue
                    ref = storage.slot_refs.get(slot_id)
                    if ref is not None:
                        getattr(ref, self._IO_FIELDS[kind]).discard(task_id)
                for slot_id, req_id in entry["refs"]:
                    ref = storage.slot_refs.get(slot_id)
                    if ref is not None:
                        ref.compute_ref_ids.discard(req_id)
                for slot_id, _req_id in entry["refs"]:
                    self._return_idle_unbound_locked(storage, slot_id)
                for slot_id in entry["fresh"]:
                    self._return_idle_unbound_locked(storage, slot_id)
                storage._slot_available_cond.notify_all()

        metadata_errors = []
        for callback in self._metadata_rollback_callbacks:
            try:
                callback()
            except BaseException as exc:
                metadata_errors.append(exc)
                logger.exception(
                    "metadata compensation failed during transfer rollback"
                )
        if metadata_errors:
            # Local rollback is already complete and every compensation was
            # attempted.  Strict mode must nevertheless expose failure to the
            # caller; Python exception chaining preserves the original
            # transfer error which caused rollback.
            raise RuntimeError(
                f"{len(metadata_errors)} provider metadata compensation(s) "
                "failed after local transfer rollback"
            ) from metadata_errors[0]

    def commit(self) -> None:
        self._active = False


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
    The L1 tensor is validated against the full ``LayoutMeta`` shape
    ``(T, *mid, *slice, *post)`` and viewed as ``(T, no, nh, hd)``.  Lower
    tiers store the same bytes through a ``(nh, 1, no, T, hd)`` universal
    view.  ``no``, ``nh`` and ``hd`` are products of the corresponding
    metadata axes; they are never inferred from a physical tensor rank.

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

    Any shape/dtype/contiguity mismatch is rejected by transfer preflight
    before the first write.  There is deliberately no heuristic safe path.
    """

    # ------------------------------------------------------------------
    # offload direction: L1 NHD block-stack → L2/L3 universal
    # ------------------------------------------------------------------

    @classmethod
    def block_to_universal_batch(
        cls,
        tensor_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        spec: _LayoutTransferSpec,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """Convert a homogeneous bucket with one transform per bounded chunk.

        Qwen3-VL contributes dozens of K/V components for every evicted page.
        Calling the PyTorch fallback once per component creates one temporary
        and one permutation kernel for each of them.  Stack already-permuted
        views instead: PyTorch materializes the complete universal-layout
        chunk in one operation, after which only the unavoidable copies into
        the independently allocated lower-tier page views remain.

        The temporary budget is bounded because a single request can contain
        thousands of page/component pairs.  CUDA temporaries are recorded on
        the copy stream so the caching allocator cannot recycle them before
        the executor's host fence.
        """

        if not tensor_pairs:
            return True
        nt, no, nh, hd = (
            spec.page_size,
            spec.num_outer,
            spec.num_heads,
            spec.head_dim,
        )
        try:
            cls._validate_batch_pairs(tensor_pairs, spec, offload=True)
            pairs_per_chunk = cls._pairs_per_chunk(tensor_pairs[0][0])
            for begin in range(0, len(tensor_pairs), pairs_per_chunk):
                chunk = tensor_pairs[begin:begin + pairs_per_chunk]
                cuda_tensor = next(
                    (tensor for pair in chunk for tensor in pair
                     if tensor.is_cuda),
                    None,
                )
                active_stream = cls._active_stream(cuda_tensor, stream)
                ctx = (torch.cuda.stream(active_stream)
                       if active_stream is not None else _NullContext())
                with ctx:
                    universal_batch = torch.stack([
                        l1_tensor.reshape(nt, no, nh, hd)
                        .permute(2, 1, 0, 3)
                        .unsqueeze(1)
                        for l1_tensor, _lower_tensor in chunk
                    ])
                    for index, (_l1_tensor, lower_tensor) in enumerate(chunk):
                        lower_tensor.reshape(nh, 1, no, nt, hd).copy_(
                            universal_batch[index], non_blocking=True)
                    cls._record_stream(universal_batch, active_stream)
            return True
        except Exception as exc:
            logger.debug(
                f"[block_to_universal_batch] conversion failed ({exc})"
            )
            return False

    @classmethod
    def block_to_universal(
        cls,
        l1_tensor: torch.Tensor,
        l2_tensor: torch.Tensor,
        spec: _LayoutTransferSpec,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Convert one L1 block-stack tensor into the pre-allocated *l2_tensor*.

        Returns ``True`` if conversion succeeded in-place (l2_tensor updated).
        Returns ``False`` if the validated conversion cannot be executed.

        Steps
        -----
        1. Read codec axes from ``spec``.
        2. Verify exact shape/size/dtype compatibility.
        3. Try CUDA kernel, then the metadata-driven PyTorch path.
        """
        no = spec.num_outer
        nh = spec.num_heads
        hd = spec.head_dim
        nt = spec.page_size
        nl = 1

        try:
            if tuple(l1_tensor.shape) != spec.l1_shape:
                return False

            expected_numel = nh * nl * no * nt * hd

            if not (l2_tensor.is_contiguous()
                    and l2_tensor.numel() == expected_numel
                    and l2_tensor.dtype == l1_tensor.dtype):
                return False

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
                f"[block_to_universal] validated conversion failed ({exc})"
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
                and all(t.device == univ_out.device for t in block_list)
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
    def universal_to_block_batch(
        cls,
        tensor_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        spec: _LayoutTransferSpec,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """Restore a homogeneous bucket without CPU-side per-page permutes.

        On the common CPU/SSD -> CUDA path the old fallback permuted every
        mmap-backed tensor on the CPU before issuing H2D.  For small KV pages,
        PyTorch's CPU thread-pool setup dominated the transfer.  Copy the raw
        universal bytes into one CUDA staging chunk first, then perform one
        batched device permutation and scatter its contiguous page views into
        the L1 destinations.
        """

        if not tensor_pairs:
            return True
        nt, no, nh, hd = (
            spec.page_size,
            spec.num_outer,
            spec.num_heads,
            spec.head_dim,
        )
        try:
            cls._validate_batch_pairs(tensor_pairs, spec, offload=False)
            pairs_per_chunk = cls._pairs_per_chunk(tensor_pairs[0][0])
            for begin in range(0, len(tensor_pairs), pairs_per_chunk):
                chunk = tensor_pairs[begin:begin + pairs_per_chunk]
                l1_device = chunk[0][1].device
                cuda_tensor = next(
                    (tensor for pair in chunk for tensor in pair
                     if tensor.is_cuda),
                    None,
                )
                active_stream = cls._active_stream(cuda_tensor, stream)
                ctx = (torch.cuda.stream(active_stream)
                       if active_stream is not None else _NullContext())
                with ctx:
                    if l1_device.type == "cuda":
                        universal_batch = torch.empty(
                            (len(chunk), nh, 1, no, nt, hd),
                            dtype=chunk[0][1].dtype,
                            device=l1_device,
                        )
                        for index, (lower_tensor, _l1_tensor) in enumerate(chunk):
                            universal_batch[index].copy_(
                                lower_tensor.reshape(nh, 1, no, nt, hd),
                                non_blocking=True,
                            )
                        l1_batch = (
                            universal_batch[:, :, 0, :, :, :]
                            .permute(0, 3, 2, 1, 4)
                            .contiguous()
                        )
                    else:
                        # CPU-only tests and CPU L1 deployments still benefit
                        # from one materialization rather than no*B small ones.
                        l1_batch = torch.stack([
                            lower_tensor.reshape(nh, 1, no, nt, hd)
                            [:, 0, :, :, :]
                            .permute(2, 1, 0, 3)
                            for lower_tensor, _l1_tensor in chunk
                        ])
                        universal_batch = None

                    for index, (_lower_tensor, l1_tensor) in enumerate(chunk):
                        l1_tensor.reshape(nt, no, nh, hd).copy_(
                            l1_batch[index], non_blocking=True)
                    if universal_batch is not None:
                        cls._record_stream(universal_batch, active_stream)
                    cls._record_stream(l1_batch, active_stream)
            return True
        except Exception as exc:
            logger.debug(
                f"[universal_to_block_batch] conversion failed ({exc})"
            )
            return False

    @staticmethod
    def _pairs_per_chunk(reference: torch.Tensor) -> int:
        budget = max(
            1,
            int(os.environ.get(
                "OMNI_FLOW_LAYOUT_BATCH_BYTES", str(64 * 1024 * 1024)
            )),
        )
        return max(1, budget // max(1, int(reference.nbytes)))

    @staticmethod
    def _active_stream(
        cuda_tensor: Optional[torch.Tensor],
        stream: Optional[torch.cuda.Stream],
    ) -> Optional[torch.cuda.Stream]:
        if cuda_tensor is None:
            return None
        return stream or torch.cuda.current_stream(cuda_tensor.device)

    @staticmethod
    def _record_stream(
        tensor: torch.Tensor,
        stream: Optional[torch.cuda.Stream],
    ) -> None:
        if tensor.is_cuda and stream is not None:
            tensor.record_stream(stream)

    @staticmethod
    def _validate_batch_pairs(
        tensor_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        spec: _LayoutTransferSpec,
        *,
        offload: bool,
    ) -> None:
        expected_numel = (
            spec.page_size
            * spec.num_outer
            * spec.num_heads
            * spec.head_dim
        )
        first_l1 = tensor_pairs[0][0 if offload else 1]
        first_lower = tensor_pairs[0][1 if offload else 0]
        for first, second in tensor_pairs:
            l1_tensor, lower_tensor = (
                (first, second) if offload else (second, first)
            )
            if tuple(l1_tensor.shape) != spec.l1_shape:
                raise RuntimeError(
                    f"layout batch L1 shape mismatch: "
                    f"{tuple(l1_tensor.shape)} != {spec.l1_shape}"
                )
            if (not l1_tensor.is_contiguous()
                    or not lower_tensor.is_contiguous()
                    or lower_tensor.numel() != expected_numel
                    or lower_tensor.dtype != l1_tensor.dtype):
                raise RuntimeError("incompatible layout batch tensor pair")
            if (l1_tensor.device != first_l1.device
                    or lower_tensor.device != first_lower.device
                    or l1_tensor.dtype != first_l1.dtype
                    or l1_tensor.nbytes != first_l1.nbytes):
                raise RuntimeError("layout batch bucket is not homogeneous")

    @classmethod
    def universal_to_block(
        cls,
        l2_tensor: torch.Tensor,
        l1_tensor: torch.Tensor,
        spec: _LayoutTransferSpec,
        stream: Optional[torch.cuda.Stream],
    ) -> bool:
        """
        Convert one L2 universal tensor into the pre-allocated *l1_tensor*.

        Returns ``True`` if conversion succeeded in-place (l1_tensor updated).
        Returns ``False`` if the validated conversion cannot be executed.
        """
        no = spec.num_outer
        nh = spec.num_heads
        hd = spec.head_dim
        nt = spec.page_size
        nl = 1

        try:
            if tuple(l1_tensor.shape) != spec.l1_shape:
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
                f"[universal_to_block] validated conversion failed ({exc})"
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
                and l1_tensor.device == univ_in.device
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

    Both paths use :class:`_ZeroCopyLayoutConverter`, which prefers the CUDA
    kernel and otherwise uses the metadata-driven PyTorch transform. Invalid
    shapes fail in preflight; there is no heuristic raw-copy fallback.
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
        # Residency copies can take hundreds of milliseconds because they fence
        # CUDA peer copies.  They must be serialized for the same slot, but a
        # storage-wide lock unnecessarily serializes independent requests.
        self._residency_locks = defaultdict(threading.Lock)

        # 跨 role 两阶段 page_count 协商状态（见 memory_pool.sync_global_params_page_count）。
        # 协商域是“同一 MM 内的 name”，而不是 (name, device)：
        # SlotsManager 本身按 name 唯一索引，多张 device 只是同一逻辑 slot
        # 的物理分片/副本。device 应写进 member_id 用于区分参与者，不会
        # 创建独立的协商账本。所有成员登记后，page_count 才锁定为
        # min(pending_members.values())，并唤醒 expected_member_count 个成员。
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
        # 数据移动以 per-slot residency 选择有效 source，不推断 PD/TP/CP 模式。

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
        # Physical locations whose bytes are valid for the immutable page bound
        # to a slot.  Keys are paged_memory_list indices.  This is residency,
        # not a PD/TP/CP mode flag.
        self.slot_valid_locations: Dict[int, Set[int]] = {}

        # Paged memory
        self.paged_memory_list: List[PagedMemory] = []
        self.paged_memory_info: List[Tuple[List[str], List[str]]] = []
        self.group_layout_id = None
        # Monotonic schema generation. Remote transfers capture it together
        # with the PagedMemory list and may bind a completed page only while the
        # generation is still current.
        self._layout_schema_epoch = 0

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

    def _resize_pristine_page_count_locked(self, page_count: int) -> None:
        """Resize capacity before any page or physical memory is allocated.

        ``sync_global_params_page_count`` may create this storage from the
        first member's proposal and later converge to a different proposal.
        Capacity is represented by several parallel slot ledgers, so changing
        only ``page_count``/``total_slots`` leaves stale allocatable slot IDs.

        The caller must hold ``self._lock``.  Refuse to resize once any slot
        state is in use; after that point capacity changes require migration,
        not a bookkeeping reset.
        """
        page_count = int(page_count)
        if page_count <= 0:
            raise ValueError(f"page_count must be positive, got {page_count}")

        old_total = self.total_slots
        old_slot_ids = set(range(old_total))
        pristine = (
            not self.paged_memory_list
            and not self.page_id_to_slot
            and not self.slot_valid_locations
            and len(self.free_slots) == old_total
            and set(self.free_slots) == old_slot_ids
            and set(self.slot_refs) == old_slot_ids
            and set(self.page_id_is_none_slots) == old_slot_ids
            and all(
                ref.page_id is None and ref.can_evict()
                for ref in self.slot_refs.values()
            )
        )
        if not pristine:
            raise RuntimeError(
                "cannot resize page_count after slot bookkeeping is in use: "
                f"name={self.name} old={old_total} new={page_count}"
            )

        # Do not silently accept a scalar-only legacy/injected state.  The
        # bug fixed by this method was precisely ``total_slots`` agreeing with
        # the negotiated count while the parallel ledgers still exposed IDs
        # from an older, larger proposal.
        if page_count == old_total:
            self.page_count = page_count
            return

        self.page_count = page_count
        self.total_slots = page_count
        self.free_slots = list(range(page_count))
        self.slot_refs = {
            slot_id: SlotRef(slot_id=slot_id)
            for slot_id in range(page_count)
        }
        self.page_id_is_none_slots = {
            slot_id: None for slot_id in range(page_count)
        }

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
        with self._lock:
            # Validation and publication must share the same lock as page-count
            # negotiation.  Otherwise a late sync can resize the ledgers after
            # this check but before the memory is appended (TOCTOU), registering
            # a physical buffer whose capacity no longer matches its slot IDs.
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
            self.paged_memory_list.append(paged_memory)
            self.paged_memory_info.append(
                (paged_memory.layout_meta.sub_names_list, paged_memory.layout_meta.slice_names_list))
            # The group id hashes the complete ordered PagedMemory layout.
            # Registration can be incremental during startup, so a value read
            # after the first shard must not survive the addition of later
            # shards/fields.
            self.group_layout_id = None
            self._layout_schema_epoch += 1

    def clear_paged_memory(self) -> None:
        """Unregister a :class:`PagedMemory` object from this storage tier."""
        with self._lock:
            self.paged_memory_list = []
            self.paged_memory_info = []
            self.group_layout_id = None
            self._layout_schema_epoch += 1
            for slot_id in self.slot_valid_locations:
                self.slot_valid_locations[slot_id] = set()

    def replace_paged_memories(
        self, paged_memories: List[PagedMemory]
    ) -> None:
        """Replace registered memories and remap per-slot residency indices."""
        with self._lock:
            old_index_by_identity = {
                id(memory): index
                for index, memory in enumerate(self.paged_memory_list)
            }
            old_to_new = {
                old_index_by_identity[id(memory)]: new_index
                for new_index, memory in enumerate(paged_memories)
                if id(memory) in old_index_by_identity
            }
            self.paged_memory_list = list(paged_memories)
            self.paged_memory_info = [
                (memory.layout_meta.sub_names_list,
                 memory.layout_meta.slice_names_list)
                for memory in paged_memories
            ]
            self.group_layout_id = None
            self._layout_schema_epoch += 1
            for slot_id, valid_locations in list(
                    self.slot_valid_locations.items()):
                self.slot_valid_locations[slot_id] = {
                    old_to_new[index]
                    for index in valid_locations
                    if index in old_to_new
                }

    @staticmethod
    def _data_identity(paged_memory: PagedMemory):
        """Return the complete logical tensor-shard identity.

        Device is intentionally excluded: identical shards on different
        devices are replicas.  ``slice_names_list`` alone is insufficient,
        because different layers commonly use the same head slice names.
        """
        return logical_memory_key(paged_memory)

    def data_identity_groups(self) -> List[List[int]]:
        """Group physical locations by compatible tensor-shard identity.

        This does not infer a parallel mode.  Layout/sub-name/slice metadata
        identifies byte-compatible tensor shards; actual presence is tracked
        independently by ``slot_valid_locations``.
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

    def snapshot_layout_schema(self) -> _LayoutSchemaSnapshot:
        """Return schema, ID, locations, and epoch from one locked snapshot."""

        with self._lock:
            paged_memories = tuple(self.paged_memory_list)
            layout_metas = tuple(
                memory.layout_meta for memory in self.paged_memory_list
            )
            if self.group_layout_id is None:
                self.group_layout_id = LayoutMeta.compute_group_layout_id(
                    list(layout_metas))
            return _LayoutSchemaSnapshot(
                paged_memories=paged_memories,
                layout_metas=layout_metas,
                valid_locations=frozenset(range(len(paged_memories))),
                group_layout_id=self.group_layout_id,
                epoch=self._layout_schema_epoch,
            )

    def get_group_layout_id(self, return_layout_meta: bool = False):
        # Hashing and the PagedMemory snapshot must be linearized with
        # add/replace/clear. Otherwise a getter can hash [A], an appender can
        # install B and invalidate the cache, and the old getter can then
        # overwrite that invalidation with the stale A-only id.
        snapshot = self.snapshot_layout_schema()
        if not return_layout_meta:
            return snapshot.group_layout_id
        return snapshot.group_layout_id, list(snapshot.layout_metas)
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
        target_count: int,
        excluded_page_ids: Set[int],
        prefer_evict_page_ids: Optional[set],
        *,
        scan_all: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """
        Return up to *target_count* pages as eviction candidates, split into two groups:

        * ``free_page_ids``    — pages in *prefer_evict_page_ids* (already
          backed at a lower tier) → can be freed immediately, no I/O.
        * ``offload_page_ids`` — all other candidates → need offload write.

        Parameters
        ----------
        target_count:
            Maximum number of ordered candidates to return.
        excluded_page_ids:
            Page IDs that must **not** be evicted.
        prefer_evict_page_ids:
            Page IDs whose content is already safe in a lower tier;
            these are freed without triggering an offload write (lineage-aware
            fast path).
        scan_all:
            Return every locally evictable LRU candidate.  This is reserved
            for the read-only alternate-provider filter; destructive
            admission retains its bounded candidate window.
        """
        prefer_set = prefer_evict_page_ids or set()

        def collect_candidates() -> Tuple[List[int], List[int]]:
            free_page_ids: List[int] = []
            offload_page_ids: List[int] = []

            # Filter while traversing so pinned or stale entries at the LRU
            # head do not consume the candidate limit.
            for page_id in self._multi_lru.iter_candidates():
                if page_id in excluded_page_ids:
                    continue
                slot_id = self.page_id_to_slot.get(page_id)
                if slot_id is None:
                    continue
                ref = self.slot_refs.get(slot_id)
                # The later post-Redis check repeats this identity predicate
                # to close the unlocked ABA window.
                if (ref is None
                        or ref.page_id != page_id
                        or not ref.can_evict()):
                    continue

                # Alternate-provider-protected L1 eviction may not use the lower-backed
                # fast-free shortcut: lower bytes are not a remotely
                # serviceable provider.
                if page_id in prefer_set and not scan_all:
                    free_page_ids.append(page_id)
                else:
                    offload_page_ids.append(page_id)

                if (not scan_all
                        and len(free_page_ids) + len(offload_page_ids)
                        >= target_count):
                    break
            return free_page_ids, offload_page_ids

        free_page_ids, offload_page_ids = collect_candidates()

        # Repair the secondary LRU index only when it cannot supply enough
        # candidates. ``page_id_to_slot`` remains the source of truth.
        selected_count = len(free_page_ids) + len(offload_page_ids)
        if not scan_all and selected_count < target_count:
            tracked_page_ids = set(self._multi_lru._page_to_tier)
            mapped_page_ids = set(self.page_id_to_slot)
            stale_page_ids = tracked_page_ids - mapped_page_ids
            missing_page_ids = mapped_page_ids - tracked_page_ids
            if stale_page_ids or missing_page_ids:
                for page_id in stale_page_ids:
                    self._multi_lru.remove(page_id)
                missing_refs = []
                for page_id in missing_page_ids:
                    slot_id = self.page_id_to_slot.get(page_id)
                    ref = self.slot_refs.get(slot_id)
                    if (ref is None or ref.page_id != page_id):
                        continue
                    missing_refs.append((ref.last_access_time, page_id))
                for _last_access_time, page_id in sorted(missing_refs):
                    slot_id = self.page_id_to_slot[page_id]
                    ref = self.slot_refs[slot_id]
                    self._multi_lru.touch(
                        page_id,
                        self._tinylfu._estimate_no_lock(page_id),
                        ref.last_access_time,
                    )
                logger.warning(
                    f"[lru_reconcile][{self.name}] "
                    f"tracked_before={len(tracked_page_ids)} "
                    f"mapped={len(mapped_page_ids)} stale={len(stale_page_ids)} "
                    f"missing={len(missing_page_ids)} "
                    f"repaired={len(missing_refs)}"
                )
                free_page_ids, offload_page_ids = collect_candidates()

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
        allow_partial: bool = False,
        reserve_free_slots: bool = True,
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
            If ``False``, raise instead of waiting whenever the current pass
            makes no progress. A fully rejected metadata batch is not followed
            by another batch in this try-once mode.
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
        reserve_free_slots:
            When ``True`` (the foreground allocation default), existing free
            slots count toward ``num_new_slots`` and are reserved for the
            caller.  When ``False``, ``num_new_slots`` is a victim-only
            demotion count: existing free slots stay allocator-visible while
            metadata validation and offload I/O are in flight.  Watermark
            maintenance uses this mode only for its first active tier.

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
        alloc_slots: List[int] = []
        if reserve_free_slots:
            alloc_slots = self.free_slots[:num_new_slots]
            self.free_slots = self.free_slots[num_new_slots:]
        evict_slots: List[int] = []
        evict_page_ids: List[int] = []
        # slot_id → task_id 映射，用于调用方在 occupy_slots 后显式 discard
        _evict_task_ids: Dict[int, str] = {}
        excluded_page_ids = set(except_page_ids)
        metadata_rejected_page_ids: set[int] = set()
        last_wait_diagnostic = 0.0

        try:
            while num_new_slots > len(alloc_slots) + len(evict_slots):
                metadata_rejected_in_batch: set[int] = set()
                # A condition notification commonly means another request
                # returned previously pinned/orphan slots to ``free_slots``.
                # The initial free-slot slice above only observes capacity
                # available before the first wait.  Reclaim newly released
                # slots on every pass; otherwise a waiter can repeatedly wake
                # with ``free_slots`` non-empty yet scan only LRU candidates
                # and eventually time out (observed as requested=107,
                # free=212 in the real PD stress run).
                remaining_slots = (
                    num_new_slots - len(alloc_slots) - len(evict_slots)
                )
                newly_free_slots = (
                    self.free_slots[:remaining_slots]
                    if reserve_free_slots else []
                )
                if newly_free_slots:
                    alloc_slots.extend(newly_free_slots)
                    self.free_slots = self.free_slots[len(newly_free_slots):]
                    if len(alloc_slots) + len(evict_slots) >= num_new_slots:
                        break

                n_need = num_new_slots - len(alloc_slots) - len(evict_slots)
                got_count = 0

                # ── Phase 1: fast-free pages already backed (no offload) ──
                validate_only_scan = bool(
                    meta_server_can_evict_fn is not None
                    and getattr(
                        meta_server_can_evict_fn,
                        "_provider_validate_only",
                        False,
                    )
                )
                needs_metadata_admission = (
                    meta_server_can_evict_fn is not None
                    and not validate_only_scan
                )
                candidate_count = n_need * (5 if needs_metadata_admission else 1)
                free_page_ids, offload_page_ids = self._evict_candidates_ordered(
                    candidate_count,
                    excluded_page_ids=(
                        excluded_page_ids | metadata_rejected_page_ids
                    ),
                    prefer_evict_page_ids=prefer_evict_page_ids,
                    scan_all=validate_only_scan,
                )

                fast_freed: List[Tuple[int, int]] = []
                for page_id in free_page_ids:
                    if page_id not in self.page_id_to_slot:
                        continue
                    slot_id = self.page_id_to_slot[page_id]
                    if not self.slot_refs[slot_id].can_evict():
                        continue
                    fast_freed.append((page_id, slot_id))
                    del self.page_id_to_slot[page_id]
                    self.slot_refs[slot_id] = SlotRef(slot_id=slot_id)
                    self.page_id_is_none_slots[slot_id] = None
                    self.slot_valid_locations.pop(slot_id, None)
                    self._multi_lru.remove(page_id)
                    alloc_slots.append(slot_id)
                    got_count += 1
                    if len(alloc_slots) + len(evict_slots) >= num_new_slots:
                        break
                if fast_freed:
                    logger.info(
                        f"[evict_fast_free][{self.name}] batch "
                        f"count={len(fast_freed)} "
                        f"sample={fast_freed[:4]} "
                        f"map_size_after={len(self.page_id_to_slot)}"
                    )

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
                    candidates = list(pid_to_slot.keys())
                    if needs_metadata_admission:
                        candidates = candidates[:still_need * 5]

                    if meta_server_can_evict_fn is not None:
                        # Destructive admission pre-marks its bounded candidate
                        # window.  The validate-only provider scan deliberately
                        # does not quarantine the whole LRU: it mutates no
                        # provider metadata, and Step C revalidates identity and
                        # can_evict before installing the real marker.
                        _pre_task_id = (
                            None if validate_only_scan else uuid.uuid4().hex)
                        if _pre_task_id is not None:
                            for page_id in candidates:
                                sid = pid_to_slot[page_id]
                                self.slot_refs[sid].offloading_task_ids.add(
                                    _pre_task_id)

                        # Step B: 出锁调用 Redis（耗时操作，不阻塞其他 slot 申请）。
                        # ``_released_cond`` 是一个 context manager：进入时 release
                        # self._slot_available_cond，退出时无论是否异常都 re-acquire，
                        # 用结构化语义替代手动 release/acquire。任何中途 return/raise
                        # 都会正确归还锁，避免悬空。
                        approved: List[int] = []
                        try:
                            with self._released_cond(self._slot_available_cond):
                                approved = meta_server_can_evict_fn(
                                    self.name, candidates, still_need,
                                ) or []
                        finally:
                            # Step C: 无论 Redis 调用成功还是抛异常，都必须清理 Step A
                            # 预打的 _pre_task_id 标记，否则这批候选 slot 会因残留
                            # offloading 标记永久不可驱逐。被批准的 slot 会在下方
                            # 重新打上独立的 _evict_task_id 标记。
                            if _pre_task_id is not None:
                                for page_id in candidates:
                                    sid = pid_to_slot[page_id]
                                    if sid in self.slot_refs:
                                        self.slot_refs[
                                            sid
                                        ].offloading_task_ids.discard(
                                            _pre_task_id)
                        approved_set = set(approved)
                        approved = [
                            page_id for page_id in candidates
                            if page_id in approved_set
                        ]
                        if (not validate_only_scan
                                and len(approved) < still_need):
                            metadata_rejected_in_batch = (
                                set(candidates) - approved_set
                            )
                            metadata_rejected_page_ids.update(
                                metadata_rejected_in_batch
                            )
                        candidates = approved
                    else:
                        candidates = candidates[:still_need]

                    # 生成本次 evict 批次的 task_id，标记这批 slot 正在被驱逐（offloading 中）
                    _evict_task_id = uuid.uuid4().hex
                    marked: List[Tuple[int, int]] = []
                    for page_id in candidates[:still_need]:
                        slot_id = pid_to_slot.get(page_id)
                        if slot_id is None:
                            continue
                        # The validate-only provider probe deliberately does
                        # not quarantine the whole LRU while Redis is queried.
                        # Recheck both directions of the page/slot identity as
                        # well as ref state: the old slot may have been freed
                        # and reused for another page while the lock was
                        # released, and ``can_evict`` alone cannot distinguish
                        # that ABA case.
                        ref = self.slot_refs.get(slot_id)
                        if (ref is None
                                or self.page_id_to_slot.get(page_id) != slot_id
                                or ref.page_id != page_id
                                or not ref.can_evict()):
                            continue
                        ref.offloading_task_ids.add(_evict_task_id)
                        _evict_task_ids[slot_id] = _evict_task_id
                        evict_slots.append(slot_id)
                        evict_page_ids.append(page_id)
                        got_count += 1
                        marked.append((page_id, slot_id))
                    if marked:
                        logger.info(
                            f"[evict_offload][{self.name}] MARK batch "
                            f"count={len(marked)} task_id={_evict_task_id} "
                            f"sample={marked[:4]}"
                        )

                # One validate-only scan covered the complete current LRU.
                # If it returned fewer redundant providers than requested,
                # commit that partial maintenance batch instead of rescanning
                # the same unique pages or converting normal scarcity into a
                # failed task.
                if validate_only_scan and allow_partial and got_count > 0:
                    break

                # ── Phase 3: blocking wait with heartbeat ──
                if got_count == 0:
                    # Background maintenance is opportunistic.  A pool may be
                    # mostly unique providers, so zero/partial metadata-
                    # eligible victims is a normal successful no-op rather
                    # than an allocator failure.  Foreground callers retain
                    # the exact-capacity contract below.
                    if allow_partial:
                        break
                    if not blocking:
                        raise RuntimeError(
                            f"Cannot allocate {num_new_slots} slots — "
                            f"available: {len(self.free_slots)}"
                        )

                    if metadata_rejected_in_batch:
                        # Metadata rejection needs no condition notification;
                        # advance directly to the next LRU window.
                        if (timeout is not None
                                and time.time() - start_time >= timeout):
                            raise TimeoutError(
                                f"Timeout waiting for {num_new_slots} slots"
                            )
                        if heartbeat_fn is not None:
                            waited_so_far = (
                                time.time() - start_time
                                if start_time is not None else 0.0
                            )
                            try:
                                heartbeat_fn(waited_so_far)
                            except Exception as hb_exc:
                                raise RuntimeError(
                                    "[_evict_and_wait] heartbeat_fn raised "
                                    "while retrying rejected metadata after "
                                    f"{waited_so_far:.1f}s: {hb_exc}"
                                ) from hb_exc
                        continue

                    wait_interval = min(heartbeat_interval, 1.0)
                    while True:
                        # Check immediately before sleeping.  A cancellation
                        # signal can race the transition from capacity scan to
                        # Condition.wait; relying only on notify_all would lose
                        # that wake and add another heartbeat interval.
                        if heartbeat_fn is not None:
                            waited_so_far = (
                                time.time() - start_time
                                if start_time is not None else 0.0
                            )
                            try:
                                heartbeat_fn(waited_so_far)
                            except Exception as hb_exc:
                                raise RuntimeError(
                                    f"[_evict_and_wait] heartbeat_fn raised after "
                                    f"{waited_so_far:.1f}s: {hb_exc}"
                                ) from hb_exc
                        if timeout is not None:
                            elapsed = time.time() - start_time
                            remaining_timeout = timeout - elapsed
                            if remaining_timeout <= 0:
                                raise TimeoutError(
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
                        if waited_so_far - last_wait_diagnostic >= 5.0:
                            refs = tuple(self.slot_refs.values())
                            mapped_valid = 0
                            mapped_evictable = 0
                            compute_ref_owner_slots: Dict[Any, int] = defaultdict(int)
                            compute_ref_slots = 0
                            unmapped_compute_ref_slots = 0
                            for ref in refs:
                                if not ref.compute_ref_ids:
                                    continue
                                compute_ref_slots += 1
                                for owner in ref.compute_ref_ids:
                                    compute_ref_owner_slots[owner] += 1
                                if ref.page_id is None:
                                    unmapped_compute_ref_slots += 1
                            for page_id, slot_id in self.page_id_to_slot.items():
                                ref = self.slot_refs.get(slot_id)
                                if ref is not None and ref.page_id == page_id:
                                    mapped_valid += 1
                                    mapped_evictable += int(ref.can_evict())
                            compute_ref_owner_top = sorted(
                                compute_ref_owner_slots.items(),
                                key=lambda item: (-item[1], str(item[0])),
                            )[:8]
                            logger.warning(
                                f"[slot_wait][{self.name}] "
                                f"waited={waited_so_far:.1f}s "
                                f"requested={num_new_slots} "
                                f"free={len(self.free_slots)} "
                                f"mapped={len(self.page_id_to_slot)} "
                                f"mapped_valid={mapped_valid} "
                                f"mapped_evictable={mapped_evictable} "
                                f"lru_tracked={len(self._multi_lru)} "
                                f"evictable={sum(ref.can_evict() for ref in refs)} "
                                f"compute_refs={sum(len(ref.compute_ref_ids) for ref in refs)} "
                                f"compute_ref_owners={len(compute_ref_owner_slots)} "
                                f"compute_ref_slots={compute_ref_slots} "
                                f"compute_ref_owner_top={compute_ref_owner_top} "
                                f"unmapped_compute_ref_slots="
                                f"{unmapped_compute_ref_slots} "
                                f"tier={self.storage_level} "
                                f"loading={sum(bool(ref.loading_task_ids) for ref in refs)} "
                                f"uploading={sum(bool(ref.uploading_task_ids) for ref in refs)} "
                                f"offloading={sum(bool(ref.offloading_task_ids) for ref in refs)}"
                                f" metadata_rejected="
                                f"{len(metadata_rejected_page_ids)}"
                            )
                            last_wait_diagnostic = waited_so_far
                        if heartbeat_fn is not None:
                            try:
                                heartbeat_fn(waited_so_far)
                            except Exception as hb_exc:
                                raise RuntimeError(
                                    f"[_evict_and_wait] heartbeat_fn raised after "
                                    f"{waited_so_far:.1f}s: {hb_exc}"
                                ) from hb_exc

                        if timeout is not None and time.time() - start_time >= timeout:
                            raise TimeoutError(
                                f"Timeout waiting for {num_new_slots} slots"
                            )
                        break   # re-evaluate eviction candidates
                    metadata_rejected_page_ids.clear()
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
        acquisition_journal: Optional[_AcquisitionJournal] = None,
        allow_partial: bool = False,
        reserve_free_slots: bool = True,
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
        reserve_free_slots:
            Forwarded to :meth:`_evict_and_wait`.  ``False`` makes
            ``alloc_num`` a victim-only count and is reserved for watermark
            maintenance on the first active tier.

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

        # A single request cannot ever hold more distinct pages plus reserved
        # empty slots than this storage contains.  Without this guard,
        # _evict_and_wait(blocking=True) waits forever because the pages already
        # matched for the same req_id are compute-pinned and therefore cannot be
        # evicted to satisfy the remainder of the very same allocation.
        required_slots = len(set(page_ids)) + alloc_num
        if required_slots > self.total_slots:
            raise RuntimeError(
                f"Cannot allocate request in {self.name}: required_slots={required_slots} "
                f"exceeds storage capacity={self.total_slots} "
                f"(unique_pages={len(set(page_ids))}, alloc_num={alloc_num})"
            )

        ret_slots: List[Optional[int]] = []
        not_find_page_ids: Dict[int, int] = {}

        with self._slot_available_cond:
            for result_idx, page_id in enumerate(page_ids):
                assert page_id is not None
                slot_id = self.page_id_to_slot.get(page_id)
                # 被 Phase-2 预留驱逐的 slot 不能再产生新引用。否则驱逐线程在
                # 锁外 offload 后重建 SlotRef 会覆盖刚建立的 compute ref。把它按
                # miss 处理，由本请求分配独立 slot，避免 use-after-recycle。
                if (slot_id is not None
                        and not self.slot_refs[slot_id].offloading_task_ids):
                    if is_first:
                        if acquisition_journal is None:
                            self.slot_refs[slot_id].compute_ref_ids.add(req_id)
                        else:
                            acquisition_journal.acquire_compute_ref_locked(
                                self, slot_id, req_id)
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
                # Ordinary destructive authorization is still supplied only
                # for the deepest tier by SlotsManager.  A non-last L1 may
                # additionally receive watermark's read-only redundancy
                # filter; do not discard that callback here.
                meta_server_can_evict_fn=meta_server_can_evict_fn,
                heartbeat_fn=heartbeat_fn,
                heartbeat_interval=heartbeat_interval,
                allow_partial=allow_partial,
                reserve_free_slots=reserve_free_slots,
            )
            if acquisition_journal is not None:
                acquisition_journal.record_fresh_reservations_locked(
                    self, alloc_slots)
                for slot_id, task_id in evict_task_ids.items():
                    acquisition_journal.record_io_marker_locked(
                        self, slot_id, "offloading", task_id)

            # Both free slots and Phase-2 eviction slots are reservations for
            # this request.  Eviction-backed slots are not writable yet, but
            # returning their physical IDs lets the outer reverse cascade
            # route L2→L3 before L1→L2 and finally hand them to the caller.
            reserved_slots = list(alloc_slots) + list(evict_slots)
            alloc_iter = iter(reserved_slots)
            for page_id, result_idx in not_find_page_ids.items():
                slot_id = next(alloc_iter)
                ret_slots[result_idx] = slot_id
                # L1 tier: 为页缺失的替代槽也写入 req_id 引用，与命中槽保持一致
                if is_first and slot_id not in evict_task_ids:
                    if acquisition_journal is None:
                        self.slot_refs[slot_id].compute_ref_ids.add(req_id)
                    else:
                        acquisition_journal.acquire_compute_ref_locked(
                            self, slot_id, req_id)
            for extra_slot in alloc_iter:
                if is_first and extra_slot not in evict_task_ids:
                    if acquisition_journal is None:
                        self.slot_refs[extra_slot].compute_ref_ids.add(req_id)
                    else:
                        acquisition_journal.acquire_compute_ref_locked(
                            self, extra_slot, req_id)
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
    # Validated cross-tier transfer helpers
    # ==================================================================

    @staticmethod
    def _layout_spec_for_transfer(
        operation: TransferOp,
        direction: str,
        l1_storage: Optional['LevelStorage'],
    ) -> Optional[_LayoutTransferSpec]:
        """Return the exact L1 codec, never inferring layout from device type."""

        if l1_storage is None or l1_storage.storage_level != "l1":
            return None
        if direction == "offload":
            l1_memory = operation.source.paged_memory
        elif direction == "upload":
            l1_memory = operation.destination.paged_memory
        else:
            raise RuntimeError(f"unknown transfer direction: {direction}")
        layout_spec = _LayoutTransferSpec.from_paged_memory(l1_memory)
        # Universal order is [heads, outer, tokens, dim]. A permutation is
        # required when either logical outer or head cardinality exceeds one;
        # checking slice_names alone misses layouts with mid_shape > 1.
        if layout_spec.num_outer == 1 and layout_spec.num_heads == 1:
            return None
        return layout_spec

    def _preflight_transfer_plan(
        self,
        plan: TransferPlan,
        *,
        direction: str,
        l1_storage: Optional['LevelStorage'],
    ) -> List[Tuple[TransferOp, Optional[_LayoutTransferSpec]]]:
        """Validate every codec before the first destination write."""

        prepared: List[Tuple[TransferOp, Optional[_LayoutTransferSpec]]] = []
        for operation in plan.operations:
            source = operation.source.tensor
            destination = operation.destination.tensor
            layout_spec = self._layout_spec_for_transfer(
                operation, direction, l1_storage)
            if layout_spec is None:
                if tuple(source.shape) != tuple(destination.shape):
                    raise RuntimeError(
                        f"direct-transfer shape mismatch for page_id="
                        f"{operation.page_id}, component={operation.component!r}: "
                        f"{tuple(source.shape)} != {tuple(destination.shape)}"
                    )
                if not source.is_contiguous() or not destination.is_contiguous():
                    raise RuntimeError(
                        f"direct-transfer tensors must be contiguous for "
                        f"page_id={operation.page_id}, "
                        f"component={operation.component!r}: "
                        f"source={source.is_contiguous()}, "
                        f"destination={destination.is_contiguous()}"
                    )
            else:
                l1_tensor = (source if direction == "offload"
                             else destination)
                lower_tensor = (destination if direction == "offload"
                                else source)
                if (l1_tensor.is_cuda and lower_tensor.is_cuda
                        and l1_tensor.device != lower_tensor.device):
                    raise RuntimeError(
                        "cross-device CUDA layout conversion is unsupported "
                        f"for page_id={operation.page_id}, "
                        f"component={operation.component!r}: "
                        f"l1={l1_tensor.device}, lower={lower_tensor.device}"
                    )
                if tuple(l1_tensor.shape) != layout_spec.l1_shape:
                    raise RuntimeError(
                        f"layout-transfer L1 shape mismatch: got "
                        f"shape={tuple(l1_tensor.shape)} for page_id="
                        f"{operation.page_id}, component={operation.component!r}; "
                        f"expected={layout_spec.l1_shape}"
                    )
                if (not l1_tensor.is_contiguous()
                        or not lower_tensor.is_contiguous()):
                    raise RuntimeError(
                        f"layout-transfer tensors must be contiguous for page_id="
                        f"{operation.page_id}, component={operation.component!r}: "
                        f"l1={l1_tensor.is_contiguous()}, "
                        f"lower={lower_tensor.is_contiguous()}"
                    )
            prepared.append((operation, layout_spec))
        if not prepared and plan.routes:
            raise RuntimeError("non-empty transfer has no prepared operations")
        return prepared

    @staticmethod
    def _cuda_device_index(tensor: torch.Tensor) -> Optional[int]:
        if not tensor.is_cuda:
            return None
        return tensor.device.index or 0

    @staticmethod
    def _stream_device_index(
        stream: Optional[torch.cuda.Stream],
    ) -> Optional[int]:
        if not isinstance(stream, torch.cuda.Stream):
            return None
        device = stream.device
        if isinstance(device, torch.device):
            return device.index or 0
        return int(device)

    def _execute_transfer_plan(
        self,
        prepared: List[Tuple[TransferOp, Optional[_LayoutTransferSpec]]],
        *,
        direction: str,
        stream: Optional[torch.cuda.Stream],
    ) -> None:
        """Execute and host-fence every CUDA stream before metadata commit."""

        streams: Dict[int, torch.cuda.Stream] = {}
        supplied_device = self._stream_device_index(stream)

        def operation_stream(operation: TransferOp) -> Optional[torch.cuda.Stream]:
            source_index = self._cuda_device_index(operation.source.tensor)
            destination_index = self._cuda_device_index(
                operation.destination.tensor)
            device_index = (destination_index if destination_index is not None
                            else source_index)
            if device_index is None:
                return None
            existing = streams.get(device_index)
            if existing is not None:
                return existing
            if supplied_device == device_index:
                selected = stream
            else:
                with torch.cuda.device(device_index):
                    selected = torch.cuda.Stream()
            streams[device_index] = selected
            return selected

        copy_error: Optional[BaseException] = None
        dependency_events: List[torch.cuda.Event] = []
        try:
            direct_buckets: Dict[Tuple[Any, ...], List[TransferOp]] = {}
            layout_buckets: Dict[
                Tuple[Any, ...],
                Tuple[_LayoutTransferSpec, List[TransferOp]],
            ] = {}
            for operation, layout_spec in prepared:
                source = operation.source.tensor
                destination = operation.destination.tensor
                copy_stream = operation_stream(operation)
                stream_key = (
                    self._stream_device_index(copy_stream)
                    if isinstance(copy_stream, torch.cuda.Stream) else None
                )
                endpoint_key = (
                    str(source.device),
                    str(destination.device),
                    source.dtype,
                    int(source.nbytes),
                    stream_key,
                )
                if layout_spec is None:
                    direct_buckets.setdefault(endpoint_key, []).append(
                        operation)
                else:
                    bucket_key = (
                        direction,
                        layout_spec,
                        *endpoint_key,
                    )
                    bucket = layout_buckets.get(bucket_key)
                    if bucket is None:
                        layout_buckets[bucket_key] = (
                            layout_spec, [operation])
                    else:
                        bucket[1].append(operation)

            for operations in direct_buckets.values():
                copy_stream = operation_stream(operations[0])
                context = (torch.cuda.stream(copy_stream)
                           if isinstance(copy_stream, torch.cuda.Stream)
                           else _NullContext())
                with context:
                    vectorized_copy_kernel(
                        [op.source.tensor for op in operations],
                        [op.destination.tensor for op in operations],
                        stream=copy_stream,
                    )

            for layout_spec, operations in layout_buckets.values():
                copy_stream = operation_stream(operations[0])
                dependency_events.extend(
                    _wait_for_cuda_stream_dependencies(
                        copy_stream,
                        [tensor for operation in operations
                         for tensor in (operation.source.tensor,
                                        operation.destination.tensor)],
                    )
                )
                context = (torch.cuda.stream(copy_stream)
                           if isinstance(copy_stream, torch.cuda.Stream)
                           else _NullContext())
                pairs = [
                    (op.source.tensor, op.destination.tensor)
                    for op in operations
                ]
                with context:
                    if direction == "offload":
                        converted = (
                            _ZeroCopyLayoutConverter
                            .block_to_universal_batch(
                                pairs, layout_spec, copy_stream)
                        )
                        conversion_name = "block-to-universal"
                    else:
                        converted = (
                            _ZeroCopyLayoutConverter
                            .universal_to_block_batch(
                                pairs, layout_spec, copy_stream)
                        )
                        conversion_name = "universal-to-block"
                if not converted:
                    first = operations[0]
                    raise RuntimeError(
                        f"{conversion_name} conversion failed for "
                        f"bucket_size={len(operations)}, "
                        f"first_page_id={first.page_id}, "
                        f"first_component={first.component!r}"
                    )
        except BaseException as exc:
            copy_error = exc
        finally:
            fence_error: Optional[BaseException] = None
            for copy_stream in streams.values():
                try:
                    copy_stream.synchronize()
                except BaseException as exc:
                    if fence_error is None:
                        fence_error = exc
            if copy_error is not None:
                if fence_error is not None:
                    raise _TransferFenceError(
                        "transfer failed and its CUDA stream could not be fenced; "
                        "destination must be treated as quarantined"
                    ) from copy_error
                raise copy_error
            if fence_error is not None:
                raise _TransferFenceError(
                    "transfer CUDA fence failed; destination was not committed"
                ) from fence_error
            dependency_events.clear()

    def _reserve_incoming_slots(
        self,
        slots: List[int],
        last_access_times: List[float],
        task_id: str,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
    ) -> Dict[int, _IncomingSlotSnapshot]:
        """Reserve lower-tier destinations without publishing new pages."""

        if len(slots) != len(last_access_times):
            raise RuntimeError(
                f"incoming slot/time length mismatch: {len(slots)} != "
                f"{len(last_access_times)}"
            )
        if len(set(slots)) != len(slots):
            raise RuntimeError(f"incoming destination slots are not unique: {slots}")
        snapshots: Dict[int, _IncomingSlotSnapshot] = {}
        with self._slot_available_cond:
            for slot_id in slots:
                ref = self.slot_refs.get(slot_id)
                if ref is None:
                    raise RuntimeError(f"destination slot={slot_id} does not exist")
                if ref.compute_ref_ids or ref.loading_task_ids or ref.uploading_task_ids:
                    raise RuntimeError(
                        f"destination slot={slot_id} is not an exclusive transfer "
                        f"reservation: compute={sorted(ref.compute_ref_ids)}, "
                        f"loading={sorted(ref.loading_task_ids)}, "
                        f"uploading={sorted(ref.uploading_task_ids)}"
                    )
                if ref.page_id is not None:
                    if self.page_id_to_slot.get(ref.page_id) != slot_id:
                        raise RuntimeError(
                            f"destination slot={slot_id} has stale page_id="
                            f"{ref.page_id}"
                        )
                    if not ref.offloading_task_ids:
                        raise RuntimeError(
                            f"resident destination slot={slot_id}, page_id="
                            f"{ref.page_id} was not reserved for eviction"
                        )
                snapshots[slot_id] = _IncomingSlotSnapshot(
                    slot_id=slot_id,
                    old_ref=ref,
                    old_valid_locations=(
                        set(self.slot_valid_locations[slot_id])
                        if slot_id in self.slot_valid_locations else None
                    ),
                    was_page_id_none=slot_id in self.page_id_is_none_slots,
                    was_free=slot_id in self.free_slots,
                )

            for slot_id, last_access_time in zip(slots, last_access_times):
                snapshot = snapshots[slot_id]
                if snapshot.old_ref.page_id is not None:
                    self.page_id_to_slot.pop(snapshot.old_ref.page_id, None)
                if snapshot.was_free:
                    self.free_slots.remove(slot_id)
                self.slot_refs[slot_id] = SlotRef(
                    slot_id=slot_id,
                    page_id=None,
                    last_access_time=last_access_time,
                    loading_task_ids={task_id},
                    offloading_task_ids=set(
                        snapshot.old_ref.offloading_task_ids),
                )
                self.page_id_is_none_slots[slot_id] = None
                self.slot_valid_locations.pop(slot_id, None)
                if acquisition_journal is not None:
                    acquisition_journal.record_io_marker_locked(
                        self, slot_id, "loading", task_id)
        return snapshots

    def _rollback_incoming_slots(
        self,
        snapshots: Dict[int, _IncomingSlotSnapshot],
        task_id: str,
    ) -> None:
        """Discard uncommitted destinations after a copy may have touched them.

        A destination that previously held a page cannot have that metadata
        restored: even after fencing, its bytes may contain a partial incoming
        page.  The old page was already committed to the next lower tier before
        this reverse edge started, so the only safe rollback state is a free,
        unbound slot.
        """
        with self._slot_available_cond:
            for slot_id in snapshots:
                current = self.slot_refs.get(slot_id)
                if current is None or task_id not in current.loading_task_ids:
                    raise RuntimeError(
                        f"lost incoming reservation task={task_id}, slot={slot_id}"
                    )
            for slot_id, snapshot in snapshots.items():
                current = self.slot_refs[slot_id]
                if (current.page_id is not None
                        and self.page_id_to_slot.get(current.page_id) == slot_id):
                    self.page_id_to_slot.pop(current.page_id, None)
                old_page_id = snapshot.old_ref.page_id
                if old_page_id is not None:
                    canonical_slot = self.page_id_to_slot.get(old_page_id)
                    if canonical_slot == slot_id:
                        self.page_id_to_slot.pop(old_page_id, None)
                        canonical_slot = None
                    if canonical_slot is None:
                        self._multi_lru.remove(old_page_id)
                self.slot_refs[slot_id] = SlotRef(slot_id=slot_id)
                self.page_id_is_none_slots[slot_id] = None
                self.slot_valid_locations.pop(slot_id, None)
                if slot_id not in self.free_slots:
                    self.free_slots.append(slot_id)
            self._slot_available_cond.notify_all()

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
        acquisition_journal: Optional[_AcquisitionJournal] = None,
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
        source_valid_locations = None
        if pre_storage is not None and pre_storage._is_gpu_level:
            # Residency is authoritative for PD replicas.  An empty set is a
            # real validation failure, not permission to read replica zero.
            source_valid_locations = {
                source_slot: set(
                    pre_storage.slot_valid_locations.get(source_slot, set()))
                for source_slot in cur_slots
            }

        plan = build_transfer_plan(
            page_ids=page_ids,
            source_slots=cur_slots,
            destination_slots=slots,
            source_memories=pre_paged_memories,
            destination_memories=self.paged_memory_list,
            source_valid_locations=source_valid_locations,
        )
        prepared = self._preflight_transfer_plan(
            plan, direction="offload", l1_storage=pre_storage)

        load_task_id = uuid.uuid4().hex
        snapshots = self._reserve_incoming_slots(
            slots, last_access_times, load_task_id,
            acquisition_journal=acquisition_journal)
        try:
            self._execute_transfer_plan(
                prepared, direction="offload", stream=stream)
        except _TransferFenceError:
            # Keep a second source lease that the outer eviction-task cleanup
            # does not own.  Together with the destination loading lease this
            # quarantines both buffers after an indeterminate CUDA failure.
            if pre_storage is not None:
                quarantine_id = f"quarantine-{load_task_id}"
                with pre_storage._slot_available_cond:
                    for source_slot in cur_slots:
                        ref = pre_storage.slot_refs.get(source_slot)
                        if ref is not None:
                            ref.offloading_task_ids.add(quarantine_id)
                            if acquisition_journal is not None:
                                acquisition_journal.record_io_marker_locked(
                                    pre_storage, source_slot, "offloading",
                                    quarantine_id)
                                acquisition_journal.quarantine_io_marker(
                                    pre_storage, source_slot, "offloading",
                                    quarantine_id)
            if acquisition_journal is not None:
                for destination_slot in slots:
                    acquisition_journal.quarantine_io_marker(
                        self, destination_slot, "loading", load_task_id)
            raise
        except BaseException:
            self._rollback_incoming_slots(snapshots, load_task_id)
            raise

        callback_lock = threading.Lock()
        committed = False

        def callback_func(_wait_stream: Optional[torch.cuda.Stream]):
            """Atomically publish only after the host fence in the executor."""

            nonlocal committed
            with callback_lock:
                if committed:
                    return
                try:
                    with self._slot_available_cond:
                        # Revalidate the complete batch before changing a map.
                        for page_id, dst_slot_id in zip(page_ids, slots):
                            ref = self.slot_refs.get(dst_slot_id)
                            if (ref is None
                                    or ref.page_id is not None
                                    or load_task_id not in ref.loading_task_ids):
                                raise RuntimeError(
                                    f"lost offload destination reservation for "
                                    f"page_id={page_id}, slot={dst_slot_id}"
                                )
                            canonical_slot = self.page_id_to_slot.get(page_id)
                            if (canonical_slot is not None
                                    and canonical_slot != dst_slot_id):
                                raise RuntimeError(
                                    f"concurrent canonical page conflict for "
                                    f"page_id={page_id}: existing_slot="
                                    f"{canonical_slot}, incoming_slot={dst_slot_id}"
                                )
                        for page_id, dst_slot_id in zip(page_ids, slots):
                            ref = self.slot_refs[dst_slot_id]
                            ref.page_id = page_id
                            ref.loading_task_ids.discard(load_task_id)
                            self.page_id_to_slot[page_id] = dst_slot_id
                            self.page_id_is_none_slots.pop(dst_slot_id, None)
                            self.slot_valid_locations[dst_slot_id] = set(
                                plan.destination_locations)
                            old_page_id = snapshots[dst_slot_id].old_ref.page_id
                            if old_page_id is not None and old_page_id != page_id:
                                self._multi_lru.remove(old_page_id)
                            self._touch_page(page_id, ref.last_access_time)
                        self._slot_available_cond.notify_all()
                    committed = True
                except BaseException:
                    self._rollback_incoming_slots(snapshots, load_task_id)
                    raise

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
                        self._multi_lru.remove(slot_ref.page_id)
                    self.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id, page_id=None,
                        compute_ref_ids={req_id},
                        last_access_time=last_access_time,
                    )
                    self.page_id_is_none_slots[slot_id] = None
                    # 分配给新调用方；旧 writer 归属失效。
                    self.slot_valid_locations.pop(slot_id, None)

    def occupy_slots_by_page_ids(
        self,
        slots: List[int],
        page_ids: List[int],
        last_access_time: float,
        req_id: str = _INTERNAL_REQ_ID,
        valid_locations: Optional[Set[int]] = None,
    ) -> None:
        """Assign pages to slots and record where their bytes are valid.

        Upload callers populate every registered PagedMemory and may omit
        ``valid_locations``.  COW and other partial-copy callers must pass the
        exact destination set instead of overstating residency.
        """
        if valid_locations is None:
            valid_locations = set(range(len(self.paged_memory_list)))
        with self._lock:
            for slot_id, page_id in zip(slots, page_ids):
                if slot_id in self.slot_refs:
                    slot_ref = self.slot_refs[slot_id]
                    if slot_ref.page_id is not None:
                        del self.page_id_to_slot[slot_ref.page_id]
                        self._multi_lru.remove(slot_ref.page_id)
                    self.page_id_is_none_slots.pop(slot_id, None)
                    self.slot_refs[slot_id] = SlotRef(
                        slot_id=slot_id, page_id=page_id,
                        compute_ref_ids={req_id},
                        last_access_time=last_access_time,
                    )
                    self.page_id_to_slot[page_id] = slot_id
                    self.slot_valid_locations[slot_id] = set(valid_locations)

                    self._touch_page(page_id, last_access_time)

    def reserve_upload_targets(
        self,
        slots: List[int],
        req_id: str,
        task_id: str,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
    ) -> None:
        """Lease unbound upload destinations before any writer is launched."""

        if len(set(slots)) != len(slots):
            raise RuntimeError(f"upload target slots are not unique: {slots}")
        with self._slot_available_cond:
            for slot_id in slots:
                ref = self.slot_refs.get(slot_id)
                if ref is None or ref.page_id is not None:
                    raise RuntimeError(
                        f"upload target slot={slot_id} is not unbound")
                if slot_id in self.free_slots:
                    raise RuntimeError(
                        f"upload target slot={slot_id} was not reserved")
                if (ref.loading_task_ids or ref.offloading_task_ids
                        or ref.uploading_task_ids):
                    raise RuntimeError(
                        f"upload target slot={slot_id} has an active I/O lease")
                if (ref.compute_ref_ids
                        and req_id not in ref.compute_ref_ids):
                    raise RuntimeError(
                        f"upload target slot={slot_id} is owned by "
                        f"{sorted(ref.compute_ref_ids)}, not req_id={req_id}")
            for slot_id in slots:
                self.slot_refs[slot_id].loading_task_ids.add(task_id)
                if acquisition_journal is not None:
                    acquisition_journal.record_io_marker_locked(
                        self, slot_id, "loading", task_id)

    def release_upload_target_leases(
        self, slots: List[int], task_id: str,
    ) -> None:
        """Release a definitely-complete upload lease without publishing."""

        with self._slot_available_cond:
            for slot_id in slots:
                ref = self.slot_refs.get(slot_id)
                if ref is None:
                    continue
                ref.loading_task_ids.discard(task_id)
                if (ref.page_id is None and ref.can_evict()
                        and slot_id not in self.free_slots):
                    self.page_id_is_none_slots[slot_id] = None
                    self.slot_valid_locations.pop(slot_id, None)
                    self.free_slots.append(slot_id)
            self._slot_available_cond.notify_all()

    def commit_uploaded_slots(
        self,
        slots: List[int],
        page_ids: List[int],
        last_access_time: float,
        req_id: str,
        valid_locations: Optional[Set[int]] = None,
        loading_task_id: Optional[str] = None,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
        expected_layout_schema_epoch: Optional[int] = None,
    ) -> List[int]:
        """Atomically bind completed uploads.

        A concurrent producer may publish the same content-addressed page while
        this request is copying into a private target.  In that case the
        existing canonical slot is acquired for ``req_id`` and the private
        target is released as an orphan.  Returned slots are aligned with
        ``page_ids`` and are therefore the only slots the caller may expose.

        """

        if len(slots) != len(page_ids):
            raise RuntimeError(
                f"uploaded slot/page length mismatch: {len(slots)} != "
                f"{len(page_ids)}"
            )
        if valid_locations is None:
            valid_locations = set(range(len(self.paged_memory_list)))

        with self._slot_available_cond:
            if (expected_layout_schema_epoch is not None
                    and self._layout_schema_epoch
                    != expected_layout_schema_epoch):
                raise _LayoutSchemaChangedError(
                    f"layout schema changed during upload: expected_epoch="
                    f"{expected_layout_schema_epoch}, "
                    f"actual_epoch={self._layout_schema_epoch}"
                )
            decisions: List[Tuple[int, int, bool]] = []
            planned_canonical: Dict[int, int] = {}
            for target_slot, page_id in zip(slots, page_ids):
                target_ref = self.slot_refs.get(target_slot)
                loading_is_valid = (
                    target_ref is not None
                    and (
                        (loading_task_id is None
                         and not target_ref.loading_task_ids)
                        or (loading_task_id is not None
                            and target_ref.loading_task_ids == {
                                loading_task_id})
                    )
                )
                if (target_ref is None or target_ref.page_id is not None
                        or not loading_is_valid
                        or target_ref.offloading_task_ids
                        or target_ref.uploading_task_ids
                        or req_id not in target_ref.compute_ref_ids
                        or target_slot in self.free_slots):
                    raise RuntimeError(
                        f"upload target slot={target_slot} is no longer an "
                        f"exclusive reservation for req_id={req_id}"
                    )
                canonical_is_planned = page_id in planned_canonical
                canonical_slot = planned_canonical.get(page_id)
                if canonical_slot is None:
                    canonical_slot = self.page_id_to_slot.get(page_id)
                if canonical_slot is not None and canonical_slot != target_slot:
                    canonical_ref = self.slot_refs.get(canonical_slot)
                    # An offload lease only reads the canonical L1 page.  This
                    # lock lets the commit acquire a compute ref before the
                    # offload fence can evict it, so it remains a valid winner.
                    # A loading lease is different: its contents are not yet
                    # guaranteed complete and therefore cannot be exposed.
                    if (canonical_ref is None
                            or (not canonical_is_planned
                                and canonical_ref.page_id != page_id)
                            or canonical_ref.loading_task_ids):
                        raise RuntimeError(
                            f"canonical page_id={page_id}, slot={canonical_slot} "
                            "is not stable during upload commit"
                        )
                    decisions.append((target_slot, canonical_slot, False))
                else:
                    planned_canonical[page_id] = target_slot
                    decisions.append((target_slot, target_slot, True))

            actual_slots: List[int] = []
            for (target_slot, actual_slot, bind_target), page_id in zip(
                    decisions, page_ids):
                target_ref = self.slot_refs[target_slot]
                if loading_task_id is not None:
                    target_ref.loading_task_ids.discard(loading_task_id)
                if bind_target:
                    target_ref.page_id = page_id
                    target_ref.last_access_time = last_access_time
                    self.page_id_to_slot[page_id] = target_slot
                    self.page_id_is_none_slots.pop(target_slot, None)
                    self.slot_valid_locations[target_slot] = set(valid_locations)
                    self._touch_page(page_id, last_access_time)
                else:
                    canonical_ref = self.slot_refs[actual_slot]
                    if acquisition_journal is None:
                        canonical_ref.compute_ref_ids.add(req_id)
                    else:
                        acquisition_journal.acquire_compute_ref_locked(
                            self, actual_slot, req_id)
                    canonical_ref.last_access_time = last_access_time
                    self._touch_page(page_id, last_access_time)
                    self._release_compute_ref_for_slot(target_slot, req_id)
                actual_slots.append(actual_slot)
            self._slot_available_cond.notify_all()
            return actual_slots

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
        req_id: str = _INTERNAL_REQ_ID,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
        blocking: bool = True,
        timeout: Optional[float] = None,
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
            *match_page_ids* mirrors *page_ids*: hits retain their page ID and
            misses are ``None``.
            *callback_func* is ``None`` if there were no hits.
        """
        if len(page_ids) != len(slots):
            raise RuntimeError(
                f"upload page/slot length mismatch: {len(page_ids)} != "
                f"{len(slots)}"
            )
        match_page_ids: List[Optional[int]] = [None] * len(page_ids)
        source_slots: List[int] = []
        target_slots: List[int] = []
        cur_time = time.time()
        deadline = (
            time.monotonic() + max(0.0, float(timeout))
            if blocking and timeout is not None else None
        )

        upload_task_id = uuid.uuid4().hex
        with self._slot_available_cond:
            stop_at_prefix_miss = False
            for result_idx, page_id in enumerate(page_ids):
                while True:
                    slot_id = self.page_id_to_slot.get(page_id)
                    ref = (self.slot_refs.get(slot_id)
                           if slot_id is not None else None)
                    if slot_id is None or ref is None or ref.page_id != page_id:
                        if prefix_match:
                            # Prefix lookup terminates at the first true miss,
                            # but earlier hits still need their transfer plan
                            # and callback built below.
                            stop_at_prefix_miss = True
                        break
                    if not ref.offloading_task_ids and not ref.loading_task_ids:
                        source_slots.append(slot_id)
                        target_slots.append(slots[result_idx])
                        match_page_ids[result_idx] = page_id
                        ref.uploading_task_ids.add(upload_task_id)
                        if acquisition_journal is not None:
                            acquisition_journal.record_io_marker_locked(
                                self, slot_id, "uploading", upload_task_id)
                        ref.last_access_time = cur_time
                        self._touch_page(page_id, cur_time)
                        break

                    # A page with a loading/offloading lease is transient, not
                    # a cache miss.  Waiting here joins the tier transaction's
                    # publication barrier; falling through to L3/remote could
                    # otherwise report KNOWN_MISS while the bytes are already
                    # moving into or out of this tier.
                    if not blocking:
                        raise RuntimeError(
                            f"{self.storage_level} page_id={page_id} is "
                            "transferring; non-blocking upload cannot wait"
                        )
                    remaining = (
                        None if deadline is None
                        else deadline - time.monotonic()
                    )
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            f"Timeout waiting for transient "
                            f"{self.storage_level} page_id={page_id}"
                        )
                    self._slot_available_cond.wait(timeout=remaining)
                if stop_at_prefix_miss:
                    break

        if not source_slots:
            return match_page_ids, None

        target_marked = False

        def clear_transfer_markers(*, clear_targets: bool = True) -> None:
            with self._slot_available_cond:
                for slot_id in source_slots:
                    ref = self.slot_refs.get(slot_id)
                    if ref is not None:
                        ref.uploading_task_ids.discard(upload_task_id)
                self._slot_available_cond.notify_all()
            if l1_storage is not None and target_marked and clear_targets:
                l1_storage.release_upload_target_leases(
                    target_slots, upload_task_id)

        try:
            plan = build_transfer_plan(
                page_ids=[page_id for page_id in match_page_ids
                          if page_id is not None],
                source_slots=source_slots,
                destination_slots=target_slots,
                source_memories=self.paged_memory_list,
                destination_memories=l1_paged_memories,
            )
            prepared = self._preflight_transfer_plan(
                plan, direction="upload", l1_storage=l1_storage)

            if l1_storage is not None:
                l1_storage.reserve_upload_targets(
                    target_slots, req_id, upload_task_id,
                    acquisition_journal=acquisition_journal)
                target_marked = True

            self._execute_transfer_plan(
                prepared, direction="upload", stream=stream)
        except _TransferFenceError:
            # Source uploading and target loading markers intentionally remain:
            # DMA completion is unknown, so neither side may be recycled.
            if acquisition_journal is not None:
                for source_slot in source_slots:
                    acquisition_journal.quarantine_io_marker(
                        self, source_slot, "uploading", upload_task_id)
                if l1_storage is not None and target_marked:
                    for target_slot in target_slots:
                        acquisition_journal.quarantine_io_marker(
                            l1_storage, target_slot, "loading", upload_task_id)
            raise
        except BaseException:
            clear_transfer_markers()
            raise

        callback_lock = threading.Lock()
        completed = False

        def callback_func(_wait_stream: Optional[torch.cuda.Stream]):
            nonlocal completed
            with callback_lock:
                if completed:
                    return
                # The source lease is complete after the host fence, but the
                # destination loading lease is the transaction's publication
                # barrier and must survive until commit_uploaded_slots binds it.
                clear_transfer_markers(clear_targets=False)
                completed = True

        callback_func._omni_flow_loading_task_id = upload_task_id
        callback_func._omni_flow_destination_locations = set(
            plan.destination_locations)
        callback_func._omni_flow_target_slots = tuple(target_slots)

        return match_page_ids, callback_func

    # ==================================================================
    # Publish (compute ref → cache ref)
    # ==================================================================

    def publish(
        self,
        slot_ids: Union[List[int], int],
        page_ids: Union[List[int], int],
        writer_device_indices: Optional[Set[int]] = None,
        meta_server_public_fn: Optional[Callable] = None,
        dedup_copy_fn: Optional[Callable[[int, int, Set[int], Set[int]], None]] = None,
    ) -> bool:
        """
        Register *page_ids* in *slot_ids*.

        Publish 仅建立 page_id → slot 映射，不再隔式释放 compute 引用。
        如果 slot 有占用者（如 append_to_global_parameters 内部分配），
        调用方应在 publish 后显式调用 free_slots(req_id) 释放引用。

        ``writer_device_indices`` is the authoritative set of physical
        locations containing valid bytes at publication time.
        """
        if writer_device_indices is None:
            writer_device_indices = set(range(len(self.paged_memory_list))) or {0}
        if isinstance(slot_ids, int):
            slot_ids = [slot_ids]
        if isinstance(page_ids, int):
            page_ids = [page_ids]
        if len(slot_ids) != len(page_ids):
            raise ValueError(
                f"publish slot/page length mismatch: "
                f"{len(slot_ids)} != {len(page_ids)}"
            )
        # BUG-45 FIX: per-call entry / per-slot REGISTERED / NOOP 三条 INFO log
        # 在 page_size=1 时每次 publish 都打 2~3 行，吞掉同 session 下一帧 generate
        # 的时间预算（详情见 match_and_evict 处同 BUG-45 注释）。降级为 debug；
        # 错误（page_id mismatch）仍走 ERROR。
        _registered_count = 0
        _noop_count = 0
        _dedup_count = 0
        _residency_merged_count = 0
        with self._lock:
            for slot_id, page_id in zip(slot_ids, page_ids):
                if slot_id not in self.slot_refs:
                    logger.warning(f"publish: slot {slot_id} not found")
                    continue
                ref = self.slot_refs[slot_id]
                if ref.page_id is None:
                    canonical_slot = self.page_id_to_slot.get(page_id)
                    if canonical_slot is not None and canonical_slot != slot_id:
                        # Content-addressed publication is canonical. A private
                        # COW/recompute slot may produce the same page_id as an
                        # existing immutable page; never overwrite that mapping.
                        # A distinct writer may have produced additional TP/PD
                        # locations in this private slot.  Copy only those new
                        # locations into the immutable canonical slot before
                        # merging residency; otherwise the later writer would
                        # be silently lost.
                        canonical_valid = self.slot_valid_locations.setdefault(
                            canonical_slot, set())
                        missing_locations = (
                            set(writer_device_indices) - canonical_valid)
                        if missing_locations and dedup_copy_fn is not None:
                            dedup_copy_fn(
                                slot_id, canonical_slot,
                                set(writer_device_indices), missing_locations,
                            )
                            canonical_valid.update(missing_locations)
                            _residency_merged_count += 1
                        # Keep the private slot unbound until its request
                        # compute ref is released and orphan cleanup recycles it.
                        _dedup_count += 1
                        continue
                    ref.page_id = page_id

                    self.page_id_to_slot[page_id] = slot_id
                    self.page_id_is_none_slots.pop(slot_id, None)
                    self._touch_page(page_id, ref.last_access_time)
                    self.slot_valid_locations[slot_id] = set(writer_device_indices)
                    _registered_count += 1
                elif ref.page_id != page_id:
                    logger.error(
                        f"publish: slot {slot_id} has page_id={ref.page_id}, "
                        f"expected {page_id}"
                    )
                    continue
                else:
                    # page_id -> slot is immutable, but residency is additive:
                    # independent TP/PD writers may publish the same page in
                    # either order.  A full noop here would lose the later
                    # writer's physical shard/copy.
                    valid_locations = self.slot_valid_locations.setdefault(
                        slot_id, set())
                    old_count = len(valid_locations)
                    valid_locations.update(writer_device_indices)
                    if len(valid_locations) == old_count:
                        _noop_count += 1
                    else:
                        _residency_merged_count += 1
        if (_registered_count + _noop_count + _dedup_count
                + _residency_merged_count > 0):
            _dataflow_logger.debug(
                f"[publish][{self.name}] summary slots={len(slot_ids)} "
                f"registered={_registered_count} noop={_noop_count} "
                f"dedup={_dedup_count} "
                f"residency_merged={_residency_merged_count} "
                f"has_meta_fn={meta_server_public_fn is not None} "
                f"map_size={len(self.page_id_to_slot)}"
            )

        if meta_server_public_fn is not None:
            try:
                acknowledged = meta_server_public_fn(
                    param_name=self.name,
                    layout_id=self.get_group_layout_id(),
                    page_ids=page_ids,
                )
                if acknowledged is not True:
                    logger.error(
                        f"[{self.name}] metadata publication was not acknowledged"
                    )
                    return False
                logger.debug(
                    f"[{self.name}] Published {len(page_ids)} page_ids via meta_server"
                )
            except Exception as exc:
                logger.error(
                    f"[{self.name}] meta_server_public_fn failed: {exc}"
                )
                return False
        return True

    # ==================================================================
    # Compute reference management
    # ==================================================================

    def _recycle_orphan_slot_locked(self, slot_id: int) -> bool:
        """Return an idle unbound slot to the allocator.

        The caller must hold ``self._lock``. COW replacement can leave an old
        version alive solely for existing compute/upload leases; whichever
        lease drains last uses this common helper to reclaim it.
        """
        ref = self.slot_refs.get(slot_id)
        if (ref is None or ref.page_id is not None or not ref.can_evict()
                or slot_id in self.page_id_to_slot.values()):
            return False
        self.page_id_is_none_slots[slot_id] = None
        self.slot_valid_locations.pop(slot_id, None)
        if slot_id not in self.free_slots:
            self.free_slots.append(slot_id)
            self._slot_available_cond.notify_all()
        return True

    def _release_compute_ref_for_slot(self, slot_id: int, req_id: str) -> None:
        """Internal: discard *req_id* from one slot's compute_ref_ids.
        Must be called with self._lock held.
        """
        if slot_id not in self.slot_refs:
            return
        ref = self.slot_refs[slot_id]
        # 仅当 req_id 确实在 compute_ref_ids 中时，discard 才可能导致集合变空，
        # 才需要触发 orphan 回收。若 req_id 已被其他路径 discard（如
        # release_cow_orphan_slot），此处不应重复回收。
        was_present = req_id in ref.compute_ref_ids
        ref.compute_ref_ids.discard(req_id)
        if not ref.compute_ref_ids and was_present:
            # COW FIX: 如果该 slot 已被 COW 清理（page_id=None 且不在 page_id_to_slot
            # 中），它是不可被驱逐路径发现的 orphan。当最后一个 compute_ref 被释放时，
            # 必须主动归还到 free_slots，否则 slot 永久泄漏。
            # 正常 cache_ref slot（page_id != None，在 page_id_to_slot 中）不在此
            # 处理——它们由驱逐路径回收。
            self._recycle_orphan_slot_locked(slot_id)
            self._slot_available_cond.notify_all()

    def reassign_compute_refs(
        self,
        slot_groups: List[Tuple[List[int], str]],
        old_req_id: str,
    ) -> None:
        """Atomically replace a batch allocation's temporary reference.

        This keeps orphan empty slots continuously referenced while assigning
        each slice to its real decode request, so they cannot enter free_slots
        between releasing *old_req_id* and adding the new reference.
        """
        with self._lock:
            flat_slots = [slot_id for slots, _ in slot_groups for slot_id in slots]
            if len(flat_slots) != len(set(flat_slots)):
                raise RuntimeError("duplicate slot in compute-ref reassignment")
            for slot_id in flat_slots:
                ref = self.slot_refs.get(slot_id)
                if ref is None or old_req_id not in ref.compute_ref_ids:
                    raise RuntimeError(
                        f"slot={slot_id} is not owned by temporary req={old_req_id}"
                    )
            for slots, req_id in slot_groups:
                for slot_id in slots:
                    ref = self.slot_refs[slot_id]
                    ref.compute_ref_ids.add(req_id)
                    ref.compute_ref_ids.discard(old_req_id)

    def rollback_reassigned_compute_refs(
        self, slot_groups: List[Tuple[List[int], str]], old_req_id: str
    ) -> None:
        """Drop both temporary and real refs after a failed decode transaction."""
        with self._lock:
            for slots, req_id in slot_groups:
                for slot_id in slots:
                    ref = self.slot_refs.get(slot_id)
                    if ref is None:
                        continue
                    if req_id == old_req_id:
                        self._release_compute_ref_for_slot(slot_id, old_req_id)
                    else:
                        ref.compute_ref_ids.discard(old_req_id)
                        self._release_compute_ref_for_slot(slot_id, req_id)

    def free_compute_refs(self, slots: List[int], req_id: str) -> None:
        """Remove *req_id* from compute_ref_ids for each slot in *slots*."""
        with self._lock:
            for slot_id in slots:
                self._release_compute_ref_for_slot(slot_id, req_id)

    def release_cow_orphan_slot(self, slot_id: int, req_id: str) -> None:
        """COW FIX: 释放被 copy-on-write 覆盖的旧 slot。

        问题：COW 路径中，release_slot 的 page_id 映射被 occupy_slots_by_page_ids
        覆盖到 copy_slot 后，release_slot 变成 orphan——slot_refs[slot_id].page_id
        仍指向旧 page_id，但 page_id_to_slot[page_id] 已指向 copy_slot。驱逐路径
        通过 page_id_to_slot 查找 slot，永远找不到 release_slot，导致 slot 永久泄漏。
        累积 page_count 次 COW 后 free_slots 耗尽，get_global_params 在
        _evict_and_wait 中永久阻塞。

        本方法在 COW copy 完成后、occupy_slots_by_page_ids 重绑映射之前调用：
        1. 从 page_id_to_slot 移除旧映射（如果仍指向本 slot）
        2. 清除 slot_refs 中的 page_id、writer_device
        3. 从 LRU 移除
        4. discard 本 req_id 的 compute_ref——触发 orphan 回收把 slot 归还 free_slots

        为什么必须在此 discard compute_ref：release_slot 在 COW 后已被换出
        ret_slots（copy_slot 顶替），因此**不会**进入 global_params_rid_record，
        release_tmp_cache 遍历时永远碰不到它。若不在这里释放引用，release_slot
        的 compute_ref 无人清理、orphan 回收分支永不触发，泄漏依旧。

        double-free 安全性：_release_compute_ref_for_slot 有 was_present 守卫——
        只有当 req_id 确实在场、discard 后集合变空才触发回收。即使未来某路径
        再次对同一 (slot, req_id) discard，因 req_id 已不在场，不会二次归还
        free_slots。
        """
        with self._lock:
            if slot_id not in self.slot_refs:
                return
            ref = self.slot_refs[slot_id]
            old_page_id = ref.page_id
            # 1. 从 page_id_to_slot 移除旧映射（仅当仍指向本 slot 时）
            if old_page_id is not None:
                if self.page_id_to_slot.get(old_page_id) == slot_id:
                    del self.page_id_to_slot[old_page_id]
                ref.page_id = None
                self.page_id_is_none_slots[slot_id] = None
                self.slot_valid_locations.pop(slot_id, None)
                self._multi_lru.remove(old_page_id)
            # 2. discard compute_ref：slot 现为 orphan（page_id=None），
            #    was_present 守卫下的 orphan 回收分支会就地把它归还 free_slots。
            self._release_compute_ref_for_slot(slot_id, req_id)

    def free_compute_refs_by_page_ids(self, page_ids: List[int], req_id: str) -> None:
        """Remove *req_id* from complete or receiving partial pages."""
        with self._lock:
            for page_id in page_ids:
                slot_id = self.page_id_to_slot.get(page_id)
                if slot_id is not None:
                    self._release_compute_ref_for_slot(slot_id, req_id)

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
                        # orphan 回收：COW 后 page_id=None 的 slot 不可被驱逐路径发现
                        if (ref.page_id is None
                                and slot_id not in self.page_id_to_slot.values()):
                            if ref.can_evict() and slot_id not in self.free_slots:
                                self.free_slots.append(slot_id)
                        self._slot_available_cond.notify_all()
        return cleared

    # ==================================================================
    # Transfer helpers (search / free)
    # ==================================================================

    def _resolve_slot_for_page_locked(self, page_id: int) -> Optional[int]:
        """Return the slot holding a complete resident page, or None."""
        return self.page_id_to_slot.get(page_id)

    def search_for_transfer(
        self,
        page_ids: List[int],
        task_id: Optional[str] = None,
        required_locations: Optional[Set[int]] = None,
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
                slot_id = self._resolve_slot_for_page_locked(page_id)
                if slot_id is None:
                    continue
                ref = self.slot_refs[slot_id]
                if ref.loading_task_ids or ref.offloading_task_ids:
                    continue
                if (required_locations is not None
                        and not required_locations.issubset(
                            self.slot_valid_locations.get(slot_id, set()))):
                    continue
                ref.uploading_task_ids.add(task_id)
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
            released = False
            for slot_id in slot_ids:
                if slot_id in self.slot_refs:
                    ref = self.slot_refs[slot_id]
                    if task_id in ref.uploading_task_ids:
                        ref.uploading_task_ids.discard(task_id)
                        released = True
                    self._recycle_orphan_slot_locked(slot_id)
            if released:
                self._slot_available_cond.notify_all()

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

@dataclass
class _CudaCopyFence:
    """Request-local CUDA copy streams, dependencies, and pending batches."""

    streams: Dict[int, torch.cuda.Stream] = field(default_factory=dict)
    source_ready_events: Dict[int, torch.cuda.Event] = field(default_factory=dict)
    copy_batches: Dict[
        Tuple[int, int], List[Tuple[torch.Tensor, torch.Tensor]]
    ] = field(default_factory=lambda: defaultdict(list))
    raw_copy_batches: Dict[
        Tuple[int, int, int], List[Tuple[int, int]]
    ] = field(default_factory=lambda: defaultdict(list))

    def stream_for(self, device_index: int) -> torch.cuda.Stream:
        stream = self.streams.get(device_index)
        if stream is None:
            with torch.cuda.device(device_index):
                stream = torch.cuda.Stream()
            self.streams[device_index] = stream
        return stream

    def wait_for_source(
        self, copy_stream: torch.cuda.Stream, primary: torch.Tensor,
    ) -> None:
        """Order a private copy stream after in-process source writes."""
        source_index = primary.device.index or 0
        event = self.source_ready_events.get(source_index)
        if event is None:
            with torch.cuda.device(source_index):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(source_index))
            self.source_ready_events[source_index] = event
        copy_stream.wait_event(event)

    def add_batch(
        self,
        device_index: int,
        primary: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        self.copy_batches[(device_index, destination.nbytes)].append(
            (primary, destination)
        )

    def add_raw_batch(
        self,
        device_index: int,
        source_device_index: int,
        source_ptr: int,
        destination_ptr: int,
        nbytes: int,
    ) -> None:
        """Collect a full-page copy without materializing short-lived views."""
        self.stream_for(device_index)
        self.raw_copy_batches[
            (device_index, source_device_index, nbytes)
        ].append((source_ptr, destination_ptr))

    def flush_batches(self, batch_size: int) -> None:
        for (device_index, _nbytes), pairs in self.copy_batches.items():
            stream = self.streams[device_index]
            for begin in range(0, len(pairs), batch_size):
                chunk = pairs[begin:begin + batch_size]
                memcpy_batch_async(
                    [source for source, _destination in chunk],
                    [destination for _source, destination in chunk],
                    stream,
                )
        for (device_index, source_device_index, nbytes), pairs \
                in self.raw_copy_batches.items():
            stream = self.streams[device_index]
            with torch.cuda.device(device_index), torch.cuda.stream(stream):
                # The producer publishes a page only after its write has been
                # fenced.  Retain the in-process stream dependency as well for
                # same-process COW and direct callers.
                event = self.source_ready_events.get(source_device_index)
                if event is None:
                    with torch.cuda.device(source_device_index):
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream(
                            source_device_index))
                    self.source_ready_events[source_device_index] = event
                stream.wait_event(event)
                for begin in range(0, len(pairs), batch_size):
                    chunk = pairs[begin:begin + batch_size]
                    memcpy_batch_by_ptr_async(
                        [source for source, _destination in chunk],
                        [destination for _source, destination in chunk],
                        [nbytes] * len(chunk),
                        stream,
                        source_device_indices=[source_device_index],
                    )

    def synchronize(self) -> None:
        for stream in self.streams.values():
            stream.synchronize()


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

    * ``meta_server_can_evict_fn(name, page_ids, n, layout_ids=None,
      all_or_none=False) → approved_ids``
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
        offload_timeout_s: Optional[float] = None,
        upload_timeout_s: Optional[float] = None,
        transfer_batch_window_ms: Optional[float] = None,
        offload_batch_window_ms: Optional[float] = None,
        upload_batch_window_ms: Optional[float] = None,
        remote_copy_batch_window_ms: Optional[float] = None,
        watermark_offload_enabled: Optional[bool] = None,
        watermark_trigger_free_ratio: Optional[float] = None,
        watermark_target_free_ratio: Optional[float] = None,
        watermark_interval_s: Optional[float] = None,
        watermark_max_slots_per_task: Optional[int] = None,
        remote_staging_pool=None,
        offload_metadata_strict: Optional[bool] = None,
        recomputable: bool = False,
        offload_metadata_reconcile_timeout_s: Optional[float] = None,
        offload_metadata_batch_max_pages: Optional[int] = None,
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
            Seconds between retries of failed metadata publications (0 to disable).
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
        self._meta_server_public_fn = meta_server_public_fn
        self.meta_server_public_fn = (
            self._publish_meta_with_retry if meta_server_public_fn is not None else None
        )
        self.meta_server_get_fn = meta_server_get_fn
        # Process-owned, fixed-address buffers.  A provider-side queued
        # REMOTE_COPY_TO intent never captures its source slot/tensor/pointer;
        # those are resolved only after lane admission.  Requester-side target
        # and staging leases belong to the already-admitted UPLOAD transaction
        # and stay bounded by this pool rather than by the provider queue.
        self.remote_staging_pool = remote_staging_pool
        self._watermark_policy_overrides = {
            "trigger_free_ratio": watermark_trigger_free_ratio,
            "target_free_ratio": watermark_target_free_ratio,
            "interval_s": watermark_interval_s,
            "max_slots_per_task": watermark_max_slots_per_task,
        }
        self._lock = threading.Lock()
        configured_offload_timeout = (
            os.environ.get("OMNI_FLOW_OFFLOAD_TIMEOUT_S")
            if offload_timeout_s is None else offload_timeout_s
        )
        self.offload_timeout_s = (
            0.1 if configured_offload_timeout is None
            else max(0.0, float(configured_offload_timeout))
        )
        configured_metadata_strict = (
            os.environ.get("OMNI_FLOW_OFFLOAD_METADATA_STRICT")
            if offload_metadata_strict is None else offload_metadata_strict
        )
        self.offload_metadata_strict = (
            True
            if configured_metadata_strict is None
            else _parse_bool_config(
                configured_metadata_strict,
                name="OMNI_FLOW_OFFLOAD_METADATA_STRICT",
            )
        )

        # One workload capability drives both directions of cache movement:
        # recomputable pages may lose their final provider and may turn a
        # safely rolled-back upload timeout into a cache miss.
        if not isinstance(recomputable, bool):
            raise ValueError("recomputable must be a boolean")
        self.recomputable = recomputable
        if (not self.recomputable
                and not self.offload_metadata_strict):
            raise ValueError(
                "recomputable=false requires "
                "offload_metadata_strict=true"
            )
        configured_metadata_timeout = (
            os.environ.get(
                "OMNI_FLOW_OFFLOAD_METADATA_RECONCILE_TIMEOUT_S")
            if offload_metadata_reconcile_timeout_s is None
            else offload_metadata_reconcile_timeout_s
        )
        self.offload_metadata_reconcile_timeout_s = max(
            0.0,
            float(
                5.0 if configured_metadata_timeout is None
                else configured_metadata_timeout
            ),
        )
        self.offload_metadata_batch_max_pages = max(
            1,
            int(
                128 if offload_metadata_batch_max_pages is None
                else offload_metadata_batch_max_pages
            ),
        )
        configured_upload_timeout = (
            os.environ.get("OMNI_FLOW_UPLOAD_TIMEOUT_S")
            if upload_timeout_s is None else upload_timeout_s
        )
        self.upload_timeout_s = (
            0.5 if configured_upload_timeout is None
            else max(0.0, float(configured_upload_timeout))
        )
        common_batch_window_ms = (
            os.environ.get("OMNI_FLOW_TRANSFER_BATCH_WINDOW_MS", "2")
            if transfer_batch_window_ms is None else transfer_batch_window_ms
        )
        common_batch_window_s = max(
            0.0, float(common_batch_window_ms)) / 1000.0
        self.transfer_batch_windows = {
            TransferKind.OFFLOAD: max(0.0, float(
                offload_batch_window_ms
                if offload_batch_window_ms is not None else os.environ.get(
                    "OMNI_FLOW_OFFLOAD_BATCH_WINDOW_MS",
                    str(common_batch_window_s * 1000.0),
                ))) / 1000.0,
            TransferKind.UPLOAD: max(0.0, float(
                upload_batch_window_ms
                if upload_batch_window_ms is not None else os.environ.get(
                    "OMNI_FLOW_UPLOAD_BATCH_WINDOW_MS",
                    str(common_batch_window_s * 1000.0),
                ))) / 1000.0,
            TransferKind.REMOTE_COPY_TO: max(0.0, float(
                remote_copy_batch_window_ms
                if remote_copy_batch_window_ms is not None else os.environ.get(
                    "OMNI_FLOW_REMOTE_COPY_BATCH_WINDOW_MS",
                    str(common_batch_window_s * 1000.0),
                ))) / 1000.0,
        }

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
        # Typed, workerless single-flight state.  TransferScheduler remains the
        # only physical queue; this registry only joins logical page waiters
        # and promotes a queued PRELOAD when a DEMAND caller arrives.
        self._upload_presence = UploadPresenceRegistry()

        # SlotRef ownership is a set membership, not a reference count. Two
        # concurrent allocation transactions carrying the same req_id cannot
        # independently roll back that one membership. Serialize only that
        # same-request window; unrelated requests retain full concurrency.
        self._request_txn_locks: Dict[str, _RequestTxnLockEntry] = {}
        self._request_txn_locks_guard = threading.Lock()

        # The CUDA streams below are process-wide resources.  A transaction
        # must own its direction from slot selection through copy/fence/commit;
        # otherwise concurrent host threads can reserve many pages, interleave
        # work on one stream, and make one request's synchronize drain another
        # request's transfer.  Keep upload/offload independent so a future
        # two-lane scheduler can preserve direction priority.
        self._offload_admission_lock = threading.Lock()
        self._upload_admission_lock = threading.Lock()

        # One logical coordinator, separate physical lanes.  Existing
        # LevelStorage transactions remain the execution units; the scheduler
        # owns admission/deadline/dependency semantics and never reserves a
        # slot while a task is merely queued.
        self._transfer_scheduler = TransferScheduler(
            worker_counts={
                f"{self.name}:offload": 1,
                f"{self.name}:upload": 1,
            },
            batch_windows=self.transfer_batch_windows,
            thread_name_prefix=f"gp-{self.name}",
        )
        self._watermark_controller = None
        self._watermark_state_lock = threading.Lock()
        self._watermark_suppressed_until: Dict[str, float] = {}
        self._watermark_no_progress_backoff_s = 1.0
        watermark_enabled = (
            str(os.environ.get(
                "OMNI_FLOW_WATERMARK_OFFLOAD_ENABLED", "0")).lower()
            in {"1", "true", "yes", "on"}
            if watermark_offload_enabled is None
            else bool(watermark_offload_enabled)
        )
        if watermark_enabled:
            self.start_watermark_offload()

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

        # Failed metadata publications are retried periodically. Successful
        # publications are never scanned or resent. Redis provider entries have no
        # TTL; dead providers are removed by service discovery, so full-table
        # heartbeat publication only adds O(total_pages) control-plane traffic.
        self.register_interval = register_interval
        self._publish_retry_queue = deque()
        self._publish_retry_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._register_thread: Optional[threading.Thread] = None
        if meta_server_public_fn is not None and register_interval > 0:
            self._register_thread = threading.Thread(
                target=self._register_loop,
                daemon=True,
                name=f"SlotsManager-PublishRetry-{name}",
            )
            self._register_thread.start()

        # Provider metadata reconciliation is ordered independently from the
        # transfer deadline.  A single worker is intentional: if an
        # ensure-absent Redis call times out after committing, a compensating
        # ensure-present is guaranteed to run after that late call, never
        # before it.  Non-strict work is coalesced by page/layout in a bounded
        # outbox; stale cprov remains fail-closed at remote descriptor lookup.
        self._provider_metadata_condition = threading.Condition()
        self._provider_metadata_calls = deque()
        self._provider_metadata_outbox: OrderedDict = OrderedDict()
        # (layout_id, page_id) -> (storage, slot_id, marker).  These markers
        # quarantine an otherwise-resident L1 page after a strict destructive
        # ACK becomes unknown.  They are released only after the ordered
        # desired-state operation eventually ACKs.
        self._provider_metadata_l1_leases: Dict[
            Tuple[str, int], Tuple[Any, int, str]
        ] = {}
        self._provider_metadata_outbox_cap = max(
            1,
            int(os.environ.get(
                "OMNI_FLOW_OFFLOAD_METADATA_OUTBOX_MAX", "4096")),
        )
        # Lifecycle is deliberately two-phase.  ``draining`` closes admission
        # from transfer/publication producers while still allowing the worker
        # to requeue an internally failed desired-state operation.  Only
        # ``stopping`` is terminal.  This distinction is required by dynamic
        # buffer teardown: losing the last retry merely to make the worker exit
        # would let raw registered addresses be released with stale provider
        # metadata still pointing at them.
        self._provider_metadata_draining = False
        self._provider_metadata_stopping = False
        self._provider_metadata_inflight = 0
        self._provider_metadata_thread: Optional[threading.Thread] = None
        if (self.meta_server_can_evict_fn is not None
                or self._meta_server_public_fn is not None):
            self._provider_metadata_thread = threading.Thread(
                target=self._provider_metadata_loop,
                daemon=True,
                name=f"SlotsManager-ProviderMetadata-{name}",
            )
            self._provider_metadata_thread.start()

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def stop(self, *, require_metadata_drained: bool = False) -> None:
        """Stop admission and background control-plane workers.

        Dynamic buffer teardown passes ``require_metadata_drained=True``.  In
        that mode a Redis call which outlives the bounded join raises and the
        caller must keep every registered address alive.  Process shutdown may
        use the default best-effort mode because the launcher immediately
        exits after cleanup and the OS reclaims the process address space.
        """
        upload_presence = getattr(self, "_upload_presence", None)
        if upload_presence is not None:
            upload_presence.close()
        watermark = getattr(self, "_watermark_controller", None)
        if watermark is not None:
            watermark.stop(wait=True)
            self._watermark_controller = None
        scheduler = getattr(self, "_transfer_scheduler", None)
        if scheduler is not None:
            scheduler.shutdown(wait=True)
        # Stop the legacy publication producer before draining the ordered
        # reconciler.  Otherwise a late retrying SADD could be submitted after
        # the final strict SREM and recreate a stale provider during teardown.
        self._stop_event.set()
        if self._register_thread is not None:
            register_thread = self._register_thread
            register_thread.join(timeout=5)
            if register_thread.is_alive():
                message = (
                    f"[{self.name}] metadata publication retry worker did "
                    "not drain within 5.000s"
                )
                logger.error(message)
                if require_metadata_drained:
                    raise TimeoutError(
                        message + "; refusing to release registered buffers"
                    )
            else:
                self._register_thread = None
        self._stop_provider_metadata_reconciler(
            require_drained=require_metadata_drained)

    # ==================================================================
    # Meta-server publication retry (background thread)
    # ==================================================================

    def _publish_meta_with_retry(
        self,
        _on_success: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> bool:
        """Publish once and return an explicit metadata acknowledgement.

        ``_on_success`` is part of the local completion contract, not an RPC
        argument.  It is executed only after the Redis publication returns;
        if either publication or completion callback fails, the pair is kept
        together in the retry queue.  This lets notification follow metadata
        visibility both on the fast path and after a transient Redis failure.
        """
        try:
            self._meta_server_public_fn(**kwargs)
            if _on_success is not None:
                _on_success()
        except Exception as exc:
            if self._register_thread is None:
                logger.error(
                    f"[SlotsManager-{self.name}] metadata publication failed "
                    f"and retry is disabled: {exc}"
                )
                return False
            with self._publish_retry_lock:
                self._publish_retry_queue.append(
                    (dict(kwargs), 3, _on_success)
                )
            logger.warning(
                f"[SlotsManager-{self.name}] metadata publication failed; "
                f"queued for 3 retries: {exc}"
            )
            return False
        return True

    def _register_loop(self) -> None:
        """Retry failed metadata publications without rescanning resident pages."""
        while not self._stop_event.wait(timeout=self.register_interval):
            self._retry_failed_publications()

    def _publication_still_local(self, kwargs) -> bool:
        """Return whether every page is still a complete serviceable L1 copy.

        A page mapping alone is insufficient: an offload reservation keeps
        the mapping until its fence/metadata commit, and a retrying SADD in
        that window could otherwise run after the ordered SREM and resurrect
        a lower-only provider.  Real LevelStorage instances therefore use the
        same full-residency predicate as remote serving.  The small mapping
        fallback is retained only for legacy unit-test duck types which have
        no tensor schema at all.
        """
        page_ids = list(kwargs.get("page_ids") or [])
        layout_id = kwargs.get("layout_id")
        if not page_ids:
            return False
        for storage in self.storages:
            if storage.get_group_layout_id() != layout_id:
                continue
            if (hasattr(storage, "snapshot_layout_schema")
                    and hasattr(storage, "slot_refs")
                    and hasattr(storage, "slot_valid_locations")):
                resident = set(self._complete_l1_resident_page_ids(
                    page_ids,
                    layout_id=str(layout_id),
                ))
                return all(int(page_id) in resident for page_id in page_ids)
            with storage._lock:
                return all(page_id in storage.page_id_to_slot for page_id in page_ids)
        return False

    def _retry_failed_publications(self) -> None:
        with self._publish_retry_lock:
            pending = list(self._publish_retry_queue)
            self._publish_retry_queue.clear()
        for kwargs, retries_left, on_success in pending:
            if not self._publication_still_local(kwargs):
                continue

            # Serialize retrying SADD with strict/non-strict desired-state
            # SREM operations.  The callback owns its retry bookkeeping so a
            # caller-side reconciliation wait timeout cannot lose a later
            # Redis failure after the worker eventually unblocks.
            def _attempt(
                _kwargs=dict(kwargs),
                _retries_left=int(retries_left),
                _on_success=on_success,
            ) -> None:
                if not self._publication_still_local(_kwargs):
                    return
                try:
                    self._meta_server_public_fn(**_kwargs)
                    if _on_success is not None:
                        _on_success()
                except Exception as exc:
                    if _retries_left > 1:
                        with self._publish_retry_lock:
                            self._publish_retry_queue.append((
                                _kwargs,
                                _retries_left - 1,
                                _on_success,
                            ))
                    else:
                        logger.error(
                            f"[SlotsManager-{self.name}] metadata publication "
                            f"failed after 3 retries: {exc}"
                        )

            try:
                self._run_provider_metadata_sync(
                    _attempt,
                    description=(
                        f"retry provider publish param="
                        f"{kwargs.get('param_name')} pages="
                        f"{kwargs.get('page_ids')} layout="
                        f"{kwargs.get('layout_id')}"
                    ),
                )
            except TimeoutError:
                # The ordered worker still owns and will finish ``_attempt``;
                # re-enqueueing here would create a second concurrent retry.
                logger.warning(
                    f"[SlotsManager-{self.name}] metadata publication retry "
                    "continues asynchronously after reconciliation wait "
                    "budget expired"
                )
            except Exception as exc:
                # Reconciler shutdown is terminal for this pool.  No physical
                # address may be freed until stop(require_metadata_drained)
                # confirms that already-admitted work has settled.
                logger.warning(
                    f"[SlotsManager-{self.name}] metadata publication retry "
                    f"could not enter ordered reconciler: {exc}"
                )

    # ==================================================================
    # L1 provider desired-state reconciliation
    # ==================================================================

    def _run_provider_metadata_sync(
        self,
        callback: Callable[[], Any],
        *,
        description: str,
    ) -> Any:
        """Run one ordered metadata call with an independent wait budget.

        The Redis call itself may outlive the caller's budget.  It remains on
        the single reconciler worker, so a compensating ensure-present is
        ordered strictly after an ambiguous late ensure-absent.  The caller
        therefore returns on time without ever making an L1 slot reusable
        while a late destructive call can still overtake its compensation.
        """

        thread = getattr(self, "_provider_metadata_thread", None)
        if thread is None:
            # Lightweight fixtures without metadata callbacks do not start a
            # worker.  Preserve a useful fail-fast error instead of silently
            # treating the desired state as acknowledged.
            return callback()
        if threading.current_thread() is thread:
            return callback()
        call = _ProviderMetadataCall(
            callback=callback,
            description=description,
        )
        condition = self._provider_metadata_condition
        with condition:
            if self._provider_metadata_stopping:
                raise RuntimeError(
                    f"provider metadata reconciler is stopping: {description}"
                )
            if self._provider_metadata_draining:
                raise RuntimeError(
                    f"provider metadata reconciler is draining: {description}"
                )
            self._provider_metadata_calls.append(call)
            condition.notify()
        timeout = self.offload_metadata_reconcile_timeout_s
        if not call.done.wait(timeout=timeout):
            raise TimeoutError(
                f"provider metadata reconciliation timed out after "
                f"{timeout:.3f}s: {description}"
            )
        if call.error is not None:
            raise call.error
        return call.result

    def _enqueue_provider_metadata(
        self,
        *,
        param_name: str,
        page_ids: List[int],
        layout_ids: List[str],
        desired_present: bool,
        _internal_retry: bool = False,
    ) -> bool:
        """Coalesce desired state in an in-memory outbox.

        Ordinary non-strict entries are bounded and may be coalesced/dropped
        under sustained control-plane failure.  An entry which owns a strict
        L1 metadata-reconciliation lease is different: dropping it would
        strand the slot's ``offloading_task_ids`` marker forever.  Such keys
        are therefore non-evictable and may temporarily take the outbox over
        its soft capacity until Redis acknowledges their terminal state.
        """

        unique_pages = tuple(dict.fromkeys(int(pid) for pid in page_ids))
        unique_layouts = tuple(dict.fromkeys(str(lid) for lid in layout_ids))
        if not unique_pages or not unique_layouts:
            return True
        dropped = []
        condition = self._provider_metadata_condition
        with condition:
            metadata_draining = bool(getattr(
                self, "_provider_metadata_draining", False))
            if (self._provider_metadata_stopping
                    or (metadata_draining
                        and not _internal_retry)):
                lifecycle = (
                    "stopping" if self._provider_metadata_stopping
                    else "draining"
                )
                logger.error(
                    f"[{self.name}] provider metadata outbox is {lifecycle}; "
                    f"cannot enqueue desired_present={desired_present} "
                    f"pages={unique_pages} layouts={unique_layouts}"
                )
                return False
            for layout_id in unique_layouts:
                for page_id in unique_pages:
                    key = (str(param_name), layout_id, page_id)
                    if key in self._provider_metadata_outbox:
                        self._provider_metadata_outbox[key] = bool(
                            desired_present)
                        self._provider_metadata_outbox.move_to_end(key)
                        continue
                    if (len(self._provider_metadata_outbox)
                            >= self._provider_metadata_outbox_cap):
                        droppable_key = next(
                            (
                                queued_key
                                for queued_key in self._provider_metadata_outbox
                                if (queued_key[1], queued_key[2])
                                not in self._provider_metadata_l1_leases
                            ),
                            None,
                        )
                        key_holds_strict_lease = (
                            (key[1], key[2])
                            in self._provider_metadata_l1_leases
                        )
                        if droppable_key is not None:
                            dropped.append((
                                droppable_key,
                                self._provider_metadata_outbox.pop(
                                    droppable_key),
                            ))
                        elif not key_holds_strict_lease:
                            # Every queued item protects a strict-unknown L1
                            # address.  Preserve them and reject only this
                            # best-effort non-strict update.
                            dropped.append((key, bool(desired_present)))
                            continue
                    self._provider_metadata_outbox[key] = bool(desired_present)
            condition.notify()
        if dropped:
            # Non-strict mode deliberately cannot backpressure the slot
            # transaction.  A stale advertisement is safe because the remote
            # provider validates exact full L1 residency before exposing any
            # pointer; this error remains operationally actionable.
            logger.error(
                f"[{self.name}] provider metadata outbox capacity="
                f"{self._provider_metadata_outbox_cap} exceeded; dropped "
                f"{len(dropped)} oldest desired-state entries"
            )
        return not dropped

    def _complete_l1_resident_page_ids(
        self,
        page_ids: List[int],
        *,
        layout_id: Optional[str] = None,
        allow_metadata_reconcile_lease: bool = False,
    ) -> List[int]:
        """Return only pages that are complete remote-serviceable L1 copies."""

        if not self.storages:
            return []
        storage = self.storages[0]
        if str(getattr(storage, "storage_level", self.storage_level)).lower() != "l1":
            return []
        # snapshot_layout_schema owns storage._lock.  Take it before the
        # residency critical section: the lock is deliberately non-reentrant.
        schema = storage.snapshot_layout_schema()
        if (layout_id is not None
                and schema.group_layout_id != str(layout_id)):
            return []
        required_locations = set(schema.valid_locations)
        if not required_locations:
            return []
        with storage._lock:
            if (storage._layout_schema_epoch != schema.epoch
                    or storage.group_layout_id != schema.group_layout_id):
                # A concurrent schema registration invalidates this sample.
                # The caller/outbox will retry against a fresh snapshot.
                return []
            resident = []
            for page_id in dict.fromkeys(int(pid) for pid in page_ids):
                ignored_offloading_ids = set()
                if allow_metadata_reconcile_lease and layout_id is not None:
                    with self._provider_metadata_condition:
                        lease = self._provider_metadata_l1_leases.get(
                            (str(layout_id), page_id))
                    if lease is not None:
                        ignored_offloading_ids.add(lease[2])
                slot_id = storage.page_id_to_slot.get(page_id)
                ref = storage.slot_refs.get(slot_id) \
                    if slot_id is not None else None
                if (ref is None
                        or ref.page_id != page_id
                        or ref.loading_task_ids
                        or (set(ref.offloading_task_ids)
                            - ignored_offloading_ids)
                        or slot_id in storage.free_slots
                        or slot_id in storage.page_id_is_none_slots):
                    continue
                valid = set(storage.slot_valid_locations.get(slot_id, set()))
                if required_locations.issubset(valid):
                    resident.append(page_id)
            return resident

    def _apply_provider_present(
        self,
        *,
        param_name: str,
        page_ids: List[int],
        layout_ids: List[str],
        allow_metadata_reconcile_lease: bool = False,
    ) -> List[int]:
        """Synchronously ensure cprov is present for complete L1 pages only."""

        if self._meta_server_public_fn is None:
            raise RuntimeError("provider publication callback is unavailable")
        published = []
        for layout_id in dict.fromkeys(str(lid) for lid in layout_ids):
            resident = self._complete_l1_resident_page_ids(
                page_ids,
                layout_id=layout_id,
                allow_metadata_reconcile_lease=(
                    allow_metadata_reconcile_lease),
            )
            if not resident:
                continue
            self._meta_server_public_fn(
                param_name=param_name,
                layout_id=layout_id,
                page_ids=resident,
            )
            published.extend(resident)
        return list(dict.fromkeys(published))

    def _pin_l1_provider_metadata_leases(
        self,
        *,
        page_ids: List[int],
        slots: List[int],
        layout_id: str,
    ) -> None:
        """Keep strict-unknown L1 pages out of eviction/reuse."""

        if not page_ids:
            return
        storage = self.storages[0]
        new_leases = {}
        with storage._slot_available_cond:
            for page_id, slot_id in zip(page_ids, slots):
                ref = storage.slot_refs.get(slot_id)
                if (ref is None or ref.page_id != page_id
                        or storage.page_id_to_slot.get(page_id) != slot_id):
                    raise RuntimeError(
                        f"cannot pin provider metadata lease for page_id="
                        f"{page_id}, slot={slot_id}: L1 identity changed"
                    )
                key = (str(layout_id), int(page_id))
                with self._provider_metadata_condition:
                    existing = self._provider_metadata_l1_leases.get(key)
                if existing is not None:
                    continue
                marker = f"metadata-reconcile-{uuid.uuid4().hex}"
                ref.offloading_task_ids.add(marker)
                new_leases[key] = (storage, int(slot_id), marker)
        if new_leases:
            with self._provider_metadata_condition:
                self._provider_metadata_l1_leases.update(new_leases)

    def _release_l1_provider_metadata_leases(
        self,
        *,
        page_ids: List[int],
        layout_ids: List[str],
    ) -> None:
        """Release strict quarantine only after desired-state ACK."""

        leases = []
        with self._provider_metadata_condition:
            for layout_id in dict.fromkeys(str(lid) for lid in layout_ids):
                for page_id in dict.fromkeys(int(pid) for pid in page_ids):
                    lease = self._provider_metadata_l1_leases.pop(
                        (layout_id, page_id), None)
                    if lease is not None:
                        leases.append(lease)
            self._provider_metadata_condition.notify_all()
        by_storage: Dict[int, Tuple[Any, List[Tuple[int, str]]]] = {}
        for storage, slot_id, marker in leases:
            entry = by_storage.setdefault(id(storage), (storage, []))
            entry[1].append((slot_id, marker))
        for _storage_id in sorted(by_storage):
            storage, rows = by_storage[_storage_id]
            with storage._slot_available_cond:
                for slot_id, marker in rows:
                    ref = storage.slot_refs.get(slot_id)
                    if ref is not None:
                        ref.offloading_task_ids.discard(marker)
                storage._slot_available_cond.notify_all()

    def _apply_provider_absent(
        self,
        *,
        param_name: str,
        page_ids: List[int],
        layout_ids: List[str],
        require_all: bool,
        require_alternate_provider: bool = False,
    ) -> List[int]:
        """Synchronously ensure cprov is absent after Redis safety checks."""

        if self.meta_server_can_evict_fn is None:
            raise RuntimeError("provider eviction callback is unavailable")
        unique_pages = list(dict.fromkeys(int(pid) for pid in page_ids))
        if not unique_pages:
            return []
        unique_layouts = list(dict.fromkeys(str(lid) for lid in layout_ids))
        approved = []
        wave_size = (
            self.offload_metadata_batch_max_pages
            if require_all else len(unique_pages)
        )
        for start in range(0, len(unique_pages), wave_size):
            wave = unique_pages[start:start + wave_size]
            eviction_kwargs = {
                "layout_ids": unique_layouts,
                "all_or_none": require_all,
            }
            # Preserve the callback surface when the workload does not require
            # a second complete provider.
            if require_alternate_provider:
                eviction_kwargs["require_alternate_provider"] = True
            approved_raw = self.meta_server_can_evict_fn(
                param_name,
                wave,
                len(wave),
                # Each bounded wave validates fully before any SREM.  Earlier
                # successful waves remain protected by the transaction-wide
                # L1 metadata lease until every wave succeeds.
                **eviction_kwargs,
            )
            if approved_raw is None:
                raise RuntimeError(
                    "provider ensure-absent returned no metadata acknowledgement"
                )
            wave_approved = list(dict.fromkeys(
                int(pid) for pid in approved_raw))
            if require_all:
                approved_set = set(wave_approved)
                missing = [pid for pid in wave if pid not in approved_set]
                if missing:
                    raise _ProviderMetadataRejectedError(
                        f"provider ensure-absent rejected pages={missing} "
                        f"param={param_name} layouts={unique_layouts}"
                    )
            approved.extend(wave_approved)
        return approved

    def _process_provider_metadata_outbox(
        self,
        entries: List[Tuple[Tuple[str, str, int], bool]],
    ) -> bool:
        """Apply one async wave and requeue any unsettled desired state."""

        groups: Dict[Tuple[str, str, bool], List[int]] = defaultdict(list)
        for (param_name, layout_id, page_id), _requested in entries:
            # Canonical L1 residency is authoritative when an async entry
            # finally executes.  This turns a late absent into present after a
            # concurrent promotion, and drops lower-only publish attempts.
            desired_present = bool(self._complete_l1_resident_page_ids(
                [page_id],
                layout_id=layout_id,
                allow_metadata_reconcile_lease=True,
            ))
            groups[(param_name, layout_id, desired_present)].append(page_id)

        all_ok = True
        for (param_name, layout_id, desired_present), page_ids in groups.items():
            try:
                if desired_present:
                    self._apply_provider_present(
                        param_name=param_name,
                        page_ids=page_ids,
                        layout_ids=[layout_id],
                        allow_metadata_reconcile_lease=True,
                    )
                else:
                    self._apply_provider_absent(
                        param_name=param_name,
                        page_ids=page_ids,
                        layout_ids=[layout_id],
                        require_all=True,
                    )
            except BaseException:
                all_ok = False
                logger.warning(
                    f"[{self.name}] async provider metadata reconcile failed "
                    f"desired_present={desired_present} pages={page_ids} "
                    f"layout={layout_id}; queued for retry",
                    exc_info=True,
                )
                self._enqueue_provider_metadata(
                    param_name=param_name,
                    page_ids=page_ids,
                    layout_ids=[layout_id],
                    desired_present=desired_present,
                    _internal_retry=True,
                )
                continue

            # Close the bind/remove race: if physical L1 state changed during
            # the Redis call, enqueue the new desired state behind this ACK.
            # Keep the lease until that follow-up ACK: releasing it first would
            # make the corrective entry droppable at the outbox soft cap and
            # could let strict teardown miss a stale provider advertisement.
            terminal_pages = []
            for page_id in page_ids:
                actual_present = bool(self._complete_l1_resident_page_ids(
                    [page_id], layout_id=layout_id,
                    allow_metadata_reconcile_lease=True))
                if actual_present != desired_present:
                    self._enqueue_provider_metadata(
                        param_name=param_name,
                        page_ids=[page_id],
                        layout_ids=[layout_id],
                        desired_present=actual_present,
                        _internal_retry=True,
                    )
                else:
                    terminal_pages.append(page_id)
            if terminal_pages:
                self._release_l1_provider_metadata_leases(
                    page_ids=terminal_pages,
                    layout_ids=[layout_id],
                )
        return all_ok

    def _provider_metadata_loop(self) -> None:
        condition = self._provider_metadata_condition
        while True:
            call = None
            entries = []
            with condition:
                while (not self._provider_metadata_calls
                       and not self._provider_metadata_outbox):
                    if self._provider_metadata_stopping:
                        return
                    condition.wait()
                if self._provider_metadata_calls:
                    call = self._provider_metadata_calls.popleft()
                else:
                    first_key, first_desired = next(iter(
                        self._provider_metadata_outbox.items()))
                    first_group = (first_key[0], first_key[1], first_desired)
                    for key, desired in list(
                            self._provider_metadata_outbox.items()):
                        if (key[0], key[1], desired) != first_group:
                            continue
                        entries.append((key, desired))
                        self._provider_metadata_outbox.pop(key, None)
                        if len(entries) >= 128:
                            break
                self._provider_metadata_inflight += 1

            if call is not None:
                try:
                    call.result = call.callback()
                except BaseException as exc:
                    call.error = exc
                finally:
                    call.done.set()
                    with condition:
                        self._provider_metadata_inflight -= 1
                        condition.notify_all()
                continue

            try:
                settled = self._process_provider_metadata_outbox(entries)
            finally:
                with condition:
                    self._provider_metadata_inflight -= 1
                    condition.notify_all()
            if not settled:
                with condition:
                    if not self._provider_metadata_stopping:
                        condition.wait(timeout=min(
                            1.0, max(0.05, float(self.register_interval))))

    def _provider_metadata_marker_count(self) -> int:
        """Count physical metadata-reconciliation markers still installed.

        The lease map is the normal owner of these markers, but teardown also
        verifies the physical SlotRef state.  This catches an invariant breach
        where a lease record was lost while its slot remained unavailable (or,
        worse, where buffer teardown would otherwise proceed under that marker).
        Storage locks are never taken while holding the metadata condition: the
        pin path intentionally takes them in the opposite order.
        """

        count = 0
        for storage in list(getattr(self, "storages", ())):
            lock = getattr(storage, "_lock", None)
            refs = getattr(storage, "slot_refs", None)
            if lock is None or refs is None:
                continue
            with lock:
                count += sum(
                    1
                    for ref in refs.values()
                    for marker in ref.offloading_task_ids
                    if str(marker).startswith("metadata-reconcile-")
                )
        return count

    def _provider_metadata_pending_state(self) -> Dict[str, int]:
        condition = self._provider_metadata_condition
        with condition:
            state = {
                "calls": len(self._provider_metadata_calls),
                "outbox": len(self._provider_metadata_outbox),
                "inflight": int(self._provider_metadata_inflight),
                "leases": len(self._provider_metadata_l1_leases),
            }
        state["markers"] = self._provider_metadata_marker_count()
        return state

    @staticmethod
    def _provider_metadata_state_drained(state: Dict[str, int]) -> bool:
        return all(int(value) == 0 for value in state.values())

    def _stop_provider_metadata_reconciler(
        self,
        *,
        require_drained: bool = False,
    ) -> None:
        thread = getattr(self, "_provider_metadata_thread", None)
        condition = self._provider_metadata_condition
        join_timeout = max(
            0.1, 2.0 * self.offload_metadata_reconcile_timeout_s)

        if require_drained:
            # Preserve stop() idempotence after a previously successful strict
            # drain while still validating orphaned state in workerless pools.
            if (thread is None and self._provider_metadata_state_drained(
                    self._provider_metadata_pending_state())):
                return
            # DRAINING rejects new transfer/publication work but is not a
            # terminal state: internal desired-state retries remain admissible.
            # If the budget expires, leave both this state and the worker alive
            # so Redis recovery can settle the lease and a second stop() can
            # complete safely.
            with condition:
                if self._provider_metadata_stopping:
                    raise RuntimeError(
                        f"[{self.name}] provider metadata reconciler already "
                        "entered terminal stopping state"
                    )
                self._provider_metadata_draining = True
                condition.notify_all()

            deadline = time.monotonic() + join_timeout
            last_state: Dict[str, int] = {}
            while True:
                last_state = self._provider_metadata_pending_state()
                if self._provider_metadata_state_drained(last_state):
                    break
                if thread is None or not thread.is_alive():
                    raise RuntimeError(
                        f"[{self.name}] provider metadata worker exited with "
                        f"unresolved state={last_state}; refusing to release "
                        "registered buffers"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    message = (
                        f"[{self.name}] provider metadata reconciler did not "
                        f"drain within {join_timeout:.3f}s; "
                        f"unresolved={last_state}"
                    )
                    logger.error(message)
                    raise TimeoutError(
                        message + "; refusing to release registered buffers"
                    )
                with condition:
                    condition.wait(timeout=min(0.05, remaining))

            # Recheck the condition-owned state while making STOPPING visible.
            # New external enqueue is already closed by DRAINING; this closes
            # the small observation-to-stop race with a late internal retry.
            with condition:
                condition_state = {
                    "calls": len(self._provider_metadata_calls),
                    "outbox": len(self._provider_metadata_outbox),
                    "inflight": int(self._provider_metadata_inflight),
                    "leases": len(self._provider_metadata_l1_leases),
                }
                if any(condition_state.values()):
                    # Keep DRAINING and make the caller retry teardown.  This
                    # branch is only reachable if an invariant-breaking direct
                    # producer bypassed the already-closed scheduler.
                    raise RuntimeError(
                        f"[{self.name}] provider metadata state changed during "
                        f"drain finalization: {condition_state}; refusing to "
                        "release registered buffers"
                    )
                self._provider_metadata_stopping = True
                condition.notify_all()

            if thread is not None:
                thread.join(timeout=join_timeout)
                if thread.is_alive():
                    message = (
                        f"[{self.name}] drained provider metadata worker did "
                        f"not stop within {join_timeout:.3f}s"
                    )
                    logger.error(message)
                    raise TimeoutError(
                        message + "; refusing to release registered buffers"
                    )
            self._provider_metadata_thread = None
            self._provider_metadata_draining = False
            return

        # Process-exit/best-effort mode keeps the historical bounded join.  It
        # may abandon retry state because no dynamic raw-buffer teardown follows
        # this path; callers which release registered addresses must request the
        # strict drain above.
        with condition:
            self._provider_metadata_draining = False
            self._provider_metadata_stopping = True
            condition.notify_all()
        if thread is None:
            return
        thread.join(timeout=join_timeout)
        if thread.is_alive():
            logger.error(
                f"[{self.name}] provider metadata reconciler did not stop "
                f"within {join_timeout:.3f}s"
            )
        else:
            self._provider_metadata_thread = None

    def _restore_evicted_provider_metadata(
        self,
        *,
        param_name: str,
        page_ids: List[int],
        layout_ids: List[str],
    ) -> None:
        """Reconcile rollback to ``present`` for complete L1 pages only.

        cprov advertises a remotely serviceable block-layout page, not generic
        local durability.  CPU/SSD universal-layout copies are intentionally
        excluded: publishing a lower-only page would route remote requests to
        an endpoint which must reject it.
        """

        unique_pages = list(dict.fromkeys(int(pid) for pid in page_ids))
        unique_layouts = list(dict.fromkeys(str(lid) for lid in layout_ids))
        resident_by_layout: Dict[str, List[int]] = {}
        pinned_absent_by_layout: Dict[str, List[int]] = {}
        for layout_id in unique_layouts:
            resident = self._complete_l1_resident_page_ids(
                unique_pages,
                layout_id=layout_id,
                allow_metadata_reconcile_lease=True,
            )
            resident_by_layout[layout_id] = resident
            resident_set = set(resident)
            with self._provider_metadata_condition:
                pinned_absent_by_layout[layout_id] = [
                    page_id
                    for page_id in unique_pages
                    if page_id not in resident_set
                    and (layout_id, page_id)
                    in self._provider_metadata_l1_leases
                ]

        if not any(resident_by_layout.values()) \
                and not any(pinned_absent_by_layout.values()):
            return

        if not self.offload_metadata_strict:
            for layout_id, resident in resident_by_layout.items():
                if resident:
                    self._enqueue_provider_metadata(
                        param_name=param_name,
                        page_ids=resident,
                        layout_ids=[layout_id],
                        desired_present=True,
                    )
            for layout_id, absent in pinned_absent_by_layout.items():
                if absent:
                    self._enqueue_provider_metadata(
                        param_name=param_name,
                        page_ids=absent,
                        layout_ids=[layout_id],
                        desired_present=False,
                    )
            return
        try:
            def _reconcile_then_release() -> None:
                release_pages = []
                for layout_id, resident in resident_by_layout.items():
                    if resident:
                        self._apply_provider_present(
                            param_name=param_name,
                            page_ids=resident,
                            layout_ids=[layout_id],
                            allow_metadata_reconcile_lease=True,
                        )
                        release_pages.extend(resident)
                for layout_id, absent in pinned_absent_by_layout.items():
                    if absent:
                        self._apply_provider_absent(
                            param_name=param_name,
                            page_ids=absent,
                            layout_ids=[layout_id],
                            require_all=True,
                        )
                        release_pages.extend(absent)
                self._release_l1_provider_metadata_leases(
                    page_ids=list(dict.fromkeys(release_pages)),
                    layout_ids=unique_layouts,
                )

            self._run_provider_metadata_sync(
                _reconcile_then_release,
                description=(
                    f"ensure-present rollback param={param_name} "
                    f"pages={unique_pages} layouts={unique_layouts}"
                ),
            )
        except BaseException:
            # Strict failure remains visible to the caller, while the ordered
            # outbox retains eventual recovery after Redis becomes healthy.
            for layout_id, resident in resident_by_layout.items():
                if resident:
                    self._enqueue_provider_metadata(
                        param_name=param_name,
                        page_ids=resident,
                        layout_ids=[layout_id],
                        desired_present=True,
                    )
            for layout_id, absent in pinned_absent_by_layout.items():
                if absent:
                    self._enqueue_provider_metadata(
                        param_name=param_name,
                        page_ids=absent,
                        layout_ids=[layout_id],
                        desired_present=False,
                    )
            raise
        logger.warning(
            f"[{self.name}] restored L1 provider metadata after transfer "
            f"rollback pages={unique_pages} layouts={unique_layouts}"
        )

    def _ensure_l1_provider_absent_before_reuse(
        self,
        *,
        page_ids: List[int],
        layout_ids: List[str],
        require_alternate_provider: bool = False,
        blocking: bool = True,
        deadline: Optional[float] = None,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        """Strict commit gate after copy/fence and before L1 slot reuse.

        A remote reader can acquire its provider lock after eviction planning
        but before this final Redis commit.  That is normal contention, not a
        failed copy.  Keep the already-copied source slots quarantined and
        retry only the metadata commit until the caller's real deadline.  In
        particular, do not unwind the whole allocation and repeatedly copy
        the same victims while the remote reader is still draining.
        """

        wait_started = _provider_conflict_monotonic()
        if blocking and deadline is None:
            # Production callers normally pass _offload's absolute deadline.
            # Keep direct/private embedders bounded as well; an unavailable
            # provider lock must never turn this shared scheduler lane into an
            # infinite wait.
            deadline = wait_started + max(
                0.0, float(getattr(self, "offload_timeout_s", 0.1)))
        conflicts = 0
        while True:
            if heartbeat_fn is not None:
                heartbeat_fn(_provider_conflict_monotonic() - wait_started)
            try:
                self._run_provider_metadata_sync(
                    lambda: self._apply_provider_absent(
                        param_name=self.name,
                        page_ids=page_ids,
                        layout_ids=layout_ids,
                        require_all=True,
                        require_alternate_provider=require_alternate_provider,
                    ),
                    description=(
                        f"ensure-absent commit param={self.name} "
                        f"pages={page_ids} layouts={layout_ids} "
                        f"alternate_required={require_alternate_provider}"
                    ),
                )
                return
            except _ProviderMetadataRejectedError as error:
                if not blocking:
                    raise
                conflicts += 1
                retry_delay = min(
                    0.005 * (2 ** min(conflicts - 1, 5)),
                    0.1,
                )
                now = _provider_conflict_monotonic()
                if deadline is not None and now + retry_delay >= deadline:
                    error_type = (
                        _AlternateProviderBackpressureError
                        if require_alternate_provider
                        else TransferDeadlineExceeded
                    )
                    raise error_type(
                        f"{self.name} provider-conflict strict-commit "
                        f"deadline expired after {conflicts} retries"
                    ) from error
                # Log the first conflict and then powers of two.  A protected
                # page may legitimately remain busy for the lifetime of a
                # decode request; logging every 100 ms would turn expected
                # backpressure into thousands of warning lines.
                if conflicts == 1 or conflicts & (conflicts - 1) == 0:
                    logger.warning(
                        "[%s] provider metadata is busy at strict commit; "
                        "keeping copied L1 victims reserved and retrying "
                        "count=%s pages=%s",
                        self.name, conflicts, len(page_ids),
                    )
                _sleep_provider_conflict_retry(retry_delay)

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
        _acquisition_journal: Optional[_AcquisitionJournal] = None,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
    ) -> Tuple[List[int], Dict[int, int]]:
        """Submit one request-capacity cascade to the shared offload lane.

        The absolute deadline covers queue admission and planning.  If it
        expires while CUDA/IO is already running, this call drains the worker
        before rolling back its request ownership; it never reuses a buffer
        whose copy completion is unknown.
        """

        own_journal = _acquisition_journal is None
        acquisition_journal = (
            _acquisition_journal or _AcquisitionJournal())
        configured_offload_timeout = getattr(
            self, "offload_timeout_s", None)
        if blocking:
            budgets = [
                float(value)
                for value in (timeout, configured_offload_timeout)
                if value is not None
            ]
            # The RPC/request transaction may expose a larger overall budget,
            # but capacity demotion has its own configurable SLA.  Use the
            # tighter bound so a long request cannot turn the short offload
            # policy into an unbounded allocator stall.
            resolved_timeout = min(budgets) if budgets else None
        else:
            resolved_timeout = timeout
        absolute_deadline = (
            time.monotonic() + max(0.0, float(resolved_timeout))
            if blocking and resolved_timeout is not None else None
        )
        scheduler = getattr(self, "_transfer_scheduler", None)
        if scheduler is None:
            # Compatibility for lightweight fixtures built with ``__new__``.
            impl_kwargs = {
                "page_ids": page_ids,
                "alloc_num": alloc_num,
                "blocking": blocking,
                "timeout": resolved_timeout,
                "req_id": req_id,
                "acquisition_journal": acquisition_journal,
            }
            if heartbeat_fn is not None:
                impl_kwargs["heartbeat_fn"] = heartbeat_fn
            try:
                result = SlotsManager._offload_impl(
                    self,
                    **impl_kwargs,
                )
            except (TimeoutError, TransferDeadlineExceeded) as exc:
                if own_journal:
                    acquisition_journal.rollback()
                raise OffloadTimeoutError(
                    f"Timeout waiting for {self.name} offload completion",
                    expected_backpressure=(
                        not getattr(self, "recomputable", False)
                        and _is_alternate_provider_backpressure(exc)
                    ),
                ) from exc
            except BaseException:
                if own_journal:
                    acquisition_journal.rollback()
                raise
            if own_journal:
                acquisition_journal.commit()
            return result

        destination_tier = (
            str(self.storages[1].storage_level)
            if len(self.storages) > 1 else "free"
        )
        diagnostic = TransferBatchDiagnostics.maybe_create(
            operation=TransferKind.OFFLOAD.value,
            side="local",
            param_name=self.name,
            peer=destination_tier,
            pages=len(page_ids),
            nbytes=0,
            components=0,
            placement=f"l1->{destination_tier}",
        )

        def execute(context):
            try:
                context.transition(TransferState.PLANNING)
                remaining = (
                    max(0.0, absolute_deadline - time.monotonic())
                    if absolute_deadline is not None else resolved_timeout
                )
                impl_kwargs = {
                    "page_ids": page_ids,
                    "alloc_num": alloc_num,
                    "blocking": blocking,
                    "timeout": remaining,
                    "req_id": req_id,
                    "acquisition_journal": acquisition_journal,
                    "transfer_context": context,
                }
                if heartbeat_fn is not None:
                    impl_kwargs["heartbeat_fn"] = heartbeat_fn
                result = SlotsManager._offload_impl(
                    self,
                    **impl_kwargs,
                )
                context.transition(TransferState.COMMITTED)
                if diagnostic is not None:
                    diagnostic.set_status("success")
                return result
            except BaseException:
                if diagnostic is not None:
                    diagnostic.set_status("exception")
                raise
            finally:
                if diagnostic is not None:
                    for stage in (
                        "planning", "copy", "fence", "strict_ack",
                        "topology_commit", "commit",
                    ):
                        diagnostic.finish_stage(stage)
                    diagnostic.emit_once(logger)

        task = TransferTask(
            key=TransferKey(
                page_id=(tuple(page_ids), int(alloc_num), uuid.uuid4().hex),
                src_tier="l1",
                dst_tier=("l2" if len(self.storages) > 1 else "free"),
                resource_lane=f"{self.name}:offload",
                namespace="global-params",
                name=self.name,
            ),
            kind=TransferKind.OFFLOAD,
            reason=TransferReason.REQUEST,
            execute=execute,
            deadline=absolute_deadline,
            deduplicate=False,
            queue_if_busy=blocking,
            metadata={
                "page_count": len(page_ids),
                "alloc_num": alloc_num,
                **({TRANSFER_DIAGNOSTICS_TASK_KEY: diagnostic}
                   if diagnostic is not None else {}),
            },
        )
        try:
            future = scheduler.submit(task)
        except TransferAdmissionBusy as exc:
            if diagnostic is not None:
                diagnostic.emit_once(logger, status="admission_busy")
            if own_journal:
                acquisition_journal.rollback()
            raise RuntimeError(
                f"{self.name} offload transaction is busy"
            ) from exc

        wait_started = time.monotonic()
        wait_budget = (
            max(0.0, absolute_deadline - wait_started)
            if absolute_deadline is not None else None
        )

        def cancel_and_fence() -> Tuple[bool, Optional[BaseException]]:
            """Stop queued work or fence running work before journal rollback."""

            cancelled_before_run = future.cancel()
            if cancelled_before_run:
                return True, None
            try:
                # ``cancel()`` records ``cancel_requested`` for the last
                # running waiter.  The executor either stops at its final
                # pre-copy boundary or drains an already-launched copy/fence;
                # in both cases its physical leases remain owned until here.
                future.drain()
            except BaseException as exc:
                return False, exc
            return False, None

        heartbeat_error: Optional[BaseException] = None
        try:
            if heartbeat_fn is None:
                result = future.result(timeout=wait_budget)
            else:
                # Capacity cancellation is signalled independently from the
                # transfer scheduler condition.  Poll briefly so a queued
                # offload observes it without waiting for the offload SLA.
                while True:
                    try:
                        heartbeat_fn(time.monotonic() - wait_started)
                    except BaseException as exc:
                        heartbeat_error = exc
                        raise

                    remaining = (
                        None if absolute_deadline is None
                        else absolute_deadline - time.monotonic()
                    )
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            f"{self.name} offload wait timed out"
                        )
                    poll_timeout = (
                        0.1 if remaining is None
                        else min(0.1, remaining)
                    )
                    try:
                        result = future.result(timeout=poll_timeout)
                        break
                    except TimeoutError:
                        # Distinguish our short polling timeout from a
                        # terminal worker exception of the same type.
                        if future.done():
                            result = future.result(timeout=0.0)
                            break
        except (TimeoutError, TransferDeadlineExceeded) as deadline_exc:
            # QUEUED: cancel is side-effect free. RUNNING: cancel returns False;
            # drain/fence first, then let the journal release request ownership.
            cancelled_before_run, late_error = cancel_and_fence()
            if own_journal:
                acquisition_journal.rollback()
            if diagnostic is not None:
                diagnostic.emit_once(logger, status="timeout")
            if (late_error is not None
                    and not isinstance(late_error, TimeoutError)):
                # The caller deadline happened to fire first, but the fenced
                # worker then exposed a real protocol/copy failure.  Do not
                # misclassify that failure as expected timeout backpressure.
                raise late_error from deadline_exc
            expected_backpressure = bool(
                not getattr(self, "recomputable", False)
                and (
                    cancelled_before_run
                    or task.metadata.get(
                        "alternate_provider_rejected", False
                    )
                    or _is_alternate_provider_backpressure(
                        late_error or deadline_exc
                    )
                )
            )
            raise OffloadTimeoutError(
                f"Timeout waiting for {self.name} offload admission/completion",
                expected_backpressure=expected_backpressure,
            ) from (late_error or deadline_exc)
        except BaseException as exc:
            late_error = None
            if heartbeat_error is exc:
                # A heartbeat exception is a cooperative cancellation, not a
                # passive observer failure.  A queued future can be removed
                # immediately; a running one must acknowledge cancellation
                # and reach a physical fence before ownership is rolled back.
                _cancelled_before_run, late_error = cancel_and_fence()
            if own_journal:
                acquisition_journal.rollback()
            if diagnostic is not None:
                diagnostic.emit_once(
                    logger,
                    status=("cancelled" if heartbeat_error is exc
                            else "exception"),
                )
            if late_error is not None:
                raise exc from late_error
            raise
        if own_journal:
            acquisition_journal.commit()
        return result

    def _offload_impl(
        self,
        page_ids: List[int],
        alloc_num: int = 0,
        blocking: bool = True,
        timeout: Optional[float] = None,
        req_id: str = _INTERNAL_REQ_ID,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
        transfer_context=None,
        start_tier_index: int = 0,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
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
        # ``blocking=False, timeout=0`` is a try-once contract: admission and
        # the individual storage allocators decide immediately whether work
        # can proceed.  It is not an already-expired wall-clock deadline.
        # Creating a deadline here made every non-blocking multi-tier request
        # fail before its first ``match_and_evict`` call.
        deadline = (
            time.monotonic() + timeout
            if blocking and timeout is not None else None
        )
        if not 0 <= int(start_tier_index) < max(1, len(self.storages)):
            raise ValueError(
                f"invalid start_tier_index={start_tier_index} for "
                f"{len(self.storages)} storages"
            )
        active_storages = self.storages[int(start_tier_index):]
        if not active_storages:
            if page_ids or alloc_num:
                raise RuntimeError("offload requested before storage registration")
            return [], {}
        first_storage = active_storages[0]
        first_storage_level = str(
            getattr(
                first_storage,
                "storage_level",
                getattr(self, "storage_level", "l1"),
            )
        ).lower()
        l1_eviction = bool(
            int(start_tier_index) == 0
            and first_storage_level == "l1"
        )
        # Provider metadata is a two-sided lifecycle. Once either callback is
        # configured, silently treating an incomplete bridge/layout as a local
        # pool could reclaim L1 while leaving stale cprov in Redis, or withdraw
        # cprov without being able to compensate a failed copy. Local-only
        # pools remain compatible by configuring neither callback.
        provider_metadata_configured = bool(
            getattr(self, "meta_server_can_evict_fn", None) is not None
            or getattr(self, "_meta_server_public_fn", None) is not None
        )
        provider_metadata_enabled = bool(
            getattr(self, "meta_server_can_evict_fn", None) is not None
            and getattr(self, "_meta_server_public_fn", None) is not None
            and hasattr(first_storage, "get_group_layout_id")
            and hasattr(first_storage, "snapshot_layout_schema")
        )
        l1_provider_schema = (
            first_storage.snapshot_layout_schema()
            if provider_metadata_enabled and l1_eviction else None
        )
        l1_provider_layout_id = (
            l1_provider_schema.group_layout_id
            if (
                l1_provider_schema is not None
                and l1_provider_schema.paged_memories
                and l1_provider_schema.layout_metas
                and l1_provider_schema.valid_locations
            )
            else None
        )
        if l1_eviction and provider_metadata_configured and (
                not provider_metadata_enabled or not l1_provider_layout_id):
            raise RuntimeError(
                "L1 offload requires a complete provider "
                "withdraw/republish bridge and non-empty layout"
            )
        l1_provider_layout_ids = (
            [l1_provider_layout_id]
            if l1_provider_layout_id
            else []
        )
        # One SlotsManager registers one aggregate L1 layout.  Keep this
        # explicit so a future multi-layout provider cannot silently leak a
        # metadata-reconciliation lease by using only index zero below.
        assert len(l1_provider_layout_ids) <= 1
        transfer_task = getattr(transfer_context, "task", None)
        transfer_metadata = getattr(transfer_task, "metadata", {}) or {}
        watermark_maintenance = (
            getattr(transfer_task, "reason", None)
            is TransferReason.WATERMARK
        )
        watermark_l1_maintenance = bool(
            watermark_maintenance
            and l1_eviction
        )
        require_alternate_provider = bool(
            not getattr(self, "recomputable", False)
        )
        if l1_eviction and require_alternate_provider and (
                not self.offload_metadata_strict
                or not provider_metadata_enabled
                or not l1_provider_layout_ids
                or not l1_provider_layout_ids[0]):
            raise RuntimeError(
                "alternate-provider offload requires strict "
                "withdraw/republish metadata"
            )
        if watermark_l1_maintenance and (
                not self.offload_metadata_strict
                or not provider_metadata_enabled
                or not l1_provider_layout_ids
                or not l1_provider_layout_ids[0]):
            # Watermark may release capacity without a waiting foreground
            # transaction to observe failure.  It must always retain the
            # strict withdraw/republish bridge, even when the workload allows
            # the final provider to be removed.
            raise RuntimeError(
                "L1 watermark requires strict withdraw/republish metadata"
            )
        l1_requires_alternate_provider = bool(
            require_alternate_provider
            and l1_provider_layout_ids
            and self.offload_metadata_strict
        )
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
        # L1 (is_first) 的 Phase-2 evict_slots：这些 slot 被驱逐以腾出空间。
        # 反向 pass 会把其中"下层 miss 需 offload"的那批经 offload+occupy 重置；
        # 其余（下层已有副本 / 单层无下层）在回收段就地删除映射。重置后必须并入
        # first_ret_slots 返回给上层复用——否则 first_ret_slots 缺这部分 slot，
        # match_or_alloc 回填尾部 alloc 时 IndexError: list index out of range。
        l1_evict_slots: List[int] = []
        l1_evict_page_ids: List[int] = []

        # A watermark demotion may start at L2 rather than L1.  The eviction
        # planner's ``accumulated_page_ids`` means "already durable in any
        # higher tier"; starting from an empty set would let an L2->L3
        # cascade withdraw provider metadata for a page that is still fully
        # resident in L1.  Snapshot the skipped tiers before taking the
        # manager planning lock and seed the lineage set below.
        higher_tier_page_ids: set[int] = set()
        for higher_storage in self.storages[:int(start_tier_index)]:
            with higher_storage._lock:
                higher_tier_page_ids.update(
                    int(page_id)
                    for page_id in higher_storage.page_id_to_slot.keys()
                )

        with self._lock:
            accumulated_page_ids: set = set(higher_tier_page_ids)

            for relative_idx, storage in enumerate(active_storages):
                idx = int(start_tier_index) + relative_idx
                pre_storage = active_storages[relative_idx - 1] \
                    if relative_idx > 0 else None
                next_storage = active_storages[relative_idx + 1] \
                    if relative_idx < len(active_storages) - 1 else None
                is_first = pre_storage is None
                is_last  = next_storage is None

                is_l1_alternate_provider_filter = bool(
                    l1_requires_alternate_provider
                    and is_first
                    and idx == 0
                )
                if is_l1_alternate_provider_filter:
                    validation_layout_ids = list(l1_provider_layout_ids)

                    def _validate_alternate_provider_candidates(
                        param_name,
                        sorted_page_ids,
                        need_evict_count,
                        *,
                        _layout_ids=validation_layout_ids,
                    ):
                        # This is only a planning filter.  It avoids copying a
                        # unique L1 provider, but cannot authorize the later
                        # mutation: the strict post-copy commit repeats the
                        # predicate atomically to close the provider race.
                        eligible = self._run_provider_metadata_sync(
                            lambda: self.meta_server_can_evict_fn(
                                param_name,
                                sorted_page_ids,
                                need_evict_count,
                                layout_ids=_layout_ids,
                                require_alternate_provider=True,
                                validate_only=True,
                            ),
                            description=(
                                f"alternate-provider validation "
                                f"param={param_name} pages="
                                f"{sorted_page_ids} layouts={_layout_ids}"
                            ),
                        )
                        eligible = list(dict.fromkeys(eligible or ()))
                        if len(eligible) < len(set(sorted_page_ids)):
                            transfer_metadata[
                                "alternate_provider_rejected"
                            ] = True
                        if watermark_maintenance:
                            candidate_count = len(dict.fromkeys(
                                sorted_page_ids))
                            total_candidates = int(transfer_metadata.get(
                                "watermark_provider_candidates", 0
                            )) + candidate_count
                            total_eligible = int(transfer_metadata.get(
                                "watermark_provider_eligible", 0
                            )) + len(eligible)
                            transfer_metadata[
                                "watermark_provider_candidates"] = total_candidates
                            transfer_metadata[
                                "watermark_provider_eligible"] = total_eligible
                            transfer_metadata[
                                "watermark_provider_skipped"] = max(
                                    0, total_candidates - total_eligible)
                        if (watermark_maintenance
                                and _transfer_diagnostic_from_context(
                                    transfer_context) is not None):
                            logger.info(
                                "[WATERMARK-DIAG] param=%s candidates=%s "
                                "eligible=%s skipped=%s",
                                param_name,
                                candidate_count,
                                len(eligible),
                                max(0, candidate_count - len(eligible)),
                            )
                        return eligible

                    setattr(_validate_alternate_provider_candidates,
                            "_provider_validate_only", True)
                    meta_server_can_evict_fn = (
                        _validate_alternate_provider_candidates)
                else:
                    meta_server_can_evict_fn = (
                        self.meta_server_can_evict_fn if is_last else None)
                if (meta_server_can_evict_fn is not None
                        and not is_l1_alternate_provider_filter):
                    destructive_evict_fn = meta_server_can_evict_fn
                    eviction_layout_ids = [
                        self.storages[0].get_group_layout_id()
                    ]

                    def _evict_with_compensation(
                        param_name,
                        sorted_page_ids,
                        need_evict_count,
                        *,
                        _evict_fn=destructive_evict_fn,
                        _layout_ids=eviction_layout_ids,
                    ):
                        # Register before the Redis call: a transport exception
                        # may mean the destructive Lua committed but its reply
                        # was lost. Reconciliation is residency-based and SADD
                        # is idempotent, so including rejected candidates is
                        # safe on rollback.
                        if (acquisition_journal is not None
                                and self._meta_server_public_fn is not None):
                            acquisition_journal.record_metadata_rollback(
                                partial(
                                    self._restore_evicted_provider_metadata,
                                    param_name=param_name,
                                    page_ids=list(sorted_page_ids),
                                    layout_ids=list(_layout_ids),
                                )
                            )
                        return self._run_provider_metadata_sync(
                            lambda: _evict_fn(
                                param_name,
                                sorted_page_ids,
                                need_evict_count,
                                layout_ids=_layout_ids,
                            ),
                            description=(
                                f"deepest-tier eviction authorization "
                                f"param={param_name} pages={sorted_page_ids} "
                                f"layouts={_layout_ids}"
                            ),
                        )

                    meta_server_can_evict_fn = _evict_with_compensation
                remaining_timeout = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None else None
                )
                if deadline is not None and remaining_timeout <= 0:
                    raise TransferDeadlineExceeded(
                        f"Timeout planning {self.name} tier transfer"
                    )
                if heartbeat_fn is not None:
                    heartbeat_fn(0.0)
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
                    timeout=remaining_timeout,
                    heartbeat_fn=heartbeat_fn,
                    acquisition_journal=acquisition_journal,
                    allow_partial=(watermark_maintenance and is_first),
                    # Watermark asks for a number of victims, not a normal
                    # allocation reservation.  Keep pre-existing free slots
                    # visible to foreground allocators while this first-tier
                    # validate/copy flight runs.  Cascaded lower tiers retain
                    # ordinary allocation semantics for incoming page misses.
                    reserve_free_slots=not (
                        watermark_maintenance and is_first
                    ),
                )
                # 记录本层 evict_task_ids，供后续统一 discard offloading 标记
                if _cur_evict_task_ids:
                    _all_evict_task_ids.append((storage, _cur_evict_task_ids))

                accumulated_page_ids.update(storage.page_id_to_slot.keys())
                loop_alloc_num = 0

                if is_first:
                    first_ret_slots = list(alloc_slots)
                    first_not_find_page_ids_map = dict(not_find_page_ids)

                    first_not_find_page_ids = list(not_find_page_ids.keys())
                    # 记录 L1 的 Phase-2 evict_slots（= need_offload_slots）。
                    # 这些 slot 尚未重置（occupy 在锁外反向 pass 才执行），
                    # 重置后需并入 first_ret_slots 才能满足 alloc_num 长度契约。
                    l1_evict_slots = list(need_offload_slots)
                    l1_evict_page_ids = list(need_offload_page_ids)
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

        # Any later copy/fence/commit failure must converge metadata to the
        # final L1 residency, even when no deepest-tier Redis mutation was
        # needed.  Register before the physical copy.  The callback runs only
        # on journal rollback; successful commit leaves desired state absent.
        if (l1_evict_page_ids and l1_provider_layout_ids
                and acquisition_journal is not None):
            acquisition_journal.record_metadata_rollback(
                partial(
                    self._restore_evicted_provider_metadata,
                    param_name=self.name,
                    page_ids=list(l1_evict_page_ids),
                    layout_ids=list(l1_provider_layout_ids),
                )
            )

        # ── 锁外执行 offload 写 + CUDA enqueue ──
        # 参考 dynamo-main/lib/kvbm-logical 的分段锁原则：
        # offload 的 kernel launch / stream.record_event 可达数十毫秒级别
        # python-GIL 占用，若持 self._lock 会串行化所有 match_or_alloc、free_*
        # 等操作。offloading_task_ids 标记在 match_and_evict 的持锁阶段已预先
        # 打上（Step A），标记本身即提供并发隔离——本层不会被其它线程再次
        # 选为驱逐候选，因此锁外 enqueue 安全。
        diagnostic = _transfer_diagnostic_from_context(transfer_context)
        if diagnostic is not None:
            physical_pages = sum(
                len(pids)
                for (_idx, _pre, pids, _srcs, _times, _dst, _dst_slots)
                in offload_task_info
            )
            physical_bytes = sum(
                len(pids) * _storage_page_nbytes(pre_storage)
                for (_idx, pre_storage, pids, _srcs, _times, _dst, _dst_slots)
                in offload_task_info
                if pre_storage is not None
            )
            physical_components = sum(
                len(pids) * len(getattr(pre_storage, "paged_memory_list", ()))
                for (_idx, pre_storage, pids, _srcs, _times, _dst, _dst_slots)
                in offload_task_info
                if pre_storage is not None
            )
            edges = sorted({
                f"{getattr(pre_storage, 'storage_level', 'unknown')}->"
                f"{getattr(dst_storage, 'storage_level', 'unknown')}"
                for (_idx, pre_storage, _pids, _srcs, _times,
                     dst_storage, _dst_slots) in offload_task_info
                if pre_storage is not None
            })
            placement = "+".join(edges) if edges else "no_copy"
            diagnostic.update_batch(
                pages=physical_pages,
                nbytes=physical_bytes,
                components=physical_components,
                placement=placement,
            )

        try:
            # Deadline/cancellation has a final side-effect-free boundary:
            # planning may have selected and marked slots, but no DMA has
            # been launched yet.  At this point the journal can restore every
            # reservation normally.  Once COPY starts we must drain/fence and
            # can no longer promise a hard response deadline.
            deadline_expired = (
                deadline is not None and time.monotonic() >= deadline
            )
            stop_before_copy = (
                transfer_context is not None
                and transfer_context.stop_before_copy_requested()
            )
            if deadline_expired or stop_before_copy:
                raise TransferDeadlineExceeded(
                    f"{self.name} offload deadline expired before copy launch"
                )

            # Protect the metadata transition before bytes start moving.  On
            # an uncertain fence, the normal offloading marker quarantines the
            # physical source while this independent marker keeps an ordered
            # desired-state reconciliation alive.  This applies to both
            # strict and non-strict modes; strict waits for the ACK before L1
            # reuse, while non-strict completes it through the bounded outbox.
            if l1_evict_page_ids and l1_provider_layout_ids:
                self._pin_l1_provider_metadata_leases(
                    page_ids=list(l1_evict_page_ids),
                    slots=list(l1_evict_slots),
                    layout_id=l1_provider_layout_ids[0],
                )

            for (idx, pre_storage, pids, srcs, times, dst_storage,
                 dst_slots) in reversed(offload_task_info):
                if transfer_context is not None:
                    transfer_context.transition(TransferState.COPYING)
                callback = dst_storage.offload(
                    pids, dst_slots, times,
                    pre_storage.paged_memory_list if pre_storage else [],
                    srcs, self._offload_stream,
                    pre_storage=pre_storage,
                    acquisition_journal=acquisition_journal,
                )
                if transfer_context is not None:
                    transfer_context.transition(TransferState.FENCING)
                callback(self._offload_stream)
                if transfer_context is not None:
                    transfer_context.transition(TransferState.COMMITTING)

            # ── L1 Phase-2 原子回收 ──
            # 数据移动成功后，在仍持有本次 offloading marker 时校验 slot 身份并
            # 原子完成“删旧映射 → 重建空 SlotRef → 交付 req_id”。不能先清 marker
            # 再回收，否则中间窗口会允许并发命中；也不能无条件返回失效 slot。
            reclaimed_l1_slots: List[int] = []
            if l1_evict_slots:
                l1_storage = first_storage
                # Every lower-tier copy above has completed its host fence.
                # In strict mode the destructive Redis remove is the final
                # commit gate: L1 mapping/bytes remain untouched until all
                # pages are ACKed absent.  A reply-loss timeout therefore
                # fails the offload and rollback orders ensure-present behind
                # the still-running remove.
                if l1_provider_layout_ids and self.offload_metadata_strict:
                    if diagnostic is not None:
                        diagnostic.begin_stage("strict_ack")
                    try:
                        self._ensure_l1_provider_absent_before_reuse(
                            page_ids=list(l1_evict_page_ids),
                            layout_ids=list(l1_provider_layout_ids),
                            require_alternate_provider=(
                                l1_requires_alternate_provider),
                            blocking=blocking,
                            deadline=deadline,
                            heartbeat_fn=heartbeat_fn,
                        )
                    finally:
                        if diagnostic is not None:
                            diagnostic.finish_stage("strict_ack")
                if diagnostic is not None:
                    diagnostic.begin_stage("topology_commit")
                l1_task_ids = dict(_all_evict_task_ids[0][1]) \
                    if _all_evict_task_ids and _all_evict_task_ids[0][0] is l1_storage else {}
                with l1_storage._lock:
                    validated_reclaims = []
                    for slot_id, page_id in zip(l1_evict_slots, l1_evict_page_ids):
                        task_id = l1_task_ids.get(slot_id)
                        ref = l1_storage.slot_refs.get(slot_id)
                        if (ref is None or task_id is None
                                or task_id not in ref.offloading_task_ids
                                or ref.page_id != page_id
                                or l1_storage.page_id_to_slot.get(page_id) != slot_id
                                or ref.compute_ref_ids
                                or ref.loading_task_ids
                                or ref.uploading_task_ids):
                            raise RuntimeError(
                                f"stale L1 eviction reservation page_id={page_id}, "
                                f"slot={slot_id}; refusing to return an unowned slot"
                            )
                        validated_reclaims.append(
                            (slot_id, page_id, task_id))
                    # Do not mutate the first row until every row in this
                    # strict/full-page batch has passed its identity/lease
                    # checks.  A stale later row must not produce a partial
                    # topology commit.
                    for slot_id, page_id, _task_id in validated_reclaims:
                        del l1_storage.page_id_to_slot[page_id]
                        l1_storage.slot_refs[slot_id] = SlotRef(
                            slot_id=slot_id,
                            page_id=None,
                            compute_ref_ids={req_id},
                            last_access_time=cur_time,
                        )
                        l1_storage.page_id_is_none_slots[slot_id] = None
                        l1_storage.slot_valid_locations.pop(slot_id, None)
                        l1_storage._multi_lru.remove(page_id)
                        if acquisition_journal is not None:
                            acquisition_journal.record_compute_ref_locked(
                                l1_storage, slot_id, req_id)
                        reclaimed_l1_slots.append(slot_id)
                if l1_provider_layout_ids and self.offload_metadata_strict:
                    # Keep the extra marker across the ACK→mapping-commit
                    # window.  On any validation/commit exception the journal
                    # compensation still sees and owns the resident L1 page;
                    # only a successful reclaim removes the lease record.
                    self._release_l1_provider_metadata_leases(
                        page_ids=list(l1_evict_page_ids),
                        layout_ids=list(l1_provider_layout_ids),
                    )
                if diagnostic is not None:
                    diagnostic.finish_stage("topology_commit")
                for reclaimed_slot in reclaimed_l1_slots:
                    if reclaimed_slot not in first_ret_slots:
                        first_ret_slots.append(reclaimed_slot)
                if (reclaimed_l1_slots and l1_provider_layout_ids
                        and not self.offload_metadata_strict):
                    reclaimed_page_ids = list(l1_evict_page_ids[
                        :len(reclaimed_l1_slots)])
                    self._enqueue_provider_metadata(
                        param_name=self.name,
                        page_ids=reclaimed_page_ids,
                        layout_ids=list(l1_provider_layout_ids),
                        desired_present=False,
                    )
        finally:
            # 成功回收的 L1 slot 已通过重建 SlotRef 原子清除 marker；失败或其它层
            # 的 marker 在此回滚，确保异常路径不会留下永久不可驱逐状态。
            for evict_storage, evict_task_ids in _all_evict_task_ids:
                with evict_storage._lock:
                    for slot_id, task_id in evict_task_ids.items():
                        ref = evict_storage.slot_refs.get(slot_id)
                        if ref is not None:
                            ref.offloading_task_ids.discard(task_id)

        if (not watermark_maintenance
                and len(first_ret_slots) < len(page_ids) + alloc_num):
            raise RuntimeError(
                f"{first_storage_level} eviction reclaimed insufficient "
                f"slots: got={len(first_ret_slots)}, "
                f"required={len(page_ids) + alloc_num}"
            )
        return first_ret_slots, first_not_find_page_ids_map

    def _storage_index_for_tier(self, tier: str) -> Optional[int]:
        normalized = str(tier).lower()
        for index, storage in enumerate(self.storages):
            if str(storage.storage_level).lower() == normalized:
                return index
        return None

    def _watermark_snapshot(self, tier: str) -> WatermarkSnapshot:
        index = self._storage_index_for_tier(tier)
        if index is None or index >= len(self.storages) - 1:
            return WatermarkSnapshot(0, 0, 0, 0)
        storage = self.storages[index]
        with storage._lock:
            refs = list(storage.slot_refs.values())
            pending = sum(
                1 for ref in refs if ref.offloading_task_ids
                and not ref.compute_ref_ids
            )
            snapshot = WatermarkSnapshot(
                total_slots=storage.total_slots,
                free_slots=len(storage.free_slots),
                evictable_slots=sum(ref.can_evict() for ref in refs),
                pending_free_slots=pending,
            )
        with self._watermark_state_lock:
            suppressed = time.monotonic() < self._watermark_suppressed_until.get(
                str(tier).lower(), 0.0)
        if not suppressed:
            return snapshot
        return WatermarkSnapshot(
            total_slots=snapshot.total_slots,
            free_slots=snapshot.free_slots,
            evictable_slots=0,
            pending_free_slots=snapshot.pending_free_slots,
        )

    def _build_watermark_task(
        self, tier: str, desired_free_slots: int,
    ) -> TransferTask:
        index = self._storage_index_for_tier(tier)
        if index is None or index >= len(self.storages) - 1:
            raise RuntimeError(f"tier {tier!r} has no lower offload destination")
        destination = self.storages[index + 1].storage_level
        maintenance_req_id = f"__watermark__:{self.name}:{tier}:{uuid.uuid4().hex}"
        build_snapshot = self._watermark_snapshot(tier)
        build_target_free_slots = min(
            build_snapshot.total_slots,
            build_snapshot.effective_free_slots + max(
                0, int(desired_free_slots)),
        )
        diagnostic = TransferBatchDiagnostics.maybe_create(
            operation=TransferKind.OFFLOAD.value,
            side="local",
            param_name=self.name,
            peer=str(destination),
            pages=max(0, int(desired_free_slots)),
            nbytes=0,
            components=0,
            placement=f"{tier}->{destination}",
        )

        def execute(context):
            try:
                context.transition(TransferState.PLANNING)
                # Recompute at admission: queue delay may have satisfied the
                # watermark and coalesced ticks may have raised the target.
                snapshot = self._watermark_snapshot(tier)
                absolute_target = context.task.metadata.get(
                    "watermark_target_free_slots")
                if absolute_target is None:
                    desired_demotions = max(
                        1,
                        int(context.task.metadata.get(
                            "target_free_slots", desired_free_slots)),
                    )
                else:
                    desired_demotions = max(
                        0,
                        int(absolute_target) - snapshot.effective_free_slots,
                    )
                    desired_demotions = min(
                        desired_demotions,
                        max(
                            1,
                            int(context.task.metadata.get(
                                "watermark_max_slots_per_task",
                                desired_free_slots,
                            )),
                        ),
                    )
                # Victim-only admission leaves existing free slots visible;
                # ``desired_demotions`` is therefore passed through directly
                # instead of being inflated by ``snapshot.free_slots``.
                desired_demotions = min(
                    desired_demotions,
                    snapshot.evictable_slots,
                    max(0, snapshot.total_slots - snapshot.free_slots),
                )
                if desired_demotions <= 0:
                    context.transition(TransferState.COMMITTED)
                    if diagnostic is not None:
                        diagnostic.update_batch(
                            pages=0, nbytes=0, components=0,
                            placement="no_copy")
                        diagnostic.set_status("success")
                    return ([], {})
                journal = _AcquisitionJournal()
                try:
                    result = SlotsManager._offload_impl(
                        self,
                        page_ids=[],
                        alloc_num=desired_demotions,
                        blocking=False,
                        timeout=0.0,
                        req_id=maintenance_req_id,
                        acquisition_journal=journal,
                        transfer_context=context,
                        start_tier_index=index,
                    )
                    # Maintenance returns capacity, never an empty slot to its
                    # synthetic internal request.
                    self.storages[index].free_compute_refs(
                        result[0], maintenance_req_id)
                    after_snapshot = self._watermark_snapshot(tier)
                    made_progress = (
                        after_snapshot.effective_free_slots
                        > snapshot.effective_free_slots
                    )
                    with self._watermark_state_lock:
                        if made_progress:
                            self._watermark_suppressed_until.pop(
                                str(tier).lower(), None)
                        else:
                            self._watermark_suppressed_until[
                                str(tier).lower()
                            ] = (
                                time.monotonic()
                                + self._watermark_no_progress_backoff_s
                            )
                    context.task.metadata[
                        "watermark_made_progress"] = made_progress
                    context.task.metadata[
                        "watermark_no_progress_backoff_s"] = (
                            0.0 if made_progress
                            else self._watermark_no_progress_backoff_s
                        )
                    journal.commit()
                    context.transition(TransferState.COMMITTED)
                    if diagnostic is not None:
                        diagnostic.set_status("success")
                    return result
                except BaseException:
                    journal.rollback()
                    raise
            except BaseException:
                if diagnostic is not None:
                    diagnostic.set_status("exception")
                raise
            finally:
                if diagnostic is not None:
                    for stage in (
                        "planning", "copy", "fence", "strict_ack",
                        "topology_commit", "commit",
                    ):
                        diagnostic.finish_stage(stage)
                    diagnostic.emit_once(logger)

        return TransferTask(
            key=TransferKey(
                page_id=(tier, "watermark"),
                src_tier=tier,
                dst_tier=str(destination),
                resource_lane=f"{self.name}:offload",
                namespace="global-params",
                name=self.name,
            ),
            kind=TransferKind.OFFLOAD,
            reason=TransferReason.WATERMARK,
            execute=execute,
            coalesce_key=(self.name, tier, "watermark"),
            deduplicate=True,
            metadata={
                "target_free_slots": int(desired_free_slots),
                "watermark_target_free_slots": build_target_free_slots,
                "watermark_max_slots_per_task": max(
                    1, int(desired_free_slots)),
                **({TRANSFER_DIAGNOSTICS_TASK_KEY: diagnostic}
                   if diagnostic is not None else {}),
            },
        )

    def start_watermark_offload(
        self,
        *,
        trigger_free_ratio: Optional[float] = None,
        target_free_ratio: Optional[float] = None,
        interval_s: Optional[float] = None,
        max_slots_per_task: Optional[int] = None,
    ) -> WatermarkOffloadController:
        """Start hysteretic L1/L2 maintenance on the shared offload lane.

        Background demotion always uses strict provider withdraw/republish.
        ``recomputable=false`` additionally limits victims to
        pages that retain another complete remote candidate group.
        """

        existing = getattr(self, "_watermark_controller", None)
        if existing is not None:
            return existing
        missing_safety = []
        if not self.offload_metadata_strict:
            missing_safety.append("offload_metadata_strict=true")
        if self.meta_server_can_evict_fn is None:
            missing_safety.append("provider withdraw callback")
        if self._meta_server_public_fn is None:
            missing_safety.append("provider republish callback")
        if missing_safety:
            raise RuntimeError(
                "watermark offload is unsafe without "
                + ", ".join(missing_safety)
            )
        policy = WatermarkPolicy(
            trigger_free_ratio=float(
                trigger_free_ratio if trigger_free_ratio is not None else
                self._watermark_policy_overrides.get("trigger_free_ratio")
                if self._watermark_policy_overrides.get(
                    "trigger_free_ratio") is not None else
                os.environ.get("OMNI_FLOW_WATERMARK_TRIGGER_FREE_RATIO", "0.10")
            ),
            target_free_ratio=float(
                target_free_ratio if target_free_ratio is not None else
                self._watermark_policy_overrides.get("target_free_ratio")
                if self._watermark_policy_overrides.get(
                    "target_free_ratio") is not None else
                os.environ.get("OMNI_FLOW_WATERMARK_TARGET_FREE_RATIO", "0.20")
            ),
            interval_s=float(
                interval_s if interval_s is not None else
                self._watermark_policy_overrides.get("interval_s")
                if self._watermark_policy_overrides.get(
                    "interval_s") is not None else
                os.environ.get("OMNI_FLOW_WATERMARK_INTERVAL_S", "0.10")
            ),
            max_slots_per_task=int(
                max_slots_per_task if max_slots_per_task is not None else
                self._watermark_policy_overrides.get("max_slots_per_task")
                if self._watermark_policy_overrides.get(
                    "max_slots_per_task") is not None else
                os.environ.get("OMNI_FLOW_WATERMARK_MAX_SLOTS", "32")
            ),
        )
        configured_no_progress_backoff = float(os.environ.get(
            "OMNI_FLOW_WATERMARK_NO_PROGRESS_BACKOFF_S",
            str(max(1.0, policy.interval_s * 10.0)),
        ))
        self._watermark_no_progress_backoff_s = max(
            policy.interval_s,
            configured_no_progress_backoff,
        )
        controller = WatermarkOffloadController(
            self._transfer_scheduler,
            tiers=("l1", "l2"),
            sample=self._watermark_snapshot,
            build_task=self._build_watermark_task,
            policy=policy,
            autostart=True,
        )
        self._watermark_controller = controller
        return controller

    # ==================================================================
    # Public: match_or_alloc
    # ==================================================================

    def _groupwise_slot_copy(
        self,
        src_slot: int,
        dst_slot: int,
        source_indices: Set[int],
        target_indices: Set[int],
        fence_collector: Optional[_CudaCopyFence] = None,
        source_for_target: Optional[Dict[int, int]] = None,
    ) -> Tuple[int, int]:
        """Copy each target from a resident, shard-compatible source.

        Indices refer directly to ``paged_memory_list``.  Tensor maps are
        generated one PagedMemory at a time; a combined map cannot be indexed
        by global PagedMemory index because each tensor key contains only the
        memories that expose that particular sub-name/layer.
        """
        storage = self.storages[0]
        paged_memories = storage.paged_memory_list
        max_index = len(paged_memories) - 1
        invalid = ((set(source_indices) | set(target_indices))
                   - set(range(len(paged_memories))))
        if invalid:
            raise ValueError(
                f"PagedMemory indices out of range: {sorted(invalid)}; "
                f"max_index={max_index}"
            )

        if source_for_target is None:
            groups = storage.data_identity_groups()
            group_for = {member: group for group in groups for member in group}
        else:
            missing_targets = set(target_indices) - set(source_for_target)
            invalid_sources = set(source_for_target.values()) - set(source_indices)
            if missing_targets or invalid_sources:
                raise ValueError(
                    "invalid pre-resolved residency sources: "
                    f"missing_targets={sorted(missing_targets)} "
                    f"invalid_sources={sorted(invalid_sources)}"
                )
            group_for = {}
        copy_count = 0
        cross_dev_count = 0

        # 跨设备 peer copy 需要在目标设备的 stream 上入队并 fence，
        # 否则跨进程 reader(sglang worker)读 IPC 共享 buffer 时可能读到部分写入的 KV。
        # 单纯的 self._upload_stream.synchronize() 只 drain 源设备 stream,
        # 不保证目标设备的 copy engine 已完成 peer 写入。
        # 每个目标设备用一个 per-device copy stream + event，event.synchronize()
        # 只等本次 copy 完成，不阻塞目标设备上无关的推理 kernel。
        collect_batches = fence_collector is not None
        fence = fence_collector or _CudaCopyFence()

        def full_page_regions(memory, slot_id):
            """Return stable CUDA page regions without creating tensor views.

            ``sub_name_tensor_map`` owns long-lived tensors whose first axis is
            the physical slot.  A contiguous first-axis slice can therefore be
            represented by base pointer + stride.  Duck-typed test memories,
            sliced layouts and non-CUDA tiers deliberately fall back to the
            established tensor-map path below.
            """
            layout = getattr(memory, "_full_page_copy_layout_cache", None)
            if layout is None:
                tensor_map = getattr(memory, "sub_name_tensor_map", None)
                if not isinstance(tensor_map, dict) or not tensor_map:
                    return None
                built_layout = {}
                for sub_names, tensor in tensor_map.items():
                    if (not isinstance(tensor, torch.Tensor)
                            or not tensor.is_cuda or tensor.ndim < 1):
                        return None
                    page_elements = prod(tensor.shape[1:])
                    if tensor.stride(0) != page_elements:
                        return None
                    element_size = tensor.element_size()
                    built_layout[sub_names] = (
                        tensor.data_ptr(),
                        tensor.stride(0) * element_size,
                        page_elements * element_size,
                        tensor.device.index or 0,
                        tensor.dtype,
                        tensor.shape[0],
                    )
                # PagedMemory buffers and their sub-name views are immutable
                # for the lifetime of the object.  Replacement installs new
                # PagedMemory instances, so this cache cannot retain a stale
                # address across layout/schema changes.
                memory._full_page_copy_layout_cache = built_layout
                layout = built_layout
            regions = {}
            for sub_names, (
                base_ptr, page_stride_bytes, nbytes, device_index, dtype,
                page_count,
            ) in layout.items():
                if slot_id < 0 or slot_id >= page_count:
                    return None
                regions[sub_names] = (
                    base_ptr + slot_id * page_stride_bytes,
                    nbytes,
                    device_index,
                    dtype,
                )
            return regions

        # A collector only builds a request-local copy plan; it does not issue
        # work until ``flush_batches``.  Avoid entering the manager-wide upload
        # stream once per page/target while planning that batch.
        ctx = (torch.cuda.stream(self._upload_stream)
               if self._upload_stream is not None and not collect_batches
               else _NullContext())
        with ctx:
            for target_idx in sorted(target_indices):
                if source_for_target is not None:
                    source_idx = source_for_target[target_idx]
                else:
                    group = group_for.get(target_idx, [target_idx])
                    compatible_sources = sorted(
                        set(group) & set(source_indices))
                    if not compatible_sources:
                        raise RuntimeError(
                            "no compatible source for "
                            f"target_index={target_idx}; "
                            f"sources={sorted(source_indices)} group={group}"
                        )
                    # Same-location COW is preferred; otherwise use a
                    # compatible replica in the same complete tensor-shard
                    # identity group.
                    source_idx = (
                        target_idx if target_idx in compatible_sources
                        else compatible_sources[0]
                    )
                if collect_batches:
                    src_regions = full_page_regions(
                        paged_memories[source_idx], src_slot)
                    dst_regions = full_page_regions(
                        paged_memories[target_idx], dst_slot)
                    if (src_regions is not None and dst_regions is not None
                            and src_regions.keys() == dst_regions.keys()):
                        raw_path_compatible = True
                        for region_key in src_regions:
                            src_ptr, src_nbytes, src_device, src_dtype = \
                                src_regions[region_key]
                            dst_ptr, dst_nbytes, dst_device, dst_dtype = \
                                dst_regions[region_key]
                            if (src_nbytes != dst_nbytes
                                    or src_dtype != dst_dtype):
                                raw_path_compatible = False
                                break
                        if raw_path_compatible:
                            mapped_tensors = len(src_regions)
                            for region_key in src_regions:
                                src_ptr, nbytes, src_device, _src_dtype = \
                                    src_regions[region_key]
                                dst_ptr, _dst_nbytes, dst_device, _dst_dtype = \
                                    dst_regions[region_key]
                                if src_ptr == dst_ptr:
                                    continue
                                fence.add_raw_batch(
                                    dst_device, src_device, src_ptr, dst_ptr,
                                    nbytes,
                                )
                                copy_count += 1
                                if src_device != dst_device:
                                    cross_dev_count += 1
                            if mapped_tensors == 0:
                                raise RuntimeError(
                                    f"empty tensor map source_index={source_idx} "
                                    f"target_index={target_idx}"
                                )
                            continue
                src_map = PagedMemory.gen_page_memory_map(
                    [paged_memories[source_idx]], [src_slot])
                dst_map = PagedMemory.gen_page_memory_map(
                    [paged_memories[target_idx]], [dst_slot])
                mapped_tensors = 0
                for (sub_t, _dst_sid, slice_t), dst_list in dst_map.items():
                    src_key = (sub_t, src_slot, slice_t)
                    src_list = src_map.get(src_key)
                    if src_list is None or len(src_list) != len(dst_list):
                        raise RuntimeError(
                            f"incompatible tensor maps source_index={source_idx} "
                            f"target_index={target_idx} key={src_key}"
                        )
                    for primary, dst in zip(src_list, dst_list):
                        mapped_tensors += 1
                        if dst.data_ptr() == primary.data_ptr():
                            continue
                        same_dev = dst.device == primary.device
                        if same_dev:
                            # Use a request-local/per-batch stream even when the
                            # destination happens to match _upload_stream's
                            # device.  Reusing the manager-wide stream couples
                            # unrelated requests: synchronize() for one COW can
                            # wait for every concurrent residency copy queued on
                            # that shared stream.
                            if dst.is_cuda:
                                dst_dev_idx = dst.device.index or 0
                                copy_stream = fence.stream_for(dst_dev_idx)
                                with torch.cuda.device(dst_dev_idx), \
                                     torch.cuda.stream(copy_stream):
                                    fence.wait_for_source(copy_stream, primary)
                                    if not collect_batches:
                                        dst.copy_(primary, non_blocking=True)
                                    else:
                                        fence.add_batch(dst_dev_idx, primary, dst)
                            else:
                                dst.copy_(primary, non_blocking=True)
                        else:
                            dst_dev_idx = dst.device.index
                            copy_stream = fence.stream_for(dst_dev_idx)
                            with torch.cuda.device(dst_dev_idx), \
                                 torch.cuda.stream(copy_stream):
                                fence.wait_for_source(copy_stream, primary)
                                if not collect_batches:
                                    dst.copy_(primary, non_blocking=True)
                                else:
                                    fence.add_batch(dst_dev_idx, primary, dst)
                        copy_count += 1
                        if not same_dev:
                            cross_dev_count += 1
                if mapped_tensors == 0:
                    raise RuntimeError(
                        f"empty tensor map source_index={source_idx} "
                        f"target_index={target_idx}"
                    )
        if not collect_batches:
            # Host-block until each request-local copy stream completes. The RPC
            # response is the visibility barrier for cross-process readers.
            fence.synchronize()
        return copy_count, cross_dev_count

    def _resolve_device_indices(
        self, keys: Optional[List[Union[str, int]]]
    ) -> Set[int]:
        """Resolve physical location keys to every PagedMemory on that location."""
        if keys is None:
            return set()
        resolved: Set[int] = set()
        for key in keys:
            matches = self._resolve_device_indices_for_key(key)
            if not matches:
                raise ValueError(f"unknown physical device key: {key!r}")
            resolved.update(matches)
        return resolved

    def _resolve_device_indices_for_key(
        self, hint: Union[str, int]
    ) -> Set[int]:
        paged_list = self.storages[0].paged_memory_list
        if isinstance(hint, int):
            return {hint} if 0 <= hint < len(paged_list) else set()
        if not isinstance(hint, str):
            return set()
        key = hint.strip().lower()
        if key == "cpu":
            return {i for i, pm in enumerate(paged_list)
                    if str(pm.device).lower() == "cpu"}
        if key == "cuda":
            phys = 0
        elif key.startswith("cuda:") or key.startswith("device:"):
            try:
                phys = int(key.split(":", 1)[1])
            except ValueError:
                return set()
        else:
            return set()
        matches: Set[int] = set()
        for i, pm in enumerate(paged_list):
            dev = pm.device
            if isinstance(dev, torch.device):
                matched = dev.type == "cuda" and (dev.index or 0) == phys
            elif isinstance(dev, str):
                d = dev.strip().lower()
                matched = (d in {f"cuda:{phys}", f"device:{phys}"}
                           or (phys == 0 and d == "cuda"))
            else:
                matched = isinstance(dev, int) and dev == phys
            if matched:
                matches.add(i)
        return matches

    def _ensure_slots_resident(
        self,
        slot_ids: List[int],
        target_indices: Set[int],
        *,
        pin_req_id: Optional[str] = None,
    ) -> bool:
        """Make immutable pages readable at the requested physical locations."""
        if not target_indices:
            return True
        profile_started = time.perf_counter()
        profile = transfer_diagnostics_enabled()
        storage = self.storages[0]
        groups = storage.data_identity_groups()
        group_for = {member: group for group in groups for member in group}
        pending_slots: List[int] = []
        for slot_id in slot_ids:
            # Most shared prefix pages have already been made resident by an
            # earlier request.  Avoid contending on any lock in that common case.
            valid = set(storage.slot_valid_locations.get(slot_id, set()))
            if not target_indices.issubset(valid):
                pending_slots.append(slot_id)

        if not pending_slots and pin_req_id is None:
            return True

        # Lock in stable order to avoid deadlocks between requests sharing a
        # prefix.  Recheck immediately after each acquisition: a preceding
        # request may have completed this shared prefix page while we waited.
        # Release such locks at once so they are not held while this request
        # copies its unrelated private COW page (a severe lock convoy at high
        # concurrency).  Only slots that still need bytes stay locked through
        # the batched fence.
        acquired_locks: List[threading.Lock] = []
        pinned_slots: List[int] = []
        copy_slots: List[int] = []
        completed_targets: Dict[int, Set[int]] = defaultdict(set)
        fence_collector = _CudaCopyFence()
        try:
            lock_slots = pending_slots if pin_req_id is None else slot_ids
            for slot_id in sorted(set(lock_slots)):
                lock = storage._residency_locks[slot_id]
                lock.acquire()
                acquired_locks.append(lock)
                with storage._lock:
                    ref = storage.slot_refs.get(slot_id)
                    valid = set(storage.slot_valid_locations.get(slot_id, set()))
                    if pin_req_id is not None:
                        # The presence owner publishes a READY outcome before
                        # every joined target replica is necessarily resident.
                        # Pin under the same storage lock used by watermark
                        # admission before copying: otherwise watermark may
                        # mark and reclaim the page between the READY snapshot
                        # and this copy, leaving ``valid=[]`` mid-wave.
                        if (ref is None or ref.page_id is None
                                or ref.loading_task_ids
                                or ref.offloading_task_ids):
                            for pinned_slot in pinned_slots:
                                pinned_ref = storage.slot_refs.get(pinned_slot)
                                if pinned_ref is not None:
                                    pinned_ref.compute_ref_ids.discard(pin_req_id)
                            return False
                        ref.compute_ref_ids.add(pin_req_id)
                        pinned_slots.append(slot_id)
                if target_indices.issubset(valid):
                    acquired_locks.pop()
                    lock.release()
                    continue
                copy_slots.append(slot_id)

            locked_at = time.perf_counter()

            copy_plan: List[Tuple[int, int, int]] = []
            for slot_id in copy_slots:
                with storage._lock:
                    valid = set(storage.slot_valid_locations.get(slot_id, set()))
                    ref = storage.slot_refs.get(slot_id)
                for target_idx in sorted(target_indices - valid):
                    group = group_for.get(target_idx, [target_idx])
                    sources = [idx for idx in group if idx in valid]
                    if not sources:
                        # Validate the complete batch before enqueueing any
                        # device copy.  A later incompatible TP shard must not
                        # leave earlier asynchronous copies unfenced.
                        raise PartialResidencyError(
                            page_id=ref.page_id if ref is not None else None,
                            slot_id=slot_id,
                            target_locations=set(target_indices),
                            valid_locations=set(valid),
                            retryable=False,
                            detail=(
                                "no compatible resident source for "
                                f"target_index={target_idx}"
                            ),
                        )
                    source_idx = (
                        target_idx if target_idx in sources else sources[0]
                    )
                    copy_plan.append((slot_id, source_idx, target_idx))

            planned_at = time.perf_counter()

            for slot_id, source_idx, target_idx in copy_plan:
                self._groupwise_slot_copy(
                    src_slot=slot_id, dst_slot=slot_id,
                    source_indices={source_idx},
                    target_indices={target_idx},
                    fence_collector=fence_collector,
                    source_for_target={target_idx: source_idx},
                )
                completed_targets[slot_id].add(target_idx)
            enqueued_at = time.perf_counter()
            # All pages are now enqueued.  Fence each participating device once
            # instead of once per page.
            batch_size = max(
                1, int(os.environ.get("OMNI_FLOW_KV_COPY_BATCH_SIZE", "32")))
            fence_collector.flush_batches(batch_size)
            flushed_at = time.perf_counter()
            # Batched residency copies are queued only on the request-local
            # destination streams collected above.  Do not fence the manager's
            # shared upload stream: it may contain unrelated L2 -> L1 traffic.
            fence_collector.synchronize()
            fenced_at = time.perf_counter()
            with storage._lock:
                for slot_id, completed in completed_targets.items():
                    storage.slot_valid_locations.setdefault(slot_id, set()).update(
                        completed)
            if profile:
                logger.info(
                    "[residency.copy_profile] slots=%d targets=%d copies=%d "
                    "raw_regions=%d tensor_regions=%d "
                    "lock_ms=%.3f plan_ms=%.3f enqueue_ms=%.3f "
                    "flush_ms=%.3f fence_ms=%.3f commit_ms=%.3f total_ms=%.3f",
                    len(copy_slots),
                    len(target_indices),
                    len(copy_plan),
                    sum(len(pairs) for pairs in
                        fence_collector.raw_copy_batches.values()),
                    sum(len(pairs) for pairs in
                        fence_collector.copy_batches.values()),
                    (locked_at - profile_started) * 1000,
                    (planned_at - locked_at) * 1000,
                    (enqueued_at - planned_at) * 1000,
                    (flushed_at - enqueued_at) * 1000,
                    (fenced_at - flushed_at) * 1000,
                    (time.perf_counter() - fenced_at) * 1000,
                    (time.perf_counter() - profile_started) * 1000,
                )
            return True
        except BaseException:
            if pin_req_id is not None:
                with storage._lock:
                    for slot_id in pinned_slots:
                        ref = storage.slot_refs.get(slot_id)
                        if ref is not None:
                            ref.compute_ref_ids.discard(pin_req_id)
            raise
        finally:
            for lock in reversed(acquired_locks):
                lock.release()

    def _refresh_partial_l1_pages(
        self,
        page_ids: List[int],
        slot_ids: List[int],
        target_indices: Set[int],
        *,
        req_id: str,
        transfer_reason: TransferReason,
        acquisition_journal: Optional[_AcquisitionJournal],
        expected_layout_schema_epoch: Optional[int] = None,
    ) -> None:
        """Refresh incomplete canonical pages in place from remote providers.

        A partial TP page cannot be treated as a normal L1 hit, but allocating
        a second slot is also unsafe: existing request records still refer to
        the canonical slot.  Keep that slot pinned, serialize on its residency
        lock, install a loading lease, and ask the remote planner for a complete
        page descriptor targeting the same physical addresses.
        """

        storage = self.storages[0]
        candidates: List[Tuple[int, int]] = []
        with storage._lock:
            for page_id, slot_id in zip(page_ids, slot_ids):
                valid = set(storage.slot_valid_locations.get(slot_id, set()))
                if not target_indices.issubset(valid):
                    candidates.append((int(page_id), int(slot_id)))
        if not candidates:
            return

        if self.meta_server_get_fn is None:
            page_id, slot_id = candidates[0]
            with storage._lock:
                valid = set(
                    storage.slot_valid_locations.get(slot_id, set()))
            raise PartialResidencyError(
                page_id=page_id,
                slot_id=slot_id,
                target_locations=set(target_indices),
                valid_locations=valid,
                retryable=False,
                detail="remote metadata lookup is unavailable",
            )

        acquired_locks: List[threading.Lock] = []
        refresh_task_id = uuid.uuid4().hex
        refresh_pages: List[int] = []
        refresh_slots: List[int] = []
        try:
            for slot_id in sorted({slot for _, slot in candidates}):
                lock = storage._residency_locks[slot_id]
                lock.acquire()
                acquired_locks.append(lock)

            schema = storage.snapshot_layout_schema()
            if (expected_layout_schema_epoch is not None
                    and schema.epoch != expected_layout_schema_epoch):
                raise _LayoutSchemaChangedError(
                    f"layout schema changed before partial refresh: "
                    f"expected_epoch={expected_layout_schema_epoch}, "
                    f"actual_epoch={schema.epoch}"
                )

            with storage._slot_available_cond:
                for page_id, slot_id in candidates:
                    ref = storage.slot_refs.get(slot_id)
                    valid = set(
                        storage.slot_valid_locations.get(slot_id, set()))
                    if target_indices.issubset(valid):
                        continue
                    if (storage.page_id_to_slot.get(page_id) != slot_id
                            or ref is None
                            or ref.page_id != page_id
                            or ref.offloading_task_ids
                            or slot_id in storage.free_slots):
                        raise PartialResidencyError(
                            page_id=page_id,
                            slot_id=slot_id,
                            target_locations=set(target_indices),
                            valid_locations=valid,
                            retryable=True,
                            detail="canonical page changed during refresh handoff",
                        )
                    if ref.loading_task_ids:
                        raise PartialResidencyError(
                            page_id=page_id,
                            slot_id=slot_id,
                            target_locations=set(target_indices),
                            valid_locations=valid,
                            retryable=True,
                            detail="another writer is refreshing the canonical page",
                        )
                    if req_id not in ref.compute_ref_ids:
                        raise RuntimeError(
                            f"partial refresh slot={slot_id} is not pinned by "
                            f"req_id={req_id}"
                        )
                    refresh_pages.append(page_id)
                    refresh_slots.append(slot_id)

            if not refresh_pages:
                return

            # Validate all target tensor views before installing the loading
            # lease.  A local map/schema failure has issued no remote write.
            tensor_map = PagedMemory.gen_page_memory_map(
                list(schema.paged_memories), refresh_slots,
                sub_names_list=None,
            )
            paged_memory_info = [
                (memory.layout_meta.sub_names_list,
                 memory.layout_meta.slice_names_list)
                for memory in schema.paged_memories
            ]

            with storage._slot_available_cond:
                if storage._layout_schema_epoch != schema.epoch:
                    raise _LayoutSchemaChangedError(
                        "layout schema changed while planning partial refresh"
                    )
                for page_id, slot_id in zip(refresh_pages, refresh_slots):
                    ref = storage.slot_refs.get(slot_id)
                    if (storage.page_id_to_slot.get(page_id) != slot_id
                            or ref is None or ref.page_id != page_id
                            or ref.loading_task_ids
                            or ref.offloading_task_ids):
                        raise PartialResidencyError(
                            page_id=page_id,
                            slot_id=slot_id,
                            target_locations=set(target_indices),
                            valid_locations=set(
                                storage.slot_valid_locations.get(slot_id, set())),
                            retryable=True,
                            detail="canonical page became busy before remote lookup",
                        )
                for slot_id in refresh_slots:
                    storage.slot_refs[slot_id].loading_task_ids.add(
                        refresh_task_id)
                    if acquisition_journal is not None:
                        acquisition_journal.record_io_marker_locked(
                            storage, slot_id, "loading", refresh_task_id)

            callback = None
            remote_write_may_be_in_flight = False
            try:
                remote_write_may_be_in_flight = True
                matched_page_ids, callback = self.meta_server_get_fn(
                    refresh_pages, refresh_slots, self.name,
                    paged_memory_info, tensor_map,
                    layout_ids=[schema.group_layout_id],
                    sub_names_list=None,
                    transfer_reason=transfer_reason,
                )
                if callback is not None:
                    callback(self._upload_stream)
            except BaseException as exc:
                if remote_write_may_be_in_flight:
                    for slot_id in refresh_slots:
                        if acquisition_journal is not None:
                            acquisition_journal.quarantine_io_marker(
                                storage, slot_id, "loading", refresh_task_id)
                    raise _RemoteUploadCompletionUnknownError(
                        str(exc) or "partial refresh completion is unknown"
                    ) from exc
                raise

            unknown_page_ids = set(getattr(
                callback, "_omni_flow_unknown_page_ids", set()))
            matched = {
                int(page_id) for page_id in matched_page_ids
                if page_id is not None and int(page_id) not in unknown_page_ids
            }
            for page_id, slot_id in zip(refresh_pages, refresh_slots):
                if page_id in unknown_page_ids and acquisition_journal is not None:
                    acquisition_journal.quarantine_io_marker(
                        storage, slot_id, "loading", refresh_task_id)

            with storage._slot_available_cond:
                if storage._layout_schema_epoch != schema.epoch:
                    # The completed transfer targeted the old schema.  Its old
                    # addresses are fenced; do not claim the new schema valid.
                    for slot_id in refresh_slots:
                        storage.slot_refs[slot_id].loading_task_ids.discard(
                            refresh_task_id)
                    raise _LayoutSchemaChangedError(
                        "layout schema changed before partial refresh commit"
                    )
                for page_id, slot_id in zip(refresh_pages, refresh_slots):
                    ref = storage.slot_refs.get(slot_id)
                    if (storage.page_id_to_slot.get(page_id) != slot_id
                            or ref is None or ref.page_id != page_id
                            or refresh_task_id not in ref.loading_task_ids):
                        raise RuntimeError(
                            f"canonical partial refresh target changed for "
                            f"page_id={page_id}, slot={slot_id}"
                        )
                for page_id, slot_id in zip(refresh_pages, refresh_slots):
                    ref = storage.slot_refs[slot_id]
                    if page_id in unknown_page_ids:
                        continue
                    ref.loading_task_ids.discard(refresh_task_id)
                    if page_id in matched:
                        storage.slot_valid_locations.setdefault(
                            slot_id, set()).update(schema.valid_locations)
                storage._slot_available_cond.notify_all()

            if unknown_page_ids:
                raise _RemoteUploadCompletionUnknownError(
                    f"partial refresh completion unknown for pages="
                    f"{sorted(unknown_page_ids)}"
                )

            missing = [
                (page_id, slot_id)
                for page_id, slot_id in zip(refresh_pages, refresh_slots)
                if page_id not in matched
            ]
            if missing:
                page_id, slot_id = missing[0]
                raise PartialResidencyError(
                    page_id=page_id,
                    slot_id=slot_id,
                    target_locations=set(target_indices),
                    valid_locations=set(
                        storage.slot_valid_locations.get(slot_id, set())),
                    retryable=True,
                    detail=(
                        "fresh remote metadata did not expose a complete "
                        "provider set"
                    ),
                )

            if self.meta_server_public_fn is not None:
                try:
                    self.meta_server_public_fn(
                        param_name=self.name,
                        layout_id=schema.group_layout_id,
                        page_ids=list(refresh_pages),
                    )
                except Exception as exc:
                    logger.warning(
                        f"[{self.name}] publish-after-partial-refresh failed: {exc}"
                    )
        finally:
            for lock in reversed(acquired_locks):
                lock.release()

    def _validate_canonical_resident_pages(
        self,
        page_ids: List[int],
        slot_ids: List[int],
        *,
        req_id: str,
        required_locations: Set[int],
        expected_layout_schema_epoch: Optional[int] = None,
    ) -> None:
        """Atomically validate an upload batch before exposing its slots.

        This is the final page-flight barrier shared by local L2/L3 promotion,
        preload, demand upload and remote copy-to.  It intentionally runs
        after every copy/fence and before copy-on-write can turn the final row
        into a private unbound slot.
        """

        if len(page_ids) != len(slot_ids):
            raise RuntimeError(
                "resident page validation received mismatched page/slot rows"
            )
        if not page_ids:
            return
        storage = self.storages[0]
        required_locations = set(required_locations)
        with storage._lock:
            if (expected_layout_schema_epoch is not None
                    and storage._layout_schema_epoch
                    != int(expected_layout_schema_epoch)):
                raise _LayoutSchemaChangedError(
                    "resident page layout schema changed before final handoff: "
                    f"expected={expected_layout_schema_epoch}, "
                    f"actual={storage._layout_schema_epoch}"
                )
            for page_id, slot_id in zip(page_ids, slot_ids):
                if storage.page_id_to_slot.get(page_id) != slot_id:
                    raise RuntimeError(
                        f"resident mapping changed page_id={page_id}, "
                        f"slot={slot_id}"
                    )
                ref = storage.slot_refs.get(slot_id)
                if ref is None or ref.page_id != page_id:
                    raise RuntimeError(
                        f"resident SlotRef mismatch page_id={page_id}, "
                        f"slot={slot_id}"
                    )
                if slot_id in storage.free_slots:
                    raise RuntimeError(
                        f"resident page unexpectedly free: slot={slot_id}"
                    )
                if slot_id in storage.page_id_is_none_slots:
                    raise RuntimeError(
                        f"resident canonical page marked unbound: slot={slot_id}"
                    )
                if ref.loading_task_ids or ref.offloading_task_ids:
                    raise RuntimeError(
                        f"resident page still has mutating I/O lease: "
                        f"page_id={page_id}, slot={slot_id}"
                    )
                if req_id not in ref.compute_ref_ids:
                    raise RuntimeError(
                        f"request {req_id!r} does not own resident page "
                        f"page_id={page_id}, slot={slot_id}"
                    )
                valid = set(storage.slot_valid_locations.get(slot_id, set()))
                if not valid or not required_locations.issubset(valid):
                    raise RuntimeError(
                        f"resident locations incomplete page_id={page_id}, "
                        f"slot={slot_id}, required={sorted(required_locations)}, "
                        f"valid={sorted(valid)}"
                    )

    @contextmanager
    def _serialize_request_transaction(self, req_id: str):
        with self._request_txn_locks_guard:
            entry = self._request_txn_locks.get(req_id)
            if entry is None:
                entry = _RequestTxnLockEntry()
                self._request_txn_locks[req_id] = entry
            entry.users += 1
        entry.lock.acquire()
        try:
            yield
        finally:
            entry.lock.release()
            with self._request_txn_locks_guard:
                entry.users -= 1
                if (entry.users == 0
                        and self._request_txn_locks.get(req_id) is entry):
                    del self._request_txn_locks[req_id]

    def _upload_presence_outcome(
        self,
        key: UploadPageKey,
        *,
        error: Optional[BaseException] = None,
        owner_req_id: Optional[str] = None,
    ) -> UploadOutcome:
        """Classify one page only after commit/rollback/quarantine finished."""

        if not self.storages:
            return UploadOutcome.failed_safe(
                key, error=error, detail="L1 storage is unavailable")
        if isinstance(error, _TransferCompletionUnknownError):
            # The transaction journal deliberately keeps the physical I/O
            # lease while removing request/internal compute refs.  Do not try
            # to rediscover an unbound quarantine slot from logical page
            # metadata: after rollback it has neither page_id nor owner ref.
            return UploadOutcome.unknown_quarantined(key, error=error)
        if isinstance(error, PartialResidencyError):
            # A pre-existing partial canonical mapping is not evidence that the
            # owner cache-fill succeeded.  Preserve the typed retry decision;
            # otherwise ``bool(valid)`` below would turn {0} into READY and the
            # waiter would fail later with a non-retryable local-copy error.
            return UploadOutcome.failed_safe(
                key, error=error, detail=str(error))
        storage = self.storages[0]
        with storage._lock:
            if (storage._layout_schema_epoch != key.layout_epoch
                    or (storage.group_layout_id is not None
                        and storage.group_layout_id != key.layout_id)):
                return UploadOutcome.stale_schema(key)
            slot_id = storage.page_id_to_slot.get(key.page_id)
            ref = storage.slot_refs.get(slot_id) if slot_id is not None else None
            valid = set(storage.slot_valid_locations.get(slot_id, set())) \
                if slot_id is not None else set()
            ready = (
                slot_id is not None
                and ref is not None
                and ref.page_id == key.page_id
                and not ref.loading_task_ids
                and not ref.offloading_task_ids
                and slot_id not in storage.free_slots
                and slot_id not in storage.page_id_is_none_slots
                and bool(valid)
            )
            if ready:
                return UploadOutcome.ready_outcome(
                    key, slot_id, valid_locations=valid)
            unknown = bool(
                ref is not None and (
                    ref.loading_task_ids or ref.offloading_task_ids))
            if owner_req_id is not None and not unknown:
                # Remote completion-unknown targets remain intentionally
                # unbound (page_id=None), so they are absent from
                # page_id_to_slot.  The internal owner ref plus an I/O marker is
                # the conservative quarantine identity.
                unknown = any(
                    owner_req_id in candidate.compute_ref_ids
                    and (candidate.loading_task_ids
                         or candidate.offloading_task_ids)
                    for candidate in storage.slot_refs.values()
                )
        if unknown:
            return UploadOutcome.unknown_quarantined(key, error=error)
        if isinstance(error, _LayoutSchemaChangedError):
            return UploadOutcome.stale_schema(key, detail=str(error))
        if error is not None:
            return UploadOutcome.failed_safe(key, error=error)
        return UploadOutcome.known_miss(key)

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
        target_device_keys: Optional[List[Union[str, int]]] = None,
        transfer_reason: TransferReason = TransferReason.DEMAND,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
    ) -> Tuple:
        """Execute allocation through the logical upload-admission lane.

        A request carrying page ids is queued before L1 target allocation.  In
        particular, a PRELOAD waiting behind a DEMAND request owns no GPU slot,
        loading marker, tensor view, or raw pointer.  Once admitted the existing
        call-scoped journal still owns reserve -> copy -> fence -> commit.

        Empty-page capacity allocation bypasses the upload lane because its
        only physical operation is OFFLOAD, which has its own scheduler lane.
        """

        scheduler = getattr(self, "_transfer_scheduler", None)
        if scheduler is None or not page_ids:
            return self._execute_match_or_alloc_transaction(
                page_ids=page_ids,
                alloc_num=alloc_num,
                blocking=blocking,
                timeout=timeout,
                last_page_need_copy=last_page_need_copy,
                return_tensor=return_tensor,
                return_alloc_info=return_alloc_info,
                sub_names_list=sub_names_list,
                req_id=req_id,
                copy_slot_keep_old_page_id=copy_slot_keep_old_page_id,
                target_device_keys=target_device_keys,
                transfer_reason=transfer_reason,
                upload_context=None,
                heartbeat_fn=heartbeat_fn,
            )

        absolute_deadline = (
            time.monotonic() + max(0.0, float(timeout))
            if blocking and timeout is not None else None
        )
        reason = (
            transfer_reason
            if isinstance(transfer_reason, TransferReason)
            else TransferReason(transfer_reason)
        )

        l1_storage = self.storages[0]
        required_locations = self._resolve_device_indices(target_device_keys)
        if target_device_keys is None:
            required_locations = set(range(len(l1_storage.paged_memory_list)))
        presence_schema = l1_storage.snapshot_layout_schema()
        preflight_req_id = f"__upload_preflight__:{uuid.uuid4().hex}"
        preflight_slots: Set[int] = set()
        missing_page_ids: List[int] = []
        with l1_storage._lock:
            identity_groups = l1_storage.data_identity_groups()
            identity_group_for = {
                member: set(group)
                for group in identity_groups
                for member in group
            }
            for page_id in dict.fromkeys(page_ids):
                slot_id = l1_storage.page_id_to_slot.get(page_id)
                ref = l1_storage.slot_refs.get(slot_id) \
                    if slot_id is not None else None
                valid_locations = (
                    set(l1_storage.slot_valid_locations.get(slot_id, set()))
                    if slot_id is not None else set()
                )
                canonical_ready = (
                    ref is not None
                    and ref.page_id == page_id
                    and not ref.loading_task_ids
                    and not ref.offloading_task_ids
                )
                locally_fillable = canonical_ready and all(
                    target in valid_locations
                    or bool(
                        identity_group_for.get(target, {target})
                        & valid_locations
                    )
                    for target in required_locations
                )
                if not locally_fillable:
                    missing_page_ids.append(page_id)
                else:
                    # A canonical L1 page whose target replica is absent is
                    # not an upload miss. Pin it here and let the native
                    # transaction's per-slot residency lock copy/fence the
                    # local replica directly. Routing it through upload
                    # presence and the transfer scheduler adds a second
                    # transaction and a batching rendezvous to every
                    # disaggregated LLM -> diffusion handoff.
                    ref.compute_ref_ids.add(preflight_req_id)
                    preflight_slots.add(slot_id)

        def release_preflight_pins() -> None:
            if preflight_slots:
                slots = list(preflight_slots)
                preflight_slots.clear()
                l1_storage.free_compute_refs(
                    slots, preflight_req_id)

        def pin_ready_outcome(ticket, outcome: UploadOutcome) -> bool:
            if outcome.status is not UploadOutcomeStatus.READY:
                return False
            slot_id = int(outcome.slot_id)
            # A joined waiter may require more local replicas than the owner
            # which initiated the physical flight.  Complete/fence those copies
            # before taking the pin used by the final handoff transaction.
            try:
                if not self._ensure_slots_resident(
                    [slot_id], set(ticket.required_locations),
                    pin_req_id=preflight_req_id,
                ):
                    return False
            except PartialResidencyError:
                # A joined waiter can widen an owner's location requirement
                # after that owner has published READY for a smaller subset.
                # Defer to the final native transaction, which owns the remote
                # in-place refresh and its acquisition journal.
                return False
            # ``_ensure_slots_resident`` has already attached the preflight
            # compute ref.  Register cleanup before revalidating the presence
            # snapshot so a concurrent layout/schema change cannot strand it.
            preflight_slots.add(slot_id)
            with l1_storage._lock:
                ref = l1_storage.slot_refs.get(slot_id)
                valid = set(l1_storage.slot_valid_locations.get(slot_id, set()))
                if not (
                    l1_storage._layout_schema_epoch == ticket.key.layout_epoch
                    and l1_storage.page_id_to_slot.get(ticket.key.page_id)
                    == slot_id
                    and ref is not None
                    and ref.page_id == ticket.key.page_id
                    and not ref.loading_task_ids
                    and not ref.offloading_task_ids
                    and set(ticket.required_locations).issubset(valid)
                ):
                    return False
                return True

        # A canonical L1 hit needs neither upload admission nor the fixed wave
        # delay. The native transaction atomically acquires this request's
        # compute refs and fills/fences any missing local replicas under the
        # existing per-slot residency locks.
        if not missing_page_ids:
            try:
                return self._execute_match_or_alloc_transaction(
                    page_ids=page_ids,
                    alloc_num=alloc_num,
                    blocking=blocking,
                    timeout=timeout,
                    last_page_need_copy=last_page_need_copy,
                    return_tensor=return_tensor,
                    return_alloc_info=return_alloc_info,
                    sub_names_list=sub_names_list,
                    req_id=req_id,
                    copy_slot_keep_old_page_id=copy_slot_keep_old_page_id,
                    target_device_keys=target_device_keys,
                    transfer_reason=reason,
                    upload_context=None,
                    expected_layout_schema_epoch=presence_schema.epoch,
                    heartbeat_fn=heartbeat_fn,
                )
            finally:
                release_preflight_pins()

        presence = getattr(self, "_upload_presence", None)
        owner_tickets = []
        joined_tickets = []

        def abort_unsubmitted_presence(
            error: BaseException,
            *,
            unsubmitted_owners=None,
        ) -> None:
            """Unwind logical admission before any physical task exists."""

            for ticket in joined_tickets:
                try:
                    ticket.detach("upload setup aborted before submission")
                except Exception:
                    logger.exception(
                        "failed to detach joined upload presence ticket %s",
                        ticket.key,
                    )
            owners = (
                owner_tickets
                if unsubmitted_owners is None
                else list(unsubmitted_owners)
            )
            for ticket in owners:
                try:
                    presence.publish_terminal(
                        ticket,
                        UploadOutcome.failed_safe(
                            ticket.key,
                            error=error,
                            detail="upload setup failed before physical submit",
                        ),
                        require_physical_done=False,
                    )
                except Exception:
                    # One malformed/closed flight must not prevent the other
                    # owners or L1 preflight pins from being released.
                    logger.exception(
                        "failed to terminate unsubmitted upload presence %s",
                        ticket.key,
                    )
            release_preflight_pins()

        if presence is not None:
            try:
                schema = l1_storage.snapshot_layout_schema()
                for page_id in missing_page_ids:
                    ticket = presence.claim(
                        UploadPageKey(
                            name=self.name,
                            page_id=int(page_id),
                            destination_tier="l1",
                            layout_id=schema.group_layout_id,
                            layout_epoch=schema.epoch,
                        ),
                        reason=reason,
                        deadline=absolute_deadline,
                        required_locations=required_locations,
                    )
                    if ticket.is_owner:
                        owner_tickets.append(ticket)
                    else:
                        joined_tickets.append(ticket)
            except BaseException as exc:
                abort_unsubmitted_presence(exc)
                raise

        # Submit owner-only pages before waiting on joined pages.  This removes
        # the A-owner/join-B versus B-owner/join-A cycle and ensures a queued
        # flight never reserves a target slot.  Joined pages are deliberately
        # absent from these transactions; their existing owner is authoritative.
        #
        # A TP/layout-mismatched remote pull retains fixed staging until its
        # complete descriptor batch is fenced.  One arbitrarily large owner
        # task would therefore reserve every page before any lease can be
        # released.  Split *physical* owner work by the conservative staging
        # capacity while retaining one logical request and one final all-page
        # handoff transaction below.  Non-blocking retains its historical
        # single try-once task: queuing a second wave would no longer be
        # non-blocking, while rejecting it after the first wave started would
        # introduce a surprising partial-admission contract.
        owner_wave_pages = max(1, len(owner_tickets))
        try:
            if (blocking and owner_tickets
                    and self.remote_staging_pool is not None):
                owner_wave_pages = min(
                    len(owner_tickets),
                    _fixed_staging_upload_wave_pages(
                        l1_storage, self.remote_staging_pool,
                    ),
                )
        except BaseException as exc:
            # Capacity/schema planning happens after presence claims but before
            # physical submission.  Close those claims just like any other
            # pre-submit planning failure; otherwise a malformed runtime
            # configuration could leave permanent OPEN owners.
            abort_unsubmitted_presence(exc)
            raise
        owner_waves = [
            owner_tickets[start:start + owner_wave_pages]
            for start in range(0, len(owner_tickets), owner_wave_pages)
        ]
        submitted_owner_ticket_ids: Set[int] = set()

        def execute_owner_wave(
            context,
            *,
            wave_page_ids,
            wave_req_id,
        ):
            context.transition(TransferState.PLANNING)
            # Waiter deadlines only detach callers.  Once admitted, the shared
            # physical cache fill owns an independent backend SLA so a later
            # PRELOAD join can never inherit the first DEMAND waiter's shorter
            # deadline.  Non-blocking remains a true try-once transaction.
            remaining = self.upload_timeout_s if blocking else 0.0
            return self._execute_match_or_alloc_transaction(
                page_ids=list(wave_page_ids),
                alloc_num=0,
                blocking=blocking,
                timeout=remaining,
                last_page_need_copy=False,
                return_tensor=False,
                return_alloc_info=False,
                sub_names_list=None,
                req_id=wave_req_id,
                copy_slot_keep_old_page_id=True,
                target_device_keys=target_device_keys,
                transfer_reason=reason,
                upload_context=context,
                expected_layout_schema_epoch=presence_schema.epoch,
            )

        try:
            for wave_index, wave_tickets in enumerate(owner_waves):
                wave_tickets = tuple(wave_tickets)
                wave_page_ids = tuple(
                    ticket.key.page_id for ticket in wave_tickets)
                wave_req_id = (
                    f"__upload_owner__:{self.name}:{uuid.uuid4().hex}"
                )
                task = TransferTask(
                    key=TransferKey(
                        page_id=wave_page_ids,
                        src_tier="lower-or-remote",
                        dst_tier="l1",
                        resource_lane=f"{self.name}:upload",
                        namespace="global-params",
                        name=self.name,
                    ),
                    kind=TransferKind.UPLOAD,
                    reason=reason,
                    execute=partial(
                        execute_owner_wave,
                        wave_page_ids=wave_page_ids,
                        wave_req_id=wave_req_id,
                    ),
                    deadline=absolute_deadline,
                    # The returned slot refs are request-specific.  Per-page
                    # physical I/O coalescing is handled by the presence
                    # registry; never share this wave's result with another
                    # req_id.
                    deduplicate=False,
                    queue_if_busy=blocking,
                    metadata={
                        "page_ids": wave_page_ids,
                        "wave_index": wave_index,
                        "wave_count": len(owner_waves),
                    },
                )
                future = scheduler.submit(task)
                # From submit onward the physical future owns cleanup, even if
                # a defensive presence bind unexpectedly raises.  Mark the
                # whole wave before binding so the outer setup rollback never
                # fabricates FAILED_SAFE while its I/O may be running.
                submitted_owner_ticket_ids.update(
                    id(ticket) for ticket in wave_tickets)

                def publish_owner_wave_outcomes(
                    _future,
                    *,
                    tickets=wave_tickets,
                    owner_req_id=wave_req_id,
                ) -> None:
                    error = None
                    try:
                        _future.drain()
                    except BaseException as exc:
                        error = exc
                    outcomes = [
                        self._upload_presence_outcome(
                            ticket.key,
                            error=error,
                            owner_req_id=owner_req_id,
                        )
                        for ticket in tickets
                    ]
                    # Terminal presence is a visibility boundary.  Complete
                    # this wave's rollback/release first, then wake waiters.
                    # Each wave has a distinct req_id, so finishing an early
                    # wave cannot release a later queued/running wave's refs.
                    self.free_all_by_req_id(owner_req_id)
                    for ticket, outcome in zip(tickets, outcomes):
                        presence.publish_terminal(
                            ticket,
                            outcome,
                            require_physical_done=True,
                        )

                try:
                    for ticket in wave_tickets:
                        presence.bind_physical_future(ticket, future)
                finally:
                    # If binding itself fails, the submitted transfer still
                    # fences and publishes typed allocator-safe outcomes.
                    future.add_done_callback(publish_owner_wave_outcomes)
        except BaseException as exc:
            unsubmitted_owners = [
                ticket for ticket in owner_tickets
                if id(ticket) not in submitted_owner_ticket_ids
            ]
            # Earlier waves remain independently owned by their callbacks.
            # Only pages with no physical future can be failed synchronously.
            abort_unsubmitted_presence(
                exc, unsubmitted_owners=unsubmitted_owners)
            raise

        known_missing_page_ids: Set[int] = set()
        refresh_schema_before_handoff = False

        def wait_for_presence(ticket):
            wait_budget = (
                max(0.0, absolute_deadline - time.monotonic())
                if absolute_deadline is not None else None
            )
            if heartbeat_fn is None:
                return ticket.wait(timeout=wait_budget)

            wait_started = time.monotonic()
            while not ticket.done():
                heartbeat_fn(time.monotonic() - wait_started)
                remaining = (
                    None
                    if absolute_deadline is None
                    else absolute_deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    return ticket.wait(timeout=0.0)
                time.sleep(
                    0.05 if remaining is None else min(0.05, remaining)
                )
            return ticket.wait(timeout=0.0)

        try:
            for ticket in owner_tickets + joined_tickets:
                outcome = wait_for_presence(ticket)
                if outcome.status is UploadOutcomeStatus.READY:
                    if not pin_ready_outcome(ticket, outcome):
                        # The canonical mapping lost the handoff race (usually
                        # a demotion immediately after owner publication).
                        # This is *not* a definitive source miss: let the final
                        # native transaction search L2/L3/remote again.  Adding
                        # it to known_missing_page_ids would skip every fallback
                        # source and return an unrelated empty slot.
                        refresh_schema_before_handoff = True
                elif outcome.status is UploadOutcomeStatus.KNOWN_MISS:
                    known_missing_page_ids.add(ticket.key.page_id)
                elif outcome.status is UploadOutcomeStatus.STALE_SCHEMA:
                    # The completed bytes belong to an obsolete layout and were
                    # never published.  This is not a source miss under the
                    # refreshed schema: let the final transaction search
                    # L2/L3/remote again instead of allocating an unrelated
                    # empty slot.
                    refresh_schema_before_handoff = True
                elif outcome.status is UploadOutcomeStatus.UNKNOWN_QUARANTINED:
                    raise RuntimeError(
                        f"upload completion unknown for {ticket.key}"
                    ) from outcome.error
                else:
                    if (
                        getattr(self, "recomputable", False)
                        and _is_safe_upload_timeout(outcome.error)
                    ):
                        # FAILED_SAFE is published only after the upload
                        # journal has rolled back and any launched copy has
                        # fenced. Recomputable callers can therefore consume
                        # this as an ordinary cache miss. Exact-read callers
                        # still reject the missing page in MemoryPool.
                        known_missing_page_ids.add(ticket.key.page_id)
                        logger.warning(
                            "[%s] upload timed out after safe rollback; "
                            "falling back to recompute page_id=%s",
                            self.name, ticket.key.page_id,
                        )
                        continue
                    if outcome.error is not None:
                        raise outcome.error
                    raise RuntimeError(
                        f"upload failed with {outcome.status.value}: {ticket.key}"
                    )

            final_schema_epoch = presence_schema.epoch
            if refresh_schema_before_handoff:
                release_preflight_pins()
                final_schema_epoch = (
                    l1_storage.snapshot_layout_schema().epoch)

            remaining = (
                max(0.0, absolute_deadline - time.monotonic())
                if absolute_deadline is not None else timeout
            )
            return self._execute_match_or_alloc_transaction(
                page_ids=page_ids,
                alloc_num=alloc_num,
                blocking=blocking,
                timeout=remaining,
                last_page_need_copy=last_page_need_copy,
                return_tensor=return_tensor,
                return_alloc_info=return_alloc_info,
                sub_names_list=sub_names_list,
                req_id=req_id,
                copy_slot_keep_old_page_id=copy_slot_keep_old_page_id,
                target_device_keys=target_device_keys,
                transfer_reason=reason,
                upload_context=None,
                known_missing_page_ids=known_missing_page_ids,
                expected_layout_schema_epoch=final_schema_epoch,
                heartbeat_fn=heartbeat_fn,
            )
        except BaseException:
            for ticket in owner_tickets + joined_tickets:
                if ticket.done():
                    continue
                try:
                    ticket.detach("request left upload-presence wait")
                except Exception:
                    logger.exception(
                        "failed to detach upload presence ticket %s",
                        ticket.key,
                    )
            raise
        finally:
            release_preflight_pins()

    def _execute_match_or_alloc_transaction(
        self,
        *,
        page_ids: List[int],
        alloc_num: int,
        blocking: bool,
        timeout: Optional[float],
        last_page_need_copy: bool,
        return_tensor: bool,
        return_alloc_info: bool,
        sub_names_list: Optional[List[List[str]]],
        req_id: str,
        copy_slot_keep_old_page_id: bool,
        target_device_keys: Optional[List[Union[str, int]]],
        transfer_reason: TransferReason,
        upload_context=None,
        known_missing_page_ids: Optional[Set[int]] = None,
        expected_layout_schema_epoch: Optional[int] = None,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
    ) -> Tuple:
        """Run the native allocation transaction after queue admission."""

        absolute_deadline = (
            time.monotonic() + max(0.0, float(timeout))
            if blocking and timeout is not None else None
        )
        provider_conflict_retries = 0
        max_provider_conflict_retries = 8
        if heartbeat_fn is not None:
            heartbeat_fn(0.0)
        with self._serialize_request_transaction(req_id):
            while True:
                if heartbeat_fn is not None:
                    heartbeat_fn(0.0)
                attempt_timeout = timeout
                if absolute_deadline is not None:
                    attempt_timeout = max(
                        0.0, absolute_deadline - time.monotonic())
                    if attempt_timeout <= 0:
                        raise TransferDeadlineExceeded(
                            f"{self.name} provider-conflict retry deadline "
                            "expired"
                        )
                acquisition_journal = _AcquisitionJournal()
                try:
                    result = self._match_or_alloc_impl(
                        page_ids=page_ids,
                        alloc_num=alloc_num,
                        blocking=blocking,
                        timeout=attempt_timeout,
                        last_page_need_copy=last_page_need_copy,
                        return_tensor=return_tensor,
                        return_alloc_info=return_alloc_info,
                        sub_names_list=sub_names_list,
                        req_id=req_id,
                        copy_slot_keep_old_page_id=copy_slot_keep_old_page_id,
                        target_device_keys=target_device_keys,
                        transfer_reason=transfer_reason,
                        acquisition_journal=acquisition_journal,
                        upload_context=upload_context,
                        known_missing_page_ids=known_missing_page_ids,
                        expected_layout_schema_epoch=expected_layout_schema_epoch,
                        heartbeat_fn=heartbeat_fn,
                    )
                    # Final cancellation boundary for the logical transaction:
                    # physical work is fenced and every acquired slot/ref is in
                    # ``acquisition_journal``, but ownership is not committed
                    # yet.  A cancel racing the last internal wait can therefore
                    # still roll back safely here.  Performing this check after
                    # ``commit`` would expose ownership before MemoryManager has
                    # published the release record.
                    if heartbeat_fn is not None:
                        heartbeat_fn(0.0)
                except _ProviderMetadataRejectedError as error:
                    acquisition_journal.rollback()
                    if (not blocking or provider_conflict_retries
                            >= max_provider_conflict_retries):
                        raise
                    provider_conflict_retries += 1
                    # Another transaction published/acquired the same
                    # content-addressed page after this transaction selected
                    # it as an eviction victim.  The strict metadata gate is
                    # correct to reject that stale eviction.  Re-plan from a
                    # fresh residency snapshot instead of surfacing a request
                    # failure; the old journal has already restored every
                    # reservation and provider mutation.
                    retry_delay = min(
                        0.001 * (2 ** (provider_conflict_retries - 1)),
                        0.05,
                    )
                    if (absolute_deadline is not None
                            and time.monotonic() + retry_delay
                            >= absolute_deadline):
                        raise TransferDeadlineExceeded(
                            f"{self.name} provider-conflict retry deadline "
                            "expired"
                        ) from error
                    logger.warning(
                        "[%s] provider metadata changed during allocation; "
                        "re-planning transaction req_id=%s retry=%s/%s",
                        self.name, req_id, provider_conflict_retries,
                        max_provider_conflict_retries,
                    )
                    time.sleep(retry_delay)
                    continue
                except BaseException:
                    acquisition_journal.rollback()
                    raise
                if (upload_context is not None
                        and upload_context.deadline_expired):
                    acquisition_journal.rollback()
                    raise TransferDeadlineExceeded(
                        f"{self.name} upload waiter expired after physical fence"
                    )
                acquisition_journal.commit()
                return result

    def _offload_for_transaction(
        self,
        *,
        page_ids: List[int],
        alloc_num: int,
        blocking: bool,
        timeout: Optional[float],
        req_id: str,
        acquisition_journal: _AcquisitionJournal,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
    ) -> Tuple[List[int], Dict[int, int]]:
        """Invoke the native offload path with the enclosing call journal.

        A few embedders/tests replace ``_offload`` with a narrow compatibility
        callable.  Keep that private extension point working; the production
        implementation always receives the journal.
        """

        offload_fn = self._offload
        kwargs = dict(
            page_ids=page_ids,
            alloc_num=alloc_num,
            blocking=blocking,
            timeout=timeout,
            req_id=req_id,
        )
        if getattr(offload_fn, "__func__", None) is SlotsManager._offload:
            kwargs["_acquisition_journal"] = acquisition_journal
            kwargs["heartbeat_fn"] = heartbeat_fn
            return offload_fn(**kwargs)

        l1_storage = self.storages[0]
        with l1_storage._lock:
            refs_before = {
                slot_id for slot_id, ref in l1_storage.slot_refs.items()
                if req_id in ref.compute_ref_ids
            }
            free_before = set(l1_storage.free_slots)
        if heartbeat_fn is not None:
            heartbeat_fn(0.0)
        result = offload_fn(**kwargs)
        returned_slots = list(result[0])
        with l1_storage._lock:
            for slot_id in returned_slots:
                ref = l1_storage.slot_refs.get(slot_id)
                if (ref is not None and req_id in ref.compute_ref_ids
                        and slot_id not in refs_before):
                    acquisition_journal.record_compute_ref_locked(
                        l1_storage, slot_id, req_id)
            newly_reserved = [
                slot_id for slot_id in returned_slots
                if slot_id in free_before
                and slot_id not in l1_storage.free_slots
            ]
            acquisition_journal.record_fresh_reservations_locked(
                l1_storage, newly_reserved)
        # A custom implementation may have installed refs/reservations before
        # returning. Journal those mutations before cancellation can raise so
        # the enclosing transaction can always roll them back.
        if heartbeat_fn is not None:
            heartbeat_fn(0.0)
        return result

    def _match_or_alloc_impl(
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
        target_device_keys: Optional[List[Union[str, int]]] = None,
        acquisition_journal: Optional[_AcquisitionJournal] = None,
        transfer_reason: TransferReason = TransferReason.DEMAND,
        upload_context=None,
        known_missing_page_ids: Optional[Set[int]] = None,
        expected_layout_schema_epoch: Optional[int] = None,
        heartbeat_fn: Optional[Callable[[float], None]] = None,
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
            Filter tensor names for transfer and returned tensors.

        Returns
        -------
        (matched_page_ids, ret_slots)  or
        (matched_page_ids, ret_slots, tensor_map)  when *return_tensor* / *return_alloc_info*.
        """
        cur_time = time.time()
        if heartbeat_fn is not None:
            heartbeat_fn(0.0)
        known_missing_page_ids = set(known_missing_page_ids or ())
        transaction_deadline = (
            time.monotonic() + float(timeout)
            if blocking and timeout is not None else None
        )

        def remaining_timeout(stage: str) -> Optional[float]:
            # Non-blocking callers use timeout=0 as a try-once marker; the
            # individual gates/allocators implement that behavior directly.
            if not blocking:
                return timeout
            if transaction_deadline is None:
                return None
            remaining = transaction_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timeout during {self.name} {stage}"
                )
            return remaining

        def wait_for_upload_owner(
            event: threading.Event, page_id: int,
        ) -> None:
            """Wait for the legacy upload owner without hiding cancellation.

            The typed ``UploadPresenceRegistry`` is the production ownership
            path, but direct callers and compatibility fixtures can still meet
            an entry in ``_upload_in_flight``.  A single ``Event.wait`` for the
            whole transaction budget would make that legacy edge the only wait
            which ignores ``cancel_request_allocation``.  When a heartbeat is
            supplied, poll at a bounded interval and re-check the same durable
            cancellation event used by capacity and scheduler waits.
            """
            wait_started = time.monotonic()
            if not blocking:
                completed = event.wait(timeout=0.0)
            elif heartbeat_fn is None:
                completed = event.wait(
                    timeout=remaining_timeout("upload dedup wait")
                )
            else:
                completed = False
                while not completed:
                    heartbeat_fn(time.monotonic() - wait_started)
                    wait_budget = remaining_timeout("upload dedup wait")
                    poll_timeout = (
                        0.05
                        if wait_budget is None
                        else min(0.05, wait_budget)
                    )
                    completed = event.wait(timeout=poll_timeout)
            if not completed:
                raise TimeoutError(
                    f"Timeout waiting for {self.name} upload owner "
                    f"page_id={page_id}"
                )
            waited = time.monotonic() - wait_started
            if waited >= 5.0:
                logger.warning(
                    f"[{self.name}] upload owner wait completed after "
                    f"{waited:.1f}s for page_id={page_id}"
                )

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
        if page_ids and upload_context is None:
            with self._upload_in_flight_lock:
                for idx, pid in enumerate(page_ids):
                    evt = self._upload_in_flight.get(pid)
                    if evt is not None and pid not in wait_events:
                        wait_events[pid] = evt
                        wait_positions[pid] = idx
                    else:
                        offload_positions.append(idx)
                        offload_page_ids.append(pid)
        elif page_ids:
            # Production path: UploadPresenceRegistry claimed/joined every
            # missing page before this scheduler worker was admitted.  A
            # second Event ownership layer would lose typed outcomes and could
            # wake before rollback.  Keep the legacy Event path only for
            # lightweight direct-call fixtures without the outer scheduler.
            offload_positions.extend(range(len(page_ids)))
            offload_page_ids.extend(page_ids)

        sub_ret_slots, sub_not_find = self._offload_for_transaction(
            page_ids=offload_page_ids, alloc_num=alloc_num,
            blocking=blocking, timeout=remaining_timeout("initial offload"),
            req_id=req_id,
            acquisition_journal=acquisition_journal,
            heartbeat_fn=heartbeat_fn,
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

        def _acquire_completed_l1_page(page_id: int) -> Optional[int]:
            if l1_storage is None:
                return None
            with l1_storage._lock:
                slot_id = l1_storage.page_id_to_slot.get(page_id)
                if slot_id is None:
                    return None
                ref = l1_storage.slot_refs.get(slot_id)
                if (ref is None or ref.page_id != page_id
                        or ref.loading_task_ids or ref.offloading_task_ids):
                    return None
                if acquisition_journal is None:
                    ref.compute_ref_ids.add(req_id)
                else:
                    acquisition_journal.acquire_compute_ref_locked(
                        l1_storage, slot_id, req_id)
                ref.last_access_time = cur_time
                l1_storage._touch_page(page_id, cur_time)
                return slot_id

        # Step 2: 等待 owner 已在 upload 的 page_ids，完成后用 owner 注册在
        # page_id_to_slot 里的真实 L1 slot 回填 ret_slots（而非保留 orphan）。
        #
        # 超时策略（避免惊群）：等待 owner，但只使用本次 match_or_alloc
        # 尚未消耗的统一 deadline；客户端 transport 超时之前服务端必须先完成
        # rollback。owner 退出后若 page 仍未落 L1（upload 失败/被再次驱逐），本请求
        #      接管：记入 fallback_pids，由后续 _offload 分配 slot 升格为 owner。
        fallback_pids: List[int] = []
        if wait_events:
            for wait_pid, evt in wait_events.items():
                orig_idx = wait_positions[wait_pid]
                wait_for_upload_owner(evt, wait_pid)
                # 到此 owner 必已退出（finally 总会 set Event）。检查 L1。
                slot_id = _acquire_completed_l1_page(wait_pid)
                if slot_id is not None:
                    ret_slots[orig_idx] = slot_id
                else:
                    # owner 失败：本请求接管该 page 的 upload。
                    fallback_pids.append(wait_pid)

        # Step 3: 接管 owner 失败的 waiter 页——补一次 _offload 为它们分配 slot。
        if fallback_pids:
            fb_ret, fb_not_find = self._offload_for_transaction(
                page_ids=fallback_pids, alloc_num=0,
                blocking=blocking,
                timeout=remaining_timeout("fallback offload"),
                req_id=req_id,
                acquisition_journal=acquisition_journal,
                heartbeat_fn=heartbeat_fn,
            )
            for sub_idx, pid in enumerate(fallback_pids):
                ret_slots[wait_positions[pid]] = fb_ret[sub_idx]
            for pid in fb_not_find:
                not_find_page_ids_map[pid] = wait_positions[pid]

        # Step 4: claim a per-page upload presence marker.  A second owner can
        # appear after the initial Step-0 check while this request evicts a slot;
        # such a late waiter must release its private orphan and reuse the
        # canonical completed slot instead of overwriting page_id_to_slot.
        own_pids: List[int] = []
        late_wait_events: Dict[int, threading.Event] = {}
        if not_find_page_ids_map and upload_context is None:
            with self._upload_in_flight_lock:
                for pid in list(not_find_page_ids_map):
                    if pid in known_missing_page_ids:
                        continue
                    existing = self._upload_in_flight.get(pid)
                    if existing is None:
                        self._upload_in_flight[pid] = threading.Event()
                        own_pids.append(pid)
                    else:
                        late_wait_events[pid] = existing

        for pid, event in late_wait_events.items():
            while True:
                wait_for_upload_owner(event, pid)
                canonical_slot = _acquire_completed_l1_page(pid)
                if canonical_slot is not None:
                    position = not_find_page_ids_map.pop(pid)
                    orphan_slot = ret_slots[position]
                    if orphan_slot != canonical_slot:
                        l1_storage.free_compute_refs([orphan_slot], req_id)
                    ret_slots[position] = canonical_slot
                    break
                # The preceding owner failed.  Atomically become the next
                # owner, unless another request won that race first.
                with self._upload_in_flight_lock:
                    next_event = self._upload_in_flight.get(pid)
                    if next_event is None:
                        self._upload_in_flight[pid] = threading.Event()
                        own_pids.append(pid)
                        break
                    event = next_event

        not_find_idx = sorted(
            position for page_id, position in not_find_page_ids_map.items()
            if page_id not in known_missing_page_ids
        )
        upload_slots = [ret_slots[i] for i in not_find_idx]
        upload_page_ids = [page_ids[i] for i in not_find_idx]
        reserved_upload_slots = list(upload_slots)
        committed_upload_slots: List[int] = []

        def _finish_owned_uploads() -> None:
            if own_pids:
                with self._upload_in_flight_lock:
                    for pid in own_pids:
                        evt = self._upload_in_flight.pop(pid, None)
                        if evt is not None:
                            evt.set()

        def _rollback_upload_targets() -> None:
            # Roll back the complete call journal, not every slot carrying the
            # same req_id.  The request may have owned a canonical page before
            # entering this invocation; broad slot/free_all cleanup would drop
            # that pre-existing ownership.
            if acquisition_journal is not None:
                acquisition_journal.rollback()

        local_upload_storages = (
            self.storages[1:] if upload_page_ids else ()
        )

        def execute_local_upload(transfer_context=None):
            nonlocal upload_slots, upload_page_ids
            if transfer_context is not None:
                transfer_context.transition(TransferState.PLANNING)
            for storage in local_upload_storages:
                if transfer_context is not None:
                    transfer_context.transition(TransferState.COPYING)
                match_page_ids, callback_func = storage.match_and_upload(
                    upload_page_ids, upload_slots,
                    self.storages[0].paged_memory_list,
                    self._upload_stream,
                    l1_storage=l1_storage,
                    req_id=req_id,
                    acquisition_journal=acquisition_journal,
                    blocking=blocking,
                    timeout=remaining_timeout("transient tier upload"),
                )
                loading_task_id = None
                destination_locations = None
                if callback_func is not None:
                    if transfer_context is not None:
                        transfer_context.transition(TransferState.FENCING)
                    callback_func(self._upload_stream)
                    loading_task_id = getattr(
                        callback_func, "_omni_flow_loading_task_id", None)
                    destination_locations = getattr(
                        callback_func,
                        "_omni_flow_destination_locations", None)

                pid_to_slot = dict(zip(upload_page_ids, upload_slots))
                match_slots: List[int] = []
                matched_pids: List[int] = []
                for matched_pid in match_page_ids:
                    if matched_pid is None:
                        continue
                    slot_id = pid_to_slot.get(matched_pid)
                    if slot_id is None:
                        continue
                    match_slots.append(slot_id)
                    matched_pids.append(matched_pid)

                if match_slots:
                    if transfer_context is not None:
                        transfer_context.transition(TransferState.COMMITTING)
                    actual_slots = self.storages[0].commit_uploaded_slots(
                        match_slots, matched_pids, cur_time, req_id=req_id,
                        valid_locations=destination_locations,
                        loading_task_id=loading_task_id,
                        acquisition_journal=acquisition_journal)
                    committed_upload_slots.extend(actual_slots)
                    for matched_pid, actual_slot in zip(
                            matched_pids, actual_slots):
                        position = not_find_page_ids_map.pop(matched_pid, None)
                        if position is not None:
                            ret_slots[position] = actual_slot

                not_find_idx = sorted(
                    position
                    for page_id, position in not_find_page_ids_map.items()
                    if page_id not in known_missing_page_ids
                )
                upload_slots    = [ret_slots[i] for i in not_find_idx]
                upload_page_ids = [page_ids[i]  for i in not_find_idx]
            if transfer_context is not None:
                transfer_context.transition(TransferState.COMMITTED)

        if local_upload_storages:
            scheduler = getattr(self, "_transfer_scheduler", None)
            try:
                if upload_context is not None:
                    # The whole logical request already owns the upload lane.
                    # Re-submitting the physical phase to that same single-
                    # worker lane would self-deadlock.  Slots are first
                    # reserved inside this admitted execution path, so direct
                    # execution preserves the queue ownership contract.
                    execute_local_upload(upload_context)
                elif scheduler is None:
                    # Compatibility for minimal unit-test managers.
                    upload_gate = getattr(self, "_upload_admission_lock", None)
                    if upload_gate is None:
                        upload_gate = self._upload_admission_lock = threading.Lock()
                    if blocking:
                        budget = remaining_timeout("upload admission")
                        acquired = (
                            upload_gate.acquire() if budget is None else
                            upload_gate.acquire(timeout=max(0.0, budget))
                        )
                    else:
                        acquired = upload_gate.acquire(blocking=False)
                    if not acquired:
                        raise TimeoutError(
                            f"Timeout waiting for {self.name} upload admission"
                        )
                    try:
                        execute_local_upload()
                    finally:
                        upload_gate.release()
                else:
                    reason = (
                        transfer_reason
                        if isinstance(transfer_reason, TransferReason)
                        else TransferReason(transfer_reason)
                    )
                    upload_task = TransferTask(
                        key=TransferKey(
                            page_id=(tuple(upload_page_ids), uuid.uuid4().hex),
                            src_tier="lower",
                            dst_tier="l1",
                            resource_lane=f"{self.name}:upload",
                            namespace="global-params",
                            name=self.name,
                        ),
                        kind=TransferKind.UPLOAD,
                        reason=reason,
                        execute=execute_local_upload,
                        deadline=transaction_deadline,
                        deduplicate=False,
                        queue_if_busy=blocking,
                        metadata={"page_ids": tuple(upload_page_ids)},
                    )
                    try:
                        upload_future = scheduler.submit(upload_task)
                    except TransferAdmissionBusy as exc:
                        raise RuntimeError(
                            f"{self.name} upload transaction is busy"
                        ) from exc
                    try:
                        upload_wait_budget = (
                            max(0.0, transaction_deadline - time.monotonic())
                            if transaction_deadline is not None else None
                        )
                        upload_future.result(
                            timeout=upload_wait_budget if blocking else None)
                    except (TimeoutError, TransferDeadlineExceeded) as exc:
                        cancelled = upload_future.cancel()
                        late_error = None
                        if not cancelled and upload_future.running():
                            try:
                                upload_future.drain()
                            except BaseException as running_exc:
                                late_error = running_exc
                        if (late_error is not None
                                and not isinstance(late_error, TimeoutError)):
                            raise late_error from exc
                        raise TimeoutError(
                            f"Timeout waiting for {self.name} upload completion"
                        ) from (late_error or exc)
            except BaseException:
                _finish_owned_uploads()
                _rollback_upload_targets()
                raise

        # ── Optionally query remote meta-server ──
        if self.meta_server_get_fn is not None and upload_page_ids:
            remote_loading_task_id = uuid.uuid4().hex
            try:
                # Build and validate every local destination view before a
                # loading lease is installed. A local schema/map failure has
                # issued no RPC and must roll back normally, not quarantine a
                # reusable L1 slot forever.
                remote_schema = l1_storage.snapshot_layout_schema()
                remote_tensor_map = PagedMemory.gen_page_memory_map(
                    list(remote_schema.paged_memories),
                    upload_slots,
                    sub_names_list=None,
                )
                remote_paged_memory_info = [
                    (memory.layout_meta.sub_names_list,
                     memory.layout_meta.slice_names_list)
                    for memory in remote_schema.paged_memories
                ]
                remote_layout_id = remote_schema.group_layout_id
            except BaseException:
                _finish_owned_uploads()
                _rollback_upload_targets()
                raise
            remote_callback = None
            remote_write_may_be_in_flight = False
            try:
                # meta_server_get_fn eagerly starts remote writes before
                # returning its completion callback. Install the destination
                # lease first so cancellation/free cannot recycle these slots
                # under an RDMA write. Reservation belongs inside this try:
                # validation can fail before any RPC and must still close the
                # per-page presence markers and the call journal.
                l1_storage.reserve_upload_targets(
                    upload_slots, req_id, remote_loading_task_id,
                    acquisition_journal=acquisition_journal)
                # The callback may launch requests eagerly and then raise
                # before returning a completion handle. From this point an
                # exception cannot prove that destination DMA has stopped.
                remote_write_may_be_in_flight = True
                match_page_ids, remote_callback = self.meta_server_get_fn(
                    upload_page_ids, upload_slots, self.name,
                    remote_paged_memory_info,
                    # A slot is published as a complete immutable page, so the
                    # cache fill map always contains every PagedMemory field.
                    remote_tensor_map,
                    layout_ids=[remote_layout_id],
                    sub_names_list=None,
                    transfer_reason=transfer_reason,
                )
                if remote_callback is not None:
                    remote_callback(self._upload_stream)
            except BaseException as exc:
                # The callback did not establish a definite completion state.
                # A timed-out peer may still be writing, so retain the loading
                # lease as a quarantine after compute-ref rollback.
                for slot_id in upload_slots:
                    if (remote_write_may_be_in_flight
                            and acquisition_journal is not None):
                        acquisition_journal.quarantine_io_marker(
                            l1_storage, slot_id, "loading",
                            remote_loading_task_id)
                _finish_owned_uploads()
                _rollback_upload_targets()
                if remote_write_may_be_in_flight:
                    raise _RemoteUploadCompletionUnknownError(
                        str(exc) or
                        "remote upload may still be writing destination slots"
                    ) from exc
                raise

            pid_to_slot = dict(zip(upload_page_ids, upload_slots))
            match_slots = []
            matched_pids = []
            unknown_page_ids = set(getattr(
                remote_callback, "_omni_flow_unknown_page_ids", set()))
            for unknown_page_id in unknown_page_ids:
                unknown_slot = pid_to_slot.get(unknown_page_id)
                if (unknown_slot is not None
                        and acquisition_journal is not None):
                    acquisition_journal.quarantine_io_marker(
                        l1_storage, unknown_slot, "loading",
                        remote_loading_task_id)
            for matched_pid in match_page_ids:
                if (matched_pid is None
                        or matched_pid in unknown_page_ids):
                    continue
                slot_id = pid_to_slot.get(matched_pid)
                if slot_id is None:
                    continue
                match_slots.append(slot_id)
                matched_pids.append(matched_pid)

            if match_slots:
                try:
                    actual_slots = self.storages[0].commit_uploaded_slots(
                        match_slots, matched_pids, cur_time, req_id=req_id,
                        valid_locations=set(remote_schema.valid_locations),
                        loading_task_id=remote_loading_task_id,
                        acquisition_journal=acquisition_journal,
                        expected_layout_schema_epoch=remote_schema.epoch)
                    committed_upload_slots.extend(actual_slots)
                    for matched_pid, actual_slot in zip(
                            matched_pids, actual_slots):
                        position = not_find_page_ids_map.pop(
                            matched_pid, None)
                        if position is not None:
                            ret_slots[position] = actual_slot
                except _LayoutSchemaChangedError as exc:
                    # The RPC completed, but its destination map belongs to an
                    # older schema. Nothing may be bound or advertised as a
                    # full page; keep the request on the ordinary miss path.
                    logger.warning(
                        f"[{self.name}] remote page schema changed before "
                        f"commit; treating pages={matched_pids} as misses: {exc}"
                    )
                    match_slots = []
                    matched_pids = []
                except BaseException:
                    _finish_owned_uploads()
                    _rollback_upload_targets()
                    raise

                # 远端拉取成功的 page 已物理落到本地 L1，把本节点登记为这些 page
                # 的 provider，让后续别的节点也能从这里拉到。不传 session_id —
                # session 元数据由原 publisher 维护，避免拉取者引入不一致。
                if matched_pids and self.meta_server_public_fn is not None:
                    try:
                        self.meta_server_public_fn(
                            param_name=self.name,
                            layout_id=remote_layout_id,
                            page_ids=matched_pids,
                        )
                    except Exception as exc:
                        logger.warning(
                            f"[{self.name}] publish-after-pull failed: {exc}"
                        )

            # Slots with no provider (or an explicit, definitely-complete
            # miss) were never written or have finished safely.  Release their
            # lease.  Unknown completions retain it and are quarantined above.
            matched_pid_set = set(matched_pids)
            known_miss_slots = [
                slot_id for page_id, slot_id in zip(
                    upload_page_ids, upload_slots)
                if (page_id not in matched_pid_set
                    and page_id not in unknown_page_ids)
            ]
            if known_miss_slots:
                l1_storage.release_upload_target_leases(
                    known_miss_slots, remote_loading_task_id)

            not_find_idx = sorted(
                position
                for page_id, position in not_find_page_ids_map.items()
                if page_id not in known_missing_page_ids
            )
            upload_slots    = [ret_slots[i] for i in not_find_idx]
            upload_page_ids = [page_ids[i]  for i in not_find_idx]

        # Presence remains visible until both local-tier and remote transfers
        # have either published the L1 mapping or definitively missed.
        _finish_owned_uploads()

        # ── Build final matched_page_ids / evict_slots ──
        matched_page_ids: List[int] = []
        for idx, page_id in enumerate(page_ids):
            if page_id in not_find_page_ids_map:
                break
            matched_page_ids.append(page_id)

        alloc_num_slots = ret_slots[-alloc_num:] if alloc_num > 0 else []
        suffix_slots = (
            ret_slots[len(matched_page_ids):-alloc_num]
            if alloc_num > 0
            else ret_slots[len(matched_page_ids):]
        )
        ret_slots = ret_slots[:len(matched_page_ids)]

        if suffix_slots:
            logger.warning(
                f"[{self.name}] prefix match stopped after "
                f"{len(matched_page_ids)} pages; reallocating "
                f"{len(suffix_slots)} suffix slots"
            )
            # Drop only this request's reference. Fresh miss slots have
            # page_id=None and are returned to free_slots once idle; cache hits
            # remain page-bound and keep all references held by other requests.
            self.storages[0].free_compute_refs(suffix_slots, req_id)
            replacement_slots, _ = self._offload_for_transaction(
                page_ids=[], alloc_num=len(suffix_slots),
                blocking=blocking,
                timeout=remaining_timeout("suffix replacement offload"),
                req_id=req_id,
                acquisition_journal=acquisition_journal,
                heartbeat_fn=heartbeat_fn,
            )
            alloc_num_slots.extend(replacement_slots)

        # Every logical upload owner (local lower tier, preload/demand join, or
        # remote pull) reaches one authoritative all-pages barrier.  Complete
        # missing physical replicas, fence them, then atomically revalidate the
        # canonical mapping and this request's lease.  Run before COW because a
        # writer is allowed to turn the last row into a private page_id=None
        # slot after this point.
        target_indices = self._resolve_device_indices(target_device_keys)
        if target_device_keys is None:
            target_indices = set(
                range(len(self.storages[0].paged_memory_list)))
        if matched_page_ids:
            canonical_slots = ret_slots[:len(matched_page_ids)]
            try:
                self._ensure_slots_resident(canonical_slots, target_indices)
            except PartialResidencyError:
                # ``match_and_evict`` intentionally returns the canonical L1
                # slot for a mapped page.  If that slot covers only part of a
                # TP layout, refresh the missing components in place so remote
                # metadata is queried again instead of allocating a conflicting
                # second canonical slot.
                self._refresh_partial_l1_pages(
                    matched_page_ids,
                    canonical_slots,
                    target_indices,
                    req_id=req_id,
                    transfer_reason=transfer_reason,
                    acquisition_journal=acquisition_journal,
                    expected_layout_schema_epoch=(
                        expected_layout_schema_epoch),
                )
                self._ensure_slots_resident(
                    canonical_slots, target_indices)
            self._validate_canonical_resident_pages(
                matched_page_ids,
                canonical_slots,
                req_id=req_id,
                required_locations=target_indices,
                expected_layout_schema_epoch=expected_layout_schema_epoch,
            )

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
                #     source 从 release_slot 的有效 residency 中选择。
                _valid_sources = self.storages[0].slot_valid_locations.get(
                    release_slot, set())
                if not _valid_sources:
                    raise RuntimeError(
                        f"COW source slot={release_slot} has no valid location")
                _copy_done, _cross_dev_done = self._groupwise_slot_copy(
                    src_slot=release_slot, dst_slot=copy_slot,
                    source_indices=set(_valid_sources),
                    target_indices=set(_valid_sources),
                )
                self.storages[0].slot_valid_locations[copy_slot] = set(
                    _valid_sources)

                _dataflow_logger.debug(
                    f"[COW][{self.name}] release_slot={release_slot} "
                    f"sources={sorted(_valid_sources)} "
                    f"-> copy_slot={copy_slot} "
                    f"copy_count={_copy_done} cross_dev={_cross_dev_done}"
                )
                copy_page_id = page_ids[-1]
                if copy_slot_keep_old_page_id:
                    # Move-on-read keeps the historical behavior: the copied
                    # slot becomes the canonical readable page, so retire the
                    # old mapping before rebinding it below.
                    self.storages[0].release_cow_orphan_slot(release_slot, req_id)
                    # 读场景（get_global_params / alloc_for_read）：copy_slot 承载的
                    # 就是"page_ids[-1] 的最新副本"，绑到旧 page_id 可以让并发读复用
                    # 该副本。compute_ref 同时建立，防止驱逐。
                    self.storages[0].occupy_slots_by_page_ids(
                        [copy_slot], [copy_page_id], cur_time, req_id=req_id,
                        valid_locations=set(_valid_sources),
                    )
                else:
                    # True copy-on-write for a writer: retain the immutable old
                    # page and its page_id mapping for all other requests. Drop
                    # only this request's compute ref from the source; the
                    # private copy remains unbound until new content is
                    # published (or is deduplicated against the old page).
                    self.storages[0].free_compute_refs(
                        [release_slot], req_id)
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
                                self.storages[0]._multi_lru.remove(_ref.page_id)
                                _ref.page_id = None
                            _ref.compute_ref_ids.add(req_id)
                            _ref.last_access_time = cur_time
                            self.storages[0].page_id_is_none_slots[copy_slot] = None
                    logger.debug(
                        f"[{self.name}] match_or_alloc: copy_slot={copy_slot} "
                        f"kept unbound (page_id=None) for write path, req_id={req_id}"
                    )
            else:
                # 未全匹配时不需要 COW 预留页；清除本请求引用，并在该空槽
                # 无其他引用或 I/O 时真正放回 free_slots。
                self.storages[0].free_compute_refs(
                    [alloc_num_slots[-1]], req_id)
                alloc_num_slots = alloc_num_slots[:-1]

        ret_slots.extend(alloc_num_slots)

        if last_page_need_copy and page_ids:
            alloc_num -= 1

        assert len(ret_slots) == len(page_ids) + alloc_num, (
            f"[{self.name}] slot count mismatch: "
            f"{len(ret_slots)} != {len(page_ids)} + {alloc_num}"
        )

        if return_tensor or return_alloc_info:
            return_indices = self._resolve_device_indices(target_device_keys)
            if target_device_keys is None:
                return_memories = self.storages[0].paged_memory_list
            else:
                return_memories = [
                    self.storages[0].paged_memory_list[i]
                    for i in sorted(return_indices)
                ]
            tensor_map = PagedMemory.gen_page_memory_map(
                return_memories, ret_slots,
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
        writer_device_keys: List[Union[str, int]] = None,
        retain_session_mapping: bool = True,
        publish_meta: bool = True,
        clear_page_ids: Optional[List[int]] = None,
        session_metadata=None,
        on_meta_published: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Publish immutable L1 page mappings."""

        meta_server_public_fn = None
        if publish_meta and self.meta_server_public_fn is not None:
            if retain_session_mapping:
                assert (session_id is not None
                        and prefix_len is not None
                        and end_len is not None)
            meta_server_public_fn = partial(
                self.meta_server_public_fn,
                session_id=(
                    session_id if retain_session_mapping else None),
                start_len=(
                    prefix_len if retain_session_mapping else None),
                end_len=end_len if retain_session_mapping else None,
                page_size=(
                    self.page_size if retain_session_mapping else None),
                clear_page_ids=clear_page_ids,
                session_metadata=session_metadata,
                _on_success=on_meta_published,
            )
        writer_indices = self._resolve_device_indices(writer_device_keys)
        if not writer_indices:
            raise ValueError(
                "publish requires at least one valid writer_device_keys entry"
            )
        return self.storages[0].publish(
            slot_ids, page_ids,
            meta_server_public_fn=meta_server_public_fn,
            writer_device_indices=writer_indices,
            dedup_copy_fn=lambda src_slot, dst_slot, sources, targets: (
                self._groupwise_slot_copy(
                    src_slot=src_slot,
                    dst_slot=dst_slot,
                    source_indices=sources,
                    target_indices=targets,
                )
            ),
        )

    def _resolve_device_index(
        self, hint: Optional[Union[str, int]]
    ) -> Optional[int]:
        """Resolve one location key to its first PagedMemory index."""
        if hint is None:
            return None
        matches = self._resolve_device_indices_for_key(hint)
        return min(matches) if matches else None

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

    def notify_capacity_waiters(self) -> None:
        """Wake allocation waits so a cooperative cancel is observed now."""

        for storage in self.storages:
            with storage._slot_available_cond:
                storage._slot_available_cond.notify_all()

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
                # 跳过 O(N) 扫描。不能在 generator-based contextmanager 的
                # finally 中 return：若 with body 正在抛异常，该 return 会让
                # contextlib 误判为异常已处理并将其静默吞掉。
                if self._was_req_id_released(req_id):
                    logger.debug(
                        f"[lease] req_id={req_id} fast-path skip (precise free done)"
                    )
                else:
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

        # Remote batch_copy currently writes directly into the receiver's L1
        # block layout.  A lower-tier provider stores universal-layout bytes and
        # cannot be copied raw into that address.  Serve only a complete L1
        # page; lower-only and partially resident TP/PD pages are cache misses
        # until the wire protocol carries physical codec + logical components.
        candidate_storages = self.storages[:1]
        if (not candidate_storages
                or candidate_storages[0].storage_level != "l1"):
            return ret_tensor_map, ret_level_storage_slot, task_id

        for storage in candidate_storages:
            source_schema = storage.snapshot_layout_schema()
            required_locations = set(source_schema.valid_locations)
            if not required_locations:
                continue
            compatible_page_ids = []
            for page_id in page_ids_set:
                expected_layout_ids = {
                    str(value)
                    for value in search_info[page_id].get(
                        "source_layout_ids", ())
                }
                # New two-phase descriptors bind the provider's semantic
                # layout identity into the admission token.  Registration rank
                # is only a physical lookup hint; it is safe solely while this
                # exact ordered group layout is still installed.  Empty IDs are
                # accepted for the legacy local test/compatibility entry point.
                if (expected_layout_ids
                        and expected_layout_ids
                        != {source_schema.group_layout_id}):
                    continue
                compatible_page_ids.append(page_id)
            if not compatible_page_ids:
                # Reject stale layout descriptors before touching residency.
                # Keep the empty LevelStorage lookup for compatibility with
                # instrumentation and lightweight storage implementations.
                storage.search_for_transfer(
                    [], task_id=task_id,
                    required_locations=required_locations,
                )
                continue
            # A same-node P/D deployment deliberately shares one MM.  Its L1
            # schema therefore contains both the prefill and decode physical
            # replicas, while a newly published page is resident only in the
            # writer's locations.  The wire rank names the receiver location;
            # it is not a valid way to select the writer replica.  Complete
            # each locally fillable page through the existing identity-aware
            # replica copy before exposing the combined tensor map.  This
            # preserves the strict "complete L1 provider" contract and never
            # reads an unresident/stale target buffer.
            identity_groups = storage.data_identity_groups()
            identity_group_for = {
                member: set(group)
                for group in identity_groups
                for member in group
            }
            fillable_slots: List[int] = []
            fillable_page_ids: List[int] = []
            with storage._lock:
                for page_id in compatible_page_ids:
                    slot_id = storage.page_id_to_slot.get(page_id)
                    ref = (storage.slot_refs.get(slot_id)
                           if slot_id is not None else None)
                    valid = (set(storage.slot_valid_locations.get(
                        slot_id, set())) if slot_id is not None else set())
                    canonical_ready = (
                        ref is not None
                        and ref.page_id == page_id
                        and not ref.loading_task_ids
                        and not ref.offloading_task_ids
                    )
                    locally_fillable = canonical_ready and all(
                        target in valid
                        or bool(identity_group_for.get(target, {target}) & valid)
                        for target in required_locations
                    )
                    if locally_fillable:
                        fillable_page_ids.append(page_id)
                        fillable_slots.append(slot_id)

            # Pin every selected canonical slot before copying missing local
            # replicas. The pin closes the lookup -> residency-copy eviction
            # race and remains held until search_for_transfer atomically adds
            # its uploading lease. Fully resident pages need the same pin for
            # that handoff gap.
            provider_pin_id = f"__provider_transfer__:{task_id}"
            search_page_ids = fillable_page_ids
            if fillable_slots:
                try:
                    pinned = self._ensure_slots_resident(
                        list(dict.fromkeys(fillable_slots)),
                        required_locations,
                        pin_req_id=provider_pin_id,
                    )
                    if not pinned:
                        search_page_ids = []
                except PartialResidencyError as exc:
                    # The page/schema changed before it could be pinned, or a
                    # target is not a compatible local replica. Treat the
                    # batch as a cache miss; no partial copy was exposed.
                    logger.debug(
                        "provider replica completion raced page residency: %s",
                        exc,
                    )
                    search_page_ids = []
            try:
                page_slot_map = storage.search_for_transfer(
                    search_page_ids, task_id=task_id,
                    required_locations=required_locations,
                )
            finally:
                if fillable_slots:
                    storage.free_compute_refs(
                        list(dict.fromkeys(fillable_slots)), provider_pin_id,
                    )
            if page_slot_map:
                ret_level_storage_slot[storage.storage_level] = list(
                    page_slot_map.values())
            try:
                for page_id, slot_id in page_slot_map.items():
                    if page_id not in search_info:
                        raise RuntimeError(
                            f"provider resolved unexpected page_id={page_id}"
                        )
                    # JSON 序列化把所有 tuple 退化成 list，归一化后再比较；同时也保护
                    # 调用方本地直接传 list 的情况。本地 ``key_slice`` 来自
                    # PagedMemory.gen_page_memory_map（始终是 tuple），归一化后等价。
                    sub_names_tuple = _normalize_seq_to_tuple(
                        search_info[page_id]["sub_names_tuple"]
                    )
                    sub_slice_tuple = _normalize_seq_to_tuple(
                        search_info[page_id]["sub_slice_tuple"]
                    )
                    # 每个 PagedMemory 使用自身的 sub-name 笛卡尔积；跨 LayoutMeta
                    # 的 union 只用于核验调用方描述，不能再次作为生成输入。
                    tensor_map = PagedMemory.gen_page_memory_map(
                        list(source_schema.paged_memories), [slot_id],
                        sub_names_list=None,
                    )
                    requested_keys = {
                        _normalize_seq_to_tuple(key)
                        for key in search_info[page_id].get("data_keys", [])
                    }
                    for (key_sub, key_slot, key_slice), tensor_list in tensor_map.items():
                        if sub_slice_tuple != key_slice:
                            raise RuntimeError(
                                "remote provider slice mismatch: "
                                f"{sub_slice_tuple} != {key_slice}"
                            )
                        if key_slot != slot_id:
                            raise RuntimeError(
                                f"remote provider slot mismatch: {key_slot} != {slot_id}"
                            )
                        if not tensor_list:
                            continue
                        # TP>=2 时按 rank 展开，与 sender wire key 对齐。
                        for rank, t in enumerate(tensor_list):
                            transfer_key = (key_sub, key_slice, rank)
                            if requested_keys and transfer_key not in requested_keys:
                                continue
                            ret_tensor_map[page_id][transfer_key] = t
                    page_ids_set.discard(page_id)
            except BaseException:
                # LevelStorage.search_for_transfer installed source uploading
                # markers before tensor-map/schema validation.  Resolve-time
                # failure is still pre-copy and must release those markers here;
                # the caller cannot do so because this method never returned the
                # task id/slot map.
                self.free_for_transfer(
                    ret_level_storage_slot, task_id=task_id)
                raise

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
