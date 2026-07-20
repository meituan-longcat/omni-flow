"""
Temp-buffer 内存池模块。

本模块包含两层：
1) ``TmpBufferMemoryPool`` —— 底层临时 buffer 池：预分配大块显存/内存，按 alloc/free
   管理子区域，GPU 走 IPC、CPU 走共享内存，跨进程凭 handle+offset+size 访问。
2) ``TmpBufferPoolMixin`` —— MemoryManager 的「临时 buffer」功能切片（mixin）：
   在底层池之上提供按 (role/instance/req/session) 维度的 tmp buffer 申请、引用、
   本地拷贝、output<-input 拷贝等高层逻辑，运行在 MemoryManager 实例上。

另含 ``get_device_key``：把设备标识统一归一化为 ``"cpu"`` / ``"device:<ordinal>"``，
为本模块及 memory_manager_client 共用（置于此处以打破 client<->pool 的循环导入）。
"""

import os
import torch
import torch.cuda
import bisect
import math
import threading
import traceback
from typing import Optional, Dict, Tuple, List, Any, Union
from dataclasses import dataclass
from collections import OrderedDict
from omni_flow.data_flow.ipc_meta import alloc_share_tensor, _get_share_file_name
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils.dataclass_dict_convet import dict_to_dataclass, dataclass_to_dict

from omni_flow.utils import logging
logger = logging.getLogger(__name__)
_dataflow_logger = logging.getLogger("omni_flow.dataflow.tmp_buffer_pool")


@dataclass
class AllocationInfo:
    """Information about an allocated memory block.

    ``offset`` is the **global** byte offset from the start of the pool's flat
    memory (i.e. from ``pool.buffer.view(-1)[0]``).  When the pool is split
    into multiple chunks of size ``chunk_size``:

        chunk_idx  = offset // chunk_size
        intra-chunk offset = offset %  chunk_size

    Callers never need to track ``chunk_idx`` themselves; ``offset`` alone is
    sufficient to index into ``buffer.view(-1)``.
    """
    tensor_name: str
    offset: int       # Global byte offset from the start of the pool
    size: int         # Size in bytes
    dtype: torch.dtype
    shape: Tuple[int, ...]  # Original tensor shape
    value: Any = None
    # LRU 缓存命中标记：当 allocate(cache_key=...) 命中已缓存块时置 True，
    # 复用已有内存、跳过数据写入。默认 False（普通分配或未命中）。
    cache_hit: bool = False
    # 关联的 LRU 缓存 key（若本块通过 cache_key 申请）。free() 归零时据此把块
    # 放入 LRU 缓冲池而非真正释放。None 表示普通块，正常释放。
    cache_key: Optional[str] = None
    # LRU 缓存块附带的不透明辅助元数据（轻量级 side 信息，如 spatial shapes 的
    # JSON 串）。发布缓存块（publish(aux=...)）时随块存入，命中时随
    # AllocationInfo 一并返回，供调用方重建附属输出。池层视其为不透明值。
    aux: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclass_to_dict(self, recursive=True)

    @classmethod
    def from_json(cls, json_data: Dict[str, Any]):
        return dict_to_dataclass(json_data, cls)


class MemoryFragmentManager:
    """Manages memory fragmentation and coalescing for one address region.

    Offsets are always **chunk-local** (starting from 0).  The caller
    (``TmpBufferMemoryPool``) is responsible for converting between chunk-local
    and global offsets by adding / subtracting ``chunk_idx * chunk_size``.

    Implementation notes
    --------------------
    The free list is kept **sorted by offset at all times** using binary search
    (``bisect`` module), so that both ``allocate`` and ``free`` run in
    O(log N) time rather than the previous O(N log N) caused by a full sort
    on every ``free`` call.

    Internal representation
    -----------------------
    ``_free_offsets``  – sorted list of chunk-local start offsets of free blocks.
    ``_free_sizes``    – parallel list of block sizes.
    ``_total_free``    – running sum of all free bytes (O(1) query).
    ``_max_free``      – running maximum of free block sizes (lazy update).
    """

    def __init__(self, total_size: int):
        self.total_size = total_size
        self._free_offsets: List[int] = [0]
        self._free_sizes: List[int] = [total_size]
        self._total_free: int = total_size
        self._max_free: int = total_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def allocate(self, size: int, alignment: int = 1, base_offset: int = 0) -> Optional[int]:
        """Allocate *size* bytes with *alignment* constraint; return the chunk-local start offset or ``None``.

        Args:
            size: Number of bytes to allocate.
            alignment: Required alignment for the returned offset (must be power of 2).
                      Default is 1 (no alignment constraint).
            base_offset: Global byte offset of this region's start (i.e.
                      ``chunk_idx * chunk_size``). Alignment is enforced on the
                      **global** address ``base_offset + returned_offset`` so that
                      the caller's global offset is correctly aligned even when
                      ``base_offset`` itself is not a multiple of ``alignment``.

        Returns:
            Chunk-local start offset such that ``base_offset + offset`` satisfies
            the alignment, or ``None`` if no suitable block exists.

        Complexity:
            O(N) best-fit scan over the free list (N = number of free blocks).
            The class-level note about O(log N) applies only to ``free``.

        Note:
            When the chosen block's (global) start is not aligned, the leading
            ``padding`` bytes stay in the free list: the chosen free block is
            split in place into the padding remainder and the trailing remainder.
            ``_total_free`` decreases by exactly ``size``.
        """
        if size > self._total_free:
            return None

        # Find the smallest free block that can fit size with alignment constraint.
        best_i = -1
        best_aligned_offset = -1
        best_waste = float('inf')  # track alignment waste (padding + leftover)

        for i, (offset, blk_size) in enumerate(zip(self._free_offsets, self._free_sizes)):
            aligned_global = (offset + base_offset + alignment - 1) // alignment * alignment
            aligned_offset = aligned_global - base_offset
            padding = aligned_offset - offset
            usable_size = blk_size - padding

            if usable_size >= size:
                # Prefer blocks that minimize waste (padding + leftover).
                waste = padding + (usable_size - size)
                if waste < best_waste:
                    best_i = i
                    best_aligned_offset = aligned_offset
                    best_waste = waste
                    if waste == 0:  # perfect fit – can't do better
                        break

        if best_i == -1:
            return None

        block_offset = self._free_offsets[best_i]
        block_size = self._free_sizes[best_i]
        aligned_offset = best_aligned_offset
        padding = aligned_offset - block_offset
        trailing = block_size - padding - size  # leftover after the alloc

        # Split the chosen block in place. Because the free list is always kept
        # coalesced, the padding bytes cannot merge with the left neighbour
        # (otherwise that neighbour + this block would already be one block),
        # so we can rewrite entries directly.
        if padding == 0 and trailing == 0:
            # Entire block consumed.
            del self._free_offsets[best_i]
            del self._free_sizes[best_i]
        elif padding == 0:
            # Shrink from the front.
            self._free_offsets[best_i] = aligned_offset + size
            self._free_sizes[best_i] = trailing
        elif trailing == 0:
            # Shrink from the back.
            self._free_sizes[best_i] = padding
        else:
            # Split: current slot becomes the padding block; insert trailing after.
            self._free_sizes[best_i] = padding
            self._free_offsets.insert(best_i + 1, aligned_offset + size)
            self._free_sizes.insert(best_i + 1, trailing)

        self._total_free -= size
        # _max_free is a lazy upper bound. If we just consumed (or shrank) what
        # might have been the largest block, recompute from scratch — otherwise
        # leave it alone (still a valid upper bound).
        if block_size >= self._max_free:
            self._max_free = max(self._free_sizes) if self._free_sizes else 0

        return aligned_offset   # chunk-local aligned offset

    def free(self, offset: int, size: int) -> None:
        """Free a block (identified by its chunk-local offset) and coalesce.

        Complexity: O(log N) binary search + O(1) neighbour coalescing.
        """
        # Fix Bug #3: 防止 double-free 破坏自由链表。
        # 若 offset 已存在于空闲链表中（即已被释放），则直接跳过。
        pos = bisect.bisect_left(self._free_offsets, offset)
        if pos < len(self._free_offsets) and self._free_offsets[pos] == offset:
            logger.warning(
                f"MemoryFragmentManager.free: double-free detected at offset={offset}, "
                f"size={size}. Skipping to prevent free-list corruption."
            )
            return

        merge_right = (
            pos < len(self._free_offsets)
            and self._free_offsets[pos] == offset + size
        )
        merge_left = (
            pos > 0
            and self._free_offsets[pos - 1] + self._free_sizes[pos - 1] == offset
        )

        if merge_left and merge_right:
            new_size = self._free_sizes[pos - 1] + size + self._free_sizes[pos]
            self._free_sizes[pos - 1] = new_size
            del self._free_offsets[pos]
            del self._free_sizes[pos]
        elif merge_left:
            new_size = self._free_sizes[pos - 1] + size
            self._free_sizes[pos - 1] = new_size
        elif merge_right:
            self._free_offsets[pos] = offset
            new_size = size + self._free_sizes[pos]
            self._free_sizes[pos] = new_size
        else:
            self._free_offsets.insert(pos, offset)
            self._free_sizes.insert(pos, size)
            new_size = size

        self._total_free += size
        if new_size > self._max_free:
            self._max_free = new_size

    def get_available_size(self) -> int:
        """Return total free bytes (O(1))."""
        return self._total_free

    def get_max_free_block_size(self) -> int:
        """Return the largest contiguous free block size (O(1))."""
        return self._max_free if self._free_sizes else 0

    def get_fragmentation_ratio(self) -> float:
        """Return fragmentation ratio: 0 = contiguous, 1 = fully fragmented.

        Returns:
            0.0 — 无可用内存（无碎片问题）或内存完全连续。
            (0, 1] — 碎片化程度，1 表示完全碎片化（每块仅 1 字节）。

        Fix Bug #2: 原来的 `if not self._free_sizes: return 1.0` 是死代码
        （_total_free > 0 时 _free_sizes 不可能为空），且语义错误（应为不可能状态）。
        现在移除该死分支，保持逻辑清晰。
        """
        if self._total_free == 0:
            return 0.0
        return 1.0 - (self._max_free / self._total_free)

    @property
    def max_free_block_size(self) -> int:
        return self.get_max_free_block_size()

    @property
    def free_list(self) -> List[Tuple[int, int]]:
        """Read-only view as list of (chunk_local_offset, size) tuples."""
        return list(zip(self._free_offsets, self._free_sizes))


def get_tensor_from_buffer(
    buffer_tensor: torch.Tensor,
    alloc_info: AllocationInfo,
) -> torch.Tensor:
    """Extract a tensor slice from the pool buffer (zero-copy).

    ``buffer_tensor`` is the pool's **2-D** ``uint8`` buffer
    (``pool.buffer``).  ``alloc_info.offset`` is the **global** byte offset
    from ``buffer.view(-1)[0]``, so this function simply does::

        buffer.view(-1)[offset : offset + size]

    and re-interprets the bytes as the requested dtype/shape.

    Args:
        buffer_tensor: The pool's 2-D ``uint8`` buffer (``pool.buffer``), or
                       any tensor whose flat byte layout matches the pool.
        alloc_info:    AllocationInfo with global offset, size, dtype, shape.
    Returns:
        Zero-copy ``torch.Tensor`` view into the buffer.
    """
    if alloc_info.dtype.itemsize == 0:
        raise ValueError(f"Invalid dtype {alloc_info.dtype}")

    start_offset = alloc_info.offset
    byte_slice = buffer_tensor.view(-1)[start_offset : start_offset + alloc_info.size]

    num_elements = alloc_info.size // alloc_info.dtype.itemsize
    tensor_view = byte_slice.view(alloc_info.dtype)[:num_elements]

    if alloc_info.shape and alloc_info.shape != (num_elements,):
        tensor_view = tensor_view.reshape(alloc_info.shape)

    return tensor_view


class TmpBufferMemoryPool:
    """Unified memory pool for both CPU and GPU with optional multi-chunk support.

    Layout
    ------
    ``self.buffer`` is always a **2-D** ``uint8`` tensor of shape
    ``[num_chunks, chunk_size]``.  Its flat view (``buffer.view(-1)``) covers
    the entire pool linearly.

    Each ``MemoryFragmentManager`` in ``self.fragment_managers`` manages a
    non-overlapping sub-range of this flat address space:

        fragment_managers[i] covers [i*chunk_size, i*chunk_size + chunk_usable_i)

    All offsets (``MemoryFragmentManager`` internals *and* ``AllocationInfo.offset``)
    are **global** – they index directly into ``buffer.view(-1)``.  No
    ``chunk_idx`` field is needed; callers derive it as::

        chunk_idx        = alloc_info.offset // pool._chunk_size
        intra_chunk_off  = alloc_info.offset %  pool._chunk_size

    ``allocate()`` picks the chunk with the **largest contiguous free block**
    that can satisfy the request, and returns a global offset.

    Single-chunk mode (``max_chunk_size_bytes=None``)
    --------------------------------------------------
    Identical to the original behaviour.  ``self.buffer`` has shape
    ``[1, total_size_bytes]``, ``self.fragment_managers`` has one element,
    and the legacy aliases ``self.fragment_manager``, ``self.buffer_name``,
    ``self.buffer_id`` all work unchanged.
    """

    def __init__(
        self,
        name: str,
        total_size_bytes: int,
        device: Union[str, int] = "cpu",
        max_chunk_size_bytes: Optional[int] = None,
        shm_name: Optional[str] = None,
    ):
        """
        Args:
            name:                  Pool name（逻辑名）。同时作为 ``AllocationInfo.tensor_name``
                                   和 ``local_mem_pool_dict`` 的 key，必须与设备名保持一致。
            total_size_bytes:      Total bytes to manage across all chunks.
            device:                ``"cpu"``, a ``torch.device``, or GPU index.
            max_chunk_size_bytes:  Maximum bytes per chunk.  ``None`` → single
                                   chunk (legacy behaviour).
            shm_name:              共享内存文件名前缀（可选）。若提供，使用此名称生成 shm 文件，
                                   实现多实例隔离；若不提供，默认与 ``name`` 相同（向后兼容）。
        """
        self.name = name
        self.total_size_bytes = total_size_bytes
        self._lock = threading.Lock()
        self.device = device

        # ------------------------------------------------------------------ #
        # Chunk layout                                                        #
        # ------------------------------------------------------------------ #
        if max_chunk_size_bytes is None or max_chunk_size_bytes <= 0:
            chunk_size = total_size_bytes
            num_chunks = 1
        else:
            chunk_size = min(max_chunk_size_bytes, total_size_bytes)
            num_chunks = math.ceil(total_size_bytes / chunk_size)
        
        self._num_chunks: int = num_chunks
        self._chunk_size: int = chunk_size   # row width of self.buffer

        # Usable bytes per chunk (last chunk may be smaller than chunk_size)
        self._chunk_usable: List[int] = [
            min(chunk_size, total_size_bytes - i * chunk_size)
            for i in range(num_chunks)
        ]

        # ------------------------------------------------------------------ #
        # 2-D buffer: shape = [num_chunks, chunk_size]                        #
        # Flat view (buffer.view(-1)) is the global address space.            #
        # ------------------------------------------------------------------ #
        # shm_name 用于 shm 文件命名（多实例时使唯一），self.name 保持设备名不变。
        _effective_shm_name = shm_name if shm_name is not None else name
        self.buffer_name = f"tmp_buffer_{_effective_shm_name}"
        self.buffer: torch.Tensor = alloc_share_tensor(
            self.buffer_name,
            num_chunks * chunk_size,
            torch.uint8,
            self.device,
        )

        self.buffer_id = f"{self.device}_{id(self.buffer)}"

        # ------------------------------------------------------------------ #
        # One MemoryFragmentManager per chunk.                                #
        # Each manager tracks chunk-local offsets (starting from 0).         #
        # TmpBufferMemoryPool converts to/from global offsets externally.     #
        # ------------------------------------------------------------------ #
        self.fragment_managers: List[MemoryFragmentManager] = [
            MemoryFragmentManager(total_size=self._chunk_usable[i])
            for i in range(num_chunks)
        ]

        # Legacy single-manager alias
        self.fragment_manager: MemoryFragmentManager = self.fragment_managers[0]

        # ------------------------------------------------------------------ #
        # 引用计数：key = global_offset(int)，value = ref_count(int)           #
        # 只有当引用计数归零时，free() 才真正将内存归还给 MemoryFragmentManager。  #
        # ------------------------------------------------------------------ #
        self._ref_counts: Dict[int, int] = {}

        # ------------------------------------------------------------------ #
        # 分配大小表：key = global_offset(int)，value = size(bytes)            #
        # 用于 find_alloc_by_ptr：当 source_ptr 落在某块内部（slice），         #
        # 需要反查到整块的起始 global_offset 才能在 _ref_counts 里找到 key。   #
        # ------------------------------------------------------------------ #
        self._alloc_sizes: Dict[int, int] = {}

        # 有序 offset 列表，用于 find_alloc_by_ptr 的 O(log N) 反查。
        # _alloc_sizes 与 _sorted_offsets 是配对数据结构，allocate/free 必须
        # 同步更新两者；其内容始终对应（同一把 self._lock 保护）。
        self._sorted_offsets: List[int] = []

        # ------------------------------------------------------------------ #
        # LRU 缓存（引用计数式）：key = cache_key(str)，value = AllocationInfo      #
        #                                                                      #
        # 语义（与旧"活跃↔缓存互斥"模型不同）：                                     #
        #   * 一个块自 publish() 起进入 _lru_cache，直到被驱逐才离开；其间引用计数    #
        #     (_ref_counts) 可 >0（发布者/借用者持有）也可 ==0（空闲可驱逐）。        #
        #   * allocate(cache_key=K) 命中：不弹出，引用计数 +1（add_ref 语义），        #
        #     move_to_end 标记最近使用，多个请求可并发借用同一只读缓存块。            #
        #   * publish(alloc_info, aux)：把刚写好的活跃块登记进 _lru_cache，立即可被    #
        #     后续同 key 命中复用（块仍被发布者持有，ref>=1，不会被误驱逐）。          #
        #   * free() 引用归零：若该块的 offset 仍是 _lru_cache 中某 entry 的 offset，
        #     则保留内存与缓存项（空闲可复用）；否则（被同 key 新块取代/普通块）真正释放。
        #   * OOM 驱逐：按最久未用顺序，仅驱逐 ref==0 的空闲缓存块，跳过在用块。       #
        #                                                                      #
        # 「这块是不是当前缓存项」是**块身份(offset)的属性**，不是某个句柄的属性：同一
        # 块可有多个句柄(发布者的带 cache_key；零拷贝下游经 _resolve_src_alloc_info 按
        # 指针反查重建的 ref_alloc_info 不带 cache_key)。故 free() 的保留判定**不能**读
        # 句柄上的 alloc_info.cache_key（cache-less 句柄会误判为普通块→真正释放→区域被
        # 普通分配复用并原地覆写→下次同 key 命中拿到脏数据）。判定以 _lru_cache 为唯一
        # 真相源：直接扫描其 value 找 offset 匹配（O(N)，N=缓存条目数，本流水线仅数项，
        # 可忽略）。不另建 offset->key 反向表——避免双份记账的 desync 风险。
        # ------------------------------------------------------------------ #
        self._lru_cache: "OrderedDict[str, AllocationInfo]" = OrderedDict()

        logger.info(
            f"[{name}] Allocated memory pool: "
            f"{total_size_bytes / (1024**3):.3f} GB on {device}, "
            f"{num_chunks} chunk(s) × {chunk_size / (1024**3):.3f} GB"
        )

    # ---------------------------------------------------------------------- #
    # Public API                                                              #
    # ---------------------------------------------------------------------- #

    def allocate(
        self,
        dtype: torch.dtype,
        shape: Tuple[int, ...],
        cache_key: Optional[str] = None,
        query_only: bool = False,
    ) -> Optional[AllocationInfo]:
        """Allocate memory from the pool.

        Selects the chunk with the largest contiguous free block that can fit
        the request, then returns an ``AllocationInfo`` whose ``offset`` is the
        **global** byte offset into ``buffer.view(-1)``.

        The allocated offset is aligned to ``dtype.itemsize`` bytes to ensure
        that ``byte_slice.view(dtype)`` in ``get_tensor_from_buffer`` works
        correctly (PyTorch requires the storage offset to be divisible by the
        element size for view operations).

        LRU 缓存（``cache_key``）
        -----------------------
        当传入 ``cache_key`` 时：

        * **命中**（key 已在 ``_lru_cache``）：直接复用已缓存块，把它从缓存移回
          活跃状态（引用计数 +1），返回 ``cache_hit=True`` 的 ``AllocationInfo``。
          调用方据此跳过重复计算/数据写入。返回的 dtype/shape/size 来自缓存块。
        * **未命中**：正常分配，并把 ``cache_key`` 记到该块上。该块在 ``free()``
          引用计数归零时会被放入 LRU 缓冲池而非真正释放（见 ``free``）。

        当 buffer 空间不足时，会先从 LRU 缓冲池按最久未使用顺序驱逐已缓存块，
        归还其内存后重试，直到满足请求或缓存清空才抛出 OOM。

        ``query_only``
        --------------
        * ``query_only=True``：只查 LRU，不分配。命中则借用缓存块（引用计数 +1，
          块**仍留在** ``_lru_cache`` 供他人复用）并返回 ``cache_hit=True`` 的
          ``AllocationInfo``（含缓存块的 shape/dtype/aux）；未命中返回 ``None``
          （不分配、不消耗空间）。用于"先探命中、未命中再 forward 后 publish"的
          两步流程——未命中时调用方尚不知输出 shape，故不能让探测调用分配出错误
          大小的块。``dtype``/``shape`` 在该模式下被忽略。

        发布缓存块走独立的 ``publish()`` 接口（把活跃块立即登记进 ``_lru_cache``），
        而非在 ``allocate`` 的 miss 路径上 tag。

        Returns:
            ``AllocationInfo`` with a global ``offset``；命中缓存时 ``cache_hit=True``。
            ``query_only=True`` 且未命中时返回 ``None``。
        """
        # ── query_only：只读探测 LRU，未命中不分配（两步发布流程的第一步）。──────
        # 注意：此模式下 dtype/shape 可为 None（调用方尚不知输出形状），不可触碰。
        if query_only:
            with self._lock:
                if cache_key is not None and cache_key in self._lru_cache:
                    return self._lru_borrow_locked(cache_key)
                return None

        # Fix Bug #6: 原来 `if shape else 0` 对 shape=()（空元组/scalar）会错误地
        # 判断为 falsy（Python 中 bool(()) == False），导致 num_elements=0，size=0。
        # 正确判断：shape is None 才跳过计算；shape=() 是合法的 scalar 形状，
        # math.prod(()) = 1，应分配 1 个元素。
        num_elements = math.prod(shape) if shape is not None else 0
        element_size = dtype.itemsize
        size = num_elements * element_size

        # ── 容量校验：请求超过整个池的总容量，永远无法满足（即便驱逐所有 LRU）。──
        # 直接 raise，避免在 _allocate_block_locked 的「驱逐→重试」循环里空转/挂死，
        # 并给出可定位的错误信息。
        if size > self.total_size_bytes:
            raise MemoryError(
                f"[tmp_buffer:{self.name}] requested {size} bytes "
                f"(shape={shape} dtype={dtype}) exceeds pool total capacity "
                f"{self.total_size_bytes} bytes; input too large to allocate"
            )
        # Fix Bug #3: 空张量（0 字节）走旁路，不进入 fragment manager 与 bookkeeping。
        # fragment.allocate(0) 不消耗空间、会把相同 offset 重复返回，导致多个 0 字节
        # 分配互相别名（_ref_counts 覆盖、_sorted_offsets 重复项）。这里直接返回一个
        # offset=0 的 AllocationInfo：get_tensor_from_buffer 产出正确的零长视图，
        # 而 free()/add_ref() 对 size==0 做 no-op，不会触及真正登记在 offset=0 的块。
        if size == 0:
            return AllocationInfo(
                tensor_name=self.name,
                offset=0,
                size=0,
                dtype=dtype,
                shape=shape,
                cache_key=cache_key,
            )
        # 对齐要求：偏移量必须是 element_size 的倍数，否则 byte_slice.view(dtype) 会失败
        alignment = element_size

        with self._lock:
            # ── LRU 缓存命中：借用已缓存块，跳过物理分配（块仍留在缓存）──────────
            if cache_key is not None and cache_key in self._lru_cache:
                return self._lru_borrow_locked(cache_key)

            # ── 未命中：正常分配（OOM 时先驱逐 LRU 再重试）────────────────────────
            global_offset, best_chunk, intra_offset = self._allocate_block_locked(
                size, alignment
            )

            alloc_info = AllocationInfo(
                tensor_name=self.name,
                offset=global_offset,
                size=size,
                dtype=dtype,
                shape=shape,
                cache_key=cache_key,
            )

            logger.debug(
                f"[{self.name}] allocated {size}B at global_offset={global_offset} "
                f"(chunk={best_chunk}, intra={intra_offset}), "
                f"chunk_avail={self.fragment_managers[best_chunk].get_available_size()}"
            )

            # 初始引用计数为 1（allocate 时持有）；记录分配大小供 find_alloc_by_ptr 使用
            self._ref_counts[global_offset] = 1
            self._alloc_sizes[global_offset] = size
            # 保持 _sorted_offsets 与 _alloc_sizes 同步：使用 bisect.insort 保证有序，
            # 为 find_alloc_by_ptr 提供 O(log N) 反查能力。
            bisect.insort(self._sorted_offsets, global_offset)
            # cache_key 仅记在返回的 AllocationInfo 上（供 free 识别）。真正登记进
            # _lru_cache 由独立的 publish() 完成；未 publish 的 cache_key 块在 free
            # 时按普通块释放（_lru_cache 中无此 key）。
            return alloc_info

    def _lru_borrow_locked(self, cache_key: str) -> AllocationInfo:
        """借用一个已在 ``_lru_cache`` 中的缓存块（引用计数 +1，不弹出）。

        必须在持 ``self._lock`` 的情况下调用。引用计数式 LRU 的核心：命中**不**把
        块移出缓存，而是增加引用计数（多个请求可并发借用同一只读缓存块），并
        ``move_to_end`` 刷新最近使用。返回一份 ``cache_hit=True`` 的 ``AllocationInfo``
        副本（携带缓存块的 shape/dtype/aux）。
        """
        cached = self._lru_cache[cache_key]
        self._lru_cache.move_to_end(cache_key)
        self._ref_counts[cached.offset] = self._ref_counts.get(cached.offset, 0) + 1
        logger.debug(
            f"[{self.name}] LRU borrow key={cache_key!r} offset={cached.offset} "
            f"size={cached.size} ref={self._ref_counts[cached.offset]}"
        )
        return AllocationInfo(
            tensor_name=cached.tensor_name,
            offset=cached.offset,
            size=cached.size,
            dtype=cached.dtype,
            shape=cached.shape,
            cache_hit=True,
            cache_key=cache_key,
            aux=cached.aux,
        )

    def publish(self, alloc_info: AllocationInfo, aux: Any = None) -> None:
        """把一个**活跃**块立即登记进 ``_lru_cache``，使其可被后续同 key 命中复用。

        两步发布流程的第二步：调用方先用普通 ``allocate`` 拿到块、写入 forward 结果，
        再调用 ``publish`` 把它登记进缓存。块此刻仍被发布者持有（``ref>=1``），故
        登记后即便 OOM 也不会被驱逐（驱逐只挑 ``ref==0`` 的空闲块）；发布者后续
        ``free`` 引用归零时，该块作为其 key 的当前缓存项被保留（空闲可复用）。

        ``cache_key`` 取自 ``alloc_info.cache_key``（必须已设置）；``aux`` 一体化存进
        缓存项的 ``AllocationInfo.aux``，命中时随之回传。

        同 key 冲突：若 ``_lru_cache`` 已有该 key 但指向**另一块**——
          * 旧块空闲（``ref==0``）：真正释放旧块内存后再登记新块（避免泄漏）；
          * 旧块仍在用（``ref>0``）：仅从缓存摘除旧条目（其持有者 free 归零时按
            非当前缓存项真正释放），再登记新块。
        """
        cache_key = alloc_info.cache_key
        if cache_key is None:
            raise ValueError("publish requires alloc_info.cache_key to be set")
        if alloc_info.size == 0:
            # 空块从不进入 bookkeeping，缓存它没有意义（也无法被 free 还原）。
            return
        with self._lock:
            alloc_info.aux = aux
            old = self._lru_cache.get(cache_key)
            if old is not None and old.offset != alloc_info.offset:
                self._lru_cache.pop(cache_key)
                if self._ref_counts.get(old.offset, 0) == 0:
                    # 旧块空闲：真正释放，回收内存。
                    self._release_block_locked(old.offset, old.size)
                    logger.debug(
                        f"[{self.name}] publish key={cache_key!r} collision: freed idle "
                        f"stale block offset={old.offset} size={old.size}"
                    )
                else:
                    # 旧块仍被他人持有：仅摘除缓存条目；其 free 归零时按普通块释放。
                    logger.debug(
                        f"[{self.name}] publish key={cache_key!r} collision: evicted "
                        f"in-use stale cache entry offset={old.offset} (kept alive by holders)"
                    )
            self._lru_cache[cache_key] = alloc_info
            self._lru_cache.move_to_end(cache_key)
            logger.debug(
                f"[{self.name}] publish key={cache_key!r} offset={alloc_info.offset} "
                f"size={alloc_info.size} ref={self._ref_counts.get(alloc_info.offset)} "
                f"(cache_len={len(self._lru_cache)})"
            )

    def _allocate_block_locked(
        self, size: int, alignment: int
    ) -> Tuple[int, int, int]:
        """在已持锁状态下分配 *size* 字节，返回 ``(global_offset, chunk_idx, intra_offset)``。

        若空间不足，先从 LRU 缓冲池按最久未使用顺序驱逐已缓存块腾出空间再重试；
        缓存清空后仍不足才抛 ``RuntimeError``。
        """
        while True:
            # Pick the chunk(s) whose largest *contiguous* free block can fit the
            # request, preferring the one with the largest such block (spreads
            # allocations and reduces fragmentation). Using total available bytes
            # is incorrect under fragmentation: a chunk may have more free bytes
            # overall but still lack a single block large enough.
            #
            # We try candidates in descending order because alignment padding
            # inside a chunk can make the nominal best chunk fail even though its
            # max-free block nominally satisfies ``size``; falling through to the
            # next candidate avoids a spurious OOM (Bug #2).
            candidates = [
                i for i, fm in enumerate(self.fragment_managers)
                if fm.get_max_free_block_size() >= size
            ]
            candidates.sort(
                key=lambda i: self.fragment_managers[i].get_max_free_block_size(),
                reverse=True,
            )

            for i in candidates:
                # Alignment is enforced on the global address, so pass the chunk
                # base. This guarantees ``global_offset`` is a multiple of
                # ``element_size`` even when ``chunk_size`` is not (Bug #1).
                base = i * self._chunk_size
                off = self.fragment_managers[i].allocate(size, alignment, base)
                if off is not None:
                    return base + off, i, off

            # 空间不足：尝试驱逐一个最久未使用的缓存块后重试。
            if not self._evict_one_lru_locked():
                total_avail = sum(
                    fm.get_available_size() for fm in self.fragment_managers
                )
                largest_contiguous = max(
                    fm.get_max_free_block_size() for fm in self.fragment_managers
                )
                raise RuntimeError(
                    f"[{self.name}] Cannot allocate {size} bytes (alignment={alignment}). "
                    f"Total available: {total_avail} bytes across "
                    f"{self._num_chunks} chunk(s). "
                    f"Largest contiguous free block has {largest_contiguous} bytes. "
                    f"LRU cache empty (nothing left to evict)."
                )

    def _release_block_locked(self, offset: int, size: int) -> None:
        """真正归还一个块的内存给 fragment manager 并清理全部 bookkeeping。

        必须在持 ``self._lock`` 的情况下调用。集中处理 _alloc_sizes /
        _sorted_offsets 清理与 fragment_managers.free，供驱逐、显式释放、
        同 key 冲突等多条路径复用。

        注意：本方法只回收内存与 offset 级 bookkeeping；从 ``_lru_cache`` 摘除
        缓存条目由调用方负责（驱逐/冲突路径各自先 pop 再调用本方法）。
        """
        self._alloc_sizes.pop(offset, None)
        self._remove_sorted_offset(offset)
        chunk_idx = offset // self._chunk_size
        intra_offset = offset % self._chunk_size
        if 0 <= chunk_idx < self._num_chunks:
            self.fragment_managers[chunk_idx].free(intra_offset, size)

    def _evict_one_lru_locked(self) -> bool:
        """驱逐一个最久未使用的**空闲**缓存块，真正归还其内存给 fragment manager。

        必须在持 ``self._lock`` 的情况下调用。引用计数式 LRU：缓存块可能仍被某些
        请求借用（``ref>0``）；这类块正在被读，不能驱逐。按最久未用顺序扫描，
        跳过在用块，驱逐第一个 ``ref==0`` 的空闲缓存块。

        Returns:
            True  — 驱逐了一个空闲缓存块（已腾出空间）。
            False — 缓存为空或所有缓存块都在用，无可驱逐项。
        """
        for evict_key, evict_info in self._lru_cache.items():
            if self._ref_counts.get(evict_info.offset, 0) == 0:
                self._lru_cache.pop(evict_key)
                self._release_block_locked(evict_info.offset, evict_info.size)
                logger.debug(
                    f"[{self.name}] LRU evict key={evict_key!r} offset={evict_info.offset} "
                    f"size={evict_info.size} (returned to pool)"
                )
                return True
        return False

    def add_ref(self, alloc_info: AllocationInfo) -> bool:
        """增加 alloc_info 对应内存块的引用计数。

        用于零拷贝场景：下游 rid 直接复用上游已分配块，无需物理拷贝，
        只需将引用计数 +1，保证在所有持有方均 free 之前不释放内存。

        Returns:
            True  — 引用计数 +1 成功。
            False — offset 不在 _ref_counts 中（块已被释放或从未分配），
                   调用方应降级为物理拷贝。
        """
        # 空张量（size==0）未登记到 bookkeeping，无引用计数可言，直接成功。
        if alloc_info.size == 0:
            return True
        with self._lock:
            if alloc_info.offset not in self._ref_counts:
                # 打印当前 _ref_counts 快照和调用栈，帮助定位 offset 为何不存在
                # 可能原因：1) 上游 release_tmp_cache 已在 add_ref 之前被调用（竞态）
                #          2) TensorMeta.source_ptr 计算有误，解析出的 offset 与分配时不一致
                #          3) tensor 不在此 pool 内（_resolve_src_alloc_info 匹配错误）
                snapshot = dict(self._ref_counts)  # copy under lock
                logger.warning(
                    f"[{self.name}] add_ref FAILED: offset={alloc_info.offset} not found in _ref_counts. "
                    f"Possible causes: (1) upstream released tmp cache before add_ref was called; "
                    f"(2) source_ptr offset mismatch; (3) tensor not in this pool. "
                    f"Current _ref_counts (offset→count): {snapshot}. "
                    f"Caller stack:\n{''.join(traceback.format_stack())}"
                )
                return False
            self._ref_counts[alloc_info.offset] += 1
            logger.debug(
                f"[{self.name}] add_ref offset={alloc_info.offset} "
                f"-> ref_count={self._ref_counts[alloc_info.offset]}"
            )
            return True

    def free(self, alloc_info: AllocationInfo) -> None:
        """Free allocated memory (引用计数 -1，归零才真正释放).

        Converts the global offset back to a chunk-local offset before
        delegating to the appropriate ``MemoryFragmentManager``.
        """
        # 空张量（size==0）从未进入 bookkeeping / fragment manager，free 是 no-op。
        # 否则其 offset=0 会命中真实登记在 offset=0 的块，造成误释放。
        if alloc_info.size == 0:
            return
        # Fix Bug #4: 在计算 chunk_idx 之前先校验 offset 的合法范围，
        # 防止损坏的 AllocationInfo 导致 fragment_managers 列表越界访问。
        # 注意：正常路径下 _ref_counts 检查已足够，此处为深度防御。
        chunk_idx = alloc_info.offset // self._chunk_size
        intra_offset = alloc_info.offset % self._chunk_size
        with self._lock:
            ref = self._ref_counts.get(alloc_info.offset, 0)
            if ref <= 0:
                logger.warning(
                    f"[{self.name}] free: offset={alloc_info.offset} ref_count={ref} (already freed?), skipping. "
                    f"Caller stack:\n{''.join(traceback.format_stack())}"
                )
                return
            # Fix Bug #4: 校验 chunk_idx 在合法范围内，防止越界访问 fragment_managers。
            if chunk_idx < 0 or chunk_idx >= self._num_chunks:
                logger.error(
                    f"[{self.name}] free: offset={alloc_info.offset} yields invalid "
                    f"chunk_idx={chunk_idx} (num_chunks={self._num_chunks}). "
                    f"Corrupted AllocationInfo? Skipping to prevent IndexError."
                )
                # 仍然清理引用计数，避免内存泄漏式挂起
                del self._ref_counts[alloc_info.offset]
                self._alloc_sizes.pop(alloc_info.offset, None)
                self._remove_sorted_offset(alloc_info.offset)
                return
            self._ref_counts[alloc_info.offset] = ref - 1
            if self._ref_counts[alloc_info.offset] > 0:
                # 还有其他 rid 持有，不真正释放
                logger.debug(
                    f"[{self.name}] free deferred: offset={alloc_info.offset} "
                    f"ref_count={self._ref_counts[alloc_info.offset]}"
                )
                return
            # 引用计数归零。
            del self._ref_counts[alloc_info.offset]

            # ── 引用计数式 LRU：归零块若 offset 仍是 _lru_cache 中某 entry 的 offset，
            # 则保留 ── 内存与缓存条目不动（块进入空闲可复用状态，等待下次同 key 命中
            # 借用或被驱逐时才真正归还）。仅 ref_count 已删除。
            #
            # 判定以 _lru_cache 为唯一真相源、按 offset 匹配，**不能**靠
            # alloc_info.cache_key：零拷贝下游 free 时用的 ref_alloc_info 由
            # _resolve_src_alloc_info 按指针反查构造，不带 cache_key（None）。若按
            # 句柄上的 cache_key 判定，这类 free 会把仍活在 LRU 的缓存块误真正释放，
            # 区域随即被普通分配复用、原地覆写，下次同 key 命中即拿到脏数据（NaN）。
            # O(N) 扫描，N=缓存条目数（本流水线仅数项，可忽略）。
            is_current_cache_entry = any(
                info.offset == alloc_info.offset
                for info in self._lru_cache.values()
            )
            if is_current_cache_entry:
                logger.debug(
                    f"[{self.name}] free (ref→0) offset={alloc_info.offset} "
                    f"kept in LRU (idle, reusable; cache_len={len(self._lru_cache)})"
                )
                return

            # ── 普通块（或非当前缓存项）：真正释放 ────────────────────────────────
            self._alloc_sizes.pop(alloc_info.offset, None)  # 同步清理大小表
            self._remove_sorted_offset(alloc_info.offset)
            self.fragment_managers[chunk_idx].free(intra_offset, alloc_info.size)
            logger.debug(
                f"[{self.name}] freed (ref→0) {alloc_info.size}B at global_offset={alloc_info.offset} "
                f"(chunk={chunk_idx}, intra={intra_offset}), "
                f"chunk_avail={self.fragment_managers[chunk_idx].get_available_size()}"
            )

    def _remove_sorted_offset(self, offset: int) -> None:
        """Remove *offset* from the sorted offset list; no-op if absent.

        必须在持 ``self._lock`` 的情况下调用（由 ``free`` 路径保证）。
        """
        pos = bisect.bisect_left(self._sorted_offsets, offset)
        if pos < len(self._sorted_offsets) and self._sorted_offsets[pos] == offset:
            del self._sorted_offsets[pos]

    def find_alloc_by_ptr(self, ptr_offset: int) -> Optional[int]:
        """通过 pool-内字节偏移，反查包含该地址的已分配块的 global_offset。

        用于解决 slice 指针问题：上游 forward 以 slice（子切片）形式向下游发送
        同一 tensor 的不同行，每行的 source_ptr 对应的 pool 内偏移不等于 allocate
        时登记的 global_offset。

        复杂度：O(log N)，基于 ``_sorted_offsets`` 的二分查找（参考 bisect）。

        Args:
            ptr_offset: source_ptr - pool.buffer.data_ptr()，pool-内字节偏移。

        Returns:
            global_offset — 找到时，返回包含 ptr_offset 的已分配块的起始 global_offset。
            None          — ptr_offset 不在任何已分配块内（块已被释放或地址不属于本池）。
        """
        with self._lock:
            # 先快速判断：ptr_offset 本身就是某块的起始地址（最常见情况，O(1)）
            if ptr_offset in self._alloc_sizes:
                return ptr_offset
            # 二分查找：找到 <= ptr_offset 的最大块起点。
            # bisect_right 返回"严格大于 ptr_offset 的第一个位置"，减 1 即为
            # 最接近但不超过 ptr_offset 的已分配块起点；若 ptr_offset 落在
            # 该块 [start, start+size) 区间内则命中。
            pos = bisect.bisect_right(self._sorted_offsets, ptr_offset) - 1
            if pos < 0:
                return None
            candidate = self._sorted_offsets[pos]
            size = self._alloc_sizes.get(candidate, 0)
            if candidate <= ptr_offset < candidate + size:
                return candidate
            return None

    def get_tensor(self, alloc_info: AllocationInfo) -> torch.Tensor:
        """Get a zero-copy tensor view from the pool buffer."""
        with self._lock:
            return get_tensor_from_buffer(self.buffer, alloc_info)
            
    def get_2d_buffer(self) -> torch.Tensor:
        """Get the 2D buffer tensor."""
        return self.buffer.view(self._num_chunks, self._chunk_size)

    def get_stats(self) -> Dict[str, Any]:
        """Get memory pool statistics (aggregated + per-chunk breakdown)."""
        total_avail = sum(fm.get_available_size() for fm in self.fragment_managers)
        used = self.total_size_bytes - total_avail

        per_chunk = []
        for i, fm in enumerate(self.fragment_managers):
            avail = fm.get_available_size()
            per_chunk.append({
                "chunk_idx": i,
                "chunk_base": i * self._chunk_size,
                "chunk_usable": self._chunk_usable[i],
                "available": avail,
                "used": self._chunk_usable[i] - avail,
                "fragmentation_ratio": fm.get_fragmentation_ratio(),
                "largest_contiguous_free": fm.get_max_free_block_size(),
            })

        overall_frag = (
            sum(
                fm.get_fragmentation_ratio() * fm.get_available_size()
                for fm in self.fragment_managers
            ) / total_avail
            if total_avail > 0
            else 0.0
        )

        return {
            "total_size": self.total_size_bytes,
            "used_size": used,
            "available_size": total_avail,
            "fragmentation_ratio": overall_frag,
            "num_chunks": self._num_chunks,
            "chunk_size": self._chunk_size,
            "per_chunk": per_chunk,
            "device": self.device,
            "lru_cache_size": len(self._lru_cache),
            "lru_cached_bytes": sum(info.size for info in self._lru_cache.values()),
        }

    def cache_contains(self, cache_key: str) -> bool:
        """返回 cache_key 当前是否在 LRU 缓冲池中（已被释放、等待复用的块）。"""
        with self._lock:
            return cache_key in self._lru_cache

    def evict_cache_key(self, cache_key: str) -> bool:
        """显式驱逐指定 cache_key 的缓存块，真正归还其内存。

        仅当该块当前**空闲**（ref_count 归零）时可驱逐。若 key 不在缓存，或仍
        被活跃引用持有（ref_count>0），则拒绝驱逐并返回 False——在用块若被强行
        归还 fragment manager，持有者将踩到已被复用的内存（双重释放）。被借用的
        块由最后一个持有者 free 归零后自然留在缓存，可被后续驱逐回收。

        Returns:
            True  — 驱逐成功。
            False — key 不在 LRU 缓冲池，或仍被活跃引用持有。
        """
        with self._lock:
            if cache_key not in self._lru_cache:
                return False
            info = self._lru_cache[cache_key]
            if self._ref_counts.get(info.offset, 0) > 0:
                logger.debug(
                    f"[{self.name}] evict_cache_key key={cache_key!r} offset={info.offset} "
                    f"refused: still in use (ref={self._ref_counts[info.offset]})"
                )
                return False
            self._lru_cache.pop(cache_key)
            self._release_block_locked(info.offset, info.size)
            logger.debug(
                f"[{self.name}] evict_cache_key key={cache_key!r} offset={info.offset} "
                f"size={info.size} (returned to pool)"
            )
            return True

    def clear_cache(self) -> int:
        """清空整个 LRU 缓冲池，把所有缓存块的内存归还 fragment manager。

        Returns:
            被清空的缓存块数量。
        """
        with self._lock:
            count = 0
            while self._evict_one_lru_locked():
                count += 1
            return count

    def cleanup(self) -> None:
        """释放共享内存文件（仅 CPU / SSD 设备）。

        删除 /dev/shm 或 SSD 上对应的 .bin 文件，释放 mmap tensor。
        进程正常退出或测试 tearDown 时调用，避免 shm 文件累积耗尽容器内存。
        """
        file_name = _get_share_file_name(self.device, self.buffer_name)
        if file_name is None:
            return
        # 先释放 torch tensor 对 mmap 的引用（允许文件被删除）
        try:
            del self.buffer
        except Exception:
            pass
        if os.path.exists(file_name):
            try:
                os.remove(file_name)
                logger.debug(f"[{self.name}] Removed shm file: {file_name}")
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to remove shm file {file_name}: {e}")


def get_device_key(device):
    """归一化设备标识：``"cpu"`` 原样返回，其余统一成 ``"device:<physical_ordinal>"``。

    置于本模块（而非 memory_manager_client）以打破 client 与本 pool 的循环导入：
    client 已 ``from ...tmp_buffer_memory_pool.memory_pool import ...``，故由此再导出。
    """
    if device == "cpu":
        return device
    else:
        if isinstance(device, int):
            device = str(device)
        if ":" in device:
            device = device.split(":")[-1]
        return f"device:{device}"


class TmpBufferPoolMixin:
    """Temp buffer 高层逻辑，混入 MemoryManager（状态来自宿主实例）。"""

    def get_all_buffer_tensor(self, 
            role_name, instance_id, 
            devices, ):
        """
        Get all buffer pointers for cross-process access.

        Returns:
            Dict[device_key -> ipc_meta_dict]，其中 ipc_meta_dict 额外包含
            "server_data_ptr" 字段，供客户端做 client_ptr → server_ptr 的地址转换。
        """
        if devices is None:
            devices = list(self.local_mem_pool_meta_dict.keys())
        ipc_meta_dict = {}
        for device in devices:
            # 显式请求未注册的 device（如 hbm_capacity_gb 为 0/缺省时 GPU pool 没注册）
            # 时跳过而非 assert：由调用方与返回的 keys 取交集即可，让 CPU-only MM 也能
            # 服务持卡 role 的 init（client 自然 fallback 到 cpu pool）。
            if device not in self.local_mem_pool_meta_dict:
                continue
            ipc_meta_dict[device] = self.local_mem_pool_meta_dict[device]
        # logger.info(f"ipc_meta_dict: {ipc_meta_dict}")
        return ipc_meta_dict

    def _record_rid_alloc(
        self, role_name, instance_id, session_id, req_id,
        param_name, device, alloc_info: AllocationInfo
    ) -> None:
        """将分配记录追加到 rid_record，供 release_tmp_cache 统一释放。"""
        with self.local_mem_pool_rid_record_lock:
            key = (role_name, instance_id, session_id, req_id)
            self.local_mem_pool_rid_record.setdefault(key, []).append(
                (param_name, device, alloc_info, session_id)
            )

    def _create_tmp_buffer(
        self, role_name, instance_id,
        param_name, req_id, shape, dtype, device, session_id=None,
        cache_key=None, query_only=False,
    ) -> Optional[AllocationInfo]:
        """在指定设备 pool 中分配临时 buffer，并记录到 rid_record。

        cache_key（可选）
        ----------------
        若传入 ``cache_key``，则走底层 pool 的 LRU 缓存路径：

        * 命中：复用缓存块，返回的 ``alloc_info.cache_hit=True``，调用方可据此跳过
          重复写入数据。
        * 未命中：正常分配。该 cache_key 块**不会**自动入缓存——需调用方后续显式
          调用 ``_publish_tmp_buffer`` 把写好数据的块登记进 LRU（两步发布流程）。

        无论命中与否，都会把 alloc_info 记入 rid_record，以保证 release_tmp_cache
        触发 pool.free（命中时为引用计数 -1，未命中时归零后入缓存）。

        ``query_only``
        --------------
        * ``query_only=True``：只查 LRU 不分配。命中返回 cache_hit=True 的 alloc_info
          并记入 rid_record（命中块已 ref+1，需后续 release 配平）；未命中返回
          ``None``（不分配、不记录）。此模式下 ``shape``/``dtype`` 可为 None。
        """
        device = get_device_key(device)
        # dtype/shape 经 JSON/msgpack 传输后可能退化，先规范化。
        # query_only 探测调用允许 shape/dtype 缺省（尚不知输出形状），跳过规范化。
        if not query_only:
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype.replace("torch.", ""))
            if isinstance(shape, int):
                shape = (shape,)
            elif not isinstance(shape, (tuple, list)):
                shape = tuple(shape)
            shape = tuple(shape)
        assert device in self.local_mem_pool_meta_dict, (
            f"not in self.local_mem_pool_meta_dict {device} {self.local_mem_pool_meta_dict.keys()}"
        )
        alloc_info = self.local_mem_pool_dict[device].allocate(
            dtype, shape, cache_key=cache_key, query_only=query_only,
        )
        # query_only 未命中：pool 返回 None，不分配、不记录 rid_record。
        if alloc_info is None:
            logger.debug(
                f"query_only MISS for {param_name} (req_id={req_id}): cache_key={cache_key!r}"
            )
            return None
        logger.debug(
            f"Created tmp buffer for {param_name} (req_id={req_id}): shape={alloc_info.shape}, "
            f"device={device}, cache_key={cache_key!r}, cache_hit={alloc_info.cache_hit}, "
            f"query_only={query_only}"
        )
        self._record_rid_alloc(role_name, instance_id, session_id, req_id, param_name, device, alloc_info)
        return alloc_info

    def _publish_tmp_buffer(
        self, role_name, instance_id,
        param_name, req_id, device, cache_key, session_id=None, aux=None,
    ) -> bool:
        """把先前 ``_create_tmp_buffer`` 分配（普通块）并写好数据的块登记进 LRU。

        两步发布流程的第二步：先用普通 ``_create_tmp_buffer``（不带 cache_key）拿到
        块、写入 forward 结果，再调用本方法把它发布为 ``cache_key`` 的缓存项，供后续
        同 key 命中复用。

        通过 ``(role, instance, session, req_id, param_name, device)`` 在 rid_record
        中定位该次分配的 ``alloc_info``，**原地**设置其 ``cache_key``（使其 release 时
        被识别为缓存块而保留），再调用 ``pool.publish`` 把它立即登记进 ``_lru_cache``。

        Returns:
            True  — 成功定位并发布。
            False — 未在 rid_record 中找到对应分配（param_name/req_id 不匹配）。
        """
        device = get_device_key(device)
        key = (role_name, instance_id, session_id, req_id)
        target = None
        with self.local_mem_pool_rid_record_lock:
            for pname, pdev, alloc_info, _sid in self.local_mem_pool_rid_record.get(key, []):
                if pname == param_name and pdev == device:
                    target = alloc_info
                    break
        if target is None:
            logger.warning(
                f"_publish_tmp_buffer: no rid_record alloc for param={param_name!r} "
                f"req_id={req_id} device={device} (cache_key={cache_key!r})"
            )
            return False
        # 原地设置 cache_key：该 alloc_info 同时被 rid_record 持有，release_tmp_cache
        # 据此把块识别为缓存块而保留（而非真正释放）。
        target.cache_key = cache_key
        self.local_mem_pool_dict[device].publish(target, aux=aux)
        logger.debug(
            f"_publish_tmp_buffer: published param={param_name!r} req_id={req_id} "
            f"device={device} offset={target.offset} cache_key={cache_key!r}"
        )
        return True

    def _resolve_src_alloc_info(
        self, src_ptr: int, shape, dtype
    ) -> Optional[Tuple[str, 'AllocationInfo', 'AllocationInfo']]:
        """通过原始内存地址反查所在 pool 及对应的 AllocationInfo。

        遍历所有本机 pool，找到包含 src_ptr 的 buffer，
        计算出 global_offset 并构造两个 AllocationInfo 返回：

        - ref_alloc_info  : offset = 整块的 alloc global_offset，用于 add_ref / free
                            引用计数以整块为单位注册，必须使用整块 offset 才能命中 _ref_counts。
        - data_alloc_info : offset = src_ptr - buf_start（slice 起始地址），用于下游读取数据
                            slice 的 offset 才对应 src_ptr 指向的实际数据位置，保证读写正确。

        两者的 offset 在非 slice 场景下相同；slice 场景下不同。

        Args:
            src_ptr: 源数据的原始内存地址（MemoryManager 服务端视角）。
            shape:   tensor shape（元组）。
            dtype:   tensor dtype（torch.dtype 或字符串）。

        Returns:
            (pool_name, ref_alloc_info, data_alloc_info) — 找到时返回。
            None                                          — 未找到（应回退到 RDMA）。
        """
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))
        element_size = torch.tensor([], dtype=dtype).itemsize
        num_elements = int(math.prod(shape)) if shape else 0
        size = num_elements * element_size

        for pool_name, pool in self.local_mem_pool_dict.items():
            buf = pool.buffer  # uint8, shape [num_chunks, chunk_size]
            buf_start = buf.data_ptr()
            buf_end = buf_start + buf.nbytes
            if buf_start <= src_ptr < buf_end:
                ptr_offset = src_ptr - buf_start
                # ── Slice 修正 ────────────────────────────────────────────────
                # src_ptr 可能指向已分配块的中间（例如上游 forward yield 了 tensor 的
                # 某一行 slice），直接用 ptr_offset 作为 global_offset 会找不到
                # _ref_counts 中的 key（整块以起始地址注册）。
                # 用 find_alloc_by_ptr 找到真正的 alloc global_offset。
                alloc_global_offset = pool.find_alloc_by_ptr(ptr_offset)
                if alloc_global_offset is None:
                    # 地址在 pool 范围内但没有对应的已分配块——块可能已被释放
                    logger.warning(
                        f"_resolve_src_alloc_info: src_ptr={src_ptr:#x} "
                        f"in pool={pool_name} buf=[{buf_start:#x},{buf_end:#x}) "
                        f"but ptr_offset={ptr_offset} not found in any live alloc "
                        f"(block may have been freed). "
                        f"Falling back to physical copy."
                    )
                    return None
                alloc_size = pool._alloc_sizes.get(alloc_global_offset, size)
                if alloc_global_offset != ptr_offset:
                    # slice 指针场景：DEBUG 说明偏移被修正，便于排查
                    _dataflow_logger.debug(
                        f"_resolve_src_alloc_info: slice ptr detected "
                        f"ptr_offset={ptr_offset} alloc_global_offset={alloc_global_offset} "
                        f"alloc_size={alloc_size} slice_size={size} "
                        f"(src_ptr={src_ptr:#x} is a slice inside alloc at {alloc_global_offset}). "
                        f"ref_alloc uses alloc_global_offset; data_alloc uses ptr_offset."
                    )
                # ref_alloc_info：整块 offset + 整块 size，用于 add_ref / free
                ref_alloc_info = AllocationInfo(
                    tensor_name=pool.name,
                    offset=alloc_global_offset,
                    size=alloc_size,
                    dtype=dtype,
                    shape=tuple(shape),
                )
                # data_alloc_info：slice 起始 offset + slice size，用于下游读取数据
                # shape 是目标形状，size 是目标字节数，两者已由调用方传入
                data_alloc_info = AllocationInfo(
                    tensor_name=pool.name,
                    offset=ptr_offset,
                    size=size,
                    dtype=dtype,
                    shape=tuple(shape),
                )
                return pool_name, ref_alloc_info, data_alloc_info
        return None

    def _local_copy_tensor(self, src_ptr: int, dst_tensor: torch.Tensor) -> bool:
        """从本机内存池中通过原始地址找到源 tensor，并拷贝到 dst_tensor。

        遍历所有本机 pool（CPU + GPU），找到包含 src_ptr 的 pool buffer，
        然后以零拷贝方式构造源 tensor 视图，再用 .copy_() 写入 dst_tensor。
        .copy_() 自动处理 CPU↔GPU、GPU↔GPU 等跨设备场景。

        Args:
            src_ptr: 源数据的原始内存地址（MemoryManager 服务端视角）。
            dst_tensor: 目标 tensor（已分配在本机某 pool 内）。

        Returns:
            True  — 找到并完成本机拷贝。
            False — 未找到对应 pool（应回退到 RDMA transfer engine）。
        """
        nbytes = dst_tensor.nbytes
        for pool in self.local_mem_pool_dict.values():
            buf = pool.buffer  # uint8, shape [num_chunks, chunk_size]
            buf_start = buf.data_ptr()
            buf_end = buf_start + buf.nbytes
            if buf_start <= src_ptr < buf_end:
                byte_offset = src_ptr - buf_start
                # 从 pool buffer 的 flat uint8 视图中切出对应字节，再 view 成目标 dtype+shape
                src_flat = buf.view(-1)[byte_offset: byte_offset + nbytes]
                src_tensor = src_flat.view(dst_tensor.dtype).reshape(dst_tensor.shape)
                dst_tensor.copy_(src_tensor)
                return True
        return False

    def _ref_tmp_buffer(
        self,
        role_name, instance_id,
        param_name, req_id, src_alloc_info: AllocationInfo,
        session_id=None,
    ) -> Tuple[bool, Optional[AllocationInfo]]:
        """零拷贝引用：将 src_alloc_info 对应内存块的引用计数 +1 并写入 rid 记录。

        不分配新内存，不做物理拷贝，直接复用源块。
        下游 rid 通过 release_tmp_cache 调 pool.free 减引用；
        引用计数归零后内存才真正释放。

        Args:
            src_alloc_info: 源 AllocationInfo（由 _resolve_src_alloc_info 返回）。

        Returns:
            (True,  src_alloc_info) — 零拷贝引用成功。
            (False, None)            — 源块已被释放或不存在，调用方应降级为物理拷贝。
        """
        pool_name = src_alloc_info.tensor_name
        pool = self.local_mem_pool_dict[pool_name]
        ok = pool.add_ref(src_alloc_info)
        if not ok:
            logger.warning(
                f"_ref_tmp_buffer: zero-copy ref FAILED for {param_name} "
                f"(req_id={req_id}) pool={pool_name} "
                f"offset={src_alloc_info.offset} — block already freed, caller should fallback"
            )
            return (False, None)
        self._record_rid_alloc(role_name, instance_id, session_id, req_id, param_name, pool_name, src_alloc_info)
        _dataflow_logger.debug(
            f"_ref_tmp_buffer: zero-copy ref ok for {param_name} "
            f"(req_id={req_id}) pool={pool_name} "
            f"offset={src_alloc_info.offset} size={src_alloc_info.size}"
        )
        return (True, src_alloc_info)

    def _alloc_local_buf_for_copy(
        self,
        role_name, instance_id,
        name, req_id, shape, dtype, session_id=None,
    ) -> Tuple['AllocationInfo', torch.Tensor]:
        """分配一块 CPU tmp buffer 并返回 (alloc_info, dst_tensor)。

        提取 copy_output_to_input 中多条路径共同的：
          alloc_info = self._create_tmp_buffer(...)
          tensor_buffer = self.local_mem_pool_dict[alloc_info.tensor_name].buffer
          dst_tensor = get_tensor_from_buffer(tensor_buffer, alloc_info)
        """
        alloc_info = self._create_tmp_buffer(
            role_name, instance_id, name, req_id, shape, dtype, "cpu",
            session_id=session_id,
        )
        tensor_buffer = self.local_mem_pool_dict[alloc_info.tensor_name].buffer
        dst_tensor = get_tensor_from_buffer(tensor_buffer, alloc_info)
        return alloc_info, dst_tensor

    def copy_output_to_input(self,  
            role_name, instance_id, 
            req_id, session_id, parameters: Dict[str, List[TensorMeta]]) -> Dict[str, List[AllocationInfo]]:
        """
        Copy output parameters to input for the next iteration.

        本机同设备零拷贝路径
        --------------------
        当 tensor_meta.source_ip == self.ip 且源数据与目标位于同一 pool（相同设备）时，
        不再分配新内存，而是直接对源 AllocationInfo 做 add_ref（引用计数 +1），
        并将该 alloc_info 写入本 rid 的记录，返回给调用方。
        release_tmp_cache 触发 pool.free，引用计数归零后才真正释放内存。

        本机跨设备路径
        --------------
        源数据在本机另一 pool（如 GPU→CPU）时，仍分配新内存并做 .copy_()。

        远端 RDMA 路径
        --------------
        source_ip != self.ip 时，走原有 TransferEngine RDMA 路径。

        Args:
            req_id:     Request ID
            session_id: Session ID
            parameters: {param_name: [TensorMeta, ...], ...}

        Returns:
            {param_name: [AllocationInfo.to_dict(), ...], ...}
        """
        logger.debug(f"Copying output to input for req_id={req_id}, session_id={session_id}")

        ret_dict = {}
        transfer_session_id = None
        target_addr_list = []
        source_addr_list = []
        item_len_list = []
        for name, tensor_metas in parameters.items():
            ret_dict[name] = []
            for tensor_meta_json in tensor_metas:
                tensor_meta = TensorMeta.from_json(tensor_meta_json)

                if tensor_meta.value is not None:
                    # ── 内联值（标量 / 列表）：分配 buffer 并填入值 ──────────────
                    # 不能零拷贝：数据是内联标量/列表，没有 source_ptr，必须分配新块并写入值
                    logger.debug(
                        f"copy_output_to_input: inline value (no zero-copy) "
                        f"name={name} dtype={tensor_meta.dtype} shape={tensor_meta.shape} "
                        f"value_type={type(tensor_meta.value).__name__}"
                    )
                    alloc_info, real_tensor = self._alloc_local_buf_for_copy(
                        role_name, instance_id,
                        name, req_id, tensor_meta.shape, tensor_meta.dtype,
                        session_id=session_id)
                    value = tensor_meta.value
                    if isinstance(value, (list, tuple)):
                        value = torch.tensor(value, dtype=real_tensor.dtype).view(-1)
                    real_tensor.view(-1)[:] = value
                    ret_dict[name].append(alloc_info.to_dict())

                elif tensor_meta.source_ip is not None and tensor_meta.source_ip == self.ip:
                    # source_ip 匹配本机，尝试本机零拷贝路径
                    # ── 本机数据：先反查源 pool ──────────────────────────────────
                    result = self._resolve_src_alloc_info(
                        tensor_meta.source_ptr, tensor_meta.shape, tensor_meta.dtype
                    )
                    if result is None:
                        # 不能零拷贝：source_ptr 不在任何本机 pool 内，理论上不应发生
                        logger.warning(
                            f"copy_output_to_input: local resolve failed (no zero-copy) "
                            f"source_ptr={tensor_meta.source_ptr:#x} name={name} "
                            f"— source_ptr not found in any local pool buffer range"
                        )
                        alloc_info, dst_tensor = self._alloc_local_buf_for_copy(
                            role_name, instance_id,
                            name, req_id, tensor_meta.shape, tensor_meta.dtype,
                            session_id=session_id)
                        ret_dict[name].append(alloc_info.to_dict())
                        if transfer_session_id is None:
                            transfer_session_id = tensor_meta.transfer_session_id
                        target_addr_list.append(dst_tensor.data_ptr())
                        source_addr_list.append(tensor_meta.source_ptr)
                        item_len_list.append(alloc_info.size)
                    else:
                        # _resolve_src_alloc_info 返回三元组：
                        #   src_ref_alloc_info  — 整块 offset，用于 add_ref/free（引用计数）
                        #   src_data_alloc_info — slice offset，用于下游读取实际数据
                        src_pool_name, src_ref_alloc_info, src_data_alloc_info = result
                        # 判断源 pool 设备与目标设备是否相同（零拷贝条件）
                        # copy_output_to_input 的目标设备历史上固定写 "cpu"，
                        # 只要源也在 cpu pool，就走零拷贝引用；否则跨设备物理拷贝。
                        target_device = get_device_key("cpu")
                        if src_pool_name == target_device:
                            # ── 尝试零拷贝：同设备，直接 add_ref ───────────────
                            # _ref_tmp_buffer 使用 src_ref_alloc_info（整块 offset）做 add_ref 和
                            # release_tmp_cache，保证引用计数操作正确。
                            # ret_dict 放 src_data_alloc_info（slice offset），保证下游读到正确数据。
                            logger.debug(
                                f"copy_output_to_input: attempting zero-copy ref "
                                f"name={name} pool={src_pool_name} "
                                f"ref_offset={src_ref_alloc_info.offset} "
                                f"data_offset={src_data_alloc_info.offset}"
                            )
                            ok, _ = self._ref_tmp_buffer(
                                role_name, instance_id,
                                name, req_id, src_ref_alloc_info,
                                session_id=session_id,
                            )
                            if ok:
                                alloc_info = src_data_alloc_info
                                _dataflow_logger.debug(
                                    f"copy_output_to_input: zero-copy ref ok "
                                    f"source_ptr={tensor_meta.source_ptr:#x} name={name} "
                                    f"pool={src_pool_name} "
                                    f"ref_offset={src_ref_alloc_info.offset} "
                                    f"data_offset={src_data_alloc_info.offset}"
                                )
                            else:
                                # 不能零拷贝：add_ref 失败（源块已被上游提前释放），降级为物理拷贝
                                # 根因：上游 rid 的 release_tmp_cache 已执行，_ref_counts 中无此 offset
                                logger.warning(
                                    f"copy_output_to_input: zero-copy ref FAILED (no zero-copy) "
                                    f"source_ptr={tensor_meta.source_ptr:#x} name={name} "
                                    f"ref_offset={src_ref_alloc_info.offset} pool={src_pool_name} "
                                    f"— upstream block already freed before add_ref; fallback to physical copy"
                                )
                                alloc_info, dst_tensor = self._alloc_local_buf_for_copy(
                                    role_name, instance_id,
                                    name, req_id, tensor_meta.shape, tensor_meta.dtype,
                                    session_id=session_id)
                                # 零拷贝 add_ref 失败后降级为物理拷贝；若物理拷贝也失败
                                # （源块数据已被 pool 释放），则通过 RDMA 兜底保证数据完整性。
                                if not self._local_copy_tensor(tensor_meta.source_ptr, dst_tensor):
                                    logger.warning(
                                        f"copy_output_to_input: local copy FAILED after add_ref failed, "
                                        f"falling back to RDMA name={name} "
                                        f"source_ptr={tensor_meta.source_ptr:#x}"
                                    )
                                    if transfer_session_id is None:
                                        transfer_session_id = tensor_meta.transfer_session_id
                                    target_addr_list.append(dst_tensor.data_ptr())
                                    source_addr_list.append(tensor_meta.source_ptr)
                                    item_len_list.append(alloc_info.size)
                        else:
                            # 不能零拷贝：源 pool 与目标 pool 设备不同（如 GPU→CPU），必须物理拷贝
                            logger.debug(
                                f"copy_output_to_input: cross-device (no zero-copy) "
                                f"name={name} src_pool={src_pool_name} target_pool={target_device} "
                                f"offset={src_ref_alloc_info.offset}"
                            )
                            alloc_info, dst_tensor = self._alloc_local_buf_for_copy(
                                role_name, instance_id,
                                name, req_id, tensor_meta.shape, tensor_meta.dtype,
                                session_id=session_id)
                            ok = self._local_copy_tensor(tensor_meta.source_ptr, dst_tensor)
                            if not ok:
                                logger.warning(
                                    f"copy_output_to_input: cross-device copy fallback to RDMA "
                                    f"source_ptr={tensor_meta.source_ptr:#x} name={name}"
                                )
                                if transfer_session_id is None:
                                    transfer_session_id = tensor_meta.transfer_session_id
                                target_addr_list.append(dst_tensor.data_ptr())
                                source_addr_list.append(tensor_meta.source_ptr)
                                item_len_list.append(alloc_info.size)
                            else:
                                _dataflow_logger.debug(
                                    f"copy_output_to_input: cross-device copy ok "
                                    f"source_ptr={tensor_meta.source_ptr:#x} name={name} "
                                    f"shape={tensor_meta.shape} dtype={tensor_meta.dtype}"
                                )
                        ret_dict[name].append(alloc_info.to_dict())

                else:
                    # ── 远端 RDMA 路径 ───────────────────────────────────────────
                    # 不能零拷贝：source_ip 不是本机（远端数据），必须通过 RDMA 传输
                    logger.debug(
                        f"copy_output_to_input: remote data (no zero-copy) "
                        f"name={name} source_ip={tensor_meta.source_ip} local_ip={self.ip} "
                        f"source_ptr={getattr(tensor_meta, 'source_ptr', None)}"
                    )
                    alloc_info, dst_tensor = self._alloc_local_buf_for_copy(
                        role_name, instance_id,
                        name, req_id, tensor_meta.shape, tensor_meta.dtype,
                        session_id=session_id)
                    ret_dict[name].append(alloc_info.to_dict())
                    if transfer_session_id is None:
                        transfer_session_id = tensor_meta.transfer_session_id
                    else:
                        assert transfer_session_id == tensor_meta.transfer_session_id, (
                            f"transfer_session_id mismatch "
                            f"{transfer_session_id} != {tensor_meta.transfer_session_id}"
                        )
                    target_addr_list.append(dst_tensor.data_ptr())
                    source_addr_list.append(tensor_meta.source_ptr)
                    item_len_list.append(alloc_info.size)

        if len(target_addr_list) > 0:
            if transfer_session_id is None:
                raise RuntimeError(
                    f"copy_output_to_input: transfer_session_id is None but {len(target_addr_list)} tensors "
                    f"need remote transfer (value=None). "
                    f"The sender must set TensorMeta.transfer_session_id before sending."
                )
            self.transfer_engine.batch_transfer_sync_read(
                transfer_session_id, target_addr_list, source_addr_list, item_len_list
            )
        return ret_dict

    def create_output(self,
            role_name, instance_id,
            param_name, req_id, shape, dtype, device, session_id=None,
            cache_key=None, query_only=False):
        """Create output buffer.

        cache_key（可选）：透传给底层 pool 的 LRU 缓存。命中时返回的 AllocationInfo
        带 ``cache_hit=True``（且携带发布时存入的 ``aux``），调用方据此判断是否复用了
        缓存数据（可跳过写入）。

        query_only（可选）：只查 LRU 不分配，未命中返回 ``None``（详见
        ``_create_tmp_buffer``）。发布缓存块走独立的 ``publish_output``。
        """
        return self._create_tmp_buffer(
            role_name, instance_id, param_name, req_id, shape, dtype, device,
            session_id=session_id, cache_key=cache_key, query_only=query_only,
        )

    def publish_output(self,
            role_name, instance_id,
            param_name, req_id, device, cache_key, session_id=None, aux=None):
        """把先前 create_output（普通块）写好数据的输出登记进 LRU 缓存。

        两步发布流程的第二步（详见 ``_publish_tmp_buffer``）。通过 rid_record 定位
        该次分配，设置其 cache_key 并 publish 进 ``_lru_cache``，供后续同 key 命中。

        Returns: True 发布成功 / False 未找到对应分配。
        """
        return self._publish_tmp_buffer(
            role_name, instance_id, param_name, req_id, device, cache_key,
            session_id=session_id, aux=aux,
        )
