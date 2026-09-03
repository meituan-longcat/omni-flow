"""
Layout Kernels: Python wrapper for GPU layout conversion between block-stack and universal formats.

Based on kvbm-kernels/cuda/tensor_kernels.cu (NVIDIA KVBM project).

Layout terminology (aligned with KVBM conventions):
  - Block-stack layout  : nl*no separate allocations, each [nt, nh, hd] (NHD) or [nh, nt, hd] (HND)
  - Universal layout    : one contiguous buffer [nh, nl, no, nt, hd] per block

In omni-flow terms:
  - "slice_names_list" on L1 (GPU) tensors encodes [nl, no] (layer × k/v outer dims)
  - The universal layout allows efficient transfer to lower storage tiers (L2 CPU / L3 disk)
    without scattering across nl*no separate regions.
  - Conversely, when loading back from L2→L1, we convert universal→block-stack so the
    inference engine can directly use the block pointers.

This module provides:
  1. Pure-PyTorch fallback implementations (always available, no CUDA build required).
  2. A ctypes wrapper around the compiled tensor_kernels.so (when available).
  3. High-level helpers: `to_universal`, `from_universal`, `need_layout_conversion`.
"""

import ctypes
import os
import torch
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

from omni_flow.utils import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Enums matching tensor_kernels.cu
# ---------------------------------------------------------------------------

class TensorDataType(IntEnum):
    F16  = 0
    BF16 = 1
    F32  = 2
    F64  = 3


class BlockLayout(IntEnum):
    """
    NHD : inner storage is [nt, nh, hd]  (token-major, vLLM default)
    HND : inner storage is [nh, nt, hd]  (head-major)
    """
    NHD = 0
    HND = 1


class MemcpyBatchMode(IntEnum):
    BatchedWithFallback   = 0
    FallbackOnly          = 1
    BatchWithoutFallback  = 2


# ---------------------------------------------------------------------------
# Raw cudart handle (lazy) — used by the pointer-based memcpy fallback.
#
# ``torch.cuda.cudart()`` does not expose ``cudaMemcpyAsync`` on every wheel
# (verified missing on torch 2.9.1+cu128), so bind libcudart directly.  This
# also keeps the fallback usable when the kvbm .so is not compiled.
# ---------------------------------------------------------------------------

class _CudartLib:
    _handle = None
    _tried = False

    @classmethod
    def get(cls):
        if cls._tried:
            return cls._handle
        cls._tried = True
        for name in ("libcudart.so.12", "libcudart.so.11.0", "libcudart.so"):
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            # cudaError_t cudaMemcpyAsync(void* dst, const void* src,
            #   size_t count, enum cudaMemcpyKind kind, cudaStream_t stream)
            lib.cudaMemcpyAsync.restype = ctypes.c_int
            lib.cudaMemcpyAsync.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int, ctypes.c_void_p,
            ]
            cls._handle = lib
            break
        else:
            logger.warning(
                "[layout_kernels] libcudart not loadable; memcpy_batch_by_ptr_async "
                "fallback path unavailable"
            )
        return cls._handle


# ---------------------------------------------------------------------------
# dtype mapping helpers
# ---------------------------------------------------------------------------

_TORCH_TO_KVBM_DTYPE = {
    torch.float16:   TensorDataType.F16,
    torch.bfloat16:  TensorDataType.BF16,
    torch.float32:   TensorDataType.F32,
    torch.float64:   TensorDataType.F64,
}


def _torch_dtype_to_kvbm(dtype: torch.dtype) -> TensorDataType:
    if dtype not in _TORCH_TO_KVBM_DTYPE:
        raise ValueError(f"Unsupported dtype for layout conversion: {dtype}")
    return _TORCH_TO_KVBM_DTYPE[dtype]


# ---------------------------------------------------------------------------
# ctypes loader for compiled .so
# ---------------------------------------------------------------------------

class _KernelLib:
    """Lazy loader for the compiled tensor_kernels shared library."""

    _instance: Optional["_KernelLib"] = None

    def __init__(self):
        self._lib: Optional[ctypes.CDLL] = None
        self._tried_load = False

    @classmethod
    def get(cls) -> Optional["_KernelLib"]:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _try_load(self):
        if self._tried_load:
            return
        self._tried_load = True

        # Search for the shared library next to this file
        search_dirs = [
            os.path.dirname(os.path.abspath(__file__)),
        ]
        lib_names = ["libkvbm_kernels.so", "tensor_kernels.so", "kvbm_kernels.so"]

        for d in search_dirs:
            for name in lib_names:
                path = os.path.join(d, name)
                if os.path.isfile(path):
                    try:
                        self._lib = ctypes.CDLL(path)
                        self._setup_signatures()
                        logger.info(f"[layout_kernels] Loaded CUDA kernel library: {path}")
                        return
                    except Exception as e:
                        logger.warning(f"[layout_kernels] Failed to load {path}: {e}")

        logger.info(
            "[layout_kernels] No compiled tensor_kernels.so found; "
            "using pure-PyTorch layout conversion fallback."
        )

    def _setup_signatures(self):
        lib = self._lib
        if lib is None:
            return

        vp   = ctypes.c_void_p
        vpp  = ctypes.POINTER(ctypes.c_void_p)
        cvpp = ctypes.POINTER(ctypes.c_void_p)
        sz   = ctypes.c_size_t
        ci   = ctypes.c_int
        cu   = ctypes.c_uint64  # cudaStream_t is a pointer, treated as uint64 on 64-bit

        # bool kvbm_kernels_is_stub_build()
        lib.kvbm_kernels_is_stub_build.restype  = ctypes.c_bool
        lib.kvbm_kernels_is_stub_build.argtypes = []

        # bool kvbm_kernels_has_memcpy_batch_async()
        lib.kvbm_kernels_has_memcpy_batch_async.restype  = ctypes.c_bool
        lib.kvbm_kernels_has_memcpy_batch_async.argtypes = []

        # cudaError_t kvbm_kernels_launch_universal_from_block(
        #   void* const* universal_ptrs, const void* const* block_ptrs,
        #   size_t num_blocks, size_t nh, size_t nl, size_t no, size_t nt, size_t hd,
        #   int dtype_value, int layout_value, cudaStream_t stream)
        lib.kvbm_kernels_launch_universal_from_block.restype  = ci
        lib.kvbm_kernels_launch_universal_from_block.argtypes = [
            vpp, cvpp, sz, sz, sz, sz, sz, sz, ci, ci, cu
        ]

        # cudaError_t kvbm_kernels_launch_block_from_universal(
        #   const void* const* universal_ptrs, void* const* block_ptrs,
        #   size_t num_blocks, size_t nh, size_t nl, size_t no, size_t nt, size_t hd,
        #   int dtype_value, int layout_value, cudaStream_t stream)
        lib.kvbm_kernels_launch_block_from_universal.restype  = ci
        lib.kvbm_kernels_launch_block_from_universal.argtypes = [
            cvpp, vpp, sz, sz, sz, sz, sz, sz, ci, ci, cu
        ]

        # cudaError_t kvbm_kernels_memcpy_batch(
        #   const void* const* src_ptrs, void* const* dst_ptrs,
        #   size_t size_per_copy, size_t num_copies, int mode_value, cudaStream_t stream)
        lib.kvbm_kernels_memcpy_batch.restype  = ci
        lib.kvbm_kernels_memcpy_batch.argtypes = [
            cvpp, vpp, sz, sz, ci, cu
        ]

        # cudaError_t kvbm_kernels_launch_vectorized_copy(
        #   void** src_ptrs, void** dst_ptrs,
        #   size_t copy_size_bytes, int num_pairs, cudaStream_t stream)
        lib.kvbm_kernels_launch_vectorized_copy.restype  = ci
        lib.kvbm_kernels_launch_vectorized_copy.argtypes = [
            vpp, vpp, sz, ci, cu
        ]

    @property
    def available(self) -> bool:
        self._try_load()
        return self._lib is not None

    def __getattr__(self, name: str):
        self._try_load()
        if self._lib is None:
            raise AttributeError(f"Kernel library not loaded; symbol '{name}' unavailable")
        return getattr(self._lib, name)


# ---------------------------------------------------------------------------
# Pure-PyTorch fallback implementations
# ---------------------------------------------------------------------------

def _block_to_universal_torch(
    block_tensors: List[torch.Tensor],
    num_heads: int,
    num_layers: int,
    num_outer: int,
    num_tokens: int,
    head_dim: int,
    layout: BlockLayout,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """
    Convert nl*no block-stack tensors → one universal [nh, nl, no, nt, hd] tensor.

    block_tensors: list of nl*no tensors, each shape (nt, nh, hd) [NHD] or (nh, nt, hd) [HND].
    Returns: universal tensor of shape (nh, nl, no, nt, hd).
    """
    assert len(block_tensors) == num_layers * num_outer, (
        f"Expected {num_layers * num_outer} block tensors, got {len(block_tensors)}"
    )
    ctx = torch.cuda.stream(stream) if stream is not None else _nullctx()
    with ctx:
        # Reshape each chunk to (nh, nt, hd) regardless of layout
        reshaped = []
        for t in block_tensors:
            if layout == BlockLayout.NHD:
                # (nt, nh, hd) -> (nh, nt, hd)
                reshaped.append(t.permute(1, 0, 2).contiguous())
            else:
                # (nh, nt, hd) already head-major
                reshaped.append(t.contiguous())
        # Stack into [nl, no, nh, nt, hd] first, then permute to universal
        grid = torch.stack(reshaped).reshape(num_layers, num_outer, num_heads, num_tokens, head_dim)
        # (nl, no, nh, nt, hd) -> (nh, nl, no, nt, hd)
        universal = grid.permute(2, 0, 1, 3, 4).contiguous()
    return universal


def _universal_to_block_torch(
    universal: torch.Tensor,
    num_heads: int,
    num_layers: int,
    num_outer: int,
    num_tokens: int,
    head_dim: int,
    layout: BlockLayout,
    stream: Optional[torch.cuda.Stream] = None,
) -> List[torch.Tensor]:
    """
    Convert universal [nh, nl, no, nt, hd] tensor → nl*no block-stack tensors.

    Returns list of nl*no tensors.
    """
    ctx = torch.cuda.stream(stream) if stream is not None else _nullctx()
    with ctx:
        # universal: (nh, nl, no, nt, hd) -> (nl, no, nh, nt, hd)
        grid = universal.permute(1, 2, 0, 3, 4).contiguous()
        blocks = []
        for l in range(num_layers):
            for o in range(num_outer):
                chunk = grid[l, o]  # (nh, nt, hd)
                if layout == BlockLayout.NHD:
                    chunk = chunk.permute(1, 0, 2).contiguous()  # -> (nt, nh, hd)
                blocks.append(chunk)
    return blocks


class _NullContext:
    def __enter__(self): return self
    def __exit__(self, *_): pass


def _nullctx():
    return _NullContext()


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

def need_layout_conversion(slice_names_list: Optional[List[List[str]]]) -> bool:
    """
    Return True when the L1 GPU PagedMemory has a multi-dimensional slice_names_list.
    In that case, offloading to lower tiers (L2/L3) should apply a layout conversion
    from block-stack → universal to allow contiguous transfer.
    """
    if slice_names_list is None or len(slice_names_list) == 0:
        return False
    # Only convert when there are actually multiple slice dimensions (e.g. [layers, kv])
    return len(slice_names_list) > 0 and any(len(s) > 1 for s in slice_names_list)


def infer_nhd_dims_from_tensor(
    tensor: torch.Tensor,
    slice_names_list: List[List[str]],
    page_size: int,
) -> Tuple[int, int, int, BlockLayout]:
    """
    Attempt to infer (num_heads, head_dim, num_tokens, block_layout) from a single page slice tensor.

    The tensor here is a single page slice with shape:
        (*slice_shape, page_size, *post_shape)
    or any reduced view after indexing.

    For typical KV-cache usage we assume:
        - slice_shape encodes [num_outer]  (e.g. 2 for K,V)
        - post_shape encodes [num_heads, head_dim] or [num_heads, head_dim] after page_size

    This is a best-effort heuristic; callers should prefer explicit configuration.
    """
    # Flatten everything - we just need total elements per page
    total = tensor.numel()
    # Try to find a factorisation: page_size * num_heads * head_dim == total
    # Simple heuristic: assume head_dim is the last dim of the raw tensor
    shape = tensor.shape
    if len(shape) >= 2:
        head_dim_guess = shape[-1]
        remaining = total // head_dim_guess
        if remaining % page_size == 0:
            num_heads_guess = remaining // page_size
            return num_heads_guess, head_dim_guess, page_size, BlockLayout.NHD
    raise ValueError(
        f"Cannot infer (nh, hd, nt, layout) from tensor shape {tensor.shape} with page_size={page_size}"
    )


def convert_l1_tensor_to_universal(
    tensor: torch.Tensor,
    slice_names_list: List[List[str]],
    page_size: int,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    block_layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """
    Convert an L1 GPU page tensor that uses block-stack layout (slice_names_list encoding
    layer and outer dimensions) to a flat universal layout for efficient transmission.

    Args:
        tensor          : Full page tensor from L1 PagedMemory.
                          Expected shape: (*sub_name_shape, page_size, *slice_shape, *post_shape)
        slice_names_list: The slice_names_list of the PagedMemory (e.g. [['k','v']])
        page_size       : Tokens per page.
        num_heads       : Number of attention heads.  If None, inferred from tensor shape.
        head_dim        : Head dimension.             If None, inferred from tensor shape.
        block_layout    : NHD or HND (token-major or head-major inner layout).
        stream          : CUDA stream (optional).

    Returns:
        Universal tensor with shape (*sub_name_shape, nh, nl, no, nt, hd).
        nl (num_layers) is 1 because PagedMemory already splits by sub_names (layers).
        no is derived from slice_names_list.
    """
    if not need_layout_conversion(slice_names_list):
        return tensor

    # Determine no (outer dim) from slice_names_list[0]
    # Convention: first dim of slice_names_list = [k, v] → no=2
    num_outer = len(slice_names_list[0])
    num_layers = 1  # Within one PagedMemory entry, nl=1 (layers are split across sub_names)

    # Infer num_heads / head_dim if not provided
    # tensor shape: (page_size, *slice_shape, *post_shape)
    # slice_shape = (num_outer, ...)  or single-dim (num_outer,)
    # post_shape = (num_heads, head_dim) for typical KV
    t = tensor
    if t.dim() < 3:
        # Not enough dims to decompose; return as-is
        return tensor

    nt = page_size
    # Heuristic: last two dims are (num_heads, head_dim) when no explicit config
    if num_heads is None or head_dim is None:
        # Shape after page_size and outer: should be (*post_shape)
        total_post = t.numel() // (nt * num_outer)
        # Try square root or explicit configs
        if head_dim is not None:
            num_heads = total_post // head_dim
        elif num_heads is not None:
            head_dim = total_post // num_heads
        else:
            # Last dim is head_dim
            head_dim = t.shape[-1]
            num_heads = total_post // head_dim

    # Reshape tensor to (no, nt, nh, hd) or (no, nh, nt, hd)
    if block_layout == BlockLayout.NHD:
        # t shape: (nt, no, nh, hd) i.e. (page_size, outer_dims, heads, head_dim)
        try:
            t_view = t.reshape(nt, num_outer, num_heads, head_dim)
            # (nt, no, nh, hd) -> (nh, no, nt, hd) -> unsqueeze nl=1 -> (nh, 1, no, nt, hd)
            universal = t_view.permute(2, 1, 0, 3).unsqueeze(1).contiguous()
        except RuntimeError:
            return tensor
    else:  # HND
        # t shape: (no, nh, nt, hd) i.e. (outer_dims, heads, page_size, head_dim)
        try:
            t_view = t.reshape(num_outer, num_heads, nt, head_dim)
            # (no, nh, nt, hd) -> (nh, no, nt, hd) -> unsqueeze nl=1 -> (nh, 1, no, nt, hd)
            universal = t_view.permute(1, 0, 2, 3).unsqueeze(1).contiguous()
        except RuntimeError:
            return tensor

    return universal


def convert_universal_to_l1_tensor(
    universal: torch.Tensor,
    slice_names_list: List[List[str]],
    page_size: int,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    block_layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """
    Inverse of convert_l1_tensor_to_universal.
    Converts universal layout back to block-stack layout for use in L1 GPU tensors.

    Args:
        universal       : Shape (*sub_name_shape, nh, nl, no, nt, hd) or (nh, nl, no, nt, hd).
        slice_names_list: The slice_names_list of the PagedMemory.
        page_size       : Tokens per page.
        num_heads       : Number of attention heads.
        head_dim        : Head dimension.
        block_layout    : NHD or HND.
        stream          : CUDA stream (optional).

    Returns:
        Tensor in block-stack layout matching original L1 format.
    """
    if not need_layout_conversion(slice_names_list):
        return universal

    num_outer = len(slice_names_list[0])
    nt = page_size

    ctx = torch.cuda.stream(stream) if stream is not None else _NullContext()
    with ctx:
        # Detect shape: could be (nh, 1, no, nt, hd) or (nh, nl, no, nt, hd)
        u = universal
        if u.dim() == 5:
            nh, nl, no, nt_dim, hd = u.shape
        elif u.dim() == 4:
            nh, no, nt_dim, hd = u.shape
            nl = 1
            u = u.unsqueeze(1)
        else:
            return universal

        if block_layout == BlockLayout.NHD:
            # (nh, nl, no, nt, hd) -> (nt, no, nh, hd)  [for nl=1]
            block = u.squeeze(1).permute(2, 1, 0, 3).contiguous()
            # shape: (nt, no, nh, hd)
        else:  # HND
            # (nh, nl, no, nt, hd) -> (no, nh, nt, hd)
            block = u.squeeze(1).permute(1, 0, 2, 3).contiguous()

    return block


# ---------------------------------------------------------------------------
# Batched layout conversion for multiple blocks (slots)
# ---------------------------------------------------------------------------

def batch_convert_to_universal(
    tensors: List[torch.Tensor],
    slice_names_list: List[List[str]],
    page_size: int,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    block_layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
) -> List[torch.Tensor]:
    """
    Apply convert_l1_tensor_to_universal to a batch of page tensors.
    Used during L1→L2 offloading when L1 has slice_names_list layout.
    """
    if not need_layout_conversion(slice_names_list):
        return tensors
    ctx = torch.cuda.stream(stream) if stream is not None else _NullContext()
    with ctx:
        return [
            convert_l1_tensor_to_universal(
                t, slice_names_list, page_size, num_heads, head_dim, block_layout, None
            )
            for t in tensors
        ]


def batch_convert_from_universal(
    tensors: List[torch.Tensor],
    slice_names_list: List[List[str]],
    page_size: int,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    block_layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
) -> List[torch.Tensor]:
    """
    Apply convert_universal_to_l1_tensor to a batch of universal tensors.
    Used during L2→L1 uploading when L1 has slice_names_list layout.
    """
    if not need_layout_conversion(slice_names_list):
        return tensors
    ctx = torch.cuda.stream(stream) if stream is not None else _NullContext()
    with ctx:
        return [
            convert_universal_to_l1_tensor(
                t, slice_names_list, page_size, num_heads, head_dim, block_layout, None
            )
            for t in tensors
        ]


# ---------------------------------------------------------------------------
# Kernel-accelerated layout conversion (using tensor_kernels.so when available)
# ---------------------------------------------------------------------------

def _torch_dtype_to_kvbm_int(dtype: torch.dtype) -> int:
    """Return the TensorDataType integer value for a torch dtype."""
    return int(_torch_dtype_to_kvbm(dtype))


def _make_device_ptr_tensor(
    data_ptrs: List[int],
    device: torch.device,
) -> torch.Tensor:
    """
    Pack a list of integer pointer values into a contiguous int64 CUDA tensor
    so the pointer table resides in device-accessible memory.

    The CUDA kernels (``kvbm_kernels_launch_universal_from_block``, etc.) access
    the pointer table from GPU threads, so it **must** live in device memory or
    pinned/registered host memory -- a plain ``ctypes`` array on the heap is not
    reachable by GPU threads and will cause ``cudaErrorIllegalAddress``.
    """
    return torch.tensor(data_ptrs, dtype=torch.int64, device=device)


def _wait_for_cuda_stream_dependencies(
    stream: Optional[torch.cuda.Stream],
    tensors: List[torch.Tensor],
) -> List[torch.cuda.Event]:
    """Order *stream* after current-stream work touching ``tensors``.

    Callers often allocate/fill a tensor on PyTorch's current stream and then
    hand it to a private transfer stream immediately. CUDA streams are not
    implicitly ordered, so synchronizing only the transfer stream can still
    expose an incomplete source (or race a pending destination write).

    The returned events must stay alive until the caller has enqueued its
    operation. ``record_stream`` also tells the caching allocator that
    same-device tensors, including temporary pointer tables used by custom
    kernels, remain in use by the transfer stream.
    """
    if stream is None:
        return []

    stream_device = stream.device
    stream_device_index = (
        stream_device.index if isinstance(stream_device, torch.device)
        else int(stream_device)
    )
    stream_device_index = stream_device_index or 0
    seen_streams = set()
    events: List[torch.cuda.Event] = []
    for tensor in tensors:
        if not tensor.is_cuda:
            continue
        device_index = tensor.device.index or 0
        current = torch.cuda.current_stream(device_index)
        current_key = (device_index, int(current.cuda_stream))
        target_key = (stream_device_index, int(stream.cuda_stream))
        if current_key != target_key and current_key not in seen_streams:
            with torch.cuda.device(device_index):
                event = torch.cuda.Event()
                event.record(current)
            stream.wait_event(event)
            events.append(event)
            seen_streams.add(current_key)
        if device_index == stream_device_index:
            tensor.record_stream(stream)
    return events


def blocks_to_universal_kernel(
    block_tensors: List[torch.Tensor],
    num_heads: int,
    num_layers: int,
    num_outer: int,
    num_tokens: int,
    head_dim: int,
    layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """
    Batch-convert ``nl*no`` block-stack tensors to a single universal
    ``[nh, nl, no, nt, hd]`` tensor.

    When the compiled CUDA library is available, this calls
    ``kvbm_kernels_launch_universal_from_block`` which runs a single fused
    GPU kernel that avoids the O(nl*no) permute/copy loop.

    Falls back to the pure-PyTorch implementation otherwise.

    Args:
        block_tensors : nl*no tensors, each shaped ``(nt, nh, hd)`` (NHD)
                        or ``(nh, nt, hd)`` (HND).  All must be contiguous
                        CUDA tensors with the same dtype.
        num_heads     : Number of attention heads (nh).
        num_layers    : Number of layers (nl).
        num_outer     : Number of outer dims (no, e.g. 2 for K/V).
        num_tokens    : Tokens per page / block (nt).
        head_dim      : Per-head dimension (hd).
        layout        : NHD or HND block-stack layout.
        stream        : Optional CUDA stream.

    Returns:
        Contiguous CUDA tensor shaped ``(nh, nl, no, nt, hd)``.
    """
    lib = _KernelLib.get()

    # Prefer CUDA kernel only for CUDA tensors when lib is available and non-stub
    use_kernel = (
        lib.available
        and len(block_tensors) > 0
        and block_tensors[0].is_cuda
        and not lib.kvbm_kernels_is_stub_build()
    )

    if not use_kernel:
        return _block_to_universal_torch(
            block_tensors, num_heads, num_layers, num_outer, num_tokens, head_dim, layout, stream
        )

    # Allocate the output universal buffer
    dtype = block_tensors[0].dtype
    device = block_tensors[0].device
    universal = torch.empty(
        (num_heads, num_layers, num_outer, num_tokens, head_dim),
        dtype=dtype, device=device
    )

    # num_blocks = 1 here (one KV-cache block); block_ptrs has nl*no entries
    n = len(block_tensors)
    assert n == num_layers * num_outer, (
        f"Expected {num_layers * num_outer} block tensors, got {n}"
    )

    # Ensure all inputs are contiguous
    block_tensors = [t.contiguous() for t in block_tensors]

    # Pointer tables must reside in device-accessible memory so GPU threads can
    # dereference them.  Using a plain ctypes array (host heap) causes
    # cudaErrorIllegalAddress.  Pack into int64 CUDA tensors instead.
    block_ptrs_dev = _make_device_ptr_tensor([t.data_ptr() for t in block_tensors], device)
    univ_ptrs_dev  = _make_device_ptr_tensor([universal.data_ptr()], device)

    _stream = stream or torch.cuda.current_stream(device)
    dependency_events = _wait_for_cuda_stream_dependencies(
        _stream,
        [*block_tensors, universal, block_ptrs_dev, univ_ptrs_dev],
    )
    stream_ptr = ctypes.c_uint64(_stream.cuda_stream)

    ret = lib.kvbm_kernels_launch_universal_from_block(
        ctypes.cast(ctypes.c_void_p(univ_ptrs_dev.data_ptr()),  ctypes.POINTER(ctypes.c_void_p)),
        ctypes.cast(ctypes.c_void_p(block_ptrs_dev.data_ptr()), ctypes.POINTER(ctypes.c_void_p)),
        ctypes.c_size_t(1),                           # num_blocks = 1
        ctypes.c_size_t(num_heads),
        ctypes.c_size_t(num_layers),
        ctypes.c_size_t(num_outer),
        ctypes.c_size_t(num_tokens),
        ctypes.c_size_t(head_dim),
        ctypes.c_int(_torch_dtype_to_kvbm_int(dtype)),
        ctypes.c_int(int(layout)),
        stream_ptr,
    )
    if ret != 0:
        logger.warning(
            f"[layout_kernels] kvbm_kernels_launch_universal_from_block returned CUDA error {ret}; "
            "falling back to PyTorch implementation"
        )
        return _block_to_universal_torch(
            block_tensors, num_heads, num_layers, num_outer, num_tokens, head_dim, layout, stream
        )
    del dependency_events
    return universal


def universal_to_blocks_kernel(
    universal: torch.Tensor,
    num_heads: int,
    num_layers: int,
    num_outer: int,
    num_tokens: int,
    head_dim: int,
    layout: BlockLayout = BlockLayout.NHD,
    stream: Optional[torch.cuda.Stream] = None,
    out_tensors: Optional[List[torch.Tensor]] = None,
) -> List[torch.Tensor]:
    """
    Batch-convert a universal ``[nh, nl, no, nt, hd]`` tensor to
    ``nl*no`` block-stack tensors.

    When the compiled CUDA library is available, calls
    ``kvbm_kernels_launch_block_from_universal``.

    Args:
        universal   : Contiguous CUDA tensor shaped ``(nh, nl, no, nt, hd)``.
        out_tensors : Optional pre-allocated output tensors (nl*no entries).
                      When None, new tensors are allocated.

    Returns:
        List of nl*no contiguous CUDA tensors.
    """
    lib = _KernelLib.get()

    use_kernel = (
        lib.available
        and universal.is_cuda
        and not lib.kvbm_kernels_is_stub_build()
    )

    if not use_kernel:
        return _universal_to_block_torch(
            universal, num_heads, num_layers, num_outer, num_tokens, head_dim, layout, stream
        )

    n = num_layers * num_outer
    dtype  = universal.dtype
    device = universal.device

    if out_tensors is None:
        if layout == BlockLayout.NHD:
            out_tensors = [
                torch.empty((num_tokens, num_heads, head_dim), dtype=dtype, device=device)
                for _ in range(n)
            ]
        else:
            out_tensors = [
                torch.empty((num_heads, num_tokens, head_dim), dtype=dtype, device=device)
                for _ in range(n)
            ]

    universal = universal.contiguous()

    # Pointer tables must be in device-accessible memory (see _make_device_ptr_tensor).
    block_ptrs_dev = _make_device_ptr_tensor([t.data_ptr() for t in out_tensors], device)
    univ_ptrs_dev  = _make_device_ptr_tensor([universal.data_ptr()], device)

    _stream = stream or torch.cuda.current_stream(device)
    dependency_events = _wait_for_cuda_stream_dependencies(
        _stream,
        [universal, *out_tensors, block_ptrs_dev, univ_ptrs_dev],
    )
    stream_ptr = ctypes.c_uint64(_stream.cuda_stream)

    ret = lib.kvbm_kernels_launch_block_from_universal(
        ctypes.cast(ctypes.c_void_p(univ_ptrs_dev.data_ptr()),  ctypes.POINTER(ctypes.c_void_p)),
        ctypes.cast(ctypes.c_void_p(block_ptrs_dev.data_ptr()), ctypes.POINTER(ctypes.c_void_p)),
        ctypes.c_size_t(1),
        ctypes.c_size_t(num_heads),
        ctypes.c_size_t(num_layers),
        ctypes.c_size_t(num_outer),
        ctypes.c_size_t(num_tokens),
        ctypes.c_size_t(head_dim),
        ctypes.c_int(_torch_dtype_to_kvbm_int(dtype)),
        ctypes.c_int(int(layout)),
        stream_ptr,
    )
    if ret != 0:
        logger.warning(
            f"[layout_kernels] kvbm_kernels_launch_block_from_universal returned CUDA error {ret}; "
            "falling back to PyTorch implementation"
        )
        return _universal_to_block_torch(
            universal, num_heads, num_layers, num_outer, num_tokens, head_dim, layout, stream
        )
    del dependency_events
    return out_tensors


def vectorized_copy_kernel(
    src_tensors: List[torch.Tensor],
    dst_tensors: List[torch.Tensor],
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """
    Batch vectorized copy between equal-sized CUDA tensor pairs using
    ``kvbm_kernels_launch_vectorized_copy``.

    Selects the widest safe vector width (16/8/4 bytes) per pair based on
    pointer alignment, which typically outperforms PyTorch's copy_ for
    large homogeneous KV-cache pages.

    Falls back to torch copy_ when the CUDA library is not available or on
    CPU tensors.

    Args:
        src_tensors : Source CUDA tensors (must be contiguous).
        dst_tensors : Destination CUDA tensors (same shape/dtype as src).
        stream      : Optional CUDA stream.  Uses current stream when None.
    """
    assert len(src_tensors) == len(dst_tensors), "src/dst lists must have equal length"
    if len(src_tensors) == 0:
        return

    lib = _KernelLib.get()
    same_cuda_device = (
        all(src.is_cuda and dst.is_cuda for src, dst in
            zip(src_tensors, dst_tensors))
        and len({src.device for src in src_tensors}) == 1
        and len({dst.device for dst in dst_tensors}) == 1
        and src_tensors[0].device == dst_tensors[0].device
    )
    homogeneous_size = all(
        src.nbytes == dst.nbytes == src_tensors[0].nbytes
        for src, dst in zip(src_tensors, dst_tensors)
    )
    use_kernel = (
        lib.available
        and same_cuda_device
        and homogeneous_size
        and not lib.kvbm_kernels_is_stub_build()
    )

    if not use_kernel:
        has_cuda = any(
            src.is_cuda or dst.is_cuda
            for src, dst in zip(src_tensors, dst_tensors)
        )
        if has_cuda:
            cuda_tensor = next(
                tensor
                for pair in zip(src_tensors, dst_tensors)
                for tensor in pair
                if tensor.is_cuda
            )
            device_index = cuda_tensor.device.index or 0
            _stream = stream or torch.cuda.current_stream(device_index)
            dependency_events = _wait_for_cuda_stream_dependencies(
                _stream, [*src_tensors, *dst_tensors])
            context = torch.cuda.stream(_stream)
        else:
            dependency_events = []
            context = _NullContext()
        with context:
            for src, dst in zip(src_tensors, dst_tensors):
                dst.copy_(src, non_blocking=True)
        del dependency_events
        return

    n = len(src_tensors)
    device = src_tensors[0].device
    # Pointer tables must be device-accessible (see _make_device_ptr_tensor).
    src_ptrs_dev = _make_device_ptr_tensor([t.data_ptr() for t in src_tensors], device)
    dst_ptrs_dev = _make_device_ptr_tensor([t.data_ptr() for t in dst_tensors], device)

    _stream = stream or torch.cuda.current_stream(device)
    dependency_events = _wait_for_cuda_stream_dependencies(
        _stream,
        [*src_tensors, *dst_tensors, src_ptrs_dev, dst_ptrs_dev],
    )
    stream_ptr = ctypes.c_uint64(_stream.cuda_stream)
    copy_size = src_tensors[0].nbytes

    ret = lib.kvbm_kernels_launch_vectorized_copy(
        ctypes.cast(ctypes.c_void_p(src_ptrs_dev.data_ptr()), ctypes.POINTER(ctypes.c_void_p)),
        ctypes.cast(ctypes.c_void_p(dst_ptrs_dev.data_ptr()), ctypes.POINTER(ctypes.c_void_p)),
        ctypes.c_size_t(copy_size),
        ctypes.c_int(n),
        stream_ptr,
    )
    if ret != 0:
        logger.warning(
            f"[layout_kernels] kvbm_kernels_launch_vectorized_copy returned CUDA error {ret}; "
            "falling back to torch copy_"
        )
        _stream = stream or torch.cuda.current_stream()
        with torch.cuda.stream(_stream):
            for src, dst in zip(src_tensors, dst_tensors):
                dst.copy_(src, non_blocking=True)
    # Keep event wrappers alive until both the custom-kernel and fallback
    # enqueue paths have consumed their dependencies.
    del dependency_events


# ---------------------------------------------------------------------------
# Kernel-accelerated copy helpers (using tensor_kernels.so when available)
# ---------------------------------------------------------------------------

def is_kernel_available() -> bool:
    """Return True if the compiled CUDA kernel library is loaded and functional."""
    lib = _KernelLib.get()
    if not lib.available:
        return False
    try:
        is_stub = lib.kvbm_kernels_is_stub_build()
        return not is_stub
    except Exception:
        return False


def memcpy_batch_async(
    src_tensors: List[torch.Tensor],
    dst_tensors: List[torch.Tensor],
    stream: torch.cuda.Stream,
    mode: MemcpyBatchMode = MemcpyBatchMode.BatchedWithFallback,
) -> None:
    """
    Batched async copy between equal-sized tensor pairs using the CUDA kernel library.
    Falls back to torch tensor copy_ if the library is not available.

    All tensors must be CUDA tensors of the same size.
    """
    assert len(src_tensors) == len(dst_tensors), "src and dst must have the same length"
    if len(src_tensors) == 0:
        return

    dependency_events = _wait_for_cuda_stream_dependencies(
        stream, [*src_tensors, *dst_tensors])

    lib = _KernelLib.get()
    if not lib.available:
        # Fallback: use PyTorch copy_
        with torch.cuda.stream(stream):
            for src, dst in zip(src_tensors, dst_tensors):
                dst.copy_(src, non_blocking=True)
        del dependency_events
        return

    # Build pointer arrays
    n = len(src_tensors)
    src_ptrs_arr = (ctypes.c_void_p * n)(*[t.data_ptr() for t in src_tensors])
    dst_ptrs_arr = (ctypes.c_void_p * n)(*[t.data_ptr() for t in dst_tensors])
    size_bytes = src_tensors[0].nbytes
    stream_ptr = ctypes.c_uint64(stream.cuda_stream)

    ret = lib.kvbm_kernels_memcpy_batch(
        ctypes.cast(src_ptrs_arr, ctypes.POINTER(ctypes.c_void_p)),
        ctypes.cast(dst_ptrs_arr, ctypes.POINTER(ctypes.c_void_p)),
        ctypes.c_size_t(size_bytes),
        ctypes.c_size_t(n),
        ctypes.c_int(int(mode)),
        stream_ptr,
    )
    if ret != 0:
        logger.warning(
            f"[layout_kernels] kvbm_kernels_memcpy_batch returned CUDA error {ret}; "
            "falling back to torch copy_"
        )
        with torch.cuda.stream(stream):
            for src, dst in zip(src_tensors, dst_tensors):
                dst.copy_(src, non_blocking=True)
    del dependency_events


def memcpy_batch_by_ptr_async(
    src_ptrs: List[int],
    dst_ptrs: List[int],
    sizes: List[int],
    stream: torch.cuda.Stream,
    mode: MemcpyBatchMode = MemcpyBatchMode.BatchedWithFallback,
    sync: bool = False,
    source_device_indices: Optional[List[int]] = None,
) -> None:
    """Enqueue a batch of raw-pointer D2D copies onto *stream* (CUDA).

    Unlike :func:`memcpy_batch_async`, callers pass raw integer device pointers
    plus a per-copy ``sizes`` list, so the source/destination need not be live
    ``torch.Tensor`` objects and copies may differ in size.  This fits the
    same-process self-copy path where the destination is only a ``data_ptr``
    recovered across an RPC boundary.

    The copies are enqueued as a single batched async wave (batched kvbm kernel
    when available, ``cudaMemcpyAsync`` otherwise) — N blocking copies become
    one async wave.  ``cudaMemcpyDefault`` lets the driver resolve same-device
    D2D and cross-device peer copies alike.

    Parameters
    ----------
    sync:
        When ``True``, ``stream.synchronize()`` is called at the end so the copy
        wave has fully landed on return (the caller can then safely expose the
        destination buffers).  When ``False`` (default) the function only
        enqueues; the caller owns synchronisation.
    source_device_indices:
        Devices whose current streams may have produced the raw sources.  When
        omitted, wait on every visible CUDA device because raw pointers carry
        no PyTorch device metadata.

    NPU is intentionally unsupported here — the kvbm kernels are CUDA-only and
    the Ascend runtime needs ``aclrtMemcpyAsync``; NPU keeps its synchronous
    path in the caller.
    """
    assert len(src_ptrs) == len(dst_ptrs) == len(sizes), (
        "src_ptrs, dst_ptrs and sizes must have the same length"
    )
    if not src_ptrs:
        return

    stream_device = stream.device
    target_device_index = (
        stream_device.index if isinstance(stream_device, torch.device)
        else int(stream_device)
    )
    target_device_index = target_device_index or 0
    dependency_devices = (
        set(range(torch.cuda.device_count()))
        if source_device_indices is None
        else {int(index) for index in source_device_indices}
    )
    dependency_devices.add(target_device_index)
    dependency_events: List[torch.cuda.Event] = []
    target_key = (target_device_index, int(stream.cuda_stream))
    for device_index in sorted(dependency_devices):
        current = torch.cuda.current_stream(device_index)
        if (device_index, int(current.cuda_stream)) == target_key:
            continue
        with torch.cuda.device(device_index):
            event = torch.cuda.Event()
            event.record(current)
        stream.wait_event(event)
        dependency_events.append(event)

    lib = _KernelLib.get()
    stream_ptr = ctypes.c_uint64(stream.cuda_stream)

    # Prefer the kvbm batch kernel: it copies a single size per launch, so group
    # equal-sized copies into buckets and launch one kernel per bucket.
    if lib.available and mode != MemcpyBatchMode.FallbackOnly:
        from collections import defaultdict
        buckets: Dict[int, List[int]] = defaultdict(list)
        for idx, sz in enumerate(sizes):
            buckets[sz].append(idx)

        failed_indices: List[int] = []
        for size_bytes, idxs in buckets.items():
            n = len(idxs)
            src_arr = (ctypes.c_void_p * n)(*[src_ptrs[i] for i in idxs])
            dst_arr = (ctypes.c_void_p * n)(*[dst_ptrs[i] for i in idxs])
            ret = lib.kvbm_kernels_memcpy_batch(
                ctypes.cast(src_arr, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.cast(dst_arr, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.c_size_t(size_bytes),
                ctypes.c_size_t(n),
                ctypes.c_int(int(mode)),
                stream_ptr,
            )
            if ret != 0:
                logger.warning(
                    f"[layout_kernels] kvbm_kernels_memcpy_batch returned CUDA "
                    f"error {ret} for size={size_bytes} n={n}; falling back to "
                    "cudaMemcpyAsync"
                )
                failed_indices.extend(idxs)

        retry_indices = failed_indices
    else:
        retry_indices = list(range(len(src_ptrs)))

    # Fallback: enqueue per-copy cudaMemcpyAsync (still async on *stream*).
    if retry_indices:
        cudart = _CudartLib.get()
        if cudart is None:
            raise RuntimeError(
                "memcpy_batch_by_ptr_async fallback requires libcudart "
                "(kvbm kernel unavailable and cudaMemcpyAsync unbindable)"
            )
        _MemcpyDefault = 4  # cudaMemcpyDefault
        _stream_handle = ctypes.c_void_p(stream.cuda_stream)
        for i in retry_indices:
            err = cudart.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptrs[i]), ctypes.c_void_p(src_ptrs[i]),
                ctypes.c_size_t(sizes[i]), _MemcpyDefault, _stream_handle,
            )
            if err != 0:
                raise RuntimeError(
                    f"cudaMemcpyAsync failed error={err} "
                    f"dst={dst_ptrs[i]} src={src_ptrs[i]} nbytes={sizes[i]}"
                )

    if sync:
        stream.synchronize()
    del dependency_events


def batch_copy_local(
    buffers: List[int],
    peer_buffer_addresses: List[int],
    lengths: List[int],
    devices: List[torch.device],
) -> int:
    """Same-process batched memcpy — the local counterpart of
    ``TransferEngine.batch_transfer_sync``.

    Signature mirrors ``batch_transfer_sync(buffers, peer_buffer_addresses,
    lengths)`` so callers can swap the same three parallel lists between the
    cross-host (transfer engine) and same-process paths; the only extra input
    is ``devices`` — the source ``torch.device`` per copy — used to pick the
    right runtime memcpy backend.  ``buffers`` are source ``data_ptr`` ints,
    ``peer_buffer_addresses`` are destination ``data_ptr`` ints, ``lengths``
    are byte counts.

    Copies are grouped by ``(backend, device_index)``:

    * **CUDA** groups go through :func:`memcpy_batch_by_ptr_async` on a
      dedicated per-device stream (batched kvbm kernel when available,
      ``cudaMemcpyAsync`` otherwise), then a single ``stream.synchronize()`` per
      device — N blocking copies become one async wave, and distinct devices
      overlap on their own copy engines without threads.
    * **NPU** groups use synchronous ``aclrtMemcpy`` (kvbm is CUDA-only and
      Ascend async memcpy is deferred).
    * **CPU** groups use ``ctypes.memmove``.

    Fully synchronous: blocks until every copy has landed, so the cross-process
    reader sees complete data on return.  Returns 0 on success; raises
    ``RuntimeError`` on any copy failure.
    """
    assert len(buffers) == len(peer_buffer_addresses) == len(lengths) == len(devices), (
        "buffers, peer_buffer_addresses, lengths and devices must have the same length"
    )
    if not buffers:
        return 0

    # ---- group indices by (backend, device_index) ----
    from collections import defaultdict
    groups: Dict[Tuple[str, Optional[int]], List[int]] = defaultdict(list)
    for i, dev in enumerate(devices):
        backend = dev.type
        dev_idx = dev.index if backend != "cpu" else None
        groups[(backend, dev_idx)].append(i)

    for (backend, dev_idx), idxs in groups.items():
        if backend == "npu":
            import torch_npu  # noqa: F401 — ensures acl.rt is available
            if dev_idx is not None:
                torch.npu.set_device(dev_idx)
            _ACL_MEMCPY_DEFAULT = 0
            for i in idxs:
                err = torch_npu._npu_acl.rt.memcpy(
                    peer_buffer_addresses[i], lengths[i],
                    buffers[i], lengths[i], _ACL_MEMCPY_DEFAULT,
                )
                if err != 0:
                    raise RuntimeError(
                        f"aclrtMemcpy failed error={err} device={dev_idx} "
                        f"dst={peer_buffer_addresses[i]} src={buffers[i]} "
                        f"nbytes={lengths[i]}"
                    )
        elif backend == "cpu":
            for i in idxs:
                ctypes.memmove(peer_buffer_addresses[i], buffers[i], lengths[i])
        else:  # cuda — batched async on a dedicated per-device copy stream
            _dev_ctx = (torch.cuda.device(dev_idx)
                        if dev_idx is not None else _NullContext())
            with _dev_ctx:
                copy_stream = torch.cuda.Stream()
                stream_device = copy_stream.device
                source_device_index = (
                    stream_device.index
                    if isinstance(stream_device, torch.device)
                    else int(stream_device)
                )
                memcpy_batch_by_ptr_async(
                    src_ptrs=[buffers[i] for i in idxs],
                    dst_ptrs=[peer_buffer_addresses[i] for i in idxs],
                    sizes=[lengths[i] for i in idxs],
                    stream=copy_stream,
                    sync=True,
                    source_device_indices=[source_device_index or 0],
                )
    return 0


# ---------------------------------------------------------------------------
# CUDA kernel compilation helpers
# ---------------------------------------------------------------------------

import subprocess
import shutil
import sys


def build_kernels(
    output_dir: Optional[str] = None,
    cuda_arch: Optional[str] = None,
    cuda_archs: Optional[List[str]] = None,
    stub_only: bool = False,
    verbose: bool = False,
) -> str:
    """
    Compile ``tensor_kernels.cu`` (and optionally link ``stubs.c``) into a
    shared library ``tensor_kernels.so`` placed in *output_dir*.

    This function can be called at runtime (e.g. in a ``__main__`` block or
    from a setup script) to produce the shared library that ``_KernelLib``
    will subsequently load.

    Args:
        output_dir : Directory where the compiled ``tensor_kernels.so`` is
                     written.  Defaults to the same directory as this file.
        cuda_arch  : Single SM architecture code (e.g. ``"80"`` for A100).
                     Kept for backward compatibility; prefer *cuda_archs*.
        cuda_archs : List of SM architecture codes for a multi-arch build,
                     e.g. ``["80", "86", "90"]``.  When both *cuda_arch* and
                     *cuda_archs* are supplied they are merged.
                     Defaults to ``["80"]`` when neither is given.
        stub_only  : When True, compile only ``stubs.c`` into a shared
                     library.  Useful on CPU-only build machines where nvcc
                     is unavailable – the resulting library satisfies ctypes
                     imports and returns ``is_stub_build() == True``.
        verbose    : Print compiler commands and output.

    Returns:
        Absolute path to the compiled shared library.

    Raises:
        RuntimeError : If compilation fails.
        FileNotFoundError : If the source files cannot be found.
    """
    this_dir    = os.path.dirname(os.path.abspath(__file__))
    # Sources live alongside this module (this_dir *is* the kernels package
    # dir); do not append another "kernels" segment or the paths gain a
    # spurious kernels/kernels/ level.
    kernels_dir = this_dir
    cu_src   = os.path.join(kernels_dir, "tensor_kernels.cu")
    stub_src = os.path.join(kernels_dir, "stubs.c")

    if output_dir is None:
        output_dir = this_dir
    os.makedirs(output_dir, exist_ok=True)

    out_so = os.path.join(output_dir, "tensor_kernels.so")

    # ------------------------------------------------------------------
    # Stub-only path: compile stubs.c with gcc/cc
    # ------------------------------------------------------------------
    if stub_only:
        if not os.path.isfile(stub_src):
            raise FileNotFoundError(f"stubs.c not found at {stub_src}")

        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            raise RuntimeError(
                "Neither 'gcc' nor 'cc' found in PATH; cannot build stub library."
            )

        cmd = [
            cc,
            "-O2", "-fPIC", "-shared",
            stub_src,
            "-o", out_so,
        ]
        _run_build_cmd(cmd, verbose=verbose, label="stub build")
        logger.info(f"[layout_kernels] Stub library built: {out_so}")
        # Invalidate cached loader so next call re-discovers the new .so
        _KernelLib._instance = None
        return out_so

    # ------------------------------------------------------------------
    # CUDA path: compile tensor_kernels.cu with nvcc
    # ------------------------------------------------------------------
    # Merge cuda_arch (legacy single string) and cuda_archs (new list)
    all_archs: List[str] = list(cuda_archs or [])
    if cuda_arch:
        all_archs.append(cuda_arch)
    if not all_archs:
        all_archs = ["80"]
    # Normalise: strip dots/leading-zeros, deduplicate, sort
    all_archs = sorted(set(
        a.replace(".", "").lstrip("0") or "80" for a in all_archs
    ))

    if not os.path.isfile(cu_src):
        raise FileNotFoundError(f"tensor_kernels.cu not found at {cu_src}")

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc not found in PATH.  Install the CUDA toolkit or set "
            "stub_only=True to build without CUDA support."
        )

    # Infer CUDA include dir from nvcc location
    cuda_home = _detect_cuda_home(nvcc)
    cuda_include = os.path.join(cuda_home, "include") if cuda_home else None

    lowest  = min(all_archs, key=lambda x: int(x))
    highest = max(all_archs, key=lambda x: int(x))

    cmd = [
        nvcc,
        # Virtual arch for forward-compatibility PTX fallback
        f"-arch=compute_{lowest}",
        "--compiler-options", "-fPIC",
        "--shared",
        "-O3",
        "--expt-relaxed-constexpr",
        "-DNDEBUG",
    ]
    # One real cubin per target architecture
    for arch in all_archs:
        cmd += [f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    # Embed PTX for highest SM so future GPUs can JIT-compile
    cmd += [f"-gencode=arch=compute_{highest},code=compute_{highest}"]

    if cuda_include and os.path.isdir(cuda_include):
        cmd += ["-I", cuda_include]
    cmd += [cu_src, "-o", out_so]

    arch_str = ", ".join(f"sm_{a}" for a in all_archs)
    _run_build_cmd(cmd, verbose=verbose, label=f"CUDA build ({arch_str})")
    logger.info(f"[layout_kernels] CUDA kernel library built: {out_so}")
    # Invalidate cached loader
    _KernelLib._instance = None
    return out_so


def _run_build_cmd(cmd: List[str], verbose: bool, label: str) -> None:
    """Run a subprocess command, raising RuntimeError on failure."""
    if verbose:
        print(f"[build_kernels] {label}: {' '.join(cmd)}", flush=True)
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if verbose or result.returncode != 0:
        print(result.stdout, end="", flush=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"[build_kernels] {label} failed (exit {result.returncode}).\n"
            f"Command: {' '.join(cmd)}\n"
            f"Output:\n{result.stdout}"
        )


def _detect_cuda_home(nvcc_path: str) -> Optional[str]:
    """Infer CUDA_HOME from the nvcc binary location."""
    # nvcc is typically at <cuda_home>/bin/nvcc
    nvcc_dir = os.path.dirname(os.path.abspath(nvcc_path))
    candidate = os.path.dirname(nvcc_dir)
    if os.path.isdir(os.path.join(candidate, "include")):
        return candidate
    for p in ["/usr/local/cuda", "/usr/cuda"]:
        if os.path.isdir(os.path.join(p, "include")):
            return p
    return None


# ---------------------------------------------------------------------------
# CLI entry point:  python layout_kernels.py [--stub] [--arch 80] [--verbose]
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Compile tensor_kernels.cu into tensor_kernels.so"
    )
    parser.add_argument(
        "--stub", action="store_true",
        help="Build stub-only library (no nvcc required)",
    )
    parser.add_argument(
        "--arch", dest="archs", nargs="+", default=["80"], metavar="SM",
        help="One or more CUDA SM architecture codes, e.g. --arch 80 90 (default: 80)",
    )
    parser.add_argument(
        "--output-dir", default=None, metavar="DIR",
        help="Output directory for the compiled .so (default: same as this file)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print compiler commands and output",
    )
    args = parser.parse_args()

    try:
        so_path = build_kernels(
            output_dir=args.output_dir,
            cuda_archs=args.archs,
            stub_only=args.stub,
            verbose=args.verbose,
        )
        print(f"Built: {so_path}")
        sys.exit(0)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
