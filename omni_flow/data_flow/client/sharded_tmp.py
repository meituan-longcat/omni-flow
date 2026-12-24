"""Centralized Data Flow GPU tmp-buffer sharding, padding, cache-key, and local-slice helper.

Shared by all Compute Flow engines (SGLang, TokenSpeed, Diffusion, custom Roles):
- Plans axis-0 row sharding across multiple accelerator tmp pools (with optional
  even-row padding / alignment to cap per-device peak memory).
- Provides least-used device selection for small tensors below the sharding threshold.
- Generates collision-free ``key + part`` cache keys matching the Rust SDK contract.
- Exposes ``ShardedTmpHandle`` & ``read_sharded_tmp_range`` as one uniform interface
  for reading any logical slice ``[row_start, row_end)`` without leaking pad rows.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

DEFAULT_SHARDED_TMP_MIN_BYTES = 4 * 1024 * 1024
SHARDED_TMP_META_VERSION = 1


@dataclass(frozen=True)
class ShardSpec:
    shard_index: int
    device: str
    row_start: int
    row_end: int
    padded_rows: int = 0
    pad_rows: int = 0
    pool: Optional[str] = None
    name: Optional[str] = None
    cache_key: Optional[str] = None

    @property
    def valid_rows(self) -> int:
        return max(0, self.row_end - self.row_start)

    @property
    def physical_rows(self) -> int:
        return self.padded_rows if self.padded_rows > 0 else self.valid_rows

    def to_meta_dict(self) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "shard_index": self.shard_index,
            "device": self.device,
            "row_start": self.row_start,
            "row_end": self.row_end,
            "valid_rows": self.valid_rows,
            "padded_rows": self.physical_rows,
            "pad_rows": max(0, self.physical_rows - self.valid_rows),
        }
        if self.pool is not None:
            entry["pool"] = self.pool
        if self.name is not None:
            entry["name"] = self.name
        if self.cache_key is not None:
            entry["cache_key"] = self.cache_key
        return entry

    @classmethod
    def from_meta_dict(cls, data: Mapping[str, Any]) -> "ShardSpec":
        row_start = int(data["row_start"])
        row_end = int(data["row_end"])
        valid = max(0, row_end - row_start)
        padded = int(data.get("padded_rows", valid))
        pad = int(data.get("pad_rows", max(0, padded - valid)))
        return cls(
            shard_index=int(data["shard_index"]),
            device=str(data["device"]),
            row_start=row_start,
            row_end=row_end,
            padded_rows=padded,
            pad_rows=pad,
            pool=None if data.get("pool") is None else str(data["pool"]),
            name=None if data.get("name") is None else str(data["name"]),
            cache_key=None if data.get("cache_key") is None else str(data["cache_key"]),
        )


@dataclass(frozen=True)
class ShardedTmpMeta:
    """Canonical mapping metadata describing shard-to-row/device/pool/key correspondence."""

    shape: Tuple[int, ...]
    dtype: str
    shards: Tuple[ShardSpec, ...]
    axis: int = 0
    row_bytes: int = 0
    base_cache_key: Optional[str] = None
    version: int = SHARDED_TMP_META_VERSION

    @property
    def total_rows(self) -> int:
        return int(self.shape[0]) if self.shape else 0

    @property
    def num_shards(self) -> int:
        return len(self.shards)

    def plan_range(self, row_start: int, row_end: int) -> List["GatherSlice"]:
        if row_start < 0 or row_end < row_start or row_end > self.total_rows:
            raise ValueError(
                f"requested range [{row_start}, {row_end}) out of bounds [0, {self.total_rows})"
            )
        return plan_gather_slices(self.shards, row_start, row_end)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "version": self.version,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "axis": self.axis,
            "total_rows": self.total_rows,
            "row_bytes": self.row_bytes,
            "num_shards": self.num_shards,
            "shards": [shard.to_meta_dict() for shard in self.shards],
        }
        if self.base_cache_key is not None:
            payload["base_cache_key"] = self.base_cache_key
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShardedTmpMeta":
        version = int(data.get("version", SHARDED_TMP_META_VERSION))
        if version != SHARDED_TMP_META_VERSION:
            raise ValueError(f"unsupported sharded tmp meta version: {version}")
        axis = int(data.get("axis", 0))
        if axis != 0:
            raise ValueError(f"unsupported sharded tmp axis: {axis}")
        shape = tuple(int(dim) for dim in data["shape"])
        shards = tuple(ShardSpec.from_meta_dict(entry) for entry in data["shards"])
        return cls(
            shape=shape,
            dtype=str(data.get("dtype", "")),
            shards=shards,
            axis=axis,
            row_bytes=int(data.get("row_bytes", 0)),
            base_cache_key=(
                None if data.get("base_cache_key") is None else str(data["base_cache_key"])
            ),
            version=version,
        )


@dataclass(frozen=True)
class GatherSlice:
    shard_index: int
    source_device: str
    local_row_start: int
    local_row_end: int
    dst_row_start: int
    dst_row_end: int


def plan_even_row_shards(
    total_rows: int,
    target_devices: Sequence[str],
    *,
    pad_to_even: bool = False,
    row_align: int = 1,
) -> List[ShardSpec]:
    """Evenly partition ``[0, total_rows)`` across ``target_devices`` along axis 0.

    When ``pad_to_even=True`` or ``row_align > 1``, each shard records both its
    exact logical range ``[row_start, row_end)`` and its padded physical row count.
    """
    if not target_devices:
        raise ValueError("sharded tmp plan requires at least one target device")
    if total_rows < 0:
        raise ValueError(f"total_rows must be non-negative, got {total_rows}")
    if total_rows == 0:
        return []
    align = max(1, int(row_align))
    n = len(target_devices)
    base, rem = divmod(total_rows, n)
    uniform_rows = (
        math.ceil(math.ceil(total_rows / n) / align) * align if pad_to_even else 0
    )
    shards: List[ShardSpec] = []
    cursor = 0
    for idx, device in enumerate(target_devices):
        count = base + (1 if idx < rem else 0)
        if count == 0:
            continue
        padded = max(uniform_rows, count) if pad_to_even else math.ceil(count / align) * align
        shards.append(
            ShardSpec(
                shard_index=len(shards),
                device=str(device),
                row_start=cursor,
                row_end=cursor + count,
                padded_rows=padded,
                pad_rows=padded - count,
            )
        )
        cursor += count
    return shards


def choose_least_used_device(free_bytes_by_device: Mapping[str, int]) -> str:
    """Select the device with the highest free bytes (deterministic order on ties)."""
    if not free_bytes_by_device:
        raise ValueError("free_bytes_by_device cannot be empty")
    best_device = ""
    best_free = -1
    for device, free_bytes in free_bytes_by_device.items():
        val = int(free_bytes)
        if val > best_free:
            best_free = val
            best_device = str(device)
    return best_device


def resolve_local_role_reuse_device(
    *,
    same_local_mm: bool,
    source_pool: Optional[str],
    role_pool_by_device: Mapping[str, str],
) -> Optional[str]:
    """Priority-0 fast path matching Rust ``resolve_local_role_reuse_device``.

    If the source tensor already lives on the same local MM and in a pool owned
    by the current role's allowed devices, reuse that device directly without
    scanning all cards or re-sharding.
    """
    if not same_local_mm or not source_pool:
        return None
    for device, pool in role_pool_by_device.items():
        if pool == source_pool:
            return str(device)
    return None


def _normalize_cache_base_key(base_key: str) -> str:
    trimmed = str(base_key).strip()
    if not trimmed or "\x00" in trimmed:
        raise ValueError("tmp cache base key must be non-empty without NUL bytes")
    if len(trimmed) <= 200:
        return trimmed
    return "sha256:" + hashlib.sha256(trimmed.encode("utf-8")).hexdigest()


def sharded_tmp_cache_key(
    base_key: str,
    shard_index: int,
    num_shards: int,
    row_start: int,
    row_end: int,
    padded_rows: int,
    pool_or_device: str,
) -> str:
    """Canonical ``key + part`` cache key matching Rust ``sharded_tmp_cache_key``."""
    if num_shards <= 0 or not (0 <= shard_index < num_shards) or row_end < row_start or not pool_or_device:
        raise ValueError("invalid sharded tmp cache key parameters")
    norm = _normalize_cache_base_key(base_key)
    key = f"{norm}:part:{shard_index}/{num_shards}:{row_start}-{row_end}:p{padded_rows}:{pool_or_device}"
    if len(key) > 512:
        raise ValueError("sharded tmp cache key exceeds 512-byte MM limit")
    return key


def plan_gather_slices(
    shards: Sequence[ShardSpec], row_start: int, row_end: int
) -> List[GatherSlice]:
    """Compute exact shard slices needed to assemble ``[row_start, row_end)``."""
    if row_start < 0 or row_end < row_start:
        raise ValueError(f"invalid gather range [{row_start}, {row_end})")
    if row_start == row_end:
        return []
    slices: List[GatherSlice] = []
    covered = row_start
    for shard in shards:
        if shard.row_end <= row_start or shard.row_start >= row_end:
            continue
        left = max(shard.row_start, row_start)
        right = min(shard.row_end, row_end)
        if left != covered:
            raise ValueError("sharded tmp layout has a gap or unsorted shards")
        slices.append(
            GatherSlice(
                shard_index=shard.shard_index,
                source_device=shard.device,
                local_row_start=left - shard.row_start,
                local_row_end=right - shard.row_start,
                dst_row_start=left - row_start,
                dst_row_end=right - row_start,
            )
        )
        covered = right
    if covered != row_end:
        raise ValueError(
            f"requested range [{row_start}, {row_end}) exceeds sharded coverage (covered={covered})"
        )
    return slices


def write_sharded_tmp_tensor(
    tensor: torch.Tensor,
    target_devices: Sequence[str],
    *,
    pad_to_even: bool = False,
    row_align: int = 1,
) -> Tuple[List[ShardSpec], List[torch.Tensor]]:
    """Split ``tensor`` along axis 0 and copy each shard to its target device."""
    if tensor.ndim < 1:
        raise ValueError("sharded tmp tensor requires at least 1 dimension")
    shards = plan_even_row_shards(
        int(tensor.shape[0]),
        target_devices,
        pad_to_even=pad_to_even,
        row_align=row_align,
    )
    buffers: List[torch.Tensor] = []
    for shard in shards:
        part = tensor[shard.row_start : shard.row_end]
        target = torch.device(shard.device)
        if shard.pad_rows > 0:
            buf = torch.zeros(
                (shard.physical_rows, *tensor.shape[1:]),
                dtype=tensor.dtype,
                device=target,
            )
            buf[: shard.valid_rows].copy_(part, non_blocking=True)
            part = buf
        elif part.device != target:
            part = part.to(device=target, non_blocking=True)
        else:
            part = part.contiguous()
        buffers.append(part)
    return shards, buffers


def write_sharded_tmp_handle(
    tensor: torch.Tensor,
    target_devices: Sequence[str],
    *,
    pad_to_even: bool = False,
    row_align: int = 1,
    base_cache_key: Optional[str] = None,
    pool_by_device: Optional[Mapping[str, str]] = None,
) -> "ShardedTmpHandle":
    """Shard ``tensor`` across ``target_devices`` and return a handle with full mapping meta."""
    shards, buffers = write_sharded_tmp_tensor(
        tensor,
        target_devices,
        pad_to_even=pad_to_even,
        row_align=row_align,
    )
    num_shards = len(shards)
    enriched: List[ShardSpec] = []
    for shard in shards:
        pool = pool_by_device.get(shard.device) if pool_by_device else None
        part_key = (
            sharded_tmp_cache_key(
                base_cache_key,
                shard.shard_index,
                num_shards,
                shard.row_start,
                shard.row_end,
                shard.physical_rows,
                pool or shard.device,
            )
            if base_cache_key
            else None
        )
        enriched.append(
            ShardSpec(
                shard_index=shard.shard_index,
                device=shard.device,
                row_start=shard.row_start,
                row_end=shard.row_end,
                padded_rows=shard.physical_rows,
                pad_rows=shard.pad_rows,
                pool=pool,
                cache_key=part_key,
            )
        )
    tail_elems = 1
    for dim in tensor.shape[1:]:
        tail_elems *= int(dim)
    meta = ShardedTmpMeta(
        shape=tuple(int(d) for d in tensor.shape),
        dtype=str(tensor.dtype),
        shards=tuple(enriched),
        row_bytes=tail_elems * tensor.element_size(),
        base_cache_key=base_cache_key,
    )
    return ShardedTmpHandle(enriched, buffers, meta=meta)


def stitch_from_meta(
    meta: ShardedTmpMeta | Mapping[str, Any],
    shard_tensors: Sequence[torch.Tensor] | Mapping[int, torch.Tensor] | Mapping[str, torch.Tensor],
    *,
    row_start: Optional[int] = None,
    row_end: Optional[int] = None,
    target_device: str | torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stitch a full tensor or ``[row_start, row_end)`` slice from mapping meta + shard tensors."""
    resolved_meta = meta if isinstance(meta, ShardedTmpMeta) else ShardedTmpMeta.from_dict(meta)
    handle = ShardedTmpHandle.from_meta(resolved_meta, shard_tensors)
    start = 0 if row_start is None else int(row_start)
    end = resolved_meta.total_rows if row_end is None else int(row_end)
    return handle.read_range(start, end, target_device=target_device, out=out)


def read_sharded_tmp_range(
    shards: Sequence[ShardSpec],
    shard_tensors: Sequence[torch.Tensor],
    row_start: int,
    row_end: int,
    *,
    target_device: str | torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``[row_start, row_end)`` from sharded buffers onto ``target_device``."""
    if len(shards) != len(shard_tensors):
        raise ValueError("shard spec count differs from shard tensor count")
    slices = plan_gather_slices(shards, row_start, row_end)
    target = torch.device(target_device)
    if not slices:
        if out is not None:
            return out[:0]
        if not shard_tensors:
            raise ValueError("cannot infer dtype/shape from empty shards without out buffer")
        shape = (0, *shard_tensors[0].shape[1:])
        return torch.empty(shape, dtype=shard_tensors[0].dtype, device=target)
    if out is not None:
        needed = row_end - row_start
        if int(out.shape[0]) < needed:
            raise ValueError("destination buffer is smaller than requested gather range")
        dst = out[:needed]
        for sl in slices:
            src = shard_tensors[sl.shard_index][sl.local_row_start : sl.local_row_end]
            dst[sl.dst_row_start : sl.dst_row_end].copy_(src, non_blocking=True)
        return dst
    parts = []
    for sl in slices:
        src = shard_tensors[sl.shard_index][sl.local_row_start : sl.local_row_end]
        if src.device != target:
            src = src.to(device=target, non_blocking=True)
        parts.append(src)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


class ShardedTmpHandle:
    """Unified Compute-facing reader for sharded or single-device tmp tensors.

    Exposes a single ``read_range(row_start, row_end, target_device=..., out=...)``
    API and canonical ``meta`` mapping descriptor regardless of whether the
    backing tensor is sharded across multiple GPUs (with or without trailing
    padding) or resides intact on a single device.
    """

    __slots__ = ("_shards", "_buffers", "_total_rows", "_meta")

    def __init__(
        self,
        shards: Sequence[ShardSpec],
        buffers: Sequence[torch.Tensor],
        *,
        total_rows: int | None = None,
        meta: ShardedTmpMeta | None = None,
    ) -> None:
        if len(shards) != len(buffers):
            raise ValueError("shard spec count differs from buffer count")
        self._shards = tuple(shards)
        self._buffers = tuple(buffers)
        if total_rows is not None:
            self._total_rows = int(total_rows)
        elif meta is not None:
            self._total_rows = meta.total_rows
        else:
            self._total_rows = self._shards[-1].row_end if self._shards else 0
        if meta is None:
            tail_shape = tuple(int(d) for d in self._buffers[0].shape[1:]) if self._buffers else ()
            dtype_str = str(self._buffers[0].dtype) if self._buffers else ""
            row_bytes = (
                math.prod(tail_shape) * self._buffers[0].element_size()
                if self._buffers
                else 0
            )
            meta = ShardedTmpMeta(
                shape=(self._total_rows, *tail_shape),
                dtype=dtype_str,
                shards=self._shards,
                row_bytes=row_bytes,
            )
        self._meta = meta

    @classmethod
    def from_single(cls, tensor: torch.Tensor) -> "ShardedTmpHandle":
        rows = int(tensor.shape[0]) if tensor.ndim >= 1 else 0
        spec = ShardSpec(
            shard_index=0,
            device=str(tensor.device),
            row_start=0,
            row_end=rows,
            padded_rows=rows,
            pad_rows=0,
        )
        return cls((spec,), (tensor,), total_rows=rows)

    @classmethod
    def from_meta(
        cls,
        meta: ShardedTmpMeta | Mapping[str, Any],
        shard_tensors: Sequence[torch.Tensor] | Mapping[int, torch.Tensor] | Mapping[str, torch.Tensor],
    ) -> "ShardedTmpHandle":
        """Construct a handle from canonical mapping metadata + shard buffers (list or dict by index/cache_key/name/device)."""
        resolved_meta = meta if isinstance(meta, ShardedTmpMeta) else ShardedTmpMeta.from_dict(meta)
        if isinstance(shard_tensors, Mapping):
            ordered: List[torch.Tensor] = []
            for shard in resolved_meta.shards:
                buf = None
                for candidate in (shard.shard_index, shard.cache_key, shard.name, shard.device):
                    if candidate is not None and candidate in shard_tensors:
                        buf = shard_tensors[candidate]
                        break
                if buf is None:
                    raise KeyError(
                        f"missing shard buffer for shard_index={shard.shard_index} "
                        f"(device={shard.device!r}, cache_key={shard.cache_key!r})"
                    )
                ordered.append(buf)
            return cls(resolved_meta.shards, ordered, total_rows=resolved_meta.total_rows, meta=resolved_meta)
        return cls(resolved_meta.shards, shard_tensors, total_rows=resolved_meta.total_rows, meta=resolved_meta)

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def shards(self) -> Tuple[ShardSpec, ...]:
        return self._shards

    @property
    def buffers(self) -> Tuple[torch.Tensor, ...]:
        return self._buffers

    @property
    def meta(self) -> ShardedTmpMeta:
        return self._meta

    def to_meta_dict(self) -> Dict[str, Any]:
        return self._meta.to_dict()

    def plan_range(self, row_start: int, row_end: int) -> List[GatherSlice]:
        return self._meta.plan_range(row_start, row_end)

    def assemble(
        self,
        *,
        target_device: str | torch.device,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stitch the full logical tensor ``[0, total_rows)`` onto ``target_device``."""
        return self.read_range(0, self._total_rows, target_device=target_device, out=out)

    def read_range(
        self,
        row_start: int,
        row_end: int,
        *,
        target_device: str | torch.device,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather logical slice ``[row_start, row_end)`` onto ``target_device``."""
        if row_start < 0 or row_end < row_start or row_end > self._total_rows:
            raise ValueError(
                f"requested range [{row_start}, {row_end}) out of bounds [0, {self._total_rows})"
            )
        return read_sharded_tmp_range(
            self._shards,
            self._buffers,
            row_start,
            row_end,
            target_device=target_device,
            out=out,
        )
