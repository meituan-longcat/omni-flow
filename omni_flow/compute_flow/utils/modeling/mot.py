# SPDX-License-Identifier: Apache-2.0
"""Engine-neutral dual-route numerical primitives.

SGLang classes remain available through lazy compatibility exports. Selecting
an SG numerical class explicitly loads its adapter; pure Torch helpers do not.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
from torch import nn


logger = logging.getLogger(__name__)


class ContinuousMRotaryEmbedding(nn.Module):
    """Weightless 3-D mRoPE supporting fractional temporal positions.

    SGLang's table-backed mRoPE is ideal for ordinary integer token positions,
    but world models may align video and action streams at different frame
    rates.  Their temporal coordinates are therefore fractional.  This module
    computes the same Qwen3-VL interleaved frequencies directly instead of
    treating a floating-point coordinate as a cache-table index.
    """

    def __init__(self, head_dim: int, base: float, mrope_section) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.mrope_section = tuple(int(value) for value in mrope_section)
        if self.head_dim % 2 or sum(self.mrope_section) != self.head_dim // 2:
            raise ValueError(
                "continuous mRoPE sections must sum to half the head dimension"
            )
        inv_freq = 1.0 / (
            float(base)
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError("continuous mRoPE positions must have shape [3, N]")
        frequencies = (
            positions.to(device=self.inv_freq.device, dtype=torch.float32)[..., None]
            * self.inv_freq[None, None]
        )
        interleaved = frequencies[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            stop = self.mrope_section[axis] * 3
            interleaved[:, offset:stop:3] = frequencies[
                axis, :, offset:stop:3
            ]
        phase = torch.cat((interleaved, interleaved), dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    @staticmethod
    def _rotate_half(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply_rotary(self, value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        original_shape = value.shape
        value = value.reshape(value.shape[0], -1, self.head_dim)
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        result = value * cos + self._rotate_half(value) * sin
        return result.reshape(original_shape)

    def forward(self, positions, query, key):
        cos, sin = self._cos_sin(positions, query.dtype)
        return self._apply_rotary(query, cos, sin), self._apply_rotary(key, cos, sin)


class MoTTimestepEmbedder(nn.Module):
    """Shared sinusoidal timestep MLP used by BAGEL and Lance."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = int(frequency_embedding_size)
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32)
            / half
        )
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = timestep.reshape(-1).float()
        frequencies = self.frequencies
        if frequencies.device != timestep.device or frequencies.dtype != torch.float32:
            frequencies = frequencies.to(device=timestep.device, dtype=torch.float32)
        phase = timestep[:, None] * frequencies[None]
        frequency_embedding = torch.cat(
            (torch.cos(phase), torch.sin(phase)), dim=-1
        )
        # Keep the numerically sensitive sinusoid construction in FP32, then
        # match the loaded projection weights. Native SGLang models are loaded
        # directly in BF16 and do not wrap this scheduler-bypass path in
        # autocast, unlike the upstream eager inference loop.
        projection = self.mlp[0]
        return self.mlp(
            frequency_embedding.to(
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
        )


def route_select(route_mask: torch.Tensor, ordinary, generation):
    """Select rows from two route tensors without changing their token order."""
    return torch.where(route_mask.reshape(-1, 1), generation, ordinary)


from omni_flow.compute_flow.defaults import (
    MOT_SLICE_PARTITION_CACHE_MAX as _SLICE_PARTITION_CACHE_MAX,
)

_SLICE_PARTITION_CACHE: dict[
    tuple[int, tuple[tuple[int, int], ...], str], "_RouteRowPartition"
] = {}


@dataclass(frozen=True, slots=True)
class _RouteRowPartition:
    """One mask-derived row partition reused by every decoder layer."""

    ordinary: torch.Tensor
    generation: torch.Tensor
    row_count: int

    @classmethod
    def from_mask(cls, mask: torch.Tensor) -> "_RouteRowPartition | None":
        # nonzero has data-dependent output sizes and synchronizes with the
        # host. A captured graph must instead evaluate fixed-shape routes and
        # select by the live mask on every replay, never freeze a partition.
        from omni_flow.compute_flow.utils.device import is_current_stream_capturing
        if is_current_stream_capturing(mask.device):
            return None
        flat = mask.reshape(-1).bool()
        return cls(
            torch.nonzero(~flat, as_tuple=False).reshape(-1),
            torch.nonzero(flat, as_tuple=False).reshape(-1),
            int(flat.numel()),
        )

    @classmethod
    def from_generation_slices(
        cls,
        row_count: int,
        generation_slices,
        device: torch.device,
    ) -> "_RouteRowPartition | None":
        row_count = int(row_count)
        if row_count < 0:
            raise ValueError("row_count must be non-negative")
        dev = torch.device(device)
        from omni_flow.compute_flow.utils.device import is_current_stream_capturing
        if is_current_stream_capturing(dev):
            return None
        normalized: list[tuple[int, int]] = []
        prev_end = 0
        for item in generation_slices:
            start, end = int(item[0]), int(item[1])
            if not (prev_end <= start <= end <= row_count):
                raise ValueError(
                    f"invalid generation slice [{start}, {end}) for row_count={row_count}"
                )
            if start < end:
                normalized.append((start, end))
                prev_end = end
        key = (row_count, tuple(normalized), str(dev))
        cached = _SLICE_PARTITION_CACHE.get(key)
        if cached is not None:
            return cached
        ordinary_parts: list[torch.Tensor] = []
        generation_parts: list[torch.Tensor] = []
        cursor = 0
        for start, end in normalized:
            if cursor < start:
                ordinary_parts.append(torch.arange(cursor, start, dtype=torch.long))
            generation_parts.append(torch.arange(start, end, dtype=torch.long))
            cursor = end
        if cursor < row_count:
            ordinary_parts.append(torch.arange(cursor, row_count, dtype=torch.long))
        if len(ordinary_parts) > 1:
            ordinary = torch.cat(ordinary_parts)
        elif ordinary_parts:
            ordinary = ordinary_parts[0]
        else:
            ordinary = torch.empty(0, dtype=torch.long)
        if len(generation_parts) > 1:
            generation = torch.cat(generation_parts)
        elif generation_parts:
            generation = generation_parts[0]
        else:
            generation = torch.empty(0, dtype=torch.long)
        if dev.type != "cpu":
            ordinary = ordinary.to(device=dev, non_blocking=True)
            generation = generation.to(device=dev, non_blocking=True)
        partition = cls(ordinary.contiguous(), generation.contiguous(), row_count)
        if len(_SLICE_PARTITION_CACHE) >= _SLICE_PARTITION_CACHE_MAX:
            _SLICE_PARTITION_CACHE.pop(next(iter(_SLICE_PARTITION_CACHE)))
        _SLICE_PARTITION_CACHE[key] = partition
        return partition


def route_module_select(
    route_mask: torch.Tensor,
    ordinary_module: nn.Module,
    generation_module: nn.Module,
    value: torch.Tensor,
    *,
    capture_row_independent: bool = False,
    route_indices: (
        tuple[torch.Tensor, torch.Tensor] | _RouteRowPartition | None
    ) = None,
) -> torch.Tensor:
    """Select row-preserving, row-independent route modules by a live mask.

    MoT diffusion batches are commonly almost entirely generation tokens, but
    evaluating both dense MLPs over the full batch and selecting afterwards
    doubles their dominant GEMM work.  Indices may be computed once by the
    outer model and reused in every decoder layer. During CUDA Graph capture,
    both routes use fixed shapes and selection remains device-side at replay.
    Capture requires an explicit row-independence contract: neither module may
    reduce, normalize, quantize or maintain mutable state across input rows.
    """

    mask = route_mask.reshape(-1).bool()
    if value.ndim < 1 or int(value.shape[0]) != int(mask.numel()):
        raise ValueError("route mask/value rows do not match")
    def tensor_output(module: nn.Module, rows: torch.Tensor) -> torch.Tensor:
        output = module(rows)
        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("dual-route module must return a tensor")
        if output.ndim < 1 or int(output.shape[0]) != int(rows.shape[0]):
            raise ValueError("dual-route module must preserve its assigned rows")
        if output.device != rows.device:
            raise ValueError("dual-route module output must remain on the input device")
        return output

    from omni_flow.compute_flow.utils.device import is_current_stream_capturing
    if is_current_stream_capturing(mask.device):
        if not capture_row_independent:
            raise ValueError("CUDA Graph routing requires row-independent modules")
        if route_indices is not None:
            raise ValueError("CUDA Graph routing requires a live mask, not explicit row indices")
        if mask.device != value.device:
            raise ValueError("route mask must remain on the value device")
        ordinary = tensor_output(ordinary_module, value)
        generation = tensor_output(generation_module, value)
        if ordinary.shape != generation.shape:
            raise ValueError("dual-route module output shapes do not match")
        if ordinary.dtype != generation.dtype or ordinary.device != generation.device:
            raise ValueError("dual-route module outputs must share dtype and device")
        # Broadcast across any trailing dimensions while keeping row count
        # fixed. Both routes must preserve rows and have no cross-row state.
        shape = (mask.numel(),) + (1,) * (ordinary.ndim - 1)
        return torch.where(mask.reshape(shape), generation, ordinary)

    trusted_partition = isinstance(route_indices, _RouteRowPartition)
    if route_indices is None:
        route_indices = _RouteRowPartition.from_mask(mask)
        trusted_partition = True
    if trusted_partition:
        ordinary_indices = route_indices.ordinary
        generation_indices = route_indices.generation
        if route_indices.row_count != int(value.shape[0]):
            raise ValueError("route partition/value rows do not match")
    else:
        ordinary_indices, generation_indices = route_indices
    for name, indices in (
        ("ordinary", ordinary_indices),
        ("generation", generation_indices),
    ):
        if (
            not torch.is_tensor(indices)
            or indices.ndim != 1
            or indices.dtype != torch.long
            or indices.device != value.device
        ):
            raise ValueError(
                f"{name} route indices must be a rank-1 int64 tensor on "
                "the value device"
            )
    if int(ordinary_indices.numel() + generation_indices.numel()) != int(
        value.shape[0]
    ):
        raise ValueError(
            "route indices must cover every value row exactly once"
            f" (ordinary={int(ordinary_indices.numel())},"
            f" generation={int(generation_indices.numel())},"
            f" rows={int(value.shape[0])}, mask_numel={int(mask.numel())},"
            f" mask_sum={int(mask.sum().item())}, trusted={trusted_partition})"
        )
    if not trusted_partition:
        # Raw external tuples get a strict semantic check. The model hot path
        # uses one mask-derived partition object, avoiding this GPU comparison
        # and synchronization in every decoder layer.
        expected = _RouteRowPartition.from_mask(mask)
        if not (
            torch.equal(ordinary_indices, expected.ordinary)
            and torch.equal(generation_indices, expected.generation)
        ):
            raise ValueError("route indices must match the route mask exactly")

    if int(ordinary_indices.numel()) == 0:
        return tensor_output(generation_module, value)
    if int(generation_indices.numel()) == 0:
        return tensor_output(ordinary_module, value)

    ordinary = tensor_output(
        ordinary_module, value.index_select(0, ordinary_indices)
    )
    generation = tensor_output(
        generation_module, value.index_select(0, generation_indices)
    )
    if tuple(ordinary.shape[1:]) != tuple(generation.shape[1:]):
        raise ValueError("dual-route module output shapes do not match")
    if ordinary.dtype != generation.dtype or ordinary.device != generation.device:
        raise ValueError("dual-route module outputs must share dtype and device")
    output = torch.empty(
        (value.shape[0], *ordinary.shape[1:]),
        dtype=ordinary.dtype,
        device=ordinary.device,
    )
    output.index_copy_(0, ordinary_indices, ordinary)
    output.index_copy_(0, generation_indices, generation)
    return output


__all__ = [
    "DualRouteAttention",
    "DualRouteDecoderLayer",
    "DualRouteMLP",
    "DualRouteModel",
    "FP32RMSNorm",
    "MoTTimestepEmbedder",
    "map_dual_route_weight_name",
    "route_module_select",
    "route_select",
]


_SGLANG_EXPORTS = frozenset(('FP32RMSNorm', '_make_rms_norm', 'map_dual_route_weight_name', 'DualRouteMLP', 'DualRouteAttention', 'DualRouteDecoderLayer', 'DualRouteModel'))


def __getattr__(name):
    if name in _SGLANG_EXPORTS:
        from . import sglang_mot as mot
        value = getattr(mot, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
