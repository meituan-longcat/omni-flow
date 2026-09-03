# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-to-parameter loading and tensor-parallel shard metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .parallel import TensorParallelContext


@dataclass(frozen=True)
class ParameterShard:
    """Describe how a full checkpoint tensor maps to a rank-local parameter.

    ``parts`` represents packed tensors such as Q/K/V or gate/up.  Each part is
    split independently before the local pieces are concatenated.
    """

    dim: int
    world_size: int
    rank: int
    parts: Tuple[int, ...] = ()

    def extract(self, tensor: torch.Tensor) -> torch.Tensor:
        dim = self.dim % tensor.ndim
        if self.parts:
            if sum(self.parts) != tensor.shape[dim]:
                raise ValueError(
                    f"packed shard parts {self.parts} do not cover dimension "
                    f"size {tensor.shape[dim]}"
                )
            chunks = []
            offset = 0
            for size in self.parts:
                if size % self.world_size:
                    raise ValueError(
                        f"packed part size {size} is not divisible by "
                        f"TP world_size={self.world_size}"
                    )
                local_size = size // self.world_size
                chunks.append(
                    tensor.narrow(dim, offset + self.rank * local_size, local_size)
                )
                offset += size
            return torch.cat(chunks, dim=dim).contiguous()

        size = tensor.shape[dim]
        if size % self.world_size:
            raise ValueError(
                f"checkpoint dimension {dim} with size {size} is not divisible "
                f"by TP world_size={self.world_size}"
            )
        local_size = size // self.world_size
        return tensor.narrow(dim, self.rank * local_size, local_size).contiguous()


def mark_parameter_shard(
    parameter: nn.Parameter,
    *,
    dim: int,
    context: TensorParallelContext,
    parts: Sequence[int] = (),
) -> nn.Parameter:
    """Attach backend-neutral TP metadata used by loading and weight sharing."""
    spec = ParameterShard(dim, context.world_size, context.rank, tuple(parts))
    parameter._omni_flow_shard = spec
    parameter._omni_flow_tp_world_size = context.world_size
    parameter._omni_flow_tp_rank = context.rank
    # SGLang uses these attributes and shared_weight_v2 already understands
    # them.  Keeping the convention also makes custom checkpoint loaders work.
    if dim == 0:
        parameter.output_dim = dim
    else:
        parameter.input_dim = dim
    return parameter


def load_parameter(parameter: nn.Parameter, checkpoint_tensor: torch.Tensor) -> None:
    """Copy a full or already-local checkpoint tensor into ``parameter``."""
    source = checkpoint_tensor
    spec = getattr(parameter, "_omni_flow_shard", None)
    vocab_size = getattr(parameter, "_omni_flow_vocab_size", None)
    if (
        vocab_size is not None
        and spec is not None
        and tuple(source.shape) != tuple(parameter.shape)
    ):
        if source.ndim != parameter.ndim or source.shape[1:] != parameter.shape[1:]:
            raise ValueError("vocabulary checkpoint shape does not match embedding")
        if source.shape[0] != vocab_size:
            raise ValueError(
                f"expected vocabulary size {vocab_size}, got {source.shape[0]}"
            )
        local_size = parameter.shape[0]
        start = spec.rank * local_size
        end = min(start + local_size, vocab_size)
        padded = source.new_zeros(parameter.shape)
        if end > start:
            padded[: end - start].copy_(source[start:end])
        source = padded
    if tuple(source.shape) != tuple(parameter.shape) and spec is not None:
        source = spec.extract(source)
    if tuple(source.shape) != tuple(parameter.shape):
        raise ValueError(
            f"weight shape mismatch: checkpoint={tuple(checkpoint_tensor.shape)}, "
            f"local={tuple(parameter.shape)}"
        )
    with torch.no_grad():
        parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype))


def load_parameter_part(
    parameter: nn.Parameter,
    checkpoint_tensor: torch.Tensor,
    *,
    part_index: int,
) -> None:
    """Copy one checkpoint tensor into a packed TP parameter partition.

    This is used by checkpoints that store Q/K/V or gate/up separately while
    the runtime module owns one fused ``ColumnParallelLinear`` parameter.
    """

    spec = getattr(parameter, "_omni_flow_shard", None)
    if spec is None or not spec.parts:
        raise ValueError("parameter does not declare packed shard parts")
    if not 0 <= part_index < len(spec.parts):
        raise IndexError(f"packed part index out of range: {part_index}")
    dim = spec.dim % parameter.ndim
    full_part_size = spec.parts[part_index]
    if checkpoint_tensor.shape[dim] != full_part_size:
        raise ValueError(
            f"checkpoint packed part has size {checkpoint_tensor.shape[dim]}, "
            f"expected {full_part_size}"
        )
    if full_part_size % spec.world_size:
        raise ValueError(
            f"packed part size {full_part_size} is not divisible by "
            f"TP world_size={spec.world_size}"
        )
    local_size = full_part_size // spec.world_size
    source = checkpoint_tensor.narrow(
        dim, spec.rank * local_size, local_size
    ).contiguous()
    local_offset = sum(size // spec.world_size for size in spec.parts[:part_index])
    destination = parameter.narrow(dim, local_offset, local_size)
    if tuple(source.shape) != tuple(destination.shape):
        raise ValueError(
            f"packed part shape mismatch: checkpoint={tuple(source.shape)}, "
            f"local={tuple(destination.shape)}"
        )
    with torch.no_grad():
        destination.copy_(source.to(device=parameter.device, dtype=parameter.dtype))


def load_named_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]] | Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
    name_mapper: Optional[Callable[[str], Optional[str]]] = None,
) -> set[str]:
    """Load named tensors while applying each parameter's declared TP shard.

    A mapper may rename a checkpoint key or return ``None`` to skip it.  Model
    specific transforms remain in the model implementation; this function owns
    only generic name resolution, sharding and copying.
    """
    parameters = dict(module.named_parameters())
    items = weights.items() if isinstance(weights, Mapping) else weights
    loaded: set[str] = set()
    unexpected: list[str] = []
    for source_name, tensor in items:
        name = name_mapper(source_name) if name_mapper else source_name
        if name is None:
            continue
        parameter = parameters.get(name)
        if parameter is None:
            unexpected.append(name)
            continue
        load_parameter(parameter, tensor)
        loaded.add(name)

    if strict:
        missing = sorted(set(parameters) - loaded)
        if missing or unexpected:
            raise RuntimeError(
                f"weight load mismatch: missing={missing}, "
                f"unexpected={sorted(unexpected)}"
            )
    return loaded


__all__ = [
    "ParameterShard",
    "load_named_weights",
    "load_parameter",
    "load_parameter_part",
    "mark_parameter_shard",
]
