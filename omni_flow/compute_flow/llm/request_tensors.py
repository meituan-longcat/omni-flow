"""Engine-independent tensor contracts for request feedback and graph staging.

Only tensor schema, validation and copying live here. Request slots, overlap
indices, completion and resource ownership belong to the engine adapter and
the shared native runtime respectively. Importing this module loads no engine.
"""
import dataclasses
from typing import Any, Dict, Iterable, Mapping, Optional

import torch


@dataclasses.dataclass(frozen=True)
class FeedbackTensorSpec:
    """Fixed-width row contract shared by overlap and CUDA Graph staging."""

    name: str
    dtype: torch.dtype
    dim: int
    fill_value: Any = 0

    def __post_init__(self):
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "dim", int(self.dim))
        if not self.name:
            raise ValueError("feedback tensor name must not be empty")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"feedback tensor {self.name!r} has invalid dtype")
        if self.dim <= 0:
            raise ValueError(f"feedback tensor {self.name!r} has invalid dim")


def _validate_tensor_for_spec(
    *, tensor: torch.Tensor, spec: FeedbackTensorSpec, rows: int,
    device: Optional[torch.device] = None, owner: str,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{owner} {spec.name!r} must be a torch.Tensor")
    expected = (int(rows), spec.dim)
    if tuple(tensor.shape) != expected:
        raise ValueError(
            f"{owner} {spec.name!r} shape {tuple(tensor.shape)} != {expected}"
        )
    if tensor.dtype != spec.dtype:
        raise ValueError(
            f"{owner} {spec.name!r} dtype {tensor.dtype} != {spec.dtype}"
        )
    if device is not None and tensor.device != device:
        raise ValueError(
            f"{owner} {spec.name!r} device {tensor.device} != {device}"
        )


def stage_cuda_graph_inputs(
    dst: Mapping[str, torch.Tensor],
    src: Mapping[str, torch.Tensor],
    *,
    raw_rows: int,
    capture_rows: int,
    specs: Iterable[FeedbackTensorSpec],
) -> Dict[str, torch.Tensor]:
    """Stage one batch into fixed-address CUDA Graph input buffers.

    Every captured field and padding row is initialized on every replay.
    Validation is completed before the first write, preventing a failed batch
    from contaminating a later replay with a half-updated input set.
    """

    raw_rows = int(raw_rows)
    capture_rows = int(capture_rows)
    if raw_rows < 0 or capture_rows < raw_rows:
        raise ValueError(
            f"invalid CUDA Graph rows: raw={raw_rows}, capture={capture_rows}"
        )
    specs = tuple(specs)
    for spec in specs:
        destination = dst.get(spec.name)
        if destination is None:
            raise ValueError(f"missing CUDA Graph destination {spec.name!r}")
        if not isinstance(destination, torch.Tensor):
            raise TypeError(
                f"CUDA Graph destination {spec.name!r} must be a torch.Tensor"
            )
        if destination.ndim != 2:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} rank mismatch"
            )
        if destination.shape[1] != spec.dim:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} dim "
                f"{destination.shape[1]} != {spec.dim}"
            )
        if destination.shape[0] < capture_rows:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} capacity "
                f"{destination.shape[0]} < {capture_rows}"
            )
        if destination.dtype != spec.dtype:
            raise ValueError(
                f"CUDA Graph destination {spec.name!r} dtype "
                f"{destination.dtype} != {spec.dtype}"
            )
        source = src.get(spec.name)
        if source is None:
            raise ValueError(
                f"missing required CUDA Graph input {spec.name!r}"
            )
        _validate_tensor_for_spec(
            tensor=source,
            spec=spec,
            rows=raw_rows,
            device=destination.device,
            owner="CUDA Graph input",
        )

    result = {}
    for spec in specs:
        destination = dst[spec.name][:capture_rows]
        if raw_rows:
            destination[:raw_rows].copy_(src[spec.name], non_blocking=True)
        if raw_rows < capture_rows:
            destination[raw_rows:].fill_(spec.fill_value)
        result[spec.name] = destination
    return result
