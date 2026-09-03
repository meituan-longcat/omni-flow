# SPDX-License-Identifier: Apache-2.0
"""Fail-closed MiniMax H3 transformer weight/schema audit.

The audit proves that a checkpoint matches the native leaf ABI before a
multi-gigabyte load begins.  It reads safetensors headers only and has no model
or distributed-runtime dependency.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from omni_flow.compute_flow.diffusion_v2.identity import FrozenParams, stable_digest
from .checkpoint import H3CheckpointError, H3CheckpointInventory


@dataclass(frozen=True, slots=True)
class H3TransformerArchitecture:
    hidden_size: int
    num_layers: int
    num_refiner_layers: int
    num_attention_heads: int
    attention_head_dim: int
    ffn_dim: int
    video_in_channels: int
    audio_in_channels: int
    text_dim: int
    time_embed_dim: int
    patch_size: tuple[int, int, int]

    @property
    def attention_width(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_file(cls, path: Path) -> "H3TransformerArchitecture":
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise H3CheckpointError(f"cannot read transformer config: {path}") from exc
        if not isinstance(config, dict):
            raise H3CheckpointError("transformer config must be an object")
        if config.get("_class_name") != "MiniMaxH3Transformer3DModel":
            raise H3CheckpointError("unexpected H3 transformer class")
        names = {
            "hidden_size": "hidden_size",
            "num_layers": "num_layers",
            "num_refiner_layers": "num_refiner_layers",
            "num_attention_heads": "num_attention_heads",
            "attention_head_dim": "attention_head_dim",
            "ffn_dim": "ffn_dim",
            "video_in_channels": "in_channels",
            "audio_in_channels": "audio_in_channels",
            "text_dim": "text_dim",
            "time_embed_dim": "time_embed_dim",
        }
        values: dict[str, int] = {}
        for target, source in names.items():
            value = config.get(source)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise H3CheckpointError(f"transformer config {source} is invalid")
            values[target] = value
        patch_size = config.get("patch_size")
        if (
            not isinstance(patch_size, list)
            or len(patch_size) != 3
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in patch_size
            )
        ):
            raise H3CheckpointError("transformer patch_size is invalid")
        architecture = cls(**values, patch_size=tuple(patch_size))
        if architecture.patch_size != (1, 2, 2):
            raise H3CheckpointError("native H3 leaf supports only patch_size 1x2x2")
        return architecture


@dataclass(frozen=True, slots=True)
class H3TransformerAudit:
    variant: str
    component_id: str
    architecture: H3TransformerArchitecture
    tensor_count: int
    parameter_count: int
    logical_weight_bytes: int
    adaln_parameter_count: int
    adaln_weight_bytes: int
    tensor_parallel_size: int
    local_weight_lower_bound_bytes: int
    local_weight_upper_bound_bytes: int
    dtypes: tuple[str, ...]
    schema_digest: str

    @property
    def adaln_fraction(self) -> float:
        return self.adaln_weight_bytes / self.logical_weight_bytes

    def to_dict(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "component_id": self.component_id,
            "architecture": {
                "hidden_size": self.architecture.hidden_size,
                "num_layers": self.architecture.num_layers,
                "num_refiner_layers": self.architecture.num_refiner_layers,
                "num_attention_heads": self.architecture.num_attention_heads,
                "attention_head_dim": self.architecture.attention_head_dim,
                "attention_width": self.architecture.attention_width,
                "ffn_dim": self.architecture.ffn_dim,
                "video_in_channels": self.architecture.video_in_channels,
                "audio_in_channels": self.architecture.audio_in_channels,
                "text_dim": self.architecture.text_dim,
                "time_embed_dim": self.architecture.time_embed_dim,
                "patch_size": list(self.architecture.patch_size),
            },
            "tensor_count": self.tensor_count,
            "parameter_count": self.parameter_count,
            "logical_weight_bytes": self.logical_weight_bytes,
            "adaln_parameter_count": self.adaln_parameter_count,
            "adaln_weight_bytes": self.adaln_weight_bytes,
            "adaln_fraction": self.adaln_fraction,
            "tensor_parallel_size": self.tensor_parallel_size,
            "local_weight_lower_bound_bytes": self.local_weight_lower_bound_bytes,
            "local_weight_upper_bound_bytes": self.local_weight_upper_bound_bytes,
            "dtypes": list(self.dtypes),
            "schema_digest": self.schema_digest,
        }


def _tensor_headers(directory: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - required deployment dependency
        raise RuntimeError("H3 weight audit requires safetensors") from exc
    result: dict[str, tuple[tuple[int, ...], str]] = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as stream:
            for name in stream.keys():
                if name in result:
                    raise H3CheckpointError(f"duplicate transformer tensor: {name}")
                value = stream.get_slice(name)
                result[name] = (tuple(value.get_shape()), value.get_dtype())
    if not result:
        raise H3CheckpointError("transformer has no safetensors headers")
    return result


def _require_shape(
    tensors: dict[str, tuple[tuple[int, ...], str]],
    name: str,
    expected: tuple[int, ...],
) -> None:
    try:
        actual = tensors[name][0]
    except KeyError as exc:
        raise H3CheckpointError(f"transformer tensor is missing: {name}") from exc
    if actual != expected:
        raise H3CheckpointError(
            f"transformer tensor {name} shape {actual} != expected {expected}"
        )


def audit_h3_transformer(
    inventory: H3CheckpointInventory,
    variant: str,
    *,
    tensor_parallel_size: int,
) -> H3TransformerAudit:
    if not isinstance(inventory, H3CheckpointInventory):
        raise TypeError("inventory must be H3CheckpointInventory")
    if (
        isinstance(tensor_parallel_size, bool)
        or not isinstance(tensor_parallel_size, int)
        or tensor_parallel_size < 1
    ):
        raise H3CheckpointError("tensor_parallel_size must be positive")
    component_id = {
        "fl2va": "h3.dit.fl2va",
        "ref2va": "h3.dit.ref2va",
    }.get(variant)
    if component_id is None:
        raise H3CheckpointError(f"unknown H3 variant: {variant!r}")
    component = inventory.component(component_id)
    directory = Path(inventory.model_root) / component.source_partition
    architecture = H3TransformerArchitecture.from_file(directory / "config.json")
    if architecture.num_attention_heads % tensor_parallel_size:
        raise H3CheckpointError("attention heads are not divisible by TP size")
    for name, width in (
        ("attention width", architecture.attention_width),
        ("FFN width", architecture.ffn_dim),
    ):
        if width % tensor_parallel_size:
            raise H3CheckpointError(f"{name} is not divisible by TP size")
    tensors = _tensor_headers(directory)
    hidden = architecture.hidden_size
    attention = architecture.attention_width
    ffn = architecture.ffn_dim
    time_width = architecture.time_embed_dim
    required_root = {
        "proj_in.weight": (hidden, architecture.video_in_channels * 4),
        "proj_in.bias": (hidden,),
        "audio_proj_in.weight": (hidden, architecture.audio_in_channels),
        "audio_proj_in.bias": (hidden,),
        "context_embedder.weight": (hidden, architecture.text_dim),
        "context_embedder.bias": (hidden,),
        "proj_out.weight": (architecture.video_in_channels * 4, hidden),
        "proj_out.bias": (architecture.video_in_channels * 4,),
        "audio_proj_out.weight": (architecture.audio_in_channels, hidden),
        "audio_proj_out.bias": (architecture.audio_in_channels,),
        "norm_out.norm.weight": (hidden,),
        "norm_out.linear.weight": (2 * hidden, time_width),
        "norm_out.linear.bias": (2 * hidden,),
    }
    for name, shape in required_root.items():
        _require_shape(tensors, name, shape)
    for layer in range(architecture.num_layers):
        prefix = f"transformer_blocks.{layer}"
        shapes = {
            f"{prefix}.attn.to_q.weight": (attention, hidden),
            f"{prefix}.attn.to_k.weight": (attention, hidden),
            f"{prefix}.attn.to_v.weight": (attention, hidden),
            f"{prefix}.attn.to_out.0.weight": (hidden, attention),
            f"{prefix}.attn.norm_q.weight": (architecture.attention_head_dim,),
            f"{prefix}.attn.norm_k.weight": (architecture.attention_head_dim,),
            f"{prefix}.ff.net.0.proj.weight": (2 * ffn, hidden),
            f"{prefix}.ff.net.2.weight": (hidden, ffn),
            f"{prefix}.norm1.weight": (hidden,),
            f"{prefix}.norm2.weight": (hidden,),
            f"{prefix}.adaln_proj.linear.weight": (18 * hidden, time_width),
            f"{prefix}.adaln_proj.linear.bias": (18 * hidden,),
        }
        for name, shape in shapes.items():
            _require_shape(tensors, name, shape)
    for layer in range(architecture.num_refiner_layers):
        prefix = f"token_refiner.refiner_blocks.{layer}"
        shapes = {
            f"{prefix}.attn.to_q.weight": (attention, hidden),
            f"{prefix}.attn.to_k.weight": (attention, hidden),
            f"{prefix}.attn.to_v.weight": (attention, hidden),
            f"{prefix}.attn.to_out.0.weight": (hidden, attention),
            f"{prefix}.ff.net.0.proj.weight": (2 * ffn, hidden),
            f"{prefix}.ff.net.2.weight": (hidden, ffn),
        }
        for name, shape in shapes.items():
            _require_shape(tensors, name, shape)

    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
    parameter_count = 0
    logical_bytes = 0
    adaln_parameters = 0
    adaln_bytes = 0
    local_weight_bytes = 0
    sharded_suffixes = (
        ".attn.to_q.weight",
        ".attn.to_k.weight",
        ".attn.to_v.weight",
        ".attn.to_out.0.weight",
        ".ff.net.0.proj.weight",
        ".ff.net.2.weight",
    )
    for name, (shape, dtype) in tensors.items():
        try:
            element_bytes = dtype_bytes[dtype]
        except KeyError as exc:
            raise H3CheckpointError(f"unsupported transformer dtype: {dtype}") from exc
        parameters = math.prod(shape)
        nbytes = parameters * element_bytes
        parameter_count += parameters
        logical_bytes += nbytes
        if ".adaln_proj." in name:
            adaln_parameters += parameters
            adaln_bytes += nbytes
        sharded = (
            name.endswith(sharded_suffixes)
            or ".adaln_proj.linear." in name
            or name.startswith("norm_out.linear.")
        )
        local_weight_bytes += (
            nbytes // tensor_parallel_size if sharded else nbytes
        )
    if logical_bytes != component.logical_weight_bytes:
        raise H3CheckpointError(
            "safetensors headers disagree with checkpoint index total_size"
        )
    schema_digest = stable_digest(
        "diffusion-v2/minimax-h3/transformer-schema",
        variant,
        tensor_parallel_size,
        tuple(sorted((name, shape, dtype) for name, (shape, dtype) in tensors.items())),
    )
    # The lower bound assumes every tensor shards perfectly.  The native H3 TP
    # operator keeps small roots/norms replicated while sharding attention,
    # FFN, AdaLN and output modulation; its exact current footprint is retained
    # in the historical upper-bound field for schema compatibility.
    lower = math.ceil(logical_bytes / tensor_parallel_size)
    upper = local_weight_bytes
    return H3TransformerAudit(
        variant,
        component_id,
        architecture,
        len(tensors),
        parameter_count,
        logical_bytes,
        adaln_parameters,
        adaln_bytes,
        tensor_parallel_size,
        lower,
        upper,
        tuple(sorted({dtype for _, dtype in tensors.values()})),
        schema_digest,
    )


def audit_summary(audit: H3TransformerAudit) -> FrozenParams:
    return FrozenParams(audit.to_dict())


__all__ = (
    "H3TransformerArchitecture",
    "H3TransformerAudit",
    "audit_h3_transformer",
    "audit_summary",
)
