# SPDX-License-Identifier: Apache-2.0
"""Pinned checkpoint manifests and component-selective load plans."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from pathlib import Path, PurePosixPath

from ..artifacts import normalize_dtype
from ..components import ComponentLoadSpec
from ..identity import stable_digest
from ..transforms import ModuleTransformPlan


class CheckpointContractError(ValueError):
    """Raised when checkpoint identity or tensor coverage is ambiguous."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise CheckpointContractError(f"{name} must be a non-empty token")
    return value


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise CheckpointContractError(f"{name} must be a BLAKE2b-256 digest")
    return value


class CheckpointFormat(str, Enum):
    SAFETENSORS = "safetensors"
    PYTORCH_BIN = "bin"
    PYTORCH_PT = "pt"


@dataclass(frozen=True, slots=True)
class CheckpointShard:
    path: str
    nbytes: int
    content_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise CheckpointContractError("checkpoint shard path must be non-empty")
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or str(path) != self.path:
            raise CheckpointContractError(
                "checkpoint shard path must be canonical relative"
            )
        if (
            isinstance(self.nbytes, bool)
            or not isinstance(self.nbytes, int)
            or self.nbytes <= 0
        ):
            raise CheckpointContractError("checkpoint shard nbytes must be positive")
        _digest(self.content_digest, "checkpoint shard content_digest")


@dataclass(frozen=True, slots=True)
class CheckpointTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    shard_path: str
    byte_offset: int
    nbytes: int

    def __post_init__(self) -> None:
        _token(self.name, "checkpoint tensor name")
        if isinstance(self.shape, (str, bytes, bytearray)):
            raise CheckpointContractError("checkpoint tensor shape must be a sequence")
        shape = tuple(self.shape)
        if not shape or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in shape
        ):
            raise CheckpointContractError(
                "checkpoint tensor shape must contain non-negative integers"
            )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        shard = PurePosixPath(self.shard_path)
        if shard.is_absolute() or ".." in shard.parts or str(shard) != self.shard_path:
            raise CheckpointContractError(
                "tensor shard_path must be canonical relative"
            )
        for name in ("byte_offset", "nbytes"):
            value = getattr(self, name)
            minimum = 0 if name == "byte_offset" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise CheckpointContractError(f"tensor {name} is invalid")
        element_sizes = {
            "bool": 1,
            "uint8": 1,
            "int8": 1,
            "int16": 2,
            "float16": 2,
            "bfloat16": 2,
            "int32": 4,
            "float32": 4,
            "int64": 8,
            "float64": 8,
        }
        element_size = element_sizes.get(self.dtype)
        if element_size is not None:
            elements = math.prod(shape)
            if self.nbytes != elements * element_size:
                raise CheckpointContractError(
                    "tensor nbytes does not match shape and dtype"
                )


@dataclass(frozen=True, slots=True)
class TiedParameterAlias:
    alias: str
    target: str

    def __post_init__(self) -> None:
        _token(self.alias, "tied alias")
        _token(self.target, "tied alias target")
        if self.alias == self.target:
            raise CheckpointContractError("tied alias cannot target itself")


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    source_uri: str
    resolved_root: str
    revision: str
    content_digest: str
    format: CheckpointFormat
    shards: tuple[CheckpointShard, ...]
    tensors: tuple[CheckpointTensor, ...]
    tied_aliases: tuple[TiedParameterAlias, ...] = ()
    remote_code_digest: str | None = None
    schema_version: str = "1"

    def __post_init__(self) -> None:
        _token(self.source_uri, "checkpoint source_uri")
        root = Path(self.resolved_root)
        resolved = root.resolve(strict=False)
        if not root.is_absolute() or str(root) != str(resolved):
            raise CheckpointContractError(
                "checkpoint resolved_root must be an absolute canonical path"
            )
        _token(self.revision, "checkpoint revision")
        if self.revision.lower() in {"main", "master", "latest"}:
            raise CheckpointContractError("checkpoint revision must be pinned")
        _digest(self.content_digest, "checkpoint content_digest")
        if self.remote_code_digest is not None:
            _digest(self.remote_code_digest, "remote_code_digest")
        _token(self.schema_version, "checkpoint schema_version")
        if not isinstance(self.format, CheckpointFormat):
            object.__setattr__(self, "format", CheckpointFormat(self.format))
        shards = tuple(self.shards)
        tensors = tuple(self.tensors)
        aliases = tuple(self.tied_aliases)
        if not shards or not all(isinstance(item, CheckpointShard) for item in shards):
            raise CheckpointContractError("checkpoint requires shards")
        if not tensors or not all(
            isinstance(item, CheckpointTensor) for item in tensors
        ):
            raise CheckpointContractError("checkpoint requires tensors")
        if not all(isinstance(item, TiedParameterAlias) for item in aliases):
            raise CheckpointContractError("tied_aliases contains invalid entries")
        shard_by_path = {item.path: item for item in shards}
        if len(shard_by_path) != len(shards):
            raise CheckpointContractError("checkpoint shard paths must be unique")
        names = {item.name for item in tensors}
        if len(names) != len(tensors):
            raise CheckpointContractError("checkpoint tensor names must be unique")
        for tensor in tensors:
            shard = shard_by_path.get(tensor.shard_path)
            if shard is None:
                raise CheckpointContractError("tensor references an unknown shard")
            if tensor.byte_offset + tensor.nbytes > shard.nbytes:
                raise CheckpointContractError("tensor byte range exceeds its shard")
        for shard_path in shard_by_path:
            ranges = sorted(
                (
                    tensor.byte_offset,
                    tensor.byte_offset + tensor.nbytes,
                    tensor.name,
                )
                for tensor in tensors
                if tensor.shard_path == shard_path
            )
            for previous, current in pairwise(ranges):
                if current[0] < previous[1]:
                    raise CheckpointContractError(
                        "checkpoint tensor byte ranges overlap"
                    )
        alias_names = {item.alias for item in aliases}
        if len(alias_names) != len(aliases) or alias_names.intersection(names):
            raise CheckpointContractError(
                "tied alias names must be unique and non-parameter"
            )
        for alias in aliases:
            if alias.target not in names:
                raise CheckpointContractError("tied alias target is not a tensor")
        object.__setattr__(
            self, "shards", tuple(sorted(shards, key=lambda item: item.path))
        )
        object.__setattr__(
            self, "tensors", tuple(sorted(tensors, key=lambda item: item.name))
        )
        object.__setattr__(
            self, "tied_aliases", tuple(sorted(aliases, key=lambda item: item.alias))
        )

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/checkpoint-manifest",
            self.source_uri,
            self.resolved_root,
            self.revision,
            self.content_digest,
            self.format,
            self.shards,
            self.tensors,
            self.tied_aliases,
            self.remote_code_digest,
            self.schema_version,
        )

    def select(self, prefixes: Sequence[str]) -> tuple[CheckpointTensor, ...]:
        if isinstance(prefixes, (str, bytes, bytearray)):
            raise CheckpointContractError("tensor prefixes must be a sequence")
        prefixes = tuple(_token(item, "tensor prefix") for item in prefixes)
        if not prefixes or len(set(prefixes)) != len(prefixes):
            raise CheckpointContractError(
                "tensor prefixes must be non-empty and unique"
            )
        selected = tuple(
            tensor
            for tensor in self.tensors
            if any(
                tensor.name == prefix or tensor.name.startswith(f"{prefix}.")
                for prefix in prefixes
            )
        )
        if not selected:
            raise CheckpointContractError("tensor selection matched no parameters")
        return selected

    def select_aliases(self, prefixes: Sequence[str]) -> tuple[TiedParameterAlias, ...]:
        prefixes = tuple(prefixes)
        selected_names = {item.name for item in self.select(prefixes)}
        return tuple(
            alias
            for alias in self.tied_aliases
            if alias.target in selected_names
            and any(
                alias.alias == prefix or alias.alias.startswith(f"{prefix}.")
                for prefix in prefixes
            )
        )


@dataclass(frozen=True, slots=True)
class ResolvedLoadPlan:
    load_spec: ComponentLoadSpec
    checkpoint: CheckpointManifest
    tensor_prefixes: tuple[str, ...]
    tensors: tuple[CheckpointTensor, ...]
    tied_aliases: tuple[TiedParameterAlias, ...]
    frontend_id: str
    execution_domain_digest: str
    transform_plan: ModuleTransformPlan

    def __post_init__(self) -> None:
        if not isinstance(self.load_spec, ComponentLoadSpec):
            raise CheckpointContractError("load plan requires ComponentLoadSpec")
        if not isinstance(self.checkpoint, CheckpointManifest):
            raise CheckpointContractError("load plan requires CheckpointManifest")
        prefixes = tuple(self.tensor_prefixes)
        selected = self.checkpoint.select(prefixes)
        tensors = tuple(self.tensors)
        if tensors != selected:
            raise CheckpointContractError(
                "load plan tensors must exactly match canonical prefix selection"
            )
        aliases = tuple(self.tied_aliases)
        if aliases != self.checkpoint.select_aliases(prefixes):
            raise CheckpointContractError(
                "load plan aliases must exactly match canonical prefix selection"
            )
        _token(self.frontend_id, "frontend_id")
        _digest(self.execution_domain_digest, "execution_domain_digest")
        if not isinstance(self.transform_plan, ModuleTransformPlan):
            raise CheckpointContractError("load plan requires ModuleTransformPlan")
        if (
            self.load_spec.component_ref.component_id
            not in self.transform_plan.component_ids
        ):
            raise CheckpointContractError("transform plan does not cover the component")
        object.__setattr__(self, "tensor_prefixes", prefixes)
        object.__setattr__(self, "tensors", selected)
        object.__setattr__(self, "tied_aliases", aliases)

    @classmethod
    def resolve(
        cls,
        *,
        load_spec: ComponentLoadSpec,
        checkpoint: CheckpointManifest,
        tensor_prefixes: Sequence[str],
        frontend_id: str,
        execution_domain_digest: str,
        transform_plan: ModuleTransformPlan,
    ) -> ResolvedLoadPlan:
        prefixes = tuple(tensor_prefixes)
        return cls(
            load_spec,
            checkpoint,
            prefixes,
            checkpoint.select(prefixes),
            checkpoint.select_aliases(prefixes),
            frontend_id,
            execution_domain_digest,
            transform_plan,
        )

    @property
    def selected_parameter_names(self) -> tuple[str, ...]:
        return tuple(tensor.name for tensor in self.tensors)

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/resolved-load-plan",
            self.load_spec.digest,
            self.checkpoint.digest,
            self.tensor_prefixes,
            self.selected_parameter_names,
            self.tied_aliases,
            self.frontend_id,
            self.execution_domain_digest,
            self.transform_plan.digest,
        )


__all__ = (
    "CheckpointContractError",
    "CheckpointFormat",
    "CheckpointManifest",
    "CheckpointShard",
    "CheckpointTensor",
    "ResolvedLoadPlan",
    "TiedParameterAlias",
)
