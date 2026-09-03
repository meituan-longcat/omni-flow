# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 checkpoint discovery without importing a tensor runtime.

The H3 repository currently ships both task-partitioned and modular layouts.
This module deliberately chooses the modular layout once, inventories only the
safetensors headers/indexes, and never reads tensor payloads during discovery.
The resulting digest is suitable for model routing and load-plan construction;
it is not a strong content digest and therefore cannot authorize weight sharing.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from omni_flow.compute_flow.diffusion_v2.identity import FrozenParams, stable_digest


class H3CheckpointError(ValueError):
    """Raised when a local H3 checkpoint is incomplete or ambiguous."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise H3CheckpointError(f"cannot read JSON metadata: {path}") from exc
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise H3CheckpointError(f"JSON metadata must be an object: {path}")
    return value


def _file_digest(path: Path) -> str:
    digest = hashlib.blake2b(digest_size=32)
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise H3CheckpointError(f"cannot hash metadata: {path}") from exc
    return digest.hexdigest()


def _relative(root: Path, path: Path) -> str:
    try:
        value = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise H3CheckpointError(f"checkpoint path escapes root: {path}") from exc
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise H3CheckpointError(f"checkpoint path is not canonical: {path}")
    return value


def _single_safetensors_header(path: Path) -> tuple[int, int]:
    """Return tensor count and logical tensor bytes from one safetensors header."""

    try:
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise H3CheckpointError(f"truncated safetensors file: {path}")
            header_size = struct.unpack("<Q", prefix)[0]
            if header_size <= 0 or header_size > 64 * 1024 * 1024:
                raise H3CheckpointError(
                    f"unsafe safetensors header size {header_size}: {path}"
                )
            raw_header = stream.read(header_size)
    except OSError as exc:
        raise H3CheckpointError(f"cannot read safetensors header: {path}") from exc
    try:
        header = json.loads(raw_header)
    except json.JSONDecodeError as exc:
        raise H3CheckpointError(f"invalid safetensors header: {path}") from exc
    if not isinstance(header, dict):
        raise H3CheckpointError(f"safetensors header must be an object: {path}")
    tensors = [value for key, value in header.items() if key != "__metadata__"]
    logical_bytes = 0
    maximum_end = 0
    for value in tensors:
        if not isinstance(value, dict):
            raise H3CheckpointError(f"invalid safetensors tensor record: {path}")
        offsets = value.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(item, int) for item in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            raise H3CheckpointError(f"invalid safetensors offsets: {path}")
        logical_bytes += offsets[1] - offsets[0]
        maximum_end = max(maximum_end, offsets[1])
    if 8 + header_size + maximum_end > path.stat().st_size:
        raise H3CheckpointError(f"safetensors tensor payload is truncated: {path}")
    return len(tensors), logical_bytes


@dataclass(frozen=True, slots=True)
class H3ShardRecord:
    relative_path: str
    file_bytes: int

    def __post_init__(self) -> None:
        path = PurePosixPath(self.relative_path)
        if path.is_absolute() or ".." in path.parts or str(path) != self.relative_path:
            raise H3CheckpointError("shard path must be canonical and relative")
        if isinstance(self.file_bytes, bool) or self.file_bytes <= 0:
            raise H3CheckpointError("shard file_bytes must be positive")

    def to_dict(self) -> dict[str, object]:
        return {"relative_path": self.relative_path, "file_bytes": self.file_bytes}


@dataclass(frozen=True, slots=True)
class H3ComponentInventory:
    component_id: str
    kind: str
    source_partition: str
    class_name: str
    tensor_count: int
    logical_weight_bytes: int
    shards: tuple[H3ShardRecord, ...]
    config_digest: str
    index_digest: str

    def __post_init__(self) -> None:
        for name in ("component_id", "kind", "source_partition", "class_name"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value
                or any(char.isspace() for char in value)
            ):
                raise H3CheckpointError(f"{name} must be a non-empty token")
        if self.tensor_count <= 0 or self.logical_weight_bytes <= 0:
            raise H3CheckpointError("weighted component inventory must be non-empty")
        if not self.shards:
            raise H3CheckpointError("weighted component requires shards")
        if len({item.relative_path for item in self.shards}) != len(self.shards):
            raise H3CheckpointError("component shard paths must be unique")
        object.__setattr__(
            self,
            "shards",
            tuple(sorted(self.shards, key=lambda item: item.relative_path)),
        )

    @property
    def metadata_digest(self) -> str:
        return stable_digest(
            "diffusion-v2/minimax-h3/component-inventory", self.to_dict()
        )

    @property
    def file_bytes(self) -> int:
        return sum(item.file_bytes for item in self.shards)

    def to_dict(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "kind": self.kind,
            "source_partition": self.source_partition,
            "class_name": self.class_name,
            "tensor_count": self.tensor_count,
            "logical_weight_bytes": self.logical_weight_bytes,
            "shards": [item.to_dict() for item in self.shards],
            "config_digest": self.config_digest,
            "index_digest": self.index_digest,
        }


@dataclass(frozen=True, slots=True)
class H3CheckpointInventory:
    model_root: str
    components: tuple[H3ComponentInventory, ...]
    model_index_digest: str
    layout: str = "modular-diffusers"
    strong_content_verified: bool = False

    def __post_init__(self) -> None:
        root = Path(self.model_root)
        if not root.is_absolute() or root.resolve(strict=False) != root:
            raise H3CheckpointError("model_root must be an absolute canonical path")
        components = tuple(self.components)
        required = {
            "h3.dit.fl2va",
            "h3.dit.ref2va",
            "h3.text_encoder",
            "h3.video_vae",
            "h3.audio_vae",
        }
        ids = {item.component_id for item in components}
        if ids != required or len(ids) != len(components):
            raise H3CheckpointError(
                "H3 modular inventory has an incomplete component set"
            )
        if self.strong_content_verified:
            raise H3CheckpointError(
                "metadata-only discovery cannot claim strong content verification"
            )
        object.__setattr__(
            self,
            "components",
            tuple(sorted(components, key=lambda item: item.component_id)),
        )

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/minimax-h3/checkpoint-inventory", self.to_dict()
        )

    @property
    def revision(self) -> str:
        return f"local-{self.digest[:16]}"

    @property
    def logical_weight_bytes(self) -> int:
        return sum(item.logical_weight_bytes for item in self.components)

    def component(self, component_id: str) -> H3ComponentInventory:
        for component in self.components:
            if component.component_id == component_id:
                return component
        raise H3CheckpointError(f"unknown H3 component: {component_id!r}")

    def variant_components(self, variant: str) -> tuple[H3ComponentInventory, ...]:
        dit_by_variant = {
            "fl2va": "h3.dit.fl2va",
            "ref2va": "h3.dit.ref2va",
        }
        try:
            dit = dit_by_variant[variant]
        except KeyError as exc:
            raise H3CheckpointError(f"unknown H3 variant: {variant!r}") from exc
        active = {
            dit,
            "h3.text_encoder",
            "h3.video_vae",
            "h3.audio_vae",
        }
        return tuple(item for item in self.components if item.component_id in active)

    def variant_logical_weight_bytes(self, variant: str) -> int:
        return sum(
            item.logical_weight_bytes for item in self.variant_components(variant)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "model_root": self.model_root,
            "components": [item.to_dict() for item in self.components],
            "model_index_digest": self.model_index_digest,
            "layout": self.layout,
            "strong_content_verified": self.strong_content_verified,
        }

    @classmethod
    def discover(cls, model_root: str | Path) -> "H3CheckpointInventory":
        root = Path(model_root).expanduser().resolve(strict=True)
        model_index_path = root / "model_index.json"
        model_index = _read_json(model_index_path)
        if model_index.get("_class_name") != "MiniMaxH3ModularPipeline":
            raise H3CheckpointError(
                "H3 V2 currently requires the modular diffusers checkpoint layout"
            )
        specs = (
            ("h3.dit.fl2va", "dit", "transformer"),
            ("h3.dit.ref2va", "dit", "transformer_ref"),
            ("h3.text_encoder", "text_encoder", "text_encoder"),
            ("h3.video_vae", "video_vae", "vae"),
            ("h3.audio_vae", "audio_vae", "audio_vae"),
        )
        components = tuple(
            _discover_component(root, component_id, kind, partition)
            for component_id, kind, partition in specs
        )
        return cls(
            model_root=str(root),
            components=components,
            model_index_digest=_file_digest(model_index_path),
        )


def _discover_component(
    root: Path, component_id: str, kind: str, source_partition: str
) -> H3ComponentInventory:
    directory = root / source_partition
    config_path = directory / "config.json"
    config = _read_json(config_path)
    class_name = config.get("_class_name") or config.get("architectures", [None])[0]
    if not isinstance(class_name, str) or not class_name:
        raise H3CheckpointError(
            f"component config has no class identity: {config_path}"
        )

    index_paths = sorted(directory.glob("*.safetensors.index.json"))
    if len(index_paths) > 1:
        raise H3CheckpointError(f"ambiguous safetensors indexes: {directory}")
    if index_paths:
        index_path = index_paths[0]
        index = _read_json(index_path)
        weight_map = index.get("weight_map")
        if (
            not isinstance(weight_map, dict)
            or not weight_map
            or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in weight_map.items()
            )
        ):
            raise H3CheckpointError(f"invalid safetensors weight_map: {index_path}")
        shard_names = tuple(sorted(set(weight_map.values())))
        metadata = index.get("metadata", {})
        logical_weight_bytes = metadata.get("total_size")
        if not isinstance(logical_weight_bytes, int) or logical_weight_bytes <= 0:
            raise H3CheckpointError(f"index has no positive total_size: {index_path}")
        tensor_count = len(weight_map)
        index_digest = _file_digest(index_path)
    else:
        weights = sorted(directory.glob("*.safetensors"))
        if len(weights) != 1:
            raise H3CheckpointError(
                f"component requires one safetensors file or one index: {directory}"
            )
        tensor_count, logical_weight_bytes = _single_safetensors_header(weights[0])
        shard_names = (weights[0].name,)
        index_digest = stable_digest(
            "diffusion-v2/minimax-h3/single-safetensors-header",
            tensor_count,
            logical_weight_bytes,
            weights[0].name,
        )

    shards: list[H3ShardRecord] = []
    for shard_name in shard_names:
        relative = PurePosixPath(shard_name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.name != shard_name
        ):
            raise H3CheckpointError(f"unsafe shard name in index: {shard_name!r}")
        shard_path = directory / shard_name
        try:
            stat = shard_path.stat()
        except OSError as exc:
            raise H3CheckpointError(f"missing checkpoint shard: {shard_path}") from exc
        if not shard_path.is_file() or stat.st_size <= 0:
            raise H3CheckpointError(f"invalid checkpoint shard: {shard_path}")
        shards.append(H3ShardRecord(_relative(root, shard_path), stat.st_size))

    return H3ComponentInventory(
        component_id=component_id,
        kind=kind,
        source_partition=source_partition,
        class_name=class_name,
        tensor_count=tensor_count,
        logical_weight_bytes=logical_weight_bytes,
        shards=tuple(shards),
        config_digest=_file_digest(config_path),
        index_digest=index_digest,
    )


def inventory_summary(inventory: H3CheckpointInventory) -> FrozenParams:
    """Small immutable summary suitable for logs and benchmark output."""

    return FrozenParams(
        {
            "layout": inventory.layout,
            "revision": inventory.revision,
            "inventory_digest": inventory.digest,
            "strong_content_verified": inventory.strong_content_verified,
            "logical_weight_bytes": inventory.logical_weight_bytes,
            "variant_logical_weight_bytes": {
                variant: inventory.variant_logical_weight_bytes(variant)
                for variant in ("fl2va", "ref2va")
            },
            "components": {
                item.component_id: {
                    "class_name": item.class_name,
                    "source_partition": item.source_partition,
                    "tensor_count": item.tensor_count,
                    "logical_weight_bytes": item.logical_weight_bytes,
                    "file_bytes": item.file_bytes,
                    "shard_count": len(item.shards),
                    "metadata_digest": item.metadata_digest,
                }
                for item in inventory.components
            },
        }
    )


__all__ = (
    "H3CheckpointError",
    "H3CheckpointInventory",
    "H3ComponentInventory",
    "H3ShardRecord",
    "inventory_summary",
)
