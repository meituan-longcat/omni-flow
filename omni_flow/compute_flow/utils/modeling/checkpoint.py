# SPDX-License-Identifier: Apache-2.0
"""Selective safetensors loading shared by model-owning compute roles.

The helper understands both Hugging Face sharded checkpoints and standalone
``.safetensors`` files. Prefix filtering is resolved from the checkpoint index
before any shard is opened, so a decoder does not scan unrelated LLM or
encoder shards merely because they live in the same model repository.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModuleLoadReport:
    """Result of loading one module from a safetensors checkpoint."""

    tensor_count: int
    checkpoint_files: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


@dataclass(frozen=True)
class _ShardSelection:
    path: Path
    keys: Optional[tuple[str, ...]] = None


def _normalize_prefixes(prefixes: str | Sequence[str] | None) -> tuple[str, ...]:
    if prefixes is None:
        return ()
    if isinstance(prefixes, str):
        if not prefixes:
            raise ValueError("checkpoint prefixes must be non-empty strings")
        return (prefixes,)
    normalized = tuple(str(prefix) for prefix in prefixes)
    if any(not prefix for prefix in normalized):
        raise ValueError("checkpoint prefixes must be non-empty strings")
    return normalized


def _matching_prefix(name: str, prefixes: tuple[str, ...]) -> str | None:
    if not prefixes:
        return ""
    matches = (prefix for prefix in prefixes if name.startswith(prefix))
    # Overlapping namespaces use a deterministic longest-prefix match.
    return max(matches, key=len, default=None)


def _resolve_shards(
    checkpoint: str | Path,
    prefixes: tuple[str, ...],
    *,
    index_filename: str,
) -> tuple[_ShardSelection, ...]:
    path = Path(checkpoint)
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"checkpoint is not a safetensors file: {path}")
        return (_ShardSelection(path),)
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint path does not exist: {path}")

    index_path = path / index_filename
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            index = json.load(handle)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"checkpoint index has no weight_map: {index_path}")
        file_to_keys: dict[str, list[str]] = {}
        for name, filename in weight_map.items():
            if _matching_prefix(name, prefixes) is None:
                continue
            file_to_keys.setdefault(str(filename), []).append(str(name))
        return tuple(
            _ShardSelection(path / filename, tuple(sorted(keys)))
            for filename, keys in sorted(file_to_keys.items())
        )

    single_file = path / "model.safetensors"
    if single_file.is_file():
        return (_ShardSelection(single_file),)
    files = tuple(sorted(path.glob("*.safetensors")))
    if files:
        return tuple(_ShardSelection(file) for file in files)
    raise FileNotFoundError(f"no safetensors checkpoint found under: {path}")


def iter_safetensor_weights(
    checkpoint: str | Path,
    *,
    prefixes: str | Sequence[str] | None = None,
    strip_prefix: bool = False,
    device: str | torch.device = "cpu",
    index_filename: str = "model.safetensors.index.json",
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield selected tensors without opening unrelated indexed shards."""

    normalized = _normalize_prefixes(prefixes)
    selections = _resolve_shards(
        checkpoint, normalized, index_filename=index_filename
    )
    from safetensors import safe_open

    for selection in selections:
        if not selection.path.is_file():
            raise FileNotFoundError(
                f"checkpoint shard referenced by index is missing: {selection.path}"
            )
        with safe_open(
            str(selection.path), framework="pt", device=str(device)
        ) as handle:
            names = selection.keys if selection.keys is not None else handle.keys()
            for name in names:
                prefix = _matching_prefix(name, normalized)
                if prefix is None:
                    continue
                output_name = name[len(prefix) :] if strip_prefix else name
                yield output_name, handle.get_tensor(name)


def load_safetensor_state_dict(
    checkpoint: str | Path,
    *,
    prefix: str | None = None,
    predicate: Callable[[str], bool] | None = None,
    device: str | torch.device = "cpu",
    require_match: bool = True,
) -> dict[str, torch.Tensor]:
    """Materialize one component state dict selected by namespace prefix."""

    state_dict = {
        name: tensor
        for name, tensor in iter_safetensor_weights(
            checkpoint,
            prefixes=prefix,
            strip_prefix=prefix is not None,
            device=device,
        )
        if predicate is None or predicate(name)
    }
    if require_match and not state_dict:
        selector = f" with prefix {prefix!r}" if prefix is not None else ""
        raise KeyError(f"no checkpoint tensors found{selector} in {checkpoint}")
    return state_dict


def load_module_from_safetensors(
    module: nn.Module,
    checkpoint: str | Path,
    *,
    prefix: str | None = None,
    predicate: Callable[[str], bool] | None = None,
    strict: bool = True,
    device: str | torch.device = "cpu",
    require_match: bool = True,
    assign: bool = False,
) -> ModuleLoadReport:
    """Load a module namespace and return a stable, log-friendly report."""

    normalized = _normalize_prefixes(prefix)
    selections = _resolve_shards(
        checkpoint,
        normalized,
        index_filename="model.safetensors.index.json",
    )
    state_dict = load_safetensor_state_dict(
        checkpoint,
        prefix=prefix,
        predicate=predicate,
        device=device,
        require_match=require_match,
    )
    incompatible = module.load_state_dict(state_dict, strict=strict, assign=assign)
    return ModuleLoadReport(
        tensor_count=len(state_dict),
        checkpoint_files=tuple(str(item.path) for item in selections),
        missing_keys=tuple(incompatible.missing_keys),
        unexpected_keys=tuple(incompatible.unexpected_keys),
    )


def load_torch_state_dict(
    checkpoint: str | Path,
    *,
    prefix: str | None = None,
    predicate: Callable[[str], bool] | None = None,
    state_key: str | None = None,
    map_location: str | torch.device = "cpu",
    mmap: bool = True,
    weights_only: bool = True,
    require_match: bool = True,
) -> dict[str, torch.Tensor]:
    """Load and select tensors from a PyTorch checkpoint.

    This is the legacy-checkpoint counterpart of
    :func:`load_safetensor_state_dict`. New checkpoints should prefer
    safetensors so indexed component loading does not materialize unrelated
    tensors in CPU memory.
    """

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint does not exist: {path}")
    value = torch.load(
        str(path),
        map_location=map_location,
        mmap=mmap,
        weights_only=weights_only,
    )
    if state_key is not None:
        if not isinstance(value, dict) or state_key not in value:
            raise KeyError(f"checkpoint {path} has no state key {state_key!r}")
        value = value[state_key]
    if not isinstance(value, dict):
        raise TypeError(f"checkpoint {path} does not contain a state dictionary")

    selected: dict[str, torch.Tensor] = {}
    for raw_name, tensor in value.items():
        name = str(raw_name)
        if prefix is not None:
            if not name.startswith(prefix):
                continue
            name = name[len(prefix) :]
        if predicate is not None and not predicate(name):
            continue
        if not isinstance(tensor, torch.Tensor):
            continue
        selected[name] = tensor
    if require_match and not selected:
        selector = f" with prefix {prefix!r}" if prefix is not None else ""
        raise KeyError(f"no checkpoint tensors found{selector} in {path}")
    return selected


def load_module_from_torch_checkpoint(
    module: nn.Module,
    checkpoint: str | Path,
    *,
    prefix: str | None = None,
    predicate: Callable[[str], bool] | None = None,
    state_key: str | None = None,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
    mmap: bool = True,
    weights_only: bool = True,
    require_match: bool = True,
) -> ModuleLoadReport:
    """Load a module from a legacy ``torch.save`` state dictionary."""

    path = Path(checkpoint)
    state_dict = load_torch_state_dict(
        path,
        prefix=prefix,
        predicate=predicate,
        state_key=state_key,
        map_location=map_location,
        mmap=mmap,
        weights_only=weights_only,
        require_match=require_match,
    )
    incompatible = module.load_state_dict(state_dict, strict=strict)
    return ModuleLoadReport(
        tensor_count=len(state_dict),
        checkpoint_files=(str(path),),
        missing_keys=tuple(incompatible.missing_keys),
        unexpected_keys=tuple(incompatible.unexpected_keys),
    )


__all__ = [
    "ModuleLoadReport",
    "iter_safetensor_weights",
    "load_module_from_safetensors",
    "load_module_from_torch_checkpoint",
    "load_safetensor_state_dict",
    "load_torch_state_dict",
]
