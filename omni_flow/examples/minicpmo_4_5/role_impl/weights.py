"""Selective checkpoint loading helpers used by split MiniCPM-o roles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch


def _weight_files(model_path: str) -> list[Path]:
    root = Path(model_path)
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = root / index_name
        if index_path.is_file():
            data = json.loads(index_path.read_text())
            names = sorted(set(data.get("weight_map", {}).values()))
            return [root / name for name in names]
    safetensors = sorted(root.glob("*.safetensors"))
    if safetensors:
        return safetensors
    bins = sorted(root.glob("pytorch_model*.bin"))
    if bins:
        return bins
    raise FileNotFoundError(f"no checkpoint weight files found under {root}")


def iter_prefixed_weights(
    model_path: str,
    prefixes: Iterable[str],
):
    prefixes = tuple(str(prefix) for prefix in prefixes)
    for path in _weight_files(model_path):
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(path, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name.startswith(prefixes):
                        yield name, handle.get_tensor(name)
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            for name, tensor in state.items():
                if name.startswith(prefixes):
                    yield name, tensor
            del state


def load_module_prefix(
    module: torch.nn.Module,
    model_path: str,
    prefix: str,
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    state = {
        name[len(prefix) :]: tensor
        for name, tensor in iter_prefixed_weights(model_path, (prefix,))
    }
    if not state:
        raise ValueError(f"checkpoint contains no weights with prefix {prefix!r}")
    missing, unexpected = module.load_state_dict(state, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"failed loading {prefix}: missing={missing[:20]} unexpected={unexpected[:20]}"
        )
    return list(missing), list(unexpected)


__all__ = ["iter_prefixed_weights", "load_module_prefix"]
