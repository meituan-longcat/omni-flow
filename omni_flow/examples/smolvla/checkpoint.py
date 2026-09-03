"""Strict loader for a local LeRobot SmolVLA checkpoint.

The policy repository stores normalization tensors in processor-specific
``safetensors`` files rather than in ``config.json``.  This module turns that
layout into a small, model-independent manifest used by the LLM, diffusion and
action-decoder roles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object
from omni_flow.compute_flow.llm.vla.contracts import VLAContractError


_MODEL_FILE = "model.safetensors"
_NORMALIZER_FILE = "policy_preprocessor_step_5_normalizer_processor.safetensors"
_UNNORMALIZER_FILE = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


@dataclass(frozen=True)
class SmolVLACheckpoint:
    root: Path
    config: Mapping[str, Any]
    dataset_stats: Mapping[str, Mapping[str, tuple[float, ...]]]

    @property
    def action_dim(self) -> int:
        return _feature_dim(self.config, "output_features", "action")

    @property
    def state_dim(self) -> int:
        return _feature_dim(self.config, "input_features", "observation.state")

    @property
    def camera_names(self) -> tuple[str, ...]:
        prefix = "observation.images."
        features = self.config.get("input_features") or {}
        return tuple(
            name[len(prefix) :]
            for name in features
            if isinstance(name, str) and name.startswith(prefix)
        )

    @property
    def chunk_size(self) -> int:
        return int(self.config["chunk_size"])

    @property
    def max_action_dim(self) -> int:
        return int(self.config["max_action_dim"])

    def select_action_stats(self, key: str | None) -> tuple[str, Mapping[str, tuple[float, ...]]]:
        return _select_stats(self.dataset_stats, key)


def _feature_dim(config: Mapping[str, Any], section: str, name: str) -> int:
    features = config.get(section)
    feature = features.get(name) if isinstance(features, Mapping) else None
    shape = feature.get("shape") if isinstance(feature, Mapping) else None
    if not isinstance(shape, list) or len(shape) != 1 or int(shape[0]) <= 0:
        raise VLAContractError(f"SmolVLA {section}.{name}.shape must be [positive_dim]")
    return int(shape[0])


def _load_stats(path: Path) -> dict[str, dict[str, tuple[float, ...]]]:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError("loading SmolVLA processor stats requires safetensors") from exc

    grouped: dict[str, dict[str, tuple[float, ...]]] = {}
    with safe_open(path, framework="pt", device="cpu") as stream:
        for tensor_name in stream.keys():
            marker = ".buffer.action."
            dataset_key, separator, statistic = tensor_name.partition(marker)
            if not separator or statistic not in {"mean", "std"}:
                continue
            tensor = stream.get_tensor(tensor_name).reshape(-1)
            grouped.setdefault(dataset_key, {})[statistic] = tuple(
                float(value) for value in tensor.tolist()
            )
    if not grouped:
        raise VLAContractError(f"no action mean/std tensors found in {path}")
    for key, stats in grouped.items():
        if set(stats) != {"mean", "std"}:
            raise VLAContractError(f"incomplete SmolVLA action stats for {key!r}")
        if len(stats["mean"]) != len(stats["std"]):
            raise VLAContractError(f"mean/std length mismatch for {key!r}")
    return grouped


def _select_stats(
    stats: Mapping[str, Mapping[str, tuple[float, ...]]], key: str | None
) -> tuple[str, Mapping[str, tuple[float, ...]]]:
    if key is None:
        if len(stats) != 1:
            raise VLAContractError(
                "unnorm_key is required; available keys: " + ", ".join(sorted(stats))
            )
        key = next(iter(stats))
    try:
        return key, stats[key]
    except KeyError as exc:
        raise VLAContractError(
            f"unknown unnorm_key {key!r}; available keys: " + ", ".join(sorted(stats))
        ) from exc


def load_smolvla_checkpoint(model_path: str | Path) -> SmolVLACheckpoint:
    root = Path(model_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"SmolVLA checkpoint directory not found: {root}")
    for filename in (_MODEL_FILE, _NORMALIZER_FILE, _UNNORMALIZER_FILE):
        if not (root / filename).is_file():
            raise FileNotFoundError(f"SmolVLA checkpoint is missing {filename}: {root}")

    config = load_json_object(root / "config.json")
    if str(config.get("type") or "").lower() != "smolvla":
        raise VLAContractError(f"checkpoint {root} is not a SmolVLA policy")
    checkpoint = SmolVLACheckpoint(root, config, _load_stats(root / _UNNORMALIZER_FILE))
    if checkpoint.max_action_dim < checkpoint.action_dim:
        raise VLAContractError("max_action_dim is smaller than physical action_dim")
    if checkpoint.chunk_size <= 0:
        raise VLAContractError("chunk_size must be positive")
    for key, values in checkpoint.dataset_stats.items():
        if len(values["mean"]) != checkpoint.action_dim:
            raise VLAContractError(
                f"action stats {key!r} have dim {len(values['mean'])}, "
                f"expected {checkpoint.action_dim}"
            )
    return checkpoint


__all__ = ["SmolVLACheckpoint", "load_smolvla_checkpoint"]
