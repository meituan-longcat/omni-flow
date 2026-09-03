"""Checkpoint metadata for the OpenVLA-OFT variants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object, select_dataset_stats
from omni_flow.compute_flow.llm.vla.contracts import VLAContractError


@dataclass(frozen=True)
class OpenVLAOFTCheckpoint:
    root: Path
    config: Mapping[str, Any]
    dataset_stats: Mapping[str, Any]
    action_head_path: Path
    proprio_projector_path: Path | None

    def select_stats(self, unnorm_key: str | None) -> tuple[str, Mapping[str, Any]]:
        key, selected = select_dataset_stats(self.dataset_stats, unnorm_key)
        if key is None:
            raise VLAContractError("OFT dataset statistics require a named dataset key")
        return key, selected


def load_openvla_oft_checkpoint(
    model_path: str | Path, *, require_model_weights: bool = True
) -> OpenVLAOFTCheckpoint:
    root = Path(model_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OpenVLA-OFT checkpoint directory not found: {root}")
    config = load_json_object(root / "config.json")
    architectures = config.get("architectures") or []
    if "OpenVLAForActionPrediction" not in architectures:
        raise VLAContractError(f"checkpoint {root} is not an OpenVLA checkpoint")
    stats = load_json_object(root / "dataset_statistics.json")
    action_heads = sorted(root.glob("action_head*checkpoint.pt"))
    if len(action_heads) != 1:
        raise VLAContractError(
            f"expected one OFT action head in {root}, found {[path.name for path in action_heads]}"
        )
    if require_model_weights:
        proprio_projectors = sorted(root.glob("proprio_projector*checkpoint.pt"))
        if len(proprio_projectors) != 1:
            raise FileNotFoundError(
                "expected one OFT proprio projector in "
                f"{root}, found {[path.name for path in proprio_projectors]}"
            )
        index = root / "model.safetensors.index.json"
        single = root / "model.safetensors"
        if not index.is_file() and not single.is_file():
            raise FileNotFoundError(
                "OpenVLA-OFT model download is incomplete: no safetensors index or single weight file"
            )
        if index.is_file():
            weight_map = load_json_object(index).get("weight_map")
            if not isinstance(weight_map, Mapping) or not weight_map:
                raise VLAContractError("invalid OpenVLA-OFT safetensors index")
            missing = sorted(
                filename
                for filename in set(weight_map.values())
                if not (root / str(filename)).is_file()
            )
            if missing:
                raise FileNotFoundError(
                    "OpenVLA-OFT model download is incomplete; missing shards: "
                    + ", ".join(missing)
                )
    else:
        proprio_projectors = sorted(root.glob("proprio_projector*checkpoint.pt"))
    return OpenVLAOFTCheckpoint(
        root,
        config,
        stats,
        action_heads[0].resolve(),
        proprio_projectors[0].resolve() if len(proprio_projectors) == 1 else None,
    )


__all__ = ["OpenVLAOFTCheckpoint", "load_openvla_oft_checkpoint"]
