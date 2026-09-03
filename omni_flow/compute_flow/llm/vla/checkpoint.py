"""Strict JSON checkpoint metadata loading shared by VLA backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .contracts import VLAContractError


def load_json_object(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint metadata not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VLAContractError(f"invalid checkpoint metadata {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise VLAContractError(f"checkpoint metadata root must be an object: {source}")
    return payload


def select_dataset_stats(
    stats: Mapping[str, Any], unnorm_key: str | None
) -> tuple[str | None, Mapping[str, Any]]:
    """Select OpenVLA keyed stats without confusing LeRobot feature stats.

    OpenVLA uses ``{dataset_key: {action: ...}}``.  LeRobot uses direct feature
    names such as ``action`` and ``observation.state``.  Only the former needs
    `unnorm_key` selection.
    """

    if "action" in stats:
        return None, stats
    candidates = {
        str(key): value
        for key, value in stats.items()
        if isinstance(value, Mapping) and "action" in value
    }
    if not candidates:
        raise VLAContractError("checkpoint statistics contain no action feature")
    if unnorm_key is None:
        if len(candidates) != 1:
            raise VLAContractError(
                "unnorm_key is required; available keys: " + ", ".join(sorted(candidates))
            )
        unnorm_key = next(iter(candidates))
    if unnorm_key not in candidates:
        raise VLAContractError(
            f"unknown unnorm_key {unnorm_key!r}; available keys: "
            + ", ".join(sorted(candidates))
        )
    return unnorm_key, candidates[unnorm_key]


def action_stats(stats: Mapping[str, Any], unnorm_key: str | None = None) -> tuple[str | None, Mapping[str, Any]]:
    selected_key, selected = select_dataset_stats(stats, unnorm_key)
    value = selected.get("action")
    if not isinstance(value, Mapping):
        raise VLAContractError("checkpoint action statistics must be an object")
    return selected_key, value
