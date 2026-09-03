"""Forward callable registry used by the execution coordinator."""

from __future__ import annotations

from typing import Dict, Mapping

from .models import Forward


class ForwardRegistry:
    def __init__(self, forwards: Mapping[str, Forward] | None = None) -> None:
        self._forwards: Dict[str, Forward] = dict(forwards or {})

    def register(self, node_key: str, forward: Forward) -> Forward:
        if not node_key:
            raise ValueError("node_key must not be empty")
        if not callable(forward):
            raise TypeError("forward must be callable")
        self._forwards[node_key] = forward
        return forward

    def forward(self, node_key: str) -> Forward:
        try:
            return self._forwards[node_key]
        except KeyError as exc:
            raise KeyError(f"no forward registered for {node_key!r}") from exc

    def __contains__(self, node_key: str) -> bool:
        return node_key in self._forwards


__all__ = ["ForwardRegistry"]
