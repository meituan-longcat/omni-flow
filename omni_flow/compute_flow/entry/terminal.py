"""Request-local terminal payload policies for the graph HTTP adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class GraphHttpTerminalPolicy:
    """Promote the last matching WAIT payload into ``SYSTEM_FINISH``.

    ``retain_keys`` is an explicit allow-list for the public terminal payload.
    A WAIT payload is eligible only when it contains every ``required_keys``
    entry. The HTTP adapter fails the configured graph closed if it reaches
    ``SYSTEM_FINISH`` without an eligible payload.
    """

    retain_keys: Tuple[str, ...]
    required_keys: Tuple[str, ...]

    def __post_init__(self) -> None:
        retain_keys = tuple(self.retain_keys)
        required_keys = tuple(self.required_keys)
        if not retain_keys:
            raise ValueError("terminal payload retain_keys cannot be empty")
        if not required_keys:
            raise ValueError("terminal payload required_keys cannot be empty")
        if any(not isinstance(key, str) or not key for key in retain_keys):
            raise ValueError("terminal payload retain_keys must be non-empty strings")
        if any(not isinstance(key, str) or not key for key in required_keys):
            raise ValueError("terminal payload required_keys must be non-empty strings")
        if len(set(retain_keys)) != len(retain_keys):
            raise ValueError("terminal payload retain_keys cannot contain duplicates")
        if len(set(required_keys)) != len(required_keys):
            raise ValueError("terminal payload required_keys cannot contain duplicates")
        missing = set(required_keys).difference(retain_keys)
        if missing:
            raise ValueError(
                "terminal payload required_keys must be retained: "
                + ", ".join(sorted(missing))
            )
        object.__setattr__(self, "retain_keys", retain_keys)
        object.__setattr__(self, "required_keys", required_keys)

    def select(self, wait_payload: Any) -> Optional[dict[str, Any]]:
        """Return a retained candidate, or ``None`` for a non-matching WAIT."""

        if not isinstance(wait_payload, Mapping):
            return None
        if any(key not in wait_payload for key in self.required_keys):
            return None
        return {
            key: wait_payload[key] for key in self.retain_keys if key in wait_payload
        }

    def require_selected(
        self,
        graph_name: str,
        selected: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Return a terminal payload or reject an incomplete graph result."""

        if selected is None:
            required = ", ".join(self.required_keys)
            raise RuntimeError(
                f"graph {graph_name!r} reached SYSTEM_FINISH without a WAIT "
                f"payload containing required keys: {required}"
            )
        return dict(selected)


__all__ = ["GraphHttpTerminalPolicy"]
