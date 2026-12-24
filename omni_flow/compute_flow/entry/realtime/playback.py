"""Shared adapter helpers for native realtime playback ledgers."""

from __future__ import annotations

from typing import Any, Mapping


def coerce_int_list(value: Any) -> list[int]:
    """Coerce scalar, tensor, array, or sequence values into a flat int list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(value)]


class NativePlaybackLedgerBase:
    """Thin proxy over a model's Rust playback-ledger implementation."""

    def __init__(self, implementation: str, config: Mapping[str, Any]) -> None:
        from omni_flow.control_flow import native

        object.__setattr__(
            self,
            "_native",
            native().RustImplementation(implementation, dict(config)),
        )

    def __getattr__(self, name: str) -> Any:
        return self._native.transform({"op": "get", "field": name})

    def __setattr__(self, name: str, value: Any) -> None:
        self._native.transform({"op": "set", "field": name, "value": value})

    def record_thinker(self, output_tokens: Any, steps: Any) -> None:
        self._native.transform(
            {
                "op": "thinker",
                "tokens": coerce_int_list(output_tokens),
                "steps": coerce_int_list(steps),
            }
        )


__all__ = ["NativePlaybackLedgerBase", "coerce_int_list"]
