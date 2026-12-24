"""Explicit generated-token accounting, independent of transport frame count."""

from __future__ import annotations

from collections.abc import Mapping


def completion_tokens(usage) -> int | None:
    if usage is None:
        return None
    if not isinstance(usage, Mapping):
        raise ValueError("usage must be an object")
    value = usage.get("completion_tokens")
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("completion_tokens must be a nonnegative integer")
    return value


def _ids_count(value) -> int:
    if type(value) is int:
        return 1
    if isinstance(value, (list, tuple)):
        return sum(_ids_count(item) for item in value)
    raise ValueError("output_tokens must contain integer token IDs")


class TokenCounter:
    """Track totals and output-aligned deltas without guessing missing counts.

    A terminal usage report can recover the total, but cannot reconstruct when
    its tokens arrived or how many were in the first output batch.
    """

    def __init__(self):
        self.total: int | None = None
        self._prefix_known = True
        self._previous = 0

    def observe(self, payload: Mapping, *, has_output: bool, terminal: bool = False) -> int | None:
        cumulative = completion_tokens(payload.get("usage"))
        if payload.get("full_output_tokens") is not None:
            cumulative = _ids_count(payload["full_output_tokens"])
        elif terminal and self._prefix_known and self._previous == 0 and payload.get("output_tokens") is not None:
            cumulative = _ids_count(payload["output_tokens"])
        delta = None
        if not terminal and payload.get("output_tokens") is not None:
            delta = _ids_count(payload["output_tokens"])
        if cumulative is not None:
            if cumulative < self._previous:
                raise ValueError("completion_tokens regressed")
            if self._prefix_known:
                counted = cumulative - self._previous
                if delta is not None and counted != delta:
                    raise ValueError("token delta disagrees with cumulative usage")
                delta = counted
            self.total = cumulative
            self._previous = cumulative
            self._prefix_known = True
        elif delta is not None and self._prefix_known:
            self._previous += delta
            self.total = self._previous
        elif has_output and not terminal:
            self._prefix_known = False
            self.total = None
        return None if terminal else delta
