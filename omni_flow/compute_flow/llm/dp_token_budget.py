"""Engine-entrypoint DP-scoped token budget tracker (Data-Flow-disabled fallback).

When Data Flow MM KV pool reporting is disabled, tracks per-DP estimated token
occupancy (initialized from engine total token capacity) and exposes the exact
same ``{"dp": {"0": {"pools": ...}}}`` load payload consumed by Control Flow's
``load_balance.requests_kv.v1`` backpressure policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DpTokenLease:
    """Request-scoped reservation handle; release on finish/cancel."""

    budget: "DpTokenBudget"
    dp_rank: int
    reserved: int
    active: bool = True

    def grow(self, delta: int) -> None:
        if self.active and delta > 0:
            self.budget.add_tokens(self.dp_rank, delta)
            self.reserved += delta

    def release(self) -> None:
        if self.active:
            self.active = False
            self.budget._release_raw(self.dp_rank, self.reserved)

    def __enter__(self) -> "DpTokenLease":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.release()


class DpTokenBudget:
    """Thread-safe DP-scoped token capacity & occupancy estimator."""

    def __init__(self, capacities: List[int]) -> None:
        if not capacities or any(type(c) is not int or c <= 0 for c in capacities):
            raise ValueError(f"dp token capacities must be non-empty positive ints, got {capacities!r}")
        self._lock = threading.Lock()
        self._capacity = list(capacities)
        self._used = [0] * len(capacities)
        self._active = [0] * len(capacities)

    @classmethod
    def uniform(cls, dp_size: int, tokens_per_dp: int) -> "DpTokenBudget":
        if type(dp_size) is not int or dp_size < 1:
            raise ValueError(f"dp_size must be >= 1, got {dp_size!r}")
        return cls([int(tokens_per_dp)] * dp_size)

    @property
    def dp_size(self) -> int:
        return len(self._capacity)

    def reserve(self, dp_rank: int, tokens: int) -> DpTokenLease:
        if not 0 <= dp_rank < len(self._capacity):
            raise ValueError(f"dp_rank {dp_rank} out of bounds for dp_size={len(self._capacity)}")
        tokens = max(0, int(tokens))
        with self._lock:
            self._used[dp_rank] += tokens
            self._active[dp_rank] += 1
        return DpTokenLease(budget=self, dp_rank=dp_rank, reserved=tokens)

    def add_tokens(self, dp_rank: int, delta: int) -> None:
        if delta <= 0:
            return
        with self._lock:
            if 0 <= dp_rank < len(self._capacity):
                self._used[dp_rank] += int(delta)

    def _release_raw(self, dp_rank: int, tokens: int) -> None:
        with self._lock:
            if 0 <= dp_rank < len(self._capacity):
                self._used[dp_rank] = max(0, self._used[dp_rank] - int(tokens))
                self._active[dp_rank] = max(0, self._active[dp_rank] - 1)

    def snapshot_dp(self, dp_rank: int) -> Tuple[int, int, int]:
        with self._lock:
            cap = self._capacity[dp_rank]
            used = self._used[dp_rank]
            return cap, used, max(0, cap - used)

    def load_report_resources(self) -> Dict[str, Any]:
        """Return Control-Flow-compatible ``LoadReport`` resources dict."""
        with self._lock:
            dp_map: Dict[str, Any] = {}
            for idx, cap in enumerate(self._capacity):
                used = self._used[idx]
                available = max(0, cap - used)
                dp_map[str(idx)] = {
                    "pools": {
                        f"engine_tokens_dp{idx}": {
                            "kinds": ["kv"],
                            "load": {
                                "capacity": cap,
                                "available": available,
                                "used": used,
                                "active_requests": self._active[idx],
                            },
                        }
                    }
                }
            return {"dp": dp_map}
