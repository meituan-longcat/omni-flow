"""Capacity configuration and error values consumed by native admission.

Rust owns capacity waits, retry scheduling and request lifecycle. This module
contains no Python polling, waiter registry or resource-worker implementation.
"""
from dataclasses import dataclass
import asyncio
import math
import os


class ResourceBusy(RuntimeError):
    def __init__(self, reason, **capacity):
        super().__init__(reason)
        self.reason = reason
        self.capacity = capacity

    def to_dict(self):
        return {"status": "retry", "reason": self.reason, "capacity": self.capacity}


class CapacityRetryCancelled(asyncio.CancelledError):
    """A stopped delivery retry, with explicit ownership uncertainty."""

    def __init__(self, reason, *, pending_delivery=False):
        super().__init__(f"delivery retry cancelled: {reason}")
        self.pending_delivery = pending_delivery


class ResourceDrainError(OSError):
    """The MM could not confirm that an existing physical attempt stopped."""


@dataclass(frozen=True)
class BackpressureConfig:
    poll_interval_ms: float = 5.0
    warn_after_ms: float = 5000.0
    warn_interval_ms: float = 5000.0

    def __post_init__(self):
        for name in ("poll_interval_ms", "warn_after_ms", "warn_interval_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"backpressure.{name} must be finite and positive")

    @classmethod
    def from_config(cls, config=None, global_config=None):
        values = {}
        for field in cls.__dataclass_fields__:
            raw = os.environ.get(f"OMNI_FLOW_BACKPRESSURE_{field.upper()}")
            if raw is not None:
                values[field] = float(raw)
        values.update((global_config or {}).get("backpressure") or {})
        values.update((config or {}).get("backpressure") or {})
        return cls(**values)
