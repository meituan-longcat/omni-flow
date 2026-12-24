"""Shared compute-role health tracking and busy-vs-stalled classification."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Iterator, Mapping


_FATAL_DEVICE_ERROR_MARKERS = (
    "device-side assert",
    "illegal memory access",
    "cuda error: an illegal",
    "cuda error: unspecified launch failure",
    "cuda error: hardware stack error",
    "cuda error: launch timeout",
    "cuda error: ecc uncorrectable",
    "nccl",
    "hccl",
    "aclrt",
    "device lost",
    "xid",
)


def is_fatal_device_error(error: BaseException) -> bool:
    """Return True when an exception indicates unrecoverable device/collective corruption."""
    message = str(error).lower()
    if not message:
        return False
    return any(marker in message for marker in _FATAL_DEVICE_ERROR_MARKERS)


def stall_timeout_from_config(
    config: Mapping[str, Any] | None,
    *,
    default: float | None = None,
) -> float | None:
    """Parse generic ``health_stall_timeout_seconds`` from a role config."""
    if not isinstance(config, Mapping):
        return default
    raw = config.get("health_stall_timeout_seconds")
    if raw is None:
        backend_params = config.get("backend_params")
        if isinstance(backend_params, Mapping):
            raw = backend_params.get("health_stall_timeout_seconds")
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError("health_stall_timeout_seconds must be a positive number or None")
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("health_stall_timeout_seconds must be positive and finite")
    return value


@dataclass(frozen=True)
class HealthReport:
    healthy: bool
    state: str
    busy: bool
    active_work: int
    progress_seq: int
    stall_seconds: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "state": self.state,
            "busy": self.busy,
            "active_work": self.active_work,
            "progress_seq": self.progress_seq,
            "stall_seconds": round(self.stall_seconds, 3),
            "detail": self.detail,
        }


class ComputeHealthTracker:
    """Thread-safe progress tracker that separates busy work from hung execution.

    - Idle (`active_work == 0`): always healthy unless a fatal error was latched.
    - Busy (`active_work > 0`) with progress within `stall_timeout_seconds`: healthy (`busy`).
    - Busy with no progress beyond `stall_timeout_seconds`: unhealthy (`stalled`).
    - Latched fatal error (e.g. crashed subprocess or sticky CUDA/NCCL error): unhealthy (`fatal`).
    """

    def __init__(
        self,
        *,
        stall_timeout_seconds: float | None = None,
        clock=time.monotonic,
    ) -> None:
        if stall_timeout_seconds is not None:
            if (
                isinstance(stall_timeout_seconds, bool)
                or not math.isfinite(float(stall_timeout_seconds))
                or float(stall_timeout_seconds) <= 0.0
            ):
                raise ValueError("stall_timeout_seconds must be positive and finite")
            stall_timeout_seconds = float(stall_timeout_seconds)
        self._stall_timeout_seconds = stall_timeout_seconds
        self._clock = clock
        self._lock = threading.Lock()
        now = float(self._clock())
        self._active_work = 0
        self._last_observed_active = 0
        self._progress_seq = 0
        self._last_progress_ts = now
        self._fatal_reason: str | None = None

    @property
    def stall_timeout_seconds(self) -> float | None:
        return self._stall_timeout_seconds

    def set_stall_timeout(self, stall_timeout_seconds: float | None) -> None:
        if stall_timeout_seconds is not None:
            if (
                isinstance(stall_timeout_seconds, bool)
                or not math.isfinite(float(stall_timeout_seconds))
                or float(stall_timeout_seconds) <= 0.0
            ):
                raise ValueError("stall_timeout_seconds must be positive and finite")
            stall_timeout_seconds = float(stall_timeout_seconds)
        with self._lock:
            self._stall_timeout_seconds = stall_timeout_seconds

    def begin_work(self, units: int = 1) -> int:
        if units <= 0:
            raise ValueError("units must be positive")
        now = float(self._clock())
        with self._lock:
            if self._active_work == 0:
                self._last_progress_ts = now
            self._active_work += units
            self._last_observed_active = max(self._last_observed_active, self._active_work)
            return self._active_work

    def record_progress(self, delta: int = 1) -> int:
        if delta < 0:
            raise ValueError("delta must be non-negative")
        now = float(self._clock())
        with self._lock:
            self._progress_seq += delta
            self._last_progress_ts = now
            return self._progress_seq

    def end_work(self, units: int = 1, *, progressed: bool = True) -> int:
        if units <= 0:
            raise ValueError("units must be positive")
        now = float(self._clock())
        with self._lock:
            if progressed:
                self._progress_seq += 1
                self._last_progress_ts = now
            self._active_work = max(0, self._active_work - units)
            return self._active_work

    def mark_fatal(self, reason: str) -> None:
        text = str(reason or "fatal backend error").strip() or "fatal backend error"
        with self._lock:
            if self._fatal_reason is None:
                self._fatal_reason = text

    def clear_fatal(self) -> None:
        with self._lock:
            self._fatal_reason = None

    def observe_error(self, error: BaseException) -> bool:
        if is_fatal_device_error(error):
            self.mark_fatal(f"{type(error).__name__}: {error}")
            return True
        return False

    @contextmanager
    def track_work(self, units: int = 1) -> Iterator[None]:
        self.begin_work(units)
        progressed = False
        try:
            yield
            progressed = True
        except BaseException as error:
            self.observe_error(error)
            raise
        finally:
            self.end_work(units, progressed=progressed)

    def evaluate(
        self,
        *,
        now: float | None = None,
        external_active: int = 0,
        external_fatal: str | None = None,
    ) -> HealthReport:
        current = float(self._clock() if now is None else now)
        with self._lock:
            active = max(self._active_work, int(external_active or 0))
            if active > 0 and self._last_observed_active == 0 and self._active_work == 0:
                self._last_progress_ts = current
            self._last_observed_active = active
            progress_seq = self._progress_seq
            fatal = external_fatal or self._fatal_reason
            stall_seconds = max(0.0, current - self._last_progress_ts) if active > 0 else 0.0
            timeout = self._stall_timeout_seconds

        if fatal:
            return HealthReport(
                healthy=False,
                state="fatal",
                busy=active > 0,
                active_work=active,
                progress_seq=progress_seq,
                stall_seconds=stall_seconds,
                detail=str(fatal),
            )
        if active <= 0:
            return HealthReport(
                healthy=True,
                state="idle",
                busy=False,
                active_work=0,
                progress_seq=progress_seq,
                stall_seconds=0.0,
                detail="",
            )
        if timeout is not None and stall_seconds > timeout:
            return HealthReport(
                healthy=False,
                state="stalled",
                busy=True,
                active_work=active,
                progress_seq=progress_seq,
                stall_seconds=stall_seconds,
                detail=f"no progress for {stall_seconds:.1f}s (limit {timeout:.1f}s)",
            )
        return HealthReport(
            healthy=True,
            state="busy",
            busy=True,
            active_work=active,
            progress_seq=progress_seq,
            stall_seconds=stall_seconds,
            detail="",
        )


__all__ = [
    "ComputeHealthTracker",
    "HealthReport",
    "is_fatal_device_error",
    "stall_timeout_from_config",
]
