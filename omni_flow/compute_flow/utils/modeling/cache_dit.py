# SPDX-License-Identifier: Apache-2.0
"""Shared PyTorch model-loop primitives for request-local DBCache reuse."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Mapping, Protocol

import torch

CACHE_DIT_METADATA_KEY = "omni_flow_cache_dit"
logger = logging.getLogger(__name__)


class TorchCacheDitError(RuntimeError):
    """Raised when device feature reuse would be ambiguous or unsafe."""


class SumReducer(Protocol):
    """Small process-group seam used for TP/SP-convergent statistics."""

    @property
    def enabled(self) -> bool: ...

    def all_reduce(self, value: torch.Tensor) -> object: ...


@dataclass(frozen=True, slots=True)
class TorchCacheDitProbe:
    step_index: int
    skip: bool
    reason: str
    statistic: float | None


@dataclass(slots=True)
class TorchCacheDitState:
    """One request/branch-group DBCache state held on the model device.

    The model always executes its declared front prefix before calling
    :meth:`should_skip`. A skip reuses ``probe + residual``; a refresh runs
    the remaining blocks and calls :meth:`publish`. State is never stored on
    module parameters, preventing cross-request and cross-chunk contamination.
    """

    front_block_count: int
    warmup_steps: int
    threshold: float
    max_continuous_skips: int
    force_refresh_steps: tuple[int, ...] = ()
    probe: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    continuous_skips: int = 0
    skip_steps: int = 0
    refresh_steps: int = 0
    last_statistic: float | None = None
    last_step: int = -1
    last_decision: TorchCacheDitProbe | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.front_block_count, bool)
            or not isinstance(self.front_block_count, int)
            or self.front_block_count <= 0
        ):
            raise TorchCacheDitError("front_block_count must be positive")
        if (
            isinstance(self.warmup_steps, bool)
            or not isinstance(self.warmup_steps, int)
            or self.warmup_steps < 0
        ):
            raise TorchCacheDitError("warmup_steps cannot be negative")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or self.threshold < 0
        ):
            raise TorchCacheDitError("threshold cannot be negative")
        if (
            isinstance(self.max_continuous_skips, bool)
            or not isinstance(self.max_continuous_skips, int)
            or self.max_continuous_skips < 0
        ):
            raise TorchCacheDitError("max_continuous_skips cannot be negative")
        steps = tuple(self.force_refresh_steps)
        if any(
            isinstance(step, bool) or not isinstance(step, int) or step < 0
            for step in steps
        ) or len(set(steps)) != len(steps):
            raise TorchCacheDitError(
                "force_refresh_steps must be unique non-negative integers"
            )
        self.force_refresh_steps = tuple(sorted(steps))

    @staticmethod
    def _same_layout(left: torch.Tensor, right: torch.Tensor) -> bool:
        return (
            left.shape == right.shape
            and left.device == right.device
            and left.dtype == right.dtype
        )

    def _refresh_reason(
        self,
        current: torch.Tensor,
        *,
        step_index: int,
        force_refresh: bool,
    ) -> str | None:
        if force_refresh:
            return "forced_refresh"
        if step_index < self.warmup_steps:
            return "warmup"
        if step_index in self.force_refresh_steps:
            return "configured_refresh"
        if self.probe is None or self.residual is None:
            return "cache_miss"
        if not self._same_layout(current, self.probe) or not self._same_layout(
            current, self.residual
        ):
            self.clear_features()
            return "layout_changed"
        if (
            self.max_continuous_skips > 0
            and self.continuous_skips >= self.max_continuous_skips
        ):
            return "max_continuous_skips"
        return None

    def observe(
        self,
        current: torch.Tensor,
        *,
        step_index: int,
        force_refresh: bool = False,
        reducer: SumReducer | None = None,
    ) -> TorchCacheDitProbe:
        if not isinstance(current, torch.Tensor) or current.numel() == 0:
            raise TorchCacheDitError("Cache-DiT probe must be a non-empty tensor")
        if (
            isinstance(step_index, bool)
            or not isinstance(step_index, int)
            or step_index <= self.last_step
        ):
            raise TorchCacheDitError(
                "Cache-DiT step_index must increase strictly per state"
            )
        self.last_step = step_index
        reason = self._refresh_reason(
            current,
            step_index=step_index,
            force_refresh=force_refresh,
        )
        if reason is not None:
            self.continuous_skips = 0
            self.last_statistic = None
            decision = TorchCacheDitProbe(step_index, False, reason, None)
            self.last_decision = decision
            return decision

        assert self.probe is not None
        numerator = (current.float() - self.probe.float()).abs().sum()
        denominator = self.probe.float().abs().sum().clamp_min(1e-12)
        if reducer is not None and bool(getattr(reducer, "enabled", False)):
            pair = torch.stack((numerator, denominator))
            reduced = reducer.all_reduce(pair)
            if isinstance(reduced, torch.Tensor):
                pair = reduced
            numerator, denominator = pair.unbind()
        statistic = float((numerator / denominator.clamp_min(1e-12)).item())
        self.last_statistic = statistic
        if statistic > float(self.threshold):
            self.continuous_skips = 0
            decision = TorchCacheDitProbe(
                step_index, False, "threshold_exceeded", statistic
            )
        else:
            self.continuous_skips += 1
            self.skip_steps += 1
            decision = TorchCacheDitProbe(step_index, True, "threshold_hit", statistic)
        self.last_decision = decision
        return decision

    def should_skip(
        self,
        current: torch.Tensor,
        *,
        step_index: int,
        force_refresh: bool,
        context: SumReducer | None = None,
    ) -> bool:
        """Compatibility surface for model loops; prefer :meth:`observe`."""

        return self.observe(
            current,
            step_index=step_index,
            force_refresh=force_refresh,
            reducer=context,
        ).skip

    def reuse(self, current: torch.Tensor) -> torch.Tensor:
        if (
            self.last_decision is None
            or not self.last_decision.skip
            or self.residual is None
        ):
            raise TorchCacheDitError("reuse requires the latest skip decision")
        if not self._same_layout(current, self.residual):
            raise TorchCacheDitError("cached residual layout differs from probe")
        return current + self.residual

    def publish(self, probe: torch.Tensor, output: torch.Tensor) -> None:
        if self.last_decision is None or self.last_decision.skip:
            raise TorchCacheDitError("publish requires a refresh decision")
        if not isinstance(probe, torch.Tensor) or not isinstance(output, torch.Tensor):
            raise TorchCacheDitError("Cache-DiT features must be tensors")
        if not self._same_layout(probe, output):
            raise TorchCacheDitError("front probe and back output layouts differ")
        self.probe = probe.detach().clone()
        self.residual = (output - probe).detach().clone()
        self.refresh_steps += 1

    def clear_features(self) -> None:
        self.probe = None
        self.residual = None
        self.continuous_skips = 0

    @property
    def resident_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for value in (self.probe, self.residual)
            if value is not None
        )


@dataclass(frozen=True, slots=True)
class TorchCacheDitInvocation:
    """Validated model-loop view of one request-local Cache-DiT state."""

    key: str
    state: TorchCacheDitState
    release_after_forward: bool


class _TorchDistributedReducer:
    """Backend-neutral world-group reducer for a distributed model leaf."""

    @property
    def enabled(self) -> bool:
        return torch.distributed.is_available() and torch.distributed.is_initialized()

    def all_reduce(self, value: torch.Tensor) -> object:
        return torch.distributed.all_reduce(value)


def torch_distributed_cache_dit_reducer() -> SumReducer | None:
    reducer = _TorchDistributedReducer()
    return reducer if reducer.enabled else None


class TorchCacheDitRegistry:
    """Bounded per-model registry for request/branch-local device features."""

    def __init__(self) -> None:
        self._states: dict[str, TorchCacheDitState] = {}

    @staticmethod
    def _metadata(forward_batch: Any) -> Mapping[str, Any] | None:
        extras = getattr(forward_batch, "extra", None) or {}
        raw = (
            extras.get(CACHE_DIT_METADATA_KEY) if isinstance(extras, Mapping) else None
        )
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise TorchCacheDitError("Cache-DiT model metadata must be a mapping")
        return raw

    def begin(
        self, forward_batch: Any, *, layer_count: int
    ) -> TorchCacheDitInvocation | None:
        raw = self._metadata(forward_batch)
        if raw is None:
            return None
        key = raw.get("state_key")
        if not isinstance(key, str) or not key:
            raise TorchCacheDitError("Cache-DiT model metadata has no state_key")
        front_count = int(raw.get("front_block_count", 0))
        if not 0 < front_count < int(layer_count):
            raise TorchCacheDitError(
                "Cache-DiT front blocks must be a strict transformer prefix"
            )
        warmup_steps = int(raw.get("warmup_steps", 0))
        threshold = float(raw.get("threshold", 0.0))
        max_continuous_skips = int(raw.get("max_continuous_skips", 0))
        force_refresh_steps = tuple(
            int(item) for item in raw.get("force_refresh_steps", ())
        )
        state = self._states.get(key)
        if state is None:
            max_states = int(raw.get("max_cached_states", 0))
            if max_states < 1:
                raise TorchCacheDitError("Cache-DiT max_cached_states must be positive")
            if len(self._states) >= max_states:
                # Ordered dictionaries preserve insertion order. Evicting the
                # oldest completed/inactive request is deterministic on every
                # TP rank because metadata dispatch is collective.
                self._states.pop(next(iter(self._states)))
            state = TorchCacheDitState(
                front_count,
                warmup_steps,
                threshold,
                max_continuous_skips,
                force_refresh_steps,
            )
            self._states[key] = state
        elif (
            state.front_block_count,
            state.warmup_steps,
            float(state.threshold),
            state.max_continuous_skips,
            state.force_refresh_steps,
        ) != (
            front_count,
            warmup_steps,
            threshold,
            max_continuous_skips,
            tuple(sorted(force_refresh_steps)),
        ):
            raise TorchCacheDitError("Cache-DiT policy changed within a request")
        return TorchCacheDitInvocation(
            key,
            state,
            bool(raw.get("release_after_forward", False)),
        )

    def decision(
        self,
        invocation: TorchCacheDitInvocation,
        probe: torch.Tensor,
        *,
        forward_batch: Any,
    ) -> bool:
        raw = self._metadata(forward_batch)
        assert raw is not None
        return invocation.state.should_skip(
            probe,
            step_index=int(raw["step_index"]),
            force_refresh=bool(raw.get("force_refresh", False)),
            context=torch_distributed_cache_dit_reducer(),
        )

    def finish(self, invocation: TorchCacheDitInvocation) -> None:
        if invocation.release_after_forward:
            state = invocation.state
            logger.info(
                "Cache-DiT request complete key=%s skips=%d refreshes=%d "
                "resident_bytes=%d last_step=%d",
                invocation.key,
                state.skip_steps,
                state.refresh_steps,
                state.resident_bytes,
                state.last_step,
            )
            self._states.pop(invocation.key, None)

    def enforce_budget(
        self, invocation: TorchCacheDitInvocation, forward_batch: Any
    ) -> None:
        raw = self._metadata(forward_batch)
        assert raw is not None
        max_bytes = int(raw.get("max_bytes", 0))
        if max_bytes < 1:
            raise TorchCacheDitError("Cache-DiT max_bytes must be positive")
        resident = self.resident_bytes
        for state in self._states.values():
            if resident <= max_bytes:
                break
            released = state.resident_bytes
            state.clear_features()
            resident -= released

    @property
    def resident_bytes(self) -> int:
        return sum(state.resident_bytes for state in self._states.values())


__all__ = (
    "CACHE_DIT_METADATA_KEY",
    "SumReducer",
    "TorchCacheDitError",
    "TorchCacheDitInvocation",
    "TorchCacheDitProbe",
    "TorchCacheDitRegistry",
    "TorchCacheDitState",
    "torch_distributed_cache_dit_reducer",
)
