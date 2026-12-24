# SPDX-License-Identifier: Apache-2.0
"""Diffusion model-loop primitives for request-local DBCache reuse."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Mapping, Protocol
from types import SimpleNamespace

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
    _probe_l1: torch.Tensor | None = None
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
            or not math.isfinite(self.threshold)
            or self.threshold < 0
        ):
            raise TorchCacheDitError("threshold must be finite and non-negative")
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
            current, step_index=step_index, force_refresh=force_refresh,
        )
        distributed = reducer is not None and bool(getattr(reducer, "enabled", False))
        if reason is not None and not distributed:
            self.continuous_skips = 0
            self.last_statistic = None
            decision = TorchCacheDitProbe(step_index, False, reason, None)
            self.last_decision = decision
            return decision

        if reason is None:
            assert self.probe is not None
            probe_fp32 = self.probe.float()
            numerator = (current.float() - probe_fp32).abs().sum()
            if self._probe_l1 is None:
                self._probe_l1 = probe_fp32.abs().sum().clamp_min(1e-12)
            denominator = self._probe_l1
        else:
            numerator = torch.zeros((), device=current.device, dtype=torch.float32)
            denominator = torch.zeros_like(numerator)
        if distributed:
            # All ranks participate even on a miss/layout change/budget eviction.
            # Combine refresh consensus and numerical statistics in one collective.
            stats = torch.stack((numerator, denominator, numerator.new_tensor(float(reason is not None))))
            reduced = reducer.all_reduce(stats)
            if isinstance(reduced, torch.Tensor):
                stats = reduced
            numerator, denominator, refresh = stats.unbind()
            refresh_value, statistic = torch.stack((
                refresh, numerator / denominator.clamp_min(1e-12))).tolist()
            if refresh_value > 0:
                self.continuous_skips = 0
                self.last_statistic = None
                decision = TorchCacheDitProbe(step_index, False, reason or "peer_refresh", None)
                self.last_decision = decision
                return decision
        else:
            statistic = float((numerator / denominator.clamp_min(1e-12)).item())
        self.last_statistic = statistic
        if not math.isfinite(statistic) or statistic > float(self.threshold):
            self.continuous_skips = 0
            decision = TorchCacheDitProbe(
                step_index, False,
                "non_finite_statistic" if not math.isfinite(statistic) else "threshold_exceeded",
                statistic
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
        self.residual = (output - probe).detach()
        self._probe_l1 = None
        self.refresh_steps += 1

    def clear_features(self) -> None:
        self.probe = None
        self.residual = None
        self._probe_l1 = None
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
    state: TorchCacheDitState | _BatchedCacheDitState
    release_after_forward: bool


class _BatchedCacheDitState:
    """Logical request states packed temporarily for one physical forward.

    A mixed decision conservatively refreshes the full suffix for the batch.
    This keeps collective order identical and never disables request caching.
    Each request advances once, independent of its current row offset/batch size.
    """
    def __init__(self, entries):
        self.entries = entries
        self.front_block_count = entries[0][0].state.front_block_count

    def _parts(self, value):
        lengths = [length for _, length, _ in self.entries]
        if value.ndim < 1 or value.shape[0] != sum(lengths):
            raise TorchCacheDitError("Cache-DiT request token ranges do not cover the probe")
        return value.split(lengths, dim=0)

    def observe(self, probe, reducer):
        parts = self._parts(probe)
        snapshots = [item.state.skip_steps for item, _, _ in self.entries]
        distributed = reducer is not None and bool(getattr(reducer, "enabled", False))
        if len(self.entries) > 1:
            decisions = self._observe_fused_batch(parts, reducer if distributed else None)
        else:
            decisions = [
                item.state.observe(
                    part,
                    step_index=int(raw["step_index"]),
                    force_refresh=bool(raw.get("force_refresh", False)),
                    reducer=reducer,
                )
                for (item, _, raw), part in zip(self.entries, parts, strict=True)
            ]
        skip = all(decision.skip for decision in decisions)
        if not skip:
            for (item, _, _), decision, previous_skips in zip(
                    self.entries, decisions, snapshots, strict=True):
                if decision.skip:
                    state = item.state
                    state.skip_steps = previous_skips
                    state.continuous_skips = 0
                    state.last_decision = TorchCacheDitProbe(
                        decision.step_index, False, "physical_batch_refresh", decision.statistic)
        return skip

    def _observe_fused_batch(self, parts, reducer) -> list[TorchCacheDitProbe]:
        """Fuse all per-request statistics into one optional collective & one host sync."""

        prepared = []
        triples = []
        need_device_sync = False
        for (item, _, raw), current in zip(self.entries, parts, strict=True):
            state = item.state
            step_index = int(raw["step_index"])
            force_refresh = bool(raw.get("force_refresh", False))
            if not isinstance(current, torch.Tensor) or current.numel() == 0:
                raise TorchCacheDitError("Cache-DiT probe must be a non-empty tensor")
            if (
                isinstance(step_index, bool)
                or not isinstance(step_index, int)
                or step_index <= state.last_step
            ):
                raise TorchCacheDitError(
                    "Cache-DiT step_index must increase strictly per state"
                )
            state.last_step = step_index
            reason = state._refresh_reason(
                current, step_index=step_index, force_refresh=force_refresh
            )
            if reason is None:
                assert state.probe is not None
                probe_fp32 = state.probe.float()
                numerator = (current.float() - probe_fp32).abs().sum()
                if state._probe_l1 is None:
                    state._probe_l1 = probe_fp32.abs().sum().clamp_min(1e-12)
                denominator = state._probe_l1
                need_device_sync = True
            else:
                numerator = torch.zeros((), device=current.device, dtype=torch.float32)
                denominator = torch.zeros_like(numerator)
            triples.append(
                torch.stack(
                    (numerator, denominator, numerator.new_tensor(float(reason is not None)))
                )
            )
            prepared.append((state, step_index, reason))

        if reducer is None and not need_device_sync:
            host_rows = [(1.0, 0.0) for _ in prepared]
        else:
            packed = torch.stack(triples, dim=0)
            if reducer is not None:
                reduced = reducer.all_reduce(packed)
                if isinstance(reduced, torch.Tensor):
                    packed = reduced
            numerators = packed[:, 0]
            denominators = packed[:, 1].clamp_min(1e-12)
            refreshes = packed[:, 2]
            host_rows = torch.stack((refreshes, numerators / denominators), dim=1).tolist()

        decisions: list[TorchCacheDitProbe] = []
        for (state, step_index, reason), (refresh_value, statistic) in zip(
            prepared, host_rows, strict=True
        ):
            if refresh_value > 0:
                state.continuous_skips = 0
                state.last_statistic = None
                decision = TorchCacheDitProbe(
                    step_index, False, reason or "peer_refresh", None
                )
            else:
                state.last_statistic = statistic
                if not math.isfinite(statistic) or statistic > float(state.threshold):
                    state.continuous_skips = 0
                    decision = TorchCacheDitProbe(
                        step_index,
                        False,
                        "non_finite_statistic"
                        if not math.isfinite(statistic)
                        else "threshold_exceeded",
                        statistic,
                    )
                else:
                    state.continuous_skips += 1
                    state.skip_steps += 1
                    decision = TorchCacheDitProbe(
                        step_index, True, "threshold_hit", statistic
                    )
            state.last_decision = decision
            decisions.append(decision)
        return decisions

    def reuse(self, probe):
        values = [item.state.reuse(part) for (item, _, _), part in
                  zip(self.entries, self._parts(probe), strict=True)]
        return values[0] if len(values) == 1 else torch.cat(values, dim=0)

    def publish(self, probe, output):
        for (item, _, _), front, final in zip(
                self.entries, self._parts(probe), self._parts(output), strict=True):
            item.state.publish(front, final)


def torch_distributed_cache_dit_reducer(context=None) -> SumReducer | None:
    from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context
    context = tensor_parallel_context(context)
    return context if context.enabled else None


class TorchCacheDitRegistry:
    """Bounded per-model registry for request/branch-local device features."""

    def __init__(self, *, context=None) -> None:
        self._states: dict[str, TorchCacheDitState] = {}
        # Capture the model's explicit group during construction. Do not use
        # unrelated WORLD state when a standalone tower shares the process.
        self._reducer = torch_distributed_cache_dit_reducer(context)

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
        requests = raw.get("requests")
        if requests is not None:
            if not isinstance(requests, (list, tuple)) or not requests:
                raise TorchCacheDitError("Cache-DiT requests must be a non-empty sequence")
            if any(not isinstance(item, Mapping) for item in requests):
                raise TorchCacheDitError("Cache-DiT request must be a mapping")
            keys = [item.get("state_key") for item in requests]
            if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
                raise TorchCacheDitError("Cache-DiT logical request keys must be non-empty and unique")
            if any(type(item.get("token_count")) is not int or item["token_count"] <= 0
                   for item in requests):
                raise TorchCacheDitError("Cache-DiT request token_count must be positive")
            capacity = int(raw.get("max_cached_states", 0))
            if capacity < len(requests):
                raise TorchCacheDitError("Cache-DiT capacity cannot hold this physical batch")
            # Validate a batch transactionally: malformed metadata must not evict
            # unrelated requests or partially register the first batch members.
            staged = object.__new__(TorchCacheDitRegistry)
            staged._states = self._states.copy()
            staged._reducer = self._reducer
            missing = sum(key not in staged._states for key in keys)
            for key in tuple(staged._states):
                if len(staged._states) + missing <= capacity:
                    break
                if key not in keys:
                    staged._states.pop(key)
            common = {key: value for key, value in raw.items() if key != "requests"}
            entries = []
            for item in requests:
                if set(item) - {"state_key", "token_count", "step_index", "release_after_forward", "force_refresh"}:
                    raise TorchCacheDitError("Cache-DiT request contains unsupported policy overrides")
                individual = dict(common, **item)
                entry = staged.begin(SimpleNamespace(extra={CACHE_DIT_METADATA_KEY: individual}),
                                   layer_count=layer_count)
                entries.append((entry, item["token_count"], individual))
            self._states = staged._states
            return TorchCacheDitInvocation("physical_batch", _BatchedCacheDitState(entries), False)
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
            state = TorchCacheDitState(
                front_count,
                warmup_steps,
                threshold,
                max_continuous_skips,
                force_refresh_steps,
            )
            if len(self._states) >= max_states:
                # Ordered dictionaries preserve insertion order. Evicting the
                # oldest completed/inactive request is deterministic on every
                # TP rank because metadata dispatch is collective.
                self._states.pop(next(iter(self._states)))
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
        if isinstance(invocation.state, _BatchedCacheDitState):
            return invocation.state.observe(probe, self._reducer)
        return invocation.state.should_skip(
            probe,
            step_index=int(raw["step_index"]),
            force_refresh=bool(raw.get("force_refresh", False)),
            context=self._reducer,
        )

    def finish(self, invocation: TorchCacheDitInvocation) -> None:
        if isinstance(invocation.state, _BatchedCacheDitState):
            for entry, _, _ in invocation.state.entries:
                self.finish(entry)
            return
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
        if resident <= max_bytes:
            return
        if isinstance(invocation.state, _BatchedCacheDitState):
            active_keys = {entry.key for entry, _, _ in invocation.state.entries}
        else:
            active_keys = {invocation.key}
        ordered_states = [
            state for key, state in self._states.items() if key not in active_keys
        ] + [
            state for key, state in self._states.items() if key in active_keys
        ]
        for state in ordered_states:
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
