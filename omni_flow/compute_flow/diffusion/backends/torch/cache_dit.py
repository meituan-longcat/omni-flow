# SPDX-License-Identifier: Apache-2.0
"""Diffusion V2 configuration lowering for the shared Cache-DiT ABI."""

from __future__ import annotations

from typing import Any

from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import (
    CACHE_DIT_METADATA_KEY,
    SumReducer,
    TorchCacheDitError,
    TorchCacheDitInvocation,
    TorchCacheDitProbe,
    TorchCacheDitRegistry,
    TorchCacheDitState,
    torch_distributed_cache_dit_reducer,
)

from ...config import CacheAccelerationConfig


def build_cache_dit_metadata(
    runtime: Any,
    *,
    state_key: str,
    step_index: int,
    release_after_forward: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build the small model-extra ABI consumed by the transformer loop.

    The deployment config is removed before constructing SGLang ``ServerArgs``
    and attached to the resident runtime. Only scalar policy and identity data
    cross the external-forward boundary; cached features stay on each model
    rank's device.
    """

    config = getattr(runtime, "cache_acceleration_config", None)
    if not isinstance(config, CacheAccelerationConfig) or config.backend == "none":
        return {}
    policy = config.cache_dit
    if policy is None:
        raise TorchCacheDitError("cache_dit backend has no policy")
    if policy.profile != "dbcache":
        raise TorchCacheDitError(
            f"resident SGLang model loop does not implement {policy.profile!r}"
        )
    if not isinstance(state_key, str) or not state_key:
        raise TorchCacheDitError("Cache-DiT state_key must be non-empty")
    if (
        isinstance(step_index, bool)
        or not isinstance(step_index, int)
        or step_index < 0
    ):
        raise TorchCacheDitError("Cache-DiT step_index must be non-negative")
    front_count = len(policy.front_blocks) if policy.front_blocks else 1
    return {
        CACHE_DIT_METADATA_KEY: {
            "state_key": state_key,
            "step_index": step_index,
            "front_block_count": front_count,
            "warmup_steps": policy.warmup_steps,
            "threshold": float(policy.threshold or 0.0),
            "max_continuous_skips": policy.max_continuous_skips,
            "force_refresh_steps": policy.force_refresh_steps,
            "force_refresh": bool(force_refresh),
            "release_after_forward": bool(release_after_forward),
            "max_bytes": config.max_bytes,
            "max_cached_states": config.max_cached_states,
        }
    }


def build_batched_cache_dit_metadata(runtime: Any, requests) -> dict[str, Any]:
    """Pack logical request identities/ranges without keying cache by batch."""
    requests = tuple(dict(item) for item in requests)
    if not requests:
        raise TorchCacheDitError("Cache-DiT batch requires logical requests")
    first = requests[0]
    metadata = build_cache_dit_metadata(runtime, state_key=first["state_key"],
        step_index=first["step_index"])
    if not metadata:
        return {}
    policy = metadata[CACHE_DIT_METADATA_KEY]
    for key in ("state_key", "step_index", "release_after_forward", "force_refresh"):
        policy.pop(key, None)
    policy["requests"] = requests
    return metadata


__all__ = (
    "CACHE_DIT_METADATA_KEY",
    "SumReducer",
    "TorchCacheDitError",
    "TorchCacheDitInvocation",
    "TorchCacheDitProbe",
    "TorchCacheDitRegistry",
    "TorchCacheDitState",
    "build_cache_dit_metadata",
    "build_batched_cache_dit_metadata",
    "torch_distributed_cache_dit_reducer",
)
