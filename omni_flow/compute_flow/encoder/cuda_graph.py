"""CUDA Graph cache for hook-provided static encoder buckets."""

from __future__ import annotations

from threading import RLock
from omni_flow.compute_flow.utils.cuda_graph import (
    BoundedKeys, CapturedGraph as _CapturedGraph, capture_tensor_graph,
    replay_tensor_graph, drain_graph, inputs_match, DeviceGraphCacheBase,
)
from omni_flow.compute_flow.utils.device import get_device_backend
import traceback
from typing import Any, Callable, Dict, Hashable, Iterator, Tuple

import torch

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _tensor_leaves(
    value: Any, path: str = "output"
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield tensor leaves while rejecting graph-unsafe Python outputs."""

    if isinstance(value, torch.Tensor):
        yield path, value
        return
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            yield from _tensor_leaves(item, f"{path}[{index}]")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _tensor_leaves(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _tensor_leaves(item, f"{path}.{name}")
        return
    raise TypeError(
        f"CUDA Graph output leaf {path} must be a tensor, got {type(value)!r}"
    )


def _compare_tensor_trees(
    graph_output: Any,
    eager_output: Any,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, str]:
    """Compare one replay with eager execution for bring-up verification."""

    graph_leaves = list(_tensor_leaves(graph_output))
    eager_leaves = list(_tensor_leaves(eager_output))
    if [path for path, _ in graph_leaves] != [path for path, _ in eager_leaves]:
        return False, "output structures differ"
    max_diff = 0.0
    for (path, actual), (_, expected) in zip(graph_leaves, eager_leaves):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            return (
                False,
                f"{path} metadata differs: graph={tuple(actual.shape)}/{actual.dtype} "
                f"eager={tuple(expected.shape)}/{expected.dtype}",
            )
        if actual.numel():
            diff = (actual.float() - expected.float()).abs().max().item()
            max_diff = max(max_diff, float(diff))
        if not torch.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True):
            return False, f"{path} is not close (max_abs_diff={max_diff:.6g})"
    return True, f"max_abs_diff={max_diff:.6g}"


class EncoderCUDAGraphRunner(DeviceGraphCacheBase):
    """Capture one graph per static hook bucket and fall back per failing key."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        warmup_steps: int = 2,
        max_entries: int = 8,
        min_hits_before_capture: int = 2,
        verify_replay: bool = False,
        verify_atol: float = 1e-2,
        verify_rtol: float = 1e-2,
    ) -> None:
        self.max_entries = max(0, int(max_entries))
        super().__init__(
            enabled=enabled,
            warmup_steps=warmup_steps,
            disabled_capacity=max(1, self.max_entries),
        )
        self.min_hits_before_capture = max(1, int(min_hits_before_capture))
        self.verify_replay = bool(verify_replay)
        self.verify_atol = float(verify_atol)
        self.verify_rtol = float(verify_rtol)
        self._seen_keys = BoundedKeys(max(64, self.max_entries * 8))
        self._seen_counts: Dict[Hashable, int] = {}

    @staticmethod
    def supports_device(device: torch.device) -> bool:
        """Return whether the device backend supports graph capture/replay."""

        if device.type == "cpu":
            return False
        try:
            return get_device_backend(device).supports_graph_capture()
        except ValueError:
            return False

    def run(self, key, tensors, forward):
        with self._lock:
            return self._run_with_recovery(key, tensors, forward)

    def clear(self):
        with self._lock:
            super().clear()
            self._seen_keys.clear()
            self._seen_counts.clear()

    def _record_key_hit(self, key: Hashable) -> int:
        if self.min_hits_before_capture <= 1:
            return 1
        if key in self._seen_keys:
            hits = self._seen_counts.get(key, 1) + 1
            self._seen_counts[key] = hits
            return hits
        if len(self._seen_keys) >= self._seen_keys.capacity:
            oldest = next(iter(self._seen_keys))
            self._seen_keys.discard(oldest)
            self._seen_counts.pop(oldest, None)
        self._seen_keys.add(key)
        self._seen_counts[key] = 1
        return 1

    def _run_with_recovery(
        self,
        key: Hashable | None,
        tensors: Dict[str, torch.Tensor],
        forward: Callable[[Dict[str, torch.Tensor]], Any],
    ) -> Any:
        try:
            return self._run(key, tensors, forward)
        except Exception as exc:
            if (
                not self.enabled
                or not tensors
                or any(value.device.type == "cpu" for value in tensors.values())
            ):
                raise
            primary_device = next(iter(tensors.values())).device
            if not get_device_backend(primary_device).is_oom_error(exc):
                raise
            if not self._graphs and (key is None or key in self._disabled_keys):
                raise
            logger.warning(
                "[encoder.cuda_graph.memory_pressure] key=%r cached_graphs=%d; "
                "releasing graph pools and retrying eager once",
                key,
                len(self._graphs),
            )

        # Retry outside the except block: its traceback otherwise retains the
        # failed capture/replay frame, including graph pools and intermediates.
        devices = {value.device for value in tensors.values()}
        devices.update(
            value.device
            for captured in self._graphs.values()
            for value in captured.inputs.values()
        )
        for device in devices:
            get_device_backend(device).synchronize(device)
        while self._graphs:
            drain_graph(self._graphs.popitem()[1])
        if key is not None:
            self._disabled_keys.add(key)
        for device in devices:
            get_device_backend(device).empty_cache_on(device)
        # A genuine eager working-set OOM must still propagate to the caller.
        return forward(tensors)

    def _run(
        self,
        key: Hashable | None,
        tensors: Dict[str, torch.Tensor],
        forward: Callable[[Dict[str, torch.Tensor]], Any],
    ) -> Any:
        if (
            not self.enabled
            or key is None
            or key in self._disabled_keys
            or not tensors
            or any(value.device.type == "cpu" for value in tensors.values())
        ):
            return forward(tensors)
        devices = {value.device for value in tensors.values()}
        if len(devices) != 1:
            return forward(tensors)
        device = next(iter(devices))
        backend = get_device_backend(device)
        if (
            not backend.supports_graph_capture()
            or backend.is_current_stream_capturing(device)
        ):
            return forward(tensors)

        captured = self._graphs.get(key)
        newly_captured = False
        if captured is None:
            if self.max_entries == 0 or len(self._graphs) >= self.max_entries:
                if key not in self._disabled_keys:
                    logger.warning(
                        "[encoder.cuda_graph] capture cache full (%d); "
                        "using eager forward for key=%r",
                        self.max_entries,
                        key,
                    )
                self._disabled_keys.add(key)
                return forward(tensors)
            if self._record_key_hit(key) < self.min_hits_before_capture:
                return forward(tensors)
            logger.info(
                "[encoder.cuda_graph.capture_start] key=%r inputs=%s warmup_steps=%d",
                key,
                {
                    name: (tuple(value.shape), str(value.dtype), str(value.device))
                    for name, value in tensors.items()
                },
                self.warmup_steps,
            )
            try:
                captured = self._capture(tensors, forward)
                self._graphs[key] = captured
                newly_captured = True
                logger.info("[encoder.cuda_graph] captured key=%r", key)
            except Exception as error:
                if backend.is_oom_error(error):
                    raise
                logger.exception(
                    "[encoder.cuda_graph] capture failed; disabling key=%r and falling back to eager forward",
                    key,
                )
                traceback.clear_frames(error.__traceback__)
                self._disabled_keys.add(key)
            # Do not retain a failed capture's exception frames while eager
            # computation uses the same request-owned inputs.
            if captured is None:
                return forward(tensors)

        if not inputs_match(captured, tensors):
            drain_graph(captured)
            self._graphs.pop(key, None)
            self._disabled_keys.add(key)
            return forward(tensors)
        graph_output = replay_tensor_graph(captured, tensors)
        if newly_captured and self.verify_replay:
            eager_output = forward(tensors)
            ok, detail = _compare_tensor_trees(
                graph_output,
                eager_output,
                atol=self.verify_atol,
                rtol=self.verify_rtol,
            )
            if not ok:
                logger.error(
                    "[encoder.cuda_graph.verify_failed] key=%r detail=%s; "
                    "disabling graph and returning eager output",
                    key,
                    detail,
                )
                self._disabled_keys.add(key)
                drain_graph(captured)
                self._graphs.pop(key, None)
                return eager_output
            logger.info(
                "[encoder.cuda_graph.verify_ok] key=%r atol=%g rtol=%g %s",
                key,
                self.verify_atol,
                self.verify_rtol,
                detail,
            )
        return graph_output

    def _capture(
        self,
        tensors: Dict[str, torch.Tensor],
        forward: Callable[[Dict[str, torch.Tensor]], Any],
    ) -> _CapturedGraph:
        return capture_tensor_graph(tensors, forward, warmup_steps=self.warmup_steps,
                                    error_mode="thread_local")
