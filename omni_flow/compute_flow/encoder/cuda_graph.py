"""CUDA Graph cache for hook-provided static encoder buckets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Iterator, Tuple

import torch

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _clone_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_tree(item) for item in value)
    if isinstance(value, list):
        return [_clone_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    raise TypeError(f"CUDA Graph output must be a tensor tree, got {type(value)!r}")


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


@dataclass
class _CapturedGraph:
    graph: torch.cuda.CUDAGraph
    inputs: Dict[str, torch.Tensor]
    output: Any


class EncoderCUDAGraphRunner:
    """Capture one graph per static hook bucket and fall back per failing key."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        warmup_steps: int = 2,
        max_entries: int = 8,
        verify_replay: bool = False,
        verify_atol: float = 1e-2,
        verify_rtol: float = 1e-2,
    ) -> None:
        self.enabled = bool(enabled)
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_entries = max(0, int(max_entries))
        self.verify_replay = bool(verify_replay)
        self.verify_atol = float(verify_atol)
        self.verify_rtol = float(verify_rtol)
        self._graphs: Dict[Hashable, _CapturedGraph] = {}
        self._disabled_keys: set[Hashable] = set()

    @staticmethod
    def supports_device(device: torch.device) -> bool:
        """This runner is intentionally CUDA-specific."""

        return device.type == "cuda"

    @property
    def captured_keys(self) -> tuple[Hashable, ...]:
        return tuple(self._graphs)

    def run(
        self,
        key: Hashable | None,
        tensors: Dict[str, torch.Tensor],
        forward: Callable[[Dict[str, torch.Tensor]], Any],
    ) -> Any:
        if (
            not self.enabled
            or key is None
            or key in self._disabled_keys
            or not torch.cuda.is_available()
            or any(value.device.type != "cuda" for value in tensors.values())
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
            except Exception:
                logger.exception(
                    "[encoder.cuda_graph] capture failed; disabling key=%r and falling back to eager forward",
                    key,
                )
                self._disabled_keys.add(key)
                return forward(tensors)

        if set(captured.inputs) != set(tensors):
            logger.warning(
                "[encoder.cuda_graph] input names changed for key=%r; using eager forward",
                key,
            )
            self._disabled_keys.add(key)
            return forward(tensors)
        for name, value in tensors.items():
            static = captured.inputs[name]
            if (
                static.shape != value.shape
                or static.dtype != value.dtype
                or static.device != value.device
            ):
                logger.warning(
                    "[encoder.cuda_graph] input metadata changed for key=%r name=%s; "
                    "graph=%s/%s/%s eager=%s/%s/%s",
                    key,
                    name,
                    tuple(static.shape),
                    static.dtype,
                    static.device,
                    tuple(value.shape),
                    value.dtype,
                    value.device,
                )
                self._disabled_keys.add(key)
                return forward(tensors)
            static.copy_(value)
        logger.debug(
            "[encoder.cuda_graph.replay_start] key=%r stream=%s memory_allocated_mib=%.1f",
            key,
            torch.cuda.current_stream(),
            torch.cuda.memory_allocated() / (1024 * 1024),
        )
        captured.graph.replay()
        logger.debug("[encoder.cuda_graph.replay_done] key=%r", key)
        graph_output = _clone_tree(captured.output)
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
        static_inputs = {name: value.clone() for name, value in tensors.items()}
        stream = torch.cuda.Stream(device=next(iter(static_inputs.values())).device)
        current = torch.cuda.current_stream(device=stream.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(self.warmup_steps):
                forward(static_inputs)
        current.wait_stream(stream)
        torch.cuda.synchronize(stream.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = forward(static_inputs)
        list(_tensor_leaves(output))
        current.wait_stream(stream)
        return _CapturedGraph(graph=graph, inputs=static_inputs, output=output)
