"""Shared accelerator graph capture buffers and their physical completion boundary.

Policy (lazy/explicit capture, verification and OOM recovery) stays with the
caller. No resource allocation authority or execution threads live here.
"""
from __future__ import annotations
from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableSet, Sequence
from dataclasses import dataclass, field
import logging
from threading import RLock
from typing import Any

_LOGGER = logging.getLogger(__name__)


class BoundedKeys(MutableSet):
    """Bounded FIFO negative cache; expired entries may be retried safely."""
    def __init__(self, capacity):
        self.capacity = max(1, int(capacity))
        self._keys = OrderedDict()

    def __contains__(self, key):
        return key in self._keys

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def add(self, key):
        if key in self._keys:
            return
        if len(self._keys) >= self.capacity:
            self._keys.popitem(last=False)
        self._keys[key] = None

    def discard(self, key):
        self._keys.pop(key, None)

    def clear(self):
        self._keys.clear()


def tensor_leaves(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_leaves(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_leaves(item)
    else:
        raise TypeError(f"CUDA Graph outputs must be tensor trees, got {type(value)!r}")


def clone_tensor_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(clone_tensor_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tensor_tree(item) for item in value]
    if isinstance(value, dict):
        return {name: clone_tensor_tree(item) for name, item in value.items()}
    raise TypeError("CUDA Graph output contains a non-tensor leaf")


@dataclass
class CapturedGraph:
    graph: Any
    inputs: dict
    output: Any
    resident_bytes: int = 0
    completed: Any = None
    lock: Any = field(default_factory=RLock)


class DeviceGraphCacheBase:
    """Shared device-neutral lock, capture cache, and drain lifecycle for graph runners."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        warmup_steps: int = 2,
        disabled_capacity: int = 128,
    ) -> None:
        self.enabled = bool(enabled)
        self.warmup_steps = max(1, int(warmup_steps))
        self._graphs: dict[Any, CapturedGraph] = {}
        self._disabled_keys = BoundedKeys(max(1, int(disabled_capacity)))
        self._lock = RLock()

    @property
    def captured_keys(self) -> tuple[Any, ...]:
        return tuple(self._graphs)

    @property
    def disabled_keys(self) -> tuple[Any, ...]:
        return tuple(self._disabled_keys)

    def is_captured(self, key: Any) -> bool:
        return key is not None and key in self._graphs

    def clear(self) -> None:
        with self._lock:
            for captured in self._graphs.values():
                drain_graph(captured)
            self._graphs.clear()
            self._disabled_keys.clear()

    @staticmethod
    def resolve_single_accelerator_device(
        tensors: Mapping[str, Any], *, expected_device_type: str | None = None
    ) -> Any | None:
        if not tensors:
            return None
        devices = {value.device for value in tensors.values()}
        if len(devices) != 1:
            return None
        device = next(iter(devices))
        if device.type == "cpu":
            return None
        if expected_device_type is not None and device.type != expected_device_type:
            return None
        return device


def capture_tensor_graph(inputs, forward, *, warmup_steps=2, error_mode="thread_local"):
    from omni_flow.compute_flow.utils.device import get_device_backend
    import torch
    devices = {value.device for value in inputs.values()}
    if len(devices) != 1:
        raise ValueError("a device graph bucket requires one device")
    device = next(iter(devices))
    from omni_flow.compute_flow.utils.device import default_accelerator_type
    backend = get_device_backend(
        (default_accelerator_type() or "cuda") if device.type == "cpu" else device
    )
    if not backend.supports_graph_capture() and backend.graph_capture_runtime() is None:
        raise RuntimeError(
            f"device backend {device.type!r} does not support graph capture"
        )
    # Static inputs must also be writable when replay runs outside inference mode.
    with torch.inference_mode(False), torch.no_grad():
        static = {name: torch.empty_strided(value.shape, value.stride(),
                  dtype=value.dtype, device=value.device).copy_(value)
                  for name, value in inputs.items()}
    has_streams = backend.supports_streams()
    current = backend.current_stream(device) if has_streams else None
    stream = backend.create_stream(device) if (has_streams and current is not None) else None
    if stream is not None and current is not None:
        stream.wait_stream(current)
    try:
        with backend.stream_context(stream):
            for _ in range(warmup_steps):
                forward(static)
        if stream is not None and current is not None:
            current.wait_stream(stream)
            stream.synchronize()
        else:
            backend.synchronize(device)
        graph = backend.create_graph()
        with backend.graph_capture_context(
            graph, stream=stream, error_mode=error_mode
        ):
            output = forward(static)
        tuple(tensor_leaves(output))
        if stream is not None and current is not None:
            current.wait_stream(stream)
        pool_bytes = backend.graph_pool_bytes(graph)
        resident = sum(value.untyped_storage().nbytes() for value in static.values()) + pool_bytes
        completed = backend.record_event_on_stream(current) if current is not None else None
        return CapturedGraph(graph, static, output, resident, completed)
    except BaseException:
        # Failed warmup/capture may already have enqueued access to these views.
        if stream is not None:
            stream.synchronize()
        else:
            backend.synchronize(device)
        raise
    finally:
        # A framework graph context can raise from capture_end before exiting
        # its nested stream context. Restore our caller even if capture or its
        # physical drain failed; subsequent work must not inherit that stream.
        if current is not None:
            backend.set_stream(current)


def inputs_match(captured, values):
    return captured.inputs.keys() == values.keys() and all(
        saved.shape == values[name].shape and saved.stride() == values[name].stride()
        and saved.dtype == values[name].dtype and saved.device == values[name].device
        for name, saved in captured.inputs.items())


def replay_tensor_graph(captured, values):
    from omni_flow.compute_flow.utils.device import get_device_backend
    import torch
    with captured.lock:
        if not inputs_match(captured, values):
            raise ValueError("device graph input layout changed")
        device = next(iter(captured.inputs.values())).device
        backend = get_device_backend(device)
        stream = backend.current_stream(device)
        if stream is not None and captured.completed is not None:
            stream.wait_event(captured.completed)
        try:
            for name, value in values.items():
                backend.record_stream(value, stream)
                captured.inputs[name].copy_(value)
            captured.graph.replay()
            return clone_tensor_tree(captured.output)
        finally:
            if stream is not None and captured.completed is not None:
                captured.completed.record(stream)


def drain_graph(captured):
    with captured.lock:
        if captured.completed is not None:
            captured.completed.synchronize()


def capture_device_graph(
    device: Any,
    fn: Callable[[], Any],
    *,
    warmup_steps: int = 2,
    pool: Any | None = None,
    error_mode: str = "thread_local",
    fork_rng: bool = False,
    separate_capture_stream: bool = False,
) -> tuple[Any, Any]:
    """Warm up and capture ``fn()`` into a backend-native accelerator graph (CUDA/NPU).

    Returns ``(graph, output)``. Restores the caller's active stream and resets
    the graph handle on failure so private graph pools are not leaked.
    """
    from contextlib import nullcontext
    import torch
    from omni_flow.compute_flow.utils.device import get_device_backend

    target = device if isinstance(device, torch.device) else torch.device(device)
    backend = get_device_backend(target)
    if not backend.supports_graph_capture() and backend.graph_capture_runtime() is None:
        raise RuntimeError(
            f"device backend {target.type!r} does not support graph capture"
        )
    steps = max(0, int(warmup_steps))
    has_streams = backend.supports_streams()
    graph = None
    current = None
    warmup_stream = None
    capture_stream = None
    with backend.device_context(target):
        current = backend.current_stream(target) if has_streams else None
        if has_streams and current is not None:
            warmup_stream = backend.create_stream(target)
            if warmup_stream is not None:
                warmup_stream.wait_stream(current)
        if fork_rng:
            try:
                rng_ctx = torch.random.fork_rng(
                    devices=[target], device_type=target.type
                )
            except TypeError:
                rng_ctx = torch.random.fork_rng(devices=[target])
        else:
            rng_ctx = nullcontext()
        try:
            with rng_ctx:
                if steps > 0:
                    with backend.stream_context(warmup_stream):
                        for _ in range(steps):
                            fn()
                    if warmup_stream is not None and current is not None:
                        current.wait_stream(warmup_stream)
                        if not separate_capture_stream:
                            warmup_stream.synchronize()
                    else:
                        backend.synchronize(target)
                if separate_capture_stream and has_streams and current is not None:
                    capture_stream = backend.create_stream(target)
                    if capture_stream is not None:
                        capture_stream.wait_stream(current)
                else:
                    capture_stream = warmup_stream
                graph = backend.create_graph()
                with backend.graph_capture_context(
                    graph,
                    stream=capture_stream,
                    pool=pool,
                    error_mode=error_mode,
                ):
                    output = fn()
                if capture_stream is not None and current is not None:
                    current.wait_stream(capture_stream)
                else:
                    backend.synchronize(target)
            return graph, output
        except BaseException:
            if graph is not None:
                reset = getattr(graph, "reset", None)
                if callable(reset):
                    try:
                        reset()
                    except Exception:
                        pass
            for stream in (capture_stream, warmup_stream):
                if stream is not None:
                    try:
                        stream.synchronize()
                    except Exception:
                        pass
            if capture_stream is None and warmup_stream is None:
                try:
                    backend.synchronize(target)
                except Exception:
                    pass
            raise
        finally:
            if current is not None:
                backend.set_stream(current)


@dataclass(frozen=True)
class _CapturedSequenceBucket:
    graph: Any
    hidden_buf: Any
    extra_bufs: dict[str, Any]
    cu_seqlens_buf: Any
    cu_seqlens_host: Any
    output_buf: Any
    max_segments: int
    max_segment_len: int


class BucketedSequenceCUDAGraphRunner:
    """Generic bucketed CUDA Graph runner for variable-length packed encoders."""

    def __init__(
        self,
        *,
        forward_fn: Callable[[Any, Any, Mapping[str, Any]], Any],
        buckets: Sequence[int],
        hidden_dim: int,
        device: Any,
        dtype: Any,
        max_segment_len: int | None = None,
        max_segments: int = 128,
        extra_tensor_specs: Mapping[str, tuple[tuple[int, ...], Any]] = (),
        warmup_steps: int = 3,
        token_divisible_by: int = 1,
        output_scale: int = 1,
        log_prefix: str = "bucketed_cuda_graph",
    ) -> None:
        import torch

        self._forward_fn = forward_fn
        self._buckets = tuple(sorted(int(bucket) for bucket in buckets if int(bucket) > 0))
        self._hidden_dim = int(hidden_dim)
        self._device = torch.device(device)
        self._dtype = dtype
        self._max_segment_len = None if max_segment_len is None else max(1, int(max_segment_len))
        self._max_segments = max(32, int(max_segments))
        self._extra_specs = dict(extra_tensor_specs)
        self._warmup_steps = max(1, int(warmup_steps))
        self._token_divisible_by = max(1, int(token_divisible_by))
        self._output_scale = max(1, int(output_scale))
        self._log_prefix = log_prefix
        self._captured: dict[int, _CapturedSequenceBucket] = {}
        self._pool: Any | None = None
        self._disabled = False

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        return tuple(self._captured)

    def warmup_and_capture(self) -> tuple[int, ...]:
        import torch
        from omni_flow.compute_flow.utils.device import get_device_backend

        if self._device.type == "cpu":
            return ()
        try:
            backend = get_device_backend(self._device)
        except ValueError:
            return ()
        if not backend.supports_graph_capture():
            return ()
        from omni_flow.compute_flow.utils.modeling.attention import (
            PackedSequenceMetadata,
            use_packed_sequence_metadata,
        )

        if self._pool is None:
            self._pool = backend.graph_pool_handle(self._device)
        use_pinned = backend.supports_pinned_memory()
        captured_keys: list[int] = []
        with backend.device_context(self._device), torch.no_grad():
            for bucket in self._buckets:
                if bucket % self._token_divisible_by != 0:
                    continue
                seg_len = bucket if self._max_segment_len is None else self._max_segment_len
                max_segs = max(
                    self._max_segments,
                    (bucket + seg_len - 1) // seg_len + 32,
                )
                try:
                    hidden_buf = torch.zeros(
                        (bucket, self._hidden_dim),
                        device=self._device,
                        dtype=self._dtype,
                    )
                    extra_bufs = {
                        name: torch.zeros(
                            (bucket, *tail_shape),
                            device=self._device,
                            dtype=tensor_dtype,
                        )
                        for name, (tail_shape, tensor_dtype) in self._extra_specs.items()
                    }
                    cu_buf = torch.zeros(
                        (max_segs + 1,), device=self._device, dtype=torch.int32
                    )
                    cu_host = torch.zeros(
                        (max_segs + 1,),
                        device="cpu",
                        dtype=torch.int32,
                        pin_memory=use_pinned,
                    )
                    pos = 0
                    seg_idx = 0
                    while pos < bucket and seg_idx < max_segs:
                        nxt = min(pos + seg_len, bucket)
                        cu_host[seg_idx + 1] = nxt
                        pos = nxt
                        seg_idx += 1
                    cu_host[seg_idx + 1 :] = bucket
                    cu_buf.copy_(cu_host)
                    meta = PackedSequenceMetadata(
                        sequence_lengths=(seg_len,),
                        starts=cu_buf[:-1],
                        lengths=cu_buf[1:] - cu_buf[:-1],
                        cu_seqlens=cu_buf,
                        max_seqlen=seg_len,
                        token_count=bucket,
                    )

                    def _body():
                        with use_packed_sequence_metadata(meta):
                            return self._forward_fn(hidden_buf, meta, extra_bufs)

                    for _ in range(self._warmup_steps):
                        _ = _body()
                    backend.synchronize(self._device)
                    graph = backend.create_graph()
                    with backend.graph_capture_context(graph, pool=self._pool):
                        output_buf = _body()
                    backend.synchronize(self._device)
                    self._captured[bucket] = _CapturedSequenceBucket(
                        graph=graph,
                        hidden_buf=hidden_buf,
                        extra_bufs=extra_bufs,
                        cu_seqlens_buf=cu_buf,
                        cu_seqlens_host=cu_host,
                        output_buf=output_buf,
                        max_segments=max_segs,
                        max_segment_len=seg_len,
                    )
                    captured_keys.append(bucket)
                except Exception as exc:
                    _LOGGER.warning(
                        "[%s] failed to capture bucket=%d: %s",
                        self._log_prefix,
                        bucket,
                        exc,
                    )
                    break
        if captured_keys:
            _LOGGER.info(
                "[%s] captured buckets=%s max_segment_len=%s",
                self._log_prefix,
                tuple(captured_keys),
                self._max_segment_len,
            )
        return tuple(captured_keys)

    def _select_bucket(
        self, token_count: int, num_segments: int, max_seg_len: int
    ) -> _CapturedSequenceBucket | None:
        if self._disabled or not self._captured:
            return None
        for bucket in self._buckets:
            if bucket < token_count:
                continue
            cap = self._captured.get(bucket)
            if cap is None:
                continue
            if max_seg_len > cap.max_segment_len:
                continue
            rem = bucket - token_count
            pad_segs = (
                (rem + cap.max_segment_len - 1) // cap.max_segment_len if rem > 0 else 0
            )
            if num_segments + pad_segs <= cap.max_segments:
                return cap
        return None

    def replay(
        self,
        hidden_states: Any,
        sequence_lengths: Sequence[int],
        extra_tensors: Mapping[str, Any] | None = None,
        *,
        output_scale: int | None = None,
    ) -> Any | None:
        import torch
        from omni_flow.compute_flow.utils.device import get_device_backend

        if (
            not sequence_lengths
            or hidden_states.device.type == "cpu"
            or hidden_states.device.type != self._device.type
        ):
            return None
        token_count = int(hidden_states.shape[0])
        if token_count % self._token_divisible_by != 0:
            return None
        backend = get_device_backend(hidden_states.device)
        if backend.is_current_stream_capturing(hidden_states.device):
            return None
        effective_scale = self._output_scale if output_scale is None else int(output_scale)
        seq_lens = tuple(int(length) for length in sequence_lengths)
        max_seg_len = max(seq_lens)
        cap = self._select_bucket(token_count, len(seq_lens), max_seg_len)
        if cap is None:
            return None
        extras = extra_tensors or {}
        if set(extras) != set(cap.extra_bufs):
            return None
        with torch.no_grad():
            cap.hidden_buf[:token_count].copy_(hidden_states)
            for name, buf in cap.extra_bufs.items():
                buf[:token_count].copy_(extras[name])
            bucket = int(cap.hidden_buf.shape[0])
            cu_list = [0]
            running = 0
            for length in seq_lens:
                running += length
                cu_list.append(running)
            while running < bucket:
                running = min(running + cap.max_segment_len, bucket)
                cu_list.append(running)
            n_entries = len(cu_list)
            cap.cu_seqlens_host[:n_entries].copy_(
                torch.tensor(cu_list, dtype=torch.int32)
            )
            if n_entries < int(cap.cu_seqlens_host.numel()):
                cap.cu_seqlens_host[n_entries:].fill_(bucket)
            cap.cu_seqlens_buf.copy_(cap.cu_seqlens_host, non_blocking=True)
            cap.graph.replay()
            out_rows = token_count // effective_scale if effective_scale > 1 else token_count
            return cap.output_buf[:out_rows].clone()

    def clear(self) -> None:
        if not self._captured:
            return
        from omni_flow.compute_flow.utils.device import get_device_backend

        if self._device.type != "cpu":
            try:
                get_device_backend(self._device).synchronize(self._device)
            except Exception:
                pass
        self._captured.clear()
        self._pool = None


BucketedSequenceGraphRunner = BucketedSequenceCUDAGraphRunner
