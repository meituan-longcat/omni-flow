"""Shared accelerator discovery and operations for compute-flow actors.

Encoder and decoder runtimes use the same backend registry. ``DeviceBackend``
owns device-type services, while ``DeviceAdapter`` binds those services to one
actor-local device for hooks that prefer a stateful boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
import sys
from typing import Any, Callable, Dict, TypeVar

import torch

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def dtype_from_name(name: str, *, kind: str = "compute") -> torch.dtype:
    """Resolve a configured float dtype name shared by encoder and decoder actors."""

    key = str(name).strip().lower()
    try:
        return _DTYPE_MAP[key]
    except KeyError as exc:
        raise ValueError(f"unsupported {kind} dtype {name!r}") from exc


def _parse_device_spec(device: str | torch.device) -> tuple[str, int | None]:
    """Parse a device object or ``'<type>'`` / ``'<type>:<index>'`` string safely."""
    dtype_attr = getattr(device, "type", None)
    if isinstance(dtype_attr, str):
        raw_index = getattr(device, "index", None)
        return dtype_attr.strip().lower(), (
            int(raw_index) if raw_index is not None else None
        )
    text = str(device).strip().lower()
    if not text:
        raise ValueError("compute device specification cannot be empty")
    if ":" not in text:
        return text, None
    device_type, raw_index = text.split(":", 1)
    device_type = device_type.strip()
    if not device_type:
        raise ValueError(f"invalid compute device specification: {device!r}")
    return device_type, int(raw_index.strip())


class DeviceBackend(ABC):
    """Operations required by common encoder and decoder runtimes."""

    device_type: str

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this accelerator runtime is available in the actor."""

    def is_initialized(self) -> bool:
        """Whether this accelerator runtime is already initialized without triggering lazy init."""
        return False

    @abstractmethod
    def current_device(self) -> torch.device:
        """Return the actor-local current device."""

    def current_device_index(self) -> int:
        """Return the integer ordinal of the actor-local current device."""
        current = self.current_device()
        return int(current.index) if current.index is not None else 0

    @abstractmethod
    def activate(self, device: torch.device) -> None:
        """Make ``device`` current in the calling worker thread."""

    def device_context(self, device: torch.device) -> AbstractContextManager:
        """Temporarily bind ``device`` as current on the calling thread."""
        del device
        return nullcontext()

    def visible_devices_env_var(self) -> str | None:
        """Environment variable controlling visible devices for this backend."""
        return None

    def normalize_device_str(self, device: str | torch.device) -> str:
        """Normalize bare accelerator strings (e.g. ``'cuda'``/``'npu'``) to indexed form."""
        device_type, index = _parse_device_spec(device)
        if device_type == "cpu":
            return "cpu"
        if index is not None:
            return f"{device_type}:{index}"
        return f"{device_type}:{self.current_device_index()}"

    def resolve_device_ordinal(self, device: str | torch.device) -> int | None:
        """Return local accelerator ordinal, or ``None`` for CPU."""
        device_type, index = _parse_device_spec(device)
        if device_type == "cpu":
            return None
        if index is not None:
            return int(index)
        return int(self.current_device_index())

    def autocast(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
    ) -> AbstractContextManager:
        if not enabled or device.type == "cpu":
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)

    def device_count(self) -> int:
        """Number of visible devices for this backend."""
        return 0

    def synchronize(self, device: torch.device) -> None:
        """Synchronize outstanding work when supported."""

    def synchronize_current_stream(self, device: torch.device) -> None:
        """Host completion of this numerical worker's stream.

        Backends without a stream completion capability conservatively join
        their device. This runs only on the fixed numerical worker.
        """
        self.synchronize(device)

    def record_event(self, device: torch.device) -> Any | None:
        """Record completion of work submitted to the current device stream.

        Backends without event support use a blocking device synchronization
        and return ``None``. Consumers may therefore always call
        :meth:`wait_event`; ``None`` means the producer already synchronized.
        """

        self.synchronize(device)
        return None

    def wait_event(self, device: torch.device, event: Any | None) -> None:
        """Make the current device stream wait for a producer event."""

        del device, event

    def supports_streams(self) -> bool:
        """Whether this backend supports asynchronous device streams/events."""
        return False

    def current_stream(self, device: torch.device) -> Any | None:
        """Return the calling thread's current stream on ``device``, if supported."""
        del device
        return None

    def set_stream(self, stream: Any | None) -> None:
        """Bind ``stream`` as the calling thread's current stream when supported."""
        del stream

    def create_stream(
        self, device: torch.device, *, priority: int | None = None
    ) -> Any | None:
        """Create an asynchronous device stream when supported."""
        del device, priority
        return None

    def stream_ptr(self, stream: Any | None) -> int | None:
        """Extract an integer native stream handle from ``stream``."""
        if isinstance(stream, int) and not isinstance(stream, bool):
            return stream
        for attr in ("cuda_stream", "npu_stream", "stream_id"):
            raw = getattr(stream, attr, None)
            if raw is not None and not isinstance(raw, bool):
                return int(raw)
        return None

    def current_stream_ptr(self, device: torch.device) -> int | None:
        """Return the integer native handle of the current stream on ``device``."""
        stream = self.current_stream(device)
        return None if stream is None else self.stream_ptr(stream)

    def record_stream(self, tensor: torch.Tensor, stream: Any | None) -> None:
        """Record tensor usage on ``stream`` when supported."""
        if stream is not None and hasattr(tensor, "record_stream"):
            tensor.record_stream(stream)

    def stream_context(self, stream: Any | None) -> AbstractContextManager:
        """Enter a stream context when supported."""
        del stream
        return nullcontext()

    def record_event_on_stream(self, stream: Any | None) -> Any | None:
        """Record an event on ``stream`` when supported."""
        del stream
        return None

    def stream_wait_event(self, stream: Any | None, event: Any | None) -> None:
        """Make ``stream`` wait on ``event`` when supported."""
        del stream, event

    def create_timing_event(self) -> Any | None:
        """Create a timing-capable event when supported."""
        return None

    def supports_pinned_memory(self) -> bool:
        """Whether host pinned memory transfers are supported for this backend."""
        return False

    def mem_get_info(self, device: torch.device) -> tuple[int, int]:
        """Return ``(free_bytes, total_bytes)`` for ``device``."""
        raise RuntimeError(
            f"device backend {self.device_type!r} does not implement mem_get_info"
        )

    def memory_allocated(self, device: torch.device) -> int:
        del device
        return 0

    def memory_reserved(self, device: torch.device) -> int:
        del device
        return 0

    def max_memory_allocated(self, device: torch.device) -> int:
        del device
        return 0

    def max_memory_reserved(self, device: torch.device) -> int:
        del device
        return 0

    def reset_peak_memory_stats(self, device: torch.device) -> None:
        del device

    def device_name(self, device: torch.device) -> str:
        return str(device)

    def distributed_backend(self) -> str:
        """Default torch.distributed collective backend for this device."""
        return "gloo"

    def default_compile_backend(self) -> str:
        """Default ``torch.compile`` backend for this device."""
        return "inductor"

    def empty_cache(self) -> None:
        """Release unused allocator blocks when supported."""

    def empty_cache_on(self, device: torch.device) -> None:
        """Release unused allocator blocks scoped to ``device`` without mutating caller state."""

        self.activate(device)
        self.empty_cache()

    def configure_conv_benchmark(self, device: torch.device, enabled: bool) -> None:
        """Enable backend convolution autotuning when supported."""

        del device, enabled

    def create_timing_events(
        self, device: torch.device
    ) -> tuple[Any, Any] | None:
        """Return a (start, end) pair of timing events if supported."""

        del device
        return None

    def elapsed_time_ms(self, start_event: Any, end_event: Any) -> float:
        """Return elapsed milliseconds between two backend timing events."""

        end_event.synchronize()
        return float(start_event.elapsed_time(end_event))

    def is_oom_error(self, exc: BaseException) -> bool:
        """Return whether an exception represents accelerator out-of-memory."""

        del exc
        return False

    def is_current_stream_capturing(self, device: torch.device) -> bool:
        """Return whether the calling thread's device stream is capturing a graph."""

        del device
        return False

    def supports_graph_capture(self) -> bool:
        """Whether this backend supports device graph capture/replay."""

        return False

    def graph_capture_runtime(self) -> Any | None:
        """Return backend graph API module (e.g. ``torch.cuda`` or ``torch.npu``)."""

        return None

    def create_graph(self) -> Any:
        """Create one backend graph object."""

        raise RuntimeError(
            f"device backend {self.device_type!r} does not support graph capture"
        )

    def graph_pool_handle(self, device: torch.device | None = None) -> Any | None:
        """Allocate a reusable backend graph memory pool handle when supported."""
        del device
        return None

    def graph_capture_context(
        self,
        graph: Any,
        *,
        stream: Any | None = None,
        pool: Any | None = None,
        error_mode: str = "thread_local",
    ) -> AbstractContextManager:
        """Return the context manager that captures work into ``graph``."""

        del graph, stream, pool, error_mode
        raise RuntimeError(
            f"device backend {self.device_type!r} does not support graph capture"
        )

    def graph_pool_bytes(self, graph: Any) -> int:
        """Return resident pool bytes for a captured graph when measurable."""

        del graph
        return 0

    def default_llm_attention_backend(self, engine: str) -> str | None:
        """Return backend-preferred LLM attention backend when overriding an incompatible one."""

        del engine
        return None

    def unsupported_llm_attention_backends(self, engine: str) -> frozenset[str]:
        """Return attention backend names that cannot execute on this accelerator."""

        del engine
        return frozenset()

    def supports_llm_prefill_graph(self, engine: str) -> bool:
        """Whether the LLM engine supports prefill device-graph capture on this backend."""

        del engine
        return False

    def supports_llm_decode_graph(self, engine: str) -> bool:
        """Whether the LLM engine supports decode device-graph capture on this backend."""

        del engine
        return False

    def supports_host_sync_in_graph(self) -> bool:
        """Whether device-graph capture permits synchronous host operations."""

        return True

    def supports_inductor_options(self) -> bool:
        """Whether Inductor/Triton compile options apply to this backend."""

        return False

    def supports_programmatic_dependent_launch(self) -> bool:
        """Whether NVIDIA Programmatic Dependent Launch (PDL) is supported."""

        return False

    def supports_llm_sampling_backend(self, backend: str) -> bool:
        """Whether the named LLM sampling backend is supported on this device."""

        return backend == "pytorch"


class CpuDeviceBackend(DeviceBackend):
    device_type = "cpu"

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1

    def current_device(self) -> torch.device:
        return torch.device("cpu")

    def activate(self, device: torch.device) -> None:
        del device


class CudaDeviceBackend(DeviceBackend):
    device_type = "cuda"

    def visible_devices_env_var(self) -> str:
        return "CUDA_VISIBLE_DEVICES"

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def is_initialized(self) -> bool:
        return bool(torch.cuda.is_initialized())

    def device_count(self) -> int:
        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0

    def current_device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def current_device_index(self) -> int:
        return int(torch.cuda.current_device())

    def activate(self, device: torch.device) -> None:
        torch.cuda.set_device(device)

    def device_context(self, device: torch.device) -> AbstractContextManager:
        return torch.cuda.device(device)

    def synchronize(self, device: torch.device) -> None:
        torch.cuda.synchronize(device)

    def synchronize_current_stream(self, device: torch.device) -> None:
        torch.cuda.current_stream(device).synchronize()

    def record_event(self, device: torch.device) -> torch.cuda.Event:
        stream = torch.cuda.current_stream(device)
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def wait_event(self, device: torch.device, event: Any | None) -> None:
        if event is not None:
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)

    def supports_streams(self) -> bool:
        return torch.cuda.is_available()

    def current_stream(self, device: torch.device) -> torch.cuda.Stream:
        return torch.cuda.current_stream(device)

    def set_stream(self, stream: Any | None) -> None:
        if stream is not None:
            torch.cuda.set_stream(stream)

    def create_stream(
        self, device: torch.device, *, priority: int | None = None
    ) -> torch.cuda.Stream:
        if priority is None:
            current = torch.cuda.current_stream(device)
            priority = int(getattr(current, "priority", 0) or 0)
        return torch.cuda.Stream(device=device, priority=int(priority))

    def stream_context(self, stream: Any | None) -> AbstractContextManager:
        return nullcontext() if stream is None else torch.cuda.stream(stream)

    def record_event_on_stream(self, stream: Any | None) -> torch.cuda.Event | None:
        if stream is None:
            return None
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def stream_wait_event(self, stream: Any | None, event: Any | None) -> None:
        if stream is not None and event is not None:
            stream.wait_event(event)

    def create_timing_event(self) -> torch.cuda.Event:
        return torch.cuda.Event(enable_timing=True)

    def supports_pinned_memory(self) -> bool:
        return bool(torch.cuda.is_available())

    def mem_get_info(self, device: torch.device) -> tuple[int, int]:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return int(free_bytes), int(total_bytes)

    def memory_allocated(self, device: torch.device) -> int:
        return int(torch.cuda.memory_allocated(device))

    def memory_reserved(self, device: torch.device) -> int:
        return int(torch.cuda.memory_reserved(device))

    def max_memory_allocated(self, device: torch.device) -> int:
        return int(torch.cuda.max_memory_allocated(device))

    def max_memory_reserved(self, device: torch.device) -> int:
        return int(torch.cuda.max_memory_reserved(device))

    def reset_peak_memory_stats(self, device: torch.device) -> None:
        torch.cuda.reset_peak_memory_stats(device)

    def device_name(self, device: torch.device) -> str:
        return str(torch.cuda.get_device_name(device))

    def distributed_backend(self) -> str:
        return "nccl"

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def empty_cache_on(self, device: torch.device) -> None:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    def configure_conv_benchmark(self, device: torch.device, enabled: bool) -> None:
        del device
        torch.backends.cudnn.benchmark = bool(enabled)

    def create_timing_events(
        self, device: torch.device
    ) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        del device
        return (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )

    def is_oom_error(self, exc: BaseException) -> bool:
        return isinstance(exc, torch.cuda.OutOfMemoryError)

    def is_current_stream_capturing(self, device: torch.device) -> bool:
        del device
        return bool(torch.cuda.is_current_stream_capturing())

    def supports_graph_capture(self) -> bool:
        return bool(torch.cuda.is_available())

    def graph_capture_runtime(self) -> Any:
        return torch.cuda

    def create_graph(self) -> torch.cuda.CUDAGraph:
        return torch.cuda.CUDAGraph()

    def graph_pool_handle(self, device: torch.device | None = None) -> Any:
        del device
        return torch.cuda.graph_pool_handle()

    def graph_capture_context(
        self,
        graph: Any,
        *,
        stream: Any | None = None,
        pool: Any | None = None,
        error_mode: str = "thread_local",
    ) -> AbstractContextManager:
        kwargs: Dict[str, Any] = {
            "stream": stream,
            "capture_error_mode": error_mode,
        }
        if pool is not None:
            kwargs["pool"] = pool
        return torch.cuda.graph(graph, **kwargs)

    def graph_pool_bytes(self, graph: Any) -> int:
        pool = graph.pool()
        return int(
            sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot(pool)
                if tuple(segment["segment_pool_id"]) == pool
            )
        )

    def supports_llm_prefill_graph(self, engine: str) -> bool:
        del engine
        return True

    def supports_llm_decode_graph(self, engine: str) -> bool:
        del engine
        return True

    def supports_inductor_options(self) -> bool:
        return True

    def supports_programmatic_dependent_launch(self) -> bool:
        return True

    def supports_llm_sampling_backend(self, backend: str) -> bool:
        del backend
        return True


class NpuDeviceBackend(DeviceBackend):
    """Lazy Ascend backend; torch_npu is imported only when selected."""

    device_type = "npu"

    def visible_devices_env_var(self) -> str:
        return "ASCEND_RT_VISIBLE_DEVICES"

    @staticmethod
    def runtime():
        try:
            import torch_npu
        except ImportError as exc:
            raise RuntimeError(
                "an NPU compute device was selected but torch_npu is unavailable"
            ) from exc
        return torch_npu.npu

    def is_available(self) -> bool:
        try:
            return bool(self.runtime().is_available())
        except RuntimeError:
            return False

    def is_initialized(self) -> bool:
        torch_npu = sys.modules.get("torch_npu")
        if torch_npu is None:
            return False
        npu_mod = getattr(torch_npu, "npu", None)
        is_init = getattr(npu_mod, "is_initialized", None)
        return bool(is_init()) if callable(is_init) else False

    def device_count(self) -> int:
        try:
            runtime = self.runtime()
            return int(runtime.device_count()) if runtime.is_available() else 0
        except RuntimeError:
            return 0

    def current_device(self) -> torch.device:
        runtime = self.runtime()
        return torch.device("npu", runtime.current_device())

    def current_device_index(self) -> int:
        return int(self.runtime().current_device())

    def activate(self, device: torch.device) -> None:
        self.runtime().set_device(device)

    def device_context(self, device: torch.device) -> AbstractContextManager:
        runtime = self.runtime()
        ctx = getattr(runtime, "device", None)
        if callable(ctx):
            return ctx(device)
        return nullcontext()

    def autocast(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
    ) -> AbstractContextManager:
        if not enabled:
            return nullcontext()
        runtime = self.runtime()
        autocast = getattr(getattr(runtime, "amp", None), "autocast", None)
        if autocast is not None:
            return autocast(dtype=dtype, enabled=True)
        return super().autocast(device, dtype=dtype, enabled=True)

    def synchronize(self, device: torch.device) -> None:
        self.runtime().synchronize(device)

    def synchronize_current_stream(self, device: torch.device) -> None:
        runtime = self.runtime()
        current_stream = getattr(runtime, "current_stream", None)
        if callable(current_stream):
            current_stream(device).synchronize()
        else:
            runtime.synchronize(device)

    def record_event(self, device: torch.device) -> Any | None:
        runtime = self.runtime()
        event_cls = getattr(runtime, "Event", None)
        current_stream = getattr(runtime, "current_stream", None)
        if callable(event_cls) and callable(current_stream):
            event = event_cls()
            event.record(current_stream(device))
            return event
        return super().record_event(device)

    def wait_event(self, device: torch.device, event: Any | None) -> None:
        if event is None:
            return
        runtime = self.runtime()
        current_stream = getattr(runtime, "current_stream", None)
        if callable(current_stream):
            current_stream(device).wait_event(event)
        else:
            self.synchronize(device)

    def supports_streams(self) -> bool:
        try:
            runtime = self.runtime()
            return bool(runtime.is_available()) and callable(
                getattr(runtime, "Stream", None)
            )
        except RuntimeError:
            return False

    def current_stream(self, device: torch.device) -> Any | None:
        runtime = self.runtime()
        fn = getattr(runtime, "current_stream", None)
        return fn(device) if callable(fn) else None

    def set_stream(self, stream: Any | None) -> None:
        if stream is None:
            return
        runtime = self.runtime()
        fn = getattr(runtime, "set_stream", None)
        if callable(fn):
            fn(stream)

    def create_stream(
        self, device: torch.device, *, priority: int | None = None
    ) -> Any | None:
        if priority is not None:
            try:
                return self.runtime().Stream(device=device, priority=int(priority))
            except TypeError:
                pass
        return self.runtime().Stream(device=device)

    def stream_context(self, stream: Any | None) -> AbstractContextManager:
        return nullcontext() if stream is None else self.runtime().stream(stream)

    def record_event_on_stream(self, stream: Any | None) -> Any | None:
        if stream is None:
            return None
        event = self.runtime().Event()
        event.record(stream)
        return event

    def stream_wait_event(self, stream: Any | None, event: Any | None) -> None:
        if stream is not None and event is not None:
            stream.wait_event(event)

    def create_timing_event(self) -> Any | None:
        event_cls = getattr(self.runtime(), "Event", None)
        return event_cls(enable_timing=True) if callable(event_cls) else None

    def create_timing_events(
        self, device: torch.device
    ) -> tuple[Any, Any] | None:
        del device
        start = self.create_timing_event()
        end = self.create_timing_event()
        if start is not None and end is not None:
            return start, end
        return None

    def is_oom_error(self, exc: BaseException) -> bool:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return "out of memory" in str(exc).lower()

    def is_current_stream_capturing(self, device: torch.device) -> bool:
        del device
        try:
            runtime = self.runtime()
        except RuntimeError:
            return False
        fn = getattr(runtime, "is_current_stream_capturing", None)
        return bool(fn()) if callable(fn) else False

    def supports_graph_capture(self) -> bool:
        try:
            runtime = self.runtime()
        except RuntimeError:
            return False
        return bool(runtime.is_available()) and all(
            hasattr(runtime, name)
            for name in ("NPUGraph", "graph", "graph_pool_handle", "synchronize")
        )

    def graph_capture_runtime(self) -> Any:
        return self.runtime()

    def create_graph(self) -> Any:
        runtime = self.runtime()
        if not hasattr(runtime, "NPUGraph"):
            raise RuntimeError("installed torch_npu has no NPUGraph API")
        return runtime.NPUGraph()

    def graph_pool_handle(self, device: torch.device | None = None) -> Any | None:
        del device
        runtime = self.runtime()
        fn = getattr(runtime, "graph_pool_handle", None)
        return fn() if callable(fn) else None

    def graph_capture_context(
        self,
        graph: Any,
        *,
        stream: Any | None = None,
        pool: Any | None = None,
        error_mode: str = "thread_local",
    ) -> AbstractContextManager:
        del error_mode
        runtime = self.runtime()
        resolved_pool = pool if pool is not None else runtime.graph_pool_handle()
        kwargs: Dict[str, Any] = {"pool": resolved_pool}
        if stream is not None:
            kwargs["stream"] = stream
        return runtime.graph(graph, **kwargs)

    def supports_pinned_memory(self) -> bool:
        return self.is_available()

    def mem_get_info(self, device: torch.device) -> tuple[int, int]:
        free_bytes, total_bytes = self.runtime().mem_get_info(device)
        return int(free_bytes), int(total_bytes)

    def memory_allocated(self, device: torch.device) -> int:
        return int(self.runtime().memory_allocated(device))

    def memory_reserved(self, device: torch.device) -> int:
        return int(self.runtime().memory_reserved(device))

    def max_memory_allocated(self, device: torch.device) -> int:
        return int(self.runtime().max_memory_allocated(device))

    def max_memory_reserved(self, device: torch.device) -> int:
        return int(self.runtime().max_memory_reserved(device))

    def reset_peak_memory_stats(self, device: torch.device) -> None:
        self.runtime().reset_peak_memory_stats(device)

    def device_name(self, device: torch.device) -> str:
        get_name = getattr(self.runtime(), "get_device_name", None)
        return str(get_name(device)) if callable(get_name) else str(device)

    def distributed_backend(self) -> str:
        return "hccl"

    def default_compile_backend(self) -> str:
        try:
            import torchair
            if hasattr(torchair, "get_npu_backend"):
                return "npugraph_ex"
        except ImportError:
            pass
        return "eager"

    def empty_cache(self) -> None:
        self.runtime().empty_cache()

    def empty_cache_on(self, device: torch.device) -> None:
        with self.device_context(device):
            self.runtime().empty_cache()

    def default_llm_attention_backend(self, engine: str) -> str | None:
        if str(engine).strip().lower() == "sglang":
            return "ascend"
        return None

    def supports_llm_decode_graph(self, engine: str) -> bool:
        return str(engine).strip().lower() == "sglang"

    def supports_host_sync_in_graph(self) -> bool:
        return False

    def unsupported_llm_attention_backends(self, engine: str) -> frozenset[str]:
        engine_name = str(engine).strip().lower()
        if engine_name == "sglang":
            return frozenset(
                {
                    "fa3",
                    "fa4",
                    "flashinfer",
                    "trtllm_mha",
                    "trtllm_mla",
                    "flashmla",
                    "cutlass_mla",
                    "triton",
                }
            )
        return frozenset()


BackendT = TypeVar("BackendT", bound=DeviceBackend)
_DEVICE_BACKENDS: Dict[str, DeviceBackend] = {}


def register_device_backend(
    device_type: str,
) -> Callable[[type[BackendT]], type[BackendT]]:
    """Register or replace one compute accelerator backend."""

    key = str(device_type).strip().lower()
    if not key:
        raise ValueError("compute device type cannot be empty")

    def decorator(cls: type[BackendT]) -> type[BackendT]:
        if not isinstance(cls, type) or not issubclass(cls, DeviceBackend):
            raise TypeError("device backend must subclass DeviceBackend")
        _DEVICE_BACKENDS[key] = cls()
        return cls

    return decorator


def _install_builtin_backends() -> None:
    _DEVICE_BACKENDS.setdefault("cpu", CpuDeviceBackend())
    _DEVICE_BACKENDS.setdefault("cuda", CudaDeviceBackend())
    _DEVICE_BACKENDS.setdefault("npu", NpuDeviceBackend())


def _device_type(device: str | torch.device) -> str:
    dtype_attr = getattr(device, "type", None)
    if isinstance(dtype_attr, str):
        return dtype_attr.lower()
    return (
        device.type
        if isinstance(device, torch.device)
        else str(device).split(":", 1)[0].lower()
    )


def get_device_backend(device: str | torch.device) -> DeviceBackend:
    _install_builtin_backends()
    device_type = _device_type(device)
    try:
        return _DEVICE_BACKENDS[device_type]
    except KeyError as exc:
        raise ValueError(
            f"no compute device backend for {device_type!r}; "
            f"registered={sorted(_DEVICE_BACKENDS)}"
        ) from exc


def try_get_device_backend(device: str | torch.device) -> DeviceBackend | None:
    """Return the registered backend for ``device``, or ``None`` for pseudo-devices like ``meta``."""
    _install_builtin_backends()
    return _DEVICE_BACKENDS.get(_device_type(device))


def is_current_stream_capturing(device: str | torch.device) -> bool:
    """Return whether ``device``'s active stream is capturing a device graph."""
    device_type = _device_type(device)
    if device_type in ("cpu", "meta"):
        return False
    backend = try_get_device_backend(device_type)
    if backend is None:
        return False
    try:
        target: Any = device if isinstance(device, torch.device) else torch.device(device)
    except RuntimeError:
        target = device
    return backend.is_current_stream_capturing(target)


def registered_device_types() -> tuple[str, ...]:
    """Return all registered device backend types in deterministic order."""
    _install_builtin_backends()
    return tuple(sorted(_DEVICE_BACKENDS))


def has_available_accelerator() -> bool:
    """Whether any registered non-CPU accelerator backend is available."""
    _install_builtin_backends()
    return any(
        backend.is_available()
        for device_type, backend in _DEVICE_BACKENDS.items()
        if device_type != "cpu"
    )


def iter_initialized_accelerator_backends() -> tuple[DeviceBackend, ...]:
    """Return initialized non-CPU backends in deterministic preference order without triggering lazy init."""
    _install_builtin_backends()
    ordered_types = ("cuda", "npu") + tuple(
        name for name in sorted(_DEVICE_BACKENDS) if name not in ("cpu", "cuda", "npu")
    )
    result = []
    for device_type in ordered_types:
        backend = _DEVICE_BACKENDS[device_type]
        if backend.is_initialized():
            result.append(backend)
    return tuple(result)


def default_accelerator_type() -> str | None:
    """Return the preferred available accelerator backend type (e.g. 'cuda', 'npu')."""
    _install_builtin_backends()
    for device_type in ("cuda", "npu") + tuple(
        name for name in _DEVICE_BACKENDS if name not in ("cpu", "cuda", "npu")
    ):
        if _DEVICE_BACKENDS[device_type].is_available():
            return device_type
    return None


def normalize_accelerator_device(device: str | torch.device) -> str:
    """Normalize bare accelerator names ('cuda'/'npu') to indexed form via DeviceBackend."""
    backend = get_device_backend(device)
    return backend.normalize_device_str(device)


def resolve_device_ordinal(device: str | torch.device) -> int | None:
    """Resolve the local numeric device ordinal for any registered backend."""
    backend = get_device_backend(device)
    return backend.resolve_device_ordinal(device)


def resolve_stream_ptr(
    stream: Any = None, *, device: str | torch.device | None = None
) -> int | None:
    """Extract an integer native stream handle from CUDA/NPU/custom streams or device."""
    if stream is not None:
        if isinstance(stream, int) and not isinstance(stream, bool):
            return stream
        for attr in ("cuda_stream", "npu_stream", "stream_id"):
            raw = getattr(stream, attr, None)
            if raw is not None and not isinstance(raw, bool):
                return int(raw)
        return None
    if device is not None:
        device_type, _ = _parse_device_spec(device)
        if device_type in ("cpu", "meta"):
            return None
        backend = try_get_device_backend(device_type)
        if backend is None:
            return None
        try:
            target: Any = device if isinstance(device, torch.device) else torch.device(device)
        except RuntimeError:
            target = device
        return backend.current_stream_ptr(target)
    return None


def resolve_actor_device(configured=None) -> torch.device:
    """Resolve the Ray actor-local accelerator, with an explicit override."""

    _install_builtin_backends()
    if configured not in (None, "", "auto"):
        text = str(configured)
        if _device_type(text) == "npu":
            # torch_npu registers the PrivateUse1 device name with PyTorch.
            NpuDeviceBackend.runtime()
        return torch.device(text)
    for device_type in ("cuda", "npu") + tuple(
        name for name in _DEVICE_BACKENDS if name not in ("cpu", "cuda", "npu")
    ):
        backend = _DEVICE_BACKENDS[device_type]
        if backend.is_available():
            return backend.current_device()
    return torch.device("cpu")


class DeviceAdapter:
    """Actor-local bound view of a registered :class:`DeviceBackend`."""

    def __init__(self, device: str | torch.device) -> None:
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.backend = get_device_backend(self.device)

    @property
    def is_accelerator(self) -> bool:
        return self.device.type != "cpu"

    def activate(self) -> None:
        self.backend.activate(self.device)

    def device_context(self) -> AbstractContextManager:
        return self.backend.device_context(self.device)

    def visible_devices_env_var(self) -> str | None:
        return self.backend.visible_devices_env_var()

    def normalize_device_str(self) -> str:
        return self.backend.normalize_device_str(self.device)

    def resolve_device_ordinal(self) -> int | None:
        return self.backend.resolve_device_ordinal(self.device)

    def synchronize(self) -> None:
        self.backend.synchronize(self.device)

    def synchronize_current_stream(self) -> None:
        self.backend.synchronize_current_stream(self.device)

    def record_event(self) -> Any | None:
        """Record completion of work on this actor's current device stream."""

        return self.backend.record_event(self.device)

    def wait_event(self, event: Any | None) -> None:
        """Wait for work produced on another stream or worker thread."""

        self.backend.wait_event(self.device, event)

    def supports_streams(self) -> bool:
        return self.backend.supports_streams()

    def current_stream(self) -> Any | None:
        return self.backend.current_stream(self.device)

    def set_stream(self, stream: Any | None) -> None:
        self.backend.set_stream(stream)

    def create_stream(self, *, priority: int | None = None) -> Any | None:
        return self.backend.create_stream(self.device, priority=priority)

    def stream_ptr(self, stream: Any | None = None) -> int | None:
        if stream is None:
            return self.backend.current_stream_ptr(self.device)
        return self.backend.stream_ptr(stream)

    def record_stream(self, tensor: torch.Tensor, stream: Any | None = None) -> None:
        target_stream = self.current_stream() if stream is None else stream
        self.backend.record_stream(tensor, target_stream)

    def stream_context(self, stream: Any | None) -> AbstractContextManager:
        return self.backend.stream_context(stream)

    def record_event_on_stream(self, stream: Any | None) -> Any | None:
        return self.backend.record_event_on_stream(stream)

    def stream_wait_event(self, stream: Any | None, event: Any | None) -> None:
        self.backend.stream_wait_event(stream, event)

    def create_timing_event(self) -> Any | None:
        return self.backend.create_timing_event()

    def supports_pinned_memory(self) -> bool:
        return self.backend.supports_pinned_memory()

    def mem_get_info(self) -> tuple[int, int]:
        return self.backend.mem_get_info(self.device)

    def memory_allocated(self) -> int:
        return self.backend.memory_allocated(self.device)

    def memory_reserved(self) -> int:
        return self.backend.memory_reserved(self.device)

    def max_memory_allocated(self) -> int:
        return self.backend.max_memory_allocated(self.device)

    def max_memory_reserved(self) -> int:
        return self.backend.max_memory_reserved(self.device)

    def reset_peak_memory_stats(self) -> None:
        self.backend.reset_peak_memory_stats(self.device)

    def device_name(self) -> str:
        return self.backend.device_name(self.device)

    def distributed_backend(self) -> str:
        return self.backend.distributed_backend()

    def default_compile_backend(self) -> str:
        return self.backend.default_compile_backend()

    def empty_cache(self) -> None:
        self.backend.empty_cache()

    def configure_conv_benchmark(self, enabled: bool) -> None:
        self.backend.configure_conv_benchmark(self.device, enabled)

    def create_timing_events(self) -> tuple[Any, Any] | None:
        return self.backend.create_timing_events(self.device)

    def elapsed_time_ms(self, start_event: Any, end_event: Any) -> float:
        return self.backend.elapsed_time_ms(start_event, end_event)

    def is_oom_error(self, exc: BaseException) -> bool:
        return self.backend.is_oom_error(exc)

    def is_current_stream_capturing(self) -> bool:
        return self.backend.is_current_stream_capturing(self.device)

    def supports_graph_capture(self) -> bool:
        return self.backend.supports_graph_capture()

    def graph_pool_handle(self) -> Any | None:
        return self.backend.graph_pool_handle(self.device)

    def autocast(
        self, *, dtype: torch.dtype | None = None, enabled: bool = True
    ) -> AbstractContextManager:
        return self.backend.autocast(self.device, dtype=dtype, enabled=enabled)

    def randn(
        self,
        shape,
        *,
        seed: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Create deterministic device noise with a portable CPU fallback."""

        try:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            return torch.randn(
                shape, generator=generator, device=self.device, dtype=dtype
            )
        except (RuntimeError, TypeError, NotImplementedError):
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            return torch.randn(shape, generator=generator, dtype=dtype).to(self.device)


def create_device_adapter(configured=None) -> DeviceAdapter:
    return DeviceAdapter(resolve_actor_device(configured))


class DeviceBoundMixin:
    """Uniform adapter ownership for encoder and decoder hooks."""

    device: torch.device
    device_adapter: DeviceAdapter

    def initialize_device(self, device: str | torch.device) -> None:
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.device_adapter = DeviceAdapter(self.device)

    def bind_device_adapter(self, adapter: DeviceAdapter) -> None:
        if adapter.device != self.device:
            raise ValueError(
                f"owner device {self.device} does not match adapter {adapter.device}"
            )
        self.device_adapter = adapter

    def activate_device(self) -> None:
        adapter = getattr(self, "device_adapter", None)
        if adapter is not None:
            adapter.activate()
            return
        device = getattr(self, "device", None)
        if device is not None:
            get_device_backend(device).activate(device)

    def accelerator_autocast(
        self, *, dtype: torch.dtype | None = None, enabled: bool = True
    ) -> AbstractContextManager:
        return self.device_adapter.autocast(dtype=dtype, enabled=enabled)


__all__ = [
    "CpuDeviceBackend",
    "CudaDeviceBackend",
    "DeviceAdapter",
    "DeviceBackend",
    "DeviceBoundMixin",
    "NpuDeviceBackend",
    "create_device_adapter",
    "default_accelerator_type",
    "dtype_from_name",
    "get_device_backend",
    "has_available_accelerator",
    "is_current_stream_capturing",
    "normalize_accelerator_device",
    "register_device_backend",
    "registered_device_types",
    "resolve_actor_device",
    "resolve_device_ordinal",
    "resolve_stream_ptr",
    "try_get_device_backend",
]
