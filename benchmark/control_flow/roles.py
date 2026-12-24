"""Real Role/Entry classes; optional benchmark-only scalar resource boundary."""

import asyncio
import inspect
import hashlib
from pathlib import Path
import os
import time

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk import timeline as timeline_config
from .control_only import ControlOnlyMemory, configure_control_only


class BenchmarkSnapshot:
    ROUTE_BENCHMARK_SNAPSHOT = "/_benchmark_snapshot_"
    ROUTE_BENCHMARK_PROFILE = "/_benchmark_profile_"

    def _add_http_route_path(self, http_server):
        super()._add_http_route_path(http_server)
        http_server.register_route(
            self.ROUTE_BENCHMARK_SNAPSHOT,
            lambda _payload: self._collect_benchmark_snapshot(),
            run_in_worker=False,
        )
        http_server.register_route(
            self.ROUTE_BENCHMARK_PROFILE,
            lambda payload: self._collect_benchmark_profile(payload["action"], payload["session"]),
            run_in_worker=False,
        )

    def _collect_benchmark_profile(self, action, session):
        from omni_flow.control_flow.sdk import timeline_collector
        result = timeline_collector.handle_ctrl(self._timeline, self.name, self.instance_id,
            {"action": action, "session": session, "request_timeline": True})
        if action == "stop":
            result["request_traces"] = timeline_collector.handle_request_trace(
                self._timeline, self.name, self.instance_id, {"include_spans": True})
        return result

    def benchmark_profile(self, action, session):
        """Diagnostic control between workloads; recording stays in native Rust."""
        async def capture():
            return self._collect_benchmark_profile(action, session)
        return asyncio.run_coroutine_threadsafe(capture(), self.http_server.worker_loop).result(30)

    def _collect_benchmark_snapshot(self):
        from omni_flow.control_flow import native
        library = Path(native().__file__).resolve()
        return {
                **self.native_snapshot(),
                "pid": os.getpid(), "role": self.name, "boot_id": self.boot_id,
                "process_cpu_ns": time.process_time_ns(),
                "snapshot_ns": time.perf_counter_ns(),
                "probe_installed": getattr(self, "_benchmark_probe", None) is not None,
                "role_source": inspect.getfile(RoleImpl),
                "native_library": str(library),
                "native_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                "instance_id": self.instance_id, "ip": self.ip, "port": self.port,
                "ipc_path": self.http_server.ipc_path,
                "transport": type(self.transport).__name__,
                "server": type(self.http_server).__name__,
                "native_rpc_workers": self.http_server.native_rpc_workers,
                "registry": type(self.server_register).__name__,
                "memory_manager": type(self.memory_manager).__name__,
                "control_only": isinstance(self.memory_manager, ControlOnlyMemory),
                "control_only_calls": dict(self.memory_manager.calls)
                    if isinstance(self.memory_manager, ControlOnlyMemory) else None,
                "mm_port": getattr(self.memory_manager, "_mm_port", None),
                "test_mode": self._test_mode,
                "max_running_requests": self.max_running_requests,
                "timeline": timeline_config.is_enabled(),
                "request_trace": timeline_config.request_trace_enabled(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
            }

    def benchmark_snapshot(self):
        """Read diagnostics between batches, never in the timed request path."""
        async def snapshot():
            return self._collect_benchmark_snapshot()
        return asyncio.run_coroutine_threadsafe(snapshot(), self.http_server.worker_loop).result(10)


class ConstantRole(BenchmarkSnapshot, RoleImpl):
    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        super().__init__(*args, **kwargs)
        self.start()

    async def constant(self, meta, inputs):
        if isinstance(self.memory_manager, ControlOnlyMemory):
            if inputs != {"request": 0}:
                raise AssertionError(f"unexpected control-only hook inputs: {inputs!r}")
            return {"value": 1}
        # Same inline-scalar output envelope as production Role interfaces;
        # this allocates no tensor and performs no MM data-transfer RPC.
        return ({"value": 1})


class Entry(BenchmarkSnapshot, EntryImpl):
    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        super().__init__(*args, auto_start_outer_http=False, **kwargs)
        # Expose the shared graph HTTP adapter directly to preserve integer
        # outputs. The normal OpenAI text adapter remains available too.
        self.start_outer_http(extra_routes=[
            ("POST", "/benchmark/request", self._native_graph_http_route("graph", None)),
        ])


class GenerateRole(ConstantRole):
    """No model: exercise the real async streaming business boundary."""

    async def generate(self, meta, inputs):
        values = (inputs if isinstance(self.memory_manager, ControlOnlyMemory) else
                  await self._call_memory_manager("get_real_tensor", inputs))
        count, start = values["request"], values.get("start", 0)
        if type(start) is not int:
            raise ValueError("start must be an integer")
        if type(count) is not int or count < 1:
            raise ValueError("request must be a positive output count")
        for value in range(start, start + count):
            # The shared native Role boundary publishes the business frame.
            yield {"value": value}


    async def relay(self, meta, inputs):
        values = inputs if isinstance(self.memory_manager, ControlOnlyMemory) else await self._call_memory_manager('get_real_tensor', inputs)
        output = {'value': values['value']}
        return output


class TracedGenerateRole(GenerateRole):
    """Opt-in diagnostic timing; measured separately from the probe-off run."""

    async def generate(self, meta, inputs):
        begin = time.perf_counter_ns()
        values = (inputs if isinstance(self.memory_manager, ControlOnlyMemory) else
                  await self._call_memory_manager("get_real_tensor", inputs))
        count, start = values["request"], values.get("start", 0)
        if type(start) is not int:
            raise ValueError("start must be an integer")
        ready = time.perf_counter_ns()
        record = {"session_id": meta.session_id, "begin_ns": begin,
                  "input_done_ns": ready, "frames": []}
        try:
            for value in range(start, start + count):
                started = time.perf_counter_ns()
                output = {"value": value}
                prepared = time.perf_counter_ns()
                yield output
                resumed = time.perf_counter_ns()
                record["frames"].append([started, prepared, resumed])
        finally:
            record["end_ns"] = time.perf_counter_ns()
            self.__dict__.setdefault("_generate_records", []).append(record)

    def _collect_benchmark_snapshot(self):
        result = super()._collect_benchmark_snapshot()
        result["generate_records"] = list(self.__dict__.get("_generate_records", []))
        return result


class NativeEntry(BenchmarkSnapshot, EntryImpl):
    """Default native graph HTTP owner; preserve integer NDJSON output."""

    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        super().__init__(*args, auto_start_outer_http=False, **kwargs)
        route = self._native_graph_http_route("graph", self._handle_http_request)
        from omni_flow.control_flow import native
        if not isinstance(route, native().NativeGraphHttpRoute):
            raise RuntimeError("benchmark requires native graph HTTP ownership")
        if os.environ.get("MINIMAL_BENCH_HTTP_ONLY") == "1":
            route = native().RustImplementation("benchmark.http_stream", {
                "count": int(os.environ["MINIMAL_BENCH_ITEMS"]),
                "start": int(os.environ["MINIMAL_BENCH_START"]),
                "decode_delay_ms": int(os.environ.get("MINIMAL_BENCH_DECODE_DELAY_MS", "0"))})
        self.start_outer_http(extra_routes=[("POST", "/benchmark/request", route)])

    def _collect_benchmark_snapshot(self):
        result = super()._collect_benchmark_snapshot()
        result["graph_http_owner"] = "native"
        return result


class PlainGenerateRole(GenerateRole):
    """Inline JSON output ablation with the real MM lifecycle still enabled."""

    def _native_output_capture(self):
        # Diagnostic ablation: this role only emits plain JSON. Disable the
        # allocation representation while retaining the real MM lifecycle.
        return None

    async def generate(self, meta, inputs):
        values = (inputs if isinstance(self.memory_manager, ControlOnlyMemory) else
                  await self._call_memory_manager("get_real_tensor", inputs))
        count, start = values["request"], values.get("start", 0)
        if type(start) is not int:
            raise ValueError("start must be an integer")
        if type(count) is not int or count < 1:
            raise ValueError("request must be a positive output count")
        for value in range(start, start + count):
            yield {"value": value}
