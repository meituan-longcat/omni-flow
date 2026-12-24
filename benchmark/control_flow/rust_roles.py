"""Python startup only; parser and streaming generate execute in Rust."""
import os
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import RoleImpl
from .roles import BenchmarkSnapshot, NativeEntry
from .control_only import configure_control_only


def stream_config():
    return {"count": int(os.environ["MINIMAL_BENCH_ITEMS"]),
            "start": int(os.environ["MINIMAL_BENCH_START"]),
            "decode_delay_ms": int(os.environ.get("MINIMAL_BENCH_DECODE_DELAY_MS", "0")),
            "emit_audio_codes": os.environ.get("MINIMAL_BENCH_OMNI_JOIN") == "1"}


class Entry(NativeEntry):
    def __init__(self, *args, **kwargs):
        config = stream_config()
        self._parser_fields = {
            "count": config["count"], "offset": config["start"], "input_ids": list(range(128 if os.environ.get("MINIMAL_BENCH_KV_SMALL_INPUT") == "1" else int(os.environ["MINIMAL_BENCH_KV_TOKENS"]))) if os.environ.get("MINIMAL_BENCH_KV_MODEL") else [1] * 128}
        if os.environ.get("MINIMAL_BENCH_OMNI_JOIN") == "1":
            self.parse_request = native().RustImplementation(
                "benchmark.omni_parse",
                {"images": int(os.environ.get("MINIMAL_BENCH_OMNI_IMAGES", "4")), "text_len": 128},
            )
        else:
            self.parse_request = native().RustImplementation("benchmark.fixed_fields", self._parser_fields)
        self.generate = native().RustImplementation("benchmark.stream", config)
        super().__init__(*args, **kwargs)

    def _prepare_forward_fns(self):
        if os.environ.get("MINIMAL_BENCH_KV_MODEL"):
            self.parse_request = self.bind_rust_implementation("benchmark.fixed_tensors", self._parser_fields)
        super()._prepare_forward_fns()

    def _collect_benchmark_snapshot(self):
        result = super()._collect_benchmark_snapshot()
        if os.environ.get("MINIMAL_BENCH_HISTORY") == "1":
            result["preload_subscribers"] = {gid: self._discover_global_param_subscribers(gid) for gid in self.plans}
            service = self.memory_manager.native_preload_service()
            result["native_preload_identity"] = dict(model=service[1], revision=service[2], endpoint=service[3])
        return result


class OmniVisionEncoderRole(BenchmarkSnapshot, RoleImpl):
    """Empty dynamic-batching vision encoder for Qwen3-Omni-shaped control-flow benchmark."""

    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        self.encode = native().RustImplementation("benchmark.omni_encode")
        super().__init__(*args, **kwargs)
        self.start()


class OmniAudioDecoderRole(BenchmarkSnapshot, RoleImpl):
    """Empty streaming audio decoder forming the diamond PrefixJoin branch."""

    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        self.decode = native().RustImplementation("benchmark.omni_decode")
        super().__init__(*args, **kwargs)
        self.start()

class GenerateRole(BenchmarkSnapshot, RoleImpl):
    def __init__(self, *args, **kwargs):
        configure_control_only(kwargs)
        self.generate = native().RustImplementation("benchmark.stream", stream_config())
        super().__init__(*args, **kwargs)
        self.start()

    def _prepare_forward_fns(self):
        if os.environ.get("MINIMAL_BENCH_KV_MODEL") and not hasattr(self, "_kv_workload"):
            from .kv_workload import configure_kv
            self._kv_workload = configure_kv(self.memory_manager)
            if os.environ.get("MINIMAL_BENCH_KV_SKIP_PREPARE") != "1":
                self.generate = native().RustImplementation("benchmark.kv_stream", stream_config(),
                    forward_service=self._kv_workload.export_service(),
                    memory_service=self.memory_manager.native_request_service())
        super()._prepare_forward_fns()

    def _collect_benchmark_snapshot(self):
        result = super()._collect_benchmark_snapshot()
        if hasattr(self, "_kv_workload"):
            import json
            result["kv_workload"] = json.loads(self._kv_workload.snapshot_json())
            result["kv_health"] = json.loads(self.memory_manager._native_client.call_json(
                '{"method":"health"}'))
            if os.environ.get("OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS") == "1":
                result["kv_daemon_diagnostics"] = json.loads(self.memory_manager._native_client.call_json(
                    '{"method":"observe","query":{"action":"dump"}}'))
            result["kv_manifest"] = self.memory_manager._benchmark_kv_manifest
            result["bound_global_parameters"] = self._bound_global_parameter_metadata()
        return result
