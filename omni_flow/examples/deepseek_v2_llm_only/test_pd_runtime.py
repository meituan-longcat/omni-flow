from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from omni_flow.examples.deepseek_v2_llm_only import (
    analyze_pd_logs as analyze_logs,
    benchmark_pd as benchmark,
    pd_ipc_path_guard as ipc_path_guard,
    pd_mr_probe as mr_probe,
    pd_owned_processes as owned_processes,
    pd_preflight as preflight,
    pd_service_readiness as service_readiness,
)
from omni_flow.examples.deepseek_v2_llm_only.pd_ray_owned_cleanup import (
    _owned_actor,
)
from omni_flow.deploy.launch.config import parse_resource_config


HERE = Path(__file__).resolve().parent


def test_run_script_resolves_repo_root_after_example_migration(tmp_path):
    completed = subprocess.run(
        ["bash", str(HERE / "run_pd.sh"), "help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Usage:" in completed.stdout


def test_run_script_owns_shared_redis_for_both_hosts():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert "start_owned_redis" in text
    assert "stop_owned_redis" in text
    assert "OMNI_FLOW_PD_REDIS_MARKER" in text
    assert "REDIS_START_TICKS" in text
    assert "get omni_flow_pd_owner" in text
    assert '"/proc/${REDIS_PID}/stat"' in text
    assert '--bind 127.0.0.1 "${RAY_HEAD_IP}"' in text
    assert "--allow-existing-redis" in text
    assert "OMNI_FLOW_PD_ALLOW_EXISTING_REDIS=1" in text
    assert "refusing to stop Redis without exact run ownership" in text
    assert 'kill -KILL "${REDIS_PID}"' in text


def test_pd_ssh_uses_the_declared_identity_and_known_hosts(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = []
    monkeypatch.setenv("OMNI_FLOW_PD_SSH_IDENTITY", "/keys/id_rsa")
    monkeypatch.setenv("OMNI_FLOW_PD_SSH_KNOWN_HOSTS", "/keys/known_hosts")
    monkeypatch.setattr(
        preflight,
        "_run",
        lambda command, timeout=20.0: captured.append((command, timeout)) or "ok",
    )

    assert preflight._ssh("user@host", "id -un") == "ok"
    command, _timeout = captured[0]
    assert command == [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-i", "/keys/id_rsa",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "UserKnownHostsFile=/keys/known_hosts",
        "user@host",
        "id -un",
    ]

    script = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert 'SSH+=(-i "${OMNI_FLOW_PD_SSH_IDENTITY}")' in script
    assert 'UserKnownHostsFile=${OMNI_FLOW_PD_SSH_KNOWN_HOSTS}' in script


def test_run_state_preserves_topology_specific_configs_for_later_actions():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    state_keys = text.split("write_state()", 1)[1].split("mv \"${tmp}\"", 1)[0]

    assert "RESOURCE_CONFIG APP_CONFIG GRAPH_CONFIG" in state_keys


def test_remote_ray_start_pins_the_explicit_python_before_create_env():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    remote = text.split("start_decode_ray()", 1)[1].split("REMOTE\n}", 1)[0]

    pin = 'export OMNI_FLOW_PYTHON_BIN="${python_bin}"'
    source_env = 'source "${project_root}/omni_flow/deploy/create_env.sh"'
    assert pin in remote
    assert remote.index(pin) < remote.index(source_env)


def test_remote_ci_log_gate_scans_runtime_logs_not_source_snapshots():
    manifest = (
        HERE / "ci" / "ci.yaml"
    ).read_text(encoding="utf-8")
    assert "pd_2node/${OMNI_CI_PD_RUN_ID}/logs" in manifest
    assert "\n        - pd_2node\n" not in manifest


def test_preflight_allows_supported_redis_client_version_drift():
    local = {name: "1.0.0" for name in preflight.PACKAGE_NAMES}
    remote = dict(local)
    local["redis"] = "7.4.0"
    remote["redis"] = "8.1.0"

    passed, detail = preflight._package_versions_compatible(local, remote)

    assert passed is True
    assert detail["strict_mismatches"] == {}
    assert detail["redis_client"]["supported"] is True


def test_preflight_keeps_distributed_runtime_versions_exact():
    local = {name: "1.0.0" for name in preflight.PACKAGE_NAMES}
    remote = dict(local)
    local["redis"] = remote["redis"] = "7.4.0"
    remote["ray"] = "2.0.0"

    passed, detail = preflight._package_versions_compatible(local, remote)

    assert passed is False
    assert detail["strict_mismatches"] == {
        "ray": {"local": "1.0.0", "remote": "2.0.0"}
    }


def test_preflight_rejects_unsupported_redis_client_major():
    local = {name: "1.0.0" for name in preflight.PACKAGE_NAMES}
    remote = dict(local)
    local["redis"] = "7.4.0"
    remote["redis"] = "9.0.0"

    passed, detail = preflight._package_versions_compatible(local, remote)

    assert passed is False
    assert detail["redis_client"]["supported"] is False


def test_log_analysis_counts_every_topology_memory_manager_group():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")

    assert text.count("--expected-strict-groups") == 2
    assert text.count('"${OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS}"') == 2
    assert text.count("OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=2") == 3
    assert "OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=3" not in text


def test_relocated_benchmark_paths_resolve_from_repository_root():
    repo_root = preflight.REPO_ROOT

    assert preflight.REPO_ROOT == repo_root
    assert benchmark.DEFAULT_IMAGE == (
        repo_root / "omni_flow" / "examples" / "qwen3_vl" / "demo.jpeg"
    )
    assert (repo_root / "omni_flow" / "deploy" / "create_env.sh").is_file()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("p1d1", (1, 2, 1, 2)),
        ("p1d2", (1, 2, 2, 1)),
        ("P2D1", (2, 1, 1, 2)),
    ],
)
def test_topology_mapping(name, expected):
    layout = preflight.topology(name)
    assert (
        layout.prefill_replicas,
        layout.prefill_tp,
        layout.decode_replicas,
        layout.decode_tp,
    ) == expected
    assert layout.prefill_gpus == 2
    assert layout.decode_gpus == 2


def test_invalid_topology_is_rejected():
    with pytest.raises(ValueError, match="p1d1, p1d2, or p2d1"):
        preflight.topology("p2d2")


@pytest.mark.parametrize("run_id", ("hkv1a", "hkv2a"))
def test_short_real_run_ids_fit_derived_mm_ipc_paths(run_id):
    paths = ipc_path_guard.validate_memory_manager_ipc_paths((
        f"pd_prefill_{run_id}", f"pd_decode_{run_id}",
    ))

    assert [len(path.encode()) for path in paths] == [78, 77]
    assert all(run_id in path for path in paths)
    assert all(
        len(path.encode()) <= ipc_path_guard.AF_UNIX_PATH_MAX_BYTES
        for path in paths
    )


def test_long_real_run_id_fails_with_unmodified_derived_namespaces():
    run_id = "align-history-kv-final-p1d2-20260817"
    groups = (f"pd_prefill_{run_id}", f"pd_decode_{run_id}")

    with pytest.raises(ipc_path_guard.IpcPathLimitError) as caught:
        ipc_path_guard.validate_memory_manager_ipc_paths(groups)

    assert [length for _path, length in caught.value.violations] == [109, 108]
    assert all(run_id in path for path, _length in caught.value.violations)
    assert "will not truncate or hash" in str(caught.value)


def test_ipc_path_guard_cli_fails_before_accepting_long_namespace():
    run_id = "align-history-kv-final-p1d2-20260817"
    completed = subprocess.run(
        [
            sys.executable, str(HERE / "pd_ipc_path_guard.py"),
            "--group", f"pd_prefill_{run_id}",
            "--group", f"pd_decode_{run_id}",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 2
    assert "109 bytes" in completed.stderr
    assert "108 bytes" in completed.stderr
    assert run_id in completed.stderr
    assert completed.stdout == ""


def test_deepseek_resource_has_strict_host_specific_transport_contract():
    text = (HERE / "resource_pd.yaml").read_text()
    assert text.count("offload_metadata_strict: true") == 2
    assert "disaggregation_ib_device: ${PREFILL_IB}" in text
    assert "disaggregation_ib_device: ${DECODE_IB}" in text
    assert "disaggregation_gid_index: ${PREFILL_MC_GID_INDEX}" in text
    assert "disaggregation_gid_index: ${DECODE_MC_GID_INDEX}" in text
    assert "accelerator: ${OMNI_FLOW_PREFILL_TP}" in text
    assert "accelerator: ${OMNI_FLOW_DECODE_TP}" in text
    assert "replicas: ${OMNI_FLOW_PREFILL_REPLICAS}" in text
    assert "replicas: ${OMNI_FLOW_DECODE_REPLICAS}" in text
    assert text.count("remote_staging_buffer_mb: 256") == 2
    assert text.count("remote_copy_batch_window_ms: 2") == 2
    assert text.count("cpu_capacity_gb: 4") == 2
    assert text.count(
        "OMNI_FLOW_TRANSFER_DIAGNOSTICS: "
        "${OMNI_FLOW_TRANSFER_DIAGNOSTICS}"
    ) == 2


@pytest.mark.parametrize("resource_name", ["resource.yaml", "resource_1node.yaml"])
def test_local_resources_use_model_appropriate_offload_sla(resource_name):
    text = (HERE / resource_name).read_text(encoding="utf-8")

    # The global 10 ms fail-fast default is below DeepSeek's observed
    # multi-page planning/copy-launch latency under the mixed CI workload.
    # Keep the override example-local, just like the PD resource profile.
    assert text.count("offload_timeout_s: 30") == 1


def test_p2d1_uses_one_prefill_mm_group_with_two_tp1_replicas(monkeypatch):
    values = {
        "OMNI_FLOW_PD_DECODE_GROUP": "decode_run",
        "OMNI_FLOW_PD_PREFILL_GROUP": "prefill_run",
        "OMNI_FLOW_DECODE_TP": "2",
        "OMNI_FLOW_DECODE_REPLICAS": "1",
        "OMNI_FLOW_PREFILL_TP": "1",
        "OMNI_FLOW_PREFILL_REPLICAS": "2",
        "OMNI_FLOW_GP_NAMESPACE": "namespace_run",
        "OMNI_FLOW_MODEL_ROOT": "/models/deepseek",
        "DECODE_IB": "mlx5_1",
        "DECODE_MC_GID_INDEX": "11",
        "PREFILL_IB": "mlx5_5",
        "PREFILL_MC_GID_INDEX": "7",
        "OMNI_FLOW_WATERMARK_ENABLED": "true",
        "OMNI_FLOW_TRANSFER_DIAGNOSTICS": "1",
        "ENTRY_PORT": "8181",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)

    cfg = parse_resource_config(HERE / "resource_pd.yaml")
    groups = cfg["resources"]["resource_groups"]

    assert [group["name"] for group in groups] == [
        "decode_run", "prefill_run",
    ]
    prefill = groups[1]
    assert prefill["memory_manager"]["cpu_capacity_gb"] == 4
    llm_prefill = next(
        role for role in prefill["roles"] if role["name"] == "llm_prefill"
    )
    assert llm_prefill["resource"]["replicas"] == 2
    assert llm_prefill["resource"]["accelerator"] == 1
    assert sum(
        role["resource"]["replicas"]
        for role in prefill["roles"]
        if role["name"] == "entry"
    ) == 1


class _FakeBuffer:
    def __init__(self, pointer: int, size: int):
        self._pointer = pointer
        self.nbytes = size

    def data_ptr(self):
        return self._pointer


def _fake_mr_factories(state, *, fail_at=None):
    class FakeEngine:
        def __init__(self, *, hostname, ib_device):
            state["engine"] = self
            state["transport"] = (hostname, ib_device)
            self.registered = []
            self.closed = False

        def register(self, pointer, size):
            if fail_at is not None and len(self.registered) == fail_at:
                raise RuntimeError("injected register failure")
            self.registered.append((pointer, size))
            return True

        def close(self):
            self.closed = True

    class FakePool:
        def __init__(
            self, name, total_size_bytes, device, *,
            shm_name, max_chunk_size_bytes=None,
        ):
            state["pool"] = self
            assert name == "cpu"
            assert device == "cpu"
            assert shm_name.startswith("mr_probe_")
            assert max_chunk_size_bytes is None
            self.cleaned = False
            self.buffers = [_FakeBuffer(0x100000, total_size_bytes)]

        def get_2d_buffer(self):
            return self.buffers

        def cleanup(self):
            self.cleaned = True
            self.buffers.clear()

    return FakeEngine, FakePool


def test_full_footprint_probe_registers_every_chunk_and_cleans(tmp_path):
    state = {}
    probe_dir = tmp_path / f"{mr_probe.PROBE_DIR_PREFIX}success"
    result = mr_probe.run_full_footprint_probe(
        role="decode",
        hostname="33.29.16.119",
        ib_device="mlx5_1",
        capacity_bytes=192,
        chunk_bytes=64,
        margin_bytes=32,
        probe_dir=probe_dir,
        shm_root=tmp_path,
        available_bytes_fn=lambda _path: 1024,
        find_mm_fn=lambda *_args, **_kwargs: [],
        factories=_fake_mr_factories(state),
    )
    assert result["success"] is True
    assert result["registered_chunks"] == 3
    assert result["registered_bytes"] == 192
    assert state["transport"] == ("33.29.16.119", "mlx5_1")
    assert state["engine"].registered == [
        (0x100000, 64), (0x100040, 64), (0x100080, 64),
    ]
    assert state["engine"].closed is True
    assert state["pool"].cleaned is True
    assert result["cleanup"] == {
        "engine_closed": True,
        "pool_cleaned": True,
        "probe_dir_removed": True,
    }
    assert not probe_dir.exists()


def test_full_footprint_probe_register_failure_still_cleans(tmp_path):
    state = {}
    probe_dir = tmp_path / f"{mr_probe.PROBE_DIR_PREFIX}failure"
    result = mr_probe.run_full_footprint_probe(
        role="prefill",
        hostname="10.245.0.216",
        ib_device="mlx5_5",
        capacity_bytes=192,
        chunk_bytes=64,
        margin_bytes=32,
        probe_dir=probe_dir,
        shm_root=tmp_path,
        available_bytes_fn=lambda _path: 1024,
        find_mm_fn=lambda *_args, **_kwargs: [],
        factories=_fake_mr_factories(state, fail_at=1),
    )
    assert result["success"] is False
    assert result["registered_chunks"] == 1
    assert "injected register failure" in result["error"]
    assert state["engine"].closed is True
    assert state["pool"].cleaned is True
    assert result["cleanup"]["probe_dir_removed"] is True
    assert not probe_dir.exists()


def test_full_footprint_probe_fails_before_allocation_without_shm_margin(tmp_path):
    factories_called = False

    def unavailable_factories():
        nonlocal factories_called
        factories_called = True
        raise AssertionError("factories must not be called")

    probe_dir = tmp_path / f"{mr_probe.PROBE_DIR_PREFIX}capacity"
    result = mr_probe.run_full_footprint_probe(
        role="prefill",
        hostname="10.245.0.216",
        ib_device="mlx5_5",
        capacity_bytes=192,
        chunk_bytes=64,
        margin_bytes=64,
        probe_dir=probe_dir,
        shm_root=tmp_path,
        available_bytes_fn=lambda _path: 255,
        find_mm_fn=lambda *_args, **_kwargs: [],
        factories=(unavailable_factories, unavailable_factories),
    )
    assert result["success"] is False
    assert "insufficient /dev/shm headroom" in result["error"]
    assert factories_called is False
    assert not probe_dir.exists()


def test_full_footprint_probe_refuses_running_memory_manager(tmp_path):
    probe_dir = tmp_path / f"{mr_probe.PROBE_DIR_PREFIX}active_mm"
    result = mr_probe.run_full_footprint_probe(
        role="decode",
        hostname="33.29.16.119",
        ib_device="mlx5_1",
        capacity_bytes=64,
        chunk_bytes=64,
        margin_bytes=0,
        probe_dir=probe_dir,
        shm_root=tmp_path,
        available_bytes_fn=lambda _path: 1024,
        find_mm_fn=lambda *_args, **_kwargs: [
            {"pid": 42, "command": "python -m omni_flow.data_flow.memory_manager"},
        ],
        factories=_fake_mr_factories({}),
    )
    assert result["success"] is False
    assert result["running_memory_managers"][0]["pid"] == 42
    assert "already running" in result["error"]
    assert not probe_dir.exists()


def test_memory_manager_proc_scan_excludes_self_and_matches_module(tmp_path):
    own = tmp_path / "100"
    own.mkdir()
    (own / "cmdline").write_bytes(
        b"python\0-m\0omni_flow.data_flow.memory_manager\0"
    )
    other = tmp_path / "101"
    other.mkdir()
    (other / "cmdline").write_bytes(
        b"python\0-m\0omni_flow.data_flow.memory_manager\0"
    )
    unrelated = tmp_path / "102"
    unrelated.mkdir()
    (unrelated / "cmdline").write_bytes(b"python\0worker.py\0")
    assert mr_probe.find_running_memory_managers(
        tmp_path, self_pid=100,
    ) == [{
        "pid": 101,
        "command": "python -m omni_flow.data_flow.memory_manager",
    }]


def _valid_mr_result(role, gid, ib):
    capacity = 4 * preflight.GIB
    chunk = 64 * preflight.MIB
    margin = 512 * preflight.MIB
    return {
        "role": role,
        "returncode": 0,
        "timed_out": False,
        "parse_error": "",
        "outer_cleanup": {"probe_dir_removed": True, "error": ""},
        "report": {
            "success": True,
            "gid_index": str(gid),
            "ib_device": ib,
            "capacity_bytes": capacity,
            "chunk_bytes": chunk,
            "margin_bytes": margin,
            "expected_chunks": 64,
            "registered_chunks": 64,
            "registered_bytes": capacity,
            "shm_free_before_bytes": capacity + margin,
            "running_memory_managers": [],
            "cleanup": {
                "engine_closed": True,
                "pool_cleaned": True,
                "probe_dir_removed": True,
            },
        },
    }


def test_mr_probe_gate_requires_both_roles_all_chunks_and_cleanup():
    results = [
        _valid_mr_result("prefill", 7, "mlx5_5"),
        _valid_mr_result("decode", 11, "mlx5_1"),
    ]
    kwargs = {
        "capacity_bytes": 4 * preflight.GIB,
        "chunk_bytes": 64 * preflight.MIB,
        "margin_bytes": 512 * preflight.MIB,
        "prefill_gid_index": 7,
        "decode_gid_index": 11,
        "prefill_ib": "mlx5_5",
        "decode_ib": "mlx5_1",
    }
    assert preflight._mr_probe_results_ok(results, **kwargs) is True
    results[1]["report"]["registered_chunks"] = 63
    assert preflight._mr_probe_results_ok(results, **kwargs) is False
    results[1]["report"]["registered_chunks"] = 64
    results[1]["outer_cleanup"]["probe_dir_removed"] = False
    assert preflight._mr_probe_results_ok(results, **kwargs) is False


def test_mr_probe_result_parser_ignores_native_log_noise():
    payload = {"success": True, "registered_chunks": 64}
    stdout = (
        "native initialization log\n"
        f"{mr_probe.RESULT_PREFIX}{json.dumps(payload)}\n"
    )
    assert preflight._parse_mr_probe_output(stdout) == payload


def test_deepseek_config_binds_each_role_to_its_topology_tp():
    text = (HERE / "config_pd.yaml").read_text()
    assert "tensor_parallel_size: ${OMNI_FLOW_DECODE_TP}" in text
    assert "tensor_parallel_size: ${OMNI_FLOW_PREFILL_TP}" in text
    assert "enabled: ${OMNI_FLOW_TIMELINE_ENABLED}" in text
    assert "kv_allocation_timeout: 60" in text


def test_deepseek_graph_has_pd_barriers_and_late_kv_boundary_handoff():
    graph_path = HERE / "graph_pd_simple.py"
    text = graph_path.read_text()
    assert text.count("needs_kv_pool_barrier=True") == 2
    assert '"kv_prefix_len": "decode_kv_prefix_len"' in text
    assert '"decode_kv_prefix_len": "kv_prefix_len"' in text
    assert 'GlobalParameters(equivalent="kv_cache", recomputable=True)' in text
    launcher = (HERE / "run_pd.sh").read_text()
    assert 'GRAPH_CONFIG="${GRAPH_CONFIG:-${SCRIPT_DIR}/graph_pd_simple.py}"' in launcher


def test_mixed_workload_has_exactly_one_middle_correctness_request():
    config = benchmark.BenchmarkConfig(request_count=9, synthetic_repetitions=1)
    specs = benchmark.make_request_specs(config)
    real = [spec for spec in specs if spec.is_real]
    assert len(real) == 1
    assert real[0].index == 4
    assert real[0].kind == "real_text_correctness"
    assert "首都" in real[0].prompt


def test_deepseek_correctness_probe_is_tolerant_but_not_vacuous():
    assert benchmark.validate_deepseek_answer("北京。") == (True, "北京。")
    assert benchmark.validate_deepseek_answer("上海")[0] is False


def test_fail_fast_claiming_stops_before_unclaimed_tail():
    specs = [
        benchmark.RequestSpec(i, f"s{i}", "synthetic_text", "x")
        for i in range(10)
    ]

    def runner(spec):
        return benchmark.RequestResult(
            spec.index,
            spec.session_id,
            spec.kind,
            spec.index != 2,
            error="boom" if spec.index == 2 else "",
        )

    outcome = benchmark.run_claim_workers(specs, 1, runner)
    assert outcome.claimed_count == 3
    assert [item.index for item in outcome.results] == [0, 1, 2]
    assert outcome.first_failure_index == 2


def test_concurrent_claims_are_unique():
    specs = [
        benchmark.RequestSpec(i, f"s{i}", "synthetic_text", "x")
        for i in range(100)
    ]
    seen: list[int] = []
    lock = threading.Lock()

    def runner(spec):
        with lock:
            seen.append(spec.index)
        return benchmark.RequestResult(
            spec.index, spec.session_id, spec.kind, True,
        )

    outcome = benchmark.run_claim_workers(specs, 16, runner)
    assert outcome.claimed_count == 100
    assert sorted(seen) == list(range(100))


def test_runtime_log_gate_uses_real_level_and_definitive_failure_messages():
    noisy_info = (
        "\x1b[36m(MemoryManagerActor pid=7)\x1b[0m "
        "2026-08-16 01:46:53 [INFO] module - "
        "ERROR kv_cache None not find [123]\n"
    )
    assert benchmark.inspect_runtime_service_line(noisy_info) is None

    mm_failure = benchmark.inspect_runtime_service_line(
        "2026-08-16 01:46:48 [ERROR] __main__ - "
        "[MemoryManager] handle error method=alloc elapsed=30006ms",
        byte_offset=91,
    )
    assert mm_failure is not None
    assert mm_failure.kind == "memory_manager_handle_error"
    assert mm_failure.byte_offset == 91

    control_failure = benchmark.inspect_runtime_service_line(
        "[SglangBackend] control-flow request failed request=abc: RuntimeError"
    )
    assert control_failure is not None
    assert control_failure.kind == "control_flow_request_failed"

    generic_failure = benchmark.inspect_runtime_service_line(
        "2026-08-16 01:46:48 [ERROR] some.module - unexpected failure"
    )
    assert generic_failure is not None
    assert generic_failure.kind == "service_error_level"


def test_service_log_gate_is_offset_scoped_and_waits_for_complete_line(tmp_path):
    service_log = tmp_path / "service.log"
    old = "2026-08-16 [ERROR] old startup error\n"
    service_log.write_text(old, encoding="utf-8")
    gate = benchmark.ServiceLogGate(service_log, len(old.encode("utf-8")))
    assert gate.poll() is None

    ignored = "2026-08-16 [INFO] module - ERROR kv_cache None not find [1]\n"
    with service_log.open("a", encoding="utf-8") as stream:
        stream.write(ignored)
        stream.write("2026-08-16 [ERROR] module - current failure")
    assert gate.poll() is None
    with service_log.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    failure = gate.poll()
    assert failure is not None
    assert failure.kind == "service_error_level"
    assert failure.byte_offset == len((old + ignored).encode("utf-8"))


def test_external_log_failure_bounds_drain_and_preserves_completed_results():
    specs = [
        benchmark.RequestSpec(i, f"s{i}", "synthetic_text", "x")
        for i in range(10)
    ]
    blocked_started = threading.Event()
    release = threading.Event()

    def runner(spec):
        if spec.index == 0:
            return benchmark.RequestResult(
                spec.index, spec.session_id, spec.kind, True,
            )
        blocked_started.set()
        release.wait(timeout=1.0)
        return benchmark.RequestResult(
            spec.index, spec.session_id, spec.kind, True,
        )

    class Gate:
        emitted = False

        def poll(self):
            assert blocked_started.wait(timeout=0.5)
            if self.emitted:
                return None
            self.emitted = True
            return benchmark.ServiceLogFailure(
                "memory_manager_handle_error", "MM failed", 123,
            )

    checkpoints = []
    started = time.monotonic()
    outcome = benchmark.run_claim_workers(
        specs,
        1,
        runner,
        service_log_gate=Gate(),
        failure_drain_grace_s=0.02,
        poll_interval_s=0.005,
        stop_callback=checkpoints.append,
    )
    elapsed = time.monotonic() - started
    release.set()

    assert elapsed < 0.5
    assert outcome.claimed_count == 2
    assert [result.index for result in outcome.results] == [0]
    assert outcome.stop_source == "service_log"
    assert outcome.external_failure["kind"] == "memory_manager_handle_error"
    assert outcome.drain_timed_out is True
    assert outcome.inflight_indexes == (1,)
    assert len(checkpoints) == 1
    assert [result.index for result in checkpoints[0].results] == [0]


def test_keyboard_interrupt_uses_same_bounded_snapshot_path():
    specs = [
        benchmark.RequestSpec(i, f"s{i}", "synthetic_text", "x")
        for i in range(4)
    ]
    blocked_started = threading.Event()
    release = threading.Event()

    def runner(spec):
        if spec.index == 0:
            return benchmark.RequestResult(
                spec.index, spec.session_id, spec.kind, True,
            )
        blocked_started.set()
        release.wait(timeout=1.0)
        return benchmark.RequestResult(
            spec.index, spec.session_id, spec.kind, True,
        )

    class InterruptGate:
        interrupted = False

        def poll(self):
            assert blocked_started.wait(timeout=0.5)
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            return None

    checkpoints = []
    outcome = benchmark.run_claim_workers(
        specs,
        1,
        runner,
        service_log_gate=InterruptGate(),
        failure_drain_grace_s=0.01,
        poll_interval_s=0.001,
        stop_callback=checkpoints.append,
    )
    release.set()

    assert outcome.interrupted is True
    assert outcome.stop_source == "keyboard_interrupt"
    assert outcome.claimed_count == 2
    assert [result.index for result in outcome.results] == [0]
    assert outcome.inflight_indexes == (1,)
    assert checkpoints[0].interrupted is True


def test_main_persists_failure_artifacts_before_blocked_stream_drains(
    tmp_path,
    monkeypatch,
):
    service_log = tmp_path / "service.log"
    service_log.write_text(
        "2026-08-16 [ERROR] __main__ - [MemoryManager] handle error boom\n",
        encoding="utf-8",
    )
    output = tmp_path / "benchmark.json"
    diagnostic = tmp_path / "benchmark_failure.json"
    release = threading.Event()

    def blocked_request(spec, config):
        del config
        release.wait(timeout=1.0)
        return benchmark.RequestResult(
            spec.index, spec.session_id, spec.kind, True,
        )

    monkeypatch.setattr(benchmark, "send_request", blocked_request)
    rc = benchmark.main([
        "--requests", "3",
        "--concurrency", "1",
        "--synthetic-repetitions", "1",
        "--service-log", str(service_log),
        "--service-log-offset", "0",
        "--failure-drain-grace", "0.01",
        "--service-log-poll-interval", "0.001",
        "--failure-diagnostic-output", str(diagnostic),
        "--output", str(output),
    ])
    release.set()

    assert rc == 1
    artifact = json.loads(output.read_text(encoding="utf-8"))
    checkpoint = json.loads(diagnostic.read_text(encoding="utf-8"))
    assert artifact["summary"]["stop_source"] == "service_log"
    assert artifact["summary"]["drain_timed_out"] is True
    assert artifact["results"] == []
    assert checkpoint["stop_source"] == "service_log"
    assert checkpoint["external_failure"]["kind"] == (
        "memory_manager_handle_error"
    )


def test_run_script_passes_scoped_service_log_fail_fast_controls():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert "stat --format='%s'" in text
    assert '--service-log-offset "${service_log_offset}"' in text
    assert "--failure-drain-grace" in text
    assert 'benchmark_failure.json' in text


def test_transfer_diagnostics_reach_driver_roles_and_memory_manager_actor():
    run_text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    deepseek_resource = (HERE / "resource_pd.yaml").read_text(encoding="utf-8")
    launch_source = (
        preflight.REPO_ROOT / "omni_flow" / "deploy" / "launch" / "launch.py"
    ).read_text(encoding="utf-8")

    assert (
        'export OMNI_FLOW_TRANSFER_DIAGNOSTICS='
        '"${OMNI_FLOW_TRANSFER_DIAGNOSTICS:-1}"'
    ) in run_text
    assert "RAY_DEDUP_LOGS_ALLOW_REGEX" in run_text
    assert "TRANSFER-DIAG" in run_text
    assert deepseek_resource.count(
        "OMNI_FLOW_TRANSFER_DIAGNOSTICS: "
        "${OMNI_FLOW_TRANSFER_DIAGNOSTICS}"
    ) == 2
    assert 'names = ("OMNI_FLOW_TRANSFER_DIAGNOSTICS",' in launch_source
    assert "_mm_env.update(_memory_manager_observability_env())" in launch_source


def _strict_resource(path: Path) -> None:
    path.write_text(
        "offload_metadata_strict: true\n"
        "offload_metadata_strict: true\n",
        encoding="utf-8",
    )


def test_log_analyzer_requires_remote_copy_and_tp_permutation(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "service.log").write_text(
        "REMOTE_COPY_TO batch_copy completed\n"
        "sender_reshard transform completed\n"
        "strict metadata ack completed\n",
        encoding="utf-8",
    )
    report = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        require_remote_copy=True,
        require_permute=True,
    )
    assert report["ok"] is True
    assert report["evidence"]["remote_copy"]["count"] > 0
    assert report["evidence"]["tp_sender_transform"]["count"] > 0


def _transfer_diag(**overrides):
    record = {
        "event": "omni_flow.transfer_batch",
        "operation": "remote_copy_to",
        "status": "success",
        "placement": "exact",
        "sender_permute_ms": 0.0,
        "receiver_permute_ms": 0.0,
    }
    record.update(overrides)
    return "[TRANSFER-DIAG] " + json.dumps(record, sort_keys=True) + "\n"


def test_log_analyzer_does_not_treat_zero_diagnostic_fields_as_permutation(
        tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "service.log").write_text(
        _transfer_diag()
        + '{"sender_permute_ms": 0.0, "receiver_permute_ms": 0.0}\n',
        encoding="utf-8",
    )

    report = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        require_remote_copy=True,
        require_permute=True,
    )

    assert report["ok"] is False
    assert report["evidence"]["remote_copy"]["count"] > 0
    assert report["evidence"]["tp_sender_transform"]["count"] == 0
    assert report["evidence"]["tp_receiver_permute"]["count"] == 0


def test_log_analyzer_uses_successful_structured_placement_or_positive_phase(
        tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "service.log").write_text(
        _transfer_diag(placement="receiver_permute")
        + _transfer_diag(sender_permute_ms=0.125)
        + _transfer_diag(
            placement="sender_permute", status="known_miss"
        ),
        encoding="utf-8",
    )

    report = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        require_permute=True,
    )

    assert report["ok"] is True
    assert report["evidence"]["tp_sender_transform"]["count"] == 1
    assert report["evidence"]["tp_receiver_permute"]["count"] == 1


def test_log_analyzer_service_offset_makes_service_window_evidence_authority(
        tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    service_log = tmp_path / "service.log"
    old = "AssertionError before benchmark\n" + _transfer_diag(
        placement="receiver_permute"
    )
    service_log.write_text(old, encoding="utf-8")
    service_log_offset = len(old.encode("utf-8"))
    with service_log.open("a", encoding="utf-8") as stream:
        stream.write(_transfer_diag())
    # Ray worker files are reused across warm passes and have no matching byte
    # offset.  Historical success there must not satisfy this pass's gates.
    (tmp_path / "role.log").write_text(
        "REMOTE_COPY_TO sender_permute receiver_permute role history\n",
        encoding="utf-8",
    )

    windowed = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        service_log_offset=service_log_offset,
    )
    full = analyze_logs.analyze_logs(tmp_path, resource_config=resource)

    assert windowed["fatal_count"] == 0
    assert windowed["evidence"]["tp_receiver_permute"]["count"] == 0
    # The only in-window service diagnostic has exact placement, so remote
    # copy is present but neither old service nor old worker permutations leak.
    assert windowed["evidence"]["remote_copy"]["count"] == 1
    assert windowed["evidence"]["tp_sender_transform"]["count"] == 0
    assert windowed["service_log_offset"] == service_log_offset
    assert windowed["scan_scope"] == {
        "fatal": "service_window_and_all_non_service_logs",
        "evidence": "service_window_only",
    }
    assert full["fatal"]["assertion_error"]["count"] == 1
    assert full["evidence"]["tp_sender_transform"]["count"] == 1
    assert full["evidence"]["tp_receiver_permute"]["count"] == 2
    assert full["scan_scope"] == {
        "fatal": "all_logs",
        "evidence": "all_logs",
    }


def test_log_analyzer_window_keeps_non_service_fatal_fail_closed(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    service_log = tmp_path / "service.log"
    old = "REMOTE_COPY_TO sender_permute old service history\n"
    service_log.write_text(old + "warm cache hit\n", encoding="utf-8")
    (tmp_path / "ray-worker.log").write_text(
        "REMOTE_COPY_TO receiver_permute old worker history\n"
        "RayActorError in worker\n",
        encoding="utf-8",
    )

    report = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        service_log_offset=len(old.encode("utf-8")),
        require_remote_copy=True,
        require_permute=True,
    )

    assert report["ok"] is False
    assert report["evidence"]["remote_copy"]["count"] == 0
    assert report["evidence"]["tp_sender_transform"]["count"] == 0
    assert report["evidence"]["tp_receiver_permute"]["count"] == 0
    assert report["fatal"]["worker_or_gpu_failure"]["count"] == 1


def test_run_directory_scan_does_not_reuse_frozen_benchmark_evidence(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "service.log").write_text(
        "warm cache hit without transfer\n", encoding="utf-8"
    )
    (tmp_path / "benchmark_pass1.json").write_text(
        json.dumps({
            "old": "REMOTE_COPY_TO sender_permute receiver_permute",
        }),
        encoding="utf-8",
    )

    report = analyze_logs.analyze_logs(tmp_path, resource_config=resource)

    assert report["scanned_files"] == ["logs/service.log"]
    assert report["evidence"]["remote_copy"]["count"] == 0
    assert report["evidence"]["tp_sender_transform"]["count"] == 0
    assert report["evidence"]["tp_receiver_permute"]["count"] == 0


def test_benchmark_passes_same_service_window_to_analyzer():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert '--service-log-offset "${service_log_offset}"' in text
    assert '--service-log-offset "${analysis_log_offset}"' in text
    assert "OMNI_FLOW_PD_ANALYSIS_LOG_OFFSET" in text
    assert "OMNI_FLOW_PD_REQUIRE_REMOTE_COPY_EVIDENCE" in text
    assert "transfer_evidence_args=(--require-remote-copy)" in text
    assert '"${OMNI_FLOW_PREFILL_TP}" != "${OMNI_FLOW_DECODE_TP}"' in text
    assert "transfer_evidence_args+=(--require-permute)" in text


def test_log_analyzer_fails_closed_on_transfer_error(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "worker.log").write_text(
        "batch_transfer_sync raised RuntimeError\n",
        encoding="utf-8",
    )
    report = analyze_logs.analyze_logs(tmp_path, resource_config=resource)
    assert report["ok"] is False
    assert report["fatal"]["transfer_failure"]["count"] == 1


def test_ray_cleanup_name_matching_is_run_scoped():
    groups = ("pd_prefill_run7", "pd_decode_run7")
    assert _owned_actor("group_pd_prefill_run7_0_llm", groups)
    assert _owned_actor("mm_actor_pd_decode_run7_0_node0", groups)
    assert _owned_actor("group_pd_prefill_run7_1_0_llm_prefill", groups)
    assert not _owned_actor("group_pd_prefill_other_0_llm", groups)
    assert not _owned_actor("unrelated", groups)


def test_owned_pid_parser_accepts_lists_and_commas():
    assert owned_processes.parse_expected_pids(["1,2", "3", ""]) == {1, 2, 3}


def test_owned_process_marker_survives_ray_style_argv_rewrite():
    marker = "/tmp/ofpd_test_marker_1234"
    environment = dict(os.environ, OMNI_FLOW_PD_RAY_MARKER=marker)
    process = subprocess.Popen(
        ["bash", "-c", 'exec -a "ray::RuntimeEnvAgent" sleep 60'],
        env=environment,
    )
    try:
        deadline = time.monotonic() + 5
        matches = []
        while time.monotonic() < deadline:
            matches = owned_processes.matching_processes(marker)
            if any(item["pid"] == process.pid for item in matches):
                break
            time.sleep(0.05)
        assert any(item["pid"] == process.pid for item in matches)
        assert marker not in owned_processes._cmdline(process.pid)

        report = owned_processes.terminate_owned(
            marker, {process.pid}, grace_s=1.0
        )
        process.wait(timeout=5)
        assert process.pid in report["terminated"]
        assert report["skipped"] == []
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_service_log_gate_does_not_treat_early_entry_as_ready():
    report = service_readiness.inspect_service_log(
        "[entry-deepseek] http listening on 0.0.0.0:8181\n",
        ("llm", "llm_prefill"),
    )
    assert report["fatal"] == []
    assert report["actor_ready"] == {"llm": False, "llm_prefill": False}
    assert report["ready"] is False


def test_service_log_gate_requires_both_roles_and_launcher_completion():
    partial = service_readiness.inspect_service_log(
        "Role 'llm': 1 actor(s) ready\n"
        "Role 'llm_prefill': 1 actor(s) ready\n",
        ("llm", "llm_prefill"),
    )
    assert partial["launch_complete"] is False
    assert partial["ready"] is False

    complete = service_readiness.inspect_service_log(
        "Role 'llm': 1 actor(s) ready\n"
        "Role 'llm_prefill': 1 actor(s) ready\n"
        "Launch complete: 3 roles, 2 monitors\n"
        "Omni-flow is running!\n",
        ("llm", "llm_prefill"),
    )
    assert complete["ready"] is True


def test_service_log_gate_requires_the_declared_replica_count():
    report = service_readiness.inspect_service_log(
        "Role 'llm': 2 actor(s) ready\n"
        "Role 'llm_prefill': 1 actor(s) ready\n"
        "Launch complete: 3 roles, 2 monitors\n"
        "Omni-flow is running!\n",
        {"llm": 2, "llm_prefill": 1},
    )
    assert report["ready"] is True
    assert service_readiness.inspect_service_log(
        "Role 'llm': 1 actor(s) ready\n"
        "Role 'llm_prefill': 1 actor(s) ready\n"
        "Launch complete: 3 roles, 2 monitors\n"
        "Omni-flow is running!\n",
        {"llm": 2, "llm_prefill": 1},
    )["ready"] is False


def test_expected_role_count_parser_is_strict():
    assert service_readiness.parse_expected_roles(
        ["llm=2", "llm_prefill=1"]
    ) == {"llm": 2, "llm_prefill": 1}
    with pytest.raises(ValueError, match="duplicate"):
        service_readiness.parse_expected_roles(["llm", "llm=2"])
    with pytest.raises(ValueError, match="positive"):
        service_readiness.parse_expected_roles(["llm=0"])


def test_service_log_gate_fails_fast_on_ray_actor_creation_error():
    report = service_readiness.inspect_service_log(
        "Exception raised in creation task: The actor died because of an error "
        "raised in its creation task\n",
        ("llm", "llm_prefill"),
    )
    assert report["ready"] is False
    assert report["fatal"][0]["kind"] == "ray_actor_creation_task"


def test_role_status_validation_matches_canonical_route_contract():
    response = {
        "status": "ready",
        "role": "llm",
        "instance_id": "10.0.0.2:1234",
        "boot_id": "boot-1",
        "protocol_version": "v2",
        "capabilities": ["v2"],
    }
    assert service_readiness.validate_role_status(
        "llm", "10.0.0.2:1234", "boot-1", response,
    ) == (True, "ready")
    stale = dict(response, boot_id="boot-old")
    assert service_readiness.validate_role_status(
        "llm", "10.0.0.2:1234", "boot-1", stale,
    )[0] is False
    initializing = dict(response, status="initializing")
    assert service_readiness.validate_role_status(
        "llm", "10.0.0.2:1234", "boot-1", initializing,
    )[0] is False


def test_orchestrator_has_no_broad_cleanup_and_pins_production_defaults():
    text = (HERE / "run_pd.sh").read_text()
    lowered = text.lower()
    for forbidden in (
        "pkill", "killall", "ray stop", "flushall", "flushdb",
        "cleanup_stale", "cli shutdown",
    ):
        assert forbidden not in lowered
    assert "hadoop-friday-llm@33.29.17.149" in text
    assert 'PREFILL_IB="${PREFILL_IB:-mlx5_5}"' in text
    assert 'DECODE_IB="${DECODE_IB:-mlx5_1}"' in text
    assert 'BASE_REDIS_PORT="${REDIS_PORT:-17379}"' in text
    assert 'TOPOLOGY_PORT_STRIDE="${OMNI_FLOW_PD_TOPOLOGY_PORT_STRIDE:-300}"' in text
    assert "p1d1) multiplier=0" in text
    assert "p1d2) multiplier=1" in text
    assert "p2d1) multiplier=2" in text
    assert "RUNTIME_ENV_AGENT_PORT=$((BASE_RUNTIME_ENV_AGENT_PORT + offset))" in text
    assert "MAX_WORKER_PORT=$((BASE_MAX_WORKER_PORT + offset))" in text
    assert 'RUN_TAG="omni_flow_pd_${RUN_ID}_${TOPOLOGY}"' in text
    assert 'OMNI_FLOW_PD_PREFILL_GROUP="pd_prefill_${RUN_ID}_${TOPOLOGY}"' in text
    assert 'OMNI_FLOW_PD_DECODE_GROUP="pd_decode_${RUN_ID}_${TOPOLOGY}"' in text
    assert 'OMNI_FLOW_GP_NAMESPACE="pd2n_${RUN_ID}_${TOPOLOGY}"' in text
    assert "RUNTIME_ENV_AGENT_PORT METRICS_PORT MIN_WORKER_PORT MAX_WORKER_PORT" in text
    assert 'OMNI_FLOW_PD_USE_EXISTING_RAY="${OMNI_FLOW_PD_USE_EXISTING_RAY:-1}"' in text
    assert "--expected-pids" in text
    assert 'SERVICE_READINESS_HELPER="${SCRIPT_DIR}/pd_service_readiness.py"' in text
    assert '--expected-role "llm=${OMNI_FLOW_DECODE_REPLICAS}"' in text
    assert '--expected-role "llm_prefill=${OMNI_FLOW_PREFILL_REPLICAS}"' in text
    assert text.count('--expected-role "llm=${OMNI_FLOW_DECODE_REPLICAS}"') == 3
    assert text.count('--expected-role "llm_prefill=${OMNI_FLOW_PREFILL_REPLICAS}"') == 3
    assert "actor startup failure detected" in text
    assert "socket.create_connection" not in text
    assert 'if [[ -e "${RUN_DIR}" ]]' in text
    assert 'IPC_PATH_GUARD="${SCRIPT_DIR}/pd_ipc_path_guard.py"' in text
    assert 'value="${value:0:48}"' not in text
    assert (
        text.index("  validate_derived_ipc_paths\n")
        < text.index('if [[ -e "${RUN_DIR}" ]]')
        < text.index('mkdir -p "${RUN_DIR}/logs/roles/prefill"')
    )
    assert '--group "${OMNI_FLOW_PD_PREFILL_GROUP}"' in text
    assert '--group "${OMNI_FLOW_PD_DECODE_GROUP}"' in text
    assert '"${IPC_PATH_GUARD}" \\' in text
    assert "chmod 0777 --" in text
    assert '"${RUN_DIR}/logs/roles/decode"' in text
    # ``setsid`` may not have changed the background child's PGID when ``$!``
    # is first observed.  Persisting that transient parent PGID caused real8
    # stop to miss the service, which then recreated the just-killed actors.
    assert '"${launch_pgid}" == "${SERVICE_PID}"' in text
    assert 'live_pgid="$(ps -o pgid= -p "${SERVICE_PID}"' in text
    assert '"${live_pgid}" == "${SERVICE_PID}"' in text
    assert 'if [[ -n "${HEAD_RAY_PIDS:-}" ]]' in text
    assert 'if [[ -n "${DECODE_RAY_PIDS:-}" ]]' in text
    assert 'live_head_pids="$(record_pids "${HEAD_RAY_MARKER}"' in text
    assert 'live_decode_pids="$(record_remote_pids "${DECODE_RAY_MARKER}"' in text
    assert 'HEAD_RAY_PIDS="$(merge_pid_lists' in text
    assert 'DECODE_RAY_PIDS="$(merge_pid_lists' in text
    assert 'wait_ray_ports_released "${RAY_HEAD_IP}" 60' in text
    assert 'wait_ray_ports_released "${DECODE_NODE_IP}" 60' in text
    assert '"skipped":"no run-owned Ray processes"' in text
    assert '"skipped":"Ray/service never started"' in text
    assert "hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12]" in text
    assert 'HEAD_RAY_MARKER="/tmp/ofpd_${marker_digest}_p"' in text
    assert 'DECODE_RAY_MARKER="/tmp/ofpd_${marker_digest}_d"' in text
    # Ray 2.55 rejects --include-dashboard on non-head nodes.  The sole
    # occurrence belongs to start_head_ray; the decode join command omits it.
    assert text.count("--include-dashboard=false") == 1
    # A harness-owned cluster does not exist during the initial static
    # preflight.  Once both labelled nodes join, the orchestrator must rerun
    # preflight in existing-cluster mode so the full-footprint MR probe occurs
    # before either Memory Manager starts.
    assert "run_owned_cluster_runtime_preflight" in text
    assert (
        'local runtime_output="/tmp/${RUN_TAG}_preflight.runtime.json"'
        in text
    )
    assert 'PREFLIGHT_OUTPUT="${runtime_output}"' in text
    assert "for _ in 1 2 3; do" in text
    assert (
        'cp -- "${runtime_output}" "${RUN_DIR}/preflight.runtime.json"'
        in text
    )
    assert 'OMNI_FLOW_PD_USE_EXISTING_RAY=1' in text
    assert 'RUN_STATUS="failed_runtime_preflight"' in text
    assert 'RUN_STATUS="failed_head_start"; write_state\n      stop_run' in text
    assert 'RUN_STATUS="failed_head_ownership"; write_state' in text
    assert text.index("&& ! run_owned_cluster_runtime_preflight") < text.index(
        "if ! launch_service"
    )


def test_shell_syntax():
    completed = subprocess.run(
        ["bash", "-n", str(HERE / "run_pd.sh")],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
