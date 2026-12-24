from __future__ import annotations

import json
import os
from omni_flow.ci.pd import readiness as service_readiness
import shlex
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
import yaml

from omni_flow.examples.deepseek_v2_llm_only import (
    analyze_pd_logs as analyze_logs,
    benchmark_pd as benchmark,
    pd_ipc_path_guard as ipc_path_guard,
    pd_mr_probe as mr_probe,
    pd_owned_processes as owned_processes,
    pd_preflight as preflight,
)
from omni_flow.examples.deepseek_v2_llm_only.pd_ray_owned_cleanup import (
    _owned_actor,
)
from omni_flow.deploy.launch.config import parse_resource_config


@pytest.fixture
def pd_native_endpoint():
    import contextlib
    import signal
    import socket
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from types import SimpleNamespace
    state=SimpleNamespace(seen=[],lock=threading.Lock(),fail_at=None,block_at=None,log=None,
        log_failure_at=None,partial=None,interrupt_at=None,pid=None,peer_closed=threading.Event())
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_POST(self):
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            value=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            sid=value.get('metadata',{}).get('session_id','s0');index=int(sid.removeprefix('s')) if sid.startswith('s') and sid[1:].isdigit() else 0
            with state.lock:state.seen.append(index)
            if index==state.fail_at:
                payload=b'injected owned HTTP failure';self.send_response(503)
                self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload);return
            blocked=index==state.block_at or (state.partial is not None and index==1)
            payload=b'data: {"choices":[{"delta":{"content":"Beijing"}}],"usage":{"completion_tokens":1}}\n\n'
            if not blocked:payload+=b'data: [DONE]\n\n'
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(payload)+(4096 if blocked else 0)));self.end_headers()
            with contextlib.suppress(BrokenPipeError,ConnectionResetError):self.wfile.write(payload);self.wfile.flush()
            if state.partial is not None:
                with state.log.open('a') as stream:
                    if index==0:stream.write(''.join(state.partial))
                    if index==1:stream.write('\n')
            if index==state.log_failure_at:
                with state.log.open('a') as stream:stream.write('[ERROR] [MemoryManager] handle error boom\n')
            if index==state.interrupt_at:os.kill(state.pid,signal.SIGINT)
            if blocked:
                self.connection.settimeout(2)
                try:
                    if self.connection.recv(1)==b'':state.peer_closed.set()
                except ConnectionResetError:state.peer_closed.set()
                self.close_connection=True
    class Server(ThreadingHTTPServer):request_queue_size=128
    server=Server(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/v1/chat/completions',state
    finally:server.shutdown();server.server_close();thread.join(3)


def _run_pd_native(tmp_path,url,count,*,concurrency=1,service_log=None,offset=0):
    args=benchmark.parse_args(['--url',url,'--model','fixture','--requests',str(count),'--concurrency',str(concurrency),
        '--output',str(tmp_path/'benchmark.json'),'--failure-drain-grace','.02','--service-log-poll-interval','.001'])
    args.service_log=service_log;args.service_log_offset=offset
    config=benchmark.BenchmarkConfig(url=url,model='fixture',request_count=count,concurrency=concurrency)
    specs=[benchmark.RequestSpec(i,f's{i}','synthetic_text','x') for i in range(count)]
    return benchmark.run_native_requests(specs,config,args)


HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("usage_mode", ["per_chunk", "terminal_only", "missing"])
def test_pd_token_timing_counts_tokens_not_sse_chunks(usage_mode):
    import base64
    events=[]
    for observed,total in [(10_000_000,2),(30_000_000,6),(50_000_000,10)]:
        value={"choices":[{"delta":{"content":"x"}}]}
        if usage_mode=="per_chunk":value["usage"]={"completion_tokens":total}
        events.append(dict(observed_ns=observed,data_base64=base64.b64encode(json.dumps(value).encode()).decode()))
    if usage_mode!="missing":events.append(dict(observed_ns=60_000_000,data_base64=base64.b64encode(b'{"choices":[],"usage":{"completion_tokens":10}}').decode()))
    events.append(dict(observed_ns=60_000_000,data_base64=base64.b64encode(b'[DONE]').decode()))
    row=dict(status=200,start_ns=0,drained_ns=60_000_000,terminal_ns=60_000_000,error=None,events=events)
    spec=benchmark.RequestSpec(0,"test","synthetic_text","test")
    result=benchmark.evaluate_request(spec,row)
    assert result.ok and result.stream_token_events==3
    assert result.output_tokens_approx==(0 if usage_mode=="missing" else 10)
    assert result.output_tokens_available is (usage_mode!="missing")
    assert result.ttft_ms==pytest.approx(10)
    assert result.inter_chunk_ms==pytest.approx(20)
    assert result.tpot_ms==pytest.approx(5 if usage_mode=="per_chunk" else 0)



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
    assert "--protected-mode yes" in text
    assert '--requirepass "${REDIS_PASSWORD}"' in text
    assert 'REDISCLI_AUTH="${REDIS_PASSWORD}"' in text
    assert '--redis-password "${REDIS_PASSWORD}"' in text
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


def test_pd_ssh_inherits_existing_configuration_without_explicit_known_hosts(monkeypatch):
    captured = []
    monkeypatch.delenv("OMNI_FLOW_PD_SSH_IDENTITY", raising=False)
    monkeypatch.delenv("OMNI_FLOW_PD_SSH_KNOWN_HOSTS", raising=False)
    monkeypatch.setattr(preflight, "_run", lambda command, timeout=20.0: captured.append(command) or "ok")
    assert preflight._ssh("10.238.145.50", "hostname") == "ok"
    assert captured == [["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "10.238.145.50", "hostname"]]
    script = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert "StrictHostKeyChecking=no" not in script
    assert "UserKnownHostsFile=/dev/null" not in script


def test_run_state_preserves_topology_specific_configs_for_later_actions():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    state_keys = text.split("write_state()", 1)[1].split("mv \"${tmp}\"", 1)[0]

    assert "RESOURCE_CONFIG APP_CONFIG GRAPH_CONFIG" in state_keys


def test_remote_ray_start_pins_the_explicit_python_before_create_env():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    remote = text.split("start_decode_ray()", 1)[1].split("REMOTE\n}", 1)[0]

    pin = 'export OMNI_FLOW_PYTHON_BIN="${python_bin}"'
    source_env = 'source "${project_root}/omni_flow/deploy/create_env.sh"'
    resolve_python = 'python_bin="$(command -v -- "${python_bin}" || true)"'
    assert resolve_python in remote
    assert pin in remote
    assert remote.index(resolve_python) < remote.index(pin)
    assert remote.index(pin) < remote.index(source_env)


def test_remote_ci_log_gate_scans_runtime_logs_not_source_snapshots():
    manifest = (
        HERE / "ci" / "ci.yaml"
    ).read_text(encoding="utf-8")
    assert "pd_2node/${OMNI_CI_PD_RUN_ID}/logs" in manifest
    assert "\n        - pd_2node\n" not in manifest


def test_remote_ray_bootstrap_preserves_native_paths_as_literal_arguments(tmp_path):
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    function = text.split("start_decode_ray() {", 1)[1].split("\nREMOTE\n}", 1)[0]
    remote = function.split("<<'REMOTE'\n", 1)[1].split("setsid env", 1)[0]
    project = tmp_path / "shared repo"
    env_file = project / "omni_flow/deploy/create_env.sh"
    env_file.parent.mkdir(parents=True)
    env_file.write_text('export PYTHONPATH="${OMNI_FLOW_V2_NATIVE_PYTHONPATH}"\nexport PYTHON="${OMNI_FLOW_PYTHON_BIN}"\n')
    names = (
        "OMNI_FLOW_DATA_FLOW_VERSION", "OMNI_FLOW_V2_DAEMON",
        "OMNI_FLOW_V2_NATIVE_PYTHONPATH", "OMNI_FLOW_V2_TRANSFER_LIBRARY",
        "LD_LIBRARY_PATH", "CC", "CXX", "NVCC_CCBIN", "CUDA_HOME",
        "CPATH", "TRITON_PTXAS_PATH", "PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE",
        "RAY_AUTH_MODE", "RAY_AUTH_TOKEN_PATH", "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK",
    )
    values = ["v2", "/shared/daemon with spaces", "/shared/native", "/shared/sdk.so",
              "/shared/lib:$(false):" + os.environ.get("LD_LIBRARY_PATH", ""),
              "/shared/compiler bin/gcc", "/shared/compiler bin/g++",
              "/shared/compiler bin/g++", "/usr/local/cuda-12.9",
              "/shared/headers:$(false)", "/usr/local/cuda-12.9/bin/ptxas",
              "/tmp/selected Python build cache $(false)", "1",
              "disabled", "/shared/auth token path $(false)", "0"]
    for name in names:
        assert '${' + name + ':-' in function.split("<<'REMOTE'", 1)[0]
    # Run the actual remote bootstrap up to (but excluding) Ray startup.
    code = "import json,os; print(json.dumps({k:os.environ[k] for k in " + repr(names) + "}))"
    probe = "\n" + shlex.quote(sys.executable) + " -c " + shlex.quote(code) + "\n"
    args = [str(project)] + ["unused"] * 17 + [str(tmp_path / "overlay"), sys.executable] + values
    assert "printf -v remote_command '%q ' env -u BASH_ENV bash -s --" in function
    # Reproduce SSH's extra remote-shell parse; a dollar expression must stay
    # literal and a spaced daemon path must remain a single argument.
    wrapper = 'printf -v remote_command \'%q \' env -u BASH_ENV bash -s -- "$@"; bash -c "$remote_command"'
    result = subprocess.run(["bash", "-c", wrapper, "bootstrap", *args],
                            input=remote + probe, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict(zip(names, values))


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
    # Every topology's exported count is exercised by the parameterized shell
    # contract below; adding a topology must not depend on branch text counts.
    groups = yaml.safe_load((HERE / "resource_pd.yaml").read_text())["resources"]["resource_groups"]
    assert len(groups) == 2
    assert all("offload_metadata_strict" not in group["memory_manager"] for group in groups)
    assert "OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS=3" not in text


def test_strict_configuration_does_not_accept_disabled_or_missing_ack(tmp_path):
    text = (HERE / "resource_pd.yaml").read_text()
    path = tmp_path / "resource.yaml"
    path.write_text(text + "\noffload_metadata_strict: false\n")
    assert not analyze_logs.inspect_strict_config(path, expected_groups=2)["ok"]


def test_pd_log_scan_keeps_unicode_and_multiple_matches(tmp_path):
    (tmp_path / "service.log").write_text(
        "aSSertionError AssertionError\n"
        "completion UNKNOWN\n"
        "COMPletİon UNKNOWN\n",
        encoding="utf-8",
    )
    result = analyze_logs.scan_logs(tmp_path)
    assert result["fatal"]["assertion_error"]["count"] == 2
    assert result["fatal"]["unknown_completion"]["count"] == 2


def test_relocated_benchmark_paths_resolve_from_repository_root():
    repo_root = preflight.REPO_ROOT

    assert preflight.REPO_ROOT == repo_root
    assert benchmark.DEFAULT_IMAGE == (
        repo_root / "omni_flow" / "examples" / "qwen3_vl" / "demo.jpeg"
    )
    assert (repo_root / "omni_flow" / "deploy" / "create_env.sh").is_file()


@pytest.mark.parametrize("script_name", ["start.sh", "start_pd_1node.sh"])
def test_local_launchers_forward_ci_python_to_runtime(script_name):
    text = (HERE / script_name).read_text(encoding="utf-8")

    assert (
        'OMNI_FLOW_PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-${OMNI_CI_PYTHON:-}}"'
        in text
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("p1d1", (1, 1, 1, 1)),
        ("p1d2", (1, 1, 2, 1)),
        ("P2D1", (2, 1, 1, 1)),
        ("ptp1dtp2", (1, 1, 1, 2)),
        ("ptp2dtp1", (1, 2, 1, 1)),
        ("ptp2dtp2", (1, 2, 1, 2)),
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
    assert layout.prefill_gpus == expected[0] * expected[1]
    assert layout.decode_gpus == expected[2] * expected[3]


@pytest.mark.parametrize("name", ("p1d1", "p1d2", "p2d1", "ptp1dtp2", "ptp2dtp1", "ptp2dtp2"))
def test_preflight_accepts_every_supported_topology(name):
    assert preflight._valid_two_node_topology(preflight.topology(name))


def test_preflight_rejects_zero_axes_or_oversubscribed_layouts():
    assert not preflight._valid_two_node_topology(
        preflight.TopologyLayout(1, 0, 1, 1)
    )
    assert not preflight._valid_two_node_topology(
        preflight.TopologyLayout(3, 1, 1, 1)
    )


def test_pd_harness_legacy_service_replicas_remain_tp1():
    for name, replicas in {'p1d1': (1, 1), 'p1d2': (1, 2), 'p2d1': (2, 1)}.items():
        layout = preflight.topology(name)
        assert (layout.prefill_replicas, layout.decode_replicas) == replicas
        assert (layout.prefill_tp, layout.decode_tp) == (1, 1)


def test_pd_harness_uses_repository_as_default_python_overlay():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")

    assert (
        'OMNI_FLOW_PD_PYTHON_OVERLAY="${OMNI_FLOW_PD_PYTHON_OVERLAY:-${PROJECT_ROOT}}"'
        in text
    )
    assert "/tmp/omni_pd_py_overlay_" not in text


def test_invalid_topology_is_rejected():
    with pytest.raises(ValueError, match="unsupported PD topology"):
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
    assert "offload_metadata_strict:" not in text
    assert "disaggregation_ib_device:" not in text
    assert "disaggregation_gid_index: ${PREFILL_MC_GID_INDEX}" in text
    assert "disaggregation_gid_index: ${DECODE_MC_GID_INDEX}" in text
    assert "accelerator: ${OMNI_FLOW_PREFILL_ACCELERATORS}" in text
    assert "accelerator: ${OMNI_FLOW_DECODE_ACCELERATORS}" in text
    assert "replicas: ${OMNI_FLOW_PREFILL_REPLICAS}" in text
    assert "replicas: ${OMNI_FLOW_DECODE_REPLICAS}" in text
    assert text.count("cpu_capacity_gb: ${OMNI_FLOW_PD_TMP_CPU_GB}") == 2
    assert text.count(
        "OMNI_FLOW_TRANSFER_DIAGNOSTICS: "
        "${OMNI_FLOW_TRANSFER_DIAGNOSTICS}"
    ) == 2


@pytest.mark.parametrize("resource_name", ["resource.yaml", "resource_1node.yaml"])
def test_local_resources_use_model_appropriate_offload_sla(resource_name):
    text = (HERE / resource_name).read_text(encoding="utf-8")
    assert "offload_timeout_s:" not in text


def test_p2d1_uses_one_prefill_mm_group_with_two_tp1_replicas(monkeypatch):
    values = {
        "OMNI_FLOW_PD_TMP_CPU_GB": "4",
        "OMNI_FLOW_PREFILL_NODES": "1",
        "OMNI_FLOW_DECODE_NODES": "1",
        "OMNI_FLOW_PREFILL_PLACEMENT": "SPREAD",
        "OMNI_FLOW_DECODE_PLACEMENT": "PACK",
        "OMNI_FLOW_PREFILL_NODE_SELECTOR": "prefill",
        "OMNI_FLOW_DECODE_NODE_SELECTOR": "decode",
        "OMNI_FLOW_PD_DECODE_GROUP": "decode_run",
        "OMNI_FLOW_PD_PREFILL_GROUP": "prefill_run",
        "OMNI_FLOW_DECODE_TP": "2",
        "OMNI_FLOW_DECODE_REPLICAS": "1",
        "OMNI_FLOW_PREFILL_TP": "1",
        "OMNI_FLOW_PREFILL_REPLICAS": "2",
        "OMNI_FLOW_PREFILL_ACCELERATORS": "1",
        "OMNI_FLOW_DECODE_ACCELERATORS": "2",
        "OMNI_FLOW_GP_NAMESPACE": "namespace_run",
        "OMNI_FLOW_MODEL_ROOT": "/models/deepseek",
        "DECODE_IB": "mlx5_1",
        "DECODE_MC_GID_INDEX": "11",
        "PREFILL_IB": "mlx5_5",
        "PREFILL_MC_GID_INDEX": "7",
        "OMNI_FLOW_WATERMARK_ENABLED": "true",
        "OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK": "8",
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
            {"pid": 42, "command": "/usr/bin/omni-data-flow-v2 service.json"},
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
        b"/usr/bin/omni-data-flow-v2\0service.json\0"
    )
    other = tmp_path / "101"
    other.mkdir()
    (other / "cmdline").write_bytes(
        b"/usr/bin/omni-data-flow-v2\0service.json\0"
    )
    unrelated = tmp_path / "102"
    unrelated.mkdir()
    (unrelated / "cmdline").write_bytes(b"python\0worker.py\0")
    assert mr_probe.find_running_memory_managers(
        tmp_path, self_pid=100,
    ) == [{
        "pid": 101,
        "command": "/usr/bin/omni-data-flow-v2 service.json",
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
    assert "kv_allocation_timeout" not in text


def test_deepseek_pd_exposes_watermark_batch_limit():
    resource = (HERE / "resource_pd.yaml").read_text()
    launcher = (HERE / "run_pd.sh").read_text()
    assert resource.count(
        "watermark_max_slots_per_task: "
        "${OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK}"
    ) == 2
    assert (
        'OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK="'
        '${OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK:-8}"'
    ) in launcher
    assert "export OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK" in launcher


def test_deepseek_graph_has_pd_barriers_and_late_kv_boundary_handoff():
    graph_path = HERE / "graph_pd_simple.py"
    text = graph_path.read_text()
    assert text.count("needs_kv_pool_barrier=True") == 2
    assert '"kv_prefix_len": "decode_kv_prefix_len"' in text
    assert '"decode_kv_prefix_len": "kv_prefix_len"' in text
    assert 'GlobalParameters(equivalent="kv_cache")' in text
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


def test_local_1p1d_profile_reuses_exact_local_prompt_for_every_request():
    from omni_flow.examples.deepseek_v2_llm_only.benchmark_client import (
        FULL_PROMPT,
    )

    config = benchmark.BenchmarkConfig(
        request_count=9,
        synthetic_repetitions=128,
        workload_profile="local_1p1d",
        max_new_tokens=128,
    )
    specs = benchmark.make_request_specs(config)

    assert len(specs) == 9
    assert not any(spec.is_real for spec in specs)
    assert [spec.prompt for spec in specs] == [
        benchmark.aligned_request_prompt(FULL_PROMPT, index)
        for index in range(9)
    ]
    assert all(spec.kind == "synthetic_text" for spec in specs)


def test_run_script_exposes_explicit_workload_profile():
    text = (HERE / "run_pd.sh").read_text(encoding="utf-8")
    assert '--workload-profile "${OMNI_FLOW_PD_WORKLOAD_PROFILE:-stress}"' in text
    assert '--request-index-offset "${OMNI_FLOW_PD_REQUEST_INDEX_OFFSET:-0}"' in text


def test_local_1p1d_profile_is_documented_as_performance_only():
    text = (HERE / "benchmark_pd.py").read_text(encoding="utf-8")
    assert 'config.workload_profile == "stress" else True' in text


def test_local_and_remote_pd_performance_workloads_are_aligned():
    manifest = yaml.safe_load((HERE / "ci" / "ci.yaml").read_text())
    assert manifest["execution"]["max_parallel_runs"] == 1
    suites = {suite["id"]: suite for suite in manifest["suites"]}
    local = next(
        workload for workload in suites["local_pd_concurrency"]["runs"]
        if workload["id"] == "pd_load"
    )["command"]
    remote = next(
        workload for workload in suites["remote_pd_p1d1"]["runs"]
        if workload["id"] == "pd_stress"
    )["command"]

    assert "--unique-request-suffix" in local
    assert 'DEEPSEEK_CI_PERF_REQUESTS:-512' in local
    assert 'DEEPSEEK_CI_PERF_CONCURRENCY:-8' in local
    assert 'DEEPSEEK_CI_PERF_MAX_NEW_TOKENS:-128' in local
    assert 'DEEPSEEK_CI_PERF_REQUESTS:-512' in remote
    assert 'DEEPSEEK_CI_PERF_CONCURRENCY:-8' in remote
    assert 'DEEPSEEK_CI_PERF_MAX_NEW_TOKENS:-128' in remote
    assert 'DEEPSEEK_CI_PERF_PREWARMUP:-8' in remote
    assert 'DEEPSEEK_CI_PERF_WARMUP:-5' in remote
    assert 'DEEPSEEK_CI_PERF_TIMEOUT:-600' in remote
    assert "OMNI_FLOW_PD_WORKLOAD_PROFILE=local_1p1d" in remote


def test_deepseek_correctness_probe_is_tolerant_but_not_vacuous():
    assert benchmark.validate_deepseek_answer("北京。") == (True, "北京。")
    assert benchmark.validate_deepseek_answer("上海")[0] is False


def test_fail_fast_claiming_stops_before_unclaimed_tail(tmp_path,pd_native_endpoint):
    url,state=pd_native_endpoint;state.fail_at=2
    outcome,native=_run_pd_native(tmp_path,url,10)
    assert outcome.claimed_count==3 and [item.index for item in outcome.results]==[0,1,2]
    assert outcome.first_failure_index==2 and not native['passed']
    assert state.seen==[0,1,2] and native['not_started_request_count']==7



def test_concurrent_claims_are_unique(tmp_path,pd_native_endpoint):
    url,state=pd_native_endpoint
    outcome,native=_run_pd_native(tmp_path,url,100,concurrency=16)
    assert native['passed'] and outcome.claimed_count==100
    assert sorted(state.seen)==list(range(100))
    assert len(set(state.seen))==100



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


def test_service_log_gate_is_offset_scoped_and_waits_for_complete_line(tmp_path,pd_native_endpoint):
    url,state=pd_native_endpoint
    log=tmp_path/'service.log';old="2026-08-16 [ERROR] old startup error\n"
    ignored="2026-08-16 [INFO] module - ERROR kv_cache None not find [1]\n"
    partial="2026-08-16 [ERROR] module - current failure"
    log.write_text(old);state.log=log;state.partial=(ignored,partial)
    outcome,native=_run_pd_native(tmp_path,url,10,service_log=log,offset=len(old.encode()))
    assert state.seen==[0,1] and [row.ok for row in outcome.results]==[True,False]
    assert outcome.external_failure['kind']=='service_error_level'
    assert outcome.external_failure['byte_offset']==len((old+ignored).encode())
    assert not native['passed'] and outcome.stop_source=='service_log'
    assert state.peer_closed.wait(1) and outcome.inflight_indexes==()



def test_external_log_failure_bounds_drain_and_preserves_completed_results(tmp_path,pd_native_endpoint):
    url,state=pd_native_endpoint;state.log=tmp_path/'service.log';state.log.write_text('')
    state.block_at=1;state.log_failure_at=1
    started=time.monotonic();outcome,native=_run_pd_native(tmp_path,url,10,service_log=state.log)
    assert time.monotonic()-started<2
    assert outcome.claimed_count==2 and [row.index for row in outcome.results]==[0,1]
    assert outcome.results[0].ok and not outcome.results[1].ok
    assert outcome.stop_source=='service_log' and outcome.external_failure['kind']=='memory_manager_handle_error'
    assert outcome.drain_timed_out and outcome.inflight_indexes==()
    assert state.peer_closed.wait(1) and not native['passed']



def test_keyboard_interrupt_uses_same_bounded_snapshot_path(tmp_path,pd_native_endpoint,monkeypatch):
    import signal
    from omni_flow.utils.client import batch as native_client
    url,state=pd_native_endpoint;state.block_at=1;state.interrupt_at=1
    original=native_client.subprocess.Popen
    def launch(*args,**kwargs):
        process=original(*args,**kwargs);state.pid=process.pid;return process
    monkeypatch.setattr(native_client.subprocess,'Popen',launch)
    outcome,native=_run_pd_native(tmp_path,url,4)
    assert outcome.interrupted and native['interrupted'] and not native['passed']
    assert outcome.stop_source=='keyboard_interrupt' and outcome.claimed_count==2
    assert [row.index for row in outcome.results]==[0,1] and outcome.results[0].ok and not outcome.results[1].ok
    assert outcome.inflight_indexes==() and state.peer_closed.wait(1)



def test_main_persists_failure_artifacts_after_native_stream_drain(tmp_path,pd_native_endpoint):
    url,state=pd_native_endpoint;state.log=tmp_path/'service.log';state.log.write_text('')
    state.block_at=0;state.log_failure_at=0
    output=tmp_path/'benchmark.json';diagnostic=tmp_path/'failure.json'
    rc=benchmark.main(['--url',url,'--model','fixture','--requests','3','--concurrency','1',
        '--synthetic-repetitions','1','--service-log',str(state.log),'--service-log-offset','0',
        '--failure-drain-grace','.02','--service-log-poll-interval','.001',
        '--failure-diagnostic-output',str(diagnostic),'--output',str(output)])
    assert rc==1 and state.peer_closed.wait(1)
    artifact=json.loads(output.read_text());checkpoint=json.loads(diagnostic.read_text())
    assert artifact['summary']['stop_source']=='service_log' and artifact['summary']['drain_timed_out']
    assert artifact['failure_gate']['diagnostic_capture_boundary']=='after-native-io-drain'
    assert artifact['summary']['inflight_indexes']==[] and len(artifact['results'])==1
    assert not artifact['results'][0]['ok'] and artifact['native']['passed'] is False
    assert checkpoint['stop_source']=='service_log' and checkpoint['external_failure']['kind']=='memory_manager_handle_error'
    assert checkpoint['inflight_indexes']==[] and len(checkpoint['completed_results'])==1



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


def test_log_analyzer_does_not_accept_planning_as_physical_remote_copy(tmp_path):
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
    assert report["ok"] is False
    assert report["evidence"]["remote_copy"]["count"] > 0
    assert report["evidence"]["physical_remote_copy"]["count"] == 0
    assert report["evidence"]["tp_sender_transform"]["count"] > 0

    with (tmp_path / "service.log").open("a", encoding="utf-8") as stream:
        stream.write(_transfer_diag())
    completed = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        require_remote_copy=True,
        require_permute=True,
    )
    assert completed["ok"] is True
    assert completed["evidence"]["physical_remote_copy"]["count"] == 1


def test_log_analyzer_counts_native_rpc_and_preload_without_claiming_copy(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "service.log").write_text(
        "[detail.mm.rpc] method=transfer operation=submit_preload queue_ms=0.01\n",
        encoding="utf-8",
    )
    report = analyze_logs.analyze_logs(
        tmp_path, resource_config=resource, require_remote_copy=True,
    )
    assert report["evidence"]["mm_rpc"]["count"] == 1
    assert report["evidence"]["upload"]["count"] == 1
    assert report["evidence"]["physical_remote_copy"]["count"] == 0
    assert report["ok"] is False


def _transfer_diag(**overrides):
    record = {
        "event": "omni_flow.transfer_batch",
        "operation": "remote_copy_to",
        "status": "success",
        "placement": "exact",
        "pages": 2,
        "bytes": 4096,
        "sender_permute_ms": 0.0,
        "receiver_permute_ms": 0.0,
    }
    record.update(overrides)
    return "[TRANSFER-DIAG] " + json.dumps(record, sort_keys=True) + "\n"


def test_strict_remote_integrity_requires_verified_bytes_and_reference_layout(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    log = tmp_path / "service.log"
    physical = _transfer_diag(placement="receiver_permute", integrity="blake3")
    verified = ('[TRANSFER-DIAG] {"event":"omni_flow.remote_integrity",'
                '"algorithm":"blake3","status":"success","spans":2,"bytes":4096}\n')
    layout = ('[TRANSFER-DIAG] {"event":"omni_flow.layout_integrity",'
              '"status":"success","pages":2}\n')

    def accepted(contents):
        log.write_text(contents, encoding="utf-8")
        return analyze_logs.analyze_logs(
            tmp_path, resource_config=resource, require_remote_integrity=True)["ok"]

    assert not accepted(physical)
    assert not accepted(physical + verified)
    assert not accepted(physical + layout + verified.replace('"spans":2', '"spans":true'))
    assert not accepted(physical + verified + layout + _transfer_diag())
    assert accepted(physical + verified + layout)
    assert not accepted(physical + verified + layout + "[ERROR] remote transfer integrity mismatch at source span 1\n")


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


def test_log_analyzer_rejects_failed_or_zero_extent_transfer_records(tmp_path):
    resource = tmp_path / "resource.yaml"
    _strict_resource(resource)
    (tmp_path / "service.log").write_text(
        _transfer_diag(status="failed", placement="receiver_permute")
        + _transfer_diag(pages=0, placement="sender_permute")
        + _transfer_diag(bytes=0)
        + "[TRANSFER-DIAG] not-json remote_copy_to success\n",
        encoding="utf-8",
    )
    report = analyze_logs.analyze_logs(
        tmp_path,
        resource_config=resource,
        require_remote_copy=True,
        require_permute=True,
    )
    assert report["ok"] is False
    assert report["evidence"]["remote_copy"]["count"] == 0
    assert report["evidence"]["physical_remote_copy"]["count"] == 0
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
    assert "transfer_evidence_args=(--require-remote-copy --require-layout-transfer" in text
    assert '--source-ranks "$((OMNI_FLOW_PREFILL_PP * OMNI_FLOW_PREFILL_TP * OMNI_FLOW_PREFILL_REPLICAS))"' in text
    assert "${LAYOUT_EVIDENCE_HELPER}" in text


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
        check = ["check", "--expected-pids", str(process.pid), "--marker"]
        assert owned_processes.main([*check, marker]) == 0
        assert owned_processes.main([*check, marker + "-other"]) == 1

        report = owned_processes.terminate_owned(
            marker, {process.pid}, grace_s=1.0
        )
        process.wait(timeout=5)
        assert process.pid in report["terminated"]
        assert report["skipped"] == []
        assert owned_processes.main([*check, marker]) == 1
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_ci_readiness_checks_the_owned_live_entry_without_runtime_bootstrap(tmp_path):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class HealthHandler(BaseHTTPRequestHandler):
        status = 200

        def do_GET(self):
            self.send_response(self.status if self.path == "/health" else 404)
            self.end_headers()

    env = {
        "PATH": os.defpath,
        "OMNI_FLOW_PD_RUN_ROOT": str(tmp_path),
        "OMNI_FLOW_PD_PYTHON_BIN": str(tmp_path / "missing-python"),
    }
    harness = Path(__file__).with_name("run_pd.sh")
    owner = subprocess.Popen(["sleep", "120"], env={**env, "OMNI_FLOW_PD_SERVICE_MARKER": "test-owner-service"})
    with HTTPServer(("127.0.0.1", 0), HealthHandler) as entry:
        worker = threading.Thread(target=entry.serve_forever, daemon=True)
        worker.start()
        try:
            state = {
                "RUN_ID": "receipt", "RUN_STATUS": "running", "TOPOLOGY": "p1d2",
                "RUN_TAG": "test-owner", "SERVICE_PID": owner.pid,
                "ENTRY_HOST": "127.0.0.1", "ENTRY_PORT": entry.server_port,
            }

            def ready(topology="p1d2", run="receipt"):
                (tmp_path / "active.env").write_text("".join(
                    f"{k}={shlex.quote(str(v))}\n" for k, v in state.items()
                ))
                return subprocess.run(["bash", str(harness), "ready", topology, run], env=env,
                                      capture_output=True, text=True, timeout=15)

            assert ready().stdout.strip() == "run=receipt status=running topology=p1d2"
            assert ready(run="other").returncode == 1
            assert ready(topology="p2d1").returncode == 1
            state["RUN_TAG"] = "different-owner"
            assert ready().returncode == 1
            state["RUN_TAG"] = "test-owner"
            HealthHandler.status = 302
            assert ready().returncode == 1
            HealthHandler.status = 200
            state["RUN_STATUS"] = "stopping"
            assert ready().returncode == 1
        finally:
            entry.shutdown()
            worker.join()
            owner.terminate()
            owner.wait(timeout=5)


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


def test_role_status_probe_supplies_native_rpc_timeout(monkeypatch):
    import zmq

    sent = []

    class Socket:
        def setsockopt(self, *_args):
            pass

        def connect(self, _address):
            pass

        def send_multipart(self, parts):
            sent.append(json.loads(parts[-1]))

        def recv_multipart(self):
            return [b"", b'{"status":"ready"}']

        def close(self, **_kwargs):
            pass

    class Context:
        def socket(self, _kind):
            return socket

        def term(self):
            pass

    class Poller:
        def register(self, *_args):
            pass

        def poll(self, timeout):
            assert timeout == 2500
            return [(socket, zmq.POLLIN)]

    socket = Socket()
    monkeypatch.setattr(zmq, "Context", Context)
    monkeypatch.setattr(zmq, "Poller", Poller)
    assert service_readiness._query_zmq_status("127.0.0.1", 1234, 2.5) == {"status": "ready"}
    assert sent[0]["__timeout_ms__"] == 2500.0


def test_orchestrator_has_no_broad_cleanup_and_pins_production_defaults():
    text = (HERE / "run_pd.sh").read_text()
    lowered = text.lower()
    for forbidden in (
        "pkill", "killall", "ray stop", "flushall", "flushdb",
        "cleanup_stale", "cli shutdown",
    ):
        assert forbidden not in lowered
    assert "hadoop-friday-llm@33.29.17.149" in text
    assert 'PREFILL_IB="auto"' in text
    assert 'DECODE_IB="auto"' in text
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
    assert 'SERVICE_READINESS_HELPER="${PD_CI_DIR}/readiness.py"' in text
    assert '--expected-role "llm=$((OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES))"' in text
    assert '--expected-role "llm_prefill=$((OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES))"' in text
    assert text.count('--expected-role "llm=$((OMNI_FLOW_DECODE_REPLICAS * OMNI_FLOW_DECODE_NODES))"') == 3
    assert text.count('--expected-role "llm_prefill=$((OMNI_FLOW_PREFILL_REPLICAS * OMNI_FLOW_PREFILL_NODES))"') == 3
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


def test_full_footprint_probe_uses_rust_registration_and_preserves_cleanup(tmp_path, monkeypatch):
    invoked = []
    def native_probe(host, device, capacity, chunk):
        invoked.append((host, device, capacity, chunk))
        return dict(success=True, registered_bytes=capacity, registered_chunks=capacity // chunk,
                    allocated_chunks=capacity // chunk, registration_ms=[1.0] * (capacity // chunk),
                    cleanup=dict(engine_closed=True, pool_cleaned=True))
    monkeypatch.setattr(mr_probe, "_run_native_probe", native_probe)
    result = mr_probe.run_full_footprint_probe(
        role="decode", hostname="127.0.0.1", ib_device="mlx5_0",
        capacity_bytes=8192, chunk_bytes=4096, margin_bytes=0,
        probe_dir=tmp_path / f"{mr_probe.PROBE_DIR_PREFIX}native", shm_root=tmp_path,
        available_bytes_fn=lambda root: 65536, find_mm_fn=lambda *args, **kwargs: [])
    assert invoked == [("127.0.0.1", "mlx5_0", 8192, 4096)]
    assert result["success"]
    assert all(result["cleanup"][field] for field in
               ("engine_closed", "pool_cleaned", "probe_dir_removed"))


@pytest.mark.parametrize("name", preflight.SUPPORTED_TOPOLOGIES)
def test_shell_topology_matches_preflight_resource_layout(name, monkeypatch):
    import subprocess
    monkeypatch.setenv("PYTHON", sys.executable)
    text = (HERE / "run_pd.sh").read_text()
    body = text.split("set_topology() {", 1)[1].split("\n}\n", 1)[0]
    result = subprocess.run(["bash", "-c", "set_topology() {" + body +
        '\n}\nset_topology "$1"\nprintf "%s %s %s %s %s %s %s" "$OMNI_FLOW_PREFILL_REPLICAS" "$OMNI_FLOW_PREFILL_TP" "$OMNI_FLOW_DECODE_REPLICAS" "$OMNI_FLOW_DECODE_TP" "$OMNI_FLOW_PD_EXPECTED_STRICT_GROUPS" "$OMNI_FLOW_PREFILL_PAGE_SIZE" "$OMNI_FLOW_DECODE_PAGE_SIZE"',
        "test-topology", name], check=True, capture_output=True, text=True)
    layout = preflight.topology(name)
    assert tuple(map(int, result.stdout.split())) == (layout.prefill_replicas,
        layout.prefill_tp, layout.decode_replicas, layout.decode_tp,
        len([group for group in yaml.safe_load((HERE/'resource_pd.yaml').read_text())
             ['resources']['resource_groups'] if group.get('memory_manager') is not None]),
        128 // layout.decode_cp, 128 // layout.decode_cp)


def test_native_transfer_preflight_hashes_actual_library(tmp_path, monkeypatch):
    import hashlib
    library = tmp_path / 'libtransfer_engine.so'
    library.write_bytes(b'first-native-build')
    monkeypatch.setenv('OMNI_FLOW_V2_TRANSFER_LIBRARY', str(library))
    assert preflight._native_transfer_identity() == hashlib.sha256(library.read_bytes()).hexdigest()
    previous = preflight._native_transfer_identity()
    library.write_bytes(b'different-native-build')
    assert preflight._native_transfer_identity() != previous
    library.unlink()
    with pytest.raises(FileNotFoundError):
        preflight._native_transfer_identity()


def test_native_transfer_preflight_rejects_different_builds():
    local = {name: '1.0.0' for name in preflight.PACKAGE_NAMES}
    local['redis'] = '6.0.0'
    remote = dict(local, **{'native-transfer-sha256': 'different'})
    ok, detail = preflight._package_versions_compatible(local, remote)
    assert not ok
    assert 'native-transfer-sha256' in detail['strict_mismatches']


@pytest.mark.parametrize("ready_markers", ["", "Role 'llm': 1 actor(s) ready\nLaunch complete: 1 roles\nOmni-flow is running!\n"])
def test_service_log_gate_rejects_scheduler_child_failure(ready_markers):
    report = service_readiness.inspect_service_log(
        ready_markers + "\x1b[36m(LlmBackend pid=3073463)\x1b[0m "
        "[2026-10-18 00:05:21 TP1] Scheduler hit an exception: Traceback (most recent call last):\n"
        "RuntimeError: The memory capacity is unbalanced.\n",
        {"llm": 1},
    )
    assert report["ready"] is False
    assert [row["kind"] for row in report["fatal"]] == ["engine_scheduler_failure"]


def test_service_log_gate_rejects_engine_argparse_exit():
    report = service_readiness.inspect_service_log(
        "\x1b[36m(LlmBackend pid=3303520)\x1b[0m sglang serve: error: "
        "argument --cp-strategy: invalid choice: 'null' (choose from 'zigzag', 'interleave')\n",
        {'llm': 1, 'llm_prefill': 1},
    )
    assert report['ready'] is False
    assert [row['kind'] for row in report['fatal']] == ['engine_argument_error']


def test_python_overlay_matches_canonical_directory_not_sibling_prefix(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    assert preflight._contains_python_overlay([str(root)], str(root / ".." / "source"))
    assert preflight._contains_python_overlay([str(alias / "sglang")], str(root))
    assert not preflight._contains_python_overlay([str(tmp_path / "source-other")], str(root))
    assert not preflight._contains_python_overlay([""], str(root))


def test_main_preserves_native_timing_contract_through_warmup_merge(tmp_path, pd_native_endpoint):
    from omni_flow.ci.benchmark.warmup_merge import merge
    from omni_flow.ci.client_report import _validate_measured_client_report
    from omni_flow.utils.client.batch import TIMING_IDENTITY

    url, _ = pd_native_endpoint
    warmup_output = tmp_path / "warmup.json"
    measured_output = tmp_path / "benchmark.json"
    assert benchmark.main([
        "--url", url, "--model", "fixture", "--requests", "2", "--concurrency", "1",
        "--workload-profile", "local_1p1d", "--output", str(warmup_output),
    ]) == 0
    assert benchmark.main([
        "--url", url, "--model", "fixture", "--requests", "2", "--concurrency", "1",
        "--workload-profile", "local_1p1d", "--output", str(measured_output),
    ]) == 0
    warmup_report = json.loads(warmup_output.read_text())
    measured_report = json.loads(measured_output.read_text())
    merged = merge(warmup_report, measured_report, success_path="summary.success_count",
                   failure_path="summary.failure_count", minimum_successes=2)
    assert merged["timing_identity"] == measured_report["native"]["timing_identity"] == TIMING_IDENTITY
    assert merged["timing_boundaries"] == measured_report["native"]["timing_boundaries"]
    assert _validate_measured_client_report(merged["native_client"]) == 2
    assert merged["native_client"]["warmup"] == 2
    assert merged["native_client"]["warmup_success_count"] == 2
