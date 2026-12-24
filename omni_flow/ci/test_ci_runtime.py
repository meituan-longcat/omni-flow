from __future__ import annotations

import json
from pathlib import Path
import shlex
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import (
    CommandExecutionError,
    CommandResult,
    Executor,
    NodeBinding,
    render_node_variables,
)
from omni_flow.ci.lifecycle import DeploymentLifecycle
from omni_flow.ci.manifest import Manifest, load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.protocol import (
    NDJSONClient,
    NDJSONResponse,
    ProtocolError,
    StreamFrame,
    canonical_text,
    output_tokens,
    validate_command_stdout,
    write_response_artifacts,
)
from omni_flow.ci.runner import SuiteRunner
from omni_flow.ci.owned_shm import OwnedSharedMemory


@pytest.mark.parametrize('returncode,timed_out', [(2, False), (0, True)])
def test_failed_command_retains_process_error_before_missing_performance_report(tmp_path, returncode, timed_out):
    from types import SimpleNamespace
    context = RunContext('failure-order', tmp_path, 'model', 'default', 'perf')
    runner = object.__new__(SuiteRunner)
    runner.store = ArtifactStore(context)
    case_dir = runner.store.case_dir('suite', 'request', 1)
    # Any artifact/protocol validation here would mask the command's real
    # error; the failed process cannot certify either contract.
    class UnproducedArtifacts:
        def __getattr__(self, name):
            raise AssertionError('failed command reached artifact validation')
    instance = SimpleNamespace(assertions=UnproducedArtifacts(), performance=UnproducedArtifacts())
    result = CommandResult('benchmark', 'service', returncode, 0, 20,
                           'strict configuration gate failed', '', timed_out=timed_out)
    with pytest.raises(CommandExecutionError) as caught:
        runner._write_command_artifacts(instance, case_dir, result)
    assert caught.value.result is result
    assert 'strict configuration gate failed' in str(caught.value)
    assert (case_dir/'logs/stdout.txt').read_text() == result.stdout
    assert (case_dir/'logs/stderr.txt').read_text() == result.stderr
    assert not (case_dir/'metrics/performance.json').exists()


class RecordingExecutor(Executor):
    def __init__(self, fail_command: str | None = None):
        self.commands = []
        self.fail_command = fail_command

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        self.commands.append((node.id, command, background, dict(env or {})))
        failed = command == self.fail_command
        return CommandResult(
            command, node.id, 1 if failed else 0, 0, 1, "", "failed" if failed else ""
        )


def _manifest() -> Manifest:
    return Manifest.model_validate(
        {
            "name": "model",
            "deployments": {
                "distributed": {
                    "strategy": "distributed",
                    "nodes": [
                        {
                            "id": "head",
                            "start": "start-head",
                            "stop": "stop-head",
                            "ready": "ready-head",
                        },
                        {
                            "id": "worker",
                            "depends_on": ["head"],
                            "start": "join-${nodes.head.ip}",
                            "stop": "stop-worker",
                        },
                    ],
                }
            },
            "suites": [
                {
                    "id": "suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "distributed",
                    "runs": [{"id": "run", "command": "test"}],
                }
            ],
        }
    )


def _context(tmp_path):
    return RunContext("run-1", tmp_path, "model", "default", "smoke")


def test_owned_shm_scopes_media_store_to_the_same_run(tmp_path):
    owned = OwnedSharedMemory(ArtifactStore(_context(tmp_path)), parent=tmp_path)
    owned.start()
    try:
        assert owned.environment == {
            "OMNI_FLOW_SHM_PREFIX": str(owned.path),
            "OMNI_FLOW_MEDIA_ROOT": str(owned.path / "media"),
        }
    finally:
        owned.stop()


def test_render_node_variables():
    inventory = {"head": NodeBinding("head", "10.0.0.1")}
    assert render_node_variables("join ${nodes.head.ip}", inventory) == "join 10.0.0.1"
    with pytest.raises(KeyError, match="unknown node"):
        render_node_variables("${nodes.missing.ip}", inventory)


def test_lifecycle_starts_in_order_and_stops_in_reverse(tmp_path):
    plan = build_execution_plan(_manifest(), "smoke").suites[0]
    executor = RecordingExecutor()
    inventory = {
        "head": NodeBinding("head", "10.0.0.1"),
        "worker": NodeBinding("worker", "10.0.0.2"),
    }
    lifecycle = DeploymentLifecycle(
        plan, executor, inventory, ArtifactStore(_context(tmp_path))
    )
    lifecycle.start()
    lifecycle.stop()
    commands = [(node, command) for node, command, _, _ in executor.commands]
    assert commands == [
        ("head", "start-head"),
        ("head", "ready-head"),
        ("worker", "join-10.0.0.1"),
        ("worker", "stop-worker"),
        ("head", "stop-head"),
    ]


def test_lifecycle_rolls_back_started_nodes(tmp_path):
    plan = build_execution_plan(_manifest(), "smoke").suites[0]
    executor = RecordingExecutor(fail_command="join-10.0.0.1")
    inventory = {
        "head": NodeBinding("head", "10.0.0.1"),
        "worker": NodeBinding("worker", "10.0.0.2"),
    }
    lifecycle = DeploymentLifecycle(
        plan, executor, inventory, ArtifactStore(_context(tmp_path))
    )
    with pytest.raises(RuntimeError, match="start failed"):
        lifecycle.start()
    assert ("head", "stop-head") in [
        (node, command) for node, command, _, _ in executor.commands
    ]


def test_lifecycle_records_and_terminates_same_wave_success_when_sibling_raises(
    tmp_path,
):
    manifest = Manifest.model_validate(
        {
            "name": "same-wave-rollback",
            "deployments": {
                "local": {
                    "nodes": [
                        {
                            "id": "good",
                            "start": "start-good",
                            "stop": "stop-good",
                            "background": True,
                        },
                        {
                            "id": "bad",
                            "start": "start-bad",
                            "stop": "stop-bad",
                            "background": True,
                        },
                    ]
                }
            },
            "suites": [
                {
                    "id": "suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [{"id": "run", "command": "true"}],
                }
            ],
        }
    )
    plan = build_execution_plan(manifest, "smoke").suites[0]

    class SameWaveExecutor(Executor):
        def __init__(self):
            self.terminated: list[str] = []

        def run(
            self,
            command,
            *,
            node,
            env=None,
            cwd=None,
            timeout_s=None,
            background=False,
        ):
            if command == "start-bad":
                raise OSError("spawn exploded")
            if command == "stop-good":
                # A stop-command exception must not prevent exact termination
                # of this node or cleanup of later nodes.
                raise OSError("stop exploded")
            stdout = ""
            if command == "start-good":
                stdout = json.dumps(
                    {
                        "node_id": "good",
                        "pid": 4242,
                        "run_id": "run-1",
                    }
                )
            return CommandResult(command, node.id, 0, 0, 1, stdout, "")

        def terminate_background(self, *, node, ownership, grace_s=5.0, signal_name="TERM"):
            self.terminated.append(node.id)
            return CommandResult("terminate", node.id, 0, 0, 1, "", "")

    executor = SameWaveExecutor()
    lifecycle = DeploymentLifecycle(
        plan,
        executor,
        {
            "good": NodeBinding("good", "localhost"),
            "bad": NodeBinding("bad", "localhost"),
        },
        ArtifactStore(_context(tmp_path)),
    )

    with pytest.raises(RuntimeError, match="start execution raised.*spawn exploded"):
        lifecycle.start()

    assert executor.terminated == ["good"]
    assert lifecycle.state.status == "failed"
    assert lifecycle.state.started_nodes == []
    assert lifecycle.state.background_processes == {}


def _unused_local_port() -> int:
    with socket.socket() as stream:
        stream.bind(("127.0.0.1", 0))
        return stream.getsockname()[1]


def test_runner_waits_for_detached_fake_service_port_release(tmp_path):
    """A launcher can stop before its detached child releases the endpoint."""

    port = _unused_local_port()
    listener = tmp_path / "fake_port_service.py"
    listener.write_text(
        """import os
import socket
import sys
import time

port = int(sys.argv[1])
launcher_pid = int(sys.argv[2])
with socket.socket() as listener:
    listener.bind(("127.0.0.1", port))
    listener.listen()
    while os.path.exists(f"/proc/{launcher_pid}"):
        time.sleep(0.02)
    time.sleep(0.6)
""",
        encoding="utf-8",
    )
    python = shlex.quote(sys.executable)
    script = shlex.quote(str(listener))
    manifest = Manifest.model_validate(
        {
            "name": "delayed-port-release",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "cleanup_timeout_s": 3,
                    "nodes": [
                        {
                            "id": "service",
                            "service_ports": [port],
                            "start": f"env -u OMNI_CI_BACKGROUND_OWNER setsid {python} {script} {port} $$ & wait",
                            "stop": "true",
                            "ready": (
                                f"{python} -c "
                                + shlex.quote(
                                    "import socket; "
                                    f"socket.create_connection(('127.0.0.1', {port}), 1).close()"
                                )
                            ),
                            "background": True,
                        }
                    ],
                }
            },
            "suites": [
                {
                    "id": "fake",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "once",
                    "runs": [{"id": "request", "command": "true"}],
                }
            ],
        }
    )
    context = RunContext(
        "delayed-port-release",
        tmp_path / "artifacts",
        manifest.name,
        "local",
        "smoke",
    )

    summary = SuiteRunner(manifest, context).run("smoke")

    release = summary["cleanup"]["port_release"]
    assert summary["verdict"] == "passed"
    assert "git_sha" not in summary
    assert summary["cleanup"]["passed"] is True
    assert release["status"] == "released"
    assert release["ports"] == [port]
    assert release["duration_ms"] >= 300
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def test_runner_fails_cleanup_when_declared_local_port_stays_occupied(tmp_path):
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    port = held.getsockname()[1]
    held.listen()
    try:
        manifest = Manifest.model_validate(
            {
                "name": "stuck-port",
                "runtime": {"accelerator_cleanup": False},
                "deployments": {
                    "local": {
                        "managed_redis": False,
                        "cleanup_timeout_s": 0.1,
                        "nodes": [
                            {
                                "id": "service",
                                "service_ports": [port],
                                "start": "true",
                            }
                        ],
                    }
                },
                "suites": [
                    {
                        "id": "fake",
                        "trigger": "pr",
                        "level": "smoke",
                        "deployment": "local",
                        "restart_policy": "never",
                        "runs": [{"id": "request", "command": "true"}],
                    }
                ],
            }
        )
        context = RunContext(
            "stuck-port",
            tmp_path / "artifacts",
            manifest.name,
            "local",
            "smoke",
        )

        summary = SuiteRunner(manifest, context).run("smoke")

        assert summary["verdict"] == "failed"
        assert summary["cleanup"]["passed"] is False
        assert summary["cleanup"]["port_release"]["status"] == "timeout"
        assert summary["cleanup"]["port_release"]["occupied_ports"] == [port]
        assert "not released" in summary["failure"]
    finally:
        held.close()


class _Handler(BaseHTTPRequestHandler):
    valid = True

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        if self.valid:
            self.wfile.write(b'{"kind":"wait","data":{"output_text":"hello "}}\n')
            self.wfile.write(
                b'{"kind":"finish","data":{"__system_finish__":[],"full_output_text":"hello world","output_tokens":[1,2]}}\n'
            )
        else:
            self.wfile.write(b'{"kind":"wait","data":{}}\n')

    def log_message(self, *_args):
        pass


def _server(valid=True):
    handler = type("Handler", (_Handler,), {"valid": valid})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_ndjson_client_and_canonical_artifacts(tmp_path):
    server = _server()
    try:
        response = NDJSONClient().post(
            f"http://127.0.0.1:{server.server_port}/request", {"x": 1}
        )
    finally:
        server.shutdown()
    assert canonical_text(response) == ("hello world", [1, 2])
    store = ArtifactStore(_context(tmp_path))
    case = store.case_dir("suite", "run", 1)
    write_response_artifacts(store, case, {"x": 1}, response)
    assert (case / "outputs/text/output.txt").read_text() == "hello world"
    assert (
        json.loads((case / "metrics/performance.json").read_text())["schema_version"]
        == "1.0"
    )


def test_ndjson_client_rejects_truncated_stream():
    server = _server(valid=False)
    try:
        with pytest.raises(ProtocolError, match="finish"):
            NDJSONClient().post(f"http://127.0.0.1:{server.server_port}/request", {})
    finally:
        server.shutdown()


def test_terminal_only_tokens_do_not_fabricate_tpot_or_token_throughput():
    response = NDJSONResponse(
        status_code=200,
        content_type="application/x-ndjson",
        duration_ms=100.0,
        frames=[
            StreamFrame(
                index=0,
                kind="finish",
                data={"output_tokens": [1, 2, 3]},
                received_at_ms=100.0,
                raw={"kind": "finish", "data": {"output_tokens": [1, 2, 3]}},
            )
        ],
    )

    performance = response.performance

    assert performance["output_tokens"]["value"] == 3
    assert performance["ttft_ms"]["value"] == 100.0
    assert performance["tpot_ms"]["value"] is None
    assert performance["output_throughput_tokens_s"]["value"] is None


def test_wait_token_deltas_drive_artifacts_and_decode_window_metrics(tmp_path):
    response = NDJSONResponse(
        status_code=200,
        content_type="application/x-ndjson",
        duration_ms=300.0,
        frames=[
            StreamFrame(
                index=0,
                kind="wait",
                data={"output_text": "ab", "output_tokens": [1, 2]},
                received_at_ms=100.0,
                raw={
                    "kind": "wait",
                    "data": {
                        "output_text": "ab",
                        "output_tokens": [1, 2],
                    },
                },
            ),
            StreamFrame(
                index=1,
                kind="wait",
                data={"output_text": "cde", "output_tokens": [3, 4, 5]},
                received_at_ms=160.0,
                raw={
                    "kind": "wait",
                    "data": {
                        "output_text": "cde",
                        "output_tokens": [3, 4, 5],
                    },
                },
            ),
            StreamFrame(
                index=2,
                kind="finish",
                data={"__system_finish__": [], "full_output_text": "abcde"},
                received_at_ms=300.0,
                raw={
                    "kind": "finish",
                    "data": {
                        "__system_finish__": [],
                        "full_output_text": "abcde",
                    },
                },
            ),
        ],
    )

    assert output_tokens(response) == [1, 2, 3, 4, 5]
    assert canonical_text(response) == ("abcde", [1, 2, 3, 4, 5])
    performance = response.performance
    assert performance["output_tokens"]["value"] == 5
    assert performance["ttft_ms"]["value"] == 100.0
    # First output already contains two tokens; three subsequent tokens span
    # the 60 ms decode window. SYSTEM_FINISH latency is not decode latency.
    assert performance["tpot_ms"]["value"] == 20.0
    assert performance["output_throughput_tokens_s"]["value"] == 50.0

    store = ArtifactStore(_context(tmp_path))
    case = store.case_dir("suite", "batched", 1)
    write_response_artifacts(store, case, {}, response)
    artifact = json.loads(
        (case / "outputs/text/tokens.json").read_text(encoding="utf-8")
    )
    assert artifact["token_ids"] == [1, 2, 3, 4, 5]
    assert artifact["token_count"] == 5


def test_full_terminal_token_list_is_a_cumulative_fallback():
    response = NDJSONResponse(
        status_code=200,
        content_type="application/x-ndjson",
        duration_ms=10.0,
        frames=[
            StreamFrame(0, "wait", {"output_tokens": [1]}, 1.0, {}),
            StreamFrame(1, "finish", {"full_output_tokens": [1, 2]}, 10.0, {}),
        ],
    )

    assert output_tokens(response) == [1, 2]


def test_command_stdout_detects_http_200_error_frame():
    stdout = (
        '{"kind":"wait","data":{"output_text":"partial"}}\n'
        '{"kind":"error","data":"backend failed"}\n'
    )
    with pytest.raises(ProtocolError, match="backend failed"):
        validate_command_stdout(stdout)


def test_command_stdout_requires_one_terminal_finish_when_frames_are_detected():
    with pytest.raises(ProtocolError, match="exactly one finish"):
        validate_command_stdout('{"kind":"wait","data":{}}\n')
    with pytest.raises(ProtocolError, match="terminate"):
        validate_command_stdout(
            '{"kind":"finish","data":{}}\n' '{"kind":"wait","data":{}}\n'
        )
    with pytest.raises(ProtocolError, match="wait frame data must be an object"):
        validate_command_stdout(
            '{"kind":"wait","data":[]}\n' '{"kind":"finish","data":{}}\n'
        )


def test_command_stdout_keeps_non_ndjson_commands_compatible():
    assert validate_command_stdout('ordinary output\n{"status": "ok"}\n') is None
    with pytest.raises(ProtocolError, match="invalid NDJSON"):
        validate_command_stdout("ordinary output\n", required=True)


def test_command_stdout_required_mode_rejects_diagnostics_and_unknown_frames():
    valid = (
        '{"kind":"wait","data":{"output_text":"ok"}}\n'
        '{"kind":"finish","data":{"full_output_text":"ok"}}\n'
    )
    response = validate_command_stdout(valid, required=True)
    assert response is not None
    assert [frame.kind for frame in response.frames] == ["wait", "finish"]
    with pytest.raises(ProtocolError, match="invalid NDJSON"):
        validate_command_stdout("client starting\n" + valid, required=True)
    with pytest.raises(ProtocolError, match="unknown frame kind"):
        validate_command_stdout(
            '{"kind":"bogus","data":{"output_text":"fake"}}\n' + valid,
            required=True,
        )


def test_command_run_can_require_protocol_instead_of_accepting_nonempty_html(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "protocol-required",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "request",
                            "command": "printf '<html>error</html>'",
                            "assertions": {
                                "protocol_required": True,
                                "text_nonempty": True,
                            },
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext("protocol-required", tmp_path, manifest.name, "local", "smoke")
    summary = SuiteRunner(manifest, context).run("smoke")
    assert summary["verdict"] == "failed"
    assert "invalid NDJSON" in summary["suites"][0]["runs"][0]["failure"]


def test_real_deepseek_manifest_plans_without_starting_model(tmp_path):
    manifest = load_manifest("omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml")
    context = RunContext("dry-run", tmp_path, manifest.name, "local_single", "quality")
    summary = SuiteRunner(manifest, context).run("quality", dry_run=True)
    assert summary["verdict"] == "planned"
    plan = json.loads((tmp_path / "dry-run/plan.json").read_text())
    assert plan["suites"][0]["id"] == "deterministic_accuracy"
    assert plan["suites"][0]["runs"][0]["instance_id"] == (
        "deterministic_accuracy.gsm8k_rule_accuracy.001"
    )
    assert "benchmark/runner.py" in plan["suites"][0]["runs"][0]["command"]


def test_command_summary_is_not_a_physical_http_finish_receipt():
    summary = '{"kind":"finish","data":{"full_output_text":"ok","benchmark":{"success_count":128}}}\n'
    response = validate_command_stdout(summary, required=True)
    assert response is not None
    assert "__system_finish__" not in response.finish_frame.data
    # The same payload cannot pass the actual HTTP drain contract.
    from omni_flow.ci.protocol import validate_response
    with pytest.raises(ProtocolError, match="physical SYSTEM_FINISH"):
        validate_response(response)
    with pytest.raises(ProtocolError, match="exactly one finish"):
        validate_command_stdout(summary + summary, required=True)


def test_command_openai_sse_requires_done_without_fabricating_physical_marker():
    chunk = 'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
    terminal = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    response = validate_command_stdout(chunk + terminal + 'data: [DONE]\n\n', required=True)
    assert response is not None and response.finish_frame.data["full_output_text"] == "ok"
    assert "__system_finish__" not in response.finish_frame.data
    with pytest.raises(ProtocolError, match=r"without \[DONE\]"):
        validate_command_stdout(chunk + terminal, required=True)
