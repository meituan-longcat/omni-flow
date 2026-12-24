"""Regression coverage for stopping controllers without losing cleanup evidence."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from benchmark.control_flow import benchmark
from benchmark.control_flow.run_control import (
    IncompleteRunError, StopAfterCurrentRun, load_completed_run, write_json,
)


def completed_run(output):
    output.mkdir()
    write_json(output / "run-result.json", {
        "success": True, "timed_complete": True,
        "drain_complete": True, "cleanup_complete": True,
    })
    batch = {"concurrency": 1, "requests": 1, "errors": 0, "elapsed_s": 1}
    write_json(output / "batches.json", [batch])
    write_json(output / "summary.json", [batch])
    for name in ("services-before.json", "services-after.json", "cleanup.json"):
        write_json(output / name, {})
    row = {"concurrency": 1, "warmup": False, "value_ms": 1, "finish_ms": 2, "eof_ms": 3, "tpot_ms": 0, "stream_ms": 0, "tail_ms": 2}
    (output / "requests.jsonl").write_text(json.dumps(row) + "\n")
    (output / "resource.yaml").write_text("resources:\n  resource_groups:\n    - name: minimal_123\n")
    (output / "config.yaml").write_text("entry: {max_running_requests: 64}\n")
    write_json(output / "environment.json", {
        "cpu_affinity": [0, 1], "source_sha256": {"benchmark.py": "source"},
        "runtime_sha256": {"loaded_native_extension": "native"},
    })


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_group_stop_waits_for_child_cleanup_and_skips_next_run(tmp_path, signum):
    # The signal hits the controller's process group, as a terminal Ctrl-C does.
    # Its detached child must survive, finish cleanup, and never be relaunched.
    script = """
import sys
from pathlib import Path
from benchmark.control_flow.run_control import StopAfterCurrentRun, run_logged
root = Path(sys.argv[1])
child = '''import sys, time
from pathlib import Path
root = Path(sys.argv[1])
(root / "ready").write_text("ready")
time.sleep(0.4)
(root / "cleanup").write_text("complete")
'''
with StopAfterCurrentRun(root / "stop") as stop:
    for repeat in range(3):
        if stop.requested:
            break
        (root / f"run-{repeat}").touch()
        assert run_logged([sys.executable, "-c", child, str(root)],
                          root / f"child-{repeat}.log", stop=stop) == 0
"""
    process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)],
                               start_new_session=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "ready").exists() and process.poll() is None:
            assert time.monotonic() < deadline, "child did not start"
            time.sleep(0.01)
        assert process.poll() is None
        os.killpg(process.pid, signum)
        # Repeated stop requests must also leave the cleanup barrier intact.
        time.sleep(0.03)
        os.killpg(process.pid, signum)
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output
        assert (tmp_path / "cleanup").read_text() == "complete"
        assert (tmp_path / "stop").exists()
        assert [p.name for p in tmp_path.glob("run-*")] == ["run-0"]
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_missing_drain_evidence_has_explicit_incomplete_result(tmp_path):
    output = tmp_path / "run"
    completed_run(output)
    (output / "services-after.json").unlink()
    with pytest.raises(IncompleteRunError, match="services-after.json") as caught:
        load_completed_run(output)
    assert caught.value.details["missing"] == ["services-after.json"]


def test_failed_cleanup_cannot_be_aggregated(tmp_path):
    output = tmp_path / "run"
    completed_run(output)
    state = json.loads((output / "run-result.json").read_text())
    state.update(success=False, cleanup_complete=False, error="actor stop failed")
    write_json(output / "run-result.json", state)
    with pytest.raises(IncompleteRunError, match="actor stop failed"):
        load_completed_run(output)


def test_service_failure_preserves_phase_and_missing_artifacts(tmp_path, monkeypatch):
    def fail(args, state):
        state.update(timed_complete=True, phase="draining")
        raise RuntimeError("snapshot timed out")

    monkeypatch.setattr(benchmark, "_run_service", fail)
    args = SimpleNamespace(output=tmp_path / "run", stop_file=str(tmp_path / "stop"))
    with pytest.raises(RuntimeError, match="snapshot timed out"):
        benchmark.run(args)
    state = json.loads((args.output / "run-result.json").read_text())
    assert state["timed_complete"] is True
    assert state["success"] is False and state["drain_complete"] is False
    assert state["error"] == "RuntimeError: snapshot timed out"
    assert "services-after.json" in state["missing_artifacts"]


@pytest.mark.parametrize("failure", [False, True])
def test_sweep_keeps_completed_results_when_stopped_or_next_run_fails(tmp_path, monkeypatch, failure):
    stop = StopAfterCurrentRun(tmp_path / "stop")
    args = SimpleNamespace(output=tmp_path / "sweep", repeats=3, concurrency=[1],
                           requests=1, warmup=0, timeout=1, run_timeout=1,
                           stop_file=str(stop.stop_file), control_only=True)
    launched = []

    def launch(command, log_path, **kwargs):
        output = Path(command[command.index("--output") + 1])
        launched.append(output)
        if failure and len(launched) == 2:
            output.mkdir()  # A crash before any completion artifacts exist.
            return 1
        completed_run(output)
        if not failure:
            stop.stop_file.touch()
        return 0

    monkeypatch.setattr(benchmark, "run_logged", launch)
    if failure:
        with pytest.raises(IncompleteRunError):
            benchmark.independent_runs(args, stop)
    else:
        benchmark.independent_runs(args, stop)
    state = json.loads((args.output / "sweep-result.json").read_text())
    merged = json.loads((args.output / "summary.json").read_text())
    assert state["completed_runs"] == 1
    assert state["success"] is not failure
    assert state["stop_requested"] is not failure
    assert merged[0]["requests"] == 1 and merged[0]["throughput_rps"] == 1
    assert merged[0]["eof"]["avg_ms"] == 3
    assert len(launched) == (2 if failure else 1)


@pytest.mark.parametrize("changed", [
    "runtime_sha256", "source_sha256", "cpu_affinity", "resource", "config",
])
def test_sweep_rejects_changed_implementation_or_resources(tmp_path, monkeypatch, changed):
    stop = StopAfterCurrentRun(tmp_path / "stop")
    args = SimpleNamespace(output=tmp_path / "sweep", repeats=2, concurrency=[1],
                           requests=1, warmup=0, timeout=1, run_timeout=1,
                           stop_file=str(stop.stop_file), control_only=True)
    launches = []

    def launch(command, log_path, **kwargs):
        output = Path(command[command.index("--output") + 1])
        completed_run(output)
        launches.append(output)
        if len(launches) == 2:
            if changed == "resource":
                (output / "resource.yaml").write_text(
                    "resources:\n  resource_groups:\n    - name: changed_123\n")
            elif changed == "config":
                (output / "config.yaml").write_text("entry: {max_running_requests: 32}\n")
            else:
                environment = json.loads((output / "environment.json").read_text())
                environment[changed] = [2, 3] if changed == "cpu_affinity" else {"changed": "hash"}
                write_json(output / "environment.json", environment)
        return 0

    monkeypatch.setattr(benchmark, "run_logged", launch)
    with pytest.raises(IncompleteRunError, match="identity changed"):
        benchmark.independent_runs(args, stop)
    state = json.loads((args.output / "sweep-result.json").read_text())
    assert state["completed_runs"] == 1 and state["success"] is False
    assert json.loads((args.output / "summary.json").read_text())[0]["requests"] == 1
