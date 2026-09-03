"""Relative performance gate against the last accepted legacy runtime.

The old and current implementations intentionally own the same import path, so
they cannot be imported safely in one interpreter.  This test checks out the
baseline in a temporary detached worktree and benchmarks both sides in fresh
subprocesses using ``_relative_benchmark_worker.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest


BASELINE_COMMIT = "78b91d83133de7f12c80e80259079616d4009694"
REPO_ROOT = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).with_name("_relative_benchmark_worker.py")
FIXTURE = (
    REPO_ROOT
    / "omni_flow/control_flow/tests/fixtures/legacy_graphs/gc_sink_multi_producer.py"
)
METRIC_PREFIX = "OMNI_FLOW_RELATIVE_METRIC "


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("git", *args),
        cwd=REPO_ROOT,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@contextmanager
def _baseline_worktree():
    configured = os.environ.get("OMNI_FLOW_LEGACY_WORKTREE")
    if configured:
        root = Path(configured).resolve()
        if not root.is_dir():
            raise AssertionError(f"legacy worktree does not exist: {root}")
        yield root
        return

    commit = os.environ.get("OMNI_FLOW_LEGACY_COMMIT", BASELINE_COMMIT)
    if _git("cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode:
        pytest.skip(f"legacy baseline commit is unavailable locally: {commit}")
    with tempfile.TemporaryDirectory(prefix="omni-flow-legacy-gate-") as parent:
        root = Path(parent) / "worktree"
        created = _git("worktree", "add", "--detach", str(root), commit, check=False)
        if created.returncode:
            pytest.fail(
                "cannot create legacy worktree: "
                + (created.stderr.strip() or created.stdout.strip())
            )
        try:
            yield root
        finally:
            removed = _git("worktree", "remove", "--force", str(root), check=False)
            if removed.returncode:
                _git("worktree", "prune", check=False)


def _run_side(root: Path, mode: str) -> dict[str, object]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root)
    completed = subprocess.run(
        (
            sys.executable,
            str(WORKER),
            "--mode",
            mode,
            "--fixture",
            str(FIXTURE),
            "--iterations",
            os.environ.get("OMNI_FLOW_RELATIVE_ITERATIONS", "100"),
            "--warmup",
            os.environ.get("OMNI_FLOW_RELATIVE_WARMUP", "20"),
            "--memory-iterations",
            os.environ.get("OMNI_FLOW_RELATIVE_MEMORY_ITERATIONS", "20"),
        ),
        cwd=root,
        env=environment,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if completed.returncode:
        raise AssertionError(
            f"{mode} benchmark failed ({completed.returncode})\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    lines = [
        line.removeprefix(METRIC_PREFIX)
        for line in completed.stdout.splitlines()
        if line.startswith(METRIC_PREFIX)
    ]
    if len(lines) != 1:
        raise AssertionError(
            f"{mode} benchmark emitted {len(lines)} metric lines\n{completed.stdout}"
        )
    return json.loads(lines[0])


def _ratios(legacy: dict[str, object], current: dict[str, object]) -> dict[str, float]:
    return {
        "p95": float(current["p95_ms"]) / float(legacy["p95_ms"]),
        "cpu": float(current["cpu_ms_per_gc"]) / float(legacy["cpu_ms_per_gc"]),
        "peak": float(current["peak_bytes"]) / float(legacy["peak_bytes"]),
        "throughput": float(current["throughput_gc_s"])
        / float(legacy["throughput_gc_s"]),
    }


@pytest.mark.performance_gate
def test_current_runtime_meets_relative_performance_gate_against_78b91d8():
    with _baseline_worktree() as legacy_root:
        legacy = _run_side(legacy_root, "legacy")
        current = _run_side(REPO_ROOT, "current")

    ratios = _ratios(legacy, current)
    report = {
        "baseline_commit": os.environ.get(
            "OMNI_FLOW_LEGACY_COMMIT", BASELINE_COMMIT
        ),
        "legacy": legacy,
        "current": current,
        "ratios": ratios,
    }
    print("LEGACY_SUBPROCESS_COMPARISON " + json.dumps(report, sort_keys=True))

    failures = []
    if ratios["p95"] > 1.10:
        failures.append("steady p95 regression exceeds 10%")
    if ratios["throughput"] < 0.90:
        failures.append("steady throughput regression exceeds 10%")
    if ratios["cpu"] > 1.15:
        failures.append("steady CPU regression exceeds 15%")
    if ratios["peak"] > 1.15:
        failures.append("steady peak-memory regression exceeds 15%")
    assert failures == [], {"failures": failures, **report}
