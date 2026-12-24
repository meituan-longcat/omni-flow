"""CI startup must respect the opt-out from shared-user process cleanup."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("skip", ["1", "0", ""])
def test_cleanup_opt_out_does_not_scan_processes(tmp_path, skip):
    script = Path(__file__).resolve().parents[1] / "cleanup_stale.sh"
    calls = tmp_path / "scans"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; '
            'pgrep() { echo scan >> "$SCAN_LOG"; return 1; }; '
            'sleep() { :; }; '
            'omni_flow_cleanup_stale /test-project',
            "test-cleanup",
            str(script),
        ],
        env={**os.environ, "OMNI_FLOW_SKIP_STALE_CLEANUP": skip, "SCAN_LOG": str(calls)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert calls.exists() is (skip != "1")


def test_cleanup_targets_the_rust_role_process(tmp_path):
    script = Path(__file__).resolve().parents[1] / "cleanup_stale.sh"
    calls = tmp_path / "scans"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; '
         'pgrep() { printf "%s\\n" "$*" >> "$SCAN_LOG"; return 1; }; '
         'sleep() { :; }; omni_flow_cleanup_stale /test-project',
         "test-cleanup", str(script)],
        env={**os.environ, "OMNI_FLOW_SKIP_STALE_CLEANUP": "0", "SCAN_LOG": str(calls)},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    scanned = calls.read_text()
    assert "omni_flow.control_flow.sdk.role" in scanned
    assert "omni_flow.control_flow.role" not in scanned
