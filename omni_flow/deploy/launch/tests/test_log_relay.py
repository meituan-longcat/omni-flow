"""Tests for AsyncLogRelay regular-file pipe forwarding."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_async_log_relay_forwards_parent_and_child_output_without_loss(tmp_path: Path) -> None:
    log_path = tmp_path / "service.log"
    script = """
import os, stat, subprocess, sys
from omni_flow.deploy.launch.log_relay import AsyncLogRelay

assert stat.S_ISREG(os.fstat(1).st_mode)
assert stat.S_ISREG(os.fstat(2).st_mode)
with AsyncLogRelay(batch_bytes=4096, flush_interval_s=0.01) as relay:
    assert relay.active
    assert stat.S_ISFIFO(os.fstat(1).st_mode)
    assert stat.S_ISFIFO(os.fstat(2).st_mode)
    print("parent-stdout-line", flush=True)
    print("parent-stderr-line", file=sys.stderr, flush=True)
    child_code = (
        "import os, stat, sys;"
        "assert stat.S_ISFIFO(os.fstat(1).st_mode);"
        "assert stat.S_ISFIFO(os.fstat(2).st_mode);"
        "[print(f'child-{idx}', flush=True) for idx in range(50)];"
        "print('child-err-final', file=sys.stderr, flush=True)"
    )
    subprocess.check_call([sys.executable, "-c", child_code])
assert stat.S_ISREG(os.fstat(1).st_mode)
assert stat.S_ISREG(os.fstat(2).st_mode)
print("post-relay-line", flush=True)
"""
    with log_path.open("w", encoding="utf-8") as handle:
        subprocess.check_call(
            [sys.executable, "-c", script],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    text = log_path.read_text(encoding="utf-8")
    assert "parent-stdout-line\n" in text
    assert "parent-stderr-line\n" in text
    for idx in range(50):
        assert f"child-{idx}\n" in text
    assert "child-err-final\n" in text
    assert "post-relay-line\n" in text


def test_async_log_relay_noop_for_existing_pipes() -> None:
    script = """
import os, stat
from omni_flow.deploy.launch.log_relay import AsyncLogRelay

assert stat.S_ISFIFO(os.fstat(1).st_mode)
with AsyncLogRelay() as relay:
    assert not relay.active
print("pipe-ok", flush=True)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "pipe-ok"
