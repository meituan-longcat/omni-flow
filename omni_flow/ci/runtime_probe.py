"""Isolated CI observations with separate interpreter and query deadlines.

This helper owns only its diagnostic child process. It never starts/stops a
deployment or treats a missing observation as proof that the service is alive.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Direct script execution adds ci/ to sys.path. Its concurrent.py
    # shadows concurrent.futures during SDK imports. Preserve caller cwd.
    directory = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == directory:
        sys.path.pop(0)
    sys.path.insert(0, str(directory.parents[1]))

import importlib
import json
import os
import select
import subprocess
import tempfile
import time

_READY = b"omni-ci-probe-ready-v1"


class ProbeBootstrapError(RuntimeError):
    """The SDK/worker could not start; this is not a service observation."""


def isolated_json_probe(binding, parameters, *, timeout_s, startup_timeout_s=30):
    """Import a probe before starting its bounded, fresh observation window."""
    if timeout_s <= 0 or startup_timeout_s <= 0:
        raise ValueError("probe deadlines must be positive")
    command = [sys.executable, str(Path(__file__).resolve()), binding, json.dumps(parameters)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            pending = b''
            deadline = time.monotonic() + startup_timeout_s
            while b'\n' not in pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                    raise subprocess.TimeoutExpired(command, startup_timeout_s, output='probe bootstrap timed out')
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    status = process.poll()
                    errors.seek(0, os.SEEK_END)
                    errors.seek(max(0, errors.tell() - 4096))
                    detail = errors.read().decode(errors='replace').strip()
                    raise ProbeBootstrapError('probe exited before its startup receipt '
                        f'(exit {status}): {detail}')
                pending += chunk
                if len(pending) > 65536:
                    raise ValueError('invalid probe startup receipt')
            ready, initial_output = pending.split(b'\n', 1)
            if ready != _READY:
                raise ValueError('invalid probe startup receipt')
            output, _ = process.communicate(timeout=timeout_s)
            if process.returncode:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4096))
                raise subprocess.CalledProcessError(process.returncode, command,
                    stderr=errors.read().decode(errors='replace'))
            return json.loads(initial_output + output)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()


def _main():
    module, name = sys.argv[1].split(':', 1)
    probe = getattr(importlib.import_module(module), name)
    parameters = json.loads(sys.argv[2])
    print(_READY.decode(), flush=True)
    json.dump(probe(**parameters), sys.stdout)


if __name__ == '__main__':
    _main()
