"""Exercise the launcher's real socket check, including non-listening TIME_WAIT."""
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / 'run_pd.sh'
PORT_NAMES = (
    'RAY_PORT', 'RAY_CLIENT_PORT', 'NODE_MANAGER_PORT', 'OBJECT_MANAGER_PORT',
    'DASHBOARD_AGENT_PORT', 'DASHBOARD_AGENT_GRPC_PORT',
    'RUNTIME_ENV_AGENT_PORT', 'METRICS_PORT',
)


def check_port(port, *, remote=False, timeout=0):
    function = LAUNCHER.read_text().split('wait_ray_ports_released() {', 1)[1]
    function = 'wait_ray_ports_released() {' + function.split('\nstart_owned_redis()', 1)[0]
    script = '\n'.join([
        'set -euo pipefail', function,
        f'PYTHON={shlex.quote(sys.executable)}',
        'RAY_HEAD_IP=' + ('127.0.0.2' if remote else '127.0.0.1'),
        'REMOTE_SSH=remote.invalid',
        'fake_ssh() { test "$1" = remote.invalid; shift; echo remote-probe >&2; "$@"; }',
        'SSH=(fake_ssh)',
        *(f'{name}={port}' for name in PORT_NAMES),
        f'wait_ray_ports_released 127.0.0.1 {timeout}',
    ])
    return subprocess.run(['bash', '-c', script], capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize('remote', [False, True])
def test_released_port_and_listener(remote):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        listener.listen()
        result = check_port(port, remote=remote)
        assert result.returncode == 1, result.stderr
        assert 'not yet bindable' in result.stderr
        assert ('remote-probe' in result.stderr) == remote
    result = check_port(port, remote=remote)
    assert result.returncode == 0, result.stderr


def test_non_listening_time_wait_is_not_released():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        address = listener.getsockname()
        listener.listen()
        with socket.create_connection(address) as client:
            peer, _ = listener.accept()
            with peer:
                peer.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b''
    # The old connect-only check reports success at this exact boundary.
    with socket.socket() as probe:
        probe.settimeout(.2)
        assert probe.connect_ex(address) != 0
    result = check_port(address[1])
    assert result.returncode == 1, result.stderr
    assert 'not yet bindable' in result.stderr


def test_waits_for_actual_release():
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    port = listener.getsockname()[1]
    listener.listen()
    timer = threading.Timer(.3, listener.close)
    timer.start()
    try:
        result = check_port(port, timeout=3)
        assert result.returncode == 0, result.stderr
    finally:
        timer.join()
        listener.close()
