"""Isolated Redis installation verification; no deployment instances are touched."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

def verify_redis():
    import redis
    from omni_flow.utils.redis_management.tooling import admin_client

    try:
        # Match create_env.sh: prefer the managed rootless installation and pass
        # its library paths to the child. Installer subprocess exports do not reach
        # this process, and selecting only the executable is insufficient.
        env = os.environ.copy()
        root = Path(env.get('OMNI_FLOW_REDIS_HOME', '/opt/omni-flow/redis'))
        binary = root / 'usr/bin/redis-server'
        if os.access(binary, os.X_OK):
            libdirs = [root / 'usr/lib' / arch for arch in ('x86_64-linux-gnu', 'aarch64-linux-gnu')]
            env['LD_LIBRARY_PATH'] = ':'.join([
                *(str(path) for path in libdirs), env.get('LD_LIBRARY_PATH', ''),
            ]).rstrip(':')
            env['LUA_CPATH'] = ';'.join(str(path / 'lua/5.1/?.so') for path in libdirs) + ';;'
        else:
            binary = shutil.which('redis-server')
            if binary is None:
                raise RuntimeError('Redis is unavailable; run bash docker/install_redis.sh')

        version = subprocess.run(
            [str(binary), '--version'], capture_output=True, text=True,
            timeout=5, check=False,
        )
        server_version = (version.stdout or version.stderr).strip() or '<unknown>'
        print(f'REDIS PYTHON CLIENT {redis.__version__}', flush=True)
        print(f'REDIS SERVER {server_version}', flush=True)

        with tempfile.TemporaryDirectory(prefix='omni-redis-smoke-') as tmp:
            sock = str(Path(tmp) / 'redis.sock')
            proc = subprocess.Popen(
                [str(binary), '--port', '0', '--unixsocket', sock, '--save', '', '--appendonly', 'no'],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
            try:
                with admin_client(connection=f"unix://{sock}", decode_responses=False) as client:
                    for _ in range(100):
                        if proc.poll() is not None:
                            raise RuntimeError(f'Redis smoke process exited: {proc.returncode}')
                        try:
                            if client.ping():
                                break
                        except redis.ConnectionError:
                            time.sleep(.05)
                    assert client.set('smoke', 'ok') and client.get('smoke') == b'ok'
                    print('REDIS OK', flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    except Exception as exc:
        print(
            f'ERROR: Redis smoke test failed: '
            f'{type(exc).__name__}: {exc}',
            file=sys.stderr,
            flush=True,
        )
        raise
