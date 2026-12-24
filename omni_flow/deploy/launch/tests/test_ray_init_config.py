import importlib
import subprocess
import sys

import pytest

from omni_flow.deploy.launch.config import (
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    RayConfig,
)

launch = importlib.import_module("omni_flow.deploy.launch.launch")


def test_foreground_term_releases_launch_result():
    # A real TERM in a child verifies signal delivery without risking the
    # pytest process if foreground shutdown regresses.
    code = '''
import importlib, os, signal
from click.testing import CliRunner
m = importlib.import_module("omni_flow.deploy.launch.cli")
launch_mod = importlib.import_module("omni_flow.deploy.launch.launch")
owned = object()
released = []
launch_mod.launch = lambda *a, **kw: owned
def cleanup(value):
    released.append(value)
    os.kill(os.getpid(), signal.SIGTERM)
launch_mod.shutdown_launch_result = cleanup
m.time.sleep = lambda seconds: os.kill(os.getpid(), signal.SIGTERM)
previous = signal.getsignal(signal.SIGTERM)
result = CliRunner().invoke(m.cli, ["serve", "--graph-config", "unused.py",
    "--resource-config", "unused.yaml", "--resource-group", "test", "--no-daemon"])
assert result.exit_code == 0, (result.output, result.exception)
assert released == [owned]
assert signal.getsignal(signal.SIGTERM) == previous
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=45)
    assert result.returncode == 0, result.stderr


def test_ray_config_rejects_too_small_object_store():
    with pytest.raises(ValueError, match="object_store_memory_bytes"):
        RayConfig(object_store_memory_bytes=1024)


def test_ray_config_defaults_and_initialize_ray_is_noop():
    assert (
        RayConfig().object_store_memory_bytes
        == DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
    )
    # Ray is removed; initialize_ray remains a no-op compatibility stub for local/remote args.
    assert launch.initialize_ray({}, address_override="local") is None
    assert launch.initialize_ray({"local_num_cpus": 4}, address_override="ray://10.0.0.2:10001") is None
