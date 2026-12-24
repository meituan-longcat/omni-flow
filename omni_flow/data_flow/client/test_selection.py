"""Deployment entry points always use the Rust Data Flow implementation."""
import os
import subprocess
import sys

import pytest


def test_rust_backend_is_selected_without_configuration():
    env = dict(os.environ)
    env.pop("OMNI_FLOW_DATA_FLOW_VERSION", None)
    subprocess.run([sys.executable, "-c", '''
from omni_flow.data_flow.client import VERSION, manager_class, memory_manager_actor_class, environment, get_mm_name
assert VERSION == "v2"
assert manager_class().backend_version == "v2"
assert memory_manager_actor_class().__module__ == "omni_flow.data_flow.deployment"
assert environment() == {"OMNI_FLOW_DATA_FLOW_VERSION": "v2"}
assert get_mm_name("group") == "data_flow_v2_group"
'''], check=True, env=env, timeout=90)


@pytest.mark.parametrize("value", ["v1", "invalid"])
def test_unsupported_backend_is_rejected(value):
    result = subprocess.run([sys.executable, "-c", "import omni_flow.data_flow.client"],
                            env={**os.environ, "OMNI_FLOW_DATA_FLOW_VERSION": value},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "requires the V2 Rust backend" in result.stderr


def test_runtime_backend_change_is_rejected(monkeypatch):
    from omni_flow.data_flow.client import environment
    monkeypatch.setenv("OMNI_FLOW_DATA_FLOW_VERSION", "invalid")
    with pytest.raises(ValueError, match="requires the V2 Rust backend"):
        environment()
