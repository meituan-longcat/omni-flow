"""A failed explicit V2 startup must never import or start the V1 backend."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("failure", ["extension", "daemon"])
def test_v2_startup_failure_does_not_load_v1(failure):
    code = r'''
import importlib.abc
import sys
import types

class NoV1(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("omni_flow.data_flow.v1.compute", "omni_flow.data_flow.v1.global_params_memory_pool",
                                "omni_flow.data_flow.v1.tmp_buffer_memory_pool", "omni_flow.data_flow.v1.memory_manager",
                                "omni_flow.data_flow.v1.transfer_engine")):
            raise AssertionError("V2 attempted to load V1: " + fullname)

sys.meta_path.insert(0, NoV1())

if sys.argv[1] == "extension":
    class NoExtension(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "omni_flow_data_flow_v2_native":
                raise ModuleNotFoundError("native extension unavailable")
    sys.meta_path.insert(0, NoExtension())
else:
    native = types.ModuleType("omni_flow_data_flow_v2_native")
    class NoDaemon:
        def __init__(self, socket):
            raise ConnectionError("native daemon unavailable")
    native.Client = NoDaemon
    sys.modules[native.__name__] = native

from omni_flow.data_flow.client import VERSION, manager_class, memory_manager_actor_class
assert VERSION == "v2"
assert manager_class().backend_version == "v2"
assert memory_manager_actor_class().__module__ == "omni_flow.data_flow.deployment"
try:
    manager_class()(config={"socket": "/missing/native/mm.sock", "model": "test",
                            "revision": "r1"})
except (ModuleNotFoundError, ConnectionError) as exc:
    assert ("native extension unavailable" if sys.argv[1] == "extension" else
            "native daemon unavailable") in str(exc)
else:
    raise AssertionError("V2 startup silently succeeded without its native dependency")
assert not any(name.startswith(("omni_flow.data_flow.v1.compute", "omni_flow.data_flow.v1.global_params_memory_pool",
                                "omni_flow.data_flow.v1.tmp_buffer_memory_pool", "omni_flow.data_flow.v1.memory_manager",
                                "omni_flow.data_flow.v1.transfer_engine"))
               for name in sys.modules)
'''
    result = subprocess.run(
        [sys.executable, "-c", code, failure],
        env={**os.environ, "OMNI_FLOW_DATA_FLOW_VERSION": "v2"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
