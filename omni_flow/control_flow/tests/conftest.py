"""Select the same explicit native build for collection and subprocess tests."""
import importlib.util
import os
from pathlib import Path
import sys

# Historical assertions are data for the compatibility runners, not an
# independently runnable implementation of the retired Python backend.
collect_ignore = ["fixtures/reference_cases"]


def pytest_configure(config):
    library = os.environ.get("OMNI_FLOW_TEST_NATIVE_LIBRARY")
    if not library:
        return
    import omni_flow.control_flow as package

    path = Path(library).resolve(strict=True)
    name = "omni_flow.control_flow._native"
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != path:
            raise RuntimeError(f"native extension already loaded from {existing.__file__}, requested {path}")
        return
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    package._native = module
    package.native.cache_clear()
