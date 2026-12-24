"""Check Data Flow V2 prerequisites without starting Ray, a daemon, or a model.

Run in a fresh deployment Python after sourcing create_env.sh: that PYTHONPATH
is also forwarded to Ray workers. Merely finding an extension spec in the CI
driver does not establish that its ABI and shared libraries can be loaded.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import sys

import yaml

from omni_flow.data_flow.client.native_preflight import load_client_extension


def check_native_prerequisites(memory_managers: list[dict]) -> list[dict]:
    checks = []
    if not memory_managers:
        return checks

    def check(name, operation):
        try:
            detail = operation()
            checks.append(dict(name=name, passed=True, detail=str(detail)))
        except Exception as error:
            checks.append(dict(name=name, passed=False, detail=str(error)))

    for index, mm in enumerate(memory_managers):
        def transfer(mm=mm):
            library = mm.get("native_transfer_library") or os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY")
            if not library or not Path(library).is_file():
                raise RuntimeError("native TransferEngine SDK library missing; configure native_transfer_library or OMNI_FLOW_V2_TRANSFER_LIBRARY")
            # dlopen also catches missing transitive dependencies / ABI errors.
            sdk = ctypes.CDLL(str(Path(library).resolve()))
            # These pure marker calls are the same compatibility gate used by
            # Rust; they do not construct a transfer engine or touch a device.
            for name in ("omniFlowCompletionABI", "omniFlowTransportABI"):
                marker = getattr(sdk, name)
                marker.argtypes = []
                marker.restype = ctypes.c_uint32
                if marker() != 1:
                    raise RuntimeError(f"unsupported {name}; build the pinned patched TransferEngine SDK")
            return library

        def daemon(mm=mm):
            binary = mm.get("native_binary") or os.environ.get("OMNI_FLOW_V2_DAEMON") or shutil.which("omni-data-flow-v2")
            if not binary or not Path(binary).is_file() or not os.access(binary, os.X_OK):
                raise RuntimeError("Rust MM executable missing or not executable; install omni-data-flow-v2 on PATH or configure native_binary / OMNI_FLOW_V2_DAEMON")
            return binary

        check(f"transfer_library:{index}", transfer)
        check(f"daemon:{index}", daemon)

    check("python_extension", lambda: load_client_extension())
    return checks


def main() -> int:
    # Expand only values consumed by this probe; unresolved model paths are not
    # prerequisites for loading native code, and must not trigger model work.
    resource = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
    managers = [
        {key: os.path.expandvars(value) if isinstance(value, str) else value
         for key, value in group["memory_manager"].items()}
        for group in resource.get("resources", {}).get("resource_groups", [])
        if isinstance(group.get("memory_manager"), dict)
    ]
    checks = check_native_prerequisites(managers)
    print(json.dumps({"native_checks": checks}))
    return 0 if all(check["passed"] for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
