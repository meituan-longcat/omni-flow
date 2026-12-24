"""Reuse the standalone native MM harness for engine integration probes."""
from importlib import import_module
from pathlib import Path
import os
import sys

# Native MM fixtures share a module-level daemon/extension configuration.
# Keep their existing import identity when probes run from the LLM directory.
_directory = Path(__file__).resolve().parents[4] / "data_flow/tests/native_python"
if str(_directory) not in sys.path:
    sys.path.insert(0, str(_directory))
client = import_module("test_native_client")

# The static CI runner already supplies an explicit daemon and native module
# search path. Reuse those when pytest imports standalone integration cases;
# their command-line entrypoints can still supply their own explicit binding.
_daemon = os.environ.get("OMNI_FLOW_V2_DAEMON")
if _daemon and client.daemon_binary is None:
    client.daemon_binary = Path(_daemon)
    client.native = import_module("omni_flow_data_flow_v2_native")
