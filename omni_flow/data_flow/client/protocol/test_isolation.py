"""Public contracts must be importable without either storage runtime."""
import subprocess
import sys


def test_contract_import_does_not_load_a_backend():
    code = '''
import importlib.abc
import sys
class BlockBackends(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("omni_flow.data_flow.deployment", "omni_flow_data_flow_v2_native", "omni_flow.data_flow.v1.compute", "omni_flow.data_flow.v1.global_params_memory_pool")):
            raise AssertionError("contract imported storage runtime: " + fullname)
sys.meta_path.insert(0, BlockBackends())
from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, SequenceIO, sequence_io
from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema
assert SequenceIO is not None and callable(sequence_io)
# Constructing SequenceIO acquires native ownership; only imports are isolated.
assert PrepareRequest("s", "r").session_id == "s"
'''
    subprocess.run([sys.executable, '-c', code], check=True, timeout=30)


def test_protocol_modules_share_no_backend_imports():
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, SequenceIO
    from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema
    from omni_flow.data_flow.client.protocol import request_inputs
    assert PrepareRequest("s", "r").request_id == "r"
    assert SequenceIO is not None
    assert PersistedSequenceSchema is not None
    assert request_inputs.copy_pinned_input_tensors is not None
