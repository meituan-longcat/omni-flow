"""A separately loaded service provider participates in shared host shutdown."""
import os
from pathlib import Path
import subprocess
import sys


def test_service_extension_retires_its_original_workers_with_other_extensions():
    root = Path(__file__).resolve().parents[4]
    code = r'''
import json
import sys
from pathlib import Path
import omni_flow_client_native as client
import omni_qwen3_omni_input_native as provider
sys.path.insert(0, str(Path.cwd() / 'omni_flow/data_flow/tests/native_python'))
from native_service_probe import calls

def workers():
    names = []
    for path in Path('/proc/self/task').glob('*/comm'):
        try:
            name = path.read_text().strip()
        except FileNotFoundError:
            continue
        if name.startswith(('bridge-future-', 'bridge-python-')):
            names.append(name)
    return names

request = dict(version=1, input_ids=[], controls={'talker_history_metadata': []},
               history_rows=0, history={}, assembled=False, field_tails={})
response = calls(provider.talker_history_service(), [json.dumps(request).encode()])[0]
assert json.loads(response)['history_metadata'] == {'qwen3_omni_talker': {}}
assert workers(), 'real service call must start its original execution domain'
client.close_native_hosts()
assert not workers(), 'provider workers survived the shared physical close'
client.close_native_hosts()
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=root, env=os.environ.copy(),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
