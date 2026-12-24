"""Cross-runtime observation through the real Rust Data Flow SDK and daemon."""
import os
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.skipif(not (os.environ.get('OMNI_FLOW_V2_TEST_NATIVE_LIBRARY') and
                        os.environ.get('OMNI_FLOW_V2_DAEMON')),
                    reason='real Data Flow daemon and native library required')
def test_native_mm_capture_reports_daemon_identity_and_keeps_failure_visible():
    run_python(BLOCK_OLD + '''
import os, sys
from pathlib import Path
sys.path.insert(0,str(Path('omni_flow/data_flow/tests/native_python').resolve()))
import test_native_client as harness
from omni_flow.control_flow._native import timeline_attach_native_mm
harness.native=harness.load_extension(Path(os.environ['OMNI_FLOW_V2_TEST_NATIVE_LIBRARY']))
harness.daemon_binary=Path(os.environ['OMNI_FLOW_V2_DAEMON'])
for response, body in ((False, {}), ({}, [])):
    try: timeline_attach_native_mm('/missing',response,'control',body)
    except ValueError: pass
    else: raise AssertionError('non-object observation accepted')
with harness.fixture() as (client, config):
    def observe(action, body):
        return timeline_attach_native_mm(config['socket'], {'success':True,'role':'entry'}, action, body)['native_participants'][0]
    started=observe('control',{'action':'start','session':'native-mm-test'})
    assert started['success'] and started['role']=='memory_manager',started
    assert started['process']['pid']!=os.getpid(),started
    status=observe('control',{'action':'status','session':'native-mm-test'})
    assert status['success'] and status['process']['process_id']==started['process']['process_id'],status
    assert observe('dump',{'session':'native-mm-test'})['success']
    assert observe('traces',{})['success']
    assert observe('control',{'action':'stop','session':'native-mm-test'})['success']
    failed=timeline_attach_native_mm(config['socket']+'.missing',{'success':True},'control',{'action':'status'})
    assert not failed['native_participants'][0]['success'],failed
    assert failed['native_participants'][0]['error'],failed
''')
