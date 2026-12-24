"""Original Role environment assertions and native launch-policy boundaries."""
from test_python_roles import BLOCK_OLD, run_python


def test_server_constructor_waits_for_running_worker_loop():
    run_python(BLOCK_OLD + '''
import asyncio
import threading
from unittest.mock import patch
from omni_flow.control_flow.sdk.transport_zmq import ZmqServer

entered, release = threading.Event(), threading.Event()
instances, errors = [], []
loop = asyncio.new_event_loop()
run_forever = loop.run_forever
run_loop = ZmqServer._run_loop

def delayed_run():
    entered.set()
    assert release.wait(5)
    run_forever()

def capture_server(server):
    instances.append(server)
    run_loop(server)

def construct():
    try:
        ZmqServer(role_name='startup-barrier')
    except BaseException as exc:
        errors.append(exc)

loop.run_forever = delayed_run
with patch.object(asyncio, 'new_event_loop', return_value=loop), \
     patch.object(ZmqServer, '_run_loop', capture_server):
    thread = threading.Thread(target=construct)
    thread.start()
    try:
        assert entered.wait(5)
        assert not instances[0]._ready.is_set()
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert not errors
        assert loop.is_running()
    finally:
        release.set()
        thread.join(5)
        if instances:
            instances[0].stop()
''')


def test_original_environment_override_assertions():
    run_python(BLOCK_OLD + '''
import ast
from pathlib import Path
import pytest
from omni_flow.control_flow.sdk.role import RoleImpl
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_roles_facade.py')
name='test_fill_from_env_preserves_explicit_values'
tree=ast.parse(path.read_text())
function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),globals())
with pytest.MonkeyPatch.context() as monkeypatch:
    globals()[name](monkeypatch)
''')


def test_native_environment_parsing_and_constructor_override_ownership():
    run_python(BLOCK_OLD + '''
import os
import pytest
from omni_flow.control_flow.sdk.role import RoleImpl
class Constructor(RoleImpl):
    def __init__(self,**kwargs): self.values=kwargs
with pytest.MonkeyPatch.context() as patch:
    for key in list(os.environ):
        if key.startswith('OMNI_FLOW_'): patch.delenv(key)
    patch.setenv('OMNI_FLOW_ROLE','worker')
    patch.setenv('OMNI_FLOW_GRAPH_PATH','a.py;;b.py;')
    patch.setenv('OMNI_FLOW_REDIS_PORT','invalid')
    patch.setenv('OMNI_FLOW_NODE_RANK',' -2 ')
    patch.setenv('OMNI_FLOW_MASTER_PORT','12345')
    value=object()
    values=Constructor.fill_from_env(redis_port=None,business=value)
    assert values['graph_path']==['a.py','b.py']
    assert values['redis_port']==6379 and values['node_rank']==-2
    assert values['master_port']==12345 and values['business'] is value
    instance=Constructor.from_env(redis_port=None,business=value)
    assert instance.values['redis_port'] is None and instance.values['business'] is value
    patch.setenv('OMNI_FLOW_MASTER_PORT','invalid')
    try: Constructor._env_kwargs()
    except ValueError: pass
    else: raise AssertionError('invalid master port was silently replaced')
''')


def test_explicit_dp_placement_binding_preserves_local_admission_indices():
    from omni_flow.control_flow import native
    import pytest
    resolve = native().role_effective_dp_size
    for width, rank, nodes, ranks, expected in (
            (2, 0, 2, [0], 1), (2, 1, 2, [1], 1),
            (1, 1, 2, [], 0), (2, 0, 2, [0, 1], 2)):
        assert resolve(width, rank, nodes, None, None, ranks) == expected
    for ranks in ([0, 0], [-1], [2]):
        with pytest.raises(RuntimeError, match='invalid explicit local DP placement'):
            resolve(2, 0, 2, None, None, ranks)
    for flags in ((True, None), (None, False)):
        with pytest.raises(ValueError):
            resolve(2, 0, 2, *flags, [0])
