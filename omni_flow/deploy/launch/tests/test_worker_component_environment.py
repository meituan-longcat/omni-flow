"""Explicit component dependencies reach runtime_env without changing Python."""
from types import SimpleNamespace

import pytest

from omni_flow.deploy.launch.worker import apply_worker_interpreter


@pytest.mark.parametrize('selector', [None, 'OPTIONAL_PYTHON'])
def test_component_environment_is_independent_of_interpreter_selection(selector):
    class Component:
        worker_python_env = selector
        worker_environment = ('NATIVE_ASSET_MANIFEST', 'LD_LIBRARY_PATH')
    class Child(Component):
        pass
    runtime = {'env_vars': {}, 'py_executable': '/explicit/python'}
    apply_worker_interpreter(Child, runtime, {
        'NATIVE_ASSET_MANIFEST': '/shared/assets.json', 'LD_LIBRARY_PATH': '/shared/native/lib',
        'UNDECLARED_SECRET': 'must-not-propagate', 'PYTHONHOME': '/unrelated/python',
    })
    assert runtime == {'py_executable': '/explicit/python', 'env_vars': {
        'NATIVE_ASSET_MANIFEST': '/shared/assets.json', 'LD_LIBRARY_PATH': '/shared/native/lib',
    }}


def test_component_environment_preserves_explicit_role_values_including_empty():
    class Component:
        worker_environment = ('NATIVE_ASSET_MANIFEST', 'LD_LIBRARY_PATH')
    runtime = {'env_vars': {'NATIVE_ASSET_MANIFEST': '/role/assets.json', 'LD_LIBRARY_PATH': ''}}
    apply_worker_interpreter(Component, runtime, {
        'NATIVE_ASSET_MANIFEST': '/driver/assets.json', 'LD_LIBRARY_PATH': '/driver/lib',
    })
    assert runtime == {'env_vars': {'NATIVE_ASSET_MANIFEST': '/role/assets.json', 'LD_LIBRARY_PATH': ''}}


def test_undeclared_components_do_not_receive_native_dependencies_or_other_driver_environment():
    class Component:
        pass
    runtime = {'py_executable': '/explicit/python'}
    apply_worker_interpreter(Component, runtime, {
        'OMNI_FLOW_REALTIME_MEDIA_MANIFEST': '/driver/assets.json',
        'LD_LIBRARY_PATH': '/driver/lib', 'UNDECLARED_SECRET': 'must-not-propagate',
    })
    assert runtime == {'py_executable': '/explicit/python'}


@pytest.mark.parametrize('entry_path', ['omni_flow.examples.qwen3_omni.entry.Qwen3OmniEntry',
                                      'omni_flow.examples.minicpmo_4_5.entry.MiniCPMO45Entry'])
@pytest.mark.parametrize('explicit_role_environment', [False, True])
def test_actual_entry_component_declarations_reach_actor_runtime_env(monkeypatch, entry_path, explicit_role_environment):
    import importlib
    import json
    from omni_flow.deploy.launch import worker
    module, name = entry_path.rsplit('.', 1)
    entry_class = getattr(importlib.import_module(module), name)
    captures = {}

    class _FakePopen:
        def __init__(self, cmd, *, env, start_new_session):
            captures['cmd'] = list(cmd)
            captures['env'] = dict(env)
            captures['start_new_session'] = start_new_session
            captures['spec'] = json.loads(open(cmd[-1], encoding='utf-8').read())
            self.pid = 424242

        def poll(self):
            return None

    monkeypatch.setattr(worker, 'native', lambda: None)
    monkeypatch.setattr(worker.subprocess, 'Popen', _FakePopen)
    monkeypatch.setattr(worker, 'prepare_owner', lambda environment: 'original-launch-owner')
    monkeypatch.setattr(worker, 'bind_owner', lambda *args: None)
    monkeypatch.setenv('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', '/driver/native-assets.json')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/driver/native/lib')
    monkeypatch.setenv('UNDECLARED_SECRET', 'must-not-propagate')
    monkeypatch.setenv('PYTHONPATH', '/driver/code')
    role_env = (dict(OMNI_FLOW_REALTIME_MEDIA_MANIFEST='/role/native-assets.json',
                     LD_LIBRARY_PATH='/role/native/lib') if explicit_role_environment else {})
    group = object.__new__(worker.RayWorkerGroup)
    group.role_name = 'arbitrary-component'
    group.replica_idx = 0
    group.role_config = {'ray_actor_options': {'env_vars': role_env}}
    group.extra_env_vars = {}
    group.pg_info = SimpleNamespace(
        pg=object(),
        scheduler=None,
        local_node_id='local-node',
        bundles=[SimpleNamespace(bundle_index=0, node_id='local-node')],
    )
    group.worker_class = worker.ClassWithInitArgs(entry_class, config={'unchanged': True})
    actor = group._create_actor('cpu-probe', 0, {'FRAMEWORK_ENV': 'bundle'})
    try:
        assert isinstance(actor, worker.ProcessRoleHandle)
        actual = captures['env']
        expected = role_env or dict(OMNI_FLOW_REALTIME_MEDIA_MANIFEST='/driver/native-assets.json',
                                   LD_LIBRARY_PATH='/driver/native/lib')
        assert {name: actual[name] for name in expected} == expected
        assert actual['FRAMEWORK_ENV'] == 'bundle'
        assert actual['PYTHONPATH'] == '/driver/code'
        assert 'UNDECLARED_SECRET' not in actual
        assert captures['spec'] == {
            'class_path': f'{entry_class.__module__}:{entry_class.__qualname__}',
            'args': [],
            'kwargs': {'config': {'unchanged': True}},
        }
    finally:
        if actor._spec_file is not None:
            actor._spec_file.unlink(missing_ok=True)
        if actor._ready_file is not None:
            actor._ready_file.unlink(missing_ok=True)
