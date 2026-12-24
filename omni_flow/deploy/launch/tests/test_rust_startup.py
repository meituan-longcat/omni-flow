"""Production launch always uses Rust and checks native bindings before startup."""
import importlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import textwrap

from click.testing import CliRunner
import pytest


ROOT = Path(__file__).resolve().parents[4]


def _run_python(source):
    result = subprocess.run(
        [sys.executable, '-c', textwrap.dedent(source)], cwd=ROOT,
        env={**os.environ, 'OMNI_FLOW_CONTROL_FLOW_BACKEND': 'python'},
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_role_and_graph_startup_use_rust_despite_the_obsolete_environment():
    _run_python('''
import importlib, importlib.abc, sys, tempfile
from pathlib import Path
class BlockHistorical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        legacy = ('omni_flow.control_flow.roles', 'omni_flow.control_flow.graph',
                  'omni_flow.control_flow.runtime', 'omni_flow.control_flow.execution',
                  'omni_flow.control_flow_rust')
        if (any(fullname == p or fullname.startswith(p + '.') for p in legacy)
                or fullname == 'omni_flow.control_flow_api' or fullname.startswith('omni_flow.control_flow_api.')):
            raise AssertionError('production startup imported a removed backend selector: ' + fullname)
sys.meta_path.insert(0, BlockHistorical())
from omni_flow.deploy.launch import Role
from omni_flow.control_flow.sdk.role import RoleImpl
launch = importlib.import_module('omni_flow.deploy.launch.launch')
assert Role is RoleImpl and launch._resolve_role_class(None) is RoleImpl
with tempfile.TemporaryDirectory() as directory:
    graph = Path(directory) / 'graph.py'
    graph.write_text('from omni_flow.control_flow.sdk.graph import Role\\n'
                     'entry = Role(launch_order=3)\\n')
    flags = launch.extract_role_flags(str(graph))
    assert flags['entry']['launch_order'] == 3
    assert launch.extract_role_flags_multi([str(graph)]) == flags
assert not any(name.startswith('omni_flow.control_flow.roles') or name.startswith('omni_flow.control_flow.graph')
               or name == 'omni_flow.control_flow_rust' or name.startswith('omni_flow.control_flow_rust.')
               or name == 'omni_flow.control_flow_api' or name.startswith('omni_flow.control_flow_api.')
               for name in sys.modules)
''')


def test_native_bindings_are_required_before_any_startup_side_effect():
    _run_python('''
import importlib, importlib.abc, sys
from click.testing import CliRunner
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'omni_flow.control_flow._native':
            raise ModuleNotFoundError('test: native extension absent', name=fullname)
        if fullname.startswith('omni_flow.control_flow.roles') or fullname.startswith('omni_flow.control_flow_api'):
            raise AssertionError('missing native bindings loaded the historical backend')
sys.meta_path.insert(0, BlockNative())
from omni_flow.control_flow import NativeBindingsUnavailable
launch = importlib.import_module('omni_flow.deploy.launch.launch')
cli = importlib.import_module('omni_flow.deploy.launch.cli')
worker = importlib.import_module('omni_flow.deploy.launch.worker')
shell = importlib.import_module('omni_flow.deploy.launch.shell_role')
side_effects = []
def forbidden(*args, **kwargs):
    side_effects.append(True); raise AssertionError('native check ran after resource allocation')
launch.initialize_ray = launch.parse_resource_config = forbidden
cli.start_daemon = forbidden
worker.subprocess.Popen = forbidden
shell.subprocess.Popen = forbidden
try: launch.launch('unused.py', 'unused.yaml')
except NativeBindingsUnavailable: pass
else: raise AssertionError('programmatic launch ignored missing native extension')
for mode in ('--daemon', '--no-daemon'):
    result = CliRunner().invoke(cli.cli, ['serve', '--graph-config', 'unused.py',
        '--resource-config', 'unused.yaml', '--resource-group', 'test', mode])
    assert isinstance(result.exception, NativeBindingsUnavailable), result.exception
factory = worker.ClassWithInitArgs(forbidden)
try: factory()
except NativeBindingsUnavailable: pass
else: raise AssertionError('worker factory ignored missing native extension')
group = object.__new__(worker.RayWorkerGroup)
try: group._create_actor('actor', 0, {})
except NativeBindingsUnavailable: pass
else: raise AssertionError('worker allocated an actor without native bindings')
actor_class = shell.ShellRoleActor
try: actor_class('shell', 'unused.sh', {})
except NativeBindingsUnavailable: pass
else: raise AssertionError('shell actor spawned a subprocess without native bindings')
assert side_effects == []
''')


def test_cli_and_programmatic_launch_remove_backend_selection(monkeypatch):
    launch = importlib.import_module('omni_flow.deploy.launch.launch')
    cli = importlib.import_module('omni_flow.deploy.launch.cli')
    assert 'control_flow_backend' not in inspect.signature(launch._launch_impl).parameters
    assert all(parameter.name != 'control_flow_backend' for parameter in cli.serve.params)

    def forbidden(*args, **kwargs):
        raise AssertionError('an unsupported CLI option started a service')

    monkeypatch.setattr(cli, 'start_daemon', forbidden)
    monkeypatch.setattr(launch, 'parse_resource_config', forbidden)
    result = CliRunner().invoke(cli.cli, ['serve', '--control-flow-backend', 'python',
        '--graph-config', 'unused.py', '--resource-config', 'unused.yaml'])
    assert result.exit_code == 2
    assert 'No such option' in result.output and '--control-flow-backend' in result.output
    with pytest.raises(TypeError, match='control_flow_backend'):
        launch.launch('unused.py', 'unused.yaml', control_flow_backend='python')


def test_worker_environment_does_not_inject_a_backend_choice(monkeypatch):
    from omni_flow.deploy.launch.worker import NodeBundle, PlacementGroupInfo, build_bundle_env
    monkeypatch.setenv('OMNI_FLOW_CONTROL_FLOW_BACKEND', 'python')
    bundle = NodeBundle(node_idx=0, node_id='node', accelerator_ids=[],
                        local_accelerator_ids=[], num_accelerators=0, bundle_index=0)
    placement = PlacementGroupInfo(pg=None, bundles=[bundle], num_nodes=1, accelerators_per_node=0)
    env = build_bundle_env(placement, 0, [], 'worker', '127.0.0.1', '12345',
                           0, 1, 'worker_0', '/tmp/worker.log',
                           mm_env_by_bundle={0: {'__OMNI_FLOW_MM_NAME__': 'node_mm'}})
    assert 'OMNI_FLOW_CONTROL_FLOW_BACKEND' not in env
    assert env['__OMNI_FLOW_MM_NAME__'] == 'node_mm'
    assert env['OMNI_FLOW_MASTER_PORT'] == '12345'
    assert env['OMNI_FLOW_NODE_WORLD_SIZE'] == '1'


def test_historical_python_role_class_is_rejected_before_import():
    _run_python('''
import importlib, importlib.abc, sys
class BlockHistorical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('omni_flow.control_flow.roles') or fullname.startswith('omni_flow.control_flow_api'):
            raise AssertionError('launcher imported the historical backend')
sys.meta_path.insert(0, BlockHistorical())
launch = importlib.import_module('omni_flow.deploy.launch.launch')
try: launch._resolve_role_class('omni_flow.control_flow.roles.role.RoleImpl')
except ImportError as error:
    assert 'historical Python control-flow backend cannot be used for deployment' in str(error)
else: raise AssertionError('historical role class was accepted for production')
''')
