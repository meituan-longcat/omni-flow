"""Production callers use the Rust package without a backend selector."""
import ast
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


def test_production_imports_do_not_reach_archived_backend_or_facade():
    assert (ROOT / 'omni_flow/control_flow').is_dir()
    assert not (ROOT / 'omni_flow/control_flow_rust').exists()
    assert not (ROOT / 'omni_flow/control_flow_api').exists()
    legacy_prefixes = (
        'omni_flow.control_flow.graph',
        'omni_flow.control_flow.roles',
        'omni_flow.control_flow.runtime',
        'omni_flow.control_flow.execution',
        'omni_flow.control_flow.discovery',
        'omni_flow.control_flow.transport',
        'omni_flow.control_flow.protocol',
        'omni_flow.control_flow.timeline',
        'omni_flow.control_flow_api',
        'omni_flow.control_flow_rust',
    )
    names = subprocess.check_output(
        ['rg', '--files', 'omni_flow', '-g', '*.py'], cwd=ROOT, text=True,
    ).splitlines()
    violations = []
    for name in names:
        path = Path(name)
        if ('tests' in path.parts
                or path.name.startswith('test_') or path.name.endswith('_test.py')
                or 'tools' in path.parts):
            continue
        tree = ast.parse((ROOT / path).read_text(), filename=name)
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or '']
                if node.module == 'omni_flow':
                    modules += [f'omni_flow.{alias.name}' for alias in node.names]
            for module in modules:
                if any(module == old or module.startswith(old + '.') for old in legacy_prefixes):
                    violations.append((name, node.lineno, module))
    assert not violations, violations


def test_stale_backend_environment_cannot_load_python_control_flow():
    source = '''
import importlib.abc, importlib.util, os, sys
library = os.environ.get('OMNI_FLOW_TEST_NATIVE_LIBRARY')
if library:
    import omni_flow.control_flow as package
    spec = importlib.util.spec_from_file_location('omni_flow.control_flow._native', library)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    package._native = module
class BlockArchived(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in
               ('omni_flow.control_flow_api', 'omni_flow.control_flow_rust',
                'omni_flow.control_flow.roles', 'omni_flow.control_flow.graph',
                'omni_flow.control_flow.runtime', 'omni_flow.control_flow.execution')):
            raise AssertionError('production imported archived control flow: ' + fullname)
sys.meta_path.insert(0, BlockArchived())
from omni_flow.control_flow.sdk.role import RoleImpl
from benchmark.control_flow.roles import ConstantRole, Entry
from benchmark.control_flow import graph
from omni_flow.control_flow.sdk.protocol import RequestKey
assert issubclass(ConstantRole, RoleImpl) and issubclass(Entry, RoleImpl)
assert RequestKey.__module__.startswith('omni_flow.control_flow')
assert not any(name == old or name.startswith(old + '.')
               for old in ('omni_flow.control_flow_api', 'omni_flow.control_flow_rust',
                           'omni_flow.control_flow.roles', 'omni_flow.control_flow.graph')
               for name in sys.modules)
'''
    result = subprocess.run(
        [sys.executable, '-c', source], cwd=ROOT,
        env={**os.environ, 'OMNI_FLOW_CONTROL_FLOW_BACKEND': 'python'},
        text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
