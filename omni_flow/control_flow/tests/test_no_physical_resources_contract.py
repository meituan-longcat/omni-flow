"""Startup-only SDK contracts; these tests do not simulate MM completion."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
ROLE = ROOT / 'omni_flow/control_flow/sdk/role.py'


def contract():
    spec = importlib.util.spec_from_file_location(
        '_no_resource_hooks', ROOT / 'omni_flow/utils/native_runtime/hook_adapters.py')
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    tree = ast.parse(ROLE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NullMemoryManager')
    final = next(n for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == '_DEFAULT_NULL_FINAL_HANDLE' for t in n.targets))
    calls = []

    class NativeBinding:
        def request_service(self):
            calls.append('request')
            return 'native-request-capsule'

        def cleanup_service(self):
            calls.append('cleanup')
            return 'native-cleanup-capsule'

        def global_params_final_handle(self):
            calls.append('startup-final')

    namespace = {'native': lambda: SimpleNamespace(NoPhysicalResources=NativeBinding),
                 'is_default_hook': hooks.is_default_hook}
    exec(compile(ast.Module(body=[cls, final], type_ignores=[]), str(ROLE), 'exec'), namespace)
    return namespace['NullMemoryManager'], calls


def test_default_exports_native_services_without_python_request_methods():
    cls, calls = contract()
    memory = cls()
    assert memory.native_request_service() == 'native-request-capsule'
    assert memory.native_control_service() == 'native-request-capsule'
    assert memory.native_admission_service() == 'native-request-capsule'
    assert memory.native_cleanup_service() == ('native-cleanup-capsule', None)
    memory.global_params_final_handle()
    assert calls == ['request', 'request', 'request', 'cleanup', 'startup-final']
    for name in ('release_tmp_cache', 'release_tmp_cache_async', 'begin_request_async',
                 'finish_request_async', 'get_real_tensor', 'wait_disconnect_async'):
        assert not hasattr(memory, name)


@pytest.mark.parametrize('name', ['release_tmp_cache', 'release_tmp_cache_async',
                                 'finish_request_async', 'get_real_tensor',
                                 'wait_disconnect_async', 'global_params_final_handle'])
@pytest.mark.parametrize('binding', ['inherited', 'instance'])
def test_actual_business_resource_override_fails_before_service_export(name, binding):
    cls, calls = contract()

    def custom(*args, **kwargs):
        raise AssertionError('unsupported cleanup must not be silently ignored')

    if binding == 'inherited':
        with pytest.raises(TypeError, match=name):
            type('Custom', (cls,), {name: custom})()
    else:
        memory = cls()
        setattr(memory, name, custom)
        with pytest.raises(TypeError, match=name):
            cls.native_request_service(memory)
    assert calls == []


def test_missing_startup_binding_is_rejected_without_lazy_python_fallback():
    cls, calls = contract()
    memory = cls.__new__(cls)
    with pytest.raises(TypeError, match='not initialized'):
        cls.native_request_service(memory)
    assert calls == []


def test_role_never_replaces_false_y_explicit_memory_or_queries_each_request():
    source = ast.parse(ROLE.read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'RoleImpl')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    assignments = [n.value for n in ast.walk(init) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and t.attr == 'memory_manager' for t in n.targets)]
    assert any(isinstance(n, ast.IfExp) and isinstance(n.test, ast.Compare)
               and isinstance(n.test.ops[0], ast.IsNot) for n in assignments)
    calls = [(method.name, n) for method in cls.body if isinstance(method, ast.FunctionDef)
             for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == 'memory_has_physical_resources']
    assert [name for name, _ in calls] == ['_bind_native_memory_resources']
