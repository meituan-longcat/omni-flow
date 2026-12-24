"""Startup contracts from the actual SDK methods, without loading an extension.

These tests cover binding/rejection only. They do not simulate native request
admission, cleanup, cancellation or a physical resource completion receipt.
"""
import ast
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
ROLE = ROOT / 'omni_flow/control_flow/sdk/role.py'


def role_contract():
    spec = importlib.util.spec_from_file_location(
        '_initialization_hook_identity', ROOT / 'omni_flow/utils/native_runtime/hook_adapters.py')
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    source = ast.parse(ROLE.read_text(), filename=str(ROLE))
    role = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'RoleImpl')
    selected = {'_bind_lease_factory', '_lease_factory', '_validate_native_request_registry'}
    methods = [node for node in role.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    assert len(methods) == len(selected)
    namespace = {'is_default_hook': hooks.is_default_hook}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(ROLE), 'exec'), namespace)

    def groups(*args, **kwargs):
        raise AssertionError('startup must not enter a Python resource scope')

    def session(*args, **kwargs):
        raise AssertionError('startup must not enter a Python resource scope')

    namespace.update(_DEFAULT_BIND_LEASE_FACTORY=namespace['_bind_lease_factory'],
                     _DEFAULT_LEASE_FACTORY=namespace['_lease_factory'],
                     _DEFAULT_GLOBAL_GROUPS_LIFECYCLE=groups,
                     _DEFAULT_SESSION_LIFECYCLE=session)
    methods = {name: namespace[name] for name in selected}
    methods.update(_global_param_groups_lifecycle=groups,
                   _session_global_params_lifecycle=session)
    cls = type('RoleLeaseContract', (), methods)
    return cls, namespace


@pytest.mark.parametrize('scope,resources', [
    ('request', []), ('request', [(['kv', 'history'], [])]),
    ('session', []), ('session', [([], [])]),
])
def test_default_binding_supplies_no_python_lease_callbacks(scope, resources):
    role_type, _ = role_contract()
    role = role_type()
    role.memory_manager = SimpleNamespace(global_params_scope=scope)
    assert role._bind_lease_factory(resources) is None


@pytest.mark.parametrize('name', ['_bind_lease_factory', '_lease_factory', '_global_param_groups_lifecycle',
                                 '_session_global_params_lifecycle'])
@pytest.mark.parametrize('binding', ['inherited', 'instance', 'wraps'])
@pytest.mark.parametrize('scope,resources', [('request', []), ('session', [([], [])])])
def test_actual_resource_override_is_rejected_even_for_empty_resources(name, binding, scope, resources):
    base, _ = role_contract()
    called = []

    def custom(*args, **kwargs):
        called.append(True)
        raise AssertionError('unsupported cleanup must fail before request admission')

    if binding == 'wraps':
        custom = functools.wraps(getattr(base, name))(custom)
    parent = type('Parent', (base,), {name: custom} if binding != 'instance' else {})
    role = type('Role', (parent,), {})()
    if binding == 'instance':
        setattr(role, name, custom)
    role.memory_manager = SimpleNamespace(global_params_scope=scope)
    with pytest.raises(TypeError, match=name + ' Python override is unsupported'):
        base._bind_lease_factory(role, resources)
    assert called == []


@pytest.mark.parametrize('name', ['_bind_lease_factory', '_lease_factory', '_global_param_groups_lifecycle',
                                 '_session_global_params_lifecycle'])
def test_async_resource_hook_is_not_silently_bypassed(name):
    base, _ = role_contract()

    async def custom(*args, **kwargs):
        raise AssertionError('startup must reject, not schedule a Python lease task')

    for attribute in (name, name + '_async'):
        role = type('Role', (base,), {attribute: custom})()
        role.memory_manager = SimpleNamespace(global_params_scope='request')
        with pytest.raises(TypeError, match=attribute):
            base._bind_lease_factory(role, [])


def test_session_resources_and_old_synchronous_factory_fail_explicitly():
    base, _ = role_contract()
    role = base()
    role.memory_manager = SimpleNamespace(global_params_scope='session')
    with pytest.raises(TypeError, match='session-scoped Python parameter leases are unsupported'):
        role._bind_lease_factory([(['kv'], [])])
    for scope in ('request', 'session'):
        role.memory_manager.global_params_scope = scope
        with pytest.raises(TypeError, match='synchronous Python lease API is unsupported'):
            role._lease_factory(object(), [])


def test_request_registry_accepts_only_the_native_type_or_explicit_absence():
    base, namespace = role_contract()

    class NativeRegistry:
        pass

    namespace['native'] = lambda: SimpleNamespace(NativeServiceRegistry=NativeRegistry)
    role = base()
    for value in (None, NativeRegistry()):
        role.server_register = value
        assert role._validate_native_request_registry() is value
    role.server_register = SimpleNamespace(register_cancel_graph_call=lambda *args: None)
    with pytest.raises(TypeError, match='Python registry callbacks are unsupported'):
        role._validate_native_request_registry()


def test_real_engine_and_origin_constructors_do_not_supply_lease_callbacks():
    source = ast.parse(ROLE.read_text(), filename=str(ROLE))
    role = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'RoleImpl')
    expected = {'_configure_native_engine': 'set_role_boundary', '_native_origin_plan': 'GraphStartPlan'}
    for method, symbol in expected.items():
        body = next(node for node in role.body if isinstance(node, ast.FunctionDef) and node.name == method)
        calls = [node for node in ast.walk(body) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == symbol]
        assert len(calls) == 1
        assert not ({'lease_factory', 'lease_cancel'} & {keyword.arg for keyword in calls[0].keywords})
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == '_bind_lease_factory' for node in ast.walk(body))
