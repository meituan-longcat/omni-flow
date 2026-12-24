"""Retired SDK subscriber entry points fail before request admission.

Physical preload ownership now uses the real native request path. Its MM/ABI
regression is tests/service_process/native_sdk.rs::
native_preload_subscriber_abi_deduplicates_and_request_release_drains in Data Flow;
these extension-free tests prove only SDK startup rejection and API removal.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ROLE = ROOT / 'omni_flow/control_flow/sdk/role.py'
OLD_HOOKS = ('_register_preload_subscribers', '_unregister_preload_subscribers',
             '_resolve_and_register_remote_addrs', '_release_preload_subscribers')


def preload_contract():
    source = ast.parse(ROLE.read_text(), filename=str(ROLE))
    role = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'RoleImpl')
    method = next(node for node in role.body if isinstance(node, ast.FunctionDef)
                  and node.name == '_validate_native_preload_binding')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(ROLE), 'exec'), namespace)
    return type('PreloadContract', (), {'validate': namespace[method.name]})


def test_default_role_needs_no_separate_preload_registry():
    preload_contract()().validate()


@pytest.mark.parametrize('name', OLD_HOOKS)
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('binding', ['inherited', 'instance'])
def test_custom_preload_state_is_rejected_not_silently_ignored(name, asynchronous, binding):
    called = []
    def callback(*args, **kwargs):
        called.append(True)
        raise AssertionError('unsupported business cleanup must not be invoked or bypassed')
    attribute = name + ('_async' if asynchronous else '')
    base = preload_contract()
    parent = type('Parent', (base,), {attribute: callback} if binding == 'inherited' else {})
    role = type('Role', (parent,), {})()
    if binding == 'instance':
        setattr(role, attribute, callback)
    with pytest.raises(TypeError, match=attribute + ' Python override is unsupported'):
        role.validate()
    assert called == []


def test_sdk_exports_no_python_preload_io_or_refcount_api():
    resources = ROOT / 'omni_flow/control_flow/sdk/resources.py'
    source = ast.parse(resources.read_text(), filename=str(resources))
    names = {node.name for node in source.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in ('initialize_preload_subscribers', 'register_preload_subscribers',
                 'register_preload_subscribers_async', 'unregister_preload_subscribers',
                 'unregister_preload_subscribers_async', 'resolve_and_register_remote_addrs'):
        assert name not in names
    role = next(node for node in ast.parse(ROLE.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == 'RoleImpl')
    functions = {node.name: node for node in role.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert not set(OLD_HOOKS) & functions.keys()
    initializer = functions['__init__']
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == '_validate_native_preload_binding' for node in ast.walk(initializer))
    for node in ast.walk(role):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'RoleLifecycle':
            assert len(node.args) == 4
            assert not {'preloads', 'native_preloads'} & {kw.arg for kw in node.keywords}
