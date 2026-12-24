"""Unchanged injected SDK route probe assertions, with native singleflight."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('name', [
    'test_service_route_resolver_verifies_each_registered_incarnation_once',
    'test_service_route_resolver_retries_malformed_local_ipc_status_over_tcp',
    'test_service_route_resolver_supports_legacy_four_tuple_registry',
    'test_service_route_resolver_validates_two_replicas_independently',
    'test_service_route_resolver_keeps_dp_slot_when_verification_is_cached',
    'test_service_route_resolver_revalidates_restarted_incarnation',
])
def test_original_sdk_resolver_assertions(name):
    run_python(BLOCK_OLD + f'''
import ast, asyncio, pytest
from pathlib import Path
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role_transport import _ServiceRouteResolver
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.tests.compat_imports import rewrite_sdk_layout
tree=ast.parse(rewrite_sdk_layout(Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_roles_facade.py').read_text().replace('omni_flow.control_flow.','omni_flow.control_flow.').replace('omni_flow.control_flow.discovery.utils','omni_flow.control_flow._native')))
node=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=={name!r})
exec(compile(ast.Module(body=[node],type_ignores=[]),'<original SDK resolver assertion>','exec'))
globals()[{name!r}]()
''')
