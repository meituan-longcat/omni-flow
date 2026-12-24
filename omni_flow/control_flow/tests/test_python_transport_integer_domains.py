"""Public DTO, wire and canonical-route integer domains match Python values."""
from test_python_roles import BLOCK_OLD, run_python
import pytest


def test_injected_route_resolver_preserves_large_ordinal_query():
    run_python(BLOCK_OLD + f'''
import asyncio
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role import _ServiceRouteResolver
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.transport import Endpoint
seen = []
class Registry:
    def get_route_path(self, session, query, *args, **kwargs):
        seen.append(query['worker']['worker.run'][1])
        return {{'worker':{{'worker.run':[]}}}}
role = SimpleNamespace(name='entry', plans={{}}, server_register=Registry())
resolver = _ServiceRouteResolver(role, Endpoint('entry','entry','boot'))
async def check():
    ordinal = 2**80
    try:
        await resolver.resolve_candidate(RequestKey('s','g'), 'worker.run', ordinal)
    except RuntimeError as error:
        assert str(error) == 'no route candidate for worker.run#' + str(ordinal)
    else:
        raise AssertionError('empty inventory unexpectedly resolved')
    assert seen == [ordinal+1]
asyncio.run(check())
''')


def test_transport_codec_and_canonical_routes_preserve_large_python_integers():
    run_python(BLOCK_OLD + '''
import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import DataEvent
from omni_flow.control_flow.sdk.protocol import PathToken, RequestKey, delivery_id, event_id
from omni_flow.control_flow.sdk.transport import Endpoint, MessageFamily, RouteKey
from omni_flow.control_flow.sdk.transport import TransportWireCodec
from omni_flow.control_flow.sdk.transport import CanonicalRouteCache
fixture = ast.parse(Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_transport_codec_routing.py').read_text())
fixture = next(node for node in fixture.body if isinstance(node, ast.FunctionDef) and node.name == 'data')
exec(compile(ast.Module(body=[fixture], type_ignores=[]), 'original_fixture.py', 'exec'), globals())
codec = TransportWireCodec()
for field, value in [('port', 2**80), ('port', -1), ('dp_idx', 2**80), ('dp_idx', -(2**80))]:
    endpoint = Endpoint('worker', 'instance', 'boot', **{field:value})
    assert getattr(endpoint, field) == value
    assert json.loads(endpoint.address_json)[field] == value
    wire = codec.encode(data(), family=MessageFamily.DATA, graph_id='graph', target_node='B',
                        sender_boot_id='sender', target_boot_id='boot', origin=endpoint)
    assert getattr(codec.decode(wire, local_boot_id='boot').origin, field) == value
assert RouteKey('node', 2**80).storage_key == 'node#' + str(2**80)
class Resolver:
    def __init__(self): self.ordinals = []
    async def resolve_candidate(self, request, node, ordinal):
        self.ordinals.append(ordinal)
        return Endpoint('worker', 'instance-' + str(ordinal), 'boot', port=1, dp_idx=-(2**80))
class Installer:
    async def install_route(self, request, route, candidate):
        assert route.ordinal in (0, 2**80, 2**80+1)
        return SimpleNamespace(cancelled=False, endpoint=candidate)
async def check():
    resolver = Resolver()
    cache = CanonicalRouteCache(resolver, Installer())
    request = RequestKey('large-route', 'graph')
    for ordinal in (0, 2**80, 2**80+1):
        owner = await cache.resolve(request, 'node', ordinal)
        assert owner.dp_idx == -(2**80)
        assert cache.peek(request, 'node', ordinal) == owner
        assert await cache.resolve(request, 'node', ordinal) == owner
    assert resolver.ordinals == [0, 2**80, 2**80+1]
    assert {key.ordinal for key in cache._routes[request]} == {0, 2**80, 2**80+1}
    assert not cache._pending
    assert cache.cleanup_request(request) == 3
    assert not cache._routes
asyncio.run(check())
''')
