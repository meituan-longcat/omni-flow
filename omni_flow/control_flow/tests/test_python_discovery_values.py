"""Exact Python SDK value conversion; routing and lifetime decisions are native."""
from test_python_roles import BLOCK_OLD, run_python


def test_sdk_thread_join_waits_for_callback_and_observes_its_exit():
    run_python(BLOCK_OLD + '''
import threading
from omni_flow.control_flow import native
entered, release, joined = (threading.Event() for _ in range(3))
class Owner:
    def _heartbeat(self):
        entered.set()
        assert release.wait(5)
        raise SystemExit()  # Ends this SDK worker without another interval.
owner = Owner()
registry = native().RedisSDKRegistry(owner, {'heartbeat_interval': 60})
worker, query = registry.start()
assert query is None and entered.wait(5)
worker.join(timeout=0)
assert worker.is_alive(), 'an unfinished callback must remain owned'
def join():
    worker.join(timeout=5)
    joined.set()
waiter = threading.Thread(target=join)
waiter.start()
try:
    assert not joined.wait(0.02)
    release.set()
    assert joined.wait(2), 'completion notification was lost'
    assert not worker.is_alive()
    worker.join(timeout=0)
finally:
    release.set()
    waiter.join(6)
    registry.stop()
''')


def test_public_role_metadata_preserves_python_values_and_existing_identity():
    run_python(BLOCK_OLD + '''
from collections import UserDict
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
class Value:
    def __deepcopy__(self, memo):
        raise AssertionError('metadata must not deepcopy business values')
value = Value()
large = 2**80
data = UserDict(name=value, ip=value, port=large, instance_id=value,
                dp_size=large, node_world_size=large, node_rank=large,
                heartbeat_ts=large, boot_id=value, ignored=value)
meta = RoleMeta.from_dict(data)
assert meta.name is value and meta.ip is value and meta.instance_id is value
assert meta.boot_id is value and meta.port == large and meta.dp_size == large
assert meta.node_rank == large and meta.node_world_size == large
assert not hasattr(meta, 'ignored')
assert RoleMeta.from_dict(None) is None
assert RoleMeta.from_json(None) is None
assert RoleMeta.from_dict(meta) is meta and RoleMeta.from_json(meta) is meta
output = meta.to_dict()
assert output['name'] is value and output['boot_id'] is value
assert output['port'] == large and output['dp_size'] == large
assert output is not data
try: RoleMeta.from_dict({'name': 'missing required fields'})
except TypeError: pass
else: raise AssertionError('missing fields were silently synthesized')
class Overridden(RoleMeta):
    @classmethod
    def from_dict(cls, data): return value
assert Overridden.from_json({'unknown': value}) is value
''')


def test_public_role_health_reads_only_status_and_heartbeat_with_python_arithmetic():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
large = 2**80
opaque = object()
meta = RoleMeta(opaque, opaque, large, opaque, large, node_world_size=opaque,
                node_rank=opaque, heartbeat_ts=large, boot_id=opaque)
assert meta.is_healthy(large, 0)
assert meta.is_healthy(large + 1, 1)
assert not meta.is_healthy(large + 2, 1)
meta.heartbeat_ts = float('nan')
assert meta.is_healthy(0)
meta.heartbeat_ts = None
assert not meta.is_healthy(opaque, opaque)
meta.heartbeat_ts = opaque
meta.status = 'dead'
assert not meta.is_healthy(opaque, opaque)
failure = ValueError('actual Python clock failed')
class Clock:
    def __sub__(self, heartbeat):
        assert heartbeat is opaque
        raise failure
meta.status = 'healthy'
try: meta.is_healthy(Clock())
except ValueError as error: assert error is failure
else: raise AssertionError('clock failure was hidden or converted')
''')


def test_role_metadata_subclass_uses_existing_recursive_dataclass_sdk():
    run_python(BLOCK_OLD + '''
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import torch
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
from omni_flow.control_flow.tests.discovery_diagnostics.conversion import dict_to_dataclass
@dataclass
class Detail:
    dtype: torch.dtype = torch.float32
    value: Any = None
@dataclass
class ExtendedMeta(RoleMeta):
    detail: Optional[Detail] = None
    details: List[Detail] = field(default_factory=list)
    indexed: Dict[Tuple[str, int], Detail] = field(default_factory=dict)
opaque = object()
data = dict(name='worker', ip='127.0.0.1', port=2**80, instance_id='i', dp_size=1,
            detail={'dtype': 'torch.float16', 'value': opaque, 'ignored': opaque},
            details=[{'dtype': 'torch.int64', 'value': opaque}, None],
            indexed={'part\\x1f2': {'dtype': 'torch.float64', 'value': opaque}},
            unknown=opaque)
expected = dict_to_dataclass(data, ExtendedMeta)
actual = ExtendedMeta.from_dict(data)
assert actual == expected
assert isinstance(actual.detail, Detail) and actual.detail.dtype is torch.float16
assert actual.detail.value is opaque and not hasattr(actual.detail, 'ignored')
assert isinstance(actual.details[0], Detail) and actual.details[0].dtype is torch.int64
assert actual.details[0].value is opaque and actual.details[1] is None
assert list(actual.indexed) == [('part', 2)]
assert actual.indexed[('part', 2)].dtype is torch.float64
assert actual.indexed[('part', 2)].value is opaque
assert actual.port == 2**80 and not hasattr(actual, 'unknown')
assert ExtendedMeta.from_dict(None) is None
assert ExtendedMeta.from_dict(actual) is actual
assert ExtendedMeta.from_json(actual) is actual
assert ExtendedMeta.from_json(data) == expected
serialized = actual.to_dict()
assert serialized['detail']['dtype'] == 'torch.float16'
assert serialized['detail']['value'] is opaque
assert serialized['indexed']['part\\x1f2']['dtype'] == 'torch.float64'
assert data['detail']['dtype'] == 'torch.float16' and isinstance(data['detail'], dict)
''')


def test_affinity_preserves_actual_python_container_types_and_custom_str():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.tests.discovery_diagnostics.register import _resolve_route_key
class Value:
    def __str__(self): return 'custom affinity'
values = [{'a': [True, None, {'x': "a'b"}]}, ('x', 1, False, None),
          ['x', 1, False, None], '\\u200b\\u00a0', Value(), 1e-7, 1e20, 2**128]
for value in values:
    metadata = {'meta': {'key': value}}
    assert _resolve_route_key('req.meta.key', metadata, 's') == str(value)
assert _resolve_route_key('req.meta.missing', {'meta': {}}, ('s', 1)) == str(('s', 1))
assert _resolve_route_key('req.meta.key', {'meta': {'key': None}}, 's') == 's'
''')


def test_registry_affinity_uses_sdk_object_before_json_roundtrip():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.tests.discovery_diagnostics.register import ServiceRegistry
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
from omni_flow.control_flow.sdk.graph import KeyedLoadBalance
from omni_flow.control_flow.sdk.protocol import RequestKey
class Value:
    def __str__(self): return 'business object affinity'
class Strategy:
    def __init__(self): self.seen = []
    def balance(self, session, count):
        self.seen.append(session)
        return [('127.0.0.1', 8123, 0, None)]
strategy = Strategy()
registry = ServiceRegistry.__new__(ServiceRegistry)
registry._redis = object()
registry.get_roles_by_name = lambda name: {
    'i': RoleMeta(name, '127.0.0.1', 8123, 'i', 1)}
registry._load_role_from_redis = registry.get_roles_by_name
registry._make_strategy = lambda *args, **kwargs: strategy
query = {'r': {'r.run': (KeyedLoadBalance('req.meta.key'), 1)}}
for value in [('tuple', None), ['list', True], {'dict': None}, Value()]:
    metadata = {'meta': {'key': value}}
    original = {'meta': {'key': value}}
    result = registry.get_route_path('s', query, request_meta=metadata,
                                     request_key=RequestKey('s', 'g'))
    assert result == {'r': {'r.run': [('127.0.0.1', 8123, 0, None)]}}
    assert strategy.seen[-1] == str(value)
    assert metadata == original and metadata['meta']['key'] is value
''')


def test_endpoint_probe_retains_python_string_and_mapping_contract():
    run_python(BLOCK_OLD + '''
import asyncio
from collections import UserDict
from types import SimpleNamespace
from omni_flow.control_flow.sdk.role_transport import _ServiceRouteResolver
from omni_flow.control_flow.sdk.transport import Endpoint
class Http:
    async def send_request(self, **kwargs): return self.status
http = Http()
endpoint = Endpoint('r', 'i', '', '127.0.0.1', 1, '', None)
resolver = _ServiceRouteResolver(SimpleNamespace(http_server=http), endpoint)
async def main():
    for boot, instance in [(42, 17), (('b', None), ['i', True]), ('b', 0)]:
        http.status = UserDict(capabilities=['token-path/v1'], boot_id=boot,
                               instance_id=instance, ignored=object())
        assert await resolver._probe_candidate(endpoint) == (str(instance or 'i'), str(boot))
    http.status = {'error': {'busy': True}, 'result': {'capabilities': None}}
    try: await resolver._probe_candidate(endpoint)
    except RuntimeError as error: assert str(error) == str({'busy': True})
    else: raise AssertionError('valid SDK error was ignored')
asyncio.run(main())
''')


def test_huge_finite_sdk_thread_waits_remain_stoppable():
    run_python(BLOCK_OLD + '''
import json, threading
from omni_flow.control_flow import native
class Owner:
    def __init__(self): self.seen = threading.Event()
    def _heartbeat(self): self.seen.set()
owner = Owner()
registry = native().RedisSDKRegistry(owner, {'heartbeat_interval': 1e300})
heartbeat, query = registry.start()
assert owner.seen.wait(2) and query is None
heartbeat.join(-1)
assert heartbeat.is_alive()
joined = threading.Event()
waiter = threading.Thread(target=lambda: (heartbeat.join(1e300), joined.set()))
waiter.start()
registry.stop()
waiter.join(2)
assert joined.is_set() and not heartbeat.is_alive()
''')


def test_injected_topology_callback_can_read_strategy_view_and_retry_failure():
    run_python(BLOCK_OLD + '''
from concurrent.futures import ThreadPoolExecutor
from omni_flow.control_flow.tests.discovery_diagnostics.register import ServiceRegistry
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
from omni_flow.control_flow.sdk.graph import RoundRobinLoadBalance
registry = ServiceRegistry.__new__(ServiceRegistry)
registry._redis = object()
size = [1]
registry.get_roles_by_name = lambda name: {
    'i': RoleMeta(name, '127.0.0.1', 8123, 'i', size[0])}
registry._load_role_from_redis = registry.get_roles_by_name
failure = ValueError('injected topology failure')
class Strategy:
    def __init__(self): self.seen = []
    def balance(self, session, count): return [('127.0.0.1', 8123, 0, None)]
    def update_role(self, replicas):
        view = registry._lb_strategies['r']['r.run']
        assert next(iter(view.values())) is self
        self.seen.append(replicas['i'].dp_size)
        if len(self.seen) == 1: raise failure
strategy = Strategy()
registry._make_strategy = lambda *args, **kwargs: strategy
query = {'r': {'r.run': (RoundRobinLoadBalance(), 1)}}
registry.get_route_path('s', query)
size[0] = 2
try: registry.get_route_path('s', query)
except ValueError as error: assert error is failure
else: raise AssertionError('original callback failure was lost')
registry.get_route_path('s', query)
registry.get_route_path('s', query)
assert strategy.seen == [2, 2]
size[0] = 3
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(registry.get_route_path, 's', query) for _ in range(4)]
    for future in futures: future.result(timeout=5)
assert strategy.seen == [2, 2, 3]
''')


def test_oversized_stale_affinity_records_keep_exact_cleanup_keys():
    run_python(BLOCK_OLD + '''
from unittest.mock import MagicMock
from omni_flow.control_flow.tests.discovery_diagnostics.load_balance_strategy import KeyedLoadBalanceStrategy
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
for field in ('port','dp'):
    redis = MagicMock()
    redis.scan.return_value = (0,[])
    scripts = [MagicMock(return_value=1) for _ in range(3)]
    redis.register_script.side_effect = scripts
    strategy = KeyedLoadBalanceStrategy({},role_name='worker',interface='iface',redis_client=redis)
    port = 2**80 if field == 'port' else 8123
    dp = 2**80 if field == 'dp' else 0
    key = 'omni:lb:sess:worker:iface:old'
    redis.hmget.return_value = ['127.0.0.1',str(port),str(dp)]
    assert strategy.balance('old',1) is None
    assert scripts[1].call_args.kwargs['keys'] == [
        key,f'omni:lb:sess_cnt:worker:iface:127.0.0.1:{port}:{dp}'
    ]
    strategy.release_session('old')
    assert scripts[2].call_args.kwargs == {
        'keys':[key],'args':['omni:lb:sess_cnt:worker:iface:']
    }
    redis.scan.side_effect = lambda cursor,match,count:(0,[key]) if match.startswith('omni:lb:sess:') else (0,[])
    normal = RoleMeta(name='worker',ip='127.0.0.1',port=8123,instance_id='normal',dp_size=1)
    strategy.update_role({'normal':normal})
    assert redis.delete.call_args.args == (key,)
    redis.pipeline.return_value.set.assert_called_with(
        'omni:lb:sess_cnt:worker:iface:127.0.0.1:8123:0',0
    )
''')


def test_registry_local_dtos_keep_container_overrides_and_json_scalar_rules():
    run_python(BLOCK_OLD + '''
from dataclasses import dataclass
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import RoundRobinLoadBalance, KeyedLoadBalance
from omni_flow.control_flow.sdk.protocol import RequestKey

class Redis:
    def __init__(self): self.writes = []
    def set(self, key, value, **kwargs):
        self.writes.append((key, value, kwargs))
        return True
class Owner:
    def __init__(self): self._redis = Redis()
owner = Owner()
registry = native().RedisSDKRegistry(owner)

class Integer(int):
    def __str__(self): raise AssertionError('local integers use int.__repr__')
    def __repr__(self): raise AssertionError('local integers use int.__repr__')
class ListView(list):
    def __iter__(self): return iter([7, 8])
class TupleView(tuple):
    def __iter__(self): return iter([9, 10])
class DictView(dict):
    def items(self): return [('list', ListView([0])), ['tuple', TupleView((0,))]]
@dataclass
class Metadata:
    count: int

shared = [Integer(5)]
payload = {
    'plain': {'list': [1, None, True], 'tuple': (2, 'value')},
    'view': DictView(hidden='not emitted'),
    'types': [str, int, float],
    'metadata': Metadata(Integer(4)),
    'request': RequestKey('session', 'graph'),
    'strategies': [RoundRobinLoadBalance(), KeyedLoadBalance()],
    'keys': {Integer(3): Integer(7), 2**80: 2**80, None: None,
             float('nan'): 'nan', float('inf'): 'inf', -float('inf'): '-inf'},
    'left': shared, 'right': shared,
}
assert registry.call('set_kv', {'key': 'metadata', 'value': payload, 'ttl': None}) is True
assert owner._redis.writes == [('metadata', {
    'plain': {'list': [1, None, True], 'tuple': [2, 'value']},
    'view': {'list': [7, 8], 'tuple': [9, 10]},
    'types': ['str', 'int', 'float'],
    'metadata': {'count': 4},
    'request': {'session_id': 'session', 'gc_id': 'graph'},
    'strategies': [{'type': 'RoundRobin'}, {'type': 'Keyed',
        'route_key': 'req.session_id', 'keep_sequential_order': False}],
    'keys': {'3': 7, str(2**80): 2**80, 'null': None,
             'NaN': 'nan', 'Infinity': 'inf', '-Infinity': '-inf'},
    'left': [5], 'right': [5],
}, {'ex': None})]
assert payload['left'] is shared and payload['right'] is shared
assert payload['view']['hidden'] == 'not emitted'
assert payload['metadata'].count == 4
''')


def test_registry_recursive_container_iteration_keeps_mutation_and_exception_semantics():
    run_python(BLOCK_OLD + '''
from dataclasses import dataclass
import pytest
from omni_flow.control_flow import native
class Redis:
    def __init__(self): self.values = []
    def set(self, key, value, **kwargs): self.values.append(value); return True
class Owner:
    def __init__(self): self._redis = Redis()
owner = Owner()
registry = native().RedisSDKRegistry(owner)
def write(value):
    return registry.call('set_kv', {'key': 'metadata', 'value': value, 'ttl': None})

@dataclass
class Touch:
    value: int = 7
    def __getattribute__(self, name):
        if name == 'value': object.__getattribute__(self, 'touch')()
        return object.__getattribute__(self, name)
first = Touch()
values = [first]
first.touch = lambda: values.append(9)
assert write(values) is True
assert owner._redis.values[-1] == [{'value': 7}, 9]
second = Touch()
values = [second, 2, 3]
second.touch = lambda: values.pop(1)
assert write(values) is True
assert owner._redis.values[-1] == [{'value': 7}, 3]

changing = Touch()
mapping = {'first': changing, 'second': 2}
changing.touch = lambda: mapping.update(added=3)
with pytest.raises(RuntimeError, match='dictionary changed size during iteration'):
    write(mapping)
assert len(owner._redis.values) == 2

failure = ValueError('business iterator failed')
class BrokenList(list):
    def __iter__(self): raise failure
class BrokenDict(dict):
    def items(self): raise failure
for value in (BrokenList([1]), BrokenDict(value=1)):
    try: write(value)
    except ValueError as error: assert error is failure
    else: raise AssertionError('original iterator exception was lost')
cyclic = []
cyclic.append(cyclic)
with pytest.raises(RecursionError): write(cyclic)
cyclic = {}
cyclic['self'] = cyclic
with pytest.raises(RecursionError): write(cyclic)
assert len(owner._redis.values) == 2
assert write({'after_errors': [1, 2]}) is True
assert owner._redis.values[-1] == {'after_errors': [1, 2]}
''')


def test_strategy_role_iteration_stays_live_and_preserves_python_callback_errors():
    run_python(BLOCK_OLD + '''
import threading
from omni_flow.control_flow.tests.discovery_diagnostics.load_balance_strategy import RoundRobinLoadBalanceStrategy
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
owner = threading.get_ident()
normal = RoleMeta('worker', '127.0.0.1', 8123, 'normal', 1)
strategy = RoundRobinLoadBalanceStrategy({'normal': normal}, object())
class Roles(dict):
    def values(self):
        assert threading.get_ident() == owner
        observed.append('values')
        return super().values()
observed = []
roles = Roles(normal=normal)
class MutatingRole:
    @property
    def dp_size(self):
        assert threading.get_ident() == owner
        roles['new'] = normal
        return 1
    ip, port, ipc_path = normal.ip, normal.port, normal.ipc_path
roles['mutating'] = MutatingRole()
try: strategy.update_role(roles)
except RuntimeError as error: assert 'dictionary changed size during iteration' in str(error)
else: raise AssertionError('dynamic dictionary mutation did not reach its live iterator')
assert observed == ['values']
# Failed conversion must leave the actual native routing state intact.
assert strategy.balance('s', 1) == [('127.0.0.1', 8123, 0, None)]
failure = ValueError('actual role projection failed')
class FailingRole:
    dp_size = 1
    @property
    def ip(self):
        assert threading.get_ident() == owner
        raise failure
try: strategy.update_role({'failing': FailingRole()})
except ValueError as error: assert error is failure
else: raise AssertionError('original projection failure was replaced')
assert strategy.balance('s', 1) == [('127.0.0.1', 8123, 0, None)]
''')


def test_strategy_projects_only_the_original_consumed_role_fields_in_order():
    run_python(BLOCK_OLD + '''
from unittest.mock import MagicMock
import threading
from omni_flow.control_flow.tests.discovery_diagnostics.load_balance_strategy import (
    BalanceStrategy, RoundRobinLoadBalanceStrategy, BroadcastLoadBalanceStrategy,
    KeyedLoadBalanceStrategy)
from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
owner = threading.get_ident()
for kind in ('RoundRobin', 'Broadcast', 'Keyed'):
    redis = MagicMock()
    redis.scan.return_value = (0, [])
    redis.register_script.side_effect = [MagicMock(return_value=1) for _ in range(3)]
    calls = []
    class Role:
        def __getattribute__(self, name):
            assert threading.get_ident() == owner
            if name in ('dp_size', 'ip', 'port', 'ipc_path'):
                calls.append(name)
                return {'dp_size': 1, 'ip': '127.0.0.1', 'port': 8123, 'ipc_path': None}[name]
            raise AssertionError('unconsumed metadata was inspected: ' + name)
    roles = {'i': Role()}
    if kind == 'Keyed':
        strategy = KeyedLoadBalanceStrategy(roles, 'worker', 'iface', redis)
    else:
        cls = RoundRobinLoadBalanceStrategy if kind == 'RoundRobin' else BroadcastLoadBalanceStrategy
        strategy = cls(roles, redis)
    expected = ['dp_size', 'ip', 'port', 'ipc_path'] if kind == 'Broadcast' else ['dp_size', 'ip', 'port', 'dp_size', 'ipc_path']
    assert calls == expected, (kind, calls)
    calls.clear()
    class Inactive:
        def __getattribute__(self, name):
            calls.append(name)
            assert name == 'dp_size', name
            return 0
    strategy.update_role({'inactive': Inactive()})
    assert calls == ['dp_size']
    assert strategy.balance('s', 1) == ([] if kind == 'Broadcast' else None)
    # Existing public metadata may contain arbitrary unconsumed Python values.
    # Neither projection nor iteration may inspect/copy/serialize them.
    class Unconsumed:
        def __str__(self): raise AssertionError('unused metadata converted to text')
        def __deepcopy__(self, memo): raise AssertionError('unused metadata copied')
    meta = RoleMeta('worker', '127.0.0.1', 8123, 'i', 1,
                    node_rank=Unconsumed(), node_world_size=2**80, boot_id=Unconsumed())
    strategy.update_role({'i': meta})
    if kind == 'Keyed':
        # The actual Redis selection primitive supplies the chosen live slot.
        redis.register_script.side_effect = None
        redis.hmget.return_value = ['127.0.0.1', '8123', '0']
    expected_route = -1 if kind == 'Broadcast' else 0
    assert strategy.balance('s', 1) == [('127.0.0.1', 8123, expected_route, None)]
class UnusedRoles:
    def values(self): raise AssertionError('abstract strategy inspected roles')
abstract = BalanceStrategy(UnusedRoles(), object())
try: abstract.update_role(UnusedRoles())
except NotImplementedError: pass
else: raise AssertionError('abstract update unexpectedly succeeded')
''')


def test_native_registry_returns_typed_metadata_and_preserves_native_health_values():
    run_python(BLOCK_OLD + '''
import math
from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry, RoleMeta, RoleRouteCandidate
registry = ServiceRegistry.connect('worker','127.0.0.1',8123,2,boot_id='boot',redis_password='a:/@ ü')
assert not hasattr(registry,'_native') and not hasattr(registry,'_sdk_owner')
meta = registry.current_role_meta()
assert type(meta) is RoleMeta and meta == registry.cur_role_meta
assert (meta.name,meta.ip,meta.port,meta.dp_size,meta.boot_id) == ('worker','127.0.0.1',8123,2,'boot')
assert not meta.is_healthy(1)
registry.set_status('dead')
assert registry.current_role_meta().status == 'dead' and meta.status == 'healthy'
registry.set_dp_size(4)
assert registry.current_role_meta().dp_size == 4
meta.heartbeat_ts = float('nan')
assert meta.is_healthy(0) and math.isnan(meta.to_dict()['heartbeat_ts'])
copy = RoleMeta.from_dict(meta.to_dict())
assert math.isnan(copy.heartbeat_ts)
assert RoleMeta.from_dict(meta) is meta and RoleMeta.from_dict(None) is None
assert RoleMeta.from_dict(dict(name='r',ip='i',port=1,instance_id='x',dp_size=1)).status == 'healthy'
for values in [dict(name=object(),ip='i',port=1,instance_id='x',dp_size=1),
               dict(name='r',ip='i',port=2**80,instance_id='x',dp_size=1)]:
    try: RoleMeta.from_dict(values)
    except (TypeError,OverflowError): pass
    else: raise AssertionError('metadata outside the Rust registry schema was accepted')
candidate = RoleRouteCandidate('r','i','b','127.0.0.1',8123,0)
assert candidate.to_dict() == dict(role='r',instance_id='i',boot_id='b',ip='127.0.0.1',port=8123,dp_idx=0,ipc_path=None)
try: candidate.port = 1
except AttributeError: pass
else: raise AssertionError('route candidate mutated')
registry.stop()
''')


def test_native_registry_discovers_and_routes_through_real_redis():
    run_python(BLOCK_OLD + '''
import socket, subprocess, tempfile, time
import redis
from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry, RoleMeta, RoleRouteCandidate
from omni_flow.control_flow.sdk.graph import RoundRobinLoadBalance, KeyedLoadBalance
from omni_flow.control_flow.sdk.protocol import RequestKey
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
with tempfile.TemporaryDirectory(prefix='native-registry-') as directory:
    process = subprocess.Popen(['redis-server','--bind','127.0.0.1','--port',str(port),
        '--save','','--appendonly','no','--dir',directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    registry = None
    try:
        client = redis.Redis(host='127.0.0.1',port=port,decode_responses=True)
        deadline = time.monotonic()+5
        while True:
            try:
                if client.ping(): break
            except redis.ConnectionError:
                if time.monotonic() >= deadline: raise
                time.sleep(.01)
        registry = ServiceRegistry.connect('worker','127.0.0.1',8123,2,redis_port=port,
            memory_manager_port=8124,memory_manager_ipc_path='ipc://mm',boot_id='boot')
        registry.heartbeat()
        assert type(registry.get_role_meta('worker')) is RoleMeta
        assert registry.get_role_meta('worker').boot_id == 'boot'
        assert list(registry.get_roles_addresses('worker').values()) == ['127.0.0.1:8123']
        assert registry.get_memory_manager_addresses('worker') == [('127.0.0.1',8123)]
        assert registry.batch_get_mm_info([('127.0.0.1',8123)]) == {('127.0.0.1',8123):(8124,'ipc://mm')}
        specs = {'worker':{'worker.run':(RoundRobinLoadBalance(),1)}}
        candidates = registry.get_route_candidates('s',specs,request_key=RequestKey('s','g'))
        candidate = candidates['worker']['worker.run'][0]
        assert type(candidate) is RoleRouteCandidate and candidate.boot_id == 'boot'
        paths = registry.get_route_path('s',specs,request_key=RequestKey('s','g'))
        assert isinstance(paths['worker']['worker.run'][0],tuple), paths
        assert paths['worker']['worker.run'][0][:2] == ('127.0.0.1',8123), paths
        keyed = {'worker':{'worker.run':(KeyedLoadBalance(input_key_name='hash_id'),1)}}
        first = registry.get_route_path('a',keyed,request_meta={'inputs':{'hash_id':2**100}})
        second = registry.get_route_path('b',keyed,request_meta={'inputs':{'hash_id':2**100}})
        assert first == second
        string_key = registry.get_route_path('c',keyed,request_meta={'inputs':{'hash_id':str(2**100)}})
        assert first != string_key
        for metadata in [None, {'inputs':{}}, {'inputs':{'hash_id':True}}, {'inputs':{'hash_id':1.5}}]:
            try: registry.get_route_path('a',keyed,request_meta=metadata)
            except (ValueError, TypeError, RuntimeError): pass
            else: raise AssertionError('invalid input affinity silently accepted')
        integers = [17,-19,2**80,-2**90]
        registry.list_set('integers',integers,30)
        # Historical wire deliberately uses a fixed 63-bit zigzag shift even
        # for arbitrary-precision Python inputs; this migration keeps those bytes.
        unsigned = [(value << 1) ^ (value >> 63) for value in integers]
        expected = [(value >> 1) ^ -(value & 1) for value in unsigned]
        assert registry.list_get('integers',value_type=int) == expected
        assert expected[:2] == integers[:2]
        registry.set_kv('value','payload',30)
        assert registry.get_kv('value') == 'payload'
        async def resident_routes():
            from omni_flow.control_flow import native
            from omni_flow.utils.native_runtime.asyncio import call_native
            # Ordinary hook registration must remain discoverable after the
            # graph route disappears; callers need no second registration path.
            for ttl in (120, 30):
                assert registry.register_cancel_interface('completed', 'old', 'run', '/_cancel_graph_call_', ttl) is False
            assert client.ttl('omni:resident_cancel:completed') >= 119
            client.delete('omni:cancel_gc:completed:old')
            retained = await call_native(registry.get_resident_cancel_interfaces_async, native().NativeCompletionPort,
                session_id='completed', gc_id='old')
            assert len(retained) == 1 and retained[0]['interface'] == 'run'
            assert registry.register_cancel_interface('completed', 'new', 'run', '/_cancel_graph_call_', 120) is False
            assert await call_native(registry.get_resident_cancel_interfaces_async, native().NativeCompletionPort,
                session_id='completed', gc_id='old') == []
            for ttl in (120, 30):
                cancelled = await call_native(registry.retain_cancel_interface_async, native().NativeCompletionPort,
                    session_id='resident', gc_id='g', interface='generate', ttl=ttl)
                assert cancelled is False
            assert client.ttl('omni:resident_cancel:resident') >= 119
            assert client.hlen('omni:resident_cancel:resident') == 1
            # A later longer registration extends the existing lifetime;
            # replacing the route must still preserve its single endpoint key.
            assert await call_native(registry.retain_cancel_interface_async, native().NativeCompletionPort,
                session_id='resident', gc_id='g', interface='generate', ttl=240) is False
            assert client.ttl('omni:resident_cancel:resident') >= 239
            client.persist('omni:resident_cancel:resident')
            assert await call_native(registry.retain_cancel_interface_async, native().NativeCompletionPort,
                session_id='resident', gc_id='g', interface='generate', ttl=120) is False
            assert 119 <= client.ttl('omni:resident_cancel:resident') <= 120
            rows = await call_native(registry.get_resident_cancel_interfaces_async, native().NativeCompletionPort,
                session_id='resident', gc_id='g')
            assert len(rows) == 1 and rows[0]['interface'] == 'generate'
            assert rows[0]['gc_id'] == 'g' and rows[0]['session_id'] == 'resident'
            for session, gc in [('resident', 'other'), ('missing', None)]:
                assert await call_native(registry.get_resident_cancel_interfaces_async, native().NativeCompletionPort,
                    session_id=session, gc_id=gc) == []
            registry.mark_cancelled_graph_call('resident', 'g')
            assert await call_native(registry.retain_cancel_interface_async, native().NativeCompletionPort,
                session_id='resident', gc_id='g', interface='generate', ttl=30) is True
        import asyncio
        asyncio.run(resident_routes())
        registry.register_cancel_graph_call('s','g')
        assert registry.get_cancel_graph_calls('s') == ['g']
        registry.mark_cancelled_graph_call('s','g')
        assert registry.is_cancelled_graph_call('s','g')
    finally:
        if registry is not None: registry.stop()
        process.terminate()
        process.wait(timeout=5)
''')
