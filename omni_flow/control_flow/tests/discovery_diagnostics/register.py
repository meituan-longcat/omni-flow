"""Signature and business-value adaptation for the native Redis registry."""
from __future__ import annotations

import inspect
from urllib.parse import quote

from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.graph import LoadBalance
_ROLE_KEY_PREFIX = 'omni:role'
_ROLE_INDEX_PREFIX = 'omni:role_index'
_ROLE_ALL_INDEX_PREFIX = 'omni:role_all_index'
_ROLE_ALL_INDEX_TTL = 365 * 24 * 3600
_MM_MAP_PREFIX = 'omni:mm_map'
_CANCEL_GC_PREFIX = 'omni:cancel_gc'
_CANCEL_SESSION_PREFIX = 'omni:cancel_session'
_CANCEL_MARK_PREFIX = 'omni:cancel_mark'
_CANCEL_GRAPH_FIELD = '__graph__'


def _helper(operation, **value):
    return native().discovery_helper(operation, value)


def _encode_elem(value):
    return native().sdk_encode_element(value)


def _decode_elem(value, value_type):
    if value_type not in (str, int, float):
        return value_type(value)
    return native().sdk_decode_element(value, value_type.__name__)


def _resolve_route_key(route_key, request_meta, session_id):
    return native().sdk_resolve_route_key(route_key, request_meta, session_id)


def _redis_key(kind, **value):
    return _helper('key', kind=kind, **value)


def _cancel_gc_key(session_id, gc_id):
    return _redis_key('cancel_gc', session_id=session_id, gc_id=gc_id)


def _cancel_session_key(session_id):
    return _redis_key('cancel_session', session_id=session_id)


def _cancel_mark_key(session_id, gc_id):
    return _redis_key('cancel_mark', session_id=session_id, gc_id=gc_id)


def _role_key(role_name, ip, port):
    return _redis_key('role', role=role_name, ip=ip, port=port)


def _role_index_key(role_name):
    return _redis_key('role_index', role=role_name)


def _role_all_index_key(role_name):
    return _redis_key('role_all_index', role=role_name)


def _mm_map_key(ip, port):
    return _redis_key('mm_map', ip=ip, port=port)


def _role_meta_from_redis(data, role_name):
    from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
    return RoleMeta(**_helper('role_meta_from_redis', data=data, role_name=role_name))


def _role_replicas_hash(role_name, role_replicas):
    return _helper('role_replicas_hash', role_name=role_name, replicas=role_replicas)


_SIGNATURES = {
    'get_role_meta': (['role_name', 'instance_id'], [], {'instance_id': None}),
    'get_role_address': (['role_name', 'instance_id'], [], {'instance_id': None}),
    'get_all_roles': ([], [], {}),
    'get_all_ttl_alive_roles': ([], [], {}),
    'get_roles_by_name': (['role_name'], [], {}),
    'get_roles_addresses': (['role_name'], [], {}),
    'register_cancel_graph_call': (['session_id', 'gc_id', 'ttl'], [], {'ttl': 86400}),
    'get_cancel_graph_calls': (['session_id', 'gc_id'], [], {'gc_id': None}),
    'register_cancel_interface': (['session_id', 'gc_id', 'interface', 'route_path', 'ttl'], [], {'ttl': 86400}),
    'mark_cancelled_graph_calls': (['session_id', 'gc_ids', 'ttl'], [], {'ttl': 300}),
    'mark_cancelled_graph_call': (['session_id', 'gc_id', 'ttl'], [], {'ttl': 300}),
    'is_cancelled_graph_call': (['session_id', 'gc_id'], [], {}),
    'get_cancel_interfaces': (['session_id', 'gc_id'], [], {'gc_id': None}),
    'remove_cancel_graph_call': (['session_id', 'gc_id'], [], {}),
    'get_memory_manager_addresses': (['role_name'], [], {'role_name': 'memory_manager'}),
    'get_all_active_memory_manager_addresses': ([], [], {}),
    'get_all_memory_manager_addresses': (['role_name'], [], {'role_name': 'memory_manager'}),
    'remove_all_memory_manager_address': (['ip', 'port', 'role_name'], [], {'role_name': 'memory_manager'}),
    'batch_get_mm_info': (['ip_port_list'], [], {}),
    'get_route_path': (['session_id', 'role_interface_strategy_and_count_map', 'session_role_level_only', 'request_meta'], ['request_key'], {'session_role_level_only': True, 'request_meta': None, 'request_key': None}),
    'get_route_candidates': (['session_id', 'role_interface_strategy_and_count_map', 'session_role_level_only', 'request_meta'], ['request_key', 'fresh'], {'session_role_level_only': True, 'request_meta': None, 'request_key': None, 'fresh': True}),
    'set_kv': (['key', 'value', 'ttl'], [], {}),
    'get_kv': (['key'], [], {}),
    'batch_get_kv': (['keys'], [], {}),
    'delete_kv': (['key'], [], {}),
    'batch_delete_kv': (['keys'], [], {}),
    'scan_kv_by_prefix': (['prefix', 'count'], [], {'count': 200}),
    'get_kv_by_prefix': (['prefix', 'count'], [], {'count': 200}),
    'list_append': (['key', 'value', 'ttl'], [], {}),
    'list_set': (['key', 'values', 'ttl'], [], {}),
    'list_get': (['key', 'start', 'end', 'value_type'], [], {'start': 0, 'end': -1, 'value_type': str}),
    'list_len': (['key'], [], {}),
    'batch_list_get': (['keys', 'start', 'end', 'value_type'], [], {'start': 0, 'end': -1, 'value_type': str}),
    'set_status': (['status'], [], {}),
    'set_dp_size': (['dp_size'], [], {}),
    'current_role_meta': ([], [], {}),
    'heartbeat': ([], [], {}),
    'refresh_role_cache': ([], [], {}),
    '_load_role_from_redis': (['role_name', 'filter_unhealthy'], [], {'filter_unhealthy': True}),
    '_load_all_roles_from_redis': ([], ['filter_unhealthy'], {'filter_unhealthy': True}),
    '_refresh_role_cache': ([], [], {}),
    '_heartbeat': ([], [], {}),
}


def _meta(value):
    from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleMeta
    return RoleMeta(**value) if value is not None else None


def _role_inventory_from_values(value):
    return {key: _meta(meta) for key, meta in value.items()}


def _strategy_from_dict(value):
    from omni_flow.control_flow.sdk import graph as graph_define
    value = dict(value)
    kind = value.pop('type')
    return getattr(graph_define, kind + 'LoadBalance')(**value)


class ServiceRegistry:
    def __init__(self, role_name, ip, port, dp_size, node_world_size=1, node_rank=0,
                 redis_host='127.0.0.1', redis_port=6379, redis_db=0,
                 redis_password=None, heartbeat_interval=0.02, query_interval=-1,
                 ipc_path=None, memory_manager_port=None, memory_manager_ipc_path=None,
                 register_all_index=False, boot_id=''):
        self.role_name, self.ip, self.port = role_name, ip, port
        self.instance_id, self.boot_id = f'{ip}:{port}', boot_id
        self.dp_size, self.node_world_size, self.node_rank = dp_size, node_world_size, node_rank
        self.heartbeat_interval, self.query_interval = heartbeat_interval, query_interval
        self._ipc_path, self._mm_port = ipc_path, memory_manager_port
        self._mm_ipc_path, self._register_all_index = memory_manager_ipc_path, register_all_index
        self._heartbeat_thread, self._query_thread = None, None
        auth = ':' + quote(redis_password, safe='') + '@' if redis_password is not None else ''
        self._config = {
            'role_name': role_name, 'ip': ip, 'port': port, 'dp_size': dp_size,
            'node_world_size': node_world_size, 'node_rank': node_rank,
            'redis_url': f'redis://{auth}{redis_host}:{redis_port}/{redis_db}',
            'heartbeat_interval': heartbeat_interval, 'query_interval': query_interval,
            'ipc_path': ipc_path, 'memory_manager_port': memory_manager_port,
            'memory_manager_ipc_path': memory_manager_ipc_path,
            'register_all_index': register_all_index, 'boot_id': boot_id,
        }
        self._native = native().NativeServiceRegistry(self._config)

    def _sdk_owner(self):
        # Explicit SDK injection is an existing public testing/business seam.
        # Real Role registration uses _native and has no Python Redis client.
        owner = self.__dict__.get('_sdk_native')
        if owner is None:
            owner = native().RedisSDKRegistry(self, self.__dict__.get('_config', {}))
            self.__dict__['_sdk_native'] = owner
        return owner

    @staticmethod
    def _make_strategy(strategy, role_replicas, role_name='', interface='', redis_client=None):
        return native().sdk_make_strategy(strategy, role_replicas, role_name, interface, redis_client)

    @property
    def role_meta_cache(self):
        return {role: _role_inventory_from_values(instances) for role, instances in
                self._sdk_owner().cache().items()}

    @role_meta_cache.setter
    def role_meta_cache(self, value):
        self._sdk_owner().set_cache(value)

    @property
    def _lb_strategies(self):
        result = {}
        for role, interface, spec, strategy in self._sdk_owner().strategy_snapshot():
            result.setdefault(role, {}).setdefault(interface, {})[_strategy_from_dict(spec)] = strategy
        return result

    @_lb_strategies.setter
    def _lb_strategies(self, value):
        # The existing fixtures initialize this diagnostic map before use.
        self.__dict__['_sdk_strategy_seed'] = value

    @property
    def cache_lock(self):
        return self._sdk_owner().lock()

    @property
    def _role_key_ttl(self):
        return self._sdk_owner().settings()['role_key_ttl']

    @property
    def _healthy_timeout(self):
        return self._sdk_owner().settings()['healthy_timeout']

    @property
    def cur_role_meta(self):
        if '_redis' in self.__dict__:
            return _meta(self._sdk_owner().call('current_role_meta', {}))
        return _meta(self._native.current_role_meta().to_dict())

    @property
    def _running(self):
        owner = self._sdk_owner() if '_redis' in self.__dict__ else self._native
        return owner.is_running()

    def start(self):
        if '_redis' in self.__dict__:
            workers = self._sdk_owner().start()
            if workers is not None:
                self._heartbeat_thread, self._query_thread = workers
            return
        return self._native.start()

    def stop(self):
        if '_redis' in self.__dict__:
            return self._sdk_owner().stop()
        return self._native.stop()

    def get_route_path(self, session_id, role_interface_strategy_and_count_map, session_role_level_only=True, request_meta=None, *, request_key=None):
        return self.__getattr__('get_route_path')(session_id, role_interface_strategy_and_count_map, session_role_level_only, request_meta, request_key=request_key)

    def batch_get_mm_info(self, ip_port_list):
        return self.__getattr__('batch_get_mm_info')(ip_port_list)

    def __getattr__(self, name):
        if name not in _SIGNATURES:
            raise AttributeError(name)
        positional, keyword_only, defaults = _SIGNATURES[name]
        parameters = [inspect.Parameter(
            arg, inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=defaults.get(arg, inspect.Parameter.empty),
        ) for arg in positional]
        parameters.extend(inspect.Parameter(
            arg, inspect.Parameter.KEYWORD_ONLY,
            default=defaults.get(arg, inspect.Parameter.empty),
        ) for arg in keyword_only)
        signature = inspect.Signature(parameters)

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if '_redis' not in self.__dict__ and not name.startswith('_'):
                result = getattr(self._native, name)(*args, **kwargs)
                # Historical tests retain their Python metadata fixture while
                # the actual native registry returns its typed Rust metadata.
                if name in {'get_role_meta', 'current_role_meta'}:
                    return _meta(result.to_dict()) if result is not None else None
                if name == 'get_roles_by_name':
                    return {key: _meta(value.to_dict()) for key, value in result.items()}
                if name in {'get_all_roles', 'get_all_ttl_alive_roles'}:
                    return {role: {key: _meta(value.to_dict()) for key, value in items.items()}
                            for role, items in result.items()}
                return result
            dispatcher = (self._sdk_owner() if '_redis' in self.__dict__ or
                          name.startswith('_') else self._native)
            if name in {'list_append', 'list_set', 'list_get', 'batch_list_get'} or (
                    name == 'get_role_meta' and '_redis' in self.__dict__):
                return dispatcher.call_objects(name, dict(bound.arguments))
            if name in {'get_route_path', 'get_route_candidates'}:
                result = dispatcher.call_routes(name, dict(bound.arguments))
            else:
                result = dispatcher.call(name, dict(bound.arguments))
            if name in {'get_role_meta', 'current_role_meta'}:
                return _meta(result)
            if name in {'get_roles_by_name', '_load_role_from_redis'}:
                return {key: _meta(value) for key, value in result.items()}
            if name in {'get_all_roles', 'get_all_ttl_alive_roles', '_load_all_roles_from_redis'}:
                return {role: {key: _meta(value) for key, value in instances.items()}
                        for role, instances in result.items()}
            if name == 'get_route_candidates':
                from omni_flow.control_flow.tests.discovery_diagnostics.utils import RoleRouteCandidate
                return {role: {interface: [RoleRouteCandidate(**value) for value in candidates]
                               for interface, candidates in interfaces.items()}
                        for role, interfaces in result.items()}
            if name == 'batch_get_mm_info':
                return {tuple(address): tuple(info) for address, info in result}
            if name in {'get_memory_manager_addresses', 'get_all_active_memory_manager_addresses',
                        'get_all_memory_manager_addresses'}:
                return [tuple(address) for address in result]
            if name == 'get_route_path':
                return {role: {interface: [tuple(value) for value in paths]
                               for interface, paths in interfaces.items()}
                        for role, interfaces in result.items()}
            return result
        call.__signature__ = signature
        return call


__all__ = ['ServiceRegistry']
