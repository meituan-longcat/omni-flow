"""Existing strategy SDK interface. All routing/cursors/counting are native."""
from omni_flow.control_flow import native

_SESS_PREFIX = 'omni:lb:sess'
_SESS_CNT_PREFIX = 'omni:lb:sess_cnt'


def _key(kind, **args):
    return native().discovery_helper('key', dict(kind=kind, **args))


def _sess_key(role_name, interface, session_id):
    return _key('sess', role=role_name, interface=interface, session_id=str(session_id))


def _sess_cnt_key(role_name, interface, ip, port, dp_idx):
    return _key('sess_cnt', role=role_name, interface=interface, ip=ip, port=port, dp_idx=dp_idx)


def _sess_scan_pattern(role_name, interface):
    return _key('sess_scan', role=role_name, interface=interface)


def _cnt_scan_pattern(role_name, interface):
    return _key('cnt_scan', role=role_name, interface=interface)


class BalanceStrategy:
    _kind = 'Abstract'
    def __init__(self, role, redis_client):
        self._redis = redis_client
        self._native = native().RedisSDKBalance(self._kind, role, redis_client)
        self.lock = self._native.lock()

    def update_role(self, role):
        return self._native.update_role(role)

    def balance(self, session_id, count):
        return self._native.balance(str(session_id), count)

    def _snapshot(self, name):
        return self._native.snapshot()[name]

    @property
    def ip_port_list(self):
        return [tuple(item) for item in self._snapshot('ip_port_list')]

    @property
    def ip_port_map(self):
        return {tuple(key): tuple(value) for key, value in self._snapshot('ip_port_map')}

    @property
    def last_access_info(self):
        value = self._snapshot('last_access_info')
        return None if value is None else (value[0], tuple(value[1]), value[2])


class RoundRobinLoadBalanceStrategy(BalanceStrategy):
    _kind = 'RoundRobin'


class BroadcastLoadBalanceStrategy(BalanceStrategy):
    _kind = 'Broadcast'
    @property
    def all_ip_port(self):
        return [tuple(item) for item in self._snapshot('all_ip_port')]


class KeyedLoadBalanceStrategy(RoundRobinLoadBalanceStrategy):
    _kind = 'Keyed'
    def __init__(self, role, role_name, interface, redis_client, session_ttl=300.0):
        self._redis, self.role_name, self.interface = redis_client, role_name, interface
        self.session_ttl = session_ttl
        self._native = native().RedisSDKBalance(self._kind, role,
                                                redis_client, role_name, interface, session_ttl)
        self.lock = self._native.lock()

    @property
    def _session_ttl_s(self):
        return self._snapshot('session_ttl_s')

    @property
    def _valid_slots(self):
        return [tuple(item) for item in self._snapshot('valid_slots')]

    @_valid_slots.setter
    def _valid_slots(self, value):
        self._native.set_slots(value)

    @property
    def _valid_slot_set(self):
        return {tuple(item) for item in self._snapshot('valid_slot_set')}

    @_valid_slot_set.setter
    def _valid_slot_set(self, value):
        self._native.set_valid(list(value))

    @property
    def _script_get_min(self):
        return self._native.script(0)

    @property
    def _script_release(self):
        return self._native.script(1)

    @property
    def _script_release_by_key(self):
        return self._native.script(2)

    def _slot_label(self, ip, port, dp_idx):
        return _key('slot_label', ip=ip, port=port, dp_idx=dp_idx)

    def _rebuild_counts(self):
        return self._native.rebuild_counts()

    def release_session(self, session_id):
        return self._native.release_session(str(session_id))

    def stop(self):
        pass
