"""Launcher environment to native discovery, backed by an isolated Redis."""
import json
import os
import subprocess
import time

import pytest
from omni_flow.control_flow import native


def test_zmq_advertises_the_launcher_selected_member_interface(monkeypatch):
    from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
    declaration = dict(generation='a' * 32, members=[
        dict(id='decode/0/0', ip='127.0.0.2'),
        dict(id='prefill/0/0', ip='127.0.0.3')])
    monkeypatch.setenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP', json.dumps(dict(
        declaration=declaration, member='decode/0/0')))
    assert ZmqServer.get_local_ip() == '127.0.0.2'
    monkeypatch.setenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP', json.dumps(dict(
        declaration=declaration, member='prefill/0/0')))
    assert ZmqServer.get_local_ip() == '127.0.0.3'
    # Selecting an interface must preserve the original strict roster checks.
    declaration['members'].reverse()
    monkeypatch.setenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP', json.dumps(dict(
        declaration=declaration, member='prefill/0/0')))
    with pytest.raises(ValueError, match='invalid deployment member roster'):
        ZmqServer.get_local_ip()


@pytest.fixture
def private_redis(tmp_path):
    path = tmp_path / 'redis.sock'
    binary = os.environ.get('REDIS_SERVER_BIN', 'redis-server')
    process = subprocess.Popen([binary, '--port', '0', '--save', '', '--appendonly', 'no',
                                '--unixsocket', str(path)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while not path.exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.01)
        yield f'redis+unix://{path}'
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_launcher_roster_environment_gates_native_route_and_recovers(private_redis, monkeypatch):
    declaration = dict(generation='a' * 32, members=[
        dict(id='a/0/0', ip='127.0.0.1'), dict(id='b/0/0', ip='127.0.0.1')])
    def member(role, port):
        monkeypatch.setenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP', json.dumps(dict(
            declaration=declaration, member=f'{role}/0/0')))
        return native().NativeServiceRegistry(dict(role_name=role, ip='127.0.0.1', port=port,
            dp_size=1, redis_url=private_redis, boot_id=f'{role}-boot'))
    first = member('a', 30101)
    second = member('b', 30102)
    monkeypatch.delenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP')
    source = native().NativeServiceRegistry(dict(role_name='source', ip='127.0.0.1', port=30103,
        dp_size=1, redis_url=private_redis))
    def route():
        return source.get_route_path('s', {'a': {'run': ({'type': 'RoundRobin'}, 1)}})
    first.heartbeat()
    assert route() == {}
    # Bootstrap depends only on lower-order role readiness, while dispatch
    # remains closed until the higher-order member also finishes startup.
    barrier = native().StartupBarrier('b', [dict(roles=['a', 'b'],
        role_launch_orders=dict(a=0, b=1))], {})
    barrier.wait_registry(source, 0.1, 0.01)
    second.heartbeat()
    assert route()['a']['run']
    second.set_status('initializing')
    second.heartbeat()
    assert route() == {}
    second.set_status('healthy')
    second.heartbeat()
    assert route()['a']['run']


def test_shell_health_query_uses_the_declared_interface_without_registering_a_second_member(private_redis, monkeypatch):
    from omni_flow.control_flow.sdk.transport import ROUTE_STATUS
    from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
    from omni_flow.deploy.launch.shell_role import ShellRoleActor

    declaration = dict(generation='b' * 32, members=[dict(id='frontend/0/0', ip='127.0.0.1')])
    monkeypatch.setenv('OMNI_FLOW_DEPLOYMENT_MEMBERSHIP', json.dumps(dict(
        declaration=declaration, member='frontend/0/0')))
    server = ZmqServer('127.0.0.1', role_name='frontend')
    status = {'status': 'initializing'}
    server.register_route(ROUTE_STATUS, lambda _: dict(status))
    server.start()
    registry = native().NativeServiceRegistry.connect(
        role_name='frontend', ip='127.0.0.1', port=server.get_actual_port(), dp_size=1,
        redis_connection=private_redis, boot_id='actual-frontend-owner')
    actor = object.__new__(ShellRoleActor)
    actor.role_name = 'frontend'
    actor.env_vars = {'OMNI_FLOW_REDIS_CONNECTION': private_redis}
    actor._redis_host, actor._redis_port, actor._redis_db, actor._redis_password = '127.0.0.1', 6379, 0, None
    try:
        registry.heartbeat()
        assert actor._resolve_role_address() == ('127.0.0.1', server.get_actual_port())
        assert not actor._query_role_ready()
        status['status'] = 'ready'
        assert actor._query_role_ready(), 'a serving process must survive the startup grace boundary'
        replicas = registry.get_roles_by_name('frontend')
        assert list(replicas) == [f'127.0.0.1:{server.get_actual_port()}']
        assert next(iter(replicas.values())).boot_id == 'actual-frontend-owner'
    finally:
        registry.stop()
        server.stop()
