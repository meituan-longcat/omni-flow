from argparse import Namespace
import subprocess

import pytest

from omni_flow.ci.pd import readiness
from omni_flow.ci import runtime_probe


def test_http_role_uses_observed_address_instead_of_actor_name_or_head():
    rows = [dict(name='group_owned_grp_replica_0_role_gateway_ip_stale_port_1',
                 state='ALIVE', address='10.0.0.22'),
            dict(name='group_owned_grp_replica_0_role_worker_ip_other_port_2',
                 state='ALIVE', address='10.0.0.58')]
    assert readiness.entry_actor_host(rows, 'gateway') == '10.0.0.22'
    assert readiness.entry_actor_host(rows, 'gate') is None
    assert readiness.entry_actor_host([], 'gateway') is None


@pytest.mark.parametrize('state', ['PENDING_CREATION', 'DEAD', None])
def test_http_placement_does_not_accept_non_live_actor(state):
    assert readiness.entry_actor_host([
        dict(name='group_owned_role_gateway_ip_host', state=state, address='10.0.0.22')],
        'gateway') is None


@pytest.mark.parametrize('hosts', [['10.0.0.22', '10.0.0.58'], ['',], ['0.0.0.0']])
def test_ambiguous_or_missing_http_placement_is_rejected(hosts):
    rows = [dict(name=f'group_owned_role_gateway_ip_host_replica_{i}', state='ALIVE', address=host)
            for i, host in enumerate(hosts)]
    with pytest.raises(ValueError):
        readiness.entry_actor_host(rows, 'gateway')


def test_readiness_probes_actual_http_actor_and_records_address(tmp_path, monkeypatch):
    log = tmp_path/'service.log'
    log.write_text("Role 'producer': 1 actor(s) ready\nLaunch complete: 2 roles\nOmni-flow is running!")
    row = dict(name='group_owned_role_gateway_ip_stale', state='ALIVE', address='10.0.0.22')
    monkeypatch.setattr(readiness, 'probe_owned_ray_actors',
        lambda *args: dict(complete=True, ready=True, fatal=[], actors=[row]))
    calls = []
    def probe(host, port, timeout):
        calls.append((host, port, timeout))
        return {'ready': True}
    monkeypatch.setattr(readiness, 'probe_entry', probe)
    monkeypatch.setattr(readiness, 'probe_roles', lambda *args: {'producer': {'ready': True}})
    code, report = readiness.inspect_readiness(Namespace(service_log=log,
        expected_role=['producer=1'], ray_address='head:1234', owned_group=['owned'], timeout=2,
        entry_host=None, entry_role='gateway', entry_port=8000,
        redis_host='head', redis_port=6379, redis_password=None))
    assert code == readiness.EXIT_READY
    assert calls == [('10.0.0.22', 8000, 2)]
    assert report['entry']['host'] == '10.0.0.22'


def test_terminal_detection_requires_exact_owned_group_prefix():
    rows = [
        dict(name='group_owned_role_llm_ip_host', state='DEAD'),
        dict(name='mm_actor_owned_0_node0', state='DEAD'),
        dict(name='group_owned_role_entry_ip_host', state='ALIVE'),
        dict(name='group_owned-old_role_llm_ip_host', state='DEAD'),
        dict(name='mm_actor_other_0_node0', state='DEAD'),
    ]
    report = readiness.inspect_owned_actor_states(rows, ['owned'])
    assert report['actors'] == rows[:3]
    assert report['fatal'] == rows[:2]
    assert readiness.inspect_owned_actor_states(rows, [])['fatal'] == []


@pytest.mark.parametrize('rows', [[], [dict(name='mm_actor_owned_0', state='PENDING_CREATION')]])
def test_missing_or_starting_owned_actors_never_qualify_readiness(tmp_path, monkeypatch, rows):
    log = tmp_path/'service.log'
    log.write_text('')
    monkeypatch.setattr(readiness, 'probe_owned_ray_actors',
        lambda *args: readiness.inspect_owned_actor_states(rows, ['owned']) | {'complete': True})
    monkeypatch.setattr(readiness, 'probe_entry',
        lambda *args: pytest.fail('unknown or pending actor ownership must short circuit'))
    code, report = readiness.inspect_readiness(Namespace(service_log=log,
        expected_role=['producer=1'], ray_address='host:1234', owned_group=['owned'], timeout=2))
    assert code == readiness.EXIT_PENDING
    assert not report['ray_actors']['ready']


def test_dead_actor_fails_before_http_or_registration_can_look_ready(tmp_path, monkeypatch):
    log = tmp_path / 'service.log'
    log.write_text('')
    dead = dict(name='group_owned_role_llm_ip_host', state='DEAD')
    monkeypatch.setattr(readiness, 'probe_owned_ray_actors',
                        lambda *args: dict(complete=True, actors=[dead], fatal=[dead]))
    monkeypatch.setattr(readiness, 'probe_entry',
                        lambda *args: pytest.fail('terminal Ray failure must short circuit'))
    args = Namespace(service_log=log, expected_role=['llm=1'], ray_address='host:1234',
                     owned_group=['owned'], timeout=2)
    code, report = readiness.inspect_readiness(args)
    assert code == readiness.EXIT_FATAL
    assert report['state'] == 'fatal'
    assert report['ray_actors']['fatal'] == [dead]


def test_gcs_query_uses_bounded_literal_arguments(monkeypatch):
    def run(binding, parameters, **kwargs):
        assert binding == 'omni_flow.ci.ray_probe:actor_states'
        assert parameters == dict(address='host:1234', groups=['owned $(false)'])
        assert kwargs['timeout_s'] == 2
        return [dict(name='mm_actor_owned $(false)_0_node0', state='DEAD')]
    monkeypatch.setattr(runtime_probe, 'isolated_json_probe', run)
    report = readiness.probe_owned_ray_actors('host:1234', ['owned $(false)'], 2)
    assert report['complete'] is True
    assert len(report['fatal']) == 1


def test_broken_probe_bootstrap_fails_the_cli_without_waiting_for_service(tmp_path, monkeypatch):
    import json
    import sys
    log, output = tmp_path/'service.log', tmp_path/'readiness.json'
    log.write_text('')

    def fail(*args, **kwargs):
        raise runtime_probe.ProbeBootstrapError('SDK import failed')

    monkeypatch.setattr(runtime_probe, 'isolated_json_probe', fail)
    monkeypatch.setattr(sys, 'argv', ['readiness', '--service-log', str(log),
        '--redis-host', 'host', '--redis-port', '6379', '--entry-host', 'host',
        '--entry-port', '8000', '--expected-role', 'producer=1',
        '--ray-address', 'host:1234', '--owned-group', 'owned', '--output', str(output)])
    assert readiness.main() == readiness.EXIT_FATAL
    report = json.loads(output.read_text())
    assert report['state'] == 'fatal' and 'SDK import failed' in report['error']


def test_unavailable_actor_observation_cannot_qualify_readiness(tmp_path, monkeypatch):
    log = tmp_path / 'service.log'
    log.write_text('')
    monkeypatch.setattr(readiness, 'probe_owned_ray_actors',
                        lambda *args: dict(complete=False, fatal=[], error='timeout'))
    monkeypatch.setattr(readiness, 'probe_entry',
                        lambda *args: pytest.fail('unknown actor observation must stay pending'))
    args = Namespace(service_log=log, expected_role=['llm=1'], ray_address='host:1234',
                     owned_group=['owned'], timeout=2)
    code, report = readiness.inspect_readiness(args)
    assert code == readiness.EXIT_PENDING
    assert report['state'] == 'pending'


@pytest.mark.parametrize('output', ['invalid-json', {}, [1]])
def test_invalid_gcs_observation_is_explicitly_unavailable(monkeypatch, output):
    monkeypatch.setattr(runtime_probe, 'isolated_json_probe', lambda *args, **kwargs: output)
    report = readiness.probe_owned_ray_actors('host:1234', ['owned'], 2)
    assert report['complete'] is False and report['fatal'] == []


@pytest.mark.parametrize('error', [subprocess.TimeoutExpired('query', 2),
                                  subprocess.CalledProcessError(1, 'query')])
def test_gcs_timeout_and_sdk_failure_are_not_reported_as_actor_death(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(runtime_probe, 'isolated_json_probe', fail)
    report = readiness.probe_owned_ray_actors('host:1234', ['owned'], 2)
    assert report['complete'] is False and report['fatal'] == []


@pytest.mark.parametrize('status,payload,ready', [
    (200, {'status':'healthy'}, True),
    (201, {'status':'HEALTHY'}, True),
    (200, {'status':'starting'}, False),
    (503, {'status':'healthy','error':'unavailable'}, False),
    (503, {'status':'healthy','detail':'x'*9000}, False),
])
def test_entry_http_probe_uses_native_owner_and_preserves_status_schema(monkeypatch,status,payload,ready):
    import http.client
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading

    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            data=json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def log_message(self,*_): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def forbidden(*_,**__):
        raise AssertionError('readiness must not send Python HTTP')
    monkeypatch.setattr(http.client.HTTPConnection,'request',forbidden)
    try:
        result=readiness.probe_entry('127.0.0.1',server.server_port,1)
        if len(json.dumps(payload).encode()) > 8192:
            assert result['ready'] is False and result['status_code'] == 503
            assert 'truncated' in result['error'] and 'response' not in result
        else:
            assert result==dict(ready=ready,url=f'http://127.0.0.1:{server.server_port}/health',
                                status_code=status,response=payload)
        assert seen==['/health']
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_entry_http_probe_refused_connection_keeps_failed_schema(monkeypatch):
    import http.client
    import socket
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        port=listener.getsockname()[1]
        # Bound without listen: TCP cannot connect, while the port cannot race
        # with an unrelated server before this probe returns.
        monkeypatch.setattr(http.client.HTTPConnection,'request',
                            lambda *_,**__: pytest.fail('Python HTTP fallback'))
        result=readiness.probe_entry('127.0.0.1',port,.15)
    assert set(result)=={'ready','url','error'}
    assert result['ready'] is False and result['error']
    assert result['url']==f'http://127.0.0.1:{port}/health'


def test_layout_evidence_mm_endpoints_from_redis_validates_live_hosts():
    from omni_flow.ci.pd.layout_evidence import mm_endpoints_from_redis
    log_text = (
        "MM 'data_flow_v2_g_decode_0_node0' info: port=52049, ipc_path=/tmp/mm-dec/mm.sock. Checking native MM readiness...\n"
        "MM 'data_flow_v2_g_prefill_0_node0' info: port=45013, ipc_path=/tmp/mm-pre/mm.sock. Checking native MM readiness...\n"
    )
    mm_rows = [
        dict(mm_name="data_flow_v2_g_decode_0_node0", host="10.0.0.2", ipc_path="/tmp/mm-dec/mm.sock"),
        dict(mm_name="data_flow_v2_g_prefill_0_node0", host="10.0.0.1", ipc_path="/tmp/mm-pre/mm.sock"),
    ]
    endpoints = mm_endpoints_from_redis(
        log_text, mm_rows, {"10.0.0.1", "10.0.0.2"}, "g_decode", {"10.0.0.1", "10.0.0.2"}
    )
    assert endpoints == [
        dict(name="data_flow_v2_g_decode_0_node0", host="10.0.0.2", socket="/tmp/mm-dec/mm.sock")
    ]
    with pytest.raises(ValueError, match="live owned placement"):
        mm_endpoints_from_redis(
            log_text, mm_rows, {"10.0.0.1"}, "g_decode", {"10.0.0.1", "10.0.0.2"}
        )
