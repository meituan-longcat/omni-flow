import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.managed_judges import (
    _pending_kinds,
    _require_endpoint_route,
    _require_free_health_endpoint,
    configure_judge_environment,
)


def test_configure_judge_environment_sets_manifest_contract():
    configure_judge_environment(
        {
            "services": {
                "vision": {
                    "endpoint": "http://127.0.0.1:8181/v1/chat/completions",
                    "protocol": "openai_chat",
                    "model": "qwen-vl",
                    "model_revision": "revision-1",
                }
            }
        }
    )


def test_pipeline_owned_judge_config_is_injected_into_example_manifest():
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "omni_flow/ci/pipeline.yaml").read_text())
    configure_judge_environment(config["managed_judges"])

    manifest = load_manifest(root / "omni_flow/examples/qwen3_tts/ci/ci.yaml")
    judges = [
        evaluator
        for suite in manifest.suites
        for run in suite.runs
        for evaluator in run.assertions.evaluators
        if evaluator.kind in {"asr_judge", "asr_pairwise_judge"}
    ]
    assert judges
    service = config["managed_judges"]["services"]["asr"]
    for judge in judges:
        assert judge.endpoint == service["endpoint"]
        assert judge.protocol == service["protocol"]
        assert judge.model == service["model"]
        assert judge.model_revision == service["model_revision"]


def test_pending_kinds_collects_batch_revisions(tmp_path):
    deferred = tmp_path / "case" / "metrics" / "deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    deferred.write_text(
        json.dumps(
            {
                "evaluators": [
                    {"kind": "vision_judge", "model_revision": "revision-1"},
                    {
                        "kind": "vision_pairwise_judge",
                        "model_revision": "revision-1",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert _pending_kinds(tmp_path) == {
        "vision_judge": {"revision-1"},
        "vision_pairwise_judge": {"revision-1"},
    }


def test_pending_kinds_rejects_unconfigured_revision(tmp_path):
    deferred = tmp_path / "case" / "metrics" / "deferred-evaluations.json"
    deferred.parent.mkdir(parents=True)
    deferred.write_text(
        json.dumps(
            {
                "evaluators": [
                    {"kind": "asr_judge", "model_revision": "unconfigured"}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="immutable model revision"):
        _pending_kinds(tmp_path)


@pytest.fixture
def managed_endpoint():
    import threading
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*args): pass
        def do_GET(self):
            calls.append(("GET",self.path,b""))
            self.respond(404 if self.path=="/missing" else 503 if self.path=="/unready" else 200)
        def do_POST(self):
            body=self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(("POST",self.path,body))
            self.respond(404 if self.path=="/missing" else 400 if self.path=="/invalid" else 200)
        def respond(self,status):
            payload=b'{"status":"healthy"}'
            self.send_response(status);self.send_header("Content-Length",str(len(payload)));self.end_headers()
            try: self.wfile.write(payload);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f"http://127.0.0.1:{server.server_port}",calls
    finally: server.shutdown();server.server_close();thread.join(5)


@pytest.mark.parametrize("path",["/health","/missing","/unready"])
def test_managed_judge_rejects_preexisting_health_service(managed_endpoint,path):
    url,calls=managed_endpoint
    with pytest.raises(RuntimeError,match="already occupied before launch"):
        _require_free_health_endpoint(url+path)
    assert calls==[("GET",path,b"")]


def test_managed_judge_accepts_unused_health_endpoint():
    import socket
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1",0))
        _require_free_health_endpoint(f"http://127.0.0.1:{reserved.getsockname()[1]}/health")


def test_managed_judge_rejects_missing_configured_route(managed_endpoint):
    url,calls=managed_endpoint
    with pytest.raises(RuntimeError,match="route is not mounted"):
        _require_endpoint_route(url+"/missing")
    assert calls==[("POST","/missing",b"{}")]


def test_managed_judge_accepts_route_level_validation_error(managed_endpoint):
    url,calls=managed_endpoint
    _require_endpoint_route(url+"/invalid")
    assert calls==[("POST","/invalid",b"{}")]


def test_managed_judge_wait_for_health_consumes_real_native_http(managed_endpoint):
    from omni_flow.ci.managed_judges import _wait_for_health
    url,calls=managed_endpoint
    _wait_for_health(url+"/health",Mock(poll=Mock(return_value=None)),timeout_s=3)
    assert calls==[("GET","/health",b"")]


def test_service_budget_reaches_all_owned_judge_clients(tmp_path, monkeypatch):
    from omni_flow.ci import managed_judges as module
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {
        'vision_judge': {'rev'}, 'vision_pairwise_judge': {'rev'}})
    for name in ('_require_free_health_endpoint', '_require_endpoint_route', '_wait_for_health', '_stop_service'):
        monkeypatch.setattr(module, name, lambda *args: None)
    cleaned = []
    def cleanup(patterns, *, run_id, cleanup_shm, match_all_owned):
        assert not patterns and not cleanup_shm and match_all_owned
        cleaned.append(run_id)
        return {'matched_processes': []}
    monkeypatch.setattr(module, 'cleanup_runtime', cleanup)
    environments = []
    startup_environments = []
    def start(*args, **kwargs):
        startup_environments.append(dict(kwargs['env']))
        return Mock()
    monkeypatch.setattr(module.subprocess, 'Popen', start)
    def evaluate(command, *, cwd, env, check):
        environments.append(dict(env))
        Path(command[command.index('--output') + 1]).write_text('{}')
        return Mock(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', evaluate)
    monkeypatch.setenv('INHERITED_JUDGE_SETTING', 'kept')
    report = module.run_managed_judges(root=tmp_path, run_root=tmp_path, config={
        'services': {'vision': {'model_revision': 'rev', 'model': 'judge',
            'health_url': 'http://localhost/health', 'endpoint': 'http://localhost/chat',
            'protocol': 'openai_chat', 'start_command': ['unused'],
            'env': {'OMNI_CI_MEDIA_JUDGE_MAX_WORKERS': '2'}}}})
    assert report['status'] == 'completed'
    assert startup_environments[0]['OMNI_FLOW_SKIP_STALE_CLEANUP'] == '1'
    assert cleaned == [startup_environments[0]['OMNI_CI_RUN_ID']]
    assert report['services'][0]['ownership_run_id'] == cleaned[0]
    assert len(environments) == 2
    assert all(env['OMNI_CI_MEDIA_JUDGE_MAX_WORKERS'] == '2'
               and env['INHERITED_JUDGE_SETTING'] == 'kept' for env in environments)


def test_judge_preserves_bootstrap_errors_before_service_log(tmp_path, monkeypatch):
    import sys
    from omni_flow.ci import managed_judges as module

    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}})
    monkeypatch.setattr(module, '_require_free_health_endpoint', lambda _: None)
    cleaned = []
    monkeypatch.setattr(module, 'cleanup_runtime', lambda *args, **kwargs: cleaned.append(kwargs['run_id']))

    def failed_start(url, process, timeout):
        assert process.wait(timeout=10) == 9
        raise RuntimeError('bootstrap failed')

    monkeypatch.setattr(module, '_wait_for_health', failed_start)
    config = {'services': {'vision': {
        'model_revision': 'rev', 'health_url': 'http://localhost/health',
        'start_command': [sys.executable, '-c',
                          'import sys; print("setup started"); '
                          'print("setup error", file=sys.stderr); sys.exit(9)'],
    }}}
    with pytest.raises(RuntimeError, match='bootstrap failed'):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    log = (tmp_path / 'judges/vision-bootstrap.log').read_text()
    assert 'setup started' in log and 'setup error' in log
    assert not (tmp_path / 'judges/vision-service.log').exists()
    assert len(cleaned) == 1


def test_judge_cleanup_drains_detached_worker_after_launcher_exit(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import uuid
    from omni_flow.ci.cleanup import _process_identity
    from omni_flow.ci.managed_judges import _stop_owned_service

    run_id = 'judge-cleanup-test-' + uuid.uuid4().hex
    pid_file = tmp_path / 'worker.pid'
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],
        env={**os.environ, 'OMNI_CI_RUN_ID': run_id + '-unrelated'}, start_new_session=True)
    launcher = subprocess.Popen([sys.executable, '-c',
        'import pathlib,subprocess,sys; '
        'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"],start_new_session=True); '
        'pathlib.Path(sys.argv[1]).write_text(str(p.pid))', str(pid_file)],
        env={**os.environ, 'OMNI_CI_RUN_ID': run_id}, start_new_session=True)
    worker = None
    try:
        launcher.wait(timeout=10)
        worker = int(pid_file.read_text())
        assert _process_identity(worker) is not None
        report = _stop_owned_service(launcher, run_id)
        assert worker in {entry['pid'] for entry in report['matched_processes']}
        assert _process_identity(worker) is None
        assert unrelated.poll() is None
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(timeout=10)
        if worker is not None and _process_identity(worker) is not None:
            os.kill(worker, signal.SIGKILL)
        unrelated.terminate()
        unrelated.wait(timeout=10)


@pytest.mark.parametrize('failure', ['none', 'launch', 'startup'])
def test_judge_redis_owns_isolated_endpoint_and_cleans_up(tmp_path, monkeypatch, failure):
    from omni_flow.ci import managed_judges as module
    from omni_flow.utils.redis_management import owned

    owner = Mock()
    owner.environment = {'REDIS_HOST': '127.0.0.1', 'REDIS_PORT': '23456'}
    if failure == 'startup':
        owner.start.side_effect = RuntimeError('Redis startup failed')
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    env = {'REDIS_PORT': '6379'}
    if failure == 'none':
        with module._judge_redis({'managed_redis': True}, ['serve'], env,
                                 tmp_path, 'judge-owner') as command:
            assert command == ['serve', '--redis-mode', 'remote']
            assert env['REDIS_PORT'] == '23456'
            owner.stop.assert_not_called()
    else:
        with pytest.raises(RuntimeError):
            with module._judge_redis({'managed_redis': True}, ['serve'], env,
                                     tmp_path, 'judge-owner'):
                raise RuntimeError('launch failed')
    owner.start.assert_called_once()
    owner.stop.assert_called_once()


def test_judge_without_managed_redis_retains_declared_service(tmp_path, monkeypatch):
    from omni_flow.ci import managed_judges as module
    from omni_flow.utils.redis_management import owned
    monkeypatch.setattr(owned, 'ManagedRedis', lambda *_: pytest.fail('unexpected Redis owner'))
    env = {'REDIS_PORT': '1234'}
    with module._judge_redis({}, ['custom-judge'], env, tmp_path, 'judge-owner') as command:
        assert command == ['custom-judge']
        assert env == {'REDIS_PORT': '1234'}


@pytest.mark.parametrize('cancel', [KeyboardInterrupt, asyncio.CancelledError])
def test_managed_judge_cancellation_drains_service_before_redis(tmp_path, monkeypatch, cancel):
    from omni_flow.ci import managed_judges as module
    from omni_flow.utils.redis_management import owned

    events = []
    owner = Mock()
    owner.environment = {'REDIS_HOST': '127.0.0.1', 'REDIS_PORT': '23456'}
    owner.start.side_effect = lambda: events.append('redis-start')
    owner.stop.side_effect = lambda: events.append('redis-stop')
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'asr_judge': {'rev'}})
    monkeypatch.setattr(module, '_require_free_health_endpoint', lambda _: None)
    process = Mock()
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *args, **kwargs: process)

    def interrupted(*args):
        raise cancel()

    def stop_service(actual, run_id):
        assert actual is process
        assert '.judge.asr.' in run_id
        events.append('service-stop')
        return {'matched_processes': []}

    monkeypatch.setattr(module, '_wait_for_health', interrupted)
    monkeypatch.setattr(module, '_stop_owned_service', stop_service)
    with pytest.raises(cancel):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config={
            'services': {'asr': {'managed_redis': True, 'model_revision': 'rev',
                'health_url': 'http://localhost/health', 'start_command': ['unused']}}})
    assert events == ['redis-start', 'service-stop', 'redis-stop']
    owner.start.assert_called_once()
    owner.stop.assert_called_once()


@pytest.fixture
def judge_evidence_setup(tmp_path, monkeypatch):
    from omni_flow.ci import managed_judges as module

    launched = []
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}})
    for name in ('_require_free_health_endpoint', '_require_endpoint_route', '_wait_for_health', '_stop_service'):
        monkeypatch.setattr(module, name, lambda *args: None)

    def start(*args, **kwargs):
        launched.append(dict(kwargs['env']))
        kwargs['stdout'].write(b'owned launcher transcript\n')
        Path(kwargs['env']['LOG_FILE']).write_bytes(b'original service startup evidence\n')
        return Mock()

    monkeypatch.setattr(module.subprocess, 'Popen', start)
    monkeypatch.setattr(module, 'cleanup_runtime', lambda *args, **kwargs: {
        'matched_processes': [{'pid': 123}], 'ownership_run_id': kwargs['run_id']})

    def evaluate(command, **kwargs):
        Path(command[command.index('--output') + 1]).write_text('{"verdict":"passed"}')
        return Mock(returncode=0)

    monkeypatch.setattr(module.subprocess, 'run', evaluate)
    config = {'services': {'vision': {
        'model_revision': 'rev', 'model': 'judge',
        'health_url': 'http://localhost/health', 'endpoint': 'http://localhost/chat',
        'protocol': 'openai_chat', 'start_command': ['unused']}}}
    return module, config, launched


def _throw(error):
    def fail(*args, **kwargs):
        raise error
    return fail


def _retained_report(tmp_path):
    return json.loads((tmp_path / 'managed-judges.json').read_text())


def test_judge_failure_evidence_is_persisted_with_original_service_logs(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, launched = judge_evidence_setup
    failure = TimeoutError('startup health deadline')
    monkeypatch.setattr(module, '_wait_for_health', _throw(failure))
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    report = _retained_report(tmp_path)
    service = report['services'][0]
    assert report['status'] == service['status'] == 'failed'
    assert service['failure_phase'] == 'health'
    assert service['ownership_run_id'] == launched[0]['OMNI_CI_RUN_ID']
    assert service['cleanup']['ownership_run_id'] == service['ownership_run_id']
    assert service['error']['type'] == 'TimeoutError'
    assert service['error']['message'] == str(failure)
    assert service['results'] == report['tags'] == []
    assert Path(service['log']).read_bytes() == b'original service startup evidence\n'
    assert Path(service['bootstrap_log']).read_bytes() == b'owned launcher transcript\n'


@pytest.mark.parametrize('stage', ['health', 'endpoint', 'evaluation'])
def test_judge_primary_failure_survives_owned_cleanup_error(tmp_path, monkeypatch, judge_evidence_setup, stage):
    module, config, _ = judge_evidence_setup
    failure = ValueError('primary ' + stage)
    target = {'health': '_wait_for_health', 'endpoint': '_require_endpoint_route'}
    if stage == 'evaluation':
        monkeypatch.setattr(module.subprocess, 'run', _throw(failure))
    else:
        monkeypatch.setattr(module, target[stage], _throw(failure))
    monkeypatch.setattr(module, '_stop_owned_service', _throw(RuntimeError('owned cleanup fault')))
    with pytest.raises(ValueError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    service = _retained_report(tmp_path)['services'][0]
    assert service['failure_phase'] == stage
    assert service['error']['message'] == str(failure)
    assert service['cleanup_errors'][0]['message'] == 'owned cleanup fault'
    assert service['cleanup_errors'][0]['phase'] == 'service_cleanup'


def test_judge_redis_cleanup_error_does_not_hide_startup_failure(tmp_path, monkeypatch, judge_evidence_setup):
    from omni_flow.utils.redis_management import owned
    module, config, _ = judge_evidence_setup
    config['services']['vision']['managed_redis'] = True
    owner = Mock(environment={})
    owner.stop.side_effect = RuntimeError('redis cleanup fault')
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    failure = TimeoutError('startup health deadline')
    monkeypatch.setattr(module, '_wait_for_health', _throw(failure))
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    service = _retained_report(tmp_path)['services'][0]
    assert service['cleanup']['matched_processes'] == [{'pid': 123}]
    assert service['cleanup_errors'][0]['phase'] == 'redis_cleanup'
    assert service['cleanup_errors'][0]['message'] == 'redis cleanup fault'
    owner.stop.assert_called_once()


def test_owned_judge_stop_failure_remains_primary_if_runtime_cleanup_also_fails(monkeypatch):
    from omni_flow.ci import managed_judges as module
    failure = ValueError('launcher stop fault')
    monkeypatch.setattr(module, '_stop_service', _throw(failure))
    monkeypatch.setattr(module, 'cleanup_runtime', _throw(RuntimeError('runtime cleanup fault')))
    with pytest.raises(ValueError) as caught:
        module._stop_owned_service(Mock(), 'owned-run')
    assert caught.value is failure
    assert any('runtime cleanup fault' in note for note in failure.__notes__)


def test_judge_cleanup_failure_alone_fails_and_retains_completed_evaluations(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    failure = RuntimeError('cleanup only failure')
    monkeypatch.setattr(module, '_stop_owned_service', _throw(failure))
    with pytest.raises(RuntimeError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    report = _retained_report(tmp_path)
    service = report['services'][0]
    assert report['status'] == 'failed'
    assert service['failure_phase'] == 'service_cleanup'
    assert len(service['results']) == 1 and service['results'][0]['returncode'] == 0
    assert report['tags'] == ['managed-vision-vision']


def test_judge_quality_failure_is_left_for_existing_finalization(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    def evaluate(command, **kwargs):
        Path(command[command.index('--output') + 1]).write_text('{"verdict":"failed"}')
        return Mock(returncode=1)
    monkeypatch.setattr(module.subprocess, 'run', evaluate)
    report = module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert report['status'] == 'completed'
    result = report['services'][0]['results'][0]
    assert result['returncode'] == 1
    assert json.loads(Path(result['output']).read_text())['verdict'] == 'failed'
    assert _retained_report(tmp_path) == report


def test_judge_keeps_all_cleanup_errors_behind_original_startup_failure(tmp_path, monkeypatch, judge_evidence_setup):
    from omni_flow.utils.redis_management import owned
    module, config, _ = judge_evidence_setup
    config['services']['vision']['managed_redis'] = True
    owner = Mock(environment={})
    owner.stop.side_effect = RuntimeError('redis cleanup fault')
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    failure = TimeoutError('first startup failure')
    monkeypatch.setattr(module, '_wait_for_health', _throw(failure))
    monkeypatch.setattr(module, '_stop_service', _throw(ValueError('launcher stop fault')))
    monkeypatch.setattr(module, 'cleanup_runtime', _throw(RuntimeError('runtime cleanup fault')))
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    report = _retained_report(tmp_path)
    errors = report['services'][0]['cleanup_errors']
    assert [error['phase'] for error in errors] == ['service_cleanup', 'redis_cleanup']
    assert errors[0]['message'] == 'launcher stop fault'
    assert any('runtime cleanup fault' in note for note in errors[0]['notes'])
    assert report['error']['message'] == str(failure)


def test_judge_retains_runtime_cleanup_result_after_launcher_stop_fault(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    failure = TimeoutError('startup failure')
    monkeypatch.setattr(module, '_wait_for_health', _throw(failure))
    monkeypatch.setattr(module, '_stop_service', _throw(ValueError('launcher stop fault')))
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    service = _retained_report(tmp_path)['services'][0]
    assert service['cleanup']['matched_processes'] == [{'pid': 123}]
    assert service['cleanup']['ownership_run_id'] == service['ownership_run_id']
    assert service['cleanup_errors'][0]['message'] == 'launcher stop fault'


@pytest.mark.parametrize('stage', ['launch', 'redis_start', 'endpoint_available'])
def test_judge_prelaunch_failure_retains_owner_and_does_not_stop_unstarted_service(tmp_path, monkeypatch, judge_evidence_setup, stage):
    from omni_flow.utils.redis_management import owned
    module, config, launched = judge_evidence_setup
    config['services']['vision']['managed_redis'] = True
    owner = Mock(environment={})
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    failure = OSError('prelaunch ' + stage)
    if stage == 'launch':
        monkeypatch.setattr(module.subprocess, 'Popen', _throw(failure))
    elif stage == 'redis_start':
        owner.start.side_effect = failure
        owner.stop.side_effect = RuntimeError('secondary Redis cleanup fault')
    else:
        monkeypatch.setattr(module, '_require_free_health_endpoint', _throw(failure))
    stop = Mock(side_effect=AssertionError('unstarted service cleanup'))
    monkeypatch.setattr(module, '_stop_owned_service', stop)
    with pytest.raises(OSError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    service = _retained_report(tmp_path)['services'][0]
    assert service['failure_phase'] == stage
    assert service['cleanup'] == {'status': 'not_started'}
    assert '.judge.vision.' in service['ownership_run_id']
    assert launched == []
    stop.assert_not_called()
    assert owner.stop.call_count == (0 if stage == 'endpoint_available' else 1)


def test_judge_redis_cleanup_failure_after_success_still_fails(tmp_path, monkeypatch, judge_evidence_setup):
    from omni_flow.utils.redis_management import owned
    module, config, _ = judge_evidence_setup
    config['services']['vision']['managed_redis'] = True
    owner = Mock(environment={})
    failure = RuntimeError('Redis cleanup only failure')
    owner.stop.side_effect = failure
    monkeypatch.setattr(owned, 'ManagedRedis', lambda store: owner)
    with pytest.raises(RuntimeError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    service = _retained_report(tmp_path)['services'][0]
    assert service['failure_phase'] == 'redis_cleanup'
    assert service['results'][0]['returncode'] == 0
    assert service['cleanup']['matched_processes'] == [{'pid': 123}]


def test_judge_report_failure_never_overrides_primary_startup_error(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    failure = TimeoutError('startup failure')
    def failed_start(*args):
        monkeypatch.setattr(module, '_persist_managed_report', _throw(OSError('report disk fault')))
        raise failure
    monkeypatch.setattr(module, '_wait_for_health', failed_start)
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    assert any('report disk fault' in note for note in failure.__notes__)


def test_judge_preserves_completed_service_when_later_service_fails(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    config['services']['asr'] = dict(config['services']['vision'])
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}, 'asr_judge': {'rev'}})
    start = module.subprocess.Popen
    def marked_start(*args, **kwargs):
        process = start(*args, **kwargs)
        process.ownership_run_id = kwargs['env']['OMNI_CI_RUN_ID']
        return process
    monkeypatch.setattr(module.subprocess, 'Popen', marked_start)
    def health(url, process, timeout):
        if '.judge.asr.' in process.ownership_run_id:
            raise TimeoutError('later service failure')
    monkeypatch.setattr(module, '_wait_for_health', health)
    with pytest.raises(TimeoutError):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    report = _retained_report(tmp_path)
    assert report['status'] == 'failed'
    assert report['tags'] == ['managed-vision-vision']
    assert [service['status'] for service in report['services']] == ['completed', 'failed']
    assert report['services'][0]['results'][0]['returncode'] == 0
    assert len({service['ownership_run_id'] for service in report['services']}) == 2


def test_judge_later_configuration_failure_keeps_partial_report_failed(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}, 'asr_judge': {'rev'}})
    with pytest.raises(ValueError, match='not configured: asr'):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    report = _retained_report(tmp_path)
    assert report['status'] == 'failed'
    assert report['services'][0]['status'] == 'completed'
    assert report['error']['type'] == 'ValueError'


def test_judge_retries_keep_each_owned_attempt_report(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    monkeypatch.setattr(module, '_wait_for_health', _throw(TimeoutError('first attempt')))
    with pytest.raises(TimeoutError):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    first = _retained_report(tmp_path)['services'][0]
    first_path = Path(first['ownership_report'])
    first_bytes = first_path.read_bytes()
    assert json.loads(first_bytes) == first
    monkeypatch.setattr(module, '_wait_for_health', lambda *args: None)
    second = module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    service = second['services'][0]
    assert service['ownership_run_id'] != first['ownership_run_id']
    assert first_path.read_bytes() == first_bytes
    assert json.loads(Path(service['ownership_report']).read_text()) == service
    assert _retained_report(tmp_path) == second


@pytest.mark.parametrize('failed_copy', ['canonical', 'ownership'])
def test_judge_report_write_fault_preserves_primary_and_other_report_copy(tmp_path, monkeypatch, judge_evidence_setup, failed_copy):
    module, config, launched = judge_evidence_setup
    failure = TimeoutError('startup failure')
    monkeypatch.setattr(module, '_wait_for_health', _throw(failure))
    write = module._atomic_report
    def failing_write(path, report):
        if (path.name == 'managed-judges.json') == (failed_copy == 'canonical'):
            raise OSError(f'{failed_copy} write fault')
        write(path, report)
    def failed_start(*args):
        monkeypatch.setattr(module, '_atomic_report', failing_write)
        raise failure
    monkeypatch.setattr(module, '_wait_for_health', failed_start)
    with pytest.raises(TimeoutError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    assert any(f'{failed_copy} write fault' in note for note in failure.__notes__)
    other = (tmp_path / 'managed-judges.json' if failed_copy == 'ownership' else
             tmp_path / 'judges/services' / (launched[0]['OMNI_CI_RUN_ID'] + '.json'))
    assert json.loads(other.read_text())['status'] == 'failed'


def test_judge_owner_is_persisted_before_launch(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    start = module.subprocess.Popen
    def checked_start(*args, **kwargs):
        report = _retained_report(tmp_path)
        service = report['services'][0]
        assert report['status'] == 'running'
        assert service['status'] == 'starting'
        assert service['ownership_run_id'] == kwargs['env']['OMNI_CI_RUN_ID']
        assert service['cleanup']['status'] == 'not_started'
        assert json.loads(Path(service['ownership_report']).read_text()) == service
        return start(*args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', checked_start)
    module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)


def test_judge_completed_owner_is_durable_before_next_service(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, _ = judge_evidence_setup
    config['services']['asr'] = dict(config['services']['vision'])
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}, 'asr_judge': {'rev'}})
    start = module.subprocess.Popen
    seen = []
    def checked_start(*args, **kwargs):
        if '.judge.asr.' in kwargs['env']['OMNI_CI_RUN_ID']:
            report = _retained_report(tmp_path)
            vision, asr = report['services']
            assert report['status'] == 'running'
            assert vision['status'] == 'completed'
            assert vision['results'][0]['returncode'] == 0
            assert vision['cleanup']['matched_processes'] == [{'pid': 123}]
            assert vision['duration_seconds'] >= 0
            assert asr['status'] == 'starting'
            assert json.loads(Path(vision['ownership_report']).read_text()) == vision
            seen.append(True)
        return start(*args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', checked_start)
    module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert seen == [True]


def test_judge_initial_report_failure_prevents_unrecorded_launch(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, launched = judge_evidence_setup
    monkeypatch.setattr(module, '_persist_managed_report', _throw(OSError('initial report unavailable')))
    with pytest.raises(OSError, match='initial report unavailable'):
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert launched == []


def test_judge_completion_report_failure_stops_before_next_service(tmp_path, monkeypatch, judge_evidence_setup):
    module, config, launched = judge_evidence_setup
    config['services']['asr'] = dict(config['services']['vision'])
    monkeypatch.setattr(module, '_pending_kinds', lambda _: {'vision_judge': {'rev'}, 'asr_judge': {'rev'}})
    persist = module._persist_managed_report
    failure = OSError('completion checkpoint unavailable')
    def checked_persist(root, report):
        if report['status'] == 'running' and report['services'][-1]['status'] == 'completed':
            raise failure
        persist(root, report)
    monkeypatch.setattr(module, '_persist_managed_report', checked_persist)
    with pytest.raises(OSError) as caught:
        module.run_managed_judges(root=tmp_path, run_root=tmp_path, config=config)
    assert caught.value is failure
    assert len(launched) == 1
    report = _retained_report(tmp_path)
    assert report['status'] == 'failed'
    assert report['services'][0]['status'] == 'completed'
    assert report['services'][0]['cleanup']['matched_processes'] == [{'pid': 123}]
