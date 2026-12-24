import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from omni_flow.deploy.webui import server


def test_trace_files_and_removed_function_api(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'PROFILER_DIR', tmp_path / 'traces')
    server.PROFILER_DIR.mkdir()
    (server.PROFILER_DIR / 'tp0.trace.json').write_text('{"traceEvents": []}')
    outside = tmp_path / 'private.json'
    outside.write_text('private')
    (server.PROFILER_DIR / 'outside.json').symlink_to(outside)
    client = TestClient(server.app)
    traces = client.get('/api/profiler/traces').json()['traces']
    assert len(traces) == 1
    assert client.get('/api/profiler/traces/' + traces[0]['id']).json() == {'traceEvents': []}
    assert client.get('/api/profiler/traces/missing').status_code == 404
    assert client.get('/api/function-traces').status_code == 404
    assert client.post('/api/function-traces/capture', json={}).status_code == 404
    page = (Path(server.STATIC_DIR) / 'index.html').read_text()
    assert 'data-tab="profiler"' in page
    assert 'data-tab="timeline"' in page and 'data-tab="request-timeline"' not in page
    assert 'pane-function-trace' not in page


@pytest.mark.parametrize('body', [[], {}, {'action': []}, {'action': 'start', 'duration_s': 0},
    {'action': 'start', 'activities': ['Python']}, {'action': 'start', 'url': 'file:///tmp'}])
def test_profile_rejects_invalid_options(body):
    assert TestClient(server.app).post('/api/profiler/control', json=body).status_code == 400


@pytest.mark.parametrize('action', ['start', 'stop'])
@pytest.mark.parametrize('success', [True, False])
def test_profile_forwards_controls_without_python_stacks(monkeypatch, action, success):
    calls = []
    class Response:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def json(self, **kwargs): return {'success': success, 'participants': []}
    class Session(Response):
        def __init__(self, **kwargs): pass
        def post(self, url, **kwargs):
            calls.append((url, kwargs))
            return Response()
    monkeypatch.setattr(server.native_http, 'ClientSession', Session)
    monkeypatch.setattr(server, '_is_proxy_target_allowed', lambda url: True)
    response = asyncio.run(server.api_profiler_control(SimpleNamespace(json=AsyncMock(return_value={
        'action': action, 'url': 'http://entry:8181', 'session': 'test', 'duration_s': 7}))))
    assert response.status_code == (200 if success else 502)
    url, kwargs = calls[0]
    assert url == 'http://entry:8181/profiler'
    assert kwargs['allow_redirects'] is False
    if action == 'start':
        assert kwargs['json']['activities'] == ['CPU', 'GPU']
        assert kwargs['json']['with_stack'] is False
        assert kwargs['json']['record_shapes'] is False
        assert kwargs['json']['duration_s'] == 7
    else:
        assert kwargs['json'] == {'action': 'stop', 'session': 'test'}


def test_timeline_profile_download_endpoint_is_scoped_to_profile_dir(tmp_path, monkeypatch):
    profile_dir = tmp_path / 'timeline_profiles'
    profile_dir.mkdir()
    report_file = profile_dir / 'timeline-123.json'
    report_file.write_text('{"llm": {}}')
    outside = tmp_path / 'secret.json'
    outside.write_text('secret')
    (profile_dir / 'escape.json').symlink_to(outside)
    monkeypatch.setattr(server, '_TIMELINE_PROFILE_DIR', profile_dir)
    client = TestClient(server.app)
    ok = client.get('/api/timeline/profile/download/timeline-123.json')
    assert ok.status_code == 200
    assert ok.json() == {'llm': {}}
    assert client.get('/api/timeline/profile/download/escape.json').status_code == 404
    assert client.get('/api/timeline/profile/download/missing.json').status_code == 404
