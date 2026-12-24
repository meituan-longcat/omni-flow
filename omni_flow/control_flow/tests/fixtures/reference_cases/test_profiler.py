import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from omni_flow.control_flow_rust import profiler as pr
from omni_flow.control_flow_rust.timeline.recorder import TimelineRecorder
from omni_flow.control_flow_rust.timeline import collector, config
from omni_flow.compute_flow.entry.entry import EntryImpl


def test_native_profiler_captures_existing_threads_and_does_not_install_python_trace(tmp_path):
    controller = pr.ProcessProfiler()
    assert controller._executor is None
    assert controller.control({'action': 'status'}, 'test')['running'] is False
    assert controller._executor is None
    before = sys.getprofile()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: torch.ones(4)).result()
        started = controller.control({'action': 'start', 'session': 'native',
            'duration_s': 10, 'activities': ['CPU'], 'output_dir': str(tmp_path)}, 'encoder')
        assert started['success'] and started['all_threads']
        pool.submit(lambda: torch.ones(4) + 1).result()
        assert not controller.control({'action': 'start', 'session': 'other'}, 'encoder')['success']
        assert controller.control({'action': 'stop', 'session': 'other'}, 'encoder')['success']
        assert controller.control({'action': 'status'}, 'encoder')['running']
        result = controller.control({'action': 'stop', 'session': 'native'}, 'encoder')
        assert result['success'] and not result['running']
        names = {e['name'] for e in json.loads(open(result['path']).read())['traceEvents']}
        assert 'aten::add' in names
        assert not controller.control({'action': 'start', 'session': 'native'}, 'encoder')['success']
        assert not controller.control({'action': 'start', 'session': 'other'}, 'encoder')['success']
    assert sys.getprofile() is before
    controller.close()


def test_native_profiler_timeout_and_export_failure(tmp_path, monkeypatch):
    controller = pr.ProcessProfiler()
    assert controller.control({'action': 'start', 'session': 'timeout', 'duration_s': .05,
        'activities': ['CPU'], 'output_dir': str(tmp_path)}, 'MM')['success']
    deadline = time.monotonic() + 5
    while controller.control({'action': 'status'}, 'MM')['running'] and time.monotonic() < deadline:
        time.sleep(.01)
    assert not controller.control({'action': 'status'}, 'MM')['running']
    assert controller.control({'action': 'start', 'session': 'failure', 'duration_s': 10,
        'activities': ['CPU'], 'output_dir': str(tmp_path)}, 'MM')['success']
    def fail(*args): raise OSError('disk full')
    monkeypatch.setattr(controller._profile, 'export_chrome_trace', fail)
    stopped = controller.control({'action': 'stop', 'session': 'failure'}, 'MM')
    assert not stopped['success'] and not stopped['running']
    assert 'disk full' in stopped['error']
    controller.close()


def test_role_profiler_and_timeline_expire_together(tmp_path, monkeypatch):
    controller = pr.ProcessProfiler()
    monkeypatch.setattr(pr, 'process_profiler', controller)
    monkeypatch.setattr(config, '_ENABLED', False)
    rec = TimelineRecorder('decoder')
    owner = SimpleNamespace(name='decoder', instance_id='one')
    async def timeline(request):
        return collector.handle_ctrl(rec, 'decoder', 'one', await request.json())
    owner._handle_timeline_ctrl = timeline
    async def scenario():
        response = await pr.handle_control(owner, SimpleNamespace(json=AsyncMock(return_value={
            'action':'start', 'session':'capture', 'activities':['CPU'], 'duration_s':.05,
            'output_dir':str(tmp_path)})))
        assert response['success'] and rec.enabled()
        await asyncio.sleep(.2)
        assert not rec.enabled()
        assert owner._profiler_timeline_sessions == set()
        assert not controller.control({'action':'status'}, 'decoder')['running']
    try: asyncio.run(scenario())
    finally:
        rec.stop()
        controller.close()




def test_failed_native_stop_keeps_capture_owned_until_retry():
    controller = pr.ProcessProfiler()
    class Profile:
        attempts = 0
        def stop(self):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError('stop failed')
        def export_chrome_trace(self, path): pass
    controller._profile = Profile()
    controller._session = 'owned'
    controller._result = {'success': True, 'running': True, 'session': 'owned', 'path': '/unused'}
    failed = controller.control({'action':'stop', 'session':'owned'}, 'test')
    assert not failed['success'] and failed['running']
    assert not controller.control({'action':'start', 'session':'next'}, 'test')['success']
    stopped = controller.control({'action':'stop', 'session':'owned'}, 'test')
    assert stopped['success'] and not stopped['running']
    controller.close()


def test_backend_failure_rolls_back_native_and_timeline(tmp_path, monkeypatch):
    controller = pr.ProcessProfiler()
    monkeypatch.setattr(pr, 'process_profiler', controller)
    monkeypatch.setattr(config, '_ENABLED', False)
    rec = TimelineRecorder('llm')
    owner = SimpleNamespace(name='llm')
    async def timeline(request):
        return collector.handle_ctrl(rec, 'llm', 'one', await request.json())
    async def backend(body):
        raise RuntimeError('scheduler rejected profiler')
    owner._handle_timeline_ctrl = timeline
    owner._profiler_backend_control = backend
    async def scenario():
        return await pr.handle_control(owner, SimpleNamespace(json=AsyncMock(return_value={
            'action':'start','session':'bad','duration_s':10,'activities':['CPU'],'output_dir':str(tmp_path)})))
    try:
        result = asyncio.run(scenario())
        assert not result['success']
        assert not rec.enabled()
        assert not controller.control({'action':'status'}, 'llm')['running']
    finally:
        rec.stop()
        controller.close()


def test_sglang_partial_start_keeps_cleanup_identity():
    from omni_flow.compute_flow.llm.llm_backend import SglangBackend
    owner = SimpleNamespace(instance_id='worker', start_profile=AsyncMock(side_effect=RuntimeError('start failed')),
        stop_profile=AsyncMock(side_effect=RuntimeError('stop failed')))
    async def scenario():
        with pytest.raises(RuntimeError, match='stop failed'):
            await SglangBackend._profiler_backend_control(owner, {'action':'start','session':'one'})
        assert owner._native_backend_profiler_session == 'one'
        owner.stop_profile.side_effect = None
        await SglangBackend._profiler_backend_control(owner, {'action':'stop','session':'old'})
        assert owner._native_backend_profiler_session == 'one'
        await SglangBackend._profiler_backend_control(owner, {'action':'stop','session':'one'})
        assert owner._native_backend_profiler_session is None
    asyncio.run(scenario())


def test_timeline_stop_failure_still_stops_backend_and_can_retry(monkeypatch):
    controller = pr.ProcessProfiler()
    monkeypatch.setattr(pr, 'process_profiler', controller)
    owner = SimpleNamespace(name='llm', _profiler_timeline_sessions={'owned'},
        _handle_timeline_ctrl=AsyncMock(side_effect=RuntimeError('flush failed')),
        _profiler_backend_control=AsyncMock())
    request = SimpleNamespace(json=AsyncMock(return_value={'action':'stop', 'session':'owned'}))
    async def scenario():
        failed = await pr.handle_control(owner, request)
        assert not failed['success']
        owner._profiler_backend_control.assert_awaited_once()
        assert owner._profiler_timeline_sessions == {'owned'}
        owner._handle_timeline_ctrl.side_effect = None
        owner._handle_timeline_ctrl.return_value = {'success':True}
        assert (await pr.handle_control(owner, request))['success']
        assert not owner._profiler_timeline_sessions
    try:
        asyncio.run(scenario())
    finally:
        controller.close()


def test_external_backend_partial_failure_is_retried_at_deadline(tmp_path, monkeypatch):
    import weakref
    controller = pr.ProcessProfiler()
    monkeypatch.setattr(pr, 'process_profiler', controller)
    monkeypatch.setattr(pr, 'external_backends', weakref.WeakSet())
    class Backend:
        _profiler_session = None
        stop_attempts = 0
        async def profiler_control(self, body):
            if body['action'] == 'start':
                self._profiler_session = body['session']
                raise RuntimeError('partial child start')
            self.stop_attempts += 1
            if self.stop_attempts == 1:
                raise RuntimeError('first child stop failed')
            self._profiler_session = None
    backend = Backend()
    pr.external_backends.add(backend)
    owner = SimpleNamespace(name='diffusion')
    async def scenario():
        result = await pr.handle_control(owner, SimpleNamespace(json=AsyncMock(return_value={
            'action':'start', 'session':'external', 'duration_s':.05,
            'activities':['CPU'], 'output_dir':str(tmp_path)})))
        assert not result['success'] and result['backend_running']
        await asyncio.sleep(.2)
        assert backend._profiler_session is None and backend.stop_attempts == 2
        assert not controller.control({'action':'status'}, 'diffusion')['running']
    try:
        asyncio.run(scenario())
    finally:
        controller.close()


def test_invalid_stop_cannot_enter_timeline_or_backend_cleanup(monkeypatch):
    controller = pr.ProcessProfiler()
    monkeypatch.setattr(pr, 'process_profiler', controller)
    owner = SimpleNamespace(name='test', _handle_timeline_ctrl=AsyncMock(side_effect=AssertionError('unexpected cleanup')))
    async def scenario():
        for body in ({'action':'stop'}, {'action':'stop','session':[]}):
            result = await pr.handle_control(owner, SimpleNamespace(json=AsyncMock(return_value=body)))
            assert not result['success']
    try: asyncio.run(scenario())
    finally: controller.close()


def test_partial_native_start_is_stopped_before_returning_error(tmp_path, monkeypatch):
    controller = pr.ProcessProfiler()
    events=[]
    class PartialProfile:
        def start(self): events.append('start'); raise RuntimeError('partial Kineto start')
        def stop(self): events.append('stop')
        def export_chrome_trace(self, path): events.append('export')
    monkeypatch.setattr(torch.profiler, 'profile', lambda **kwargs: PartialProfile())
    result=controller.control({'action':'start','session':'partial','activities':['CPU'],
        'duration_s':10,'output_dir':str(tmp_path)}, 'test')
    assert not result['success'] and not result['running']
    assert events == ['start','stop','export']
    assert controller._profile is None
    controller.close()
