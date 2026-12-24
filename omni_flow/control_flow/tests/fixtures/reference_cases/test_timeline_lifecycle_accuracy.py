"""Regression for lease RPCs reopening an already-finished activation."""
import asyncio
from types import SimpleNamespace
import pytest
from omni_flow.control_flow.timeline import config
from omni_flow.control_flow.timeline.context import get_current_span, set_current_span, reset_current_span
from omni_flow.control_flow.timeline.event import SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl


@pytest.mark.asyncio
async def test_background_lease_closes_independent_spans_and_preserves_parent(monkeypatch):
    monkeypatch.setattr(config, '_ENABLED', False)
    rec = TimelineRecorder('prefill')
    rec.begin_profile_session('capture')
    request = RequestKey('session', 'gc')
    old = SpanKey.for_request(request, 'prefill', 'parse_request', 'old')
    rec.record(old, '_start')
    rec.close_span(old)
    token = set_current_span(old)
    seen = []
    async def rpc(**kwargs):
        key = get_current_span()
        seen.append((kwargs['action'], key))
        rec.value('mm_rpc_session_global_params_lifecycle_total_ms', 1)
        return True
    role = SimpleNamespace(_timeline=rec, memory_manager=SimpleNamespace(session_global_params_lifecycle_async=rpc))
    try:
        async with RoleImpl._session_global_params_lifecycle(role, request=request,
                param_names=['kv'], ttl_ms=9):
            await asyncio.sleep(.015)
        assert get_current_span() == old
        assert {action for action, _ in seen} >= {'acquire', 'renew', 'release'}
        assert all(key != old and key.session_id == 'session' for _, key in seen)
        assert not rec._active
        trace = rec.request_trace('session:gc')
        assert len(trace['spans']) == len(seen)
        assert all(s['closed'] and [e['tag'] for e in s['events']] == ['_start', '_end'] for s in trace['spans'])
    finally:
        reset_current_span(token)
        rec.end_profile_session('capture')
        rec.stop()


def test_request_operation_closes_on_error_and_reports_clock_correction(monkeypatch):
    monkeypatch.setattr(config, '_ENABLED', True)
    rec = TimelineRecorder('mm')
    try:
        with pytest.raises(RuntimeError, match='business'):
            with rec.request_operation(RequestKey('s', 'g'), 'release', expected_epoch=rec.capture_epoch):
                raise RuntimeError('business')
        assert not rec._active
        key = SpanKey('g', 'mm', 'rpc', 'a', session_id='s')
        rec.record(key, '_start', ts=2)
        rec.record(key, '_end', ts=1)
        event = rec._active[key].events[-1]
        assert event.ts == 2 and event.attrs['raw_ts'] == 1
        assert event.attrs['timestamp_clamp_ms'] == 1000
        assert rec.diagnostics()['timestamp_clamps'] == 1
    finally:
        rec.stop()


@pytest.mark.asyncio
async def test_disabled_lease_does_not_construct_observation_context(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('disabled observation entered')
    rec = SimpleNamespace(enabled=lambda:False, request_operation=forbidden)
    actions=[]
    async def rpc(**kwargs):
        actions.append(kwargs['action'])
        return True
    role=SimpleNamespace(_timeline=rec, memory_manager=SimpleNamespace(session_global_params_lifecycle_async=rpc))
    async with RoleImpl._session_global_params_lifecycle(role, request=RequestKey('s','g'), param_names=['kv']):
        pass
    assert actions==['acquire','release']


def test_old_lease_cannot_record_into_next_capture(monkeypatch):
    monkeypatch.setattr(config, '_ENABLED', False)
    rec=TimelineRecorder('prefill')
    rec.begin_profile_session('one')
    old_epoch=rec.capture_epoch
    rec.end_profile_session('one')
    rec.begin_profile_session('two')
    try:
        with rec.request_operation(RequestKey('s','old'), 'renew', expected_epoch=old_epoch):
            assert get_current_span() is None
            rec.value('late_rpc_ms', 10)
        assert not rec._active
        assert not rec.request_trace_summaries()
    finally:
        rec.end_profile_session('two')
        rec.stop()


def test_operation_end_after_capture_rollover_does_not_reopen_span(monkeypatch):
    monkeypatch.setattr(config, '_ENABLED', False)
    rec=TimelineRecorder('prefill')
    rec.begin_profile_session('one')
    try:
        with rec.request_operation(RequestKey('s','g'), 'release', expected_epoch=rec.capture_epoch):
            rec.end_profile_session('one')
            assert rec.diagnostics()['last_profile_incomplete_spans']==1
            rec.begin_profile_session('two')
        assert not rec._active
        assert not rec.request_trace_summaries()
        assert rec.profile_status('two')['active_spans']==0
    finally:
        rec.end_profile_session('two')
        rec.stop()
