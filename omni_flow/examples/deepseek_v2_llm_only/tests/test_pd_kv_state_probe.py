"""Diagnostic acceptance must fail closed on missing phase/drain/protocol evidence."""
import asyncio
import copy
import json

import pytest

from omni_flow.examples.deepseek_v2_llm_only import pd_kv_state_probe as probe


def idle(role='llm'):
    return dict(name=f'actor-{role}', namespace='test', role=role,
                snapshot=dict.fromkeys(probe.TOP_COUNTERS, 0) |
                {'cleanup_indexes': dict.fromkeys(probe.CLEANUP_COUNTERS, 0),
                 'native_engines': {'graph': {'active_activations': 0}}})


@pytest.mark.parametrize('field', probe.TOP_COUNTERS + probe.CLEANUP_COUNTERS)
def test_physical_owner_leak_and_missing_counters_fail(field):
    row = idle()
    target = row['snapshot'] if field in probe.TOP_COUNTERS else row['snapshot']['cleanup_indexes']
    assert probe.lifecycle_issues([row]) == []
    target[field] = 1
    assert probe.lifecycle_issues([row])
    del target[field]
    assert probe.lifecycle_issues([row])
    target[field] = False
    assert probe.lifecycle_issues([row])


def test_actor_selection_rejects_partial_duplicate_and_foreign_role_sets():
    def actor(group, role):
        return dict(name=f'group_{group}_grp_replica_0_role_{role}_ip_127.0.0.1_port_123_replica_0_node_0', namespace='test')
    expected = dict(entry=1, llm_prefill=1, llm=1)
    rows = [actor('owned-p', 'entry'), actor('owned-p', 'llm_prefill'), actor('owned-d', 'llm')]
    unrelated = [actor('owned-p-other', 'unrelated'), {'name': 'mm_actor_owned-p_0_node0'}]
    assert len(probe.select_actors(rows + unrelated, ('owned-p', 'owned-d'), expected)) == 3
    for invalid in (rows[:-1], rows + rows[:1], rows + [actor('owned-p', 'unrelated')]):
        with pytest.raises(ValueError):
            probe.select_actors(invalid, ('owned-p', 'owned-d'), expected)


def test_prefill_cancellation_requires_observed_phase_before_decode():
    async def run():
        p = probe.Probe([], timeout_s=0.01, poll_s=0.001)
        rows = [idle('llm_prefill'), idle('llm')]
        rows[0]['snapshot']['active_requests'] = 1
        rows[1]['snapshot']['active_requests'] = 1
        rows[0]['snapshot']['native_engines']['graph']['active_activations'] = 1
        rows[1]['snapshot']['native_engines']['graph']['active_activations'] = 1
        task = asyncio.create_task(asyncio.sleep(5))
        async def snapshot():
            return copy.deepcopy(rows)
        p.snapshot = snapshot
        try:
            with pytest.raises(RuntimeError, match='no actual llm_prefill activity'):
                await p.phase_active('llm_prefill', task, exclude_roles=('llm',))
            rows[1]['snapshot']['native_engines']['graph']['active_activations'] = 0
            assert [row['role'] for row in await p.phase_active('llm_prefill', task, exclude_roles=('llm',))] == ['llm_prefill']
            assert rows[1]['snapshot']['active_requests'] == 1
            rows[0]['snapshot']['active_requests'] = 0
            rows[1]['snapshot']['active_requests'] = 0
            rows[0]['snapshot']['native_engines']['graph']['active_activations'] = 0
            assert await p.drained() == rows
            rows[0]['snapshot']['quarantined_resources'] = 1
            with pytest.raises(RuntimeError, match='did not drain'):
                await p.drained()
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    asyncio.run(run())


def test_completed_request_cannot_count_as_cancellation_coverage():
    async def run():
        p = probe.Probe([], timeout_s=0.01, poll_s=0.001)
        task = asyncio.create_task(asyncio.sleep(0))
        await task
        with pytest.raises(RuntimeError, match='completed before observing'):
            await p.phase_active('llm', task)
    asyncio.run(run())


@pytest.mark.parametrize('mode', ['success', 'whitespace', 'short', 'missing_count', 'no_done', 'empty', 'stream_error', 'http_error'])
def test_actual_http_stream_requires_nonempty_complete_error_free_protocol(mode,tmp_path):
    async def run():
        import aiohttp
        from aiohttp import web
        async def handler(request):
            await request.json()
            if mode == 'http_error':
                return web.Response(status=500, text='failed')
            content = '' if mode == 'empty' else '\n\n' if mode == 'whitespace' else 'hello'
            event = {'choices': [{'delta': {'content': content}}]}
            if mode != 'missing_count':
                event['usage'] = {'completion_tokens': 1 if mode == 'short' else 2}
            if mode == 'stream_error':
                event = {'error': {'message': 'native publication failed'}}
            body = 'data: ' + json.dumps(event) + '\n\n'
            if mode != 'no_done':
                body += 'data: [DONE]\n\n'
            return web.Response(text=body, content_type='text/event-stream')
        app = web.Application()
        app.router.add_post('/v1/chat/completions', handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            call = probe.consume(f'http://127.0.0.1:{port}/v1/chat/completions', {'stream': True, 'max_tokens': 2},10,tmp_path/'native')
            if mode in ('success', 'whitespace'):
                result = await call
                assert result['done'] and result['text'] == ('\n\n' if mode == 'whitespace' else 'hello')
                assert result['output_tokens'] == 2
                assert result['timing_identity'] == 'rust-client-send-to-drain-v1'
            else:
                with pytest.raises(RuntimeError):
                    await call
        finally:
            await runner.cleanup()
    asyncio.run(run())


def test_replay_payload_is_persisted_before_response_and_does_not_alias_input(tmp_path):
    report = {}
    request = {'messages': [{'role': 'user', 'content': 'same logical input'}],
               'stream': True, 'temperature': 0, 'max_tokens': 32}
    output = tmp_path / 'result.json'
    probe.record_request(report, output, 'cold', request)
    request['messages'][0]['content'] = 'caller mutation'
    stored = json.loads(output.with_suffix('.requests.json').read_text())
    assert stored == report['requests']
    assert stored[0]['payload']['messages'][0]['content'] == 'same logical input'
    assert not output.exists()  # Input evidence exists before any test verdict.
    probe.record_request(report, output, 'warm', stored[0]['payload'])
    stored = json.loads(output.with_suffix('.requests.json').read_text())
    assert [row['id'] for row in stored] == ['cold', 'warm']
    assert stored[0]['payload'] == stored[1]['payload']


def test_admitted_waiter_is_not_a_running_compute_phase():
    row = idle()
    row['snapshot']['active_requests'] = 1
    assert not probe.role_compute_active(row)
    row['snapshot']['native_engines']['graph']['active_activations'] = 1
    assert probe.role_compute_active(row)
    row['snapshot']['active_requests'] = 0
    assert probe.lifecycle_issues([row])
    row['snapshot']['native_engines']['graph']['active_activations'] = 0
    assert probe.lifecycle_issues([row]) == []
    for invalid in (True, -1, None):
        row['snapshot']['native_engines']['graph']['active_activations'] = invalid
        with pytest.raises(RuntimeError, match='activation counter'):
            probe.role_compute_active(row)
    del row['snapshot']['native_engines']
    with pytest.raises(RuntimeError, match='execution counters'):
        probe.role_compute_active(row)


@pytest.mark.parametrize('mismatch, fail_drain', [(False, None), (True, None), (True, 3), (True, 6), (False, 'response'), (False, 'phase')])
def test_text_differences_preserve_cancel_coverage_and_drain_failures(
    tmp_path, monkeypatch, mismatch, fail_drain,
):
    from types import SimpleNamespace

    phases, cancelled = [], []
    drains = 0

    class ObservedProbe:
        def __init__(self, *args, **kwargs):
            self.observations = []

        async def drained(self):
            nonlocal drains
            drains += 1
            if fail_drain and drains == fail_drain:
                raise RuntimeError('physical lifecycle did not drain')

        async def phase_active(self, role, task, *, exclude_roles=()):
            await asyncio.sleep(0)
            assert not task.done()
            if fail_drain == "phase":
                raise RuntimeError("phase observation failed")
            phases.append(role)
            return [{'name': role}]

    changed = 'different' if mismatch else 'same'
    texts = iter(['same', changed, 'continuation', changed, changed, changed])

    async def consume(url, request, timeout_s, directory):
        if request['max_tokens'] != 32:
            try:
                await asyncio.Future()
            finally:
                cancelled.append(request['max_tokens'])
        if fail_drain == 'response':
            raise RuntimeError('stream failed')
        return {'text': next(texts), 'done': True}

    monkeypatch.setattr(probe, 'Probe', ObservedProbe)
    monkeypatch.setattr(probe, 'consume', consume)
    args = SimpleNamespace(timeout_s=1, poll_s=0.001, prompt_key='fixed',
                           model='model', url='http://unused', output=tmp_path/'result.json')
    report = {'cases': []}

    async def run():
        if fail_drain:
            with pytest.raises(RuntimeError, match={'phase': 'phase observation failed',
                    'response': 'stream failed'}.get(fail_drain, 'physical lifecycle did not drain')):
                await probe.exercise(args, [], report)
        else:
            await probe.exercise(args, [], report)

    asyncio.run(run())
    if fail_drain == 'response':
        assert drains == 2 and not report['cases']
    elif fail_drain == 'phase':
        assert drains == 6 and cancelled == [256]
    elif fail_drain == 3:
        assert len(report['cases']) == 1 and not phases and not cancelled
    elif fail_drain == 6:
        assert len(report['cases']) == 4
        assert phases == ['llm_prefill'] and cancelled == [256]
        assert report['text_differences'] == ['repeat_prefix', 'isolated_session']
    else:
        assert len(report['cases']) == 8 and drains == 9
        assert phases == ['llm_prefill', 'llm'] and cancelled == [256, 1024]
        assert all(case['drained'] for case in report['cases'])
        assert report['text_differences'] == (['repeat_prefix', 'isolated_session',
            'prefill_disconnect_recovery', 'decode_disconnect_recovery'] if mismatch else [])


def test_observed_cross_host_slots_reject_colocation_and_device_aliasing():
    from omni_flow.examples.deepseek_v2_llm_only.pd_kv_state_probe import placement_issues
    from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import topology
    layout = topology('p2dpa2_x2')
    rows = [dict(role=role, node_id=node, devices=[device])
            for node in ('host-a', 'host-b')
            for role, device in (('llm', '0'), ('llm_prefill', '1'))]
    assert not placement_issues(rows, layout)
    overlapping = [dict(row, devices=['0']) for row in rows]
    assert any('overlaps' in problem for problem in placement_issues(overlapping, layout))
    colocated = [dict(row, node_id='host-a') for row in rows]
    assert any('host placement' in problem for problem in placement_issues(colocated, layout))
