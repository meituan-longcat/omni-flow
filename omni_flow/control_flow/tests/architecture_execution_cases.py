"""Explicit native equivalents for private Python actor construction spies."""
from omni_flow.control_flow.tests.runtime_diagnostics import context_diagnostics as _native_diagnostic_context_diagnostics
import asyncio
import json


def native_binding_rollback(ControlFlowEngine, make_plan, iface, dep, n, ROOT, RequestKey):
    async def scenario():
        step = iface('binding_failure', [dep(ROOT, 'request', 'request')])
        engine = ControlFlowEngine(make_plan(step), {n('binding_failure'): lambda _: None})
        def fail(owner):
            # This is the real prepared native context setup, before source
            # scheduling, rather than an unreachable Python class patch.
            assert owner.coordinator_nodes()
            raise RuntimeError('binding construction failed')
        try:
            engine._native.start_graph_call(
                RequestKey('binding-failure', 'request'), ROOT,
                {'request': 'value'}, {}, fail)
        except RuntimeError as error:
            assert 'binding construction failed' in str(error)
        else:
            raise AssertionError('binding construction unexpectedly succeeded')
        failed = engine._contexts.get(RequestKey('binding-failure', 'request'))
        if failed is not None:
            await _native_diagnostic_context_diagnostics(failed)._finish_task
        snapshot = engine._native.snapshot()
        assert snapshot['runtime_count'] > 0
        assert snapshot['contexts'] == 0
        later = engine.start_graph_call(RequestKey('binding-retry', 'request'), ROOT, {'request': 'retry'})
        await later.drain()
        await engine.shutdown()
        # Failed initialization remains owned until shutdown joins its physical
        # rollback. Inspect the indexes after that fence, not just logical removal.
        assert all(count == 0 for count in engine._native.snapshot()['cleanup_indexes'].values())
    asyncio.run(asyncio.wait_for(scenario(), 3.0))


def native_activation_probe_rechecks_fence(ControlFlowEngine, GraphCallContext, make_plan, iface, dep, ROOT, RequestKey):
    async def scenario():
        context = None
        async def probe(_):
            context._native.cancel('fenced while probe was suspended')
            return False
        engine = ControlFlowEngine(make_plan(iface('node', [dep(ROOT, 'request', 'request')])),
            {}, cancel_probe_fn=probe)
        context = GraphCallContext(engine, RequestKey('probe-session', 'request'), ROOT, {}, {}, remote=True)
        assert await context.admit_activation(None) is False
        assert not context.allows_business
        await engine.shutdown()
    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def native_cancelled_admission_releases_queue(GCScheduler):
    async def scenario():
        scheduler = GCScheduler()
        assert await scheduler.admit('session', 'head') is True
        waiting = scheduler._native.admit('session', 'cancelled-before-observation')
        assert scheduler.queue_depth('session') == 2
        assert waiting.cancel()
        assert scheduler.queue_depth('session') == 1
        await scheduler.on_gc_finished('session', 'head')
        assert scheduler.queue_depth('session') == 0
        assert await scheduler.admit('session', 'reuse') is True
        await scheduler.on_gc_finished('session', 'reuse')
        assert scheduler.queue_depth('session') == 0
    asyncio.run(asyncio.wait_for(scenario(), 2.0))


def native_prestart_cancellation_releases_activity(ControlFlowEngine, make_plan, iface, dep, n, ROOT, RequestKey):
    """Cancel a real admitted activation before its first business step."""
    async def scenario():
        entered = []
        observed = []
        request = RequestKey('admission', 'prestart-cancel')
        engine = None
        async def cancel_before_start(key):
            context = engine._contexts.get(key)
            if context is None:
                return False
            state = context._snapshot()
            if state['pending_activations']:
                observed.append(state['activity'].get('activation', 0))
                return True
            return False
        engine = ControlFlowEngine(
            make_plan(iface('sink', [dep(ROOT, 'request', 'request')])),
            {n('sink'): lambda _: entered.append(True)},
            cancel_probe_fn=cancel_before_start)
        handle = await engine.start_graph_call(request, ROOT, {'request': 1})
        await asyncio.wait_for(handle.drain(), 0.5)
        assert observed and all(count > 0 for count in observed)
        assert entered == []
        assert _native_diagnostic_context_diagnostics(handle._context).lifecycle.activity.counts == {}
        assert handle._context._snapshot()['pending_activations'] == 0
        await engine.close()
    asyncio.run(scenario())
