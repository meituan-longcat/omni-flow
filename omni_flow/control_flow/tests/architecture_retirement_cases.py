"""Native equivalents for private reducer and cleanup fault injection.

The old tests replace a Python ``retains_request_data`` method with a flag.
Rust retirement reads its actual reducer, so these cases hold one of the two
required ABC inputs instead. The original MM release counts, TTL conditions,
ingress closing and retirement lease assertions remain in place. No runtime
policy is implemented here; these are test fixtures driving production state.
Coordinator cleanup spies run two distinct tests in the unified Rust binary:
one gates its actual heavy-state publication, the other fails both actual
runtime discards after their retained request state has been removed.

The result-owner authorization fixture holds the business callback's physical
cleanup on its existing release event. The Python engine schedules its failure
supervisor on the next event-loop turn; Rust can already finish cancellation
before the RESULT acknowledgement observer resumes. Holding real cleanup keeps
the original OPEN/FAILED assertions meaningful for both schedulers, and adds
checks for the unique reserved ERROR after that physical owner exits.
"""
def diagnostic_coordinators(context):
    from omni_flow.control_flow.tests.runtime_diagnostics import coordinators
    return coordinators(context)

import ast
import asyncio
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch


def native_start_with_binding_fault(engine, request, graph_call, inputs, **kwargs):
    """Fail actual native context setup before source scheduling.

    Python NodeExecutionCoordinator objects are read-only SDK views; patching
    their constructor injects a view failure after native setup, not the old
    coordinator construction failure this transaction test is intended to drive.
    """
    def fail(owner):
        assert owner.coordinator_nodes()
        raise RuntimeError('coordinator failed')
    return engine._native.start_graph_call(request, graph_call,
        engine.boundary.encode(request, dict(inputs)), {}, fail)


async def _partial_context(namespace, name, *, transport=None, releases=None):
    node = namespace['iface']('held', [namespace['dep'](namespace['ROOT'], 'request', 'request')],
                              abc={'request': 2})
    plan, worker = namespace['make_plan'](node), namespace['n']('held')
    request = namespace['RequestKey']('idle-resource', name)
    engine = namespace['ControlFlowEngine'](plan, {worker: lambda _: None},
        transport=transport, graph_id='graph-v1', local_role='worker')
    context = await engine.attach_remote_graph_call(request, worker, 'graph-v1',
        idle_resource_releaser=(lambda: releases.append(request)) if releases is not None else None)
    group = plan.group_plan(worker, '__abc__')
    event = namespace['retirement_data'](request, worker,
        source_node=group.slots[0].source_node, group_id=group.port.group_id,
        slot_id=group.slots[0].slot_id)
    return engine, context, request, worker, event


async def native_retained_resources(namespace):
    releases = []
    engine, context, request, worker, event = await _partial_context(namespace, 'retained', releases=releases)
    await context.receive(event, worker)
    runtime = diagnostic_coordinators(context)[worker].runtime
    assert runtime.retains_request_data(request)
    context._mark_resource_activity()
    context._acquire_activity('activation')
    await context._release_activity('activation')
    assert releases == []

    await runtime.discard_request(request)
    assert not runtime.retains_request_data(request)
    await context._inbound_delivery_started()
    await context._inbound_delivery_finished()
    await context._wait_for_idle_release()
    assert releases == [request]
    await engine.close_graph_call(request)


async def native_hard_orphan_retained(namespace):
    releases = []
    engine, context, request, worker, event = await _partial_context(namespace, 'hard-orphan', releases=releases)
    await context.receive(event, worker)
    runtime = diagnostic_coordinators(context)[worker].runtime
    assert runtime.retains_request_data(request)
    context._mark_resource_activity()
    with patch.dict(os.environ, {
        namespace['_REMOTE_IDLE_TTL_ENV']: '0.01',
        namespace['_REMOTE_HARD_ORPHAN_TTL_ENV']: '0.03',
    }):
        await context._inbound_delivery_started()
        await context._inbound_delivery_finished()
        await asyncio.sleep(0.015)
        assert request in engine._contexts
        await namespace['wait_for_remote_retire'](engine, request)
    assert releases == [request]
    assert not runtime.retains_request_data(request)


async def native_idle_retirement_reopens(namespace):
    from omni_flow.control_flow.tests.runtime_diagnostics import context_diagnostics as _native_diagnostic_context_diagnostics
    transport = namespace['GateRetirementFlushTransport']()
    engine, context, request, worker, event = await _partial_context(namespace, 'idle-retire-abort', transport=transport)
    retire = asyncio.create_task(context._retire_remote_idle())
    await transport.flush_entered.wait()
    # An already admitted callback can append its real input while retirement
    # joins ingress. Calling the context directly models that accepted callback;
    # a fresh transport dispatch is correctly rejected by the CAS lease.
    await context.receive(event, worker)
    runtime = diagnostic_coordinators(context)[worker].runtime
    assert runtime.retains_request_data(request)
    transport.flush_release.set()
    await retire

    assert request in engine._contexts
    assert _native_diagnostic_context_diagnostics(context)._closing is False
    assert _native_diagnostic_context_diagnostics(context)._remote_retiring is False
    assert request not in transport.handlers._terminal_closing
    assert request not in transport.handlers._retirement_leases
    await runtime.discard_request(request)
    await engine.close_graph_call(request)


def _run_native_tail_case(name):
    binary = os.environ.get('OMNI_FLOW_NATIVE_TEST_BINARY')
    if not binary:
        raise AssertionError('tail contracts require the unified prebuilt native test binary; pass --native-test-binary')
    result = subprocess.run([str(Path(binary).resolve(strict=True)), '--exact',
        'execution::engine::tail_contract_tests::' + name, '--nocapture'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
    assert result.returncode == 0, result.stdout
    assert 'running 1 test' in result.stdout and '1 passed; 0 failed;' in result.stdout, result.stdout


async def native_flush_precedes_final_cleanup_tail(namespace):
    _run_native_tail_case('flush_precedes_final_but_coordinator_cleanup_is_tail_work')


async def native_every_runtime_discard_keeps_frozen_final(namespace):
    _run_native_tail_case('heavy_tail_cleanup_attempts_every_active_runtime_without_rewriting_final')


def _native_owner_diagnostics(tree):
    """Inspect real Rust owners where the baseline inspects Python Tasks.

    Native reducers have no actor Task. Zero pending activations plus the
    original activity/lease assertions cover their physical request owners.
    The generator cancellation case cancels the native activation owner a
    second time while its actual SDK finally is blocked. Cancelling the inner
    business Task would bypass that owner, unlike the original outer activation
    Task injection. Original physical close/MM ordering assertions are retained.
    """
    replacements = {
        'assert_context_state_zero': [
            ('tuple((task.get_name(), task.done()) for task in context._tasks)',
             'context._snapshot()'),
            ('assert context._tasks == set()',
             "assert context._snapshot()['pending_activations'] == 0"),
        ],
        'test_remote_contexts_share_lazy_node_runtimes_without_assuming_path': [
            ('assert runtime_a._task is None',
             "assert runtime_a.snapshot()['runtime_requests'] == 0\nassert runtime_a.snapshot()['running_activations'] == 0"),
        ],
        'test_shared_transport_bootstraps_remote_without_a_second_source': [
            ('assert context._source_task is None',
             "assert context._snapshot()['source_drained']\nassert 'source' not in context.lifecycle.activity.counts"),
            ('assert context._finish_task is None',
             "assert not context.lifecycle.results.finished\nassert context.lifecycle.results.results == ()"),
        ],
        'test_started_remote_runtime_closes_from_foreign_event_loop': [
            ('assert runtime.owner_loop is owner_loop', 'assert runtime._owner_loop is owner_loop'),
            ('assert runtime._task is not None and (not runtime._task.done())',
             'assert not runtime._native.closed'),
            ('assert runtime._task.done()', 'assert runtime._native.closed'),
        ],
    }
    no_tasks = {
        'test_cross_context_slow_prefix_closes_without_sender_business_activity',
        'test_cross_context_hard_failure_cancels_blocked_sibling_as_failed',
        'test_nested_remote_failure_unwinds_ancestor_without_cancel_cycle',
    }
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name == 'test_origin_start_is_transactional_for_every_setup_phase':
            node.body = [item for item in node.body
                         if not (isinstance(item, ast.If) and ast.unparse(item.test) == "phase == 'coordinator'")]
            for position, item in enumerate(node.body):
                if isinstance(item, ast.AsyncFunctionDef) and item.name == 'run':
                    node.body[position:position] = ast.parse('''
from architecture_retirement_cases import native_start_with_binding_fault
start_graph_call = engine.start_graph_call
if phase == 'coordinator':
    start_graph_call = functools.partial(native_start_with_binding_fault, engine)
''').body
                    class StartCall(ast.NodeTransformer):
                        def visit_Attribute(self, value):
                            if ast.unparse(value) == 'engine.start_graph_call':
                                return ast.Name(id='start_graph_call', ctx=ast.Load())
                            return self.generic_visit(value)
                    StartCall().visit(item)
                    break
        pairs = replacements.get(node.name, [])
        if node.name in no_tasks:
            pairs = [('assert remote_context._tasks == set()',
                      "assert remote_context._snapshot()['pending_activations'] == 0")]
        if pairs:
            class Replace(ast.NodeTransformer):
                def visit_Assert(self, item):
                    text = ast.unparse(item)
                    for old, new in pairs:
                        if old in text:
                            return ast.parse(text.replace(old, new)).body
                    return item
            Replace().visit(node)
        if node.name == 'test_cancel_closes_yielded_forward_before_idle_resource_release':
            class CancellationOwner(ast.NodeTransformer):
                def visit_Assign(self, item):
                    if any(isinstance(target, ast.Name) and target.id == 'producer_task' for target in item.targets):
                        return ast.parse("assert handle._context._snapshot()['pending_activations'] > 0").body[0]
                    return self.generic_visit(item)
                def visit_Expr(self, item):
                    if ast.unparse(item) == 'producer_task.cancel()':
                        return ast.parse("handle._context._native.cancel('repeat activation cancellation')").body[0]
                    return self.generic_visit(item)
                def visit_Assert(self, item):
                    if ast.unparse(item) == 'assert not producer_task.done()':
                        return ast.parse("assert handle._context._snapshot()['pending_activations'] > 0").body[0]
                    return self.generic_visit(item)
            CancellationOwner().visit(node)
    return tree


def _native_result_owner_physical_cleanup(tree):
    """Retain every original authorization assertion behind a real owner.

    Only the business fixture changes: its cancelled callback awaits the
    original release event in finally. No native state or scheduling is changed.
    The extra assertions distinguish an unreserved failure candidate from the
    unique ERROR the owner reserves after business cleanup has actually ended.
    """
    name = 'test_result_owner_rejects_unreserved_final_and_error'
    case = next(node for node in tree.body
                if isinstance(node, ast.AsyncFunctionDef) and node.name == name)
    work = next(node for node in case.body
                if isinstance(node, ast.AsyncFunctionDef) and node.name == 'work')
    assert [ast.unparse(item) for item in work.body] == [
        'entered.set()', 'await release.wait()', 'return None'
    ], 'result-owner business fixture changed'
    release = next(index for index, node in enumerate(case.body)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'release'
                           for target in node.targets))
    case.body[release + 1:release + 1] = ast.parse(
        '_physical_owner_exited = asyncio.Event()').body
    work.body[1:] = [ast.Try(body=work.body[1:], handlers=[], orelse=[], finalbody=ast.parse('''
await release.wait()
_physical_owner_exited.set()
''').body)]
    checks = next(node for node in case.body if isinstance(node, ast.Try))
    state_assertion = next(index for index, node in enumerate(checks.body)
                           if ast.unparse(node) == "assert handle._context.lifecycle.results.state == 'OPEN'")
    checks.body[state_assertion:state_assertion] = ast.parse(
        'assert not _physical_owner_exited.is_set()').body
    case.body.extend(ast.parse('''
await asyncio.wait_for(_physical_owner_exited.wait(), 1.0)
results = await asyncio.wait_for(handle.drain(), 1.0)
assert len(results) == 1
assert results[0].kind is ResultKind.ERROR
assert results[0].error == 'forged-error'
assert results[0].sequence != forged_error.sequence
assert results[0].result_id != forged_error.result_id
await engine.close()
''').body)
    return tree


def adapt(source):
    tree = ast.parse(source)
    cases = {
        'test_idle_resource_release_waits_for_reducer_owned_values': 'native_retained_resources',
        'test_hard_orphan_ttl_discards_retained_values_and_retires': 'native_hard_orphan_retained',
        'test_idle_retirement_reopens_admission_if_quiescence_changes': 'native_idle_retirement_reopens',
        'test_flush_precedes_final_but_coordinator_cleanup_is_tail_work': 'native_flush_precedes_final_cleanup_tail',
        'test_heavy_tail_cleanup_attempts_every_active_runtime_without_rewriting_final': 'native_every_runtime_discard_keeps_frozen_final',
    }
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name in cases:
            helper = cases[node.name]
            node.body = ast.parse(f'from architecture_retirement_cases import {helper}\nawait {helper}(globals())').body
            seen.add(node.name)
    assert seen == set(cases), 'original retained-reducer retirement mapping changed'
    tree = _native_result_owner_physical_cleanup(_native_owner_diagnostics(tree))
    return ast.unparse(ast.fix_missing_locations(tree))
