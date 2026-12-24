"""Explicit replacements for Python-container and actor inspection only.

The original behavioral assertions and payload weakrefs remain unchanged.
Route retirement reads the actual request-indexed native cache; it cannot be
instrumented by replacing the Python dictionary returned by a read-only view.
The shared reducer observes its native actor's closed state instead of a Python
Task that the Rust implementation does not create.
"""
import ast
import os
from pathlib import Path
import subprocess


def run_native_fence_case(name, cancel_before_start=None):
    if name == 'finished_fence':
        name = ('finished_fence_queued_cancellation_releases_owner_and_does_not_resend'
                if cancel_before_start else 'finished_fence_execution_releases_owner_and_does_not_resend')
    binary = os.environ.get('OMNI_FLOW_NATIVE_TEST_BINARY')
    assert binary, 'fence contracts require the unified prebuilt native test binary'
    result = subprocess.run([str(Path(binary).resolve(strict=True)), '--exact',
        'execution::engine::fence_contract_tests::' + name, '--nocapture'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
    assert result.returncode == 0, result.stdout
    assert 'running 1 test' in result.stdout and '1 passed; 0 failed;' in result.stdout, result.stdout


def adapt_routes(source):
    tree = ast.parse(source)
    case = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                and node.name == 'test_route_retirement_is_request_local_and_allows_reinstall')
    matches = 0
    for index, statement in enumerate(case.body):
        if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Attribute) and target.attr == '_routes'
                for target in statement.targets):
            case.body[index:index + 1] = ast.parse(
                'assert {request: len(routes) for request, routes in cache._routes.items()} == {left: 2, right: 1}').body
            matches += 1
    assert matches == 1, 'original native-route inspection mapping changed'
    return ast.unparse(ast.fix_missing_locations(tree))


def adapt_work(source):
    tree = ast.parse(source)
    case = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'test_shared_reducer_does_not_retain_initial_delivery_payload')
    matches = 0
    for statement in ast.walk(case):
        if isinstance(statement, ast.Assert) and ast.unparse(statement.test) == 'not runtime._task.done()':
            statement.test = ast.parse('not runtime._native.closed', mode='eval').body
            matches += 1
    assert matches == 1, 'original native-actor inspection mapping changed'
    mappings = {
        'test_finished_fence_does_not_retain_task_context_or_resend':
            "run_native_fence_case('finished_fence', cancel_before_start)",
        'test_late_descendant_fence_failure_wakes_owner_already_waiting_for_work':
            "run_native_fence_case('late_descendant_fence_failure_wakes_owner_waiting_for_work')",
    }
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in mappings:
            node.body = ast.parse('from architecture_work_cases import run_native_fence_case\n' + mappings[node.name]).body
            seen.add(node.name)
    assert seen == set(mappings), 'original private fence fault injection inventory changed'
    return ast.unparse(ast.fix_missing_locations(tree))
