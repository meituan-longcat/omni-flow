"""Explicit mappings for SDK-private reader fault injection.

Each old parameter combination runs its own native test against the production
GraphCallContext and native destination registry. Rust origins record work in
the WorkLedger immediately; they do not retain Python's separate origin output
buffer. The corresponding assertion checks the actual pending physical reader.
After a shared announcement ACK, independent native senders can enter DATA in
either order; the announcement must name the first prepared delivery, and no
delivery may start before that ACK. Python's incidental single-loop entry order
is not imposed on the native threads.
The seven original functions contribute thirteen cases, with no skips.

The builder supplies OMNI_FLOW_NATIVE_TEST_BINARY/--native-test-binary. If the
full-suite runner must build it, it compiles exactly once before pytest starts,
using Cargo JSON output to identify the executable. Individual tests never build.
"""
from pathlib import Path
import ast
import json
import os
import subprocess

PREFIX = 'execution::engine::reader_contract_tests::'
CASES = {
    'test_owner_can_fence_a_reader_before_quiescent_work_publication': {
        (): 'owner_can_fence_a_reader_before_quiescent_work_publication'},
    'test_remote_concurrent_deliveries_wait_for_one_destination_announcement': {
        (): 'remote_concurrent_deliveries_wait_for_one_destination_announcement'},
    'test_owner_discovers_remote_next_hop_before_its_reader_finishes': {
        (): 'owner_discovers_remote_next_hop_before_its_reader_finishes'},
    'test_returning_data_to_graph_owner_needs_no_destination_announcement': {
        (): 'returning_data_to_graph_owner_needs_no_destination_announcement'},
    'test_cancelled_delivery_releases_only_after_reader_ownership_is_known': {
        (False, False): 'cancelled_delivery_local_rejected',
        (True, False): 'cancelled_delivery_remote_rejected',
        (False, True): 'cancelled_delivery_local_pending',
        (True, True): 'cancelled_delivery_remote_pending'},
    'test_same_owner_delivery_failure_uses_shared_resource_quarantine': {
        (False,): 'same_owner_delivery_failure_quarantines',
        (True,): 'same_owner_cancelled_delivery_quarantines'},
    'test_inbound_wait_for_previous_release_is_live_activity': {
        ('success',): 'inbound_previous_release_success_is_live_activity',
        ('failed',): 'inbound_previous_release_failure_is_live_activity',
        ('cancelled',): 'inbound_previous_release_observer_cancellation_is_live_activity'},
}
PARAMETERS = {
    'test_cancelled_delivery_releases_only_after_reader_ownership_is_known': ('remote', 'pending'),
    'test_same_owner_delivery_failure_uses_shared_resource_quarantine': ('cancelled',),
    'test_inbound_wait_for_previous_release_is_live_activity': ('outcome',),
}
assert sum(map(len, CASES.values())) == 13
assert len({name for cases in CASES.values() for name in cases.values()}) == 13


def adapt(source):
    """Keep original names/decorators/parameterization, replace private injection."""
    tree = ast.parse(source)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in CASES:
            found.add(node.name)
            parameters = PARAMETERS.get(node.name, ())
            arguments = ', '.join(parameters)
            call = f'run_native_reader_case({node.name!r}' + (', ' + arguments if arguments else '') + ')'
            node.body = ast.parse('from architecture_reader_cases import run_native_reader_case\n' + call).body
    if found != CASES.keys():
        raise AssertionError('reader mapping no longer matches original inventory: ' + repr(found ^ CASES.keys()))
    return ast.unparse(ast.fix_missing_locations(tree))


def build_test_binary(crate):
    result = subprocess.run(['cargo', 'test', '--offline', '--locked', '-p', 'omni-flow-control-core', '--lib', '--no-run', '--message-format=json'],
        cwd=crate, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if result.returncode:
        raise RuntimeError('native contract test build failed:\n' + result.stderr + result.stdout)
    binaries = []
    for line in result.stdout.splitlines():
        try: item = json.loads(line)
        except json.JSONDecodeError: continue
        if item.get('reason') == 'compiler-artifact' and item.get('profile', {}).get('test') and item.get('executable'):
            binaries.append(Path(item['executable']))
    if len(binaries) != 1:
        raise RuntimeError('expected exactly one native lib test executable: ' + repr(binaries))
    return binaries[0]


def run_native_reader_case(original, *parameters):
    name = CASES[original][parameters]
    binary = os.environ.get('OMNI_FLOW_NATIVE_TEST_BINARY')
    if not binary:
        raise AssertionError('reader contracts require the unified prebuilt native test binary; pass --native-test-binary')
    binary = Path(binary).resolve(strict=True)
    result = subprocess.run([str(binary), '--exact', PREFIX + name, '--nocapture'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
    assert result.returncode == 0, result.stdout
    assert 'running 1 test' in result.stdout and '1 passed; 0 failed;' in result.stdout, result.stdout
