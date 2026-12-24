"""Original predecessor/lease/order assertions target shared native reducers."""
from test_python_roles import BLOCK_OLD, run_python


def test_original_native_ledger_assertions():
    run_python(BLOCK_OLD + '''
import ast,inspect
from pathlib import Path
import pytest
from omni_flow.control_flow.sdk.protocol import ActivationOutcome, LeaseOutcome, ProtocolInvariantError, RequestKey, make_lease_id, make_lease_seal
from omni_flow.control_flow.tests.runtime_diagnostics import LeaseRegistry,LeaseState,OrderBarrier,PredecessorLedger
from omni_flow.control_flow.tests.runtime_diagnostics import Milestone
from omni_flow.control_flow.sdk.payload import RuntimeInvariantError
import omni_flow.control_flow.tests.runtime_diagnostics as leases_module
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_runtime_ledgers.py')
names={'test_predecessor_chain_releases_only_explicit_stage_and_parallel_facets',
       'test_logical_order_barrier_waits_for_all_parallel_sink_groups',
       'test_skipped_logical_order_event_releases_explicit_successor',
       'test_closing_predecessor_scope_with_unknown_id_is_a_protocol_error',
       'test_self_contained_lease_seal_resolves_for_both_arrival_orders',
       'test_lease_scope_slot_index_avoids_read_path_id_derivation',
       'test_self_contained_seal_rejects_conflicting_child_set',
       'test_lease_discard_preserves_interleaved_requests_and_reusable_ids',
       'test_order_barrier_request_cleanup_preserves_other_requests_without_scan'}
nodes=[node for node in ast.parse(path.read_text()).body
       if isinstance(node,ast.FunctionDef) and node.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())
for name in sorted(names):
    function=globals()[name]
    with pytest.MonkeyPatch.context() as monkeypatch:
        function(monkeypatch) if inspect.signature(function).parameters else function()
''')
