"""Original node assertions exercised through typed native reducer views."""
from test_python_roles import BLOCK_OLD, run_python


def test_original_node_request_isolation_grouping_order_and_thread_bridge():
    run_python(BLOCK_OLD + '''
from __future__ import annotations
import ast,inspect
from pathlib import Path
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_runtime_groups.py')
source=path.read_text().replace('from __future__ import annotations', '')
source=source.replace('omni_flow.control_flow.', 'omni_flow.control_flow.')
nodes=[]
for node in ast.parse(source).body:
    if isinstance(node, ast.ImportFrom) and node.module in (
        'omni_flow.control_flow.runtime.buckets',
        'omni_flow.control_flow.sdk.transport',
        'omni_flow.control_flow.sdk.role'):
        continue
    if isinstance(node, ast.Import) and any(alias.name.endswith('.runtime.buckets') for alias in node.names):
        continue
    nodes.append(node)
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(ast.unparse(ast.Module(body=nodes,type_ignores=[])))
exec(compile(source,str(path),'exec',flags=__import__('__future__').annotations.compiler_flag),globals())
names = [
 'test_shared_runtime_fence_is_request_scoped',
 'test_shared_runtime_fence_tombstone_can_be_released',
 'test_fenced_activation_completion_is_idempotent_for_its_request',
 'test_activation_request_mismatch_does_not_remove_running_activation',
 'test_direct_partial_frames_never_stitch',
 'test_prefix_bucket_waits_all_root_leases_and_preserves_repeated_values',
 'test_slb_waits_for_activation_settlement_not_network_arrival',
 'test_abc_is_cross_occurrence_one_shot_and_lcp_can_be_empty',
 'test_abc_descendant_trigger_waits_for_selected_ancestor_companions',
 'test_abc_companion_before_trigger_fires_and_folds_to_ancestor_path',
 'test_abc_ancestor_trigger_waits_for_related_descendant_companion',
 'test_abc_zero_threshold_facet_does_not_wait_for_trigger_or_companion',
 'test_abc_facet_without_trigger_adds_no_readiness_check',
 'test_abc_sums_dynamic_threshold_list_and_keeps_duplicate_trigger_facets',
 'test_slb_prefix_join_uses_anchor_order_not_mixed_physical_metadata',
 'test_slb_prefix_later_anchor_waits_for_prior_logical_occurrence_settlement',
 'test_nested_child_lease_prevents_early_outer_bucket_close',
 'test_duplicate_delivery_is_rejected_without_message_cache',
 'test_abc_same_logical_event_across_group_facets_keeps_all_selected_fields',
 'test_abc_ignored_business_lease_facets_emit_exact_closure_actions',
 'test_direct_failed_settlement_emits_business_lease_closure',
 'test_owner_loop_threadsafe_inbox_never_mutates_reducer_from_foreign_thread',
 'test_completed_request_cleanup_removes_request_state',
 'test_completed_request_cleanup_never_scans_other_requests',
]
for name in names:
    print(name, flush=True)
    globals()[name]()
'''.replace('from __future__ import annotations\n', ''))


def test_dynamic_abc_counts_read_sdk_scalars_and_preserve_original_payload():
    run_python(BLOCK_OLD + '''
import ast
from pathlib import Path
path=Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_runtime_groups.py')
source=path.read_text().replace('from __future__ import annotations', '')
source=source.replace('omni_flow.control_flow.', 'omni_flow.control_flow.')
nodes=[]
for node in ast.parse(source).body:
    if isinstance(node, ast.ImportFrom) and node.module in (
        'omni_flow.control_flow.runtime.buckets',
        'omni_flow.control_flow.sdk.transport',
        'omni_flow.control_flow.sdk.role'):
        continue
    if isinstance(node, ast.Import) and any(alias.name.endswith('.runtime.buckets') for alias in node.names):
        continue
    nodes.append(node)
from omni_flow.control_flow.tests.compat_imports import rewrite_imports
source = rewrite_imports(ast.unparse(ast.Module(body=nodes,type_ignores=[])))
exec(compile(source,str(path),'exec',flags=__import__('__future__').annotations.compiler_flag),globals())
wrapped = AllocationInfo(shape=[], dtype='int64', device='cpu', value=1, is_tensor=False)
function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    and node.name == 'test_abc_sums_dynamic_threshold_list_and_keeps_duplicate_trigger_facets')
case = ast.get_source_segment(source, function)
case = case.replace('"audio_count": 1, "image_count": 1', '"audio_count": [wrapped], "image_count": [wrapped]')
case = case.replace('"audio_count": [1], "image_count": [1]', '"audio_count": [[wrapped]], "image_count": [[wrapped]]')
exec(compile(case,str(path),'exec'),globals())
test_abc_sums_dynamic_threshold_list_and_keeps_duplicate_trigger_facets()
''')
