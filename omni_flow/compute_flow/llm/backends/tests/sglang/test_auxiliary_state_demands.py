from types import SimpleNamespace
import pytest
from omni_flow.compute_flow.llm.backends.tests.sglang.resource_demands_reference import snapshot_resource_demands


def groups():
    return [dict(kind='state_slots', group_id=group,
                 components=[dict(layout=dict(tensor=dict(page_size=1)))])
            for group in ('linear_state', 'auxiliary.0.linear_state')]


def test_materialization_base_slot_is_reserved_only_for_its_independent_group():
    demands = snapshot_resource_demands(groups(), SimpleNamespace(total_len=32, prefix_len=0),
        output_tokens=4, draft_tokens=3, linear_tracking_slots=2, linear_auxiliary_mapped=True,
        state_workspace_slots={'auxiliary.0.linear_state': 1})
    assert [(item.group_id, item.resident_slots, item.workspace_slots) for item in demands] == [
        ('linear_state', 1, 2), ('auxiliary.0.linear_state', 1, 3)]


@pytest.mark.parametrize('extra', [{'other': 1}, {'auxiliary.0.linear_state': True}, {'auxiliary.0.linear_state': -1}])
def test_invalid_or_foreign_materialization_workspace_rejected(extra):
    with pytest.raises(ValueError):
        snapshot_resource_demands(groups(), SimpleNamespace(total_len=32, prefix_len=0),
            output_tokens=4, state_workspace_slots=extra)
