"""User policies must be linked Rust implementations with data-only contracts."""
import pytest
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import RoleImpl


@pytest.mark.parametrize('implementation', [lambda meta: None, staticmethod(lambda meta: None)])
def test_python_load_balance_override_is_rejected_before_startup(implementation):
    class InvalidRole(RoleImpl):
        _interface_loadbalance = implementation
    with pytest.raises(TypeError, match='Rust load_balance'):
        InvalidRole('invalid', None, _test_mode=True)


def test_linked_policy_returns_complete_candidate_identity():
    policy = native().RustImplementation('load_balance.requests.v1')
    assert policy.kind == 'load_balance'
    target = dict(role='worker', instance_id='replica', boot_id='boot', ip='127.0.0.1',
                  port=1234, dp_idx=1, ipc_path=None)
    result = policy(dict(role='worker', interface='run', request=None, session_id='s',
        instances=[], candidates=[dict(target=target, instance_index=0, pending_dispatches=0)],
        now=1.0, max_age_s=1.0, selection_tick=0, selection_ordinal=0, requested_count=1))
    assert result == dict(target=target)
    with pytest.raises((ValueError, RuntimeError), match='not linked'):
        native().RustImplementation('load_balance.unlinked.v1')
