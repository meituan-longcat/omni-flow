"""Combined native stream observation preserves cancellation/terminal ordering."""
from test_python_roles import BLOCK_OLD, run_python


def test_combined_result_guard_observes_filtered_terminal_and_cancel_after_kind():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
n = native()
guard, gate = n.ResultStreamGuard(), n.ReleaseGate()
assert guard.observe_and_allow('wait', gate)
gate.claim()
assert not guard.observe_and_allow('finish', gate)
assert guard.observe_and_allow('system_finish', gate)
guard.finish()
try:
    guard.observe_and_allow('wait', gate)
except RuntimeError:
    pass
else:
    raise AssertionError('filtered results must still reject post-terminal data')

class CancellingKind:
    @property
    def kind(self):
        gate2.claim()
        return 'wait'
guard2, gate2 = n.ResultStreamGuard(), n.ReleaseGate()
assert not guard2.observe_and_allow(CancellingKind(), gate2)
try:
    guard2.finish()
except RuntimeError:
    pass
else:
    raise AssertionError('cancellation does not invent a terminal result')
''')
