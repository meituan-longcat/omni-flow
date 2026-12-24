"""SDK object destructors may reenter the boundary that releases them."""
from test_python_roles import BLOCK_OLD, run_python


def test_mailbox_rebinding_drops_previous_task_outside_its_mutex():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
mailbox = native().LeaseSdkMailbox()
observed = []
class Task:
    def __del__(self):
        mailbox.clear()
        observed.append('released')
mailbox.bind(Task(), object())
mailbox.bind(object(), object())
assert observed == ['released'], observed
''')


def test_unbound_resource_gate_replacement_allows_destructor_reentry():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
gate = native().RequestResourceReleaseGate(RequestKey('destructor', 'reentry'))
observed = []
class Flight:
    def __del__(self):
        observed.append(gate.current_flight)
gate.current_flight = Flight()
gate.current_flight = None
assert observed == [None], observed
''')


def test_managed_lease_scope_rebinding_releases_sdk_objects_outside_mutex():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
scope = native().ManagedLeaseScope()
observed = []
class Owner:
    def __del__(self):
        scope.clear()
        observed.append('released')
scope.bind(Owner(), object())
scope.bind(object(), object())
assert observed == ['released'], observed
scope.retain_driver(Owner())
scope.retain_driver(object())
assert observed == ['released', 'released'], observed
scope.entered(Owner())
scope.entered(None)
assert observed == ['released'] * 3, observed
scope.complete(Owner())
scope.complete(None)
assert observed == ['released'] * 4, observed
''')
