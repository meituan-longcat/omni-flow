"""Role numeric configuration and readiness use the original public domains."""
from test_python_roles import BLOCK_OLD, run_python


def test_fractional_resource_budgets_and_already_ready_infinite_timeout():
    run_python(BLOCK_OLD + '''
import json
from omni_flow.control_flow import native
for minimum, entry, worker, maximum, expected in [
    (1,1.5,1.0,10,7), (1.5,1.0,2.0,10,20), (1,1,0.1,10,1),
    (1,1.5,1,16,11), (1,1,-1.5,10,1),
    (1,1,1,2**53+1,2**53), (1,2**1999,1,2**2000,2),
]:
    resource = {'resources':{'resource_groups':[{'min_group_count':minimum,'roles':[
        {'name':'entry','resource':{'replicas':entry}},
        {'name':'worker','resource':{'replicas':worker}},
    ]}]}}
    config = {'entry':{},'worker':{'backend_params':{'max_running_requests':maximum}}}
    assert int(native().role_running_limit('entry',{},config,resource)) == expected
barrier = native().StartupBarrier('entry',[{
    'roles':['entry','worker'], 'role_launch_orders':{'entry':1,'worker':0}
}],{})
barrier.wait_callback(lambda role:[object()],float('inf'),float('inf'))
attempts = []
def eventually_ready(role):
    attempts.append(role)
    return [object()] if len(attempts) == 2 else []
barrier.wait_callback(eventually_ready,float('inf'),0.0)
assert attempts == ['worker','worker']
''')
