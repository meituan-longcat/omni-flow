"""Native transport values preserve opaque Python ownership and equality."""
from test_python_roles import BLOCK_OLD, run_python


def test_native_endpoint_identity_numbers_hash_and_explicit_replace():
    run_python(BLOCK_OLD + '''
import json, pickle
from omni_flow.control_flow.sdk.transport import Endpoint, RouteKey, TransportCapabilities
from omni_flow.control_flow import native
assert Endpoint is native().Endpoint
for values in ((0,False,0.0,-0.0),(1,True,1.0)):
    endpoints = [Endpoint('role','instance','boot',port=value,dp_idx=value) for value in values]
    for endpoint, value in zip(endpoints,values):
        assert endpoint.port is value and endpoint.dp_idx is value
        assert endpoint.to_dict()['port'] is value
        assert endpoint == endpoints[0] and hash(endpoint) == hash(endpoints[0])
        assert endpoint.address_json == json.dumps(endpoint.to_dict(),sort_keys=True)
        assert endpoint.address_json is endpoint.address_json
        assert endpoint.process_key == 'instance/boot'
        copy = endpoint.replace(boot_id='next')
        assert copy.boot_id == 'next' and endpoint.boot_id == 'boot'
        assert copy.port is value
        assert pickle.loads(pickle.dumps(endpoint)) == endpoint
large = 2**80 + 1
endpoint = Endpoint('r','i','b',port=large)
assert endpoint.port is large and endpoint != endpoint.replace(port=float(large))
assert RouteKey('node',False).ordinal is False
assert RouteKey('node',1.5).storage_key == 'node#1.5'
versions = ['custom/v1']
assert TransportCapabilities('boot',versions).versions is versions
for action in [lambda: RouteKey('',0),lambda: RouteKey('node',-1),
               lambda: TransportCapabilities('',('v',)),lambda: TransportCapabilities('b',())]:
    try: action()
    except ValueError: pass
    else: raise AssertionError('native validation was bypassed')
try: endpoint.port = 1
except AttributeError: pass
else: raise AssertionError('frozen endpoint mutated')
''')


def test_native_transport_callbacks_mutable_fields_and_gc():
    run_python(BLOCK_OLD + '''
import gc, weakref
from omni_flow.control_flow.sdk.transport import HandlerSet, RetirementLease, RetirementResult; from omni_flow.control_flow.sdk.transport_memory import FaultPlan
from omni_flow.control_flow.sdk.transport import TerminalTombstone
from omni_flow.control_flow.sdk.protocol import RequestKey
callback = lambda event: event
context = object()
handlers = HandlerSet(on_data=callback,owner_context=context)
assert handlers.on_data is callback and handlers.owner_context is context
replacement = lambda event: None
handlers.on_data = replacement
assert handlers.to_dict()['on_data'] is replacement
handlers.owner_context = handlers
assert '...' in repr(handlers)
ref = weakref.ref(handlers)
del handlers
gc.collect()
assert ref() is None
request = RequestKey('s','g')
lease = RetirementLease(request,2**80,True)
assert lease.request is request and lease.generation == 2**80 and lease.lease_id is True
assert RetirementResult(True,None).handlers_removed == 0
opaque = object()
try: TerminalTombstone(handler_result=opaque)
except TypeError: pass
else: raise AssertionError('obsolete cached handler result accepted')
fault = FaultPlan()
other = FaultPlan()
assert fault.drop_attempts is not other.drop_attempts
fault.drop_attempts['m'] = 1
assert other.drop_attempts == {} and fault.replace(delay_seconds={}).drop_attempts is fault.drop_attempts
try: FaultPlan(max_attempts=0)
except TypeError: pass
else: raise AssertionError('obsolete retry limit accepted')
''')


def test_native_transport_exception_hierarchy():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.sdk.transport import TransportError, CapabilityMismatch, BootIdMismatch, HandlerNotFound, LateBusinessMessage, DeliveryFailed, RouteResolutionError
assert issubclass(TransportError,RuntimeError)
for kind in (CapabilityMismatch,BootIdMismatch,HandlerNotFound,LateBusinessMessage,
             DeliveryFailed,RouteResolutionError):
    assert issubclass(kind,TransportError)
    try: raise kind('failure')
    except TransportError as error: assert str(error) == 'failure' and type(error) is kind
''')
