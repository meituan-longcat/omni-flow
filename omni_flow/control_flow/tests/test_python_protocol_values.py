"""Native event headers preserve wire identity and opaque Python ownership."""
from test_python_roles import run_python
from test_python_reducer_carriers import BOOT


def test_native_event_wire_and_historical_canonical_dataclass_identity():
    run_python(BOOT + '''
from dataclasses import make_dataclass, is_dataclass
from typing import Any
fields = ('request event_id delivery_id activation_id source_node target_node route_id group_id slot_id path payload order_lane_id predecessor_delivery_id order_event_id broadcast_ordinal lease_id user_meta framework_meta').split()
Historical = make_dataclass('DataEvent', [(name, Any) for name in fields], frozen=True)
Historical.__module__ = 'omni_flow.control_flow.protocol.events'
expected = Historical(*(getattr(source, name) for name in fields))
assert canonical_serialize(source) == canonical_serialize(expected)
assert b'omni_flow.control_flow.protocol.events.DataEvent' in canonical_serialize(source)
fixtures=json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events']
for fixture in fixtures:
    event=event_from_wire(fixture)
    assert type(event).__module__ == 'omni_flow.control_flow._native'
    assert not is_dataclass(event) and not hasattr(event, '__dict__')
    assert event_to_wire(event) == fixture
    assert event_from_wire(event_to_wire(event)) == event
    assert event.replace() == event
result=make_result(request=source.request,sequence=2**140,kind=ResultKind.WAIT,data={})
assert result.sequence == 2**140
assert result.request is source.request
assert result.kind is ResultKind.WAIT
original=events.ResultKind
try:
    events.ResultKind=None
    assert result.kind is original.WAIT, 'native getter rematerialized enum singleton'
finally: events.ResultKind=original
''')


def test_native_event_gc_cycle_and_canonical_cycle_error():
    run_python(BOOT + '''
import gc,weakref
class Payload(dict): pass
payload=Payload()
value=source.replace(payload=payload)
payload['event']=value
try: canonical_serialize(value)
except RecursionError: pass
else: raise AssertionError('cyclic native event canonicalization did not fail')
reference=weakref.ref(payload)
del payload,value
gc.collect()
assert reference() is None, 'native event retained a business cycle'
''')
