"""Public DTOs and native IDs match an independent original-Python oracle."""
from test_python_roles import BLOCK_OLD, run_python


def test_identity_helpers_preserve_canonical_inputs_keywords_and_occurrence_freezing():
    run_python(BLOCK_OLD + '''
import hashlib
import inspect
import json
import pytest
from omni_flow.control_flow.sdk import protocol as ids, protocol as ordering

def expected_id(namespace, encoded_parts):
    material = ["tuple", [["str", "token-path/v1"], ["str", namespace],
                          ["tuple", encoded_parts]]]
    encoded = json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()

values = (None, False, ["opaque", 2**100], {"x": b"x"}, (True, 3), -1)
encoded = [["none"], ["bool", False], ["list", [["str", "opaque"], ["int", str(2**100)]]],
           ["mapping", [[["str", "x"], ["bytes", "eA=="]]]],
           ["tuple", [["bool", True], ["int", "3"]]], ["int", "-1"]]
for function, namespace, count in (
    (ids.direct_activation_id, "activation/direct", 4),
    (ids.prefix_activation_id, "activation/prefix", 2),
    (ids.event_id, "event", 3),
    (ids.terminal_event_id, "event/terminal", 2),
    (ids.delivery_id, "delivery", 6),
    (ids.terminal_delivery_id, "delivery/terminal", 6),
):
    assert function(*values[:count]) == expected_id(namespace, encoded[:count])
    keywords = dict(zip(inspect.signature(function).parameters, values[:count]))
    assert function(**keywords) == expected_id(namespace, encoded[:count])
assert ids.abc_activation_id(request=values[0], node=values[1]) == expected_id(
    "activation/abc", encoded[:2] + [["str", "ABC"]])
assert ids.lease_id(*values) == expected_id("lease", encoded)
assert ids.lease_id() == expected_id("lease", [])
for function, namespace in ((ids.delivery_id, "delivery"),
                            (ids.terminal_delivery_id, "delivery/terminal")):
    assert inspect.signature(function).parameters["broadcast_ordinal"].default == 0
    assert function(*values[:5]) == expected_id(namespace, encoded[:5] + [["int", "0"]])

first = ids.PathToken("A", "activation-A", 2**100, "event-A")
second = ids.PathToken("B", "activation-B", 0, "event-B")
def encoded_token(token):
    return ["dataclass", "omni_flow.control_flow.protocol.ids.PathToken",
            [["node_key", ["str", token.node_key]],
             ["activation_id", ["str", token.activation_id]],
             ["yield_ordinal", ["int", str(token.yield_ordinal)]],
             ["event_id", ["str", token.event_id]]]]
path = [first]
class Scope(dict):
    def items(self):
        path.append(second)
        return [("scope", True)]
scope = Scope()
assert ids.occurrence_id(scope_id=scope, occurrence_prefix=path) == expected_id(
    "occurrence", [["mapping", [[["str", "scope"], ["bool", True]]]],
                   ["tuple", [encoded_token(first), encoded_token(second)]]])
assert path == [first, second]
assert ids.occurrence_id("scope", iter([first])) == expected_id(
    "occurrence", [["str", "scope"], ["tuple", [encoded_token(first)]]])
for invalid in ("path", [object()]):
    with pytest.raises(ids.ProtocolIdentityError):
        ids.occurrence_id("scope", invalid)

assert tuple(inspect.signature(ids.occurrence_id).parameters) == ("scope_id", "occurrence_prefix")
assert tuple(inspect.signature(ids.canonical_serialize).parameters) == ("value",)
assert ids.canonical_serialize(value=(1,)) == b'["tuple",[["int","1"]]]'
assert ids._canonical_value(value=(1,)) == ["tuple", [["int", "1"]]]
assert tuple(inspect.signature(ordering.longest_common_prefix).parameters) == ("paths",)
prefix = ordering.longest_common_prefix(paths=((first, second), (first,)))
assert prefix == (first,) and prefix[0] is first
assert inspect.signature(ordering.stable_topological_sort).parameters["path_of"].kind is inspect.Parameter.KEYWORD_ONLY
for name in ("direct_activation_id", "prefix_activation_id", "abc_activation_id", "event_id",
             "terminal_event_id", "delivery_id", "terminal_delivery_id", "occurrence_id", "lease_id"):
    assert getattr(ids, "make_" + name) is getattr(ids, name)
''')


def test_arbitrary_precision_protocol_indices_roundtrip_ids_and_order():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from dataclasses import replace
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import PathToken, RequestKey, event_from_wire, event_to_wire, make_result, make_system_finish, ResultKind, TerminalStatus
from omni_flow.control_flow.sdk.protocol import event_id, delivery_id, terminal_event_id, terminal_delivery_id, occurrence_id
from omni_flow.control_flow.sdk.protocol import compare_paths, stable_topological_sort
fixture=json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol_big_indices.json').read_text())
import inspect
assert inspect.signature(native().delivery_id).parameters['broadcast_ordinal'].default==0
assert native().delivery_id('event','route','target','group','slot')==delivery_id('event','route','target','group','slot')
paths=[]
for case in fixture['cases']:
    ordinal=case['index']
    golden=case['identities']
    eid=event_id('activation','source',ordinal)
    assert eid == golden['event'] == native().event_id('activation','source',ordinal)
    did=delivery_id(eid,'route','target','group','slot',ordinal)
    assert did == golden['delivery'] == native().delivery_id(eid,'route','target','group','slot',ordinal)
    terminal=terminal_event_id('activation','source')
    assert terminal == golden['terminal_event']
    assert terminal_delivery_id(terminal,'route','target','group','slot',ordinal) == golden['terminal_delivery']
    path=(PathToken('source','activation',ordinal,eid),)
    paths.append(path)
    assert occurrence_id('scope',path) == golden['occurrence']
    for wire in case['events']:
        event=event_from_wire(wire)
        assert event_to_wire(event)==wire
        assert event_from_wire(json.loads(json.dumps(event_to_wire(event))))==event
        if hasattr(event,'broadcast_ordinal'):
            assert event.broadcast_ordinal==ordinal and type(event.broadcast_ordinal) is int
        if hasattr(event,'sequence'):
            assert event.sequence==ordinal and type(event.sequence) is int
        for field in ('broadcast_ordinal','sequence'):
            if hasattr(event,field):
                for invalid in (True,-1,1.5,'1'):
                    try: replace(event,**{field:invalid})
                    except ValueError as error: assert str(error)==field+' must be a non-negative integer'
                    else: raise AssertionError((field,invalid))
    request=RequestKey('big-index','same-request')
    assert event_to_wire(make_result(request=request,sequence=ordinal,kind=ResultKind.WAIT,data={'value':1}))==case['events'][3]
    assert event_to_wire(make_system_finish(request=request,sequence=ordinal,terminal_status=TerminalStatus.SUCCEEDED))==case['events'][4]
for left,right,expected in fixture['comparisons']:
    a=(PathToken('source','activation',left,event_id('activation','source',left)),)
    b=(PathToken('source','activation',right,event_id('activation','source',right)),)
    assert compare_paths(a,b).value==expected
for invalid,expected in [(True,'yield_ordinal must be an integer'),(-1,'yield_ordinal must be non-negative'),(1.5,'yield_ordinal must be an integer')]:
    try: PathToken('source','activation',invalid,'event')
    except ValueError as error: assert str(error)==expected
    else: raise AssertionError(invalid)
items=[{'path':paths[3],'arrival':2**128+10},{'path':paths[0],'arrival':2**128+30},{'path':paths[2],'arrival':2**128+20}]
assert stable_topological_sort(items,path_of=lambda item:item['path'],arrival_index_of=lambda item:item['arrival'])==[items[1],items[2],items[0]]
''')
