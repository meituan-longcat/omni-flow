"""Explicit Rust protocol fixture export; never imported by service code.

Run from repository root with PYTHONPATH=. python <this file>.
"""
from pathlib import Path
import json
import random
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.sdk.protocol import *
from omni_flow.control_flow.sdk.protocol import event_to_wire
from omni_flow.control_flow.sdk.protocol import stable_topological_sort, longest_common_prefix

root = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'
request = RequestKey('会话/α', 'gc')
activation = direct_activation_id(request, 'sink', 'group', 'trigger')
eid = event_id(activation, 'source', 0)
token = PathToken('source', activation, 0, eid)
route = dict(request=request, event_id=eid, delivery_id=delivery_id(eid,'route','sink','group','slot'),activation_id=activation,source_node='source',target_node='sink',route_id='route',group_id='group',slot_id='slot',path=(token,),order_lane_id='lane',predecessor_delivery_id=None,order_event_id=None)
terminal = make_activation_terminal_settlement(**{k:v for k,v in route.items() if k not in ('event_id','delivery_id')},outcome=TerminalOutcome.EMPTY)
seal = make_lease_seal(request=request,scope_id='scope',occurrence_key='occurrence',slot_id='slot',lease_id='holder',child_ids=('child-b','child-a'),outcome=LeaseOutcome.SUCCESS)
events=[DataEvent(**route,payload={'中文':[1,{'nested':True}]}),DeliverySettlement(**route,outcome=DeliveryOutcome.SKIPPED),terminal,make_activation_settlement(request=request,node_key='sink',order_lane_id='lane',order_event_id='order',outcome=ActivationOutcome.DONE,activation_ids=('a','b')),seal,make_lease_seal_batch(request=request,seals=(seal,)),WorkBatch(request,'work',opened=('child',),closed=('root',)),WorkBatch(request,'cancel',terminal_status=TerminalStatus.CANCELLED,reason='stop'),make_result(request=request,sequence=0,kind=ResultKind.WAIT,data={'value':1}),make_result(request=request,sequence=1,kind=ResultKind.ERROR,data={'error_msg':'bad'},error='bad'),make_system_finish(request=request,sequence=2,terminal_status=TerminalStatus.SUCCEEDED)]
identities=dict(direct=activation,prefix=prefix_activation_id(request,('sink','group','occurrence')),abc=abc_activation_id(request,'sink'),event=eid,delivery=route['delivery_id'],terminal_event=terminal.event_id,terminal_delivery=terminal.delivery_id,occurrence=occurrence_id('scope',(token,)),root_lease=lease_id(request,'scope','occurrence','slot','root'))
root.joinpath('protocol.json').write_text(json.dumps(dict(identities=identities,events=list(map(event_to_wire,events))),ensure_ascii=False,indent=2)+'\n')
rng=random.Random(38117)
cases=[]
for _ in range(80):
    paths=[tuple(PathToken(node,f'a-{rng.randrange(4)}',rng.randrange(4),f'e-{rng.randrange(4)}') for node in rng.choice([(),('A',),('B',),('A','B'),('A','C'),('A','B','C')])) for _ in range(rng.randrange(0,60))]
    arrivals=[rng.randrange(8) for _ in paths]
    order=stable_topological_sort(range(len(paths)),path_of=lambda i:paths[i],arrival_index_of=lambda i:arrivals[i])
    encode=lambda path:[dict(node_key=t.node_key,activation_id=t.activation_id,yield_ordinal=t.yield_ordinal,event_id=t.event_id) for t in path]
    cases.append(dict(paths=list(map(encode,paths)),arrivals=arrivals,order=order,lcp=encode(longest_common_prefix(paths))))
root.joinpath('ordering.json').write_text(json.dumps(cases,ensure_ascii=False,separators=(',',':'))+'\n')
print(f'exported {len(events)} protocol events and {len(cases)} ordering cases')
