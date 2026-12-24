"""Native mutable graph views preserve aliases and immutable snapshots."""
from test_python_roles import BLOCK_OLD, run_python


def test_native_graph_fields_keep_identity_and_nested_mutations():
    run_python(BLOCK_OLD + """
from omni_flow.control_flow.sdk.graph import *; from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph
from omni_flow.control_flow.sdk.graph import GlobalParameters
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph
parser = GraphParser('benchmark/control_flow/graph.py')
graph = parser.structured_graph
assert type(graph).__module__ == 'omni_flow.control_flow._native'
node = graph.interface_nodes['worker.interface.constant']
assert next(item for item in graph.all_nodes if item.full_name == node.full_name) is node
params = GlobalParameters(name='state', equivalent='alias')
parameter = GlobalParameterInfo('state', params)
assert parameter.params is params
node.global_parameters.append(parameter)
old = compile_graph(graph)
params.equivalent = 'changed'
from omni_flow.control_flow import native
assert native().RoleGraphMetadata.from_plans('worker', {'run':old}).bound_global_parameters()['equivalents'] == {'alias':'state'}
assert native().RoleGraphMetadata.from_plans('worker', {'run':compile_graph(graph)}).bound_global_parameters()['equivalents'] == {'changed':'state'}
assert Dependency('x') == Dependency('x')
assert Dependency('x').replace(device='cuda') == Dependency('x', device='cuda')
assert Dependency('x') != Dependency('y')
assert node.inputs_or is node.inputs_or
""")


def test_native_graph_values_release_python_cycles():
    run_python(BLOCK_OLD + """
import gc, weakref
from omni_flow.control_flow.sdk.graph import InterfaceNode, GlobalParameterInfo
node = InterfaceNode('worker', 'f')
node.config['owner'] = node
ref = weakref.ref(node)
del node
gc.collect()
assert ref() is None
value = GlobalParameterInfo('state', None)
value.params = value
ref = weakref.ref(value)
del value
gc.collect()
assert ref() is None
""")


def test_native_parsed_parameters_keep_reference_kind_and_default_fields():
    run_python(BLOCK_OLD + """
from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, DependencyTargetInfo, DownstreamPlan, DownstreamTarget
from omni_flow.control_flow.sdk.graph import GlobalParameters, GlobalParametersRef
for is_ref in (False, True):
    graph = Graph({'roles': [], 'global_parameters': [{'name':'state','params': {'name':'state', 'equivalent':None, 'is_ref':is_ref}}]})
    parameter = graph.global_parameters[0]
    assert type(parameter.params) is (GlobalParametersRef if is_ref else GlobalParameters)
    assert parameter.params.name == 'state'
value = DependencyTargetInfo('r', 'f')
assert set(value.to_dict()) == {'role','interface','is_graph_call','ip','port','dp_idx','ipc_path','root_path','parent_path','expend_path_list','path_owner','expected_ctrl_count'}
plan = DownstreamPlan(DownstreamTarget('r', 'f'))
assert set(plan.to_dict()) == {'target','diamond_reaches','inheritance_reaches'}
""")
