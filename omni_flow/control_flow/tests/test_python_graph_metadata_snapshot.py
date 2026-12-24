"""Runtime metadata follows immutable plans; parser queries remain mutable."""
from test_python_roles import BLOCK_OLD, run_python


SETUP = '''
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import CompiledGraph
from omni_flow.control_flow.sdk.graph import GlobalParameterInfo
from omni_flow.control_flow.sdk.graph import GlobalParameters
from omni_flow.control_flow.sdk.role import RoleImpl as Role
parser = GraphParser('benchmark/control_flow/graph.py')
parameter = GlobalParameterInfo('state', GlobalParameters(name='state', equivalent='alias'))
parser.structured_graph.global_parameters.append(parameter)
parser.structured_graph.interface_nodes['worker.interface.constant'].global_parameters.append(parameter)
plan = parser.compile()
metadata = native().RoleGraphMetadata.from_plans('worker', {'run': plan})
'''


def test_metadata_keeps_compilation_snapshot_and_parser_remains_live():
    run_python(BLOCK_OLD + SETUP + '''
assert metadata.bound_global_parameters()['equivalents'] == {'alias': 'state'}
parameter.params.equivalent = 'changed'
assert metadata.bound_global_parameters()['equivalents'] == {'alias': 'state'}
updated = native().RoleGraphMetadata.from_plans('worker', {'run': parser.compile()})
assert updated.bound_global_parameters()['equivalents'] == {'changed': 'state'}
assert native().graph_collection('bound_global_parameters', {
    'graphs': {'run': parser.structured_graph}, 'role': 'worker'
}) == updated.bound_global_parameters()
assert [tuple(group) for group in metadata.reachable_global_param_groups('run', 'constant')] == parser.get_reachable_global_param_groups('worker', 'constant')
assert metadata.reachable_global_param_groups('run', 'missing') == []
assert metadata.reachable_global_param_groups('missing', 'constant') == []
parser.structured_graph.interface_nodes['worker.interface.constant'].global_parameters.clear()
assert parser.get_reachable_global_param_groups('worker', 'constant') == []
assert metadata.reachable_global_param_groups('run', 'constant') == [[['state'], ['worker']]]
latest = native().RoleGraphMetadata.from_plans('worker', {'run': parser.compile()})
assert latest.reachable_global_param_groups('run', 'constant') == []
''')


def test_runtime_snapshot_keeps_subscriber_discovery_dynamic_and_replacement_live():
    run_python(BLOCK_OLD + SETUP + '''
role = Role.__new__(Role)
role.name = 'worker'
role.memory_manager = SimpleNamespace(global_params_scope='session')
role.graph_parsers = {'run': parser}
role.plans = {'run': plan}
role._graph_metadata = metadata
role._graph_metadata_parsers = {'run': (parser, plan)}
subscribers = ['first']
role._discover_global_param_subscribers = lambda gid, roles=None: list(subscribers)
original_collection = native().graph_collection
def unexpected_collection(*args, **kwargs):
    raise AssertionError('runtime snapshot reserialized the mutable graph')
native().graph_collection = unexpected_collection
assert role._bound_global_parameter_metadata()['names'] == ['state']
assert role._reachable_global_param_groups('run', 'constant') == [(['state'], ['first'])]
subscribers[:] = ['second']
assert role._reachable_global_param_groups('run', 'constant') == [(['state'], ['second'])]
native().graph_collection = original_collection
replacement = GraphParser('benchmark/control_flow/graph.py')
role.graph_parsers['run'] = replacement
assert role._compiled_graph_metadata() is None
assert role._bound_global_parameter_metadata()['names'] == []
assert role._reachable_global_param_groups('run', 'constant') == []
role.graph_parsers['run'] = parser
role.plans['run'] = parser.compile()
assert role._compiled_graph_metadata() is None
''')


def test_serialized_plan_has_no_invented_parameter_definitions():
    run_python(BLOCK_OLD + SETUP + '''
restored = CompiledGraph.from_json(plan.to_json())
assert native().RoleGraphMetadata.from_plans('worker', {'run': restored}) is None
assert native().RoleGraphMetadata.from_plans('worker', {'run': plan, 'other': restored}) is None
role = Role.__new__(Role)
role.name = 'worker'
role.graph_parsers = {'run': parser}
role.plans = {'run': restored}
role._graph_metadata = None
role._graph_metadata_parsers = {}
assert role._bound_global_parameter_metadata()['names'] == ['state']
role.graph_parsers = {}
assert role._bound_global_parameter_metadata()['names'] == []
''')


def test_reachability_uses_node_maps_when_all_nodes_is_empty():
    run_python(BLOCK_OLD + SETUP + '''
parser.structured_graph.all_nodes.clear()
metadata = native().RoleGraphMetadata.from_plans('worker', {'run': parser.compile()})
assert metadata.bound_global_parameters()['names'] == []
assert [tuple(group) for group in metadata.reachable_global_param_groups('run', 'constant')] == parser.get_reachable_global_param_groups('worker', 'constant')
assert metadata.reachable_global_param_groups('run', 'constant') == [[['state'], ['worker']]]
''')
