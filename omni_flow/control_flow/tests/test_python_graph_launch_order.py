"""Graph DSL launch orders retain Python integer conversion and precision."""
from test_python_roles import BLOCK_OLD, run_python


def test_recorded_graph_flags_and_readiness_preserve_large_launch_orders():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser, extract_role_flags
with TemporaryDirectory() as temporary:
    path = Path(temporary)/'graph.py'
    path.write_text("from omni_flow.control_flow.sdk.graph import Role, Graph\\n"
        "early=Role(launch_order=-(2**80))\\n"
        "worker=Role(launch_order=2**80)\\n"
        "later=Role(launch_order=2**80+1)\\n"
        "truth=Role(launch_order=True)\\n"
        "fraction=Role(launch_order=1.9)\\n"
        "decimal=Role(launch_order='2')\\n"
        "unset=Role(launch_order=None)\\n"
        "graph=Graph(roles=[early,worker,later,truth,fraction,decimal,unset],global_parameters=[])\\n")
    parser = GraphParser(str(path))
    expected = {'early':-(2**80),'worker':2**80,'later':2**80+1,
                'truth':1,'fraction':1,'decimal':2,'unset':0}
    assert parser.structured_graph.role_launch_orders == expected
    flags = extract_role_flags(str(path))
    assert {name:value['launch_order'] for name,value in flags.items()} == expected
    barrier = native().StartupBarrier('later',[{
        'roles':list(expected),'role_launch_orders':expected
    }],{})
    visited = []
    def ready(name):
        visited.append(name)
        return [object()]
    barrier.wait_callback(ready,float('inf'),float('inf'))
    assert set(visited) == set(expected)-{'later'}
''')
