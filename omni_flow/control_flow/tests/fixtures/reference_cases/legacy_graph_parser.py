"""Replay production DSL files in the Python reference engine for its audits.

Production uses the Rust DSL. Reference-engine tests still need the Python
objects and compiled plan; this alias applies only while loading their graph.
"""
import sys

from omni_flow.control_flow.graph import graph_define, graph_parser


class GraphParser(graph_parser.GraphParser):
    def __init__(self, *args, **kwargs):
        name = "omni_flow.control_flow_rust.graph.graph_define"
        sentinel = object()
        with graph_parser._GRAPH_IMPORT_LOCK:
            previous = sys.modules.get(name, sentinel)
            sys.modules[name] = graph_define
            try:
                super().__init__(*args, **kwargs)
            finally:
                if previous is sentinel:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
