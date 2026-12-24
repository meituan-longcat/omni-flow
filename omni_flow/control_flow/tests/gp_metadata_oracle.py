"""Verify native GP reachability and capabilities against frozen golden JSON.

This development check reads existing fixtures and never loads the archived
control flow or rewrites its historical expectations.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from graph_oracle import check_equal, normalize
from omni_flow.control_flow.sdk.graph import GraphParser, _collection
from omni_flow.control_flow.sdk.graph import StructuredGraphView


def verify_entry(entry):
    parser = GraphParser.__new__(GraphParser)
    parser.structured_graph = StructuredGraphView(entry["graph"])
    for query in entry["reachable"]:
        role, interface = query["role"], query["interface"]
        label = f'{entry["source"]} {role}.{interface}'
        check_equal(normalize(parser.get_reachable_global_param_groups(role, interface)),
                    query["groups"], label + " global parameter groups")
        names, nodes = parser.get_reachable_nodes_for_graph_call(role, interface)
        check_equal([sorted(names), normalize(sorted(nodes))], query["nodes"],
                    label + " reachable global parameter nodes")
    for query in entry["bound"]:
        label = entry["source"] + " bound parameters for " + query["role"]
        try:
            actual = _collection("bound_global_parameters", {
                "graphs": {"fixture": entry["graph"]}, "role": query["role"],
            })
        except Exception as error:
            if "error" not in query:
                raise
            check_equal(type(error).__name__, query["error"], label + " error")
            check_equal(str(error), query["message"], label + " error message")
        else:
            if "error" in query:
                raise AssertionError(label + ": native query accepted a frozen rejected binding")
            check_equal(actual, query["expected"], label)


def main():
    fixture = Path(__file__).parent / "graph_fixtures/gp_metadata.json"
    entries = json.loads(fixture.read_text())
    check_equal(len(entries), 67, "frozen GP graph inventory")
    for entry in entries:
        verify_entry(entry)
    reachable = sum(len(entry["reachable"]) for entry in entries)
    bound = sum(len(entry["bound"]) for entry in entries)
    check_equal(reachable, 386, "frozen reachable-query inventory")
    check_equal(bound, 241, "frozen bound-role inventory")
    print(f"{len(entries)} frozen graphs, {reachable} reachable queries and {bound} bound-role queries "
          "verified with Rust; fixtures unchanged")


if __name__ == "__main__":
    main()
