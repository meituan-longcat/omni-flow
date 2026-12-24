"""Verify public Rust topology queries against frozen historical golden JSON.

Only frozen graph values are loaded. This check does not run the archived
implementation, execute graph source or overwrite fixture expectations.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from graph_oracle import check_equal, normalize
from omni_flow.control_flow.sdk.graph import DependencyTargetInfo, GraphParser
from omni_flow.control_flow.sdk.graph import StructuredGraphView


def verify_entry(entry):
    parser = GraphParser.__new__(GraphParser)
    parser.structured_graph = StructuredGraphView(entry["graph"])
    for query in entry["downstream"]:
        parents = [DependencyTargetInfo(**value) for value in query["parents"]]
        plans, diamonds = parser.analyze_downstream(
            query["role"], query["interface"], query["output_keys"],
            parent_dependence_targets=parents, root_path=query["root_path"],
            active_graph_call_name=query["active_graph_call_name"],
        )
        actual = {
            "plans": [dict(
                target=normalize(plan.target),
                diamond_indices=[next(index for index, value in enumerate(diamonds) if value is target)
                                 for target in plan.diamond_reaches],
                inheritance_indices=[next(index for index, value in enumerate(parents) if value is target)
                                     for target in plan.inheritance_reaches],
            ) for plan in plans],
            "diamonds": normalize(diamonds),
        }
        check_equal(actual, query["expected"],
                    f'{entry["source"]} {query["role"]}.{query["interface"]} '
                    f'outputs={query["output_keys"]!r} parents={len(parents)}')
    query = entry["reachable"]
    next_targets = [DependencyTargetInfo(**value) for value in query["next"]]
    target_targets = [DependencyTargetInfo(**value) for value in query["target"]]
    check_equal(normalize(parser.analyze_target_reachable(next_targets, target_targets)),
                query["expected"], entry["source"] + " target reachability")


def main():
    fixture = Path(__file__).parent / "graph_fixtures/topology.json"
    entries = json.loads(fixture.read_text())
    check_equal(len(entries), 67, "frozen topology graph inventory")
    for entry in entries:
        verify_entry(entry)
    downstream = sum(len(entry["downstream"]) for entry in entries)
    reachable = sum(len(entry["reachable"]["next"]) * len(entry["reachable"]["target"])
                    for entry in entries)
    check_equal(downstream, 6850, "frozen downstream-query inventory")
    print(f"{len(entries)} frozen graphs, {downstream} downstream queries and {reachable} reachability pairs "
          "verified with Rust; fixtures unchanged")


if __name__ == "__main__":
    main()
