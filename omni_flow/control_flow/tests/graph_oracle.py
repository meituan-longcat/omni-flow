"""Verify Rust graph semantics against the frozen historical behavior baseline.

Run from the repository root with
`python omni_flow/control_flow/tests/graph_oracle.py [--records]`.
Both modes read existing golden JSON without loading the archived implementation
or rewriting fixtures. Source graph recording is covered by the graph SDK tests.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import compile_graph, validate_static_plan
from omni_flow.control_flow.sdk.graph import _collection

DESTINATION = Path(__file__).parent / "graph_fixtures" / "production.json"


def normalize(value):
    if isinstance(value, Enum):
        return value.value
    from omni_flow.control_flow.sdk import graph as models
    if isinstance(value, (models.Dependency, models.GlobalParameterInfo,
                          models.BatchingStrategyInfo, models.LoadBalanceInfo,
                          models.DependencyTargetInfo, models.DownstreamTarget,
                          models.DownstreamPlan, models.InterfaceNode,
                          models.GraphCallNode, models.StructuredGraph)):
        return normalize(value.to_dict())
    if dataclasses.is_dataclass(value):
        return {field.name: normalize(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): normalize(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [normalize(item) for item in sorted(value)]
    if isinstance(value, (tuple, list)):
        return [normalize(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"python_type": type(value).__name__}


def check_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(
            f"{label}: frozen behavior mismatch\n"
            f"expected: {json.dumps(expected, ensure_ascii=False, sort_keys=True)}\n"
            f"actual: {json.dumps(actual, ensure_ascii=False, sort_keys=True)}")


def verify_plan(entry, graph):
    source = entry["source"]
    if "compile_error" in entry:
        try:
            compile_graph(graph)
        except Exception as error:
            check_equal(type(error).__name__, entry["compile_error"], source + " compiler error")
        else:
            raise AssertionError(f"{source}: compiler accepted a frozen rejected graph")
        return
    plan = compile_graph(graph)
    check_equal(validate_static_plan(plan), [], source + " static plan")
    actual = json.loads(plan.to_json())
    actual.pop("interface_nodes")
    actual.pop("graph_call_nodes")
    check_equal(actual, entry["expected"], source + " compiled plan")


def verify_entry(entry):
    graph = entry["graph"]
    check_equal(_collection("extract_role_flags", graph), entry["role_flags"],
                entry["source"] + " role startup flags")
    verify_plan(entry, graph)


def verify_record_entry(record, entry):
    check_equal(record["source"], entry["source"], "record inventory")
    graph = native().build_graph(record["records"])
    check_equal(_collection("extract_role_flags", graph), entry["role_flags"],
                entry["source"] + " recorded role startup flags")
    for field in ("interface_nodes", "graph_call_nodes"):
        for name, node in graph[field].items():
            check_equal(node["diamond_sources"], entry["graph"][field][name]["diamond_sources"],
                        entry["source"] + " recorded diamond sources for " + name)
    verify_plan(entry, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", action="store_true",
                        help="Verify the frozen DSL records through the native graph builder")
    args = parser.parse_args()
    entries = json.loads(DESTINATION.read_text())
    check_equal(len(entries), 67, "frozen graph inventory")
    if args.records:
        records = json.loads(DESTINATION.with_name("production_records.json").read_text())
        check_equal(len(records), len(entries), "frozen record inventory")
        for record, entry in zip(records, entries):
            verify_record_entry(record, entry)
    else:
        for entry in entries:
            verify_entry(entry)
    print(f"{len(entries)} frozen graphs verified with Rust; fixtures unchanged")


if __name__ == "__main__":
    main()
