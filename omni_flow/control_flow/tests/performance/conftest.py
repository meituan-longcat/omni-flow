import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "performance_fast: bounded performance/resource regression run in CI"
    )
    config.addinivalue_line(
        "markers", "performance_slow: opt-in soak benchmark; set OMNI_FLOW_RUN_SLOW_PERF=1"
    )
    config.addinivalue_line(
        "markers", "performance_gate: opt-in post-functional hard performance comparison; set OMNI_FLOW_RUN_PERFORMANCE_GATE=1"
    )


def pytest_collection_modifyitems(items):
    run_slow = os.environ.get("OMNI_FLOW_RUN_SLOW_PERF", "").lower() in {
        "1", "true", "yes"
    }
    run_gate = os.environ.get("OMNI_FLOW_RUN_PERFORMANCE_GATE", "").lower() in {
        "1", "true", "yes"
    }
    slow_skip = pytest.mark.skip(
        reason="set OMNI_FLOW_RUN_SLOW_PERF=1 for soak benchmarks"
    )
    gate_skip = pytest.mark.skip(
        reason="set OMNI_FLOW_RUN_PERFORMANCE_GATE=1 for the hard legacy gate"
    )
    for item in items:
        if item.get_closest_marker("performance_slow") and not run_slow:
            item.add_marker(slow_skip)
        if item.get_closest_marker("performance_gate") and not run_gate:
            item.add_marker(gate_skip)
