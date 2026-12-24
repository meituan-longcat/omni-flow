import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "performance_fast: bounded performance/resource regression run in CI"
    )
    config.addinivalue_line(
        "markers", "performance_slow: opt-in soak benchmark; set OMNI_FLOW_RUN_SLOW_PERF=1"
    )


def pytest_collection_modifyitems(items):
    run_slow = os.environ.get("OMNI_FLOW_RUN_SLOW_PERF", "").lower() in {
        "1", "true", "yes"
    }
    slow_skip = pytest.mark.skip(
        reason="set OMNI_FLOW_RUN_SLOW_PERF=1 for soak benchmarks"
    )
    for item in items:
        if item.get_closest_marker("performance_slow") and not run_slow:
            item.add_marker(slow_skip)
