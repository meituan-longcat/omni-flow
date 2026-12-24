from __future__ import annotations

from pathlib import Path
import shutil

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-control-flow-v2-cluster",
        action="store_true",
        default=False,
        help="run real Redis/ZMQ control-flow cluster tests (legacy option spelling)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "control_flow_cluster: launches real Redis/ZMQ processes; always uses hard timeouts",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-control-flow-v2-cluster"):
        return
    cluster_dir = Path(__file__).resolve().parent
    explicitly_selected = any(
        cluster_dir == Path(value.split("::", 1)[0]).resolve()
        or cluster_dir in Path(value.split("::", 1)[0]).resolve().parents
        for value in config.invocation_params.args
        if not value.startswith("-")
    )
    if explicitly_selected:
        return
    skip = pytest.mark.skip(
        reason="real cluster tests require --run-control-flow-v2-cluster"
    )
    for item in items:
        if item.get_closest_marker("control_flow_cluster") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def redis_server_binary():
    value = shutil.which("redis-server")
    if value is None:
        pytest.fail("cluster smoke requires redis-server on PATH")
    return value
