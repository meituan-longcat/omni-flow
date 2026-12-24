"""Explicit native MM fixture for framework integration assertions.

The CI driver supplies a frozen daemon. Missing artifacts fail rather than
silently replacing request lifetimes with a Python store.
"""
from contextlib import ExitStack
import os
from pathlib import Path

import pytest


@pytest.fixture
def native_media_factory():
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as harness
    from omni_flow.data_flow.client.resources import DataFlowV2Resources
    daemon = os.environ.get("OMNI_FLOW_V2_TEST_DAEMON")
    if not daemon or not Path(daemon).is_file():
        pytest.fail("native media integration requires OMNI_FLOW_V2_TEST_DAEMON")
    harness.native = native
    harness.daemon_binary = Path(daemon)
    def configure(config):
        config["pools"][0]["slots"] = 128
        config["pools"].append(dict(name="weights", slots=8, page_bytes=32, storage=dict(medium="host")))
        config["pool_domains"] = {"cpu": "tmp", "weights": "weight"}
    with ExitStack() as stack:
        client, config = stack.enter_context(harness.fixture(configure=configure))
        clients = []
        def factory(manager=None):
            connection = native.Client(config["socket"])
            clients.append(connection)
            resource = DataFlowV2Resources(connection, {"cpu": {"tmp": "cpu", "weight": "weights"}},
                model="media-test", revision="immutable", request_resolver=connection.resolve_request)
            if manager is None:
                resource.begin_request = connection.begin_request
                resource.finish_request = connection.end_request_named
                return resource
            manager._resource_client = connection
            manager._resource_pools = resource._resource_pools
            manager._resource_request = resource._resource_request
            begin, finish, cancel = manager.begin_request, manager.finish_request, manager.cancel_resource_waiters
            def begin_request(name, session_id=None):
                begin(name, session_id)
                return connection.begin_request(name, session_id)
            def finish_request(name, session_id=None, *, cancel=False):
                finish(name, session_id, cancel=cancel)
                return connection.end_request_named(name, session_id, cancel=cancel)
            def cancel_request(name, session_id=None, **kwargs):
                cancel(name, session_id, **kwargs)
                return connection.cancel_named_request(name, session_id)
            manager.begin_request, manager.finish_request = begin_request, finish_request
            manager.cancel_resource_waiters = cancel_request
            return manager
        yield factory
        for connection in clients:
            connection.close()
