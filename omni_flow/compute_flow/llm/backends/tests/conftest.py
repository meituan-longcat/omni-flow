"""Actual native Registry for scheduler resource-adapter contract tests."""
import os
import pytest


@pytest.fixture
def native_registry_client():
    from omni_flow.data_flow.tests.native_python import test_native_client as harness
    if not os.environ.get("OMNI_FLOW_V2_DAEMON") or harness.native is None:
        pytest.fail("native Registry tests require an explicit matched OMNI_FLOW_V2_DAEMON/native bundle")
    # The existing disposable MM fixture retains process/connection ownership.
    # Local metadata is sufficient for these observer/empty-resource contracts.
    with harness.fixture(metadata_mode="local") as (client, _):
        yield client
