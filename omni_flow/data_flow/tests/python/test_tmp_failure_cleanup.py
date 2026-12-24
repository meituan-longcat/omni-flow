from types import SimpleNamespace

import pytest

from omni_flow.data_flow.client.tmp import DataFlowV2Tmp


@pytest.mark.parametrize("managed", [False, True])
def test_receive_preserves_primary_error_and_attempts_all_owned_cleanup(managed):
    calls = []

    def cancel(request):
        calls.append(("cancel", request))
        raise RuntimeError("cancel transport unavailable")

    class Resources(DataFlowV2Tmp):
        _resource_client = SimpleNamespace(cancel_request=cancel)

        def _resource_request(self, request, session):
            return 42

        def release_tmp_cache(self, request, session):
            calls.append(("release", request, session))
            raise RuntimeError("local views are still live")

    with pytest.raises(TypeError, match="V2 tensor metadata") as caught:
        Resources().copy_output_to_input("request", "session", {"invalid": [object()]},
                                         managed_cleanup=managed)
    if managed:
        assert calls == []
        assert not getattr(caught.value, "__notes__", [])
    else:
        assert calls == [("cancel", 42), ("release", "request", "session")]
        assert len(caught.value.__notes__) == 2
        assert "cancel transport unavailable" in caught.value.__notes__[0]
        assert "local views are still live" in caught.value.__notes__[1]


@pytest.mark.asyncio
async def test_async_receive_rejects_python_cleanup_before_request_admission():
    calls = []

    class Resources(DataFlowV2Tmp):
        _resources = object()

        def _resource_request(self, *args):
            calls.append("admit")
            raise AssertionError("Python cleanup must be rejected before admission")

        async def release_tmp_cache_async(self, *args):
            calls.append("release")

    with pytest.raises(TypeError, match="native resource cleanup"):
        await Resources().copy_output_to_input_async("request", "session", {})
    assert calls == []


@pytest.mark.parametrize("values", [[-1, 1 << 63], [1 << 64], [-(1 << 63) - 1]])
def test_unrepresentable_integer_vector_fails_at_publication(values):
    import os
    from pathlib import Path
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as harness
    from omni_flow.data_flow.client.resources import DataFlowV2Resources

    harness.native = native
    harness.daemon_binary = Path(os.environ["OMNI_FLOW_V2_TEST_DAEMON"])
    with harness.fixture() as (client, _):
        resources = DataFlowV2Resources(client, {"cpu": {"weight": "cpu", "tmp": "cpu"}},
                                       model="integer-bounds", revision="v1")
        facade = DataFlowV2Tmp()
        facade._resources = resources._resources
        try:
            with pytest.raises(ValueError, match="lossless 64-bit"):
                facade.wrap_output_for_return({"values": values})
        finally:
            resources.close_resources()


@pytest.mark.asyncio
async def test_async_failed_receive_rejects_sync_only_cleanup_override():
    from omni_flow.data_flow.client.resources import DataFlowV2Resources
    calls = []

    class Resources(DataFlowV2Resources, DataFlowV2Tmp):
        def __init__(self):
            self._resources = object()

        def _resource_request(self, *args):
            calls.append("admit")

        def release_tmp_cache(self, *args):
            calls.append("release")

    with pytest.raises(TypeError, match="native resource cleanup"):
        await Resources().copy_output_to_input_async("request", "session", {})
    assert calls == []
