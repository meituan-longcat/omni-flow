"""Adapter boundary contracts; native IO grouping is tested in input_views.rs."""

from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.media import MediaLease


def test_default_input_adapter_awaits_original_native_binding_once(monkeypatch):
    import asyncio
    from omni_flow.utils.native_runtime import asyncio as native_asyncio
    sentinel = object()
    calls = []
    class Projection:
        def resolve_async(self, *args, **kwargs):
            raise AssertionError("only the shared native async adapter may invoke this")
    class Facade(DataFlowV2Tmp):
        _native_input_projection = Projection()
    facade = Facade()
    async def capture(method, port, **kwargs):
        calls.append((method.__self__, method.__name__, kwargs))
        return sentinel
    monkeypatch.setattr(native_asyncio, 'call_native', capture)
    values = [{'x': 1}, {'x': 2}]
    assert asyncio.run(facade.get_real_tensor_async(values, flatten=True)) is sentinel
    assert calls == [(facade._native_input_projection, 'resolve_async',
                      dict(values=values, flatten=True))]
    assert not hasattr(DataFlowV2Tmp, '_get_real_tensor_steps')


def test_sync_input_resource_interface_is_removed():
    import pytest
    with pytest.raises(TypeError, match='async-only'):
        DataFlowV2Tmp().get_real_tensor({})


def test_media_release_service_does_not_bypass_async_override():
    class CustomLease(MediaLease):
        async def release_async(self):
            pass

    assert CustomLease(object(), []).native_release_service() is None
    lease = MediaLease(object(), [])
    lease.release_async = lambda: None
    assert lease.native_release_service() is None
