"""Startup-only override semantics; these tests assert no MM/fence behavior."""
import pytest
from omni_flow.compute_flow.utils.async_workspace_contract import require_async_workspace_contract


class AsyncRuntime:
    async def prepare_workspace_async(self, *args, **kwargs):
        return 'prepare'
    async def forward_async(self, *args, **kwargs):
        return 'forward'
    async def release_workspace_async(self, *args, **kwargs):
        return 'release'


def test_default_explicit_async_contract_has_no_sync_pair():
    runtime = AsyncRuntime()
    require_async_workspace_contract(runtime)
    assert not hasattr(runtime, 'forward')


def test_actual_inherited_and_instance_async_overrides_are_preserved():
    class Business(AsyncRuntime):
        async def forward_async(self, **kwargs):
            return 'actual business override'
    runtime = Business()
    actual = runtime.forward_async.__func__
    require_async_workspace_contract(runtime)
    assert runtime.forward_async.__func__ is actual
    async def actual_instance(**kwargs):
        return 'actual instance override'
    runtime.forward_async = actual_instance
    require_async_workspace_contract(runtime)
    assert runtime.forward_async is actual_instance


def test_sync_override_is_not_silently_ignored_by_inherited_async_default():
    class OldBusiness(AsyncRuntime):
        def forward(self, **kwargs):
            raise AssertionError('must reject at startup, never invoke')
    with pytest.raises(TypeError, match='actual override'):
        require_async_workspace_contract(OldBusiness())
    runtime = AsyncRuntime()
    runtime.release_workspace = lambda *args: None
    with pytest.raises(TypeError, match='release_workspace'):
        require_async_workspace_contract(runtime)


def test_sync_descriptor_is_detected_without_executing_it():
    calls = []
    class Descriptor(AsyncRuntime):
        @property
        def forward(self):
            calls.append(True)
            raise AssertionError('startup must inspect the actual descriptor statically')
    with pytest.raises(TypeError, match='synchronous'):
        require_async_workspace_contract(Descriptor())
    assert calls == []
