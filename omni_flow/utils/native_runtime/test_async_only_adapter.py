from omni_flow.utils.native_runtime.hook_adapters import explicit_async_adapter
import pytest
from omni_flow.utils.native_runtime.hook_adapters import require_async_override


def test_required_async_override_optional_absence_and_invalid_sync():
    assert require_async_override(object(), 'release', optional=True) is None
    class Sync:
        def release(self):
            pytest.fail('must not execute during resolution')
    with pytest.raises(TypeError, match='release_async'):
        require_async_override(Sync(), 'release', optional=True)


def test_required_async_override_rejects_inherited_default_over_sync_override():
    class Base:
        async def release_async(self):
            pass
    class Sync(Base):
        def release(self):
            pytest.fail('must not run')
    with pytest.raises(TypeError, match='actual compute body'):
        require_async_override(Sync(), 'release')
    target = Base()
    target.release = lambda: pytest.fail('must not run')
    with pytest.raises(TypeError, match='actual compute body'):
        require_async_override(target, 'release')
    async def explicit():
        pass
    target.release_async = explicit
    assert require_async_override(target, 'release') is explicit


def test_required_async_override_preserves_derived_and_inherited_async():
    class Base:
        def release(self):
            pytest.fail('must not run')
        async def release_async(self):
            pass
    class Inherited(Base):
        pass
    class Derived(Base):
        async def release_async(self):
            pass
    for target in (Base(), Inherited(), Derived()):
        assert require_async_override(target, 'release') == target.release_async


class AsyncOnly:
    async def publish_async(self):
        return 'default'


def test_async_only_default_and_inherited_adapter():
    class Derived(AsyncOnly):
        pass
    target = Derived()
    assert explicit_async_adapter(target, AsyncOnly, 'publish') == target.publish_async


def test_sync_only_override_is_not_silently_bypassed():
    class Derived(AsyncOnly):
        def publish(self):
            raise AssertionError('must not be called')
    assert explicit_async_adapter(Derived(), AsyncOnly, 'publish') is None


def test_actual_async_override_is_preserved():
    class Derived(AsyncOnly):
        async def publish_async(self):
            return 'custom'
    target = Derived()
    assert explicit_async_adapter(target, AsyncOnly, 'publish') == target.publish_async


def test_async_callable_classification_uses_actual_special_method():
    from functools import partial
    from omni_flow.utils.native_runtime.callbacks import (
        is_async_callable, is_async_coroutine_callable,
    )

    class AsyncHook:
        async def __call__(self):
            return None

    class Inherited(AsyncHook):
        pass

    class SyncHook:
        def __call__(self):
            raise AssertionError('classification must not execute business')

    async def asynchronous():
        return None

    sync = SyncHook()
    sync.__call__ = asynchronous
    asynchronous_instance = Inherited()
    asynchronous_instance.__call__ = lambda: None
    for classify in (is_async_callable, is_async_coroutine_callable):
        assert classify(asynchronous_instance)
        assert classify(partial(asynchronous_instance))
        assert not classify(sync)
        assert not classify(partial(sync))
        assert classify(asynchronous)
    AsyncHook.__call__ = SyncHook.__call__
    assert not is_async_callable(asynchronous_instance)
    assert not is_async_coroutine_callable(asynchronous_instance)
