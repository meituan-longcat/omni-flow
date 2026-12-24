"""Startup binding must prove actual hooks and the original request registry."""
from types import SimpleNamespace
import pytest
from omni_flow.data_flow.client.media import MediaBlobStore
from omni_flow.data_flow.client.manager import NativeDataFlowManager


def fixture_store(store_type=MediaBlobStore):
    manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
    manager._native_client = object()
    manager._resource_client = manager._native_client
    manager._resource_request_resolver = manager.resolve_request
    store = store_type.__new__(store_type)
    store._manager = manager
    capsule = object()
    store._native = SimpleNamespace(scope_service=lambda: capsule)
    return store, capsule


def test_default_scope_binding_uses_original_native_registry():
    store, capsule = fixture_store()
    assert store.native_scope_service() is capsule


@pytest.mark.parametrize('name', ['new_scope_id', 'new_scope_id_async', 'stage_tree',
                                 'stage_tree_async', 'release_scope', 'release_scope_async'])
def test_inherited_and_instance_resource_override_cannot_be_silently_bypassed(name):
    def override(*args, **kwargs):
        raise AssertionError('startup must not execute the request hook')
    class Parent(MediaBlobStore):
        pass
    setattr(Parent, name, override)
    class Inherited(Parent):
        pass
    store, _ = fixture_store(Inherited)
    with pytest.raises(TypeError, match=name):
        store.native_scope_service()
    store, _ = fixture_store()
    setattr(store, name, override)
    with pytest.raises(TypeError, match=name):
        store.native_scope_service()


def test_custom_request_resolver_and_different_client_are_not_native_capabilities():
    store, _ = fixture_store()
    store._manager._resource_request_resolver = lambda *args: 99
    with pytest.raises(TypeError, match='original native named-request registry'):
        store.native_scope_service()
    store, _ = fixture_store()
    store._manager._resource_client = object()
    with pytest.raises(TypeError, match='original native named-request registry'):
        store.native_scope_service()
