"""Regression tests for Control Flow consolidation & bug-fix plan (2026-12-03)."""
from __future__ import annotations

from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import (
    AdmittedResourceHandle,
    RequestResourceScopeRegistry,
    RoleImpl,
    _DEFAULT_FINALIZE_RESOURCES,
    _DEFAULT_RELEASE_ADMITTED_RESOURCES,
    _DEFAULT_RESOURCE_ADMISSION,
)
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook


def test_request_resource_scope_registry_bounds_quarantined_entries():
    registry = RequestResourceScopeRegistry()
    limit = registry._MAX_QUARANTINED
    for i in range(limit + 32):
        req = RequestKey("sess-q", f"gc-{i}")
        handle = AdmittedResourceHandle(request_id=i)
        handle.mark_quarantined()
        registry.bind(req, handle)
        retained = registry.pop(req)
        assert retained is handle
    assert len(registry._scopes) == limit
    assert registry.get(RequestKey("sess-q", "gc-0")) is None
    assert registry.get(RequestKey("sess-q", f"gc-{limit + 31}")) is not None


def test_overriding_admit_resources_disables_default_native_finalize_bypass():
    class CustomAdmitRole(RoleImpl):
        async def _admit_resources(self, request, node_key=None, graph_id=None):
            return AdmittedResourceHandle(request_id=1)

    class DefaultRole(RoleImpl):
        pass

    def compute_default_finalize(cls):
        return (
            is_default_hook(cls._finalize_request_resources, _DEFAULT_FINALIZE_RESOURCES)
            and is_default_hook(cls._admit_resources, _DEFAULT_RESOURCE_ADMISSION)
            and is_default_hook(cls._release_admitted_resources, _DEFAULT_RELEASE_ADMITTED_RESOURCES)
        )

    assert compute_default_finalize(DefaultRole) is True
    assert compute_default_finalize(CustomAdmitRole) is False


def test_role_sdk_modular_reexports_preserve_public_surface():
    from omni_flow.control_flow.sdk import role_admission, role_batching_bridge, role_compat_guards

    assert RoleImpl._make_batched_forward is role_batching_bridge.make_batched_forward
    assert RoleImpl._make_continue_batched_forward is role_batching_bridge.make_continue_batched_forward
    assert AdmittedResourceHandle is role_admission.AdmittedResourceHandle
    assert RequestResourceScopeRegistry is role_admission.RequestResourceScopeRegistry
    assert hasattr(role_compat_guards, "validate_async_resource_hooks")
