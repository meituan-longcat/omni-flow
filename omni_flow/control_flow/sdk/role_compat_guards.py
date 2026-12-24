"""Startup-only capability and legacy-override guards for RoleImpl."""
from __future__ import annotations

from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.callbacks import is_async_coroutine_callable
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook


class NullMemoryManager:
    """Inline and arena-owned local values without physical Data Flow resources."""
    supports_media = False
    global_params_scope = 'request'

    def __init__(self):
        self._native_resources = native().NoPhysicalResources()
        NullMemoryManager._validate_native_overrides(self)

    def _validate_native_overrides(self):
        # The old SDK methods could own real business cleanup even when the
        # declared parameter set was empty. Never inherit an empty provider
        # while silently skipping such an actual implementation.
        for name in ('get_real_tensor', 'release_tmp_cache', 'cancel_resource_waiters',
                     'session_global_params_lifecycle', 'reassign_tmp_cache_refs',
                     'begin_request', 'prepare_request_release', 'finish_request',
                     'wait_disconnect', 'stop', 'native_async_method'):
            for attribute in (name, name + '_async'):
                if getattr(self, attribute, None) is not None:
                    raise TypeError(f'{attribute} requires a native resource service; Python no-resource overrides are unsupported')
        if not is_default_hook(self.global_params_final_handle, _DEFAULT_NULL_FINAL_HANDLE):
            raise TypeError('global_params_final_handle requires a native resource service; Python no-resource overrides are unsupported')

    def _native_binding(self):
        NullMemoryManager._validate_native_overrides(self)
        binding = vars(self).get('_native_resources')
        if binding is None:
            raise TypeError('no-physical-resources startup binding was not initialized')
        return binding

    def native_request_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_control_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_admission_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_cleanup_service(self):
        return NullMemoryManager._native_binding(self).cleanup_service(), None

    def global_params_final_handle(self):
        # Once-only startup declaration; there is no Python request cleanup.
        return NullMemoryManager._native_binding(self).global_params_final_handle()


_DEFAULT_NULL_FINAL_HANDLE = NullMemoryManager.global_params_final_handle


def validate_async_resource_hooks(role) -> None:
    for name in ('_before_terminal_resources', '_finalize_request_resources',
                 '_perform_request_resource_release', '_release_request_inbound_media'):
        if getattr(role, name + '_async', None) is not None:
            raise TypeError(f'{name}_async was removed; override async {name} directly')
    for name in ('_before_terminal_resources', '_finalize_request_resources',
                 '_release_request_resources', '_perform_request_resource_release',
                 '_release_request_inbound_media'):
        if not is_async_coroutine_callable(getattr(role, name)):
            raise TypeError(f'{name} requires an async business hook')


def validate_native_preload_binding(role) -> None:
    for name in ('_register_preload_subscribers', '_unregister_preload_subscribers',
                 '_resolve_and_register_remote_addrs', '_release_preload_subscribers'):
        for attribute in (name, name + '_async'):
            if getattr(role, attribute, None) is not None:
                raise TypeError(f'{attribute} Python override is unsupported; preload lifetime must bind the native Data Flow request')


def validate_native_request_registry(role):
    registry = role.server_register
    if registry is not None and not isinstance(registry, native().NativeServiceRegistry):
        raise TypeError('request registry must bind NativeServiceRegistry; Python registry callbacks are unsupported')
    return registry


__all__ = [
    "NullMemoryManager",
    "validate_async_resource_hooks",
    "validate_native_preload_binding",
    "validate_native_request_registry",
]
