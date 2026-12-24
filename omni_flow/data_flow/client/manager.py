"""Compute's direct V2 entry: tensor adaptation, not a second memory manager.

Matching, request IDs, capacity waits, grants and publication queues belong to
Rust. This object keeps only model tensor handles and immutable deployment
configuration. There is no import, alias or fallback to Data Flow V1.
"""
from __future__ import annotations

import json
import itertools
import logging
import os
from concurrent.futures import Future
from threading import RLock

import torch

from omni_flow.utils.native_runtime.calls import adapter_call, native_call, run, run_async

from .resources import DataFlowV2Resources, _DTYPES, _device, _tensor
from .tmp import DataFlowV2Tmp
from .model_resources import ModelPoolResources

_LOGGER = logging.getLogger(__name__)


def _role_visible_cuda_devices(mm_visible):
    return _role_visible_accelerator_devices(mm_visible, "GPU")


def _role_visible_accelerator_devices(mm_visible, accelerator_kind="GPU"):
    # Ray may leave a CUDA_VISIBLE_DEVICES value on a CPU-only actor even
    # though its role allocation owns no accelerator. The role's explicit
    # allocation, not an inherited process hint, defines which MM pools it
    # may map. Standalone clients without a role allocation use the existing
    # CUDA visibility contract.
    if os.environ.get("OMNI_FLOW_NODE_NUM_ACCELERATORS") == "0":
        return []
    kind = str(accelerator_kind or "GPU").strip().upper()
    env_key = "ASCEND_RT_VISIBLE_DEVICES" if kind == "NPU" else "CUDA_VISIBLE_DEVICES"
    raw = os.environ.get(env_key, ",".join(map(str, mm_visible)))
    return [int(value) for value in raw.split(",") if value]


def _role_resource_pools(config):
    """One-time adaptation from MM ordinals to role-local device ordinals."""
    devices = dict(config["devices"])
    cpu_only = {"cpu": devices["cpu"]} if "cpu" in devices else {}
    if os.environ.get("OMNI_FLOW_NODE_NUM_ACCELERATORS") == "0":
        return cpu_only, {}
    accelerator_kind = str(config.get("accelerator_kind") or "GPU").strip().upper()
    device_prefix = {"GPU": "cuda:", "NPU": "npu:"}.get(accelerator_kind)
    if device_prefix is None or not any(key.startswith(device_prefix) for key in devices):
        return cpu_only, {}
    mm_visible = config.get("visible_devices")
    if mm_visible is None:
        return devices, {}
    visible = _role_visible_accelerator_devices(mm_visible, accelerator_kind)
    if len(set(visible)) != len(visible) or len(set(mm_visible)) != len(mm_visible):
        raise ValueError("device visibility must not contain duplicate physical devices")
    local_pools, ordinals = dict(cpu_only), {}
    for ordinal, physical in enumerate(visible):
        if physical not in mm_visible:
            raise ValueError(f"{accelerator_kind} device {physical} is not visible to the selected MM")
        mm_ordinal = mm_visible.index(physical)
        ordinals[ordinal] = mm_ordinal
        local_pools[f"{device_prefix}{ordinal}"] = devices[f"{device_prefix}{mm_ordinal}"]
    return local_pools, ordinals


class NativeDataFlowManager(ModelPoolResources, DataFlowV2Resources, DataFlowV2Tmp):
    # Native request scopes, page leases and publication receipts own GP lifetime.
    global_params_scope = "request"

    backend_version = "v2"


    def register_history(self, declaration):
        raise ValueError("history_info has been removed; use kv_cache with direct inputs or session_hold")

    async def wait_disconnect_async(self):
        """Await the original native owner connection; local close returns False."""
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self._native_client.wait_disconnect_async,
                                 native.NativeCompletionPort)

    async def request_async(self, method, **payload):
        """One owned MM exchange without Python workers or polling.

        Mutations retain their native identity and ownership. Cancelling this
        observation is not rollback of a potentially submitted operation.
        """
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self._native_client.call_value_async,
            native.NativeCompletionPort, request=dict(payload, method=method))

    def __init__(self, *, config=None, model=None, revision=None, http_server=None):
        import omni_flow_data_flow_v2_native as native

        if config is None:
            raw = os.environ.get("OMNI_FLOW_V2_CLIENT_CONFIG_JSON")
            if not raw:
                raise RuntimeError("native V2 MM discovery is missing: OMNI_FLOW_V2_CLIENT_CONFIG_JSON")
            config = json.loads(raw)
        self.config = dict(config)
        # Bind routing identity at startup, before any sequence is lazily built.
        # Independent stages can share a resource without sharing its master;
        # explicit host_service_group still joins PP/TP members when requested.
        sequence = dict(self.config.get("sequence", {}))
        role = getattr(http_server, "role_name", None)
        if role and not sequence.get("host_service_group") and not sequence.get("role"):
            sequence["host_service_group"] = role
        self.config["sequence"] = sequence
        # Deployment binds the shared resource namespace. Component checkpoint
        # paths/revisions describe weight loading, not a separate MM identity.
        self.model = config["model"]
        self.revision = config["revision"]
        self._native_client = native.Client(config["socket"])
        self._mm_ipc_path = config["socket"]
        self._mm_port = config.get("remote_port")
        self._models = {}
        self._model_tensors = {}
        self.model_manifests = {}
        self._restored_model_manifests = {}
        self._model_lock = RLock()
        self._capacity_request = self._native_client.next_request_id()
        self._sequence_cleanup = native.NativeSequenceCleanup()
        self._sequence_provider = None
        self._sequence_resource_projection = None
        self._sequence_initializing = None
        self._tp_size = 1
        self._canonical_slice_names_list = None
        self._equivalents = dict(config.get("equivalents", {}))
        devices, self._mm_ordinals = _role_resource_pools(config)
        try:
            super().__init__(self._native_client, devices, model=self.model,
                             revision=self.revision, request_resolver=self.resolve_request)
            self._request_cleanup = native.NativeRequestCleanup(self._resources, self._sequence_cleanup,
                                                                self._cleanup_stream_binding)
            self._configure_load_models()
        except BaseException:
            self._native_client.close()
            raise

    def _configure_load_models(self):
        # Device visibility scopes the service's dependencies; DP comes solely
        # from the pools' registered load_scope, never from these ordinals.
        self._native_client.configure_load_models(
            [(self.parameter_name("kv_cache"), self.revision)],
            devices=list(self.model_pool_device_ordinals().values()))

    def configure_sequence_resource_projection(self, projection):
        """Install immutable compute geometry before any sequence discovery."""
        required = ('select_replica_manifests', 'kv_config_from_manifests',
                    'resource_layouts_from_manifests', 'replica_memberships', 'canonical_page_size')
        if any(not callable(getattr(projection, name, None)) for name in required):
            raise TypeError('sequence resource projection requires explicit geometry methods')
        with self._model_lock:
            if self._sequence_resource_projection is projection:
                return
            if (self._sequence_resource_projection is not None or self._sequence_provider is not None
                    or self._sequence_initializing is not None):
                raise RuntimeError('sequence resource projection must be fixed before discovery')
            self._sequence_resource_projection = projection

    @property
    def sequence_provider(self):
        with self._model_lock:
            if self._sequence_provider is not None:
                return self._sequence_provider
            flight = self._sequence_initializing
            creator = flight is None
            if creator:
                flight = self._sequence_initializing = Future()
        if creator:
            from .sequence import DataFlowV2Sequence
            try:
                provider = DataFlowV2Sequence(self, self.config.get("sequence", {}))
                with self._model_lock:
                    self._sequence_cleanup.register(provider._state, provider._native_publications)
                    self._sequence_provider = provider
                flight.set_result(provider)
            except BaseException as exc:
                flight.set_exception(exc)
                with self._model_lock:
                    self._sequence_initializing = None
        return flight.result()

    def native_admission_service(self):
        """Read native pressure for this manager's live resource bindings."""
        return self._native_client.export_native_service()

    def native_stage_diagnostics(self):
        """Read existing bounded SDK observations for an explicit diagnostic snapshot."""
        return json.loads(self._native_client.stage_diagnostics_json())

    def native_dependency_service(self):
        """Bind original-owner observation without bypassing a business override."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not is_default_hook(self.wait_disconnect_async, _NATIVE_DISCONNECT_OBSERVER):
            raise TypeError('wait_disconnect_async override requires native dependency observation')
        return self._native_client.export_native_service()

    def native_control_service(self):
        """Expose the existing native owner only when hooks retain its contract."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if any(not is_default_hook(getattr(self, name), default)
               for name, default in _NATIVE_CANCEL_OPERATIONS):
            return None
        return self._native_client.export_native_service()

    def native_cancel_binding(self):
        """Return the same native client only for unchanged cancellation hooks."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if any(not is_default_hook(getattr(self, name), default)
               for name, default in _NATIVE_CANCEL_OPERATIONS):
            return None
        return self._native_client

    def native_preload_service(self):
        preload_disabled = self.config.get("preload_enabled") is False or (
            self.config.get("metadata_mode") == "local"
            and not self.config.get("tiers")
            and not self.config.get("global_param_tiers")
        )
        service = self.native_request_service()
        if service is None:
            return None
        return (service, self.model, self.revision, self.config.get("endpoint", ""), not preload_disabled)

    def native_request_service(self):
        """Share native admission; explicitly customized MM operations stay business calls."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for name, default in _NATIVE_REQUEST_OPERATIONS:
            if not is_default_hook(getattr(self, name), default):
                return None
        return self._native_client.export_native_service()

    def begin_request(self, req_id, session_id=None):
        return run(self._begin_request_steps(req_id, session_id))

    async def begin_request_async(self, req_id, session_id=None):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._begin_request_steps(req_id, session_id), native)

    def _begin_request_steps(self, req_id, session_id):
        return (yield native_call(self._native_client, "begin_request", name=str(req_id), session=session_id))

    def native_async_method(self, name):
        """Select the actual async MM adapter; a sync-only override is rejected."""
        from omni_flow.utils.native_runtime.hook_adapters import explicit_async_adapter
        return explicit_async_adapter(self, NativeDataFlowManager, name)


    def _publish_child_configuration(self):
        # Model subprocesses inherit the same immutable graph binding. This is
        # startup framework configuration, not a second metadata authority.
        self.config["equivalents"] = dict(self._equivalents)
        os.environ["OMNI_FLOW_V2_CLIENT_CONFIG_JSON"] = json.dumps(self.config)

    def set_global_parameter_equivalents(self, equivalents):
        values = dict(equivalents)
        if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in values.items()):
            raise ValueError("global parameter aliases must be nonempty strings")
        with self._model_lock:
            if (self._models or self._sequence_provider is not None or self._sequence_initializing is not None) and values != self._equivalents:
                raise RuntimeError("cannot change a live model's graph parameter binding")
            if values != self._equivalents:
                self._equivalents = values
                self._configure_load_models()
            self._publish_child_configuration()

    def resolve_request(self, req_id, session_id=None):
        return self._native_client.resolve_request(str(req_id), session_id)

    def prepare_request_release(self, req_id, session_id=None, *, cancel=False):
        return self._sequence_cleanup.prepare(str(req_id), session_id, cancel)

    async def prepare_request_release_async(self, req_id, session_id=None, *, cancel=False):
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self._sequence_cleanup.prepare_async, native.NativeCompletionPort,
                                 str(req_id), session=session_id, cancel=cancel)

    def _cleanup_hooks(self, asynchronous):
        # Startup/SDK validation only; resource lifecycle runs in the original
        # native owner. Never silently bypass an inherited or instance override.
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for name in ("prepare_request_release", "release_tmp_cache", "finish_request"):
            for suffix in (name, name + "_async"):
                if not is_default_hook(getattr(self, suffix), getattr(NativeDataFlowManager, suffix)):
                    raise TypeError(f"{suffix} requires a native Rust lifecycle binding; "
                                    "Python cleanup overrides are disabled")
        return None, None

    def native_cleanup_service(self):
        """Bind default lifecycle operations to their existing Rust owners."""
        self._cleanup_hooks(True)
        return self._request_cleanup.export_service(), self._cleanup_stream_binding

    def finish_request(self, req_id, session_id=None, *, cancel=False):
        prepare, release = self._cleanup_hooks(False)
        return json.loads(self._request_cleanup.finish(str(req_id), session_id, cancel,
            prepare=prepare, release=release))

    async def finish_request_async(self, req_id, session_id=None, *, cancel=False):
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import call_native
        self._cleanup_hooks(True)
        value = await call_native(self._request_cleanup.finish_async, native.NativeCompletionPort,
            name=str(req_id), session=session_id, cancel=cancel)
        return json.loads(value)

    async def cancel_resource_waiters_async(self, req_id=None, session_id=None, **kwargs):
        import asyncio
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope
        if req_id is None:
            req_id = kwargs.get("gc_id")
        if req_id is None:
            raise ValueError("cancellation requires the exact external request ID")
        with completion_scope(native.NativeCompletionPort) as port:
            result = await await_native(self._native_client.cancel_named_request_async(
                str(req_id), asyncio.get_running_loop(), port, session_id))
        return json.loads(result)

    def cancel_resource_waiters(self, req_id=None, session_id=None, **kwargs):
        if req_id is None:
            req_id = kwargs.get("gc_id")
        if req_id is None:
            raise ValueError("cancellation requires the exact external request ID")
        return json.loads(self._native_client.cancel_named_request(str(req_id), session_id))


    def discover_history(self, name="history_info"):
        raise ValueError("history_info has been removed; use kv_cache with direct inputs or session_hold")

    async def discover_history_async(self, name="history_info"):
        raise ValueError("history_info has been removed; use kv_cache with direct inputs or session_hold")


    def _validate_native_close(self):
        # Framework resource shutdown has one native implementation. Do not
        # silently bypass an instance or inherited Python resource override.
        for name in ('close_resources', 'close_resources_async'):
            actual = getattr(self, name)
            if (getattr(actual, '__func__', None) is not getattr(DataFlowV2Resources, name)
                    or getattr(actual, '__self__', None) is not self):
                raise TypeError(f'{name} override requires a native resource shutdown implementation')

    def stop(self):
        """Blocking SDK boundary; runtime callers use stop_async."""
        self._validate_native_close()
        return self._resources.close_manager(
            self._models, self._model_tensors, self._capacity_request, self._streams())

    def native_session_shutdown_service(self):
        """Snapshot the original session owners; Rust starts their final drain."""
        return self._sequence_cleanup.close_service()

    def native_shutdown_service(self):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if any(not is_default_hook(getattr(self, name), default) for name, default in _NATIVE_MANAGER_SHUTDOWN):
            raise TypeError('manager stop override requires a native shutdown service')
        self._validate_native_close()
        return self._resources.manager_close_service(
            self._models, self._model_tensors, self._capacity_request, self._streams())

    async def stop_async(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        self._validate_native_close()
        return await call_native(
            self._resources.close_manager_async, native.NativeCompletionPort,
            models=self._models, tensors=self._model_tensors,
            capacity_request=self._capacity_request, streams_json=self._streams())


# Capture identities before any application instrumentation/overrides. Native
# admission must not bypass a customized MM adapter or async resolver.
_NATIVE_REQUEST_OPERATIONS = tuple(
    (name, getattr(NativeDataFlowManager, name))
    for name in ('begin_request', 'begin_request_async', '_begin_request_steps', 'native_async_method'))

_NATIVE_CANCEL_OPERATIONS = tuple(
    (name, getattr(NativeDataFlowManager, name))
    for name in ('cancel_resource_waiters', 'cancel_resource_waiters_async', 'native_async_method'))

_NATIVE_DISCONNECT_OBSERVER = NativeDataFlowManager.wait_disconnect_async

_NATIVE_MANAGER_SHUTDOWN = tuple((name, getattr(NativeDataFlowManager, name)) for name in ("stop", "stop_async"))
