"""Graph-boundary adaptation for native request-owned Tmp tensors.

No allocator, request reducer, retry loop or transfer worker lives in Python.
Wire descriptors contain checked MM bindings, never an address capability.
"""
from __future__ import annotations

from dataclasses import replace
import json

import torch

from omni_flow.data_flow.client.types import AllocationInfo
from .resources import _device, _spec, _FROM_NATIVE
from omni_flow.utils.native_runtime.hook_adapters import async_implementation


def _view(resource, spec=None, output_binding=None):
    tensor = None
    try:
        tensor = torch.utils.dlpack.from_dlpack(resource.dlpack(None if spec is None else json.dumps(spec)))
        dtype = _FROM_NATIVE[(spec or json.loads(resource.spec_json))["dtype"]]
        if tensor.dtype != dtype:
            tensor = tensor.view(dtype)
        tensor.__data_flow_v2_resource__ = resource
        if output_binding is not None:
            # Cached inputs can share an address across requests. Keep the checked
            # source binding so a later export retains this request's ownership.
            offset = int((spec or json.loads(resource.spec_json)).get("offset", 0))
            tensor.__data_flow_v2_output_binding__ = (
                *output_binding, tensor.data_ptr(), offset)
        return tensor
    finally:
        resource = tensor = None


def _input_views(handles, bindings):
    """Adapt an admitted native batch on the shared compute worker, without IO."""
    result = []
    handle = tensor = None
    try:
        for handle, (_, _, source, _) in zip(handles, bindings, strict=True):
            tensor = _view(handle, source["view"], (source["request"], source["name"]))
            result.append(tensor)
        return result
    except BaseException:
        # A retained failure must not keep already adapted sibling allocations
        # alive while their original request owner is attempting to drain.
        result.clear()
        raise
    finally:
        handle = tensor = handles = None


def _inline_input_tensor(item):
    """Numerical object construction only; all grant selection/IO is native."""
    return item.value if isinstance(item.value, torch.Tensor) else torch.tensor(
        item.value, dtype=_dtype(item.dtype)).reshape(item.shape)


def _dtype(value):
    if value in _FROM_NATIVE:
        return _FROM_NATIVE[value]
    result = getattr(torch, str(value).removeprefix("torch."), None)
    if not isinstance(result, torch.dtype):
        raise TypeError(f"invalid tensor dtype {value!r}")
    return result


def external_output_sources(names, device, sources):
    """Adapt completed native descriptors; no IO or ownership decision here."""
    if len(sources) != len(names):
        raise RuntimeError("external output source count changed")
    return {name: [AllocationInfo(list(source["view"]["shape"]),
        str(_FROM_NATIVE[source["view"]["dtype"]]), device, source=source)]
        for name, source in zip(names, sources)}


class DataFlowV2Tmp:
    """Mixin for the facade providing DataFlowV2Resources and strict scopes."""

    def prepare_external_outputs(self, req_id, session_id, names, specs, device="cpu"):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._external_output_steps("prepare_external_outputs", req_id=req_id,
            session_id=session_id, names=names, specs=specs, device=device))

    async def prepare_external_outputs_async(self, req_id, session_id, names, specs, device="cpu"):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._external_output_steps("prepare_external_outputs", req_id=req_id,
            session_id=session_id, names=names, specs=specs, device=device), native)

    def await_external_outputs(self, bundle):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._external_output_steps("await_external_outputs", bundle=bundle))

    async def await_external_outputs_async(self, bundle):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._external_output_steps("await_external_outputs", bundle=bundle), native)

    def release_external_outputs(self, bundle):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._external_output_steps("release_external_outputs", bundle=bundle))

    async def release_external_outputs_async(self, bundle):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._external_output_steps("release_external_outputs", bundle=bundle), native)

    def _external_output_steps(self, name, *, bundle=None, req_id=None, session_id=None,
                               names=None, specs=None, device=None):
        from omni_flow.utils.native_runtime.calls import native_call
        if name == "prepare_external_outputs":
            raw = yield native_call(self._resources, name,
                request=self._resource_request(req_id, session_id), names=list(names),
                specs_json=json.dumps(list(specs)), device_name=_device(device))
            return json.loads(raw)
        raw = yield native_call(self._resources, name, bundle_json=json.dumps(bundle))
        if name == "release_external_outputs":
            return raw
        sources = json.loads(raw)
        return external_output_sources(bundle["logical_names"], bundle["device"], sources)

    def wrap_output_for_return(self, param_dict):
        try:
            return self._resources.wrap_outputs(param_dict)
        finally:
            param_dict = None

    @async_implementation(wrap_output_for_return)
    async def wrap_output_for_return_async(self, param_dict):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        try:
            return await call_native(self._resources.wrap_outputs_async,
                                     native.NativeCompletionPort, values=param_dict)
        finally:
            param_dict = None

    def native_output_service(self):
        """Default terminal IO is a native framework contract, not an MM hook."""
        return self._resources.export_output_service(), next(iter(self._resource_pools), "cpu")

    def native_batch_resources(self):
        """Freeze unchanged request/output contracts before batch admission."""
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not self._native_input_contract() or any(
                not is_default_hook(getattr(self, name), default)
                for name, default in _NATIVE_BATCH_OPERATIONS):
            raise TypeError('dynamic batch resources require the native output handoff contract')
        request = self.native_request_service()
        if request is None:
            raise TypeError('dynamic batch admission requires a native request binding')
        return (request, self.native_cleanup_service(), self._resources.capture_batch_graph_outputs,
                self._resources.physical_failure_types())

    def native_input_service(self):
        """Bind native input orchestration only for the unchanged SDK contract."""
        if not self._native_input_contract():
            return None
        return self._resources.export_input_service()

    def _native_input_contract(self):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        return hasattr(self, "_resources") and all(
            cls.__dict__.get(name) is default for cls, name, default in _NATIVE_INPUT_DTOS
        ) and all(
            is_default_hook(getattr(self, name), default)
            for name, default in _NATIVE_INPUT_OPERATIONS)

    def copy_output_to_input(self, req_id, session_id, parameters,
                             target_residencies=None, *, managed_cleanup=False):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._copy_input_steps(req_id, session_id, parameters,
            target_residencies, managed_cleanup=managed_cleanup))

    @async_implementation(copy_output_to_input)
    async def copy_output_to_input_async(self, req_id, session_id, parameters,
                                       target_residencies=None, *, managed_cleanup=False):
        from omni_flow.utils.native_runtime.asyncio import call_native_owned
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        from .resources import DataFlowV2Resources
        import omni_flow_data_flow_v2_native as native

        if (not isinstance(getattr(self, "_resources", None), native.NativeResources)
                or not isinstance(getattr(self, "_resource_client", None), native.Client)) or any(
            not is_default_hook(getattr(self, name, None), getattr(DataFlowV2Resources, name))
            for name in ("release_tmp_cache", "release_tmp_cache_async")
        ):
            raise TypeError("input materialization requires native resource cleanup; Python overrides are unsupported")
        if any(not isinstance(item, AllocationInfo)
               for items in parameters.values() for item in items):
            raise TypeError("input materialization requires V2 tensor metadata")
        targets = {name: _device(target) if target != "accelerator" else target
                   for name, target in (target_residencies or {}).items()}
        parameters_json = json.dumps({name: [item.to_dict() for item in items]
                                      for name, items in parameters.items()})
        streams_json = self._streams()
        request = self._resource_request(req_id, session_id)
        raw = await call_native_owned(self._resources.receive_inputs_async,
            native.NativeCompletionPort, request=request,
            parameters_json=parameters_json, targets_json=json.dumps(targets),
            streams_json=streams_json, managed_cleanup=managed_cleanup)
        result = json.loads(raw)
        return {name: [AllocationInfo.from_json(item) for item in result[name]]
                for name in parameters}

    def _copy_input_steps(self, req_id, session_id, parameters,
                          target_residencies=None, *, managed_cleanup=False):
        from omni_flow.utils.native_runtime.calls import native_call, adapter_call
        request = self._resource_request(req_id, session_id)
        try:
            if any(not isinstance(item, AllocationInfo)
                   for items in parameters.values() for item in items):
                raise TypeError("input materialization requires V2 tensor metadata")
            targets = {name: _device(target) if target != "accelerator" else target
                       for name, target in (target_residencies or {}).items()}
            raw = yield native_call(self._resources, "prepare_inputs", request=request,
                parameters_json=json.dumps({name: [item.to_dict() for item in items]
                                            for name, items in parameters.items()}),
                targets_json=json.dumps(targets))
            result = json.loads(raw)
            return {name: [AllocationInfo.from_json(item) for item in result[name]]
                    for name in parameters}
        except BaseException as error:
            if not managed_cleanup:
                for cleanup in (native_call(self._resource_client, 'cancel_request', request=request),
                                adapter_call(self, 'release_tmp_cache', req_id, session_id)):
                    try:
                        yield cleanup
                    except BaseException as cleanup_error:
                        error.add_note(f"native receive cleanup failed: {cleanup_error!r}")
            raise

    def get_real_tensor(self, values, flatten=False):
        raise TypeError("get_real_tensor is async-only; await get_real_tensor_async")

    @async_implementation(get_real_tensor)
    async def get_real_tensor_async(self, values, flatten=False):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        return await call_native(self._native_input_projection.resolve_async,
            native.NativeCompletionPort, values=values, flatten=flatten)

    def reassign_tmp_cache_refs(self, batch_rid, member_requests):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._reassign_tmp_steps(batch_rid, member_requests))

    async def reassign_tmp_cache_refs_async(self, batch_rid, member_requests):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._reassign_tmp_steps(batch_rid, member_requests), native)

    def _reassign_tmp_steps(self, batch_rid, member_requests):
        from omni_flow.utils.native_runtime.calls import native_call
        request = self._resource_request(batch_rid)
        targets = [self._resource_request(item.gc_id, item.session_id) for item in member_requests]
        return (yield native_call(self._resources, 'handoff_request', request=request, targets=targets))

    async def handoff_batch_outputs_async(self, batch_rid, batch_map, frame):
        """Adapt identities once; Rust publishes, transfers and resolves leases."""
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        targets = None
        try:
            request = self._resource_request(batch_rid)
            targets = {
                key: self._resource_request(meta.request_key.gc_id, meta.request_key.session_id)
                for key, (meta, _) in batch_map.items()
            }
            return await call_native(self._resources.handoff_output_groups_async,
                native.NativeCompletionPort, request=request, values=frame, targets=targets)
        except BaseException as error:
            # Native completion has drained submitted work. Diagnostic frames
            # must not become additional owners of the producer tensor views.
            import traceback
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            frame = batch_map = targets = None

# Native binding never bypasses an actual user copy hook or DTO conversion.
_NATIVE_INPUT_OPERATIONS = tuple((name, getattr(DataFlowV2Tmp, name)) for name in
                                ("copy_output_to_input", "copy_output_to_input_async"))
_NATIVE_INPUT_DTOS = tuple((cls, name, cls.__dict__.get(name))
                          for cls in (AllocationInfo,)
                          for name in ("__init__", "__post_init__", "from_json", "to_dict"))

# Freeze actual defaults for inherited and instance-override detection.
_NATIVE_BATCH_OPERATIONS = (("handoff_batch_outputs_async", DataFlowV2Tmp.handoff_batch_outputs_async),)
