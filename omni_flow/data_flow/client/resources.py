"""Thin PyTorch views over native V2 resource workflows; no V1 MM dependency.

The native layer owns loading locks, operation identities, polling and grants.
Callers must join all producer/consumer streams onto the stream passed at each
explicit completion boundary. Tensor destruction is never a completion fence.
"""
from __future__ import annotations

import json
from functools import lru_cache
from types import SimpleNamespace
from typing import Callable

import torch


_DTYPES = {
    torch.bool: "bool", torch.uint8: "u8", torch.int8: "i8",
    torch.int16: "i16", torch.int32: "i32", torch.int64: "i64",
    torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32",
    torch.float64: "f64",
}
for _torch_name, _native_name in (
    ("uint16", "u16"), ("uint32", "u32"), ("uint64", "u64"),
    ("float8_e4m3fn", "float8_e4m3fn"), ("float8_e5m2", "float8_e5m2"),
):
    if hasattr(torch, _torch_name):
        _DTYPES[getattr(torch, _torch_name)] = _native_name
_FROM_NATIVE = {v: k for k, v in _DTYPES.items()}


def _device_kind_and_ordinal(value) -> tuple[str, int | None]:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "npu":
            npu_module = getattr(torch, "npu", None)
            if npu_module is None or not callable(getattr(npu_module, "current_device", None)):
                raise ValueError("NPU device requires an explicit ordinal (npu:N) or torch_npu runtime")
            return "npu", int(npu_module.current_device())
        if normalized.startswith("npu:"):
            raw_ordinal = normalized.split(":", 1)[1]
            if not raw_ordinal.isdigit():
                raise ValueError(f"invalid NPU device specifier: {value!r}")
            return "npu", int(raw_ordinal)
    result = torch.device(value)
    if result.type == "cuda":
        ordinal = torch.cuda.current_device() if result.index is None else result.index
        return "cuda", int(ordinal)
    if result.type == "npu":
        if result.index is not None:
            ordinal = result.index
        else:
            npu_module = getattr(torch, "npu", None)
            if npu_module is None or not callable(getattr(npu_module, "current_device", None)):
                raise ValueError("NPU device requires an explicit ordinal (npu:N) or torch_npu runtime")
            ordinal = npu_module.current_device()
        return "npu", int(ordinal)
    if result.type != "cpu":
        raise ValueError("native compute views require CPU, CUDA, or NPU; stage SSD explicitly")
    return "cpu", None


def _device(value) -> str:
    kind, ordinal = _device_kind_and_ordinal(value)
    if ordinal is None:
        return kind
    return f"{kind}:{ordinal}"


def _spec(shape, dtype):
    if dtype not in _DTYPES:
        raise TypeError(f"unsupported native tensor dtype: {dtype}")
    return dict(dtype=_DTYPES[dtype], shape=list(shape))


def _tensor(resource, *, output_binding=None):
    tensor = torch.utils.dlpack.from_dlpack(resource.dlpack())
    dtype = _FROM_NATIVE[json.loads(resource.spec_json)["dtype"]]
    if tensor.dtype != dtype:
        tensor = tensor.view(dtype)
    # Useful for explicit diagnostics; actual DLPack storage owns the native
    # resource even when nn.Parameter/swap_tensors does not preserve attributes.
    tensor.__data_flow_v2_resource__ = resource
    if output_binding is not None:
        # A queried cached output may itself be a subview of its allocation.
        # Preserve that native offset; data_ptr() is only relative to the
        # returned view, not necessarily to the allocation base.
        native_offset = int(json.loads(resource.spec_json).get("offset", 0))
        tensor.__data_flow_v2_output_binding__ = (
            *output_binding, tensor.data_ptr(), native_offset
        )
    return tensor


def _adapt_output(resource, request, name):
    physical_name = resource.output_name
    if physical_name is None:
        raise RuntimeError(f"temporary output {name!r} has no native allocation name")
    tensor = _tensor(resource, output_binding=(request, physical_name))
    tensor.__data_flow_v2_peer_allocation__ = dict(
        capabilities=json.loads(resource.peer_capabilities),
        index=resource.allocation_index, spec=json.loads(resource.spec_json))
    return tensor


def _adapt_outputs(resources, requests, names):
    """Materialize one admitted batch on the existing compute worker.

    Resources are already allocated by the native Future. This phase creates
    tensor views only; it performs no MM IO and introduces no resource owner.
    """
    result = []
    resource = tensor = None
    try:
        for resource, request, name in zip(resources, requests, names, strict=True):
            tensor = _adapt_output(resource, request, name)
            tensor.__cache_hit__ = False
            result.append(tensor)
        return result
    except BaseException:
        # An exception traceback must not retain successfully adapted siblings.
        result.clear()
        raise
    finally:
        resource = tensor = resources = None


def create_output_tensors(memory_manager, outputs):
    """Submit the already-available framework batch to the native provider."""
    specs = list(outputs)
    if not specs:
        return []
    tensors = list(memory_manager.create_outputs(specs))
    if len(tensors) != len(specs) or any(tensor is None for tensor in tensors):
        raise RuntimeError("native output batch returned incomplete tensor coverage")
    return tensors

def synchronize_output_tensors_for_publication(outputs):
    """Complete producer streams; native publication still records its fence.

    Callers join auxiliary streams into the current producer stream before
    returning. Do not synchronize unrelated work on the entire CUDA device.
    """
    from omni_flow.data_flow.client.types import TensorReplicaSet
    devices = set()
    for output in outputs:
        for tensor in output.replicas if isinstance(output, TensorReplicaSet) else (output,):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("published outputs require tensors or TensorReplicaSet")
            if tensor.device.type != "cpu":
                devices.add(tensor.device)
    for device in sorted(devices, key=str):
        torch.get_device_module(device).current_stream(device).synchronize()


def copy_output_tensors_for_publication(outputs, sources):
    """Copy into granted buffers and drain producer streams; performs no MM IO.

    Run this compute phase on the owning business context, then await native
    publication separately. Never release either buffer before this returns.
    """
    outputs, sources = list(outputs), list(sources)
    if len(outputs) != len(sources):
        raise ValueError("output/source tensor counts differ")
    for target, source in zip(outputs, sources):
        if tuple(target.shape) != tuple(source.shape):
            raise ValueError("output/source tensor shapes differ")
    for target, source in zip(outputs, sources):
        target.copy_(source.to(device=target.device))
    synchronize_output_tensors_for_publication(outputs)


@lru_cache(maxsize=1)
def _inline_e4m3fn_overflow():
    """Declare this numeric library's conversion contract once at startup."""
    if not hasattr(torch, "float8_e4m3fn"):
        return "non_finite"
    codes = torch.tensor([465., -465.], dtype=torch.float8_e4m3fn,
                         device="cpu").view(torch.uint8).tolist()
    if codes == [126, 254]:
        return "saturate_finite"
    if codes == [127, 255]:
        return "non_finite"
    raise RuntimeError(f"unsupported E4M3FN scalar overflow contract: {codes}")


class DataFlowV2Resources:
    def __init__(self, client, pools: dict, *, model: str, revision: str,
                 request_resolver: Callable | None = None):
        self._resource_client = client
        self._resource_pools = {_device(d): value for d, value in pools.items()}
        self._resources = client.resources(json.dumps(dict(
            model=model, revision=revision, devices=self._resource_pools,
            inline_e4m3fn_overflow=_inline_e4m3fn_overflow())))
        from .tmp import _input_views, _inline_input_tensor
        from .types import AllocationInfo
        from .forward._accelerator import current_device_ordinal
        default_accel_ordinal = None
        if any(d.startswith("cuda:") for d in self._resource_pools):
            default_accel_ordinal = current_device_ordinal("cuda")
        elif any(d.startswith("npu:") for d in self._resource_pools):
            npu_mod = getattr(torch, "npu", None)
            if npu_mod is not None and callable(getattr(npu_mod, "current_device", None)):
                default_accel_ordinal = int(npu_mod.current_device())
            else:
                first_npu = next(d for d in self._resource_pools if d.startswith("npu:"))
                default_accel_ordinal = int(first_npu.split(":", 1)[1])
        self._native_input_projection = self._resources.bind_input_projection(
            AllocationInfo, _input_views, _inline_input_tensor,
            next(iter(self._resource_pools), "cpu"),
            default_accel_ordinal)
        self._resource_request_resolver = request_resolver
        from .forward._accelerator import resolve_native_stream_binding
        self._cleanup_stream_binding = None
        self._native_cuda_streams = None
        stream_library, stream_devices = resolve_native_stream_binding(
            self._resource_pools, default_accel_ordinal
        )
        if stream_library is not None and stream_devices:
            import omni_flow_data_flow_v2_native as native
            self._cleanup_stream_binding = (stream_library, stream_devices)
            self._native_cuda_streams = client.cuda_streams(stream_devices)
            if self._native_cuda_streams is None:
                self._native_cuda_streams = client.bind_cuda_streams(
                    native.NativeCudaStreams(stream_library, stream_devices))

    def _resource_request(self, req_id, session_id=None):
        if self._resource_request_resolver is not None:
            return self._resource_request_resolver(req_id, session_id)
        if type(req_id) is not int or req_id <= 0 or session_id is not None:
            raise ValueError("provide the facade's canonical request resolver for external IDs")
        return req_id

    def _stream(self, device):
        device = _device(device)
        from .forward._accelerator import current_stream_handle, is_accelerator_device
        if is_accelerator_device(device) and self._native_cuda_streams is not None:
            return self._native_cuda_streams.current(int(device.split(":")[1]))
        if is_accelerator_device(device):
            return current_stream_handle(device)
        return None

    def _streams(self):
        return json.dumps(self._native_cuda_streams.capture() if self._native_cuda_streams is not None else {})

    def acquire_device_load_lock(self, device, owner_id, poll_interval=0.5,
                                 poll_timeout=1800.0):
        # Retry scheduling is native, not a Python polling loop.
        self._resources.acquire_device_load_lock(_device(device), owner_id, poll_timeout)

    def release_device_load_lock(self, device, owner_id):
        self._resources.release_device_load_lock(_device(device), owner_id)

    def alloc_shared_weight(self, name, shape, dtype, device,
                            http_timeout=120.0, poll_interval=None, poll_timeout=None):
        resource, should_load = self._resources.alloc_shared_weight(
            name, json.dumps(_spec(shape, dtype)), _device(device))
        return _tensor(resource), should_load

    def mark_shared_weight_loaded(self, name, device):
        self._resources.mark_shared_weight_loaded(name, _device(device), self._stream(device))

    def get_shared_weight(self, name, device):
        resource = self._resources.get_shared_weight(name, _device(device))
        return None if resource is None else _tensor(resource)

    def reconcile_shared_weights(self, scope_prefix, device, keep_prefix=None, keep_names=None):
        if keep_names is not None:
            return self._resources.reconcile_shared_weights(
                scope_prefix, _device(device), keep_prefix, list(keep_names)
            )
        return self._resources.reconcile_shared_weights(
            scope_prefix, _device(device), keep_prefix
        )

    async def acquire_device_load_lock_async(self, device, owner_id, poll_timeout=1800.0):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        await call_native(self._resources.acquire_device_load_lock_async,
                          native.NativeCompletionPort, device=_device(device),
                          owner_id=owner_id, timeout=poll_timeout)

    async def release_device_load_lock_async(self, device, owner_id):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        await call_native(self._resources.release_device_load_lock_async,
                          native.NativeCompletionPort, device=_device(device), owner_id=owner_id)

    async def alloc_shared_weight_async(self, name, shape, dtype, device):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        resource, should_load = await call_native(
            self._resources.alloc_shared_weight_async, native.NativeCompletionPort,
            name=name, spec_json=json.dumps(_spec(shape, dtype)), device_name=_device(device))
        return _tensor(resource), should_load

    async def mark_shared_weight_loaded_async(self, name, device):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        await call_native(self._resources.mark_shared_weight_loaded_async,
                          native.NativeCompletionPort, name=name,
                          device_name=_device(device), stream=self._stream(device))



    def create_serving_request(self, declaration):
        """One-time engine registration; its scope belongs to NativeResources."""
        return self._resources.create_serving_request(json.dumps(declaration))

    async def create_serving_request_async(self, declaration):
        import omni_flow_data_flow_v2_native as native
        return await call_native(self._resources.create_serving_request_async,
            native.NativeCompletionPort, declaration_json=json.dumps(declaration))


    def has_local_tmp_pool(self, device):
        # Query only configured pools. An unsupported source backend may still
        # publish through CPU; do not reject it before native auto selection.
        if isinstance(device, str):
            prefix = device.split(":", 1)[0].strip().lower()
            if prefix not in ("cpu", "cuda", "npu"):
                return bool(self._resource_pools.get(device, {}).get("tmp"))
        try:
            key = _device(device)
        except (RuntimeError, ValueError):
            key = str(device)
        return bool(self._resource_pools.get(key, {}).get("tmp"))

    def create_output(self, param_name, req_id, shape, dtype, device,
                      session_id=None, cache_key=None, query_only=False):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._create_output_steps(param_name, req_id, shape, dtype, device, session_id, cache_key, query_only))

    async def create_output_async(self, param_name, req_id, shape, dtype, device,
                      session_id=None, cache_key=None, query_only=False):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._create_output_steps(param_name, req_id, shape, dtype, device, session_id, cache_key, query_only), native)

    def _create_output_steps(self, param_name, req_id, shape, dtype, device,
                      session_id=None, cache_key=None, query_only=False):
        from omni_flow.data_flow.client.types import TensorReplicaSet, ACCELERATOR_REPLICAS_DEVICE
        from omni_flow.utils.native_runtime.calls import native_call, business_call, adapter_call
        if device == ACCELERATOR_REPLICAS_DEVICE or isinstance(device, (list, tuple)):
            if cache_key is not None or query_only:
                raise ValueError("replicated outputs do not support implicit cache selection")
            devices = [d for d in self._resource_pools if d.startswith(("cuda:", "npu:"))] if device == ACCELERATOR_REPLICAS_DEVICE else list(device)
            devices = list(dict.fromkeys(_device(d) for d in devices))
            if not devices:
                raise ValueError("replicated output needs at least one owned device")
            return TensorReplicaSet(tuple((yield adapter_call(self, "create_outputs", [dict(param_name=f"{param_name}@{d}", req_id=req_id, shape=shape, dtype=dtype,
                      device=d, session_id=session_id) for d in devices]))),
                f"v2-replicas-{self._resource_client.owner}-{self._resource_client.next_id()}")
        if query_only and cache_key is None:
            raise ValueError("query_only requires a cache_key")
        if cache_key is not None:
            request = self._resource_request(req_id, session_id)
            spec = None if shape is None or dtype is None else json.dumps(_spec(shape, dtype))
            resource, hit_json = yield native_call(self._resources, "query_output", request=request,
                name=param_name, key=cache_key, device_name=_device(device), spec_json=spec)
            hit = json.loads(hit_json)
            if resource is not None:
                tensor = yield business_call(_adapt_output, resource, request, param_name)
                tensor.__cache_hit__ = True
                return tensor, SimpleNamespace(cache_hit=True, aux=hit.get("aux"),
                                                binding=hit.get("binding"))
            if query_only:
                return None, None
        tensor = (yield adapter_call(self, "create_outputs", [dict(param_name=param_name, req_id=req_id, shape=shape, dtype=dtype,
                  device=device, session_id=session_id)]))[0]
        return (tensor, SimpleNamespace(cache_hit=False, aux=None, binding=None)) if cache_key is not None else tensor

    def create_outputs(self, outputs):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._create_outputs_steps(outputs))

    async def create_outputs_async(self, outputs):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._create_outputs_steps(outputs), native)

    def _create_outputs_steps(self, outputs):
        from omni_flow.utils.native_runtime.calls import native_call, business_call
        if not outputs:
            raise ValueError("outputs must be nonempty")
        # Capture only Python-specific dtype/device and local request bindings.
        # Rust validates and groups the entire batch before any allocation IO.
        captured = [dict(request=self._resource_request(item["req_id"], item.get("session_id")),
                         name=item["param_name"], spec=_spec(item["shape"], item["dtype"]),
                         device=_device(item["device"]), participants=item.get("participants", 1),
                         producer_ranks=item.get("producer_ranks")) for item in outputs]
        resources = yield native_call(self._resources, "create_output_batch",
                                      outputs_json=json.dumps(captured))
        return (yield business_call(_adapt_outputs, resources,
                    [item["request"] for item in captured], [item["name"] for item in captured]))

    def finish_output(self, param_name, req_id, device, session_id=None):
        self._resources.finish_output(self._resource_request(req_id, session_id),
                                      param_name, self._stream(device))

    async def finish_output_async(self, param_name, req_id, device, session_id=None):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        return await call_native(self._resources.finish_output_async, native.NativeCompletionPort,
            request=self._resource_request(req_id, session_id), name=param_name,
            stream=self._stream(device))

    def publish_output(self, param_name, req_id, device, cache_key, session_id=None, aux=None):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._publish_output_steps(param_name, req_id, cache_key,
            session_id, aux, self._stream(device), device))

    async def publish_output_async(self, param_name, req_id, device, cache_key, session_id=None, aux=None):
        from omni_flow.utils.native_runtime.calls import run_async
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._publish_output_steps(param_name, req_id, cache_key,
            session_id, aux, self._stream(device), device), native)

    def _publish_output_steps(self, param_name, req_id, cache_key, session_id, aux, stream, device):
        from omni_flow.utils.native_runtime.calls import native_call, adapter_call
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        request = self._resource_request(req_id, session_id)
        if (is_default_hook(self.finish_output, DataFlowV2Resources.finish_output)
                and is_default_hook(self.finish_output_async, DataFlowV2Resources.finish_output_async)):
            yield native_call(self._resources, "finish_output", request=request, name=param_name, stream=stream)
        else:
            yield adapter_call(self, "finish_output", param_name, req_id, device, session_id)
        yield native_call(self._resources, "publish_output", request=request,
            name=param_name, key=cache_key, aux_json=json.dumps(aux))
        return True

    def get_output(self, param_name, req_id, device, session_id=None):
        request = self._resource_request(req_id, session_id)
        return _adapt_output(self._resources.get_output(request, param_name, _device(device)),
                             request, param_name)

    def describe_output(self, param_name, req_id, session_id=None):
        return json.loads(self._resources.describe_output(
            self._resource_request(req_id, session_id), param_name))

    def transfer_outputs(self, req_id, targets, *, moving=False, session_id=None):
        """Targets contain canonical owner/request and (source, destination) names."""
        return json.loads(self._resources.transfer_outputs(
            self._resource_request(req_id, session_id), json.dumps(targets), moving))

    def copy_outputs(self, req_id, source_owner, source_request, names, device,
                     session_id=None):
        """One physical batch from trusted local MM bindings into this request."""
        return json.loads(self._resources.copy_outputs(
            self._resource_request(req_id, session_id), json.dumps(source_owner),
            source_request, json.dumps(names), _device(device)))

    def release_tmp_cache(self, req_id, session_id=None):
        from omni_flow.utils.native_runtime.calls import run
        return run(self._release_tmp_steps(req_id, session_id))

    async def release_tmp_cache_async(self, req_id, session_id=None):
        import omni_flow_data_flow_v2_native as native
        from omni_flow.utils.native_runtime.calls import run_async
        return await run_async(self._release_tmp_steps(req_id, session_id), native)

    def _release_tmp_steps(self, req_id, session_id):
        from omni_flow.utils.native_runtime.calls import native_call
        request = (self._resource_client.cleanup_request_id(str(req_id), session_id)
                   if self._resource_request_resolver is not None
                   else self._resource_request(req_id, session_id))
        if request is not None:
            # Capture the caller's actual CUDA streams before native IO starts.
            yield native_call(self._resources, 'release_tmp', request=request,
                              streams_json=self._streams())

    def close_resources(self):
        return self._resources.close(streams_json=self._streams())

    async def close_resources_async(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        return await call_native(self._resources.close_async, native.NativeCompletionPort,
                                 streams_json=self._streams())
