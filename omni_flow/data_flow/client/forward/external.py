"""Request-owned native Tmp transport for external framework forwards.

Only framework copies and tensor/container adaptation live here. Every buffer,
reader and writer is an original MM job in the caller's canonical scope.
"""
from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
from types import MappingProxyType
import gc
import json
import logging
import traceback

import torch
from ._accelerator import (
    current_stream,
    current_stream_handle,
    is_accelerator_device,
    stream_context,
    stream_handle,
)

from omni_flow.utils.native_runtime.calls import native_call, business_call, run, run_async

from omni_flow.data_flow.client.resources import _device, _spec, _FROM_NATIVE

_ACTIVE = ContextVar("native_forward_tensor_access", default=None)
CONSUMERS = "__native_consumers__"
def grant_tensor(grant, index, spec):
    wire_spec = dict(spec)
    if spec["dtype"] in ("float8_e4m3fn", "float8_e5m2"):
        wire_spec["dtype"] = "u8"
    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(index, json.dumps(wire_spec)))
    dtype = _FROM_NATIVE[spec["dtype"]]
    return tensor if tensor.dtype == dtype else tensor.view(dtype)


def _wire(bundle, index):
    return {"native_tmp": {"capability": bundle["capability"], "index": index,
                          "spec": bundle["specs"][index], "read_only": bundle["read_only"]},
            "shape": bundle["specs"][index]["shape"], "device": bundle["device"]}


def select_consumer(meta, consumer_index):
    if not isinstance(meta, dict):
        raise TypeError("external tensor requires native Tmp metadata")
    if CONSUMERS not in meta:
        return meta
    items = meta[CONSUMERS]
    if type(consumer_index) is not int or not 0 <= consumer_index < len(items):
        raise ValueError("native consumer index outside collective topology")
    return items[consumer_index]


def resolve_tensor(meta, *, consumer_index=0):
    session = _ACTIVE.get()
    if session is None:
        raise RuntimeError("native tensor resolution requires an active endpoint")
    return session.resolve(select_consumer(meta, consumer_index))


def resolve_values(value, *, consumer_index=0):
    if isinstance(value, dict):
        if "native_tmp" in value or "native_composite" in value or CONSUMERS in value:
            return resolve_tensor(value, consumer_index=consumer_index)
        return {key: resolve_values(item, consumer_index=consumer_index) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_values(item, consumer_index=consumer_index) for item in value]
    if isinstance(value, tuple):
        return tuple(resolve_values(item, consumer_index=consumer_index) for item in value)
    return value


class NativeTensorSession:
    def __init__(self, client, device, *, prepared_only=False):
        import omni_flow_data_flow_v2_native as native
        self.prepared_only = prepared_only
        self.client, self.device = client, torch.device(_device(device))
        self.index = native.NativeTensorIndex()
        self.output_segments = []

    @property
    def grants(self):
        """Diagnostic snapshot; the native index owns the original grants."""
        return MappingProxyType(self.index.grants)

    def _grant(self, meta):
        descriptor = meta["native_tmp"]
        if self.prepared_only and not descriptor.get("prepared", False):
            raise ValueError("this endpoint requires request-prepared tensor grants")
        capability = descriptor["capability"]
        key = self._key(capability)
        stream = current_stream_handle(self.device, default=0)
        grant = self.index.resolve(self.client, key, descriptor.get("prepared", False),
            self.device.index or 0, self.device.type == "cpu", stream, descriptor["read_only"])
        return grant, key

    @staticmethod
    def _key(capability):
        return json.dumps(capability)

    def prepare_steps(self, values, *, consumer_index=0):
        """Acquire IO grants before entering the synchronous numerical region.

        Prepared claims are local registry operations bound to the compute
        stream and are deliberately deferred until resolve(). No IO fallback
        is allowed in a prepared-only session.
        """
        yield native_call(self.index, "prepare", client=self.client, values=values,
            consumer_index=consumer_index, prepared_only=self.prepared_only,
            ordinal=self.device.index or 0, host=self.device.type == "cpu")

    @contextmanager
    def activate(self):
        """Scope resolution to a synchronous compute call, never across await."""
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def finish_steps(self, *, primary=None, native_completion_scope=None):
        """Join the original Rust completion through the shared adapter ABI."""
        return (yield native_call(self.finish(primary=primary, native_completion_scope=native_completion_scope), "wait"))

    def resolve(self, meta):
        if "native_composite" in meta:
            descriptor = meta["native_composite"]
            dtype = _FROM_NATIVE[descriptor["dtype"]]
            parts = [self.resolve(part) for part in descriptor["segments"]]
            try:
                if descriptor["write_only"]:
                    result = torch.empty(descriptor["shape"], dtype=dtype, device=self.device)
                    if sum(part.numel() for part in parts) != result.numel() * result.element_size():
                        raise ValueError("composite output byte coverage differs from declared shape")
                    self.output_segments.append((result, descriptor["segments"]))
                    return result
                data = torch.cat(parts) if parts else torch.empty(0, dtype=torch.uint8, device=self.device)
                return data.view(dtype).reshape(descriptor["shape"])
            finally:
                parts.clear()
        descriptor = meta["native_tmp"]
        grant, _key = self._grant(meta)
        return grant_tensor(grant, descriptor["index"], descriptor["spec"])

    def prepared_compute(self, meta):
        if "native_composite" in meta:
            parts = meta["native_composite"]["segments"]
            if not parts:
                raise ValueError("prepared compute requires a nonempty workspace anchor")
            meta = parts[0]
        if not meta["native_tmp"].get("prepared", False):
            raise ValueError("prepared compute layout requires a workspace grant")
        _grant, key = self._grant(meta)
        return self.index.compute_payload(key)

    def _flush_outputs(self):
        """Scatter computed tensors to the original request arenas before fencing."""
        try:
            for result, segments in self.output_segments:
                source = result.reshape(-1).view(torch.uint8)
                offset = 0
                for segment in segments:
                    target = self.resolve(segment)
                    try:
                        count = target.numel()
                        target.copy_(source[offset:offset + count])
                        offset += count
                    finally:
                        del target
        finally:
            self.output_segments.clear()

    def finish(self, *, value=None, primary=None, native_completion_scope=None):
        """Flush compute outputs and submit original owners without waiting."""
        import omni_flow_data_flow_v2_native as native
        if native_completion_scope is None:
            native_completion_scope = native.NativeEndpointScope()
        flush_error = None
        try:
            self._flush_outputs()
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            flush_error = error
        stream = current_stream_handle(self.device)
        return native.submit_indexed_endpoint_completion(index=self.index,
            scope=native_completion_scope,
            stream=stream, value=value, primary=primary, flush_error=flush_error)


def native_tensor_endpoint(function=None, *, resolve_context, prepared_only=False):
    """Fence imported tensors after the actual endpoint frame has unwound."""
    if function is None:
        from functools import partial
        return partial(native_tensor_endpoint, resolve_context=resolve_context, prepared_only=prepared_only)
    @wraps(function)
    def wrapped(cls, *args, native_tensor_session=None, **kwargs):
        import omni_flow_data_flow_v2_native as native
        client, device = resolve_context(cls)
        session = native_tensor_session
        if session is None:
            session = NativeTensorSession(client, device, prepared_only=prepared_only)
        elif (session.client is not client or session.device != torch.device(_device(device))
              or session.prepared_only != prepared_only):
            raise ValueError("tensor session differs from endpoint context")
        scope = native.NativeEndpointScope()
        token = _ACTIVE.set(session)
        primary = None
        value = None
        try:
            try:
                value = function(cls, *args, native_completion_scope=scope, **kwargs)
            except BaseException as error:
                primary = error
                logging.getLogger(__name__).exception("Native tensor endpoint failed")
                # Preserve the traceback/exception, but not dead frame locals
                # retaining DLPack views after an enqueued failed forward.
                traceback.clear_frames(error.__traceback__)
        finally:
            _ACTIVE.reset(token)
            # Refcounted tensor views normally disappear when the endpoint
            # frame unwinds. Only scan Python cycles if an actual native
            # DLPack owner is still retained. Native close/record_completion
            # independently rechecks live views and joins the real IO fence.
            if session.index.live_views:
                gc.collect()
        return session.finish(value=value, primary=primary, native_completion_scope=scope)
    wrapped._sglang_native_completion_version = 1
    return wrapped


class NativeForwardPacket:
    @classmethod
    async def create_async(cls, context, values, consumer_devices, output_shape=None, output_dtype=None, output_device=None,
                           *, serving_request=None, serving_epoch=None):
        import omni_flow_data_flow_v2_native as native
        packet = cls.__new__(cls)
        if (serving_request is None) != (serving_epoch is None):
            raise ValueError('serving request and epoch must be supplied together')
        packet._serving = ({} if serving_request is None else
                           dict(serving_request=serving_request, serving_epoch=serving_epoch))
        packet._input_streams = {}
        def capture(value):
            if isinstance(value, torch.Tensor) and is_accelerator_device(value.device):
                packet._input_streams[str(value.device)] = current_stream(value.device)
            elif isinstance(value, dict):
                for item in value.values(): capture(item)
            elif isinstance(value, (list, tuple)):
                for item in value: capture(item)
        capture(values)
        for device in consumer_devices:
            if device is not None and is_accelerator_device(_device(device)):
                packet._input_streams[_device(device)] = current_stream(device)
        try:
            await run_async(packet._initialize_steps(context, values, consumer_devices,
                output_shape, output_dtype, output_device), native)
            return packet
        except BaseException as error:
            if hasattr(packet, "bundles"):
                try:
                    await packet.close_async()
                except BaseException as cleanup:
                    error.add_note(f"native packet cancellation cleanup failed: {cleanup}")
            raise
        finally:
            packet = context = values = None

    def _initialize_steps(self, context, values, consumer_devices, output_shape=None, output_dtype=None, output_device=None):
        if context is None:
            raise RuntimeError("external forward requires the original native request context")
        self.manager, self.request = context
        self.native = self.manager._resources
        self.client = self.manager._native_client
        self.bundles, self.readers = [], []
        if not consumer_devices:
            raise ValueError("external forward requires explicit consumer devices")
        leaves = []

        def collect(value):
            if isinstance(value, torch.Tensor):
                index = len(leaves)
                leaves.append(value)
                return ("native_leaf", index)
            if isinstance(value, dict):
                return {key: collect(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [collect(item) for item in value]
            return value

        template = collect(values)
        specs = [dict(_spec(tensor.shape, tensor.dtype), strides=list(tensor.stride())) for tensor in leaves]
        per_consumer = [[None] * len(leaves) for _ in consumer_devices]
        groups = {}
        for consumer_index, device in enumerate(consumer_devices):
            targets = {}
            for index, tensor in enumerate(leaves):
                target = _device(tensor.device if device is None else device)
                targets.setdefault(target, []).append(index)
            for target, indices in targets.items():
                groups.setdefault((target, tuple(indices)), []).append(consumer_index)
        try:
            reader_sources, reader_destinations = [], []
            for (target, indices), consumers in groups.items():
                selected_specs = [specs[index] for index in indices]
                tensors = [leaves[index] for index in indices]
                handles = [getattr(tensor, "__data_flow_v2_resource__", None) for tensor in tensors]
                reused = None
                if all(handle is not None for handle in handles) and not any(
                    tensor.is_neg() or tensor.is_conj() for tensor in tensors
                ):
                    stream = getattr(self, "_input_streams", {}).get(target)
                    if stream is None and is_accelerator_device(target):
                        stream = current_stream(target)
                    reused = yield native_call(self.native, "borrow_prepared_input_readers",
                        request=self.request,
                        inputs=[(handle, tensor.data_ptr(), json.dumps(spec))
                                for handle, tensor, spec in zip(handles, tensors, selected_specs, strict=True)],
                        device_name=target, consumers=len(consumers),
                        stream=stream_handle(stream), **self._serving)
                if reused is not None:
                    readers = json.loads(reused)
                    self.readers.extend(readers)
                    for consumer_index, reader in zip(consumers, readers, strict=True):
                        for local_index, leaf_index in enumerate(indices):
                            per_consumer[consumer_index][leaf_index] = _wire(reader, local_index)
                    continue
                bundle = json.loads((yield native_call(self.native, "prepare_external_outputs", request=self.request,
                    names=[f"forward-input-{index}" for index in indices],
                    specs_json=json.dumps(selected_specs), device_name=target, **self._serving)))
                self.bundles.append(bundle)
                grant = yield native_call(self.client, "attach_owned_grant",
                    capability_json=json.dumps(bundle["capability"]),
                    ordinal=torch.device(target).index or 0, host=target == "cpu")
                stream, failure = yield business_call(self._copy_inputs_context, grant, selected_specs,
                    tensors, target, getattr(self, "_input_streams", {}).get(target))
                if stream is None:
                    yield native_call(grant, "close")
                else:
                    yield native_call(grant, "wait_completion")
                if failure is not None:
                    raise failure
                reader_sources.extend([bundle] * len(consumers))
                reader_destinations.extend((consumer_index, indices) for consumer_index in consumers)
            if reader_sources:
                readers = json.loads((yield native_call(self.native,
                    "prepare_external_readers_batch", bundles_json=json.dumps(reader_sources), **self._serving)))
                self.readers.extend(readers)
                for reader, (consumer_index, indices) in zip(readers, reader_destinations, strict=True):
                    for local_index, leaf_index in enumerate(indices):
                        per_consumer[consumer_index][leaf_index] = _wire(reader, local_index)

            def encode(value):
                if isinstance(value, tuple) and value[:1] == ("native_leaf",):
                    return {CONSUMERS: [items[value[1]] for items in per_consumer]}
                if isinstance(value, dict):
                    return {key: encode(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [encode(item) for item in value]
                return value

            self.values = encode(template)
            if output_shape is None:
                if self._serving and not self.readers:
                    raise ValueError('serving forward requires an actual native compute grant')
                self.output = self.output_meta = None
                return
            self.output = json.loads((yield native_call(self.native, "prepare_external_outputs", request=self.request,
                names=["forward-output"], specs_json=json.dumps([_spec(output_shape, output_dtype)]), device_name=_device(output_device), **self._serving)))
            self.bundles.append(self.output)
            self.output_meta = _wire(self.output, 0)
        except BaseException as error:
            logging.getLogger(__name__).error("native external input preparation failed: %s", error)
            traceback.clear_frames(error.__traceback__)
            # A failed imported grant must close its control channel before
            # waiting on MM cleanup. Drop is Unknown, never a completion fence.
            grant = None
            try:
                yield from self._close_steps()
            except BaseException as cleanup:
                error.add_note(f"native input cleanup failed: {cleanup}")
            raise
        finally:
            # Recursive collect owns a closure cycle. Never leave original MM
            # views in that cycle until an unrelated Python GC collection.
            leaves.clear()

    @staticmethod
    def _copy_inputs_context(grant, specs, leaves, device, stream):
        if stream is None:
            return NativeForwardPacket._copy_inputs(grant, specs, leaves, device)
        with stream_context(_device(device), stream):
            return NativeForwardPacket._copy_inputs(grant, specs, leaves, device)

    @staticmethod
    def _copy_inputs(grant, specs, leaves, device):
        failure = None
        try:
            with torch.no_grad():
                for index, source in enumerate(leaves):
                    target = grant_tensor(grant, index, specs[index])
                    try:
                        # copy_ performs cross-device transfer directly into
                        # the existing owned buffer. Keep source alive through
                        # the same completion fence; no intermediate to() is
                        # needed (including strided/broadcast source views).
                        destination, value = target, source
                        try:
                            for axis in reversed(range(target.ndim)):
                                if target.stride(axis) == 0 and target.shape[axis] > 1:
                                    destination = destination.select(axis, 0)
                                    value = value.select(axis, 0)
                            destination.copy_(value)
                        finally:
                            del destination, value
                    finally:
                        del target
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            failure = error
        stream = current_stream_handle(_device(device))
        if stream is not None:
            # Record on the thread that submitted the copies. Default-stream
            # handles may be thread-relative; exporting only the integer to
            # the owner loop does not preserve that execution context.
            grant.record_completion(stream)
        return stream, failure

    def result(self, device):
        return run(self._result_steps(device))

    async def result_async(self, device):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._result_steps(device), native)

    def _result_steps(self, device):
        reader = json.loads((yield native_call(self.native, "prepare_external_readers",
                                             bundle_json=json.dumps(self.output))))
        self.readers.append(reader)
        source_device = torch.device(_device(self.output["device"]))
        grant = yield native_call(self.client, "attach_owned_grant",
            capability_json=json.dumps(reader["capability"]),
            ordinal=source_device.index or 0, host=source_device.type == "cpu", read_only=True)
        result, stream, failure = yield business_call(self._copy_result, grant, reader, device)
        if stream is None:
            yield native_call(grant, "close")
        else:
            yield native_call(grant, "wait_completion")
        if failure is not None:
            raise failure
        return result

    @staticmethod
    def _copy_result(grant, reader, device):
        result = failure = None
        source_device = torch.device(_device(reader["device"]))
        try:
            view = grant_tensor(grant, 0, reader["specs"][0])
            try:
                # copy=True preserves an independent result on the same
                # device and transfers directly when the target differs.
                result = view.to(device=device, copy=True)
            finally:
                del view
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            failure = error
        stream = current_stream_handle(source_device)
        if stream is not None:
            grant.record_completion(stream)
        return result, stream, failure

    def close(self):
        return run(self._close_steps())

    async def close_async(self):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._close_steps(), native)

    def _close_steps(self):
        failures = yield native_call(self.native, "release_external_outputs_batch",
            bundles_json=json.dumps([*self.readers, *self.bundles]))
        if failures:
            raise BaseExceptionGroup("external tensor access did not drain", failures)
        self.readers.clear()
        self.bundles.clear()
