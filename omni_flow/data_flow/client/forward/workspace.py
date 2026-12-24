"""Numerical parameter adapters for original native request workspaces.

Packing, admission, transport, fences and retirement are native. Callers bind
an existing numerical executor explicitly; this module creates no worker/session.
"""
import torch

from omni_flow.data_flow.client.resources import _device, _spec
from omni_flow.utils.native_runtime.asyncio import call_native


class PreparedForwardWorkspace:
    __slots__ = ("_native",)

    def __init__(self, native_workspace):
        self._native = native_workspace

    @classmethod
    async def create_async(cls, context, consumer_devices, input_bytes, output_bytes,
                           output_consumer, *, executor, serving_request=None,
                           serving_epoch=None, forward_layouts=None, slot_bindings=None):
        import omni_flow_data_flow_v2_native as native
        manager, request = context
        owner = await call_native(native.prepare_forward_workspace_async,
            native.NativeCompletionPort, resources=manager._resources,
            request=request, devices=[_device(device) for device in consumer_devices],
            input_bytes=input_bytes, output_bytes=output_bytes,
            output_rank=output_consumer, executor=executor,
            streams=manager._native_cuda_streams,
            serving_request=serving_request, serving_epoch=serving_epoch,
            forward_layouts=forward_layouts, slot_bindings=slot_bindings)
        return cls(owner)

    @property
    def owners(self):
        # SDK inspection only. Default execution never reconstructs a resource
        # plan from these handles; Rust uses the original Workspace directly.
        owners = self._native.owners
        result = {owner.device: owner for owner in owners}
        if len(result) != len(owners):
            raise ValueError("composite workspace has multiple original owners per device")
        return result

    @property
    def devices(self):
        return tuple(self._native.devices)

    @property
    def output_device(self):
        return self._native.output_device

    @property
    def input_bytes(self):
        return self._native.input_bytes

    @property
    def output_bytes(self):
        return self._native.output_bytes

    @property
    def peer_caps(self):
        return self._native.peer_capabilities

    @property
    def input_caps(self):
        return self._native.input_capabilities

    @property
    def output_cap(self):
        return self._native.output_capability

    @property
    def forward_layouts(self):
        return self._native.forward_layouts

    @property
    def slot_bindings(self):
        return self._native.slot_bindings

    async def pack_async(self, values, output_shape, output_dtype):
        import omni_flow_data_flow_v2_native as native
        return await call_native(self._native.pack_async, native.NativeCompletionPort,
            values=values, output_spec=None if output_shape is None else
            _spec(output_shape, output_dtype))

    async def result_async(self, output_shape, output_dtype, device):
        import omni_flow_data_flow_v2_native as native
        if _device(device) != self.output_device:
            raise ValueError("prepared output must use its declared physical device")
        return await call_native(self._native.result_async, native.NativeCompletionPort,
            output_spec=_spec(output_shape, output_dtype))

    async def close_async(self):
        await self.close_many_async((self,))

    @staticmethod
    async def close_many_async(workspaces):
        import omni_flow_data_flow_v2_native as native
        await call_native(native.NativeForwardWorkspace.close_many_async,
            native.NativeCompletionPort,
            workspaces=[workspace._native for workspace in workspaces])


class CompositeForwardWorkspace(PreparedForwardWorkspace):
    """Borrow original request arenas through the native immutable projection."""
    __slots__ = ()

    def __init__(self, workspaces, slot_bindings):
        import omni_flow_data_flow_v2_native as native
        super().__init__(native.NativeForwardWorkspace.composite(
            [workspace._native for workspace in workspaces], slot_bindings))


def dense_layout_capacity(layout):
    """Startup numerical layout bound; no MM allocation or resource identity."""
    import math
    total = 0
    for shape, dtype in layout:
        if any(int(dimension) < 0 for dimension in shape):
            raise ValueError("workspace shape must be known before execution")
        size = math.prod(map(int, shape)) * torch.empty((), dtype=dtype).element_size()
        total += (size + 255) // 256 * 256
    return max(1, total)
