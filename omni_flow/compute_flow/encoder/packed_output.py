"""Pack compatible tensor results into native batch-owned output storage.

Only tensor layout and copies live here. The existing Rust batch owner publishes
and hands independent leases to members before retiring the producer request.
"""
from collections import defaultdict

import torch

from omni_flow.compute_flow.encoder.output import publication_device
from omni_flow.compute_flow.utils.device import get_device_backend
from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.data_flow.client.resources import synchronize_output_tensors_for_publication
from omni_flow.utils.native_runtime.calls import adapter_call


@resource_program
def pack_output_frames(memory_manager, batch_request, frames):
    # Shallow frames preserve inline values and existing resource descriptors.
    # The native handoff still validates/publishes them under the graph protocol.
    output = [dict(frame) for frame in frames]
    groups = defaultdict(list)
    for member, frame in enumerate(frames):
        for name, tensor in frame.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            device = publication_device(memory_manager, tensor)
            groups[(device, tensor.dtype)].append((member, name, tensor))
    if not groups:
        return output
    specs = [dict(param_name=f"packed-output-{index}", req_id=batch_request,
                  shape=(sum(tensor.numel() for _, _, tensor in items),),
                  dtype=dtype, device=device)
             for index, ((device, dtype), items) in enumerate(groups.items())]
    storage = yield adapter_call(memory_manager, "create_outputs", specs)
    if len(storage) != len(groups):
        raise RuntimeError("packed output allocation count mismatch")
    # Retain every source and destination until even a partially submitted
    # copy has physically completed. Failure must not release an in-flight DMA.
    async_source_devices = set()
    try:
        with torch.no_grad():
            for packed, items in zip(storage, groups.values(), strict=True):
                sources = [tensor.reshape(-1) for _, _, tensor in items]
                if all(value.device == packed.device for value in sources):
                    torch.cat(sources, out=packed)
                elif (
                    packed.device.type == "cpu"
                    and len(sources) > 1
                    and sources[0].device.type != "cpu"
                    and all(value.device == sources[0].device for value in sources)
                ):
                    # Coalesce multiple accelerator tensors on-device so only one
                    # device-to-host transfer crosses PCIe/HCCS instead of N
                    # blocking per-tensor copies.
                    staged = torch.cat(sources)
                    packed.copy_(staged, non_blocking=True)
                    async_source_devices.add(sources[0].device)
                else:
                    offset = 0
                    for source in sources:
                        if packed.device.type == "cpu" and source.device.type != "cpu":
                            packed[offset:offset + source.numel()].copy_(
                                source, non_blocking=True
                            )
                            async_source_devices.add(source.device)
                        else:
                            packed[offset:offset + source.numel()].copy_(source)
                        offset += source.numel()
                offset = 0
                for member, name, tensor in items:
                    view = packed[offset:offset + tensor.numel()].view(tensor.shape)
                    binding = packed.__data_flow_v2_output_binding__
                    if tensor.numel() == 0:
                        # PyTorch reports data_ptr()==0 for empty slices. Keep
                        # their checked logical offset without pointer underflow.
                        request, physical_name, _, native_offset = binding
                        binding = (request, physical_name, 0, native_offset + offset * packed.element_size())
                    view.__data_flow_v2_output_binding__ = binding
                    output[member][name] = view
                    offset += tensor.numel()
    finally:
        synchronize_output_tensors_for_publication(storage)
        for source_device in async_source_devices:
            get_device_backend(source_device).synchronize_current_stream(source_device)
    return output


pack_output_frames_async = pack_output_frames.asynchronous
