"""Accelerator-agnostic PyTorch stream helpers shared by CUDA and Ascend NPU."""
from contextlib import nullcontext
from pathlib import Path
import torch

_ACCELERATOR_TYPES = ("cuda", "npu")


def is_accelerator_device(device) -> bool:
    if isinstance(device, str):
        prefix = device.split(":", 1)[0].strip().lower()
        return prefix in _ACCELERATOR_TYPES
    return getattr(device, "type", None) in _ACCELERATOR_TYPES


def accelerator_kind_wire(device) -> str:
    """Return canonical wire DeviceKind ('cuda' or 'npu') for a target device."""
    if isinstance(device, str):
        prefix = device.split(":", 1)[0].strip().lower()
    else:
        prefix = str(getattr(device, "type", "cuda") or "cuda").lower()
    return prefix if prefix in _ACCELERATOR_TYPES else "cuda"


def resolve_native_stream_binding(resource_pools, default_ordinal: int = 0):
    """Return ``(library_path, ordinals)`` for NativeCudaStreams across backends."""
    by_kind: dict[str, list[int]] = {}
    for device in resource_pools:
        if is_accelerator_device(device) and ":" in str(device):
            kind, raw_ordinal = str(device).split(":", 1)
            by_kind.setdefault(kind.strip().lower(), []).append(int(raw_ordinal))

    if "cuda" in by_kind and torch.version.cuda is not None:
        return str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"), by_kind["cuda"]

    if "npu" in by_kind:
        try:
            import torch_npu
            import omni_flow_data_flow_v2_native as native
        except ImportError:
            return None, []
        candidate = Path(torch_npu.__file__).parent / "lib/libtorch_npu.so"
        if not candidate.is_file():
            return None, []
        library = str(candidate)
        npu_ordinals = by_kind["npu"]
        active: list[int] = []
        for ordinal in npu_ordinals:
            try:
                native.NativeCudaStreams(library, [ordinal]).current(ordinal)
                active.append(ordinal)
            except RuntimeError:
                pass
        if not active and default_ordinal in npu_ordinals:
            active = [default_ordinal]
        return (library, active) if active else (None, [])

    return None, []


def _backend_module(device_type: str):
    if device_type == "cuda":
        return torch.cuda
    if device_type == "npu":
        npu = getattr(torch, "npu", None)
        if npu is None:
            raise RuntimeError("NPU device requires torch_npu runtime")
        return npu
    return None


def current_device_ordinal(device_type: str) -> int:
    backend = _backend_module(device_type)
    if backend is None:
        raise ValueError(f"unsupported accelerator type: {device_type!r}")
    return int(backend.current_device())


def current_stream(device):
    dev = torch.device(device) if isinstance(device, str) else device
    backend = _backend_module(dev.type)
    if backend is None:
        return None
    return backend.current_stream(dev)


def stream_handle(stream):
    if stream is None:
        return None
    if isinstance(stream, int):
        return stream
    handle = getattr(stream, "npu_stream", None)
    if handle is None:
        handle = getattr(stream, "cuda_stream", None)
    if handle is None:
        raise TypeError(f"unsupported accelerator stream object: {type(stream).__name__}")
    return int(handle)


def current_stream_handle(device, *, default=None):
    stream = current_stream(device)
    return default if stream is None else stream_handle(stream)


def stream_context(device, stream):
    if stream is None:
        return nullcontext()
    dev = torch.device(device) if isinstance(device, str) else device
    backend = _backend_module(dev.type)
    if backend is None:
        return nullcontext()
    return backend.stream(stream)
