# SPDX-License-Identifier: Apache-2.0
"""Native MiniMax H3 transformer loading.

The control plane imports this module without importing PyTorch.  PyTorch and
``safetensors`` are resolved only when an admitted execution domain asks for a
resident model.  Parameters are constructed on ``meta`` and replaced shard by
shard, avoiding an additional full-size initialized model or state dict.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time


class H3NativeLoadError(RuntimeError):
    """Raised when native H3 loading cannot prove a complete exact binding."""


@dataclass(frozen=True, slots=True)
class H3NativeLoadStats:
    component_path: str
    device: str
    shard_count: int
    tensor_count: int
    logical_weight_bytes: int
    elapsed_seconds: float
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None

    @property
    def logical_gib_per_second(self) -> float:
        if self.elapsed_seconds == 0:
            return 0.0
        return self.logical_weight_bytes / (1024**3) / self.elapsed_seconds

    def to_dict(self) -> dict[str, object]:
        return {
            "component_path": self.component_path,
            "device": self.device,
            "shard_count": self.shard_count,
            "tensor_count": self.tensor_count,
            "logical_weight_bytes": self.logical_weight_bytes,
            "elapsed_seconds": self.elapsed_seconds,
            "logical_gib_per_second": self.logical_gib_per_second,
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "peak_reserved_bytes": self.peak_reserved_bytes,
        }


def _object(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise H3NativeLoadError(f"cannot read JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise H3NativeLoadError(f"JSON value must be an object: {path}")
    return value


def _native_config(component_path: Path) -> object:
    from .native import H3NativeConfig

    raw = _object(component_path / "config.json")
    if raw.get("_class_name") != "MiniMaxH3Transformer3DModel":
        raise H3NativeLoadError("component is not a MiniMax H3 transformer")
    fields = H3NativeConfig.__dataclass_fields__
    values = {name: raw[name] for name in fields if name in raw}
    if "patch_size" in values:
        value = values["patch_size"]
        if not isinstance(value, list):
            raise H3NativeLoadError("patch_size must be a JSON array")
        values["patch_size"] = tuple(value)
    try:
        return H3NativeConfig(**values)
    except (KeyError, TypeError, ValueError) as exc:
        raise H3NativeLoadError("invalid native H3 transformer config") from exc


def _shards(component_path: Path) -> tuple[Path, ...]:
    index_path = component_path / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        index = _object(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise H3NativeLoadError("safetensors index has no weight_map")
        names: set[str] = set()
        for tensor_name, filename in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise H3NativeLoadError("safetensors index has an invalid tensor name")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise H3NativeLoadError("safetensors index has an unsafe shard name")
            names.add(filename)
        result = tuple(component_path / name for name in sorted(names))
    else:
        result = tuple(sorted(component_path.glob("*.safetensors")))
    if not result or any(not path.is_file() for path in result):
        raise H3NativeLoadError("native H3 transformer shards are incomplete")
    return result


def load_native_h3_transformer(
    component_path: str | Path,
    *,
    device: object,
    tp_context: object | None = None,
    attention_backend: str = "sdpa",
    sequence_parallel: bool = False,
    sequence_parallel_context: object | None = None,
    sequence_parallel_mode: str = "ulysses",
    progress: Callable[[int, int, Path], None] | None = None,
) -> tuple[object, H3NativeLoadStats]:
    """Load one H3 task DiT with exact names and no full-model CPU copy.

    This function intentionally loads only one ``transformer`` component.  The
    FL2VA and Ref2VA DiTs must not be resident together unless admission has
    reserved enough memory for both.
    """

    try:
        import torch
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise H3NativeLoadError("native H3 loading requires torch+safetensors") from exc
    from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext

    from .native import MiniMaxH3NativeTransformer

    path = Path(component_path).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise H3NativeLoadError("component_path must be a directory")
    if progress is not None and not callable(progress):
        raise H3NativeLoadError("progress must be callable")
    config = _native_config(path)
    shards = _shards(path)
    target = torch.device(device)
    if tp_context is None:
        tp_context = TensorParallelContext()
    if not isinstance(tp_context, TensorParallelContext):
        raise H3NativeLoadError("tp_context must be TensorParallelContext")
    from omni_flow.compute_flow.utils.device import DeviceAdapter

    device_adapter = DeviceAdapter(target)
    if device_adapter.is_accelerator:
        device_adapter.activate()
        device_adapter.reset_peak_memory_stats()

    with torch.device("meta"):
        model = MiniMaxH3NativeTransformer(
            config,
            tp_context=tp_context,
            attention_backend=attention_backend,
            sequence_parallel=sequence_parallel,
            sequence_parallel_context=sequence_parallel_context,
            sequence_parallel_mode=sequence_parallel_mode,
        )
    parameters = dict(model.named_parameters())
    expected = set(parameters)
    loaded: set[str] = set()
    logical_bytes = 0
    started = time.perf_counter()
    for shard_index, shard in enumerate(shards):
        if progress is not None:
            progress(shard_index, len(shards), shard)
        with safe_open(shard, framework="pt", device="cpu") as stream:
            for name in stream.keys():
                if name not in expected:
                    raise H3NativeLoadError(f"unexpected checkpoint tensor: {name}")
                if name in loaded:
                    raise H3NativeLoadError(f"duplicate checkpoint tensor: {name}")
                value = stream.get_tensor(name)
                logical_bytes += value.numel() * value.element_size()
                parameter = parameters[name]
                spec = getattr(parameter, "_omni_flow_shard", None)
                local = value
                if tuple(local.shape) != tuple(parameter.shape) and spec is not None:
                    local = spec.extract(local)
                if tuple(local.shape) != tuple(parameter.shape):
                    raise H3NativeLoadError(
                        f"checkpoint tensor shape mismatch for {name}: "
                        f"{tuple(value.shape)} cannot bind {tuple(parameter.shape)}"
                    )
                replacement = torch.nn.Parameter(
                    local.to(target, non_blocking=False), requires_grad=False
                )
                for attribute in (
                    "_omni_flow_shard",
                    "_omni_flow_tp_world_size",
                    "_omni_flow_tp_rank",
                    "output_dim",
                    "input_dim",
                ):
                    if hasattr(parameter, attribute):
                        setattr(replacement, attribute, getattr(parameter, attribute))
                module_path, _, local_name = name.rpartition(".")
                module = model.get_submodule(module_path) if module_path else model
                setattr(module, local_name, replacement)
                loaded.add(name)
    missing = sorted(expected - loaded)
    if missing:
        raise H3NativeLoadError(
            f"checkpoint is missing {len(missing)} tensors; first={missing[0]}"
        )
    if loaded != expected:
        raise H3NativeLoadError("checkpoint tensor set does not match native model")

    # Rotary frequencies are the only non-persistent buffer and therefore have
    # no checkpoint entry to replace the meta allocation.
    model.rope.inv_freq = torch.arange(
        0,
        2 * config.rope_freq_dim,
        2,
        device=target,
        dtype=torch.float32,
    )
    model.rope.inv_freq = 1.0 / (
        config.rope_theta ** (model.rope.inv_freq / (2 * config.rope_freq_dim))
    )
    model.requires_grad_(False)
    model.eval()
    if device_adapter.is_accelerator:
        device_adapter.synchronize()
    elapsed = time.perf_counter() - started
    stats = H3NativeLoadStats(
        str(path),
        str(target),
        len(shards),
        len(loaded),
        logical_bytes,
        elapsed,
        (device_adapter.max_memory_allocated() if device_adapter.is_accelerator else None),
        (device_adapter.max_memory_reserved() if device_adapter.is_accelerator else None),
    )
    return model, stats


def load_managed_h3_transformer(
    component_path: str | Path,
    *,
    device: object,
    memory_manager: object,
    shared_weights: bool | None = None,
    quantization_config: object | None = None,
    tp_context: object | None = None,
    attention_backend: str = "sdpa",
    sequence_parallel: bool = False,
    sequence_parallel_context: object | None = None,
    sequence_parallel_mode: str = "ulysses",
) -> object:
    """Load an H3 DiT through OmniFlow's MemoryManager weight protocol.

    Unlike :func:`load_native_h3_transformer`, this path constructs final
    Parameters and copies one safetensor at a time.  That is required by the
    existing owner/follower publisher, which aliases Parameter storage by FQN.
    Construction uses the checkpoint's dominant dtype (BF16 for H3) so the
    owner never transiently materializes the whole DiT as FP32 before replacing
    its Parameters.  The component's resolved path is part of the weight root
    so FL2VA and Ref2VA can never collide while genuinely identical consumers
    can alias.
    """

    try:
        import torch
        from safetensors import safe_open
        from omni_flow.compute_flow.utils.modeling import load_model
        from omni_flow.compute_flow.utils.modeling.backend import ModelParallelBinding
        from omni_flow.compute_flow.utils.modeling.parallel import (
            TensorParallelContext,
        )
        from omni_flow.compute_flow.utils.modeling.weights import load_parameter
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise H3NativeLoadError(
            "managed H3 loading requires torch+safetensors+OmniFlow"
        ) from exc
    from .native import MiniMaxH3NativeTransformer
    from omni_flow.compute_flow.diffusion.config import QuantizationConfig

    quantization = QuantizationConfig.from_mapping(quantization_config or {})

    path = Path(component_path).expanduser().resolve(strict=True)
    config = _native_config(path)
    shards = _shards(path)
    target = torch.device(device)
    if tp_context is None:
        tp_context = TensorParallelContext()
    if not isinstance(tp_context, TensorParallelContext):
        raise H3NativeLoadError("tp_context must be TensorParallelContext")
    dtype_by_name: dict[str, object] = {}
    bytes_by_dtype: dict[object, int] = {}
    dtype_labels = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as stream:
            for name in stream.keys():
                label = stream.get_slice(name).get_dtype()
                try:
                    dtype = dtype_labels[label]
                except KeyError as exc:
                    raise H3NativeLoadError(
                        f"unsupported checkpoint dtype {label} for {name}"
                    ) from exc
                dtype_by_name[name] = dtype
                shape = tuple(stream.get_slice(name).get_shape())
                numel = 1
                for extent in shape:
                    numel *= extent
                nbytes = numel * torch.empty((), dtype=dtype).element_size()
                bytes_by_dtype[dtype] = bytes_by_dtype.get(dtype, 0) + nbytes

    # Almost all H3 weights are BF16 while a small set of projections remain
    # FP32.  Building with PyTorch's default FP32 first would allocate roughly
    # twice the checkpoint size and OOM a 140-GiB H20 before the first shard is
    # read.  Select the dtype covering the most checkpoint bytes, then replace
    # only the minority Parameters below.  This remains derived from the
    # checkpoint ABI rather than hard-coding H3's current precision split.
    dominant_dtype = max(bytes_by_dtype, key=bytes_by_dtype.__getitem__)

    def build_model() -> object:
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dominant_dtype)
            with torch.device(target):
                model = MiniMaxH3NativeTransformer(
                    config,
                    tp_context=tp_context,
                    attention_backend=attention_backend,
                    sequence_parallel=sequence_parallel,
                    sequence_parallel_context=sequence_parallel_context,
                    sequence_parallel_mode=sequence_parallel_mode,
                )
        finally:
            torch.set_default_dtype(previous_dtype)
        # Mixed precision is part of the checkpoint ABI (input/time/output
        # projections are FP32 while the body is BF16).  Recreate Parameters
        # with their checkpoint dtype before owner/follower publication.
        for name, parameter in tuple(model.named_parameters()):
            expected_dtype = dtype_by_name.get(name)
            if expected_dtype is None:
                raise H3NativeLoadError(f"checkpoint has no tensor spec for {name}")
            if parameter.dtype == expected_dtype:
                continue
            module_path, _, local_name = name.rpartition(".")
            module = model.get_submodule(module_path) if module_path else model
            replacement = torch.nn.Parameter(
                torch.empty(parameter.shape, device=target, dtype=expected_dtype),
                requires_grad=parameter.requires_grad,
            )
            for attribute in (
                "_omni_flow_shard",
                "_omni_flow_tp_world_size",
                "_omni_flow_tp_rank",
                "output_dim",
                "input_dim",
            ):
                if hasattr(parameter, attribute):
                    setattr(replacement, attribute, getattr(parameter, attribute))
            setattr(module, local_name, replacement)
        return model

    def load_weights(model: object) -> None:
        parameters = dict(model.named_parameters())
        expected = set(parameters)
        loaded: set[str] = set()
        with torch.no_grad():
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as stream:
                    for name in stream.keys():
                        if name not in parameters:
                            raise H3NativeLoadError(
                                f"unexpected checkpoint tensor: {name}"
                            )
                        if name in loaded:
                            raise H3NativeLoadError(
                                f"duplicate checkpoint tensor: {name}"
                            )
                        source = stream.get_tensor(name)
                        parameter = parameters[name]
                        if source.dtype != parameter.dtype:
                            raise H3NativeLoadError(
                                f"checkpoint tensor ABI mismatch for {name}: "
                                f"{tuple(source.shape)}/{source.dtype} != "
                                f"{tuple(parameter.shape)}/{parameter.dtype}"
                            )
                        try:
                            load_parameter(parameter, source)
                        except (TypeError, ValueError, RuntimeError) as exc:
                            raise H3NativeLoadError(
                                f"checkpoint tensor ABI mismatch for {name}: "
                                f"{tuple(source.shape)} cannot bind "
                                f"{tuple(parameter.shape)}"
                            ) from exc
                        loaded.add(name)
        missing = expected - loaded
        if missing:
            raise H3NativeLoadError(
                f"checkpoint is missing {len(missing)} tensors; first={min(missing)}"
            )

    def postprocess(model: object) -> None:
        model.requires_grad_(False)
        model.eval()
        from .optimization import configure_h3_quantization

        model._omni_flow_quantization_report = configure_h3_quantization(
            model, quantization
        )
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        DeviceAdapter(target).synchronize()

    quant_identity = (
        "none"
        if not quantization.weight_enabled
        else "-".join(
            (
                str(quantization.weight).lower().replace("-", "_"),
                str(quantization.activation or "none").lower().replace("-", "_"),
            )
        )
    )

    return load_model(
        build_model=build_model,
        parallel_binding=ModelParallelBinding(tensor=tp_context),
        load_weights=load_weights,
        weight_root=f"{path}::minimax_h3_native_v1::quant_{quant_identity}",
        target_device=target,
        manager=memory_manager,
        shared_weights=shared_weights,
        postprocess=postprocess,
        finalize_before_follower_bind=quantization.weight_enabled,
    )


__all__ = (
    "H3NativeLoadError",
    "H3NativeLoadStats",
    "load_managed_h3_transformer",
    "load_native_h3_transformer",
)
