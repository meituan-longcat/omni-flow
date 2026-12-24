"""Opt-in numerical snapshots. Diagnostic IO synchronizes CUDA; never benchmark with it."""
import hashlib
import itertools
import json
import os
from pathlib import Path

_counter = itertools.count()

def enabled(scope=None):
    selected = os.environ.get("OMNI_FLOW_NUMERICAL_TRACE_SCOPE")
    return bool(os.environ.get("OMNI_FLOW_NUMERICAL_TRACE_DIR")) and (
        not selected or scope is None or selected == scope
    )

def snapshot(stage, tensors, **metadata):
    if not enabled(metadata.get("scope")):
        return
    import torch
    index = next(_counter)
    limit = int(os.environ.get("OMNI_FLOW_NUMERICAL_TRACE_MAX_EVENTS", "1024"))
    if index >= limit:
        raise RuntimeError("numerical trace limit exceeded; incomplete capture rejected")
    root = Path(os.environ["OMNI_FLOW_NUMERICAL_TRACE_DIR"]) / str(os.getpid())
    root.mkdir(parents=True, exist_ok=True)
    payload = {}
    scalars = {}
    def collect(name, value):
        if isinstance(value, torch.Tensor):
            payload[name] = value.detach().to("cpu").contiguous().clone()
        elif value is None or isinstance(value, (str, int, float, bool)):
            scalars[name] = value
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                collect(f"{name}/{i}", item)
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(f"{name}/{key}", item)
    collect("tensor", tensors)
    stats = {}
    for name, tensor in payload.items():
        values = tensor.double()
        stats[name] = {
            "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
            "finite": bool(torch.isfinite(values).all()),
            "mean": float(values.mean()) if values.numel() and bool(torch.isfinite(values).all()) else None,
            "absmax": float(values.abs().max()) if values.numel() and bool(torch.isfinite(values).all()) else None,
        }
    stem = f"{index:06d}-{stage}"
    torch.save(payload, root / (stem + ".pt"))
    (root / (stem + ".json")).write_text(json.dumps({
        "schema_version": 1, "stage": stage, "pid": os.getpid(),
        "tensor_file": stem + ".pt", "metadata": metadata, "scalars": scalars, "tensors": stats,
    }, indent=2, allow_nan=False) + "\n")

def model_snapshot(stage, model, batch, input_ids, positions, value):
    scope = "diffusion" if getattr(model, "_diffusion_enabled", False) else "language"
    if not enabled(scope):
        return
    import torch
    tensors = {"input_ids": input_ids, "positions": positions, "value": value}
    fields = ("seq_lens", "extend_seq_lens", "extend_prefix_lens", "extend_start_loc", "req_pool_indices", "out_cache_loc")
    for name in fields:
        item = getattr(batch, name, None)
        if isinstance(item, torch.Tensor):
            tensors[name] = item
    tensors["request_cache_input"] = getattr(batch, "request_cache_input", None)
    tensors["extra"] = getattr(batch, "extra", None)
    # Capture logical KV rows, never the complete physical allocator or weights.
    lengths = getattr(batch, "extend_prefix_lens" if stage == "model-input" else "seq_lens", None)
    rows = getattr(batch, "req_pool_indices", None)
    pool = getattr(batch, "token_to_kv_pool", None)
    table = getattr(batch, "req_to_token_pool", None)
    if pool is not None and table is not None and rows is not None and lengths is not None:
        layers = sorted(set((int(model.start_layer), int(model.end_layer) - 1)))
        for row, (slot, length) in enumerate(zip(rows.tolist(), lengths.tolist(), strict=True)):
            indices = table.req_to_token[int(slot), :int(length)].long()
            for layer in layers:
                tensors[f"kv/row-{row}/layer-{layer}/key"] = pool.get_key_buffer(layer)[indices]
                tensors[f"kv/row-{row}/layer-{layer}/value"] = pool.get_value_buffer(layer)[indices]
    mode = getattr(batch, "forward_mode", None)
    snapshot(stage, tensors, scope=scope, forward_mode=str(mode), diffusion=bool(getattr(model, "_diffusion_enabled", False)))


def install_module_hooks(model, *, scope):
    """Explicit diagnostic module paths; no hooks or parameter IO by default."""
    names = os.environ.get("OMNI_FLOW_NUMERICAL_TRACE_MODULES", "")
    if not names or not enabled(scope):
        return
    for name in names.split(","):
        module = model.get_submodule(name.strip())
        captured = [False]
        def hook(layer, args, kwargs, output, *, path=name.strip(), saved=captured):
            if not saved[0]:
                if os.environ.get("OMNI_FLOW_NUMERICAL_TRACE_PARAMETERS") == "1":
                    snapshot("module-parameters", dict(layer.named_parameters(recurse=False)),
                             module=path, scope=scope)
                saved[0] = True
            snapshot("module-forward", {"args": args, "kwargs": kwargs, "output": output},
                     module=path, scope=scope)
        module.register_forward_hook(hook, with_kwargs=True)
