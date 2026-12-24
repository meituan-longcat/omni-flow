"""Tensor dtype conversion for declared Compute input schemas."""

def dtype_map(dtype_str):
    # Hash-only callers do not need the tensor runtime or its Python object graph.
    import torch

    dtype_mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint16": torch.uint16,
        "uint32": torch.uint32,
        "uint64": torch.uint64,
        "bool": torch.bool,
    }
    if dtype_str in dtype_mapping:
        return dtype_mapping[dtype_str]
    else:
        raise NotImplementedError(f"not support {dtype_str}")
