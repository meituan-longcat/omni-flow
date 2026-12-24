# SPDX-License-Identifier: Apache-2.0
"""Shared OmniFlow operator library (outside SGLang/TokenSpeed engine cores).

All high-performance GPU/Triton/JIT-CUDA operators that serve multiple models
or extend serving engines live here:

- ``attention``: FA3 full/segmented custom-mask extend dispatch, paged-to-varlen
  KV packing, prefix KV cache, standalone compact-mask fallback, and
  hardware-agnostic packed varlen attention.
- ``gemm``: Hopper SM90 BF16 GEMV (with optional bias) and routed BF16 linear.
- ``norm_rope``: single-pass routed RMSNorm, fused QK-Norm+RoPE, vision RoPE.
- ``audio``: fused SnakeBeta activation, GPU Log-Mel/resample, PCM16 quantize.
- ``vision``: rank-bounded spatial-temporal image patchification.
- ``transfer``: event-fenced pinned H2D/D2H ring buffers.
- ``llm_npu``: engine-agnostic NPU LLM operators registered in ``ops.registry``
  and shared across SGLang and TokenSpeed via thin backend bridges.
"""

from .norm_rope.mot_rms_norm import routed_rms_norm
from .gemm.routed_linear import routed_linear
from .registry import (
    register_op_backend,
    registered_op_backends,
    resolve_op_backend,
    unregister_op_backend,
)

__all__ = (
    "register_op_backend",
    "registered_op_backends",
    "resolve_op_backend",
    "routed_linear",
    "routed_rms_norm",
    "unregister_op_backend",
)
