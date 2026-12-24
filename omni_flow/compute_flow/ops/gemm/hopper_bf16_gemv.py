# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree Hopper SM90 single-token BF16 GEMV with fused bias epilogue.

Compiled lazily via SGLang's JIT infrastructure using OmniFlow's own CUDA header
so SGLang's in-tree kernel sources remain untouched.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

_MAX_K = 17408
_MAX_N = 65536
_HEADER_PATH = str((Path(__file__).resolve().parent / "csrc" / "hopper_bf16_gemv.cuh"))


def _config(n: int) -> tuple[int, int, int]:
    if n >= 8192:
        return (2, 2, 8)
    return (1, 2, 8)


@lru_cache(maxsize=None)
def _jit_hopper_bf16_gemv_module(n: int, k: int) -> Any:
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    rows, unroll, warps = _config(n)
    args = make_cpp_args(n, k, rows, unroll, warps)
    return load_jit(
        "omni_hopper_bf16_gemv_bias",
        *args,
        cuda_files=[_HEADER_PATH],
        cuda_wrappers=[
            ("run", f"omni_flow::HopperBf16GemvKernel<{args}>::run"),
            ("run_bias", f"omni_flow::HopperBf16GemvKernel<{args}>::run_bias"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def use_hopper_bf16_gemv(m: int, n: int, k: int) -> bool:
    if not (
        m == 1
        and k % 512 == 0
        and 512 <= k <= _MAX_K
        and n % 8 == 0
        and 64 <= n <= _MAX_N
    ):
        return False
    return n < 12288 or n >= 32768


def hopper_bf16_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute y[1, N] = x[1, K] @ w[N, K]^T (+ bias) in BF16 with FP32 accumulation."""
    out = torch.empty((1, w.shape[0]), dtype=x.dtype, device=x.device)
    module = _jit_hopper_bf16_gemv_module(int(w.shape[0]), int(w.shape[1]))
    if bias is not None:
        module.run_bias(x, w, bias, out)
    else:
        module.run(x, w, out)
    return out


__all__ = (
    "hopper_bf16_gemv",
    "use_hopper_bf16_gemv",
)
