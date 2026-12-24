# SPDX-License-Identifier: Apache-2.0
"""Exercise routed-kernel dispatch through the SGLang MoT adapter."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="requires NVIDIA BF16 CUDA",
)


@pytest.fixture
def single_rank():
    from sglang.srt.runtime_context import get_parallel

    with get_parallel().override(tp_group=None):
        yield


@pytest.mark.parametrize(
    "operation,mode,expected_routed",
    [
        ("qkv", "eager", True),
        ("output", "eager", True),
        ("norm", "eager", True),
        ("qkv", "grad", False),
        ("norm", "grad", False),
        ("output", "hook", False),
        ("norm", "hook", False),
        ("output", "nonlocal", False),
        ("norm", "fp32", False),
        ("norm", "force_native", False),
        ("qkv", "capture", False),
        ("norm", "capture", False),
    ],
)
def test_sglang_mot_dispatch(operation, mode, expected_routed, single_rank):
    from omni_flow.compute_flow.ops import gemm as routed_linear
    from omni_flow.compute_flow.ops import norm_rope as mot_rms_norm
    from omni_flow.compute_flow.utils.modeling import sglang_mot
    from omni_flow.compute_flow.utils.modeling.mot import _RouteRowPartition

    width = 128
    if operation == "norm":
        norm = sglang_mot.FP32RMSNorm if mode == "fp32" else sglang_mot.RMSNorm
        kwargs = {"force_native": True} if mode == "force_native" else {}
        modules = [norm(64, **kwargs).cuda() for _ in range(2)]
        if mode != "fp32":
            modules = [module.to(torch.bfloat16) for module in modules]
        kernel, entry = mot_rms_norm, "routed_rms_norm"
    elif operation == "qkv":
        modules = [
            sglang_mot.QKVParallelLinear(
                width,
                32,
                4,
                total_num_kv_heads=2,
                parallel_group="replicated",
                params_dtype=torch.bfloat16,
            ).cuda()
            for _ in range(2)
        ]
        kernel, entry = routed_linear, "routed_linear"
    else:
        modules = [
            sglang_mot.RowParallelLinear(
                width,
                width,
                parallel_group="replicated",
                params_dtype=torch.bfloat16,
            ).cuda()
            for _ in range(2)
        ]
        kernel, entry = routed_linear, "routed_linear"

    ordinary, generation = modules
    owner = SimpleNamespace(
        local_unquantized=mode != "nonlocal",
        route_capture_row_independent=True,
    )
    with torch.no_grad():
        for index, module in enumerate(modules):
            module.weight.fill_(index + 1)
            if getattr(module, "bias", None) is not None:
                module.bias.fill_(index)

    hook_calls = []
    if mode == "hook":
        def hook(_module, _args, result):
            hook_calls.append(True)
            if isinstance(result, tuple):
                return (result[0] + 2, *result[1:])
            return result + 2

        ordinary.register_forward_hook(hook)

    x = torch.ones((8, width), device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(8, device="cuda") % 3 == 0

    def invoke():
        partition = _RouteRowPartition.from_mask(mask)
        if operation == "norm":
            return sglang_mot._route_norm(x, ordinary, generation, mask, partition, 64)
        return sglang_mot.DualRouteAttention._route_projection(
            owner, x, ordinary, generation, mask, partition,
        )

    def native_reference():
        if operation == "norm":
            rows = x.reshape(8, 2, 64)
            outputs = [module(rows).reshape_as(x) for module in modules]
        else:
            outputs = [module(x)[0] for module in modules]
        return torch.where(mask[:, None], outputs[1], outputs[0])

    with torch.set_grad_enabled(mode == "grad"), patch.object(
        kernel, entry, wraps=getattr(kernel, entry),
    ) as routed:
        if operation == "norm":
            invoke()
            assert routed.call_count == 0
            hook_calls.clear()
        if operation == "qkv" and mode == "grad":
            x.requires_grad_(True)
        if mode == "capture":
            native_reference()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = invoke()
            mask.logical_not_()
            graph.replay()
        else:
            result = invoke()
        assert routed.call_count == int(expected_routed)
        if mode == "hook":
            assert hook_calls == [True]
        torch.testing.assert_close(result, native_reference(), rtol=0, atol=0)
        if operation == "qkv" and mode == "grad":
            result.sum().backward()
            assert x.grad is not None and x.grad.count_nonzero() == x.numel()


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("parallel_group", [None, "tp", "attn_tp"])
def test_sglang_mot_row_parallel_tp_routed_linear_bias_and_all_reduce(tp_rank, parallel_group, single_rank):
    """TP > 1 RowParallel routed_linear applies bias only on rank 0 and runs one all_reduce."""
    from omni_flow.compute_flow.ops import gemm as routed_linear
    from omni_flow.compute_flow.utils.modeling import sglang_mot
    from omni_flow.compute_flow.utils.modeling.mot import _RouteRowPartition

    width = 128
    ordinary = sglang_mot.RowParallelLinear(
        width, width, bias=True, parallel_group="replicated", params_dtype=torch.bfloat16
    ).cuda()
    generation = sglang_mot.RowParallelLinear(
        width, width, bias=True, parallel_group="replicated", params_dtype=torch.bfloat16
    ).cuda()
    ordinary.parallel_group = parallel_group
    generation.parallel_group = parallel_group
    with torch.no_grad():
        ordinary.weight.fill_(1.0)
        generation.weight.fill_(2.0)
        ordinary.bias.fill_(3.0)
        generation.bias.fill_(5.0)

    reduced_calls = []

    class _FakeTpGroup:
        def __init__(self, tag):
            self.tag = tag

        def all_reduce(self, tensor):
            reduced_calls.append((self.tag, tuple(tensor.shape)))
            return tensor * 2.0

    owner = SimpleNamespace(
        local_unquantized=False,
        unquantized=True,
        tp_size=2,
        tp_rank=tp_rank,
        route_capture_row_independent=True,
    )
    x = torch.ones((8, width), device="cuda", dtype=torch.bfloat16)
    mask = torch.arange(8, device="cuda") % 2 == 0
    partition = _RouteRowPartition.from_mask(mask)

    fake_parallel = SimpleNamespace(tp_group=_FakeTpGroup("tp"), attn_tp_group=_FakeTpGroup("attn_tp"))
    with torch.no_grad(), patch.object(sglang_mot, "get_parallel", return_value=fake_parallel), patch.object(
        routed_linear, "routed_linear", wraps=routed_linear.routed_linear
    ) as wrapped:
        out = sglang_mot.DualRouteAttention._route_projection(
            owner, x, ordinary, generation, mask, partition
        )
    assert wrapped.call_count == 1
    expected_tag = "attn_tp" if parallel_group == "attn_tp" else "tp"
    assert reduced_calls == [(expected_tag, (8, width))]
    expected_ord = (width * 1.0 + (3.0 if tp_rank == 0 else 0.0)) * 2.0
    expected_gen = (width * 2.0 + (5.0 if tp_rank == 0 else 0.0)) * 2.0
    expected = torch.where(
        mask[:, None],
        torch.full_like(out, expected_gen),
        torch.full_like(out, expected_ord),
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
