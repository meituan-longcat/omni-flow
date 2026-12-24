"""Compiled low-precision regions preserve eager rounding by default."""
import pytest
import torch

from omni_flow.compute_flow.utils.torch_compile import DecoderCompileRunner, DecoderCompileSpec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Inductor")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", [None, "default"])
def test_compiled_region_preserves_intermediate_rounding(dtype, mode):
    # The first add rounds away small values in eager low-precision arithmetic.
    # Fusing both adds without that cast incorrectly recovers the original input.
    x = torch.linspace(-0.002, 0.002, 1024, device="cuda", dtype=dtype)

    def region(value):
        return (value + 1) - 1

    installed = []
    runner = DecoderCompileRunner("cuda", {"enabled": True, "fallback_to_eager": False, "mode": mode})
    spec = DecoderCompileSpec("rounding", region, (x,), installed.append)
    with torch.inference_mode():
        assert runner.compile(spec)
        for value in (x, -x, x * 2):
            torch.testing.assert_close(installed[0](value), region(value), rtol=0, atol=0)


@pytest.mark.parametrize("backend", [None, "inductor"])
def test_explicit_precision_option_takes_precedence(monkeypatch, backend):
    seen = []

    def compile_region(target, **kwargs):
        seen.append(kwargs["options"])
        return target

    monkeypatch.setattr(torch, "compile", compile_region)
    runner = DecoderCompileRunner("cpu", {
        "enabled": True, "backend": backend,
        "options": {"emulate_precision_casts": False},
    })
    spec = DecoderCompileSpec("explicit", lambda x: x, (torch.zeros(1),), lambda _: None)
    assert runner.compile(spec)
    assert seen == [{"emulate_precision_casts": False}]


def test_custom_backend_does_not_receive_inductor_options(monkeypatch):
    def backend(graph, inputs):
        return graph.forward

    def compile_region(target, **kwargs):
        assert kwargs["backend"] is backend
        assert kwargs["options"] == {}
        return target

    monkeypatch.setattr(torch, "compile", compile_region)
    runner = DecoderCompileRunner("cpu", {"enabled": True, "backend": backend})
    spec = DecoderCompileSpec("custom", lambda x: x, (torch.zeros(1),), lambda _: None)
    assert runner.compile(spec)


def test_inductor_mode_is_resolved_before_explicit_options(monkeypatch):
    from torch._inductor import list_mode_options
    def compile_region(target, **kwargs):
        assert "mode" not in kwargs
        expected = dict(list_mode_options("max-autotune-no-cudagraphs", False))
        expected.update({"emulate_precision_casts": False})
        assert kwargs["options"] == expected
        return target
    monkeypatch.setattr(torch, "compile", compile_region)
    runner = DecoderCompileRunner("cpu", {
        "enabled": True, "mode": "max-autotune-no-cudagraphs",
        "options": {"emulate_precision_casts": False},
    })
    assert runner.compile(DecoderCompileSpec("mode", lambda x: x, (torch.zeros(1),), lambda _: None))
