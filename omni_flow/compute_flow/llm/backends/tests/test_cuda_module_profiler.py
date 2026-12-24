from omni_flow.compute_flow.llm.backends.sglang.cuda_module_profiler import (
    CudaModuleForwardProfiler,
    _module_profile_category,
)


def test_cuda_module_profile_categories_are_non_overlapping() -> None:
    assert _module_profile_category("model.layers.0.self_attn") == "attention"
    assert (
        _module_profile_category("model.layers.0.self_attn.attn")
        == "attention_kernel"
    )
    assert _module_profile_category("model.layers.0.mlp") == "mlp"
    assert _module_profile_category("model.layers.0.mlp_moe_gen") == "mlp"
    assert _module_profile_category("model.layers.0.mlp.mlp_moe_gen") is None
    assert (
        _module_profile_category("model.layers.0.input_layernorm")
        == "layer_norm"
    )
    assert _module_profile_category("model.layers.0.self_attn.q_norm") is None
    assert _module_profile_category("model.layers.0.mlp.inner_norm") is None
    assert _module_profile_category("model.layers.0.norm1") == "layer_norm"
    assert _module_profile_category("model.time_embedder.mlp") is None


def test_cuda_module_measurement_context_recovers_after_failure(monkeypatch) -> None:
    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing is True

        def record(self):
            return None

    monkeypatch.setattr("torch.cuda.Event", Event)
    profiler = CudaModuleForwardProfiler.__new__(CudaModuleForwardProfiler)
    profiler._active = False
    profiler._spans = []
    profiler._stacks = {}
    profiler._handles = []

    try:
        with profiler.measurement():
            raise RuntimeError("model failed")
    except RuntimeError:
        pass

    assert profiler._active is False
    assert profiler._spans == []
    assert profiler._stacks == {}
