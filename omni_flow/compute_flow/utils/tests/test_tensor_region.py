import pytest
import torch
from omni_flow.compute_flow.utils.tensor_region import TensorRegion
from omni_flow.compute_flow.utils.torch_compile import DecoderCompileRunner, DecoderCompileSpec

POLICY = dict(mode='cuda_graph', max_capture_buckets=4, fallback_policy='error')


def test_rejects_eager_policy_and_training():
    with pytest.raises(ValueError, match='cuda_graph mode'):
        TensorRegion(lambda x: x, dict(mode='eager'))
    region = TensorRegion(lambda x: x, POLICY)
    with torch.enable_grad(), pytest.raises(RuntimeError, match='inference'):
        region(torch.ones(1))
    with torch.no_grad(), pytest.raises(ValueError, match='one accelerator device'):
        region(torch.ones(1))


@pytest.mark.parametrize('mutable,safe', [(True, True), (False, False)])
def test_compile_rejects_undeclared_or_mutable_regions(mutable, safe):
    spec = DecoderCompileSpec(name='test', target=lambda x: x, install=lambda _: None,
        example_args=(torch.ones(1),), mutable_module_state=mutable, tensor_graph_safe=safe)
    runner = DecoderCompileRunner('cpu', dict(enabled=True, tensor_graph=POLICY))
    with pytest.raises(ValueError, match='declared pure region'):
        runner.compile(spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_layouts_changed_inputs_capacity_outputs_and_clear():
    region = TensorRegion(lambda hidden, lengths, *, gain: hidden * gain + len(lengths), POLICY)
    with torch.inference_mode():
        for length, gain in [(3, 2), (3, 3), (4, 2), (3, 2)]:
            for _ in range(2):
                value = torch.randn(length, 4, device='cuda')
                actual = region(value, (length,), gain=gain)
                assert torch.equal(actual, value * gain + 1)
                # Earlier output ownership survives a later replay.
                saved = actual.clone()
                region(value + 1, (length,), gain=gain)
                assert torch.equal(actual, saved)
        assert region.runner.capture_count == 3
        region.clear()
        assert not region.runner.captured_keys and region.runner.resident_bytes == 0


def test_encoder_without_region_contract_rejects_enabled_policy():
    from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
    with pytest.raises(ValueError, match='no declared tensor graph regions'):
        BatchedEncoderRoleBase._initialize_compile_runtime(None, dict(enabled=True, tensor_graph=POLICY), {})
    BatchedEncoderRoleBase._initialize_compile_runtime(None, dict(enabled=False, tensor_graph=POLICY), {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_capacity_fallback_is_explicit_bounded_and_preserves_values():
    region = TensorRegion(lambda x: x + 1,
                          dict(mode='cuda_graph', max_capture_buckets=1, fallback_policy='eager'))
    with torch.inference_mode():
        for size in [2, 3, 4, 2]:
            value = torch.randn(size, device='cuda')
            assert torch.equal(region(value), value + 1)
        assert region.runner.capture_count == 1
        assert len(region.runner.captured_keys) == 1
        assert region.runner.eager_count == 2
        region.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_dtype_and_stride_are_distinct_buckets_and_strict_capacity_retains_owner():
    region = TensorRegion(lambda x: x * x, POLICY)
    with torch.inference_mode():
        for dtype in [torch.float32, torch.bfloat16]:
            for transpose in [False, True]:
                value = torch.randn(4, 4, device='cuda', dtype=dtype)
                if transpose:
                    value = value.T
                assert torch.equal(region(value), value * value)
        assert region.runner.capture_count == 4
        with pytest.raises(RuntimeError, match='unavailable'):
            region(torch.ones(5, 5, device='cuda'))
        value = torch.randn(4, 4, device='cuda')
        assert torch.equal(region(value), value * value)
        assert len(region.runner.captured_keys) == 4
        region.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_compile_region_cleanup_restores_original_callable_after_physical_clear():
    installed = []
    target = lambda x: x + 1
    spec = DecoderCompileSpec(name='pure', target=target, install=installed.append,
        example_args=(torch.ones(2, device='cuda'),), tensor_graph_safe=True)
    runner = DecoderCompileRunner('cuda', dict(enabled=True, tensor_graph=POLICY))
    with torch.inference_mode():
        assert runner.compile(spec)
        region = installed[-1]
        assert torch.equal(region(torch.zeros(2, device='cuda')), torch.ones(2, device='cuda'))
    runner.clear()
    assert installed[-1] is target and not region.runner.captured_keys
    assert not runner._tensor_regions


@pytest.mark.parametrize('world_size', [1, 2])
def test_packed_region_declaration_excludes_interrank_collectives(world_size):
    import importlib.util
    from types import SimpleNamespace
    from omni_flow.compute_flow.utils.modeling import TensorParallelContext
    from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import Qwen3ASRAudioEncoderHook
    from omni_flow.examples.qwen3_omni.role_impl.encoders import Qwen3OmniAudioEncoderHook
    hook_classes = [Qwen3ASRAudioEncoderHook, Qwen3OmniAudioEncoderHook]
    if importlib.util.find_spec("omni_flow.examples.xiaomei_qwen3_omni") is not None:
        from omni_flow.examples.xiaomei_qwen3_omni.role_impl.audio_encoder import Qwen3OmniAudioEncoderHook as XiaomeiHook
        hook_classes.append(XiaomeiHook)
    model = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]),
        forward_packed_transformer=lambda value, lengths: value,
        install_packed_transformer=lambda value: None)
    for cls in hook_classes:
        hook = object.__new__(cls)
        hook.model = hook.audio_tower = model
        hook.config = {}
        hook.audio_config = SimpleNamespace(d_model=4)
        hook._model_parallel_binding = SimpleNamespace(tensor=TensorParallelContext(world_size=world_size))
        assert hook.compile_specs()[0].tensor_graph_safe == (world_size == 1)
