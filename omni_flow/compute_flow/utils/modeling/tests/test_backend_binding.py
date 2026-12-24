"""Real collectives for standalone model adapters without SRT global groups."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding,
    ParallelLMHead, ModelParallelBinding, TensorParallelContext,
    get_model_backend, load_model, load_parameter, model_forward,
    resolve_parallel_binding,
)
from omni_flow.compute_flow.utils.modeling.loader import ModelLoadMixin


def _two_rank_model(rank, rendezvous, transport):
    torch.set_num_threads(1)
    device = torch.device(f'cuda:{rank}' if transport == 'nccl' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_default_device(device)
    dist.init_process_group(transport, init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    try:
        # A separate group, rather than WORLD or SRT's singleton.
        group = dist.new_group([0, 1], backend=transport)
        binding = resolve_parallel_binding(tp_group=SimpleNamespace(device_group=group))
        assert binding.tensor.process_group is group
        owner = ModelLoadMixin()
        owner.initialize_model_loader(tp_group=group, backend="sglang")
        assert owner.model_parallel_context == binding.tensor
        full_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 20
        bias = torch.arange(8, dtype=torch.float32) / 10
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7

        def build():
            # No rank, size, context or group in the model definition.
            return ColumnParallelLinear(4, 8, output_parts=(4, 4), gather_output=True)

        def load(layer):
            load_parameter(layer.weight, full_weight)
            load_parameter(layer.bias, bias)

        layer = owner.load_managed_model(build_model=build, load_weights=load,
            weight_root='unused', target_device='cpu', shared_weights=False)
        assert layer.context == binding.tensor
        assert set(layer.state_dict()) == {'weight', 'bias'}
        torch.testing.assert_close(model_forward(layer, x), F.linear(x, full_weight, bias))

        backend = get_model_backend("sglang")
        row = backend.build_model(lambda: RowParallelLinear(4, 8), binding)
        load(row)
        torch.testing.assert_close(backend.forward(row, x), F.linear(x, full_weight, bias))

        embedding = backend.build_model(lambda: VocabParallelEmbedding(5, 4), binding)
        ew = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10
        load_parameter(embedding.weight, ew)
        ids = torch.tensor([0, 2, 3, 4])
        torch.testing.assert_close(backend.forward(embedding, ids), F.embedding(ids, ew))
        head = backend.build_model(lambda: ParallelLMHead(5, 4, gather_output=True), binding)
        head.tie_weights(embedding)
        assert head.weight is embedding.weight
        torch.testing.assert_close(backend.forward(head, x), F.linear(x, ew))

        from sglang.srt.distributed.parallel_state import get_tp_group
        with pytest.raises((AssertionError, RuntimeError),
                           match='not initialized|has not been written'):
            get_tp_group()
        with pytest.raises(ValueError, match='differs'):
            resolve_parallel_binding(tp_group=group, config={'model_parallel': {'size': 1}})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("transport", ["gloo", "nccl"])
def test_two_rank_encoder_decoder_layers_share_explicit_group(tmp_path, transport):
    if transport == "nccl" and torch.cuda.device_count() < 2:
        pytest.skip("NCCL group adaptation requires two visible CUDA devices")
    mp.spawn(_two_rank_model, args=((tmp_path / 'rendezvous').as_uri(), transport),
             nprocs=2, join=True)


def test_backend_preserves_module_hooks_and_scopes_construction():
    backend = get_model_backend()
    binding = ModelParallelBinding(TensorParallelContext())
    model = backend.build_model(lambda: ColumnParallelLinear(2, 2), binding)
    calls = []
    model.register_forward_hook(lambda *args: calls.append(True))
    backend.forward(model, torch.ones(1, 2))
    assert calls == [True]
    with pytest.raises(RuntimeError):
        backend.build_model(lambda: (_ for _ in ()).throw(RuntimeError('failed')), binding)
    assert ColumnParallelLinear(2, 2).context == TensorParallelContext()


def test_invalid_parallel_request_does_not_silently_replicate():
    with pytest.raises(ValueError, match='differs'):
        resolve_parallel_binding(config={'model_parallel': {'size': 2}})
    with pytest.raises(RuntimeError, match='initialized'):
        resolve_parallel_binding(config={'model_parallel': {'group': 'world'}})
    with pytest.raises(ValueError, match='unsupported'):
        get_model_backend('vllm')


def test_shared_owner_and_follower_receive_the_bound_factory(monkeypatch):
    import omni_flow.compute_flow.utils.shared_weight as shared
    built = []
    def load_shared(**kwargs):
        for _ in range(2):
            built.append(kwargs['build_model']())
        return built[-1]
    monkeypatch.setattr(shared, 'load_model_shared', load_shared)
    load_model(build_model=lambda: ColumnParallelLinear(2, 2),
        load_weights=lambda _: None, weight_root='unused', target_device='cpu',
        manager=SimpleNamespace(params_manager=object()), shared_weights=True,
        parallel_binding=ModelParallelBinding(TensorParallelContext()))
    assert len(built) == 2
    assert all(layer.context == TensorParallelContext() for layer in built)
