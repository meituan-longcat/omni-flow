from types import SimpleNamespace as NS
from omni_flow.compute_flow.llm.backends.sglang.initialization import decode_graph_batch_sizes
import argparse
import copy
import json
import pytest
from omni_flow.compute_flow.llm.backends.sglang import initialization


def test_resolved_decode_buckets_override_flags_without_using_prefill_tokens():
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
    config = CudaGraphConfig(decode=PhaseConfig(bs=[1, 3, 7]),
                             prefill=PhaseConfig(bs=[256, 512]))
    args = NS(cuda_graph_config=config, cuda_graph_bs_decode=[2, 4])
    assert decode_graph_batch_sizes(args) == (1, 3, 7)
    assert config.decode.bs == [1, 3, 7]


def test_empty_decode_buckets_remain_disabled_and_unset_remains_optional():
    assert decode_graph_batch_sizes(NS(cuda_graph_config={'decode': {'bs': []}})) == ()
    assert decode_graph_batch_sizes(NS(cuda_graph_config={'decode': {}})) is None
    assert decode_graph_batch_sizes(NS(cuda_graph_bs_decode=[1, 4])) == (1, 4)


def test_existing_example_models_do_not_use_retired_server_args_accessor():
    """Import-only checks miss calls hidden inside model construction/forward."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[5] / 'examples'
    violations = []
    for path in root.rglob('*.py'):
        if any(part in {'tests', 'runs', '__pycache__'} for part in path.parts) or path.name.startswith('test_'):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            else:
                continue
            if 'get_global_server_args' in names:
                violations.append(f'{path.relative_to(root)}:{node.lineno}')
    assert not violations, 'retired SG runtime accessor: ' + ', '.join(violations)


# Old graph configuration preserves decode/prefill meaning at the shared boundary.

@pytest.fixture
def config(tmp_path, monkeypatch):
    from sglang.srt.server_args import ServerArgs
    (tmp_path / 'config.json').write_text(json.dumps({'architectures':['LlamaForCausalLM'], 'model_type':'llama'}))
    def parse(argv):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        return parser.parse_args(argv)
    monkeypatch.setattr(initialization, 'prepare_server_args', parse)
    return {'model_path': str(tmp_path)}

@pytest.mark.parametrize('spelling', ['disable_piecewise_cuda_graph', 'disable-piecewise-cuda-graph'])
def test_legacy_graph_flags_keep_decode_capacity_and_disable_prefill(config, spelling):
    params = dict(config, cuda_graph_max_bs=32, cuda_graph_bs=[1,2,4])
    params[spelling] = None
    args, _ = initialization.build_server_args_from_backend_params(params)
    assert args.cuda_graph_max_bs_decode == 32
    assert args.cuda_graph_bs_decode == [1,2,4]
    assert args.cuda_graph_backend_prefill == 'disabled'
    assert args.cuda_graph_max_bs_prefill is None
    assert params['cuda_graph_max_bs'] == 32 and spelling in params

@pytest.mark.parametrize('conflicts', [
    {'cuda_graph_max_bs':32, 'cuda_graph_max_bs_decode':64},
    {'cuda-graph-bs':[1,2], 'cuda_graph_bs_decode':[1,4]},
    {'disable-piecewise-cuda-graph':None, 'disable_piecewise_cuda_graph':False},
])
def test_alias_conflicts_are_explicit(config, conflicts):
    with pytest.raises(ValueError, match='conflict'):
        initialization.build_server_args_from_backend_params(dict(config, **conflicts))


@pytest.mark.parametrize('rank', [0, 1])
def test_multinode_uses_explicit_launch_rank_without_rounding_capacity(config, rank):
    params = dict(config, max_running_requests=7, nnodes=2, tp_size=4,
                  node_rank=rank, dist_init_addr='10.0.0.1:4000')
    original = copy.deepcopy(params)
    args, _ = initialization.build_server_args_from_backend_params(params)
    assert (args.node_rank, args.nnodes, args.tp_size) == (rank, 2, 4)
    assert args.dist_init_addr == '10.0.0.1:4000'
    assert args.max_running_requests == 7
    assert params == original


@pytest.mark.parametrize('placement', [
    {'nnodes': 2}, {'nnodes': 2, 'node_rank': 1},
    {'nnodes': 2, 'node_rank': 2}, {'nnodes': True}, {'node_rank': -1},
    {'multinode_params': {}},
])
def test_invalid_launch_placement_is_rejected(config, placement):
    with pytest.raises(ValueError):
        initialization.build_server_args_from_backend_params(dict(config, **placement))


def test_strip_sglang_native_mm_args_preserves_omni_runner_args():
    params = {
        "model_path": "/checkpoint",
        "language_only": None,
        "encoder_urls": ["http://encoder"],
        "enable_prefix_mm_cache": True,
        "tensor_parallel_size": 2,
    }

    removed = initialization.strip_sglang_native_mm_args(params)

    assert removed == ("enable_prefix_mm_cache", "encoder_urls", "language_only")
    assert params == {"model_path": "/checkpoint", "tensor_parallel_size": 2}


def test_disabled_native_multimodal_survives_worker_resolution_without_epd(tmp_path):
    import json
    import pickle
    from sglang.srt.server_args import ServerArgs
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 4,
        "intermediate_size": 64, "vocab_size": 128,
        "max_position_embeddings": 256, "torch_dtype": "float32",
    }))
    args = ServerArgs(model_path=str(tmp_path), dtype="float32", device="cpu")
    model_config = initialization.configure_omni_language_only(args)
    worker_args = pickle.loads(pickle.dumps(args))
    worker_args.resolve_once()
    worker_config = initialization.model_config_from_args(worker_args)
    for config in (model_config, worker_config):
        assert config.hf_config.language_model_only is False
        assert config.hf_config.language_only is False
        assert config.hf_config.encoder_only is False
        assert config.is_multimodal is False
    assert args.language_only is False
    assert args.language_model_only is False
    assert args.enable_multimodal is False
    assert args.encoder_urls == []


def test_explicit_sglang_serving_boundary_captures_tp_and_ep(monkeypatch):
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang import adapter as model
    groups = SimpleNamespace(
        get_tp_group=lambda: SimpleNamespace(world_size=4, rank_in_group=2, device_group='tp'),
        get_moe_ep_group=lambda: SimpleNamespace(world_size=2, rank_in_group=1, device_group='ep'))
    monkeypatch.setattr(model.importlib, 'import_module', lambda name: groups)
    binding = model.serving_parallel_binding()
    assert (binding.tensor.world_size, binding.tensor.rank, binding.tensor.process_group) == (4, 2, 'tp')
    assert (binding.expert.world_size, binding.expert.rank, binding.expert.process_group) == (2, 1, 'ep')


@pytest.mark.parametrize('spelling', ['disable_cuda_graph', 'disable-cuda-graph'])
def test_legacy_disable_cuda_graph_normalizes_to_phase_flags(config, spelling):
    params = dict(config)
    params[spelling] = True
    args, _ = initialization.build_server_args_from_backend_params(params)
    assert args.disable_decode_cuda_graph is True
    assert args.disable_prefill_cuda_graph is True


def test_host_offload_disables_decode_graph_when_host_sync_is_unsupported(config):
    params = dict(config, device='npu', ple_offload_embedding=True)

    args, _ = initialization.build_server_args_from_backend_params(params)

    assert args.cuda_graph_backend_decode == 'disabled'


def test_legacy_enable_dp_attention_normalizes_to_attn_dp_size(config):
    params = dict(config, dp_size=2, enable_dp_attention=True)
    args, _ = initialization.build_server_args_from_backend_params(params)
    assert args.attn_dp_size == 2
    assert args.dp_size == 1
