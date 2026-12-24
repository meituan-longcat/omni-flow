from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models import longcat_flash as module
from sglang.srt.configs.longcat_flash import LongcatFlashConfig


@pytest.mark.parametrize('mode,expected', [('scaled_after_tp', 16.), ('legacy_before_tp', 8.)])
def test_zero_expert_scaling_happens_at_declared_tp_boundary(monkeypatch, mode, expected):
    calls = []
    def reduce(value):
        calls.append(value.clone())
        return value * 2
    monkeypatch.setattr(module, 'tensor_model_parallel_all_reduce', reduce)
    actual = module._merge_zero_expert_output(torch.tensor([1.]), torch.tensor([3.]),
        tp_size=2, routed_scaling_factor=14/3, mode=mode)
    torch.testing.assert_close(actual, torch.tensor([expected]))
    assert len(calls) == 1


def test_ep_combined_output_does_not_repeat_tp_collective(monkeypatch):
    monkeypatch.setattr(module, 'tensor_model_parallel_all_reduce', lambda value: pytest.fail('duplicate reduce'))
    actual = module._merge_zero_expert_output(torch.tensor([2.]), torch.tensor([3.]),
        tp_size=2, routed_scaling_factor=4., mode='scaled_after_tp', reduce_results=False)
    torch.testing.assert_close(actual, torch.tensor([14.]))


def test_oe_config_aliases_preserve_text_vocab_and_padding_schema():
    config = LongcatFlashConfig(vocab_size=128, text_vocab_size=64,
        oe_vocab_size_ratio=2, oe_neighbor_num=4, oe_split_num=2, embP=16)
    assert config.ngram_embedding_m == 128
    assert config.ngram_embedding_n == 4 and config.ngram_embedding_k == 2
    assert config.vocab_size_text == 64 and config.oe_m_padding_size == 16
    legacy = LongcatFlashConfig(ngram_vocab_size_ratio=3, oe_vocab_size_ratio=2,
                               vocab_size=64, emb_neighbor_num=2, emb_split_num=1)
    assert legacy.ngram_embedding_m == 192 and legacy.oe_m_padding_size is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_upstream_filtered_silu_keeps_fp32_product(dtype):
    from sglang.kernels.ops.activation.activation import silu_and_mul

    torch.manual_seed(42)
    inputs = torch.randn(8, 256, device='cuda', dtype=dtype) * 2
    ids = torch.tensor([0, -1, 2, 3, 4, 5, -1, 7], device='cuda', dtype=torch.int32)
    output = torch.full((8, 128), 123., device='cuda', dtype=dtype)
    silu_and_mul(inputs, output, expert_ids=ids)
    gate, up = inputs.float().chunk(2, dim=-1)
    reference = (torch.nn.functional.silu(gate) * up).to(dtype)
    valid = ids >= 0
    torch.testing.assert_close(output[valid], reference[valid])
    assert torch.equal(output[~valid], torch.full_like(output[~valid], 123.))
    rounded = (torch.nn.functional.silu(gate).to(dtype).float() * up).to(dtype)
    assert torch.count_nonzero(reference[valid] != rounded[valid]) > 0


def test_local_legacy_config_uses_builtin_schema_without_remote_code(tmp_path):
    import json
    from sglang.srt.hf_transformers.config import _try_load_longcat_config

    (tmp_path / 'config.json').write_text(json.dumps({
        'architectures': ['LongcatNextForCausalLM'],
        'auto_map': {'AutoConfig': 'missing_configuration.MissingConfig'},
        'vocab_size': 128, 'text_vocab_size': 64, 'oe_vocab_size_ratio': 2,
        'oe_neighbor_num': 4, 'oe_split_num': 2, 'embP': 16,
        'visual_config': {'hidden_size': 8}, 'audio_config': {'hidden_size': 8},
    }))
    config = _try_load_longcat_config(str(tmp_path), None)
    assert isinstance(config, LongcatFlashConfig) and config.ngram_embedding_m == 128
    assert not hasattr(config, 'visual_config') and not hasattr(config, 'audio_config')


def test_router_bias_keeps_parameter_identity_across_shared_storage_swap(monkeypatch):
    class Router(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.e_score_correction_bias = torch.nn.Parameter(torch.empty(2, device='meta'), requires_grad=False)
    class TopK(torch.nn.Module):
        def __init__(self, correction_bias, **kwargs):
            super().__init__()
            self.correction_bias = correction_bias
        def bind_runner_backend(self, backend):
            self.runner_backend = backend
        def forward_native(self, *args):
            pass
    class Experts(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.runner_backend = None
    monkeypatch.setattr(module, 'LongcatFlashRouter', Router)
    monkeypatch.setattr(module, 'TopK', TopK)
    monkeypatch.setattr(module, 'get_moe_impl_class', lambda _: Experts)
    monkeypatch.setattr(module, 'get_parallel', lambda: SimpleNamespace(tp_size=1))
    config = LongcatFlashConfig(n_routed_experts=2, moe_topk=1, zero_expert_num=0, zero_expert_type=None)
    layer = module.LongcatFlashMoE(config, 0)
    bias = layer.router.e_score_correction_bias
    replacement = torch.nn.Parameter(torch.tensor([1., 2.]), requires_grad=False)
    torch.utils.swap_tensors(bias, replacement)
    assert layer.topk.correction_bias is bias
    torch.testing.assert_close(layer.topk.correction_bias, torch.tensor([1., 2.]))


@pytest.mark.parametrize('mode,expected', [('scaled_after_tp', 20.), ('legacy_before_tp', 14.)])
@pytest.mark.parametrize('complete', [False, True])
def test_moe_branch_preserves_identity_scaling_at_deferred_sum(monkeypatch, mode, expected, complete):
    from sglang.srt.layers.layer_boundary.adapters import branch
    layer = module.LongcatFlashMoE.__new__(module.LongcatFlashMoE)
    torch.nn.Module.__init__(layer)
    layer.tp_size = 2
    layer.num_experts = 2
    layer.zero_expert_type = 'identity'
    layer.zero_expert_merge_mode = mode
    layer.routed_scaling_factor = 4.
    layer.router = lambda x: x
    layer.topk = lambda x, logits: (torch.ones_like(x), torch.zeros_like(x, dtype=torch.int64), None)
    layer.experts = lambda x, topk: torch.ones_like(x) * (2 if complete else 1)
    monkeypatch.setattr(module, 'zero_experts_compute_triton',
                        lambda **kw: torch.full_like(kw['hidden_states'], 3.))
    events = []
    def reduce(value, group, batch, **kwargs):
        events.append('sum')
        return value * 2
    def move(value, *args):
        events.append('move')
        return value
    monkeypatch.setattr(branch, 'sum_output', reduce)
    monkeypatch.setattr(branch, 'move_rows', move)
    plan = SimpleNamespace(
        path_for=lambda batch: SimpleNamespace(output=SimpleNamespace(group=None if complete else 'tp')),
        branch_rows=lambda batch: ('input', None, 'output'))
    partial, replicated = layer(torch.ones((2, 2)))
    actual = branch.branch_output(plan, partial, None, replicated_contribution=replicated)
    if complete and mode == 'legacy_before_tp':
        expected = 11.  # Already-combined routed output plus one identity contribution.
    torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)
    assert events == (['move'] if complete else ['sum', 'move'])
