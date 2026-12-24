"""Accepted state metadata is isolated from speculative scheduler mutation."""
from types import SimpleNamespace as NS

import pytest
import torch

from omni_flow.compute_flow.llm.backends.sglang.accepted_state_forward import build_accepted_state_forward
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@pytest.fixture
def inputs():
    override = get_context().override_server_args(device='cpu')
    override.install()
    req = NS(
        rid='one', lora_id=None, token_type_ids=None,
        kv=NS(req_pool_idx=2, kv_committed_len=0),
        extend_end=0, full_untruncated_fill_ids=[],
    )
    other = NS(rid='other')
    pool = NS(req_to_token=torch.arange(32).reshape(4, 8))
    config = NS(requires_mm_token_modalities=False, model_is_mrope=False, vocab_size=64)
    runner = NS(device='cpu', is_draft_worker=True, model_config=config,
        req_to_token_pool=pool, token_to_kv_pool_allocator=object(),
        runner_ids=NS(own_plan=lambda batch: NS(bind=lambda *args, **kwargs: None)),
        prefill_attention_backend_str='torch_native', ngram_embedding_manager=NS(enabled=False),
        lora_manager=None, spec_algorithm=SpeculativeAlgorithm.EAGLE3)
    batch = ScheduleBatch(reqs=[other, req], device='cpu',
        forward_mode=ForwardMode.TARGET_VERIFY, input_ids=torch.tensor([9, 10, 11]),
        seq_lens=torch.tensor([4, 7]), seq_lens_cpu=torch.tensor([4, 7]),
        seq_lens_sum=11, prefix_lens=[2, 5], extend_lens=[2, 2],
        sampling_info=NS(grammars=['unchanged']), has_grammar=True,
        spec_info=NS(hidden_states=torch.ones(2, 3)),
        mamba_clear_indices=torch.tensor([5]), mamba_track_indices=torch.tensor([6, 7]))
    yield runner, batch, req
    override.restore()


@pytest.mark.parametrize('base_end', [0, 5])
def test_actual_forward_batch_init_builds_isolated_one_token_extend(inputs, base_end):
    runner, batch, req = inputs
    hidden = torch.tensor([[1., 2., 3.]])
    original = dict(vars(batch))
    forward = build_accepted_state_forward(runner, batch, req,
        token_id=17, target_hidden=hidden, base_end=base_end)
    assert forward.forward_mode == ForwardMode.EXTEND
    assert forward.return_hidden_states_before_norm is True
    assert forward.batch_size == 1 and forward.reqs == [req]
    assert forward.input_ids.tolist() == [17]
    assert forward.positions.tolist() == [base_end]
    assert forward.seq_lens_cpu.tolist() == [base_end + 1]
    assert forward.out_cache_loc.tolist() == [16 + base_end]
    assert forward.extend_prefix_lens_cpu == [base_end]
    assert forward.extend_seq_lens_cpu == [1]
    assert forward.mamba_clear_indices is None and forward.mamba_track_indices is None
    assert forward.spec_info is not batch.spec_info
    assert forward.sampling_info is not batch.sampling_info
    assert forward.sampling_info.grammars is None
    assert batch.sampling_info.grammars == ['unchanged']
    forward.spec_info.hidden_states.zero_()
    forward.out_cache_loc.zero_()
    assert hidden.tolist() == [[1., 2., 3.]]
    assert runner.req_to_token_pool.req_to_token[2, base_end] == 16 + base_end
    for name, value in original.items():
        assert getattr(batch, name) is value


@pytest.mark.parametrize('invalid', ['cursor', 'hidden', 'token', 'graph', 'overlay', 'foreign'])
def test_accepted_state_rejects_unproven_metadata(inputs, invalid):
    runner, batch, req = inputs
    kwargs = dict(token_id=17, target_hidden=torch.ones(1, 3), base_end=1)
    if invalid == 'cursor': kwargs['base_end'] = -1
    if invalid == 'hidden': kwargs['target_hidden'] = torch.ones(2, 3)
    if invalid == 'token': kwargs['token_id'] = 99
    if invalid == 'graph': runner.prefill_cuda_graph_runner = object()
    if invalid == 'overlay': batch.request_cache_input = {'typed': torch.ones(1)}
    if invalid == 'foreign': req = NS(kv=NS(req_pool_idx=2))
    with pytest.raises((ValueError, NotImplementedError)):
        build_accepted_state_forward(runner, batch, req, **kwargs)


def test_accepted_extend_uses_real_linear_metadata_and_physical_state_translation(inputs):
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
    runner, batch, req = inputs
    forward = build_accepted_state_forward(runner, batch, req,
        token_id=torch.tensor([17]), target_hidden=torch.ones(3), base_end=5)
    attention = MambaAttnBackendBase.__new__(MambaAttnBackendBase)
    attention.device, attention.topk = 'cpu', 1
    attention.state_pool = None
    attention.req_to_token_pool = NS(get_mamba_indices=lambda rows: rows + 1,
        translate_mamba_indices=lambda logical: logical + 7)
    metadata = attention._forward_metadata(forward)
    assert metadata.query_start_loc.tolist() == [0, 1]
    assert metadata.logical_num_tokens == 1
    assert metadata.mamba_cache_indices.tolist() == [10]
    assert metadata.mamba_track_indices is None
    assert metadata.retrieve_next_token is None


@pytest.mark.parametrize('axis', ['dp_size', 'attn_dp_size', 'pp_size', 'attn_cp_size', 'attn_dcp_size'])
def test_accepted_state_rejects_uncoordinated_topology(inputs, axis):
    from sglang.srt.runtime_context import get_parallel
    runner, batch, req = inputs
    topology = {axis: 2}
    if axis in ('attn_cp_size', 'attn_dp_size'):
        topology.update(tp_size=2, moe_tp_size=2)
    with get_parallel().override(**topology):
        with pytest.raises(NotImplementedError, match='TP-only'):
            build_accepted_state_forward(runner, batch, req,
                token_id=17, target_hidden=torch.ones(3), base_end=5)
