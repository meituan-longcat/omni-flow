"""Token-local candidates and accepted rows use the real RequestCache writer."""
from types import SimpleNamespace as N
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.speculative_feedback import (
    TokenLocalFeedback, candidate_inputs, write_accepted_feedback)
from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
from omni_flow.compute_flow.llm.request_tensors import FeedbackTensorSpec
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_IDS_KEY


def test_candidate_input_defaults_and_layout_are_exact():
    contract = TokenLocalFeedback(lambda ids, positions: {'typed': (ids + positions).float()[:, None]},
                                  lambda ids, positions: {})
    cache = N(speculative_feedback_contract=contract, input_tensor_specs=(
        FeedbackTensorSpec('typed',torch.float32,1), FeedbackTensorSpec('optional',torch.int64,2,fill_value=7)))
    forward = N(input_ids=torch.tensor([2,3,4]),positions=torch.tensor([5,6,7]))
    values = candidate_inputs(cache,forward)
    assert values['typed'].tolist() == [[7.],[9.],[11.]]
    assert values['optional'].tolist() == [[7,7]]*3
    cache.speculative_feedback_contract = TokenLocalFeedback(lambda ids,pos: {'foreign':ids},lambda ids,pos:{})
    with pytest.raises(ValueError,match='undeclared'):
        candidate_inputs(cache,forward)


def test_write_accepted_feedback_delegates_to_bound_native_sampler():
    seen = []
    invocation = object()
    sampler = N(run_accepted=lambda inv, tids, drafts: seen.append((inv, tids, drafts)) or {'typed': tids})
    cache = N(model_runner=N(_omni_numerical_sampler=sampler))
    tids = torch.tensor([4, 5])
    result = N(_omni_numerical_invocation=invocation, next_token_ids=tids,
               speculative_num_draft_tokens=3, output_tensor_dict=None)
    write_accepted_feedback(cache, N(reqs=[object()]), result)
    assert seen == [(invocation, tids, 3)]
    assert result.output_tensor_dict == {'typed': tids}
    with pytest.raises(RuntimeError, match='original numerical invocation'):
        write_accepted_feedback(cache, N(reqs=[object()]), N(next_token_ids=tids, speculative_num_draft_tokens=3))
    with pytest.raises(RuntimeError, match='startup-bound numerical sampler'):
        write_accepted_feedback(N(model_runner=N()), N(reqs=[object()]), result)


def test_async_compute_contract_is_rejected():
    async def callback(tokens,positions): return {}
    with pytest.raises(TypeError,match='synchronous'):
        TokenLocalFeedback(callback,lambda ids,pos:{})
