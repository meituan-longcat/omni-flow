"""Direct-forward side inputs survive the actual eager batch reconstruction."""

from dataclasses import replace
import pytest
import torch
from sglang.srt.model_executor.cuda_graph_buffer_registry import CudaGraphBufferRegistry
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from types import SimpleNamespace
from unittest.mock import Mock
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

@pytest.mark.parametrize('use_registry', [False, True])
def test_eager_batch_preserves_borrowed_side_inputs_without_stale_reuse(use_registry):
    tensor = torch.arange(3)
    payload = {'features': tensor, 'layout': 'opaque'}
    batch = ForwardBatch(ForwardMode.EXTEND, 1, tensor, tensor[:1], tensor[:1], tensor, 3,
                         extra=payload, request_cache_input=payload)
    registry = CudaGraphBufferRegistry(device=torch.device('cpu'), max_bs=1, max_num_tokens=3)
    def view(batch):
        return registry.extract_buffer(padded_bs=1, padded_num_tokens=3,
                                       forward_batch_template=batch) if use_registry else replace(batch)
    copied = view(batch)
    assert copied is not batch
    assert copied.extra is payload
    assert copied.extra['features'] is tensor
    assert copied.request_cache_input is payload
    fresh = view(replace(batch, extra=None, request_cache_input=None))
    assert fresh.extra is None and fresh.request_cache_input is None


# Request selection must preserve the flattened .21 forward inputs.


def batch():
    reqs = [SimpleNamespace(return_logprob=False, grammar=None,
                            return_hidden_states_mode=CaptureHiddenMode.NULL,
                            sampling_params=SimpleNamespace(custom_params=None, top_k=-1),
                            get_group_specs=lambda: (None, None)) for _ in range(3)]
    result = ScheduleBatch(reqs=reqs, device='cpu', model_config=SimpleNamespace(is_encoder_decoder=False),
        forward_mode=ForwardMode.EXTEND, sampling_info=Mock(),
        req_pool_indices=torch.tensor([10, 11, 12]), req_pool_indices_cpu=torch.tensor([10, 11, 12]),
        seq_lens=torch.tensor([7, 9, 8]), seq_lens_cpu=torch.tensor([7, 9, 8]),
        orig_seq_lens=torch.tensor([7, 9, 8]), prefix_lens=[5, 6, 7],
        extend_lens=[2, 3, 1], extend_logprob_start_lens=[1, 1, 0], extend_num_tokens=6,
        input_ids=torch.tensor([10, 11, 20, 21, 22, 30]),
        out_cache_loc=torch.tensor([40, 41, 50, 51, 52, 60]),
        input_embeds=torch.arange(12).reshape(6, 2),
        extend_input_logprob_token_ids=torch.tensor([100,101,102,103]))
    result.token_type_ids = torch.tensor([1,1,2,2,2,3])
    result.dimensions = [128,256,512]
    return result


def test_real_filter_reorders_flattened_inputs_and_request_slots():
    value = batch()
    value.filter_batch(keep_indices=[2, 0])
    assert value.req_pool_indices.tolist() == [12, 10]
    assert value.req_pool_indices_cpu.tolist() == [12, 10]
    assert value.input_ids.tolist() == [30, 10, 11]
    assert value.out_cache_loc.tolist() == [60, 40, 41]
    assert value.extend_lens == [1, 2]
    assert value.extend_num_tokens == 3
    assert value.extend_input_logprob_token_ids.tolist() == [103, 100]
    assert value.dimensions == [512, 128]
    assert value.token_type_ids.tolist() == [3, 1, 1]


def test_same_size_permutation_is_not_mistaken_for_identity():
    value = batch()
    value.filter_batch(keep_indices=[2, 1, 0])
    assert value.input_ids.tolist() == [30, 20, 21, 22, 10, 11]
    assert value.req_pool_indices.tolist() == [12, 11, 10]


def test_invalid_or_partial_group_selection_rejects_before_mutation():
    value = batch()
    for req in value.reqs[:2]:
        req.get_group_specs = lambda: ('pair', 2)
    for selected in ([0, 2], [0, 0], [-1]):
        with pytest.raises(ValueError):
            value.filter_batch(keep_indices=selected)
    assert value.input_ids.tolist() == [10, 11, 20, 21, 22, 30]
    value.filter_batch(keep_indices=[0, 1])
    assert len(value.reqs) == 2
