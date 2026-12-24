"""External metadata stays isolated and survives the real 0.5.21 IPC codec."""
from array import array

import msgspec
import pytest
import torch

from sglang.srt.integration.metadata import copy_metadata, output_metadata
from sglang.srt.managers.io_struct import (
    GenerateReqInput, TokenizedGenerateReqInput, msgpack_decode, msgpack_encode,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams


def tokenized(metadata=None):
    return TokenizedGenerateReqInput(
        input_text='', input_ids=array('q', [1, 2]), input_embeds=None,
        mm_inputs=None, token_type_ids=None, sampling_params=SamplingParams(),
        return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
        token_ids_logprob=None, stream=False, input_extra_infos=metadata,
    )


def test_parallel_samples_follow_prompt_order_and_isolate_containers():
    tensor = torch.tensor([4])
    source = [{'i': i, 'nested': ([i], tensor)} for i in range(2)]
    req = GenerateReqInput(input_ids=[[1], [2]], sampling_params={'n': 3}, input_extra_infos=source)
    req.normalize_batch_and_arguments()
    assert [req[i].input_extra_infos['i'] for i in range(6)] == [0, 1, 0, 1, 0, 1]
    req[0].input_extra_infos['nested'][0].append(8)
    assert req[2].input_extra_infos['nested'][0] == [0]
    assert source[0]['nested'][0] == [0]
    assert all(req[i].input_extra_infos['nested'][1] is tensor for i in range(6))


@pytest.mark.parametrize('metadata', [[], 1, 'invalid'])
def test_single_rejects_invalid_metadata(metadata):
    req = GenerateReqInput(input_ids=[1], input_extra_infos=metadata)
    with pytest.raises(ValueError):
        req.normalize_batch_and_arguments()


def test_batch_length_checked_before_expansion():
    req = GenerateReqInput(input_ids=[[1], [2]], input_extra_infos=[{}])
    with pytest.raises(ValueError, match='batch size'):
        req.normalize_batch_and_arguments()


def test_cycle_through_tuple_rejected_but_shared_leaves_preserved():
    values = []
    values.append((values,))
    with pytest.raises(ValueError, match='cyclic'):
        copy_metadata({'values': values})
    leaf = object()
    assert copy_metadata({'a': leaf, 'b': (leaf,)})['b'][0] is leaf


def test_msgpack_double_hop_and_tensor_roundtrip(monkeypatch):
    from sglang.srt.managers import io_struct
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", False)
    req = tokenized({'native_descriptor': b'capability', 'tensor': torch.tensor([3, 5])})
    req.wrap_pickle_fields()
    for _ in range(2):
        req = msgpack_decode(msgpack_encode(req))
    req.unwrap_pickle_fields()
    assert req.input_extra_infos['native_descriptor'] == b'capability'
    assert torch.equal(req.input_extra_infos['tensor'], torch.tensor([3, 5]))


def test_shorter_upstream_wire_defaults_to_no_metadata():
    req = tokenized()
    req.wrap_pickle_fields()
    wire = msgspec.msgpack.decode(msgpack_encode(req))
    del wire[-2:]  # Old sender omits both external defaulted tail fields.
    decoded = msgpack_decode(msgspec.msgpack.encode(wire))
    decoded.unwrap_pickle_fields()
    assert decoded.input_extra_infos is None
    assert decoded.input_ids == array('q', [1, 2])


def test_req_and_output_snapshot_do_not_share_mutable_metadata():
    source = {'nested': [2]}
    req = Req('r', None, [1], SamplingParams(), input_extra_infos=source)
    req.input_extra_infos['nested'].append(3)
    assert source == {'nested': [2]}
    other = Req('s', None, [1], SamplingParams())
    tensor = torch.tensor([8])
    req.output_extra_info = {'chunks': [1], 'tensor': tensor}
    snapshot = output_metadata([other, req])
    req.output_extra_info['chunks'].append(2)
    assert snapshot[0] is None
    assert snapshot[1]['chunks'] == [1]
    assert snapshot[1]['tensor'] is tensor
    assert output_metadata([other]) is None


def test_native_preparation_state_is_local_and_not_an_ipc_field(monkeypatch):
    from sglang.srt.managers import io_struct
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", False)
    req = tokenized({'native_descriptor': b'capability'})
    req._omni_prepare_complete = True
    req.native_guard = object()
    req.wrap_pickle_fields()
    decoded = msgpack_decode(msgpack_encode(req))
    decoded.unwrap_pickle_fields()
    assert decoded.input_extra_infos == {'native_descriptor': b'capability'}
    assert not hasattr(decoded, '_omni_prepare_complete')
    assert not hasattr(decoded, 'native_guard')


def test_broadcast_metadata_has_one_container_copy_per_prompt():
    opaque = object()
    source = {'omni_flow': {'slots': []}, 'opaque': opaque}
    req = GenerateReqInput(text=['first', 'second'], input_extra_infos=source)
    req.normalize_batch_and_arguments()
    req.input_extra_infos[0]['omni_flow']['slots'].append(3)
    assert req.input_extra_infos[1]['omni_flow']['slots'] == []
    assert source['omni_flow']['slots'] == []
    assert all(item['opaque'] is opaque for item in req.input_extra_infos)


def test_admission_error_survives_actual_codec_without_resource_init():
    req = tokenized()
    req.omni_admission_error = 'group cannot fit a worker'
    req.wrap_pickle_fields()
    decoded = msgpack_decode(msgpack_encode(req))
    decoded.unwrap_pickle_fields()
    assert decoded.omni_admission_error == req.omni_admission_error
    assert decoded.input_extra_infos is None
