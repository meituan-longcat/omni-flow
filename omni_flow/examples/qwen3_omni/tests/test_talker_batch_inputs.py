"""Talker auxiliary inputs cross the production native owned-input boundary."""
import pytest
import torch

from omni_flow.examples.qwen3_omni.role_impl.talker import Qwen3OmniTalkerRole
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_MROPE_POSITIONS_KEY, TALKER_THINKER_TOKEN_IDS_KEY,
    TALKER_THINKER_HIDDEN_KEY, TALKER_CODEC_TOKEN_IDS_KEY, TALKER_INPUT_MODE_KEY,
)
from omni_flow.examples.qwen3_vl.tests.native_join_fixture import native_join, tensor


@pytest.mark.parametrize('rows', [1, 31, 64, 65])
def test_aux_native_values_order_shape_and_request_owner(tmp_path, rows):
    # Include a non-contiguous source and both sides of the page-sized row
    # boundary. Dtypes match the Talker's actual startup schema.
    inputs = {
        TALKER_MROPE_POSITIONS_KEY: torch.arange(rows * 3).reshape(rows, 3),
        TALKER_THINKER_TOKEN_IDS_KEY: torch.arange(rows, dtype=torch.int32).reshape(rows, 1),
        TALKER_THINKER_HIDDEN_KEY: (
            torch.arange(rows * 4).reshape(4, rows).t().to(torch.bfloat16) / 3
        ),
        TALKER_CODEC_TOKEN_IDS_KEY: torch.full((rows, 1), -1, dtype=torch.int32),
        TALKER_INPUT_MODE_KEY: torch.full((rows, 1), 2, dtype=torch.int32),
    }
    expected = {name: value.clone() for name, value in inputs.items()}
    fields = [dict(name=name, dtype={torch.int64: 'i64', torch.int32: 'i32',
                                    torch.bfloat16: 'bf16'}[value.dtype],
                   post_shape=[value.shape[1]]) for name, value in inputs.items()]
    backend = object.__new__(Qwen3OmniTalkerRole)
    with native_join(tmp_path, backend=backend, direct_fields=fields,
                     context_len=128, with_history=False) as join:
        join.open(dict(full_text_ids=list(range(rows)), max_new_tokens=1,
                       **{name: tensor(value, str(value.dtype)) for name, value in inputs.items()}))
        flow = join.receive()
        assert set(flow['native_input_views']) == set(inputs)
        # The request owns real resource grants, not an inline Python tensor
        # alias. Mutating the original input cannot modify the admitted bytes.
        for name in inputs:
            descriptor = flow['native_input_views'][name]['segments'][0]['tensor']
            assert '__native_consumers__' in descriptor
        for value in inputs.values():
            value.zero_()
        with join.fields() as values:
            for name, expected_value in expected.items():
                value = values[name]
                actual = torch.cat([segment['tensor'] for segment in value['segments']])
                assert actual.device.type == 'cpu'
                assert actual.dtype == expected_value.dtype
                assert actual.shape == expected_value.shape
                torch.testing.assert_close(actual, expected_value, rtol=0, atol=0)
                del actual
