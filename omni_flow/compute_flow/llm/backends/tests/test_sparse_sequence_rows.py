"""Regression reproducer: held input must preserve segmented logical rows."""
import torch
from omni_flow.data_flow.client.protocol.sequence_schema import concat_segmented_sequence_rows


def test_first_segmented_append_preserves_logical_rows_and_tensor():
    tensor = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    source = dict(rows=12, dtype='float32', post_shape=[2],
                  segments=[dict(offset=5, tensor=tensor)])
    actual = concat_segmented_sequence_rows(None, source)
    assert isinstance(actual, dict), f'segmented input was converted to {actual!r}'
    assert actual['rows'] == 12
    assert actual['segments'][0]['tensor'] is tensor

from omni_flow.data_flow.client.protocol.sequence_schema import (
    sequence_row_count, slice_sequence_rows, clone_sequence_rows,
    sequence_payload_tensors, SequenceSchemaError,
)
import pytest

@pytest.mark.parametrize('dense_first', [False, True])
def test_sparse_dense_join_slice_preserves_holes(dense_first):
    sparse = dict(rows=6, dtype='float32', post_shape=[2],
                  segments=[dict(offset=2, tensor=torch.ones(2, 2))])
    dense = torch.full((3, 2), 7.)
    left, right = (dense, sparse) if dense_first else (sparse, dense)
    joined = concat_segmented_sequence_rows(left, right)
    assert sequence_row_count(joined) == 9
    expected = torch.full((9, 2), float('nan'))
    if dense_first:
        expected[:3] = 7
        expected[5:7] = 1
    else:
        expected[2:4] = 1
        expected[6:] = 7
    for start, end in [(0, 9), (1, 8), (3, 6), (9, 9)]:
        part = slice_sequence_rows(joined, start, end)
        actual = torch.full((end-start, 2), float('nan'))
        for item in part['segments']:
            actual[item['offset']:item['offset']+len(item['tensor'])] = item['tensor']
        torch.testing.assert_close(actual, expected[start:end], equal_nan=True)
    cloned = clone_sequence_rows(joined)
    for original, copy in zip(sequence_payload_tensors(joined), sequence_payload_tensors(cloned)):
        assert original.data_ptr() != copy.data_ptr()
        torch.testing.assert_close(original, copy)


def test_sparse_join_rejects_schema_change():
    sparse = dict(rows=6, dtype='float32', post_shape=[2], segments=[])
    with pytest.raises(SequenceSchemaError):
        concat_segmented_sequence_rows(sparse, torch.ones(3, 3))

def test_sparse_input_publication_preserves_logical_cursor_and_remainder():
    # IO failure/receipt ownership is exercised against real MM by
    # test_publication_endpoint_observer_preserves_submission_failure.
    from omni_flow.compute_flow.llm.backends.tests.test_kv_bookkeeper_residual_batch import bookkeeping
    state = bookkeeping()
    payload = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    sparse = dict(rows=8, dtype='float32', post_shape=[2],
                  segments=[dict(offset=2, tensor=payload)])
    sent = slice_sequence_rows(sparse, 0, 4)
    remaining = slice_sequence_rows(sparse, 4, 8)
    assert sent['rows'] == 4 and sent['segments'][0]['offset'] == 2
    torch.testing.assert_close(sent['segments'][0]['tensor'], payload[:2])
    assert state.get('history_write_cursor') == 40
    state.commit_residual(None, 8, 44, 1, 0, 0, 2, False)
    assert state.get('history_write_cursor') == 44
    assert state.get('kv_session_offset') == 8
    assert remaining['rows'] == 4 and remaining['segments'][0]['offset'] == 0
    torch.testing.assert_close(remaining['segments'][0]['tensor'], payload[2:])


def test_sparse_private_tail_retains_logical_holes():
    from omni_flow.compute_flow.llm.backends.tests.test_kv_bookkeeper_residual_batch import bookkeeping
    state = bookkeeping(last_hash_ids=[5, 6, 7], pending_history_hash=8,
        history_write_cursor=5, kv_session_offset=4, _expected_history_end=8,
        _expected_kv_end=7, prefill_hash_prefix_len=1)
    sparse = dict(rows=3, dtype='float32', post_shape=[2], segments=[])
    policy = state.publication_plan(4, 0, False, True, True, 5)
    assert state.can_retain_private_tail(policy, 6, [3])
    keep = state.retain_private_tail(policy, 6, [3])
    kept = slice_sequence_rows(sparse, 0, keep)
    assert kept['rows'] == 1 and kept['segments'] == []
    assert state.get('pending_history_hash') is None
    assert (state.get('history_write_cursor'), state.get('kv_session_offset')) == (5, 4)


def test_sparse_final_flush_joins_dense_sampled_tail():
    sparse = dict(rows=8, dtype='float32', post_shape=[2], segments=[])
    sent = concat_segmented_sequence_rows(sparse, torch.tensor([[216., 217.]]))
    assert sent['rows'] == 9
    assert sent['segments'][0]['offset'] == 8
    torch.testing.assert_close(sent['segments'][0]['tensor'], torch.tensor([[216., 217.]]))

@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('dense_first', [False, True])
def test_scalar_sparse_join_accepts_natural_dense_row_view(dense_first, device):
    if device != 'cpu' and not torch.cuda.is_available():
        pytest.skip('remote CUDA verification required')
    sparse = dict(rows=2, dtype='float32', post_shape=[1],
                  segments=[dict(offset=0, tensor=torch.tensor([3., 4.], device=device))])
    dense = torch.tensor([1., 2.], device=device)
    actual = concat_segmented_sequence_rows(dense, sparse) if dense_first else concat_segmented_sequence_rows(sparse, dense)
    assert actual['rows'] == 4 and actual['post_shape'] == [1]
    result = torch.cat([part['tensor'].reshape(-1) for part in actual['segments']])
    torch.testing.assert_close(result.cpu(), torch.tensor([1.,2.,3.,4.] if dense_first else [3.,4.,1.,2.]))
