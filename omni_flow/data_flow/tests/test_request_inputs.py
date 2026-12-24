import pytest
import torch

from omni_flow.data_flow.client.protocol import request_inputs


def test_current_rows_do_not_resolve_history():
    destination = torch.empty((3, 2), dtype=torch.int64)
    request_inputs.copy_pinned_input_tensors(
        object(), pinned_fields={},
        inputs={"positions": torch.tensor([[1, 2], [3, 4], [5, 6]])},
        input_start_len=4, destinations={"positions": destination},
        start=4, length=3, session_id="s", req_id="r",
    )
    assert destination.tolist() == [[1, 2], [3, 4], [5, 6]]


def test_missing_rows_use_already_materialized_history():
    history = torch.arange(12, dtype=torch.int64).reshape(6, 2)
    destination = torch.empty((4, 2), dtype=torch.int64)
    request_inputs.copy_pinned_input_tensors(
        object(), pinned_fields={"positions": history},
        inputs={"positions": torch.tensor([[40, 41], [42, 43]])},
        input_start_len=4, destinations={"positions": destination},
        start=2, length=4, session_id="s", req_id="r",
    )
    assert destination.tolist() == [[4, 5], [6, 7], [40, 41], [42, 43]]


def test_missing_field_fails_without_requery():
    with pytest.raises(RuntimeError, match="lacks fields"):
        request_inputs.copy_pinned_input_tensors(
            object(), pinned_fields={},
            inputs={}, input_start_len=3,
            destinations={"positions": torch.empty(2)},
            start=1, length=2, session_id="s", req_id="r",
        )


def test_current_sparse_holes_fill_existing_target_without_host_tensor(monkeypatch):
    destination = torch.full((5, 2), 93.)
    current = dict(rows=4, dtype='float32', post_shape=[2], segments=[
        dict(offset=1, tensor=torch.full((1, 2), 7.))])
    monkeypatch.setattr(torch, 'zeros', lambda *a, **kw: pytest.fail('allocated zero payload'))
    request_inputs.copy_pinned_input_tensors(object(),
        pinned_fields={'feature': torch.full((2, 2), 9.)},
        inputs={'feature': current}, input_start_len=2,
        destinations={'feature': destination}, start=1, length=5,
        session_id='s', req_id='r')
    assert destination.tolist() == [[9., 9.], [0., 0.], [7., 7.], [0., 0.], [0., 0.]]
