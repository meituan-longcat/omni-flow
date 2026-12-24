from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.utils.request_inputs import materialize_condition_inputs
from omni_flow.data_flow.client.protocol import sequence


@pytest.mark.parametrize("start,stored,current,expected", [
    (0, torch.tensor([[7], [8]]), [11, 12], [11, 12]),
    (0, torch.empty((0, 0), dtype=torch.int64), [11, 12], [11, 12]),
    (2, torch.tensor([[7], [8], [9], [10]]), [11, 12], None),
])
def test_condition_copy_preserves_scalar_history_rows(monkeypatch, start, stored, current, expected):
    io = SimpleNamespace(provider=object(), _provider_call=lambda *args: None)
    monkeypatch.setattr(sequence, "sequence_io", lambda manager: io)
    program = materialize_condition_inputs.steps(object(),
        values={"input_start_len": start, "ids": torch.tensor(current)},
        field_map={"history_ids": "ids"}, end=start + len(current), device="cpu",
        session_id="session", req_id="request")
    if expected is None:
        with pytest.raises(ValueError, match="input_start_len == 0"):
            next(program)
        return
    with pytest.raises(StopIteration) as done:
        next(program)
    assert done.value.value["ids"].tolist() == expected


@pytest.mark.parametrize('start,length,expected', [
    (8, 10, [(8, 10, None), (10, 11, [0.]), (11, 13, [4., 5.]),
             (13, 15, [0., 0.]), (15, 16, [7.]), (16, 18, None)]),
    (12, 3, [(12, 13, [5.]), (13, 15, [0., 0.])]),
])
def test_segment_offsets_holes_and_missing_extent(start, length, expected):
    from omni_flow.compute_flow.utils.request_inputs import input_segments
    value = {'rows': 6, 'dtype': 'float32', 'post_shape': [1], 'segments': [
        {'offset': 5, 'tensor': torch.tensor([[7.]])},
        {'offset': 1, 'tensor': torch.tensor([[4.], [5.]])}]}
    actual = [(left, right, None if tensor is None else tensor.flatten().tolist())
              for left, right, tensor in input_segments({'x': value}, 10, 'x', start, length)]
    assert actual == expected


def test_segment_overlap_is_not_silently_overwritten():
    from omni_flow.compute_flow.utils.request_inputs import input_segments
    value = {'rows': 4, 'dtype': 'float32', 'post_shape': [1], 'segments': [
        {'offset': 1, 'tensor': torch.ones(2, 1)}, {'offset': 2, 'tensor': torch.ones(1, 1)}]}
    with pytest.raises(ValueError, match='overlapping'):
        list(input_segments({'x': value}, 0, 'x', 0, 4))


def test_history_omission_never_allocates_zero_tensor(monkeypatch):
    from omni_flow.compute_flow.utils.request_inputs import input_segments
    value = {"rows": 4, "dtype": "float32", "post_shape": [1],
             "segments": [{"offset": 2, "tensor": torch.tensor([[7.]])}]}
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: pytest.fail("history hole allocated zeros"))
    actual = list(input_segments({"x": value}, 0, "x", 0, 4, skip_omitted=True))
    assert [(left, right) for left, right, _ in actual] == [(2, 3)]
    assert actual[0][2].item() == 7


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_deferred_current_holes_fill_destination_without_host_payload(monkeypatch, device):
    from omni_flow.compute_flow.utils.request_inputs import input_segments, ZeroInput
    value = dict(rows=8, dtype="float32", post_shape=[2], segments=[
        dict(offset=3, tensor=torch.full((2, 2), 7., device=device))])
    target = torch.full((10, 2), 93., device=device)
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: pytest.fail("allocated zero payload"))
    pieces = list(input_segments({"x": value}, 4, "x", 3, 10, defer_zeros=True))
    assert pieces[0] == (3, 4, None) and pieces[-1] == (12, 13, None)
    for left, right, source in pieces[1:-1]:
        destination = target[left-3:right-3]
        if isinstance(source, ZeroInput):
            source.copy_to(destination)
        else:
            destination.copy_(source)
    assert target[:, 0].tolist() == [93., 0., 0., 0., 7., 7., 0., 0., 0., 93.]
    with pytest.raises(ValueError, match="incompatible"):
        ZeroInput((2, 2)).copy_to(target[:1])
    history = list(input_segments({"x": value}, 4, "x", 4, 8,
                                  skip_omitted=True, defer_zeros=True))
    assert [(left, right) for left, right, _ in history] == [(7, 9)]


def test_condition_materializer_accepts_current_offset_segments(monkeypatch):
    io = SimpleNamespace(provider=object(), _provider_call=lambda *args: None)
    monkeypatch.setattr(sequence, "sequence_io", lambda manager: io)
    current = {"rows": 3, "dtype": "float32", "post_shape": [2], "segments": [
        {"offset": 1, "tensor": torch.tensor([[7., 8.], [9., 10.]])}]}
    program = materialize_condition_inputs.steps(object(),
        values={"input_start_len": 0, "emb": current}, field_map={"history_emb": "emb"},
        end=3, device="cpu", session_id="session", req_id="request")
    with pytest.raises(StopIteration) as done:
        next(program)
    torch.testing.assert_close(done.value.value["emb"],
        torch.tensor([[0., 0.], [7., 8.], [9., 10.]]))
