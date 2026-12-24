import pytest
import torch

from omni_flow.compute_flow.llm.positions import write_position_rows_


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("length", [0, 1, 5])
@pytest.mark.parametrize("axes", [1, 3, 5])
def test_position_rows_preserve_strides_and_unselected_rows(device, length, axes):
    storage = torch.full((axes, 12), -99, device=device, dtype=torch.int64)
    view = storage.t()
    bases = [7 + axis * 19 for axis in range(axes)]
    write_position_rows_(view, bases, start=4, row_offset=2, length=length)
    expected = torch.full((12, axes), -99, dtype=torch.int64)
    expected[2:2 + length] = torch.tensor(bases).view(1, -1) + torch.arange(4, 4 + length).view(-1, 1)
    assert torch.equal(view.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_position_rows_use_current_stream_and_support_graph_replay():
    stream = torch.cuda.Stream()
    output = torch.empty((6, 3), device="cuda", dtype=torch.int64)
    with torch.cuda.stream(stream):
        write_position_rows_(output, [3, 9, 21], start=2, row_offset=0, length=6)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        write_position_rows_(output, [3, 9, 21], start=2, row_offset=0, length=6)
    with torch.cuda.stream(stream):
        output.zero_()
        graph.replay()
    stream.synchronize()
    expected = torch.tensor([3, 9, 21]).view(1, 3) + torch.arange(2, 8).view(-1, 1)
    assert torch.equal(output.cpu(), expected)
