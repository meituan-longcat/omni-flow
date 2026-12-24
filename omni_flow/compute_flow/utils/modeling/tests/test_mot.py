import pytest
import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling.mot import route_module_select


class _CountingRoute(nn.Module):
    def __init__(self, increment: float) -> None:
        super().__init__()
        self.increment = increment
        self.seen_rows = 0

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.seen_rows += int(value.shape[0])
        return value + self.increment


class _TupleRoute(nn.Module):
    def __init__(self, width: int, increment: float) -> None:
        super().__init__()
        self.width = width
        self.increment = increment

    def forward(self, value: torch.Tensor):
        output = value[:, : self.width] + self.increment
        return output, None


def test_route_module_select_computes_only_assigned_rows() -> None:
    ordinary = _CountingRoute(1.0)
    generation = _CountingRoute(10.0)
    value = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    mask = torch.tensor([False, True, True, False])

    result = route_module_select(mask, ordinary, generation, value)

    torch.testing.assert_close(
        result,
        value + torch.tensor([1.0, 10.0, 10.0, 1.0]).reshape(-1, 1),
    )
    assert ordinary.seen_rows == 2
    assert generation.seen_rows == 2


def test_route_module_select_skips_empty_route() -> None:
    ordinary = _CountingRoute(1.0)
    generation = _CountingRoute(10.0)
    value = torch.zeros((3, 2))

    result = route_module_select(
        torch.ones(3, dtype=torch.bool), ordinary, generation, value
    )

    torch.testing.assert_close(result, torch.full_like(value, 10.0))
    assert ordinary.seen_rows == 0
    assert generation.seen_rows == 3


def test_route_module_select_supports_parallel_linear_tuple_output() -> None:
    value = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    result = route_module_select(
        torch.tensor([False, True, False, True]),
        _TupleRoute(2, 1.0),
        _TupleRoute(2, 10.0),
        value,
    )
    expected = value[:, :2] + torch.tensor(
        [1.0, 10.0, 1.0, 10.0]
    ).reshape(-1, 1)
    torch.testing.assert_close(result, expected)


def test_route_module_select_rejects_incomplete_reused_partition() -> None:
    value = torch.zeros((3, 2))
    with pytest.raises(ValueError, match="cover every value row"):
        route_module_select(
            torch.tensor([False, True, True]),
            _CountingRoute(1.0),
            _CountingRoute(10.0),
            value,
            route_indices=(torch.tensor([0]), torch.tensor([1])),
        )


def test_route_module_select_rejects_duplicate_reused_rows() -> None:
    value = torch.zeros((3, 2))
    with pytest.raises(ValueError, match="match the route mask"):
        route_module_select(
            torch.tensor([False, True, True]),
            _CountingRoute(1.0),
            _CountingRoute(10.0),
            value,
            route_indices=(torch.tensor([0]), torch.tensor([1, 1])),
        )


def test_route_module_select_rejects_non_row_preserving_module() -> None:
    class DropsRow(nn.Module):
        def forward(self, value):
            return value[:-1]

    with pytest.raises(ValueError, match="preserve its assigned rows"):
        route_module_select(
            torch.ones(3, dtype=torch.bool),
            _CountingRoute(1.0),
            DropsRow(),
            torch.zeros((3, 2)),
        )


def test_continuous_rotary_preserves_forward_across_module_to():
    from omni_flow.compute_flow.utils.modeling.mot import ContinuousMRotaryEmbedding
    rotary = ContinuousMRotaryEmbedding(12, 10000.0, (2, 2, 2))
    positions = torch.arange(3, dtype=torch.float32)
    query = torch.arange(36, dtype=torch.float32).reshape(3, 12)
    key = query + 1
    before = rotary(positions, query, key)
    assert rotary.to(device="cpu") is rotary
    after = rotary(positions, query, key)
    for expected, actual in zip(before, after):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_continuous_rotary_supports_standard_module_dtype_conversion():
    from omni_flow.compute_flow.utils.modeling.mot import ContinuousMRotaryEmbedding
    rotary = ContinuousMRotaryEmbedding(12, 10000.0, (2, 2, 2))
    rotary.to(dtype=torch.float64)
    assert rotary.inv_freq.dtype == torch.float64
    query = torch.arange(36, dtype=torch.float64).reshape(3, 12)
    key = query + 1
    rotated_query, rotated_key = rotary(torch.zeros(3), query, key)
    # A zero position is the identity rotation, independent of implementation.
    torch.testing.assert_close(rotated_query, query, rtol=0, atol=0)
    torch.testing.assert_close(rotated_key, key, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 6), (4, 6), (4, 2, 3), (4,)])
def test_route_capture_replays_changed_masks_and_inputs(dtype, shape):
    from omni_flow.compute_flow.utils.modeling.mot import _RouteRowPartition
    value = torch.arange(torch.tensor(shape).prod().item(), device="cuda", dtype=dtype).reshape(shape)
    mask = torch.zeros(shape[0], device="cuda", dtype=torch.bool)
    ordinary, generation = _CountingRoute(1), _CountingRoute(4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            route_module_select(mask, ordinary, generation, value)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        partition = _RouteRowPartition.from_mask(mask)
        assert partition is None
        output = route_module_select(
            mask, ordinary, generation, value,
            route_indices=partition, capture_row_independent=True,
        )
    for mode in (0, 1, 2, 0):
        value.add_(1)
        mask.copy_(torch.arange(shape[0], device="cuda") % 2 == 0)
        if mode != 2:
            mask.fill_(bool(mode))
        expected = route_module_select(mask, ordinary, generation, value)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA route contract")
def test_route_capture_requires_row_independence_and_rejects_stale_partition(monkeypatch):
    from omni_flow.compute_flow.utils.modeling.mot import _RouteRowPartition
    value = torch.zeros((4, 2), device="cuda")
    mask = torch.zeros(4, dtype=torch.bool, device="cuda")
    partition = _RouteRowPartition.from_mask(mask)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="row-independent"):
        route_module_select(mask, _CountingRoute(1), _CountingRoute(4), value)
    with pytest.raises(ValueError, match="explicit row indices"):
        route_module_select(
            mask, _CountingRoute(1), _CountingRoute(4), value,
            route_indices=partition, capture_row_independent=True,
        )
    with pytest.raises(ValueError, match="preserve its assigned rows"):
        route_module_select(
            mask, _CountingRoute(1), lambda rows: rows[:1], value,
            capture_row_independent=True,
        )
