import pytest
import torch
from torch import nn

from omni_flow.compute_flow.llm.modeling.modeling_mot import route_module_select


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
