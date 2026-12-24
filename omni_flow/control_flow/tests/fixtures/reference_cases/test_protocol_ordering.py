from __future__ import annotations

from dataclasses import dataclass

import pytest

from omni_flow.control_flow.protocol.ids import PathToken
from omni_flow.control_flow.protocol.ordering import (
    PathOrder,
    PathOrderingError,
    compare_paths,
    longest_common_prefix,
    stable_topological_sort,
)


def _token(node: str, ordinal: int, suffix: str = "") -> PathToken:
    return PathToken(node, f"activation-{node}-{ordinal}{suffix}", ordinal, f"event-{node}-{ordinal}{suffix}")


def test_structural_lcp_uses_full_token_identity() -> None:
    a = _token("A", 0)
    b0 = _token("B", 0)
    b1 = _token("B", 1)
    assert longest_common_prefix(((a, b0), (a, b1))) == (a,)
    assert longest_common_prefix(((a,), ())) == ()
    assert longest_common_prefix(()) == ()

    same_display_different_identity = _token("A", 0, "-other")
    assert longest_common_prefix(((a,), (same_display_different_identity,))) == ()


def test_path_partial_order_only_compares_identical_node_shapes() -> None:
    a0b1 = (_token("A", 0), _token("B", 1))
    a0b2 = (_token("A", 0), _token("B", 2))
    a0c0 = (_token("A", 0), _token("C", 0))
    a0 = (_token("A", 0),)
    assert compare_paths(a0b1, a0b2) is PathOrder.BEFORE
    assert compare_paths(a0b2, a0b1) is PathOrder.AFTER
    assert compare_paths(a0b1, a0c0) is PathOrder.INCOMPARABLE
    assert compare_paths(a0b1, a0) is PathOrder.INCOMPARABLE


def test_paths_with_same_shape_and_ordinals_are_order_equivalent() -> None:
    first = (_token("A", 0, "-first"), _token("B", 1, "-first"))
    second = (_token("A", 0, "-second"), _token("B", 1, "-second"))
    assert compare_paths(first, second) is PathOrder.EQUIVALENT


@dataclass(frozen=True)
class _Arrived:
    name: str
    path: tuple[PathToken, ...]
    arrival_index: int


def test_stable_topological_sort_enforces_comparable_paths() -> None:
    later_arrival_but_earlier_path = _Arrived("a0", (_token("A", 0),), 5)
    early_arrival_but_later_path = _Arrived("a1", (_token("A", 1),), 0)
    result = stable_topological_sort(
        [early_arrival_but_later_path, later_arrival_but_earlier_path],
        path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.name for item in result] == ["a0", "a1"]


def test_stable_topological_sort_preserves_arrival_for_incomparable_paths() -> None:
    values = [
        _Arrived("B", (_token("B", 0),), 2),
        _Arrived("A", (_token("A", 0),), 0),
        _Arrived("C-longer", (_token("C", 0), _token("D", 0)), 1),
    ]
    result = stable_topological_sort(
        values,
        path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.name for item in result] == ["A", "C-longer", "B"]


def test_stable_topological_sort_waits_for_an_entire_ordinal_layer() -> None:
    values = [
        _Arrived("later-0", (_token("A", 1, "-later-0"),), 0),
        _Arrived("earlier-1", (_token("A", 0, "-earlier-1"),), 8),
        _Arrived("later-1", (_token("A", 1, "-later-1"),), 1),
        _Arrived("earlier-0", (_token("A", 0, "-earlier-0"),), 9),
    ]
    result = stable_topological_sort(
        values,
        path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.name for item in result] == [
        "earlier-1", "earlier-0", "later-0", "later-1"
    ]


def test_stable_topological_sort_uses_complete_ordinal_vectors_and_global_ready_order() -> None:
    values = [
        _Arrived("a-late", (_token("A", 1), _token("B", 0)), 0),
        _Arrived("b-first", (_token("C", 0),), 1),
        _Arrived("a-first", (_token("A", 0), _token("B", 99)), 5),
        _Arrived("b-second", (_token("C", 1),), 2),
        _Arrived("a-last", (_token("A", 1), _token("B", 1)), 3),
    ]
    result = stable_topological_sort(
        values,
        path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.name for item in result] == [
        "b-first", "b-second", "a-first", "a-late", "a-last"
    ]


def test_stable_topological_sort_uses_input_position_for_equal_arrivals() -> None:
    values = [
        _Arrived("second-input", (_token("A", 0, "-second"),), 3),
        _Arrived("first-input", (_token("B", 0),), 3),
        _Arrived("third-input", (_token("A", 0, "-third"),), 3),
    ]
    result = stable_topological_sort(
        values,
        path_of=lambda item: item.path,
        arrival_index_of=lambda item: item.arrival_index,
    )
    assert [item.name for item in result] == [
        "second-input", "first-input", "third-input"
    ]


def test_stable_topological_sort_rejects_invalid_arrival_index() -> None:
    item = _Arrived("bad", (_token("A", 0),), -1)
    with pytest.raises(PathOrderingError):
        stable_topological_sort(
            [item],
            path_of=lambda value: value.path,
            arrival_index_of=lambda value: value.arrival_index,
        )
