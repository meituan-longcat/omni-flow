"""Structured token-path folding and partial ordering."""

from __future__ import annotations

import heapq
from enum import Enum
from typing import Callable, Iterable, List, Sequence, TypeVar

from .ids import PathToken, TokenPath, as_token_path


class PathOrder(str, Enum):
    BEFORE = "BEFORE"
    AFTER = "AFTER"
    EQUIVALENT = "EQUIVALENT"
    INCOMPARABLE = "INCOMPARABLE"


class PathOrderingError(ValueError):
    """Raised when inputs cannot form a valid path partial order."""


def longest_common_prefix(paths: Iterable[Sequence[PathToken]]) -> TokenPath:
    """Return the structural LCP of all paths.

    An empty iterable and any collection containing an empty path both have an
    empty LCP.  Tokens are compared by full dataclass equality, not by display
    names or node-only prefixes.
    """

    iterator = iter(paths)
    try:
        prefix = as_token_path(next(iterator))
    except StopIteration:
        return ()

    for raw_path in iterator:
        path = as_token_path(raw_path)
        common_length = 0
        for left, right in zip(prefix, path):
            if left != right:
                break
            common_length += 1
        prefix = prefix[:common_length]
        if not prefix:
            return ()
    return prefix


def compare_paths(left: Sequence[PathToken], right: Sequence[PathToken]) -> PathOrder:
    """Compare paths using the ABC ordering partial order.

    Paths are comparable only when their complete node-key shapes match.  For
    matching shapes, yield ordinals are compared lexicographically from outer
    to inner.  Equal ordinal vectors are equivalent for ordering purposes even
    when their hidden activation identities differ.
    """

    lhs = as_token_path(left)
    rhs = as_token_path(right)
    if len(lhs) != len(rhs):
        return PathOrder.INCOMPARABLE
    if tuple(token.node_key for token in lhs) != tuple(token.node_key for token in rhs):
        return PathOrder.INCOMPARABLE

    lhs_ordinals = tuple(token.yield_ordinal for token in lhs)
    rhs_ordinals = tuple(token.yield_ordinal for token in rhs)
    if lhs_ordinals < rhs_ordinals:
        return PathOrder.BEFORE
    if lhs_ordinals > rhs_ordinals:
        return PathOrder.AFTER
    return PathOrder.EQUIVALENT


def path_precedes(left: Sequence[PathToken], right: Sequence[PathToken]) -> bool:
    return compare_paths(left, right) is PathOrder.BEFORE


_T = TypeVar("_T")


def stable_topological_sort(
    items: Iterable[_T],
    *,
    path_of: Callable[[_T], Sequence[PathToken]] | None = None,
    arrival_index_of: Callable[[_T], int] | None = None,
) -> List[_T]:
    """Order comparable paths and stably retain arrival order otherwise.

    Paths with different complete node-key shapes are incomparable.  Within a
    shape, equal ordinal vectors form one layer and layers are totally ordered.
    A later layer must wait for *all* items in the preceding layer, so a layer
    completion barrier has exactly the same transitive precedence as the former
    all-pairs Kahn graph without materialising its quadratic edge set.  The
    global ready heap preserves the historical arrival-index/input-position
    tie-break across unrelated shapes.
    """

    values = list(items)
    if path_of is None:
        path_of = lambda item: item  # type: ignore[return-value]
    if arrival_index_of is None:
        arrival_index_of = lambda item: getattr(item, "arrival_index")

    layers_by_shape: dict[
        tuple[str, ...], dict[tuple[int, ...], list[int]]
    ] = {}
    arrival_indices: list[int] = []
    for item_index, item in enumerate(values):
        path = as_token_path(path_of(item))
        arrival_index = arrival_index_of(item)
        if (
            isinstance(arrival_index, bool)
            or not isinstance(arrival_index, int)
            or arrival_index < 0
        ):
            raise PathOrderingError("arrival indexes must be non-negative integers")
        arrival_indices.append(arrival_index)
        shape = tuple(token.node_key for token in path)
        ordinals = tuple(token.yield_ordinal for token in path)
        layers_by_shape.setdefault(shape, {}).setdefault(ordinals, []).append(item_index)

    ordered_layers = {
        shape: [layers[ordinals] for ordinals in sorted(layers)]
        for shape, layers in layers_by_shape.items()
    }
    remaining_by_shape = {
        shape: [len(layer) for layer in layers]
        for shape, layers in ordered_layers.items()
    }
    ready: list[tuple[int, int, tuple[str, ...], int]] = []

    def release_layer(shape: tuple[str, ...], layer_index: int) -> None:
        for item_index in ordered_layers[shape][layer_index]:
            heapq.heappush(
                ready, (arrival_indices[item_index], item_index, shape, layer_index)
            )

    for shape in ordered_layers:
        release_layer(shape, 0)

    result: list[_T] = []
    while ready:
        _, item_index, shape, layer_index = heapq.heappop(ready)
        result.append(values[item_index])
        remaining_by_shape[shape][layer_index] -= 1
        if remaining_by_shape[shape][layer_index] == 0:
            next_layer = layer_index + 1
            if next_layer < len(ordered_layers[shape]):
                release_layer(shape, next_layer)

    if len(result) != len(values):  # Defensive guard for future state changes.
        raise PathOrderingError("path precedence layers could not be released")
    return result

__all__ = [
    "PathOrder",
    "PathOrderingError",
    "compare_paths",
    "longest_common_prefix",
    "path_precedes",
    "stable_topological_sort",
]
