# SPDX-License-Identifier: Apache-2.0
"""Model-neutral variable-length request packing.

The scheduler orders logical rows; this module turns that order into one
padding-free physical token stream.  Model adapters remain responsible for
modality-specific tensors, but use the same offsets for indices and outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, TypeVar


class VariableBatchError(ValueError):
    """Raised when a variable-length batch cannot preserve row identity."""


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class VariableBatchLayout:
    """Deterministic map between logical rows and a concatenated token stream."""

    row_keys: tuple[str, ...]
    sequence_lengths: tuple[int, ...]
    offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.row_keys:
            raise VariableBatchError("a variable batch requires at least one row")
        if len(self.row_keys) != len(self.sequence_lengths):
            raise VariableBatchError("row keys and sequence lengths must align")
        if len(set(self.row_keys)) != len(self.row_keys):
            raise VariableBatchError("variable batch row keys must be unique")
        if any(not isinstance(key, str) or not key for key in self.row_keys):
            raise VariableBatchError("row keys must be non-empty strings")
        if any(
            isinstance(length, bool) or not isinstance(length, int) or length <= 0
            for length in self.sequence_lengths
        ):
            raise VariableBatchError("sequence lengths must be positive integers")
        expected = []
        offset = 0
        for length in self.sequence_lengths:
            expected.append(offset)
            offset += length
        if tuple(expected) != self.offsets:
            raise VariableBatchError("variable batch offsets are not canonical")

    @classmethod
    def build(
        cls,
        rows: Iterable[tuple[str, int]],
        *,
        sort: bool = True,
    ) -> "VariableBatchLayout":
        values = tuple(rows)
        if any(not isinstance(key, str) or not key for key, _ in values):
            raise VariableBatchError("row keys must be non-empty strings")
        if any(
            isinstance(length, bool) or not isinstance(length, int) or length <= 0
            for _, length in values
        ):
            raise VariableBatchError("sequence lengths must be positive integers")
        if sort:
            values = tuple(sorted(values, key=lambda item: item[0]))
        offset = 0
        offsets = []
        for _, length in values:
            offsets.append(offset)
            offset += length
        return cls(
            tuple(key for key, _ in values),
            tuple(length for _, length in values),
            tuple(offsets),
        )

    @property
    def total_tokens(self) -> int:
        return sum(self.sequence_lengths)

    @property
    def row_count(self) -> int:
        return len(self.row_keys)

    def span(self, row: int) -> slice:
        if isinstance(row, bool) or not isinstance(row, int):
            raise VariableBatchError("row index must be an integer")
        try:
            start = self.offsets[row]
            length = self.sequence_lengths[row]
        except IndexError as error:
            raise VariableBatchError("row index is outside the batch") from error
        return slice(start, start + length)

    def shift_indices(
        self,
        indices: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        import torch

        if len(indices) != self.row_count:
            raise VariableBatchError("index tensors must align with batch rows")
        return torch.cat(
            tuple(value + offset for value, offset in zip(indices, self.offsets))
        )

    def split_tensor(
        self,
        value: torch.Tensor,
        *,
        dim: int = 0,
        lengths: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        import torch

        parts = tuple(self.sequence_lengths if lengths is None else lengths)
        if len(parts) != self.row_count or any(part < 0 for part in parts):
            raise VariableBatchError("split lengths must align with batch rows")
        if sum(parts) != value.shape[dim]:
            raise VariableBatchError("split lengths do not cover the tensor")
        return tuple(torch.split(value, parts, dim=dim))

    def reorder(self, values: Sequence[T], row_keys: Sequence[str]) -> tuple[T, ...]:
        """Return values in canonical row-key order on every distributed rank."""

        if len(values) != len(row_keys):
            raise VariableBatchError("values and row keys must align")
        by_key = dict(zip(row_keys, values))
        if len(by_key) != len(values) or set(by_key) != set(self.row_keys):
            raise VariableBatchError("row keys differ from the variable batch plan")
        return tuple(by_key[key] for key in self.row_keys)


def concatenate_rows(values: Sequence[torch.Tensor], *, dim: int = 1) -> torch.Tensor:
    """Concatenate request-local physical rows without adding padding."""

    import torch

    if not values:
        raise VariableBatchError("cannot concatenate an empty tensor sequence")
    if any(value.shape[0] != 1 for value in values):
        raise VariableBatchError("every request must use one concatenated physical row")
    return torch.cat(tuple(values), dim=dim)


__all__ = (
    "VariableBatchError",
    "VariableBatchLayout",
    "concatenate_rows",
)
