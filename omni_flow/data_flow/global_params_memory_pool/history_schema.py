"""Shared schema contract for token-aligned ``history_info`` rows.

The compute adapters decide *what* a field means, while this module owns the
small piece of policy that must not drift between them: every model input and
every non-server output is persisted atomically in ``history_info``.

The schema is deliberately independent from KV page identity.  It describes
history row tensors only; opaque history storage page IDs must never be used as
KV content page IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, MutableMapping, Sequence, Tuple

import torch


__all__ = [
    "HistoryFieldSpec",
    "HistorySchemaError",
    "PersistedHistorySchema",
    "persisted_history_field_names",
]


class HistorySchemaError(ValueError):
    """The declared or materialized history schema is inconsistent."""


def _unique_names(values: Iterable[str], *, label: str) -> Tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise HistorySchemaError(f"{label} must contain non-empty strings")
    if len(set(result)) != len(result):
        raise HistorySchemaError(f"{label} contains duplicate fields")
    return result


def persisted_history_field_names(
    input_names: Iterable[str],
    output_names: Iterable[str],
    server_output_names: Iterable[str],
) -> Tuple[str, ...]:
    """Return the canonical persisted field order.

    Server-only outputs are response payloads and are not token-aligned
    history.  Output-only bookkeeping fields (for example the content hash
    chain) *are* persisted even though the next model forward does not consume
    them as inputs.
    """

    inputs = _unique_names(input_names, label="history input_names")
    outputs = _unique_names(output_names, label="history output_names")
    server_outputs = _unique_names(
        server_output_names, label="history server_output_names"
    )
    unknown_server_outputs = set(server_outputs) - set(outputs)
    if unknown_server_outputs:
        raise HistorySchemaError(
            "server-only history outputs are not declared outputs: "
            f"{sorted(unknown_server_outputs)!r}"
        )

    ordered = list(inputs)
    seen = set(ordered)
    for name in outputs:
        if name in server_outputs or name in seen:
            continue
        ordered.append(name)
        seen.add(name)
    return tuple(ordered)


@dataclass(frozen=True)
class HistoryFieldSpec:
    """One token-aligned field in the atomic history storage group."""

    name: str
    dtype: torch.dtype
    post_shape: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise HistorySchemaError("history field name must be non-empty")
        if not isinstance(self.dtype, torch.dtype):
            raise HistorySchemaError(
                f"history field {self.name!r} dtype must be torch.dtype"
            )
        shape = tuple(self.post_shape)
        if not shape or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in shape
        ):
            raise HistorySchemaError(
                f"history field {self.name!r} has invalid post_shape={shape!r}"
            )
        object.__setattr__(self, "post_shape", shape)

    def value_shape(self, row_count: int) -> Tuple[int, ...]:
        if isinstance(row_count, bool) or not isinstance(row_count, int):
            raise TypeError("history row_count must be an integer")
        if row_count < 0:
            raise ValueError("history row_count must be non-negative")
        # Existing history ID/hash tensors use the natural 1-D representation
        # for a storage post_shape of (1,).  Wider axes retain their full
        # post-shape.
        if self.post_shape == (1,):
            return (row_count,)
        return (row_count, *self.post_shape)

    def accepted_value_shapes(self, row_count: int) -> Tuple[Tuple[int, ...], ...]:
        natural = self.value_shape(row_count)
        if self.post_shape == (1,):
            # Preprocess naturally produces 1-D IDs while SGLang's output
            # buffer keeps the explicit width-1 storage axis.  Both represent
            # the same rows and were accepted by the legacy MM interface.
            return (natural, (row_count, 1))
        return (natural,)


@dataclass(frozen=True)
class PersistedHistorySchema:
    """Validated, ordered schema shared by history readers and writers."""

    fields: Tuple[HistoryFieldSpec, ...]

    def __post_init__(self) -> None:
        fields = tuple(self.fields)
        if not fields:
            raise HistorySchemaError("persisted history schema is empty")
        if any(not isinstance(field, HistoryFieldSpec) for field in fields):
            raise TypeError("history schema fields must be HistoryFieldSpec")
        names = tuple(field.name for field in fields)
        if len(set(names)) != len(names):
            raise HistorySchemaError("persisted history schema has duplicates")
        object.__setattr__(self, "fields", fields)

    @classmethod
    def from_cache_info(
        cls,
        cache_info: Sequence[tuple[str, torch.dtype, int]],
        *,
        input_names: Iterable[str],
        output_names: Iterable[str],
        server_output_names: Iterable[str],
    ) -> "PersistedHistorySchema":
        selected = persisted_history_field_names(
            input_names, output_names, server_output_names
        )
        declared: dict[str, HistoryFieldSpec] = {}
        for entry in cache_info:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise HistorySchemaError(
                    "cache_info entries must be (name, dtype, dimension)"
                )
            name, dtype, dimension = entry
            if name in declared:
                raise HistorySchemaError(
                    f"cache_info contains duplicate field {name!r}"
                )
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise HistorySchemaError(
                    f"history field {name!r} dimension must be an integer"
                )
            declared[name] = HistoryFieldSpec(name, dtype, (dimension,))

        missing = [name for name in selected if name not in declared]
        if missing:
            raise HistorySchemaError(
                f"persisted history fields have no storage spec: {missing!r}"
            )
        return cls(tuple(declared[name] for name in selected))

    @classmethod
    def from_specs(
        cls, specs: Iterable[HistoryFieldSpec]
    ) -> "PersistedHistorySchema":
        return cls(tuple(specs))

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def field(self, name: str) -> HistoryFieldSpec:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(f"history schema does not contain {name!r}")

    def complete_tensors(
        self,
        values: Mapping[str, Any],
        row_count: int,
        *,
        defaults: Mapping[str, Any] | None = None,
    ) -> MutableMapping[str, torch.Tensor]:
        """Validate present rows and materialize every missing field.

        This is the sole defaulting rule for atomic history appends.  Scalar
        defaults broadcast; non-scalar defaults must exactly match a field's
        post-shape.  Values for non-persisted/server-only fields are rejected
        so callers cannot accidentally extend the MemoryManager storage group.
        """

        if not isinstance(values, Mapping):
            raise TypeError("history values must be a mapping")
        if isinstance(row_count, bool) or not isinstance(row_count, int):
            raise TypeError("history row_count must be an integer")
        if row_count < 0:
            raise ValueError("history row_count must be non-negative")
        defaults = {} if defaults is None else defaults
        if not isinstance(defaults, Mapping):
            raise TypeError("history defaults must be a mapping")

        unknown = set(values) - set(self.names)
        if unknown:
            raise HistorySchemaError(
                f"history append contains non-persisted fields: {sorted(unknown)!r}"
            )

        result: dict[str, torch.Tensor] = {}
        for field in self.fields:
            value = values.get(field.name)
            expected_shape = field.value_shape(row_count)
            accepted_shapes = field.accepted_value_shapes(row_count)
            if value is not None:
                if not isinstance(value, torch.Tensor):
                    raise HistorySchemaError(
                        f"history field {field.name!r} must be a tensor"
                    )
                if value.dtype != field.dtype:
                    raise HistorySchemaError(
                        f"history field {field.name!r} dtype={value.dtype}; "
                        f"expected {field.dtype}"
                    )
                if tuple(value.shape) not in accepted_shapes:
                    raise HistorySchemaError(
                        f"history field {field.name!r} shape={tuple(value.shape)}; "
                        f"expected one of {accepted_shapes}"
                    )
                result[field.name] = value
                continue

            default = defaults.get(field.name, 0)
            default_tensor = torch.as_tensor(default, dtype=field.dtype)
            default_shape = (row_count, *field.post_shape)
            if default_tensor.numel() == 1:
                result[field.name] = torch.full(
                    default_shape, default_tensor.item(), dtype=field.dtype
                )
                continue
            if tuple(default_tensor.shape) != field.post_shape:
                raise HistorySchemaError(
                    f"history default {field.name!r} shape="
                    f"{tuple(default_tensor.shape)}; expected {field.post_shape}"
                )
            result[field.name] = default_tensor.view(
                (1, *field.post_shape)
            ).expand(default_shape).clone()
        return result
